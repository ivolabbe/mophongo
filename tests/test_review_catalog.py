"""Regression tests for the catalog.py findings of the 2026-12-06 pre-release review.

Each test names the review finding it covers. All inputs are small synthetic
arrays; nothing here touches the network or the release data.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import mophongo
import mophongo.catalog as mcat
from mophongo.catalog import Catalog


def _gauss_image(
    shape: tuple[int, int],
    sources: list[tuple[float, float, float]],
    sigma: float = 1.5,
    noise: float = 1e-3,
    seed: int = 0,
) -> np.ndarray:
    """Noise plus unit-normalized circular Gaussians given as (x, y, flux)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = rng.normal(0.0, noise, shape)
    for x0, y0, flux in sources:
        r2 = (xx - x0) ** 2 + (yy - y0) ** 2
        img += flux * np.exp(-0.5 * r2 / sigma**2) / (2 * np.pi * sigma**2)
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# F041 calibrate_ivar_with_bg_median
# ---------------------------------------------------------------------------


def test_calibrate_ivar_with_bg_median_returns_finite_maps() -> None:
    """F041: the function read ``bgmask`` before assigning it (UnboundLocalError)."""
    rng = np.random.default_rng(0)
    sci = rng.normal(0.0, 1.0, (256, 256)).astype(np.float32) + 0.5
    yy, xx = np.mgrid[:256, :256]
    sci += 50 * np.exp(-0.5 * ((xx - 128) ** 2 + (yy - 100) ** 2) / 3.0**2)
    wht = np.ones_like(sci)

    ivar, bg = mcat.calibrate_ivar_with_bg_median(sci, wht)

    assert ivar.shape == sci.shape and bg.shape == sci.shape
    assert np.all(np.isfinite(ivar)) and np.all(np.isfinite(bg))


# ---------------------------------------------------------------------------
# F011 find_saturated_stars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nbin", [2, 4, 8])
def test_find_saturated_stars_returns_full_resolution_center(nbin: int) -> None:
    """F011: centroids were read with ``.value`` (AttributeError) and mapped
    back to full resolution with ``(x + (k-1)/2) * k``, off by ``(k-1)**2/2``.
    """
    x0, y0 = 203.5, 147.5  # a binned-pixel center or edge for nbin 2, 4, 8
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:384, :384]
    r2 = (xx - x0) ** 2 + (yy - y0) ** 2
    sci = (5000.0 * np.exp(-0.5 * r2 / 12.0**2) + rng.normal(0, 1, r2.shape)).astype(np.float32)
    wht = np.ones_like(sci)
    wht[r2 < 14.0**2] = 0.0  # saturated core

    tab = mcat.find_saturated_stars(sci, wht, nbin=nbin)

    sat = tab[np.asarray(tab["sat_flag"], dtype=bool)]
    assert len(sat) == 1
    assert abs(float(sat["x"][0]) - x0) < 0.25
    assert abs(float(sat["y"][0]) - y0) < 0.25


# ---------------------------------------------------------------------------
# F178 / F118 Catalog defaults, private import, _deblend_label_info
# ---------------------------------------------------------------------------


def test_catalog_default_columns_are_per_instance() -> None:
    """F118: every Catalog shared the module-level DEFAULT_COLUMNS list."""
    sci = np.zeros((8, 8), dtype=np.float32)
    module_cols = list(mcat.DEFAULT_COLUMNS)
    a = Catalog(sci, np.ones_like(sci))
    a.default_columns.append("fwhm")
    b = Catalog(sci, np.ones_like(sci))

    assert "fwhm" not in b.default_columns
    assert mcat.DEFAULT_COLUMNS == module_cols


def test_catalog_import_does_not_need_private_photutils_default_columns() -> None:
    """F118: importing mophongo.catalog required the private name
    ``photutils.segmentation.catalog.DEFAULT_COLUMNS``, which it then overwrote.
    """
    src = str(Path(mophongo.__file__).resolve().parents[1])
    code = (
        "import photutils.segmentation.catalog as c\n"
        "del c.DEFAULT_COLUMNS\n"
        "import mophongo.catalog\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr[-400:]


def _deblend_label_info_reference(final: np.ndarray, parent: np.ndarray) -> dict:
    """The per-label implementation at 860fe2a, kept here as the reference."""
    labels = np.unique(final)
    labels = labels[labels > 0]
    parent_by_label: dict[int, int] = {}
    for label in labels:
        parents = parent[final == label]
        parents = parents[parents > 0]
        if parents.size == 0:
            parent_by_label[int(label)] = int(label)
            continue
        vals, counts = np.unique(parents, return_counts=True)
        parent_by_label[int(label)] = int(vals[np.argmax(counts)])
    child_counts: dict[int, int] = {}
    for p in parent_by_label.values():
        child_counts[p] = child_counts.get(p, 0) + 1
    return {lbl: (p, child_counts[p], child_counts[p] > 1) for lbl, p in parent_by_label.items()}


@pytest.mark.parametrize("seed", range(6))
def test_deblend_label_info_matches_per_label_reference(seed: int) -> None:
    """F178: the one-pass rewrite returns exactly the old per-label result,
    including count ties (lowest parent wins) and labels without a parent.
    """
    rng = np.random.default_rng(seed)
    final = rng.integers(0, 40, (60, 70))
    parent = rng.integers(0, 6, (60, 70))
    parent[final == 7] = 0  # a final label with no positive parent
    final[:2, :2] = 99
    parent[0, :2] = 3
    parent[1, :2] = 5  # a 2-2 tie between parents 3 and 5

    got = mcat._deblend_label_info(final, parent)

    assert got == _deblend_label_info_reference(final, parent)
    assert got[99][0] == 3 and got[7][0] == 7
    no_parents = np.zeros_like(parent)
    assert mcat._deblend_label_info(final, no_parents) == _deblend_label_info_reference(
        final, no_parents
    )


def test_deblend_label_info_scales_with_pixels_not_labels() -> None:
    """F178: one full-image mask per label made the cost pixels x labels
    (about 20 s here at 860fe2a); a single pass takes well under a second.
    The 8 s bound leaves room for slow CI runners and still fails the old code.
    """
    n, block = 1024, 4
    lab = np.arange((n // block) ** 2, dtype=np.int32).reshape(n // block, n // block) + 1
    final = np.kron(lab, np.ones((block, block), dtype=np.int32))
    parent = np.kron((lab + 1) // 2, np.ones((block, block), dtype=np.int32))

    t0 = time.perf_counter()
    info = mcat._deblend_label_info(final, parent)
    elapsed = time.perf_counter() - t0

    assert len(info) == lab.size and info[2] == (1, 2, True)
    assert elapsed < 8.0, f"{elapsed:.2f} s for {lab.size} labels"


# ---------------------------------------------------------------------------
# F014 Catalog.from_fits on a multi-extension file
# ---------------------------------------------------------------------------


def _tan_wcs(crval: tuple[float, float]) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = list(crval)
    w.wcs.crpix = [64.5, 64.5]
    w.wcs.cdelt = [-1e-5, 1e-5]
    return w


@pytest.mark.parametrize("primary_wcs", [False, True])
def test_from_fits_takes_header_from_the_image_hdu(tmp_path: Path, primary_wcs: bool) -> None:
    """F014: pixels came from the first HDU with data and the header from the
    primary HDU; an empty primary (JWST i2d layout) crashed, and a primary with
    its own WCS gave wrong ra/dec.
    """
    sci = _gauss_image((128, 128), [(40.3, 50.2, 1.0), (90.6, 80.1, 0.6)])
    wcs = _tan_wcs((34.5, -5.2))
    primary = fits.PrimaryHDU(header=_tan_wcs((150.1, 2.2)).to_header() if primary_wcs else None)
    path = tmp_path / "mosaic_i2d.fits"
    fits.HDUList([primary, fits.ImageHDU(sci, header=wcs.to_header(), name="SCI")]).writeto(path)

    cat = Catalog.from_fits(path, np.full(sci.shape, 1e6, dtype=np.float32))

    assert len(cat.table) == 2
    sky = wcs.pixel_to_world(np.asarray(cat.table["x"]), np.asarray(cat.table["y"]))
    np.testing.assert_allclose(cat.table["ra"], sky.ra.deg, atol=1e-9)
    np.testing.assert_allclose(cat.table["dec"], sky.dec.deg, atol=1e-9)


# ---------------------------------------------------------------------------
# F018 Catalog.run without detections / with estimate_background alone
# ---------------------------------------------------------------------------


def test_run_on_a_blank_field_raises_a_clear_error() -> None:
    """F018: detect_sources returns None on a blank field and run() failed with
    ``AttributeError: 'NoneType' object has no attribute 'data'``.
    """
    sci = _gauss_image((64, 64), [], noise=1.0, seed=3)
    for params in ({}, {"dilate_segmap": 0}):
        with pytest.raises(ValueError, match="no sources detected"):
            Catalog(sci, np.ones_like(sci), params=params).run()


def test_run_with_estimate_background_alone_names_the_missing_flag() -> None:
    """F018: estimate_background=True without estimate_ivar or ivar left ivar
    unset, and run() failed with an unexplained TypeError from np.sqrt(None).
    """
    sci = _gauss_image((96, 96), [(48.0, 48.0, 5.0)])
    with pytest.raises(ValueError, match="estimate_ivar"):
        Catalog(sci, np.full_like(sci, 1e6), estimate_background=True).run()


# ---------------------------------------------------------------------------
# F116 show_stamp, find_stars, fit_psf_stamp
# ---------------------------------------------------------------------------


def _one_star_catalog() -> tuple[Catalog, float]:
    flux = 5.0
    sci = _gauss_image((101, 101), [(50.3, 50.3, flux)])
    cat = Catalog(sci, np.full_like(sci, 1e6))
    cat.run()
    return cat, flux


def test_show_stamp_without_axis_draws_the_stamp() -> None:
    """F116: with ax=None the drawing code sat in the else branch, so the new
    figure came back empty.
    """
    cat, _ = _one_star_catalog()
    fig, ax = cat.show_stamp(int(cat.table["id"][0]))
    try:
        assert len(ax.images) >= 1
    finally:
        plt.close(fig)


def test_find_stars_fits_an_even_sized_psf() -> None:
    """F116: stamps were cut 2 * (n // 2) + 1 pixels wide, so an even PSF never
    matched and every star got flux_psf = NaN and chi2_red = inf.
    """
    cat, flux = _one_star_catalog()
    yy, xx = np.mgrid[:20, :20]
    psf = np.exp(-0.5 * ((xx - 10.3) ** 2 + (yy - 10.3) ** 2) / 1.5**2)
    psf /= 2 * np.pi * 1.5**2  # unit total flux, as the star

    table, _ = cat.find_stars(psf=psf, snr_min=10)

    assert len(table) == 1
    assert np.isfinite(table["flux_psf"][0]) and np.isfinite(table["chi2_red"][0])
    assert abs(table["flux_psf"][0] / flux - 1) < 0.02


def test_fit_psf_stamp_skips_nan_and_zero_sigma_pixels() -> None:
    """F116: one NaN data pixel gave a NaN flux, one zero sigma a LinAlgError."""
    yy, xx = np.mgrid[:15, :15]
    psf = np.exp(-0.5 * ((xx - 7) ** 2 + (yy - 7) ** 2) / 1.5**2)
    psf /= psf.sum()
    data = 100.0 * psf + 0.2
    sigma = np.full(data.shape, 0.01)

    data_nan = data.copy()
    data_nan[2, 3] = np.nan
    flux, chi2 = mcat.fit_psf_stamp(data_nan, sigma, psf)
    assert np.isfinite(flux) and np.isfinite(chi2)
    assert flux == pytest.approx(100.0, rel=1e-6)

    sigma_zero = sigma.copy()
    sigma_zero[4, 4] = 0.0
    flux, chi2 = mcat.fit_psf_stamp(data, sigma_zero, psf)
    assert flux == pytest.approx(100.0, rel=1e-6)


# ---------------------------------------------------------------------------
# F052 plot_bg default nbin
# ---------------------------------------------------------------------------


def test_plot_bg_default_nbin_uses_catalog_nbin() -> None:
    """F052: plot_bg() divided by the raw ``nbin=None`` argument (TypeError)."""
    cat, _ = _one_star_catalog()
    fig, ax = cat.plot_bg()
    fig4, ax4 = cat.plot_bg(nbin=cat.nbin)
    try:
        assert ax[0].images[0].get_clim() == ax4[0].images[0].get_clim()
    finally:
        plt.close(fig)
        plt.close(fig4)


# ---------------------------------------------------------------------------
# F023 flag_saturated_segments keys stars by fit-table row
# ---------------------------------------------------------------------------


def _two_star_scene() -> tuple[np.ndarray, np.ndarray, Table, np.ndarray, Table]:
    """Two stars 190 px apart, each with an unlabelled core and a wing ring
    split into two labels (11, 12 and 21, 22).
    """
    n, sig = 256, 3.0
    stars = [(60.0, 60.0), (190.0, 195.0)]  # (y, x)
    yy, xx = np.indices((n, n))
    sci = np.zeros((n, n))
    seg = np.zeros((n, n), dtype=np.int32)
    ids, xs, ys = [], [], []
    for k, (yc, xc) in enumerate(stars):
        r = np.hypot(yy - yc, xx - xc)
        sci += 1000.0 * np.exp(-0.5 * (r / sig) ** 2) / (2 * np.pi * sig**2)
        ring = (r > 4) & (r <= 12)
        a, b = 10 * (k + 1) + 1, 10 * (k + 1) + 2
        seg[ring & (xx >= xc)] = a
        seg[ring & (xx < xc)] = b
        ids += [a, b]
        xs += [xc + 8, xc - 8]
        ys += [yc, yc]
    sci += np.random.default_rng(1).normal(0, 0.01, sci.shape)
    cat = Table({"id": ids, "x": xs, "y": ys})
    c = 30
    sy, sx = np.indices((2 * c + 1, 2 * c + 1))
    stamp = np.exp(-0.5 * (np.hypot(sy - c, sx - c) / sig) ** 2)
    stamp /= stamp.sum()
    fit = Table(
        {
            "xc": [s[1] for s in stars],
            "yc": [s[0] for s in stars],
            "amplitude": [1000.0, 1000.0],
            "r_in": [5.0, 5.0],
            "r_out": [12.0, 12.0],
        }
    )
    return sci, seg, cat, stamp, fit


def _flag(fit: Table) -> tuple[Table, np.ndarray, Table]:
    sci, seg, cat, stamp, _ = _two_star_scene()
    return mcat.flag_saturated_segments(
        cat, seg, fit, sci=sci, psf_stamp=stamp, sky_noise=0.01, zero_segments=False
    )


def test_flag_saturated_segments_without_id_column_keeps_stars_apart() -> None:
    """F023: without an id column every star was keyed -1, so both stars got one
    group id and the first star's repaired core was left unlabelled.
    """
    fit = _two_star_scene()[4]
    new_cat, new_seg, log = _flag(fit)

    flags = dict(zip(new_cat["id"].tolist(), new_cat["FLAG_SATURATED_TMPL"].tolist()))
    assert flags == {11: 11, 12: 11, 21: 21, 22: 21}
    assert int(new_seg[60, 60]) == 11 and int(new_seg[190, 195]) == 21
    assert len(set(log["fit_id"].tolist())) == 2


def test_flag_saturated_segments_rejects_repeated_fit_ids() -> None:
    """F023: repeated ids among the ok rows merged distinct stars silently."""
    fit = _two_star_scene()[4]
    fit["id"] = [1, 1]
    with pytest.raises(ValueError, match="unique"):
        _flag(fit)


def test_flag_saturated_segments_unique_ids_match_id_less_result() -> None:
    """F023: with unique ids (what repair_saturated_holes writes) the products
    equal those of the same table keyed by row number.
    """
    fit = _two_star_scene()[4]
    fit_ids = fit.copy()
    fit_ids["id"] = [7, 9]
    cat_a, seg_a, _ = _flag(fit_ids)
    cat_b, seg_b, _ = _flag(fit)

    assert np.array_equal(cat_a["FLAG_SATURATED_TMPL"], cat_b["FLAG_SATURATED_TMPL"])
    assert np.array_equal(seg_a, seg_b)
