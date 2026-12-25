"""Config runs with PSFs from image files (psf.file_hi / psf.file_lo): no STDPSF grids, no frame tables.

This is the path for facilities other than JWST (Roman, Euclid, HST, Spitzer, WISE, ground-based):
a spatially constant PSF per band, read from a FITS stamp, resampled onto the band's mosaic grid
when its PIXSCALE differs, and used for templates, kernels and totals like the drizzled ePSFs.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from mophongo import pipeline

RA, DEC = 52.5, -52.6


def _wcs(n: int, scale_arcsec: float, offset: float = 0.0) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA, DEC]
    w.wcs.crpix = [n / 2 + 0.5 + offset, n / 2 + 0.5 + offset]
    w.wcs.cdelt = [-scale_arcsec / 3600, scale_arcsec / 3600]
    return w


def _gauss(n: int, fwhm_pix: float, x0: float, y0: float) -> np.ndarray:
    s = fwhm_pix / 2.3548
    yy, xx = np.mgrid[:n, :n]
    g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s**2))
    return g / (2 * np.pi * s**2)


def _psf_file(path, fwhm_arcsec: float, scale: float, n: int) -> None:
    c = (n - 1) / 2
    stamp = _gauss(n, fwhm_arcsec / scale, c, c)
    hdr = fits.Header({"PIXSCALE": scale})
    fits.PrimaryHDU(stamp / stamp.sum(), header=hdr).writeto(path)


def _mock(tmp_path, k: int = 6, n_lo: int = 40, s_lo: float = 0.6, lo_psf_scale: float = 0.05):
    """Point sources on a detection grid nested ``k`` x in the fitted grid, PSFs as files.

    The lo-res image integrates each source over its pixels (built on the detection grid,
    then block-summed), as a real detector does. The lo-res PSF file holds the optical PSF
    sampled at ``lo_psf_scale``.
    """
    n_hi = k * n_lo
    s_hi = s_lo / k
    fw_hi, fw_lo = 0.25, 1.2  # arcsec
    m = int(4.0 / s_hi)  # keep sources 4" from the edges
    rng = np.random.default_rng(3)
    xy = rng.uniform(m, n_hi - m, size=(12, 2))
    while True:  # keep sources > 1.5" apart so the truth comparison is clean
        d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        np.fill_diagonal(d, 1e9)
        if d.min() * s_hi > 1.5:
            break
        xy = rng.uniform(m, n_hi - m, size=(12, 2))
    flux = rng.uniform(50, 500, len(xy))
    w_hi = _wcs(n_hi, s_hi)
    w_lo = _wcs(n_lo, s_lo)
    hi = np.zeros((n_hi, n_hi))
    lo = np.zeros((n_lo, n_lo))
    seg = np.zeros((n_hi, n_hi), np.int32)
    yy, xx = np.mgrid[:n_hi, :n_hi]
    for i, ((x, y), f) in enumerate(zip(xy, flux, strict=True)):
        hi += f * _gauss(n_hi, fw_hi / s_hi, x, y)
        lo += f * _gauss(n_hi, fw_lo / s_hi, x, y).reshape(n_lo, k, n_lo, k).sum(axis=(1, 3))
        seg[np.hypot(xx - x, yy - y) < 0.4 / s_hi] = i + 1
    rng2 = np.random.default_rng(4)
    hi += rng2.normal(0, 0.01, hi.shape)
    lo += rng2.normal(0, 0.05, lo.shape)
    fits.writeto(tmp_path / "hi_sci.fits", hi.astype(np.float32), w_hi.to_header())
    fits.writeto(tmp_path / "hi_wht.fits", np.full(hi.shape, 1e4, np.float32), w_hi.to_header())
    fits.writeto(tmp_path / "seg.fits", seg, w_hi.to_header())
    hdr_lo = w_lo.to_header()
    hdr_lo["FILTER"] = "TESTLO"
    fits.writeto(tmp_path / "lo.fits", lo.astype(np.float32), hdr_lo)
    fits.writeto(tmp_path / "lo_rms.fits", np.full(lo.shape, 0.05, np.float32), hdr_lo)
    ra, dec = w_hi.wcs_pix2world(xy[:, 0], xy[:, 1], 0)
    Table({"id": np.arange(1, len(xy) + 1), "x": xy[:, 0], "y": xy[:, 1], "ra": ra, "dec": dec,
           "truth": flux}).write(tmp_path / "cat.fits")
    _psf_file(tmp_path / "psf_hi.fits", fw_hi, 0.05, 61)   # finer than the mosaic: resampled
    n_psf = 2 * int(6.0 / lo_psf_scale / 2) + 1
    _psf_file(tmp_path / "psf_lo.fits", fw_lo, lo_psf_scale, n_psf)
    out = tmp_path / "out"
    cfg = {
        "name": "imgpsf", "out_dir": str(out),
        "sci_hi": str(tmp_path / "hi_sci.fits"), "segmap": str(tmp_path / "seg.fits"),
        "catalog": str(tmp_path / "cat.fits"), "sci_lo": str(tmp_path / "lo.fits"),
        "wht_lo": str(tmp_path / "lo_rms.fits"), "wht_lo_kind": "rms",
        "psf": {"file_hi": str(tmp_path / "psf_hi.fits"), "file_lo": str(tmp_path / "psf_lo.fits"),
                "size": None, "blur_fwhm": None},
        "fit": {"fit_astrometry_niter": 0},
        "scene_plots": False, "save_stamps": False,
    }
    path = tmp_path / "imgpsf.json"
    path.write_text(json.dumps(cfg))
    return path


@pytest.fixture()
def image_psf_run(tmp_path):
    """A 0.1" detection grid nested 6x in a 0.6" fitted grid (the Roman-on-IRAC geometry)."""
    return _mock(tmp_path)


def test_config_requires_csv_or_psf_files():
    """Without frame tables the config must name both PSF files; one file alone is an error."""
    base = {"name": "x", "out_dir": ".", "sci_hi": "a", "segmap": "b", "catalog": "c", "sci_lo": "d", "wht_lo": "e"}
    with pytest.raises(ValueError, match="csv_hi and csv_lo"):
        pipeline.RunConfig(**base)
    with pytest.raises(ValueError, match="go together"):
        pipeline.RunConfig(**base, psf={"file_hi": "p.fits"})
    rc = pipeline.RunConfig(**base, psf={"file_hi": "p.fits", "file_lo": "q.fits"})
    assert rc.image_psfs and rc.csv_hi is None
    assert not pipeline.RunConfig(**base, csv_hi="h.csv", csv_lo="l.csv").image_psfs


def test_image_psf_run_recovers_fluxes(image_psf_run):
    """Twelve point sources fitted through the config path with file PSFs, both given at 0.05"
    and resampled to the 0.1" detection grid, against a 0.6" image (6x nesting): the totals
    match the input fluxes to 1%. The lo-res PSF stays on the detection grid, so the kernel
    step needs no resize."""
    pipe = pipeline.Pipeline.from_config(str(image_psf_run))
    pipe.run_all()
    assert pipe.prm_hi.pscale == pytest.approx(0.1, rel=1e-3)
    assert pipe.prm_lo.pscale == pytest.approx(0.1, rel=1e-3)
    t = pipe.table
    cat = Table.read(image_psf_run.parent / "cat.fits")
    truth = dict(zip(cat["id"], cat["truth"], strict=True))
    ratio = np.array([t["flux_1_total"][i] / truth[int(t["id"][i])] for i in range(len(t))])
    _plot_ratio(image_psf_run.parent / "image_psf_flux_ratio.png", t, truth, ratio)
    assert np.median(ratio) == pytest.approx(1.0, abs=0.01)
    assert np.all(np.abs(ratio - 1) < 0.03)


def test_phot_pass_keeps_the_scale_of_image_psfs(image_psf_run):
    """A photometry-only pass uses the PSF files as given, like the full run: same totals, same
    stored PSF. It scaled them to the encircled energy of the default JWST bands (+5.3% here)."""
    pipe = pipeline.Pipeline.from_config(str(image_psf_run))
    pipe.run_all()
    first = np.array(pipe.table["flux_1_total"], float)
    again = pipeline.Pipeline.from_config(str(image_psf_run))
    again.rerun_photometry()
    np.testing.assert_allclose(np.array(again.table["flux_1_total"], float), first, rtol=1e-5)  # the stored PSF is 32-bit
    stored = pipeline.PSFRegionMap.from_geojson(str(again.f_psf_lo))
    np.testing.assert_allclose(stored.psfs, pipe.prm_lo.psfs, rtol=1e-6)


def test_a_new_psf_file_gets_a_new_kernel(image_psf_run):
    """A run repeated in its directory with a corrected PSF file: the kernel follows the file."""
    psf_lo = image_psf_run.parent / "psf_lo.fits"
    right = psf_lo.read_bytes()
    psf_lo.unlink()
    _psf_file(psf_lo, 1.1, 0.05, 121)  # 1.2" is the PSF of the image
    pipeline.Pipeline.from_config(str(image_psf_run)).run_all()

    psf_lo.write_bytes(right)
    pipe = pipeline.Pipeline.from_config(str(image_psf_run))
    pipe.run_all()
    cat = Table.read(image_psf_run.parent / "cat.fits")
    truth = dict(zip(cat["id"], cat["truth"], strict=True))
    ratio = [row["flux_1_total"] / truth[int(row["id"])] for row in pipe.table]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.01)


def _plot_ratio(path, t, truth, ratio) -> None:
    """Diagnostic: recovered / input flux against input flux, with the 1% band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f_in = np.array([truth[int(i)] for i in t["id"]])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.axhspan(0.99, 1.01, color="0.9")
    ax.errorbar(f_in, ratio, yerr=np.asarray(t["err_1_total"]) / f_in, fmt="o")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xlabel("input flux")
    ax.set_ylabel("flux_1_total / input")
    ax.set_title(f"image-file PSFs, 6x nesting: median {np.median(ratio):.4f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def test_coarse_lo_psf_file_warns(tmp_path, caplog):
    """A lo-res PSF file sampled at the lo-res pixel is resized onto the detection grid by the
    kernel step, which biases the fluxes: the PSF step says so."""
    pipe = pipeline.Pipeline.from_config(str(_mock(tmp_path, lo_psf_scale=0.6)))
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        pipe.build_psfs()
    assert pipe.prm_lo.pscale == pytest.approx(0.6, rel=1e-3)
    assert any("resizes it onto the detection grid" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("size", [None, 8.0])
@pytest.mark.parametrize("n", [120, 121])
def test_even_psf_file_ends_on_the_middle_pixel(tmp_path, caplog, n: int, size: float | None) -> None:
    """A PSF file at the mosaic scale gives an odd stamp with the PSF on its middle pixel, also when its side is even.

    An even file kept its center between two pixels, half a pixel from where the crop and the
    kernel step put the center of an odd one, and the kernel shifted every model by that half pixel.
    """
    path = _mock(tmp_path)
    _psf_file(tmp_path / "psf_n.fits", 1.2, 0.1, n)
    cfg = json.loads(path.read_text())
    cfg["psf"] = {"file_hi": str(tmp_path / "psf_n.fits"), "file_lo": str(tmp_path / "psf_n.fits"),
                  "size": size, "blur_fwhm": None}
    path.write_text(json.dumps(cfg))
    pipe = pipeline.Pipeline.from_config(str(path))
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        stamp, scale, _ = pipe._image_psf_stamp(cfg["psf"]["file_lo"], cfg["sci_hi"])
    m = stamp.shape[0]
    assert m % 2 == 1 and stamp.shape == (m, m) and scale == pytest.approx(0.1, rel=1e-3)
    truth = _gauss(m, 1.2 / scale, m // 2, m // 2)
    np.testing.assert_allclose(stamp, truth, atol=2e-3 * truth.max())
    assert any("even-sided" in r.getMessage() for r in caplog.records) == (n == 120)


@pytest.mark.parametrize("scale_p", [0.05, 0.1 / 3, 0.0625])
def test_finer_psf_file_is_summed_over_the_mosaic_pixels(tmp_path, scale_p: float) -> None:
    """A PSF file on finer pixels than the mosaic gives the PSF of the binned image, not a point-sampled one.

    Point sampling left out the larger pixel: a 0.13" PSF came out 16% too narrow at a 2x
    binning, with 61% instead of 48% of its light in the central pixel.
    """
    from scipy.special import erf

    def pixel_integrated(n: int, scale: float) -> np.ndarray:
        s = 0.16 / scale / 2.3548 * np.sqrt(2)
        e = erf((np.arange(n + 1) - n / 2) / s)
        return np.outer(np.diff(e), np.diff(e)) / 4

    path = _mock(tmp_path)
    cfg = json.loads(path.read_text())
    n = 2 * int(2.0 / scale_p) + 1
    fits.writeto(tmp_path / "fine.fits", pixel_integrated(n, scale_p), fits.Header({"PIXSCALE": scale_p}))
    pipe = pipeline.Pipeline.from_config(str(path))
    stamp, scale, _ = pipe._image_psf_stamp(str(tmp_path / "fine.fits"), cfg["sci_hi"])
    truth = pixel_integrated(stamp.shape[0], scale)
    assert stamp.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.abs(stamp - truth).max() < 0.02 * truth.max()
