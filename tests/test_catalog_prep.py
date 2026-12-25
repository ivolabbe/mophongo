"""Tests for the catalog columns added before a run (mophongo.catalog_prep)."""
from __future__ import annotations

import numpy as np
import pytest
import sep
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.wcs import WCS

from mophongo.catalog_prep import add_kron_fill, add_totcor_centered, add_totcor_per_source, aperture_sums

PIXEL = 0.04  # arcsec
APER = 0.32   # diameter, arcsec: 4 pixels radius


def _image(tmp_path, positions, totals, sigma=1.5, shape=(160, 160)):
    """Gaussian sources of known total on a 0.04" grid, written as a FITS image."""
    yy, xx = np.indices(shape)
    img = np.zeros(shape, dtype=np.float32)
    for (x, y), total in zip(positions, totals):
        img += total * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-PIXEL / 3600, PIXEL / 3600]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [80.5, 80.5]
    path = tmp_path / "f444w.fits"
    fits.PrimaryHDU(img, header=w.to_header()).writeto(path)
    return path, img


def _catalog(img, positions, totals, errors, offset):
    """A catalog measured the aperpy way: apertures at the position plus `offset`."""
    x = np.array([p[0] for p in positions], float)
    y = np.array([p[1] for p in positions], float)
    radius = np.full(len(x), APER / 2 / PIXEL)
    _, shifted = aperture_sums(img, x, y, radius, offset)
    tot_cor = np.asarray(totals) / shifted
    return Table({"id": np.arange(1, len(x) + 1), "x": x, "y": y,
                  "use_aper": np.full(len(x), APER), "tot_cor": tot_cor,
                  "f_f444w": shifted * tot_cor, "e_f444w": np.asarray(errors, float)})


def test_tot_cor_cen_gives_the_total_from_a_centered_aperture(tmp_path):
    positions = [(30.3, 40.7), (80.0, 80.0), (120.6, 50.2), (60.4, 120.9), (130.1, 130.5)]
    totals = [1000.0, 500.0, 2000.0, 800.0, 50.0]
    errors = [10.0, 10.0, 10.0, 10.0, 25.0]          # the last is below S/N 10
    path, img = _image(tmp_path, positions, totals)
    cat = _catalog(img, positions, totals, errors, offset=(1.0, 1.0))

    assert add_totcor_centered(cat, path)
    centered, _ = aperture_sums(img, cat["x"], cat["y"], np.full(len(cat), APER / 2 / PIXEL), (0.0, 0.0))
    bright = cat["tot_cor_cen_src"] == 1
    assert list(cat["tot_cor_cen_src"]) == [1, 1, 1, 1, 0]
    # the measured sources: total recovered from the centered aperture
    np.testing.assert_allclose((centered * cat["tot_cor_cen"])[bright], np.asarray(totals)[bright], rtol=1e-5)
    # a one-pixel offset loses light for a compact source, so the correction shrinks
    assert np.all(cat["tot_cor_cen"] < cat["tot_cor"])
    # the faint source takes the median ratio of its aperture class
    ratio = np.asarray(cat["tot_cor_cen"] / cat["tot_cor"])
    assert ratio[4] == pytest.approx(np.median(ratio[bright]))
    # a second call leaves the table alone
    assert not add_totcor_centered(cat, path)


def test_tot_cor_cen_refuses_a_catalog_measured_elsewhere(tmp_path):
    positions = [(30.3, 40.7), (80.0, 80.0), (120.6, 50.2)]
    totals = [1000.0, 500.0, 2000.0]
    path, img = _image(tmp_path, positions, totals)
    centered_catalog = _catalog(img, positions, totals, [10.0] * 3, offset=(0.0, 0.0))
    with pytest.raises(ValueError, match="not the aperture"):
        add_totcor_centered(centered_catalog, path)
    assert "tot_cor_cen" not in centered_catalog.colnames
    # with the offset it was measured with, it passes
    assert add_totcor_centered(centered_catalog, path, offset=(0.0, 0.0))
    np.testing.assert_allclose(centered_catalog["tot_cor_cen"], centered_catalog["tot_cor"], rtol=1e-6)


def test_tot_cor_cen_accepts_a_minority_of_sources_the_catalog_measured_differently(tmp_path):
    # MINERVA: sources with a neighbor in the aperture are not a plain sum
    positions = [(30.3, 40.7), (80.0, 80.0), (120.6, 50.2), (60.4, 120.9), (130.1, 130.5)]
    totals = [1000.0, 500.0, 2000.0, 800.0, 900.0]
    path, img = _image(tmp_path, positions, totals)
    cat = _catalog(img, positions, totals, [10.0] * 5, offset=(1.0, 1.0))
    cat["f_f444w"][4] *= 0.95
    assert add_totcor_centered(cat, path)
    # the deviating source keeps its own geometric ratio
    ratio = np.asarray(cat["tot_cor_cen"] / cat["tot_cor"])
    centered, shifted = aperture_sums(img, cat["x"], cat["y"], np.full(5, APER / 2 / PIXEL), (1.0, 1.0))
    np.testing.assert_allclose(ratio, shifted / centered, rtol=1e-6)
    # a majority that deviates is refused
    cat2 = _catalog(img, positions, totals, [10.0] * 5, offset=(1.0, 1.0))
    cat2["f_f444w"][2:] *= 0.95
    with pytest.raises(ValueError):
        add_totcor_centered(cat2, path)


def test_tot_cor_cen_per_source_is_the_sources_own_ratio_or_nan(tmp_path):
    """Every source with positive flux and sums gets its own ratio, however faint; a neighbor's
    segment is left out of both apertures; a source without a positive flux gets NaN."""
    # compact, compact and faint, the first one's neighbor 7 px away, one with negative flux
    positions = [(40.3, 40.7), (120.6, 50.2), (47.3, 40.7), (60.4, 120.9)]
    totals = [1000.0, 0.01, 4000.0, -5.0]
    path, img = _image(tmp_path, positions, totals)
    yy, xx = np.indices(img.shape)
    seg = np.zeros(img.shape, np.int32)
    for i, (x, y) in enumerate(positions):
        seg[np.hypot(xx - x, yy - y) < 3.4] = i + 1
    fits.PrimaryHDU(seg).writeto(tmp_path / "seg.fits")
    wht = np.ones(img.shape, np.float32)
    wht[:5] = 0
    fits.PrimaryHDU(wht).writeto(tmp_path / "wht.fits")

    def total(i, dx):   # one source's aperture, other segments left out
        keep = np.where((seg == 0) | (seg == i + 1), img, 0.0)
        x, y = positions[i]
        area = sep.sum_circle(np.ones_like(img), [x + dx], [y + dx], 4.0, subpix=0)[0][0]
        kept = sep.sum_circle(((seg == 0) | (seg == i + 1)).astype(np.float32), [x + dx], [y + dx], 4.0, subpix=0)[0][0]
        return sep.sum_circle(keep.astype(np.float32), [x + dx], [y + dx], 4.0, subpix=0)[0][0] * area / kept

    ra, dec = WCS(fits.getheader(path)).wcs_pix2world(np.array(positions), 0).T
    shifted = np.array([total(i, 1.0) for i in range(4)])
    centered = np.array([total(i, 0.0) for i in range(4)])
    tot_cor = np.array([1.5, 1.4, 1.3, 1.2])
    cat = Table({"id": np.arange(1, 5), "ra": ra, "dec": dec, "use_aper": np.full(4, APER),
                 "tot_cor": tot_cor, "f_f444w": 1.001 * shifted * tot_cor})
    files = (path, tmp_path / "wht.fits", tmp_path / "seg.fits")
    wrong = cat.copy()
    wrong["f_f444w"][0] *= 1.05

    assert add_totcor_per_source(cat, *files)
    np.testing.assert_allclose(cat["tot_cor_cen"][:3], (tot_cor * shifted / centered)[:3], rtol=1e-4)
    assert np.isnan(cat["tot_cor_cen"][3])
    assert list(cat["tot_cor_cen_src"]) == [1, 1, 1, 0]
    assert cat.meta["TCORFSC"] == pytest.approx(1 / 1.001, rel=1e-4)
    assert not add_totcor_per_source(cat, *files)
    # a catalog that these apertures do not reproduce is refused
    with pytest.raises(ValueError, match="not the aperture"):
        add_totcor_per_source(wrong, *files)
    assert "tot_cor_cen" not in wrong.colnames


def test_kron_fill_follows_the_catalog_convention():
    cat = Table({
        "use_circle": [0, 1, 1],
        "use_aper": [0.5, 0.32, 0.2],
        "fauto_KRON": MaskedColumn([10.0, 5.0, 0.0], mask=[False, False, True]),
        "faper_KRON": MaskedColumn([8.0, 4.0, 0.0], mask=[False, False, True]),
        "kron_radius_circ": MaskedColumn([0.6, 0.0, 0.0], mask=[False, True, True]),
    })
    assert add_kron_fill(cat, "KRON")
    np.testing.assert_allclose(cat["kron_radius_circ_filled"], [0.6, 0.16, 0.1])
    assert list(cat["fauto_filled"][:2]) == [10.0, 4.0]
    assert np.isnan(cat["fauto_filled"][2])          # no flux to fill from
    assert not add_kron_fill(cat, "KRON")
