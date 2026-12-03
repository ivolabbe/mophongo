"""Tests for the catalog columns added before a run (mophongo.catalog_prep)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from astropy.wcs import WCS

from mophongo.catalog_prep import add_kron_fill, add_totcor_centered, aperture_sums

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
