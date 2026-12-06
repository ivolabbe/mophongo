"""Regression tests for the array interface of ``pipeline.run`` / ``Pipeline``.

From the pre-release review of 2026-12-06 (findings F001, F002, F046, F047,
F111). Small synthetic fields, no network; every file goes to ``tmp_path``.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS

current = os.path.dirname(__file__)
sys.path.insert(0, current)

import mophongo.pipeline as pipeline  # noqa: E402
import mophongo.utils as mutils  # noqa: E402
from mophongo.fit import FitConfig  # noqa: E402
from mophongo.psf import PSF  # noqa: E402
from utils import make_simple_data  # noqa: E402

PSCALE = 0.1  # arcsec per pixel of the stub WCS in the aperture tests


def _wcs(scale_deg: float) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [1.0, 1.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-scale_deg, scale_deg]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _region_map(psf: np.ndarray):
    """A one-region PSFRegionMap holding ``psf`` and covering the test WCS."""
    import geopandas as gpd
    from shapely.geometry import box

    from mophongo.psf_map import PSFRegionMap

    regions = gpd.GeoDataFrame(
        {"psf_key": [0]}, geometry=[box(149.9, 1.9, 150.1, 2.1)], crs="EPSG:4326"
    )
    return PSFRegionMap(regions=regions, psfs=np.asarray(psf)[None], name="kern")


@pytest.fixture(scope="module")
def field():
    """A 96 x 96 two-band field with 8 sources and its matching kernel."""
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=3, nsrc=8, size=96, ndilate=2, peak_snr=30.0
    )
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    return images, segmap, catalog, psfs, wht, kernel


def _run(field, **kwargs) -> tuple[Table, list[np.ndarray], pipeline.Pipeline]:
    images, segmap, catalog, psfs, wht, kernel = field
    args = dict(
        catalog=catalog.copy(), psfs=psfs, kernels=[None, kernel],
        weights=[w.copy() for w in wht],
        config=FitConfig(fit_astrometry_niter=0),
    )
    args.update(kwargs)
    imgs = args.pop("images", [im.copy() for im in images])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pipeline.run(imgs, segmap, **args)


# --------------------------------------------------------------------------
# F001: a numeric phot.aperture_catalog is a fixed diameter, not a column name
# --------------------------------------------------------------------------
@pytest.mark.parametrize("value", [9.0, 9], ids=["float", "int"])
def test_numeric_aperture_catalog_is_a_fixed_diameter(field, value):
    """F001: a number runs and measures like a column holding that diameter."""
    images, segmap, catalog, psfs, wht, kernel = field
    cat_col = catalog.copy()
    cat_col["use_aper"] = 9.0
    by_column, _, _ = _run(
        field, catalog=cat_col,
        config=FitConfig(fit_astrometry_niter=0,
                         phot={"aperture_catalog": "use_aper", "units": "pix"}),
    )
    by_number, _, _ = _run(
        field,
        config=FitConfig(fit_astrometry_niter=0,
                         phot={"aperture_catalog": value, "units": "pix"}),
    )
    assert "use_aper" not in by_number.colnames
    np.testing.assert_array_equal(by_number["aper_1"], by_column["aper_1"])
    np.testing.assert_allclose(
        by_number["ap_flux_catap_1"], by_column["ap_flux_catap_1"],
        rtol=1e-12, equal_nan=True,
    )


# --------------------------------------------------------------------------
# F002: weights are optional; a band without one is fitted with unit weights
# --------------------------------------------------------------------------
@pytest.mark.parametrize("which", ["omitted", "band_none"])
def test_missing_weight_map_gives_unit_weight_errors(field, which):
    """F002: no weight map for the fitted band returns a table, as unit weights."""
    images = field[0]
    unit = [None, np.ones(images[1].shape, dtype=np.float32)]
    ref, _, _ = _run(field, weights=unit)
    weights = None if which == "omitted" else [field[4][0].copy(), None]
    table, _, _ = _run(field, weights=weights)
    for col in ("flux_1", "err_1", "err_pred_1"):
        np.testing.assert_allclose(table[col], ref[col], rtol=1e-6, err_msg=col)


# --------------------------------------------------------------------------
# F046: a per-band aperture_diam list (the only form JSON can give) is used
# --------------------------------------------------------------------------
def _stub_pipeline() -> pipeline.Pipeline:
    psf = PSF.gaussian(101, fwhm=6.0).array
    shape = psf.shape
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.cdelt = [-PSCALE / 3600.0, PSCALE / 3600.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return pipeline.Pipeline(
        [np.zeros(shape), np.zeros(shape)], np.zeros(shape, dtype=np.int32),
        psfs=[psf, psf], wcs=[w, w],
    )


@pytest.mark.parametrize(
    "diam", [[0.8], (0.8,), np.float32(0.8)], ids=["list", "tuple", "float32"]
)
def test_aperture_diam_list_or_numpy_scalar_wins_over_aperture_ee(diam):
    """F046: a JSON list or a numpy scalar diameter is used, not the EE aperture."""
    pipe = _stub_pipeline()
    cfg = FitConfig(phot={"aperture_diam": diam, "aperture_ee": 0.5, "units": "arcsec"})
    r_pix = pipe._resolve_image_ap_radius_pix(1, cfg)
    assert r_pix == pytest.approx(0.8 / (2.0 * PSCALE), rel=1e-6)


# --------------------------------------------------------------------------
# F047: generate_scene_catalog works without a WCS (sky coordinates NaN)
# --------------------------------------------------------------------------
def test_scene_catalog_without_wcs_writes_nan_coordinates(field, tmp_path, monkeypatch):
    """F047: wcs=None reaches the documented write-and-exit, with NaN ra/dec."""
    monkeypatch.chdir(tmp_path)
    cfg = FitConfig(fit_astrometry_niter=0, generate_scene_catalog=True)
    with pytest.raises(SystemExit):
        _run(field, config=cfg)
    scenes = Table.read(tmp_path / "scene_catalog_1.ecsv", format="ascii.ecsv")
    assert len(scenes) > 0
    assert np.all(np.isnan(scenes["ra"])) and np.all(np.isnan(scenes["dec"]))


# --------------------------------------------------------------------------
# F111: the caller's sequences and kernel map are not rewritten in place
# --------------------------------------------------------------------------
def _coarse_band(field):
    images, _segmap, _catalog, _psfs, wht, _kernel = field
    lo = images[1][::2, ::2].copy()
    wht_lo = wht[1][::2, ::2].copy()
    return lo, wht_lo, _wcs(1e-5), _wcs(2e-5)


def test_tuple_inputs_run_on_a_coarser_band(field):
    """F111: tuples (the annotated Sequence type) work for a 2x coarser band."""
    images, wht = field[0], field[4]
    lo, wht_lo, wcs_hi, wcs_lo = _coarse_band(field)
    table, _, _ = _run(
        field, images=(images[0].copy(), lo), weights=(wht[0].copy(), wht_lo),
        wcs=(wcs_hi, wcs_lo),
    )
    assert np.isfinite(table["flux_1"]).any()


def test_run_leaves_the_callers_lists_unchanged(field):
    """F111: after run() the caller's lists still hold the native band."""
    images, wht = field[0], field[4]
    lo, wht_lo, wcs_hi, wcs_lo = _coarse_band(field)
    ims = [images[0].copy(), lo]
    ws = [wht[0].copy(), wht_lo]
    wl = [wcs_hi, wcs_lo]
    _run(field, images=ims, weights=ws, wcs=wl)
    assert ims[1] is lo and ims[1].shape == (48, 48)
    assert ws[1] is wht_lo
    assert wl[1] is wcs_lo


def test_downsample_leaves_the_callers_kernel_map_unchanged(field):
    """F111: the downsample path does not shrink the caller's kernel map."""
    images, wht, kernel = field[0], field[4], field[5]
    lo, wht_lo, wcs_hi, wcs_lo = _coarse_band(field)
    kmap = _region_map(kernel)
    stamps = kmap.psfs.copy()
    cfg = FitConfig(fit_astrometry_niter=0, multi_resolution_method="downsample")
    tables = []
    for _ in range(2):
        table, _, _ = _run(
            field, images=[images[0].copy(), lo.copy()],
            weights=[wht[0].copy(), wht_lo.copy()], kernels=[None, kmap],
            wcs=[wcs_hi, wcs_lo], config=cfg,
        )
        tables.append(table)
        assert kmap.psfs.shape == stamps.shape
        np.testing.assert_array_equal(kmap.psfs, stamps)
    np.testing.assert_array_equal(tables[0]["flux_1"], tables[1]["flux_1"])
