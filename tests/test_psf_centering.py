"""The PSF of every region sits at the center of its stamp, so the matching kernels carry no shift."""
import json

import geopandas as gpd
import numpy as np
from astropy.io import fits
from photutils.centroids import centroid_com
from shapely.geometry import Polygon, box

from mophongo.pipeline import Pipeline
from mophongo.psf import DrizzlePSF
from mophongo.psf_map import PSFRegionMap
from mophongo.template_schemes import sample_psf_on_stamp
from test_psf import _FakeEffectivePSF, _make_test_wcs


def _dpsf(tmp_path, name: str, input_pscale: float) -> DrizzlePSF:
    """A synthetic band on the 40 mas test grid; a coarser input pixel makes a wider PSF."""
    path = tmp_path / f"{name}.fits"
    hdr = _make_test_wcs().to_header()
    hdr["KERNEL"], hdr["PIXFRAC"] = "square", 1.0  # a single exposure keeps the centroid only at pixfrac 1
    fits.writeto(path, np.zeros((128, 128), np.float32), hdr)
    flt = _make_test_wcs(pscale=input_pscale)
    flt.expweight = 1.0
    key = (f"{name}_flt.fits", 1)
    info = ([key], {key: flt}, {key: Polygon(flt.calc_footprint())}, {key: fits.Header()})
    return DrizzlePSF(driz_image=str(path), info=info, epsf_obj=_FakeEffectivePSF())


def _region_map(wcs, edges) -> PSFRegionMap:
    """Regions split along x at ``edges`` (mosaic pixels), 60 pixels high from y = 30.2."""
    corners = [wcs.pixel_to_world_values([a, b], [30.2, 90.2]) for a, b in zip(edges[:-1], edges[1:])]
    geom = [box(min(ra), min(dec), max(ra), max(dec)) for ra, dec in corners]
    return PSFRegionMap(gpd.GeoDataFrame({"psf_key": range(len(geom))}, geometry=geom, crs="EPSG:4326"))


def _pipeline(tmp_path) -> Pipeline:
    cfg = {"name": "t", "out_dir": str(tmp_path / "out"), "psf": {"size": 40 * 0.04, "blur_fwhm": None, "ee_anchor": "none"}}
    cfg |= {k: f"{k}.fits" for k in ("sci_hi", "wht_hi", "segmap", "catalog", "csv_hi", "sci_lo", "wht_lo", "csv_lo")}
    (tmp_path / "t.json").write_text(json.dumps(cfg))
    (tmp_path / "out").mkdir(exist_ok=True)
    pipe = Pipeline.from_config(tmp_path / "t.json")
    pipe.dpsf_hi, pipe.dpsf_lo = _dpsf(tmp_path, "hi", 0.04), _dpsf(tmp_path, "lo", 0.08)
    pipe._ensure_dpsfs = lambda **kw: None
    w = pipe.dpsf_hi.driz_wcs
    # the region centroids fall at other fractions of a pixel in the two bands
    pipe._region_maps = lambda: (_region_map(w, [34.0, 61.7, 95.0]), _region_map(w, [34.0, 53.2, 74.9, 95.0]))
    return pipe


def test_region_stamps_are_centered_and_kernels_carry_no_shift(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.build_psfs()
    pipe.build_kernels(method="window")

    for prm in (pipe.prm_hi, pipe.prm_lo):
        n = prm.psfs.shape[-1]
        assert n % 2 == 0
        np.testing.assert_allclose([centroid_com(p) for p in prm.psfs], (n - 1) / 2, atol=0.02)
    # psf_wings takes the geometric center of the hi-res stamp as the source position
    for psf in pipe.prm_hi.psfs:
        pasted = sample_psf_on_stamp(psf, (81, 81), (40.3, 39.6), order=3)
        np.testing.assert_allclose(centroid_com(pasted), (40.3, 39.6), atol=0.02)
    kernels = pipe.prm_kern.psfs
    assert len(kernels) == 4
    # the convolution takes shape // 2 as the kernel's center (utils.fftconvolve)
    np.testing.assert_allclose([centroid_com(k) for k in kernels], kernels.shape[-1] // 2, atol=0.02)


def test_maps_with_uncentered_stamps_are_rebuilt_with_their_kernels(tmp_path):
    pipe = _pipeline(tmp_path)
    pipe.build_psfs()
    pipe.build_kernels(method="window")
    for path in (pipe.f_psf_hi, pipe.f_psf_lo):  # as written before the stamps were centered
        old = PSFRegionMap.from_geojson(str(path))
        old.psfs = np.roll(old.psfs, 1, axis=-1)
        old.regions = old.regions.drop(columns="center", errors="ignore")
        old.to_file(path)
    old = PSFRegionMap.from_geojson(str(pipe.f_kernel))
    old.psfs = np.roll(old.psfs, 1, axis=-1)
    old.to_file(pipe.f_kernel)

    pipe.prm_hi = pipe.prm_lo = pipe.prm_kern = None
    pipe.build_psfs()
    pipe.build_kernels(method="window")
    n = pipe.prm_hi.psfs.shape[-1]
    np.testing.assert_allclose([centroid_com(p) for p in pipe.prm_hi.psfs], (n - 1) / 2, atol=0.02)
    np.testing.assert_allclose([centroid_com(k) for k in pipe.prm_kern.psfs], n // 2, atol=0.02)
