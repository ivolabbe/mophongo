"""Defects of the PSF grids, stamps and region maps found in the review of 2026-12-25."""
import itertools
from collections import OrderedDict

import geopandas as gpd
import numpy as np
import pytest
import shapely
from astropy.io import fits
from astropy.nddata import NDData
from astropy.wcs import WCS
from photutils.psf import GriddedPSFModel
from shapely.geometry import Polygon, box

from mophongo.jwst_psf import blend_psf, write_stdpsf
from mophongo.psf import DrizzlePSF, EffectivePSF
from mophongo.psf_map import PSFRegionMap

ARCSEC = 1 / 3600


class _GaussEPSF:
    """ePSF of a broad Gaussian (sigma in detector pixels) that reaches the stamp corners."""

    filter_pattern = "TEST"
    extended_epsf: dict = {}

    def __init__(self, sigma: float) -> None:
        self.sigma, self.epsf = sigma, OrderedDict(TEST=np.ones((81, 81, 1), np.float32))

    def get_at_position(self, x, y, filter, rot90=0):
        return self.epsf[filter][:, :, 0]

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None):
        return (np.exp(-0.5 * (dx**2 + dy**2) / self.sigma**2) / (2 * np.pi * self.sigma**2)).astype(np.float32)


def _wcs(size: int, sx: float, sy: float, pa: float = 0.0) -> WCS:
    """TAN WCS centered on (34.5, -5.2) with pixels of sx by sy arcsec, rotated by ``pa`` degrees."""
    w = WCS(naxis=2)
    w.wcs.crpix = [size / 2 + 0.5] * 2
    w.wcs.crval = [34.5, -5.2]
    c, s = np.cos(np.radians(pa)), np.sin(np.radians(pa))
    w.wcs.cd = np.array([[-c * sx, s * sy], [s * sx, c * sy]]) * ARCSEC
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.pixel_shape = (size, size)
    return w


def _stamp(tmp_path, flt: WCS, sigma: float) -> np.ndarray:
    """2 arcsec PSF stamp on 0.04 arcsec pixels from one exposure."""
    grid = _wcs(50, 0.04, 0.04)
    fits.writeto(tmp_path / "drz.fits", np.zeros((50, 50), np.float32), grid.to_header(), overwrite=True)
    flt.expweight = 1.0
    key = ("a.fits", 1)
    info = ([key], {key: flt}, {key: Polygon(flt.calc_footprint())}, {key: fits.Header()})
    d = DrizzlePSF(driz_image=str(tmp_path / "drz.fits"), info=info, epsf_obj=_GaussEPSF(sigma))
    return d.get_psf(34.5, -5.2, filter="TEST", wcs_slice=grid, pixfrac=1.0)


def test_position_cards_name_the_stored_planes(tmp_path):
    """photutils sorts the planes of a grid; the cards must follow (PSF-08)."""
    locs = list(itertools.product([0, 512, 1023], [0, 512, 1023]))        # (x, y), x slow, as stpsf
    meta = {f"DET_YX{i}": (str((float(y), float(x))), "position") for i, (x, y) in enumerate(locs)}
    meta |= {"grid_xypos": [(float(x), float(y)) for x, y in locs], "oversampling": 4,
             "detector": "MIRIM", "filter": "F770W", "FOV": (1.0, "field of view")}
    cube = np.array([np.full((9, 9), 10000.0 * x + y) for x, y in locs])
    path = tmp_path / "STDPSF_TEST_F770W_MJD60000_FOV1_GRID9_OS4.fits"
    write_stdpsf(path, GriddedPSFModel(NDData(cube, meta=meta)))
    planes, hdr = fits.getdata(path), fits.getheader(path)
    for i, plane in enumerate(planes):
        y, x = (float(v) for v in hdr[f"DETYX{i}"].strip("()").split(","))
        assert 10000 * x + y == plane[0, 0]
    assert "GRIDXYPO" not in hdr and hdr["FOV"] == 1.0


def test_halo_scale_ignores_the_pedestal_of_the_core():
    """blend_psf scales the halo to the core without its background pedestal (F059)."""
    yy, xx = np.indices((201, 201)) - 100
    halo = (1 + (xx**2 + yy**2) / 9.0) ** -2.0
    halo /= halo.sum()
    core = halo[80:121, 80:121] + 2e-5
    blended = blend_psf(core, halo, Rcore_px=15, Rnorm_px=15, subtract_bg=True)
    np.testing.assert_allclose(blended[100, 130:180], halo[100, 130:180], rtol=2e-3)     # was 1.04 x


def _map(n: int) -> PSFRegionMap:
    geoms = [box(i * 20 * ARCSEC, 0, (i + 1) * 20 * ARCSEC, 20 * ARCSEC) for i in range(n)]
    regions = gpd.GeoDataFrame({"psf_key": range(n)}, geometry=geoms, crs="EPSG:4326")
    return PSFRegionMap(regions=regions, psfs=np.ones((n, 5, 5), np.float32), name="m")


@pytest.mark.parametrize("planes", [1, 3])
def test_a_stamp_cube_of_another_map_is_refused(tmp_path, planes):
    """A cube with more or fewer planes than keys was read by index (F063)."""
    _map(2).to_file(tmp_path / "m.geojson")
    fits.writeto(tmp_path / "m.fits", np.ones((planes, 5, 5), np.float32), overwrite=True)
    with pytest.raises(ValueError, match="do not belong together"):
        PSFRegionMap.from_geojson(tmp_path / "m.geojson")


def test_stamps_are_written_before_the_regions(tmp_path, monkeypatch):
    """A job stopped while writing leaves no regions with new provenance beside old stamps (F063)."""
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(fits, "writeto", stop)
    with pytest.raises(KeyboardInterrupt):
        _map(2).to_file(tmp_path / "m.geojson")
    assert not (tmp_path / "m.geojson").exists()


def test_largest_grid_wins_when_an_epoch_has_two():
    """Not the string order, in which FOV11 comes before FOV6 (F230)."""
    d = object.__new__(DrizzlePSF)
    d.epsf_obj = EffectivePSF()
    for fovs in ((4, 8), (6, 11)):
        keys = {f"STDPSF_MIRI_F770W_MJD60000_FOV{f}_GRID9_OS4": f for f in fovs}
        d.epsf_obj.epsf = OrderedDict((k, None) for k in keys)
        d.epsf_obj.epsf_meta = {k: {"mjd": 60000.0, "fov": float(f)} for k, f in keys.items()}
        key = d._resolve_epsf_key(r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4", "x_mirimage_cal.fits", 60003.0)
        assert keys[key] == max(fovs)


def test_overlay_is_the_same_for_a_fresh_and_a_reloaded_map(tmp_path):
    """The snap grid of from_footprints stayed on the polygons and snapped every later overlay (PSF-05)."""
    rng = np.random.default_rng(4)

    def band(n: int, size: float) -> PSFRegionMap:
        fps = {}
        for i in range(n):
            x, y = rng.uniform(0, 60, 2) * ARCSEC
            fps[i] = shapely.affinity.rotate(box(x, y, x + size * ARCSEC, y + size * ARCSEC), rng.uniform(0, 90))
        return PSFRegionMap.from_footprints(fps)

    fresh = band(6, 100.0), band(5, 80.0)
    reloaded = []
    for m, name in zip(fresh, ("hi", "lo")):
        assert (shapely.get_precision(m.regions.geometry.values) == 0).all()
        m.to_file(tmp_path / f"{name}.geojson")
        reloaded.append(PSFRegionMap.from_geojson(tmp_path / f"{name}.geojson"))
    a, b = (h.overlay_with(l).regions for h, l in (fresh, reloaded))
    assert list(zip(a.psf_key_1, a.psf_key_2)) == list(zip(b.psf_key_1, b.psf_key_2))
    np.testing.assert_allclose(a.geometry.area, b.geometry.area, rtol=1e-6)


def test_stamp_sum_does_not_depend_on_the_pixel_aspect_ratio(tmp_path):
    """The stamp sum is the encircled energy, also for pixels that are not square (F167)."""
    square = _stamp(tmp_path, _wcs(128, 0.11, 0.11), 1.0).sum()
    oblong = _stamp(tmp_path, _wcs(128, 0.11, 0.1122), 1.0).sum()
    assert square == pytest.approx(1.0, abs=2e-3)
    assert oblong == pytest.approx(square, abs=2e-3)          # was 1.02 x


def test_rotated_exposure_fills_the_stamp_corners(tmp_path):
    """A detector at 45 degrees to the mosaic still covers the whole stamp (F161)."""
    straight = _stamp(tmp_path, _wcs(128, 0.11, 0.11), 6.0)
    rotated = _stamp(tmp_path, _wcs(128, 0.11, 0.11, pa=45.0), 6.0)
    assert (rotated > 0).all()                                # was zero in 526 corner pixels
    assert rotated.sum() == pytest.approx(straight.sum(), rel=2e-3)
