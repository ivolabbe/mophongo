import numpy as np
import pytest
import shapely.geometry as sgeom
from shapely import union_all
from astropy.wcs import WCS
from shapely.affinity import translate

from mophongo.psf_map import PSFRegionMap


base = sgeom.box(0, 0, 1, 1)


def test_lookup():
    regmap = PSFRegionMap.from_footprints(
        {"A": base, "B": translate(base, 0.5, 0.5)}, crs=None
    )
    key = regmap.lookup_key(0.1, 0.1)
    assert key is not None
    frames = regmap.regions.query("psf_key == @key").frame_list.iloc[0]
    assert frames == ("A",)


def _make_wcs(pa):
    w = WCS(naxis=2)
    scale = 1.0 / 3600
    theta = np.deg2rad(pa)
    w.wcs.cd = np.array(
        [
            [scale * np.cos(theta), -scale * np.sin(theta)],
            [scale * np.sin(theta), scale * np.cos(theta)],
        ]
    )
    return w


def test_pa_coarsening():
    fp = {
        "A": base,
        "B": translate(base, 1.1, 0),
        "C": translate(base, 0, 1.1),
    }
    wcs = {"A": _make_wcs(0.1), "B": _make_wcs(0.2), "C": _make_wcs(90.0)}
    regmap = PSFRegionMap.from_footprints(fp, wcs=wcs, pa_tol=1.0, crs=None)
    key_a = regmap.lookup_key(0.5, 0.5)
    key_b = regmap.lookup_key(1.6, 0.5)
    key_c = regmap.lookup_key(0.5, 1.6)

    assert key_a == key_b
    assert key_c != key_a


ARCSEC = 1.0 / 3600


def _dithered_strips(n: int = 4, step: float = 0.5, width: float = 60.0) -> dict:
    """n footprints of width x width arcsec, each shifted by `step` arcsec in x: n - 1 slivers of step x width
    arcsec (30 arcsec^2) on each side of the region that all frames cover."""
    box = sgeom.box(0, 0, width * ARCSEC, width * ARCSEC)
    return {f"F{i}": translate(box, i * step * ARCSEC, 0) for i in range(n)}


def test_merge_slivers_leaves_no_region_below_area_min():
    """Slivers next to slivers: a single merge pass moves a sliver into another sliver, which stays small. Every
    region that touches another one must end at or above area_min (100 arcsec^2 by default)."""
    regmap = PSFRegionMap.from_footprints(_dithered_strips(), crs=None)
    areas = regmap.regions.geometry.area.to_numpy() / ARCSEC**2
    assert (areas >= 100.0).all(), f"regions below area_min (arcsec^2): {sorted(areas[areas < 100.0])}"
    assert len(regmap.regions) == 1


def test_merged_region_keeps_frames_of_the_region_it_joins():
    """A 30 arcsec^2 overlap sliver between two large single-frame regions joins one of them; the result carries
    that region's frames, not the sliver's."""
    box = sgeom.box(0, 0, 60 * ARCSEC, 60 * ARCSEC)
    regmap = PSFRegionMap.from_footprints({"a": box, "b": translate(box, 59.5 * ARCSEC, 0)}, crs=None)
    assert len(regmap.regions) == 2
    assert sorted(regmap.regions.frame_list) == [("a",), ("b",)]


def test_regions_cover_the_union_of_the_footprints():
    """Intersections of rotated footprints return GeometryCollections (polygons plus stray lines); their polygons
    must become regions. Twelve dithered detector footprints at PA 30 deg: the regions cover the union of the
    snapped footprints (on the code before this test, 2.0% of the area was lost without any sliver merging). The
    regions may overlap by a few 0.1% (floating point in the sequential intersections), so their union is compared."""
    from shapely.affinity import rotate

    rng = np.random.default_rng(3)
    fps = {}
    for k in range(12):
        b = rotate(sgeom.box(0, 0, 63 * ARCSEC, 63 * ARCSEC), 30 + rng.normal(0, 0.3), origin=(0, 0))
        fps[f"e{k}"] = translate(b, 34.4 + rng.uniform(0, 20) * ARCSEC, -5.1 + rng.uniform(0, 20) * ARCSEC)
    for area_factor in (0.0, 100.0):
        regmap = PSFRegionMap.from_footprints(fps, area_factor=area_factor, crs=None)
        union = union_all([regmap._preprocess(p) for p in fps.values()]).area
        assert union_all(list(regmap.regions.geometry)).area == pytest.approx(union, rel=1e-3)
