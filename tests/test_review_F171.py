"""Review finding F171: PSF region maps must tile the exposed area.

Intersections and differences of snapped footprints that touch along an edge
come back from GEOS as a GeometryCollection (polygons plus a leftover
LineString). ``PSFRegionMap.from_footprints`` and ``overlay_with`` used to drop
such records whole, polygon area included, which left holes inside the exposed
area; a source in a hole silently got the PSF, kernel and encircled energy of
the nearest region instead.

The footprints are MIRI-sized (74" x 113") and NIRCam-module-sized (130")
rectangles at a few roll angles and random dithers. What may stay unmapped is
the snap-rounding residue: slivers narrower than the 0.5" snap grid.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

from mophongo.psf_map import PSFRegionMap

ARCSEC = 1.0 / 3600.0


def _footprints(
    seed: int, n: int, w: float, h: float, angles: tuple[float, ...]
) -> dict[str, Polygon]:
    """``n`` rotated ``w`` x ``h`` arcsec rectangles dithered by up to 60" around (34.4, -5.0)."""
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        box = Polygon([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)])
        box = affinity.scale(box, ARCSEC, ARCSEC, origin=(0, 0))
        box = affinity.rotate(box, rng.choice(angles), origin=(0, 0))
        dx, dy = rng.uniform(-60, 60, 2) * ARCSEC
        out[f"f{i}"] = affinity.translate(box, 34.4 + dx, -5.0 + dy)
    return out


def _miri(seed: int) -> dict[str, Polygon]:
    return _footprints(seed, 12, 74.0, 113.0, (0.0, 0.0, 7.3, 33.1))


def _nircam(seed: int) -> dict[str, Polygon]:
    return _footprints(seed + 100, 20, 130.0, 130.0, (0.0, 3.0, 20.0))


def _assert_tiles(target, prm: PSFRegionMap, what: str) -> None:
    """The regions of ``prm`` cover ``target`` up to slivers below the snap grid."""
    hole = target.difference(unary_union(list(prm.regions.geometry)))
    frac = hole.area / target.area
    wide = hole.buffer(-0.5 * ARCSEC)
    assert frac < 2e-3 and wide.is_empty, (
        f"{what}: {100 * frac:.2f}% of the area is in no region, "
        f"{wide.area / ARCSEC**2:.0f} arcsec2 of it more than 0.5\" from any region"
    )


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.WARNING)
    yield
    logging.disable(logging.NOTSET)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_from_footprints_regions_tile_the_footprints(seed: int) -> None:
    fps = _miri(seed)
    prm = PSFRegionMap.from_footprints(fps, name="lo")
    snapped = unary_union([prm._preprocess(p) for p in fps.values()])
    _assert_tiles(snapped, prm, f"from_footprints, seed {seed}")


@pytest.mark.parametrize("seed, angle", [(1, 11.0), (3, 23.0)])
def test_overlay_with_polygon_keeps_the_whole_intersection(seed: int, angle: float) -> None:
    prm = PSFRegionMap.from_footprints(_miri(seed), name="lo")
    # a rotated 95" x 135" mosaic edge cutting through the map
    cut = Polygon([(-50, -70), (45, -70), (45, 65), (-50, 65)])
    cut = affinity.scale(cut, ARCSEC, ARCSEC, origin=(0, 0))
    cut = affinity.translate(affinity.rotate(cut, angle, origin=(0, 0)), 34.4, -5.0)
    over = prm.overlay_with(cut)
    target = unary_union(list(prm.regions.geometry)).intersection(cut)
    _assert_tiles(target, over, f"overlay_with(Polygon), seed {seed}")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_overlay_of_two_maps_keeps_the_whole_intersection(seed: int) -> None:
    prm_lo = PSFRegionMap.from_footprints(_miri(seed), name="lo")
    prm_hi = PSFRegionMap.from_footprints(_nircam(seed), name="hi")
    kern = prm_hi.overlay_with(prm_lo)
    target = unary_union(list(prm_hi.regions.geometry)).intersection(
        unary_union(list(prm_lo.regions.geometry))
    )
    _assert_tiles(target, kern, f"hi/lo overlay, seed {seed}")
