"""Regression tests for the psfmap-cli group of the 2026-12-06 pre-release review.

Covers `psf_map.py`, `cli.py` and `value_added.py`: a clear error for maps
that do not overlap, the encircled-energy cache, the stamp sidecar file name,
off-map positions in `mophongo psf` and in the value-added weights, and the
config template header. Each test names its review finding in the docstring.
"""

from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pytest
from astropy.io import fits
from shapely.geometry import Polygon, box

from mophongo.psf_map import PSFRegionMap

RA, DEC = 150.0, 2.0


def _gauss(sigma: float, half: int = 6) -> np.ndarray:
    """Unit-sum Gaussian stamp of ``2 * half + 1`` pixels."""
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    k = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return k / k.sum()


def _two_region_map(ra0: float = RA, name: str = "map") -> PSFRegionMap:
    """East and west halves of a 2 x 2 degree field at ``(ra0, DEC)``, with a
    different stamp in each."""
    halves = [box(ra0, DEC - 1, ra0 + 1, DEC + 1), box(ra0 - 1, DEC - 1, ra0, DEC + 1)]
    gdf = gpd.GeoDataFrame({"psf_key": [0, 1]}, geometry=halves, crs="EPSG:4326")
    return PSFRegionMap(gdf, psfs=np.stack([_gauss(1.0), _gauss(2.5)]), name=name)


# ---------------------------------------------------------------------------
# F176: overlay_with on inputs that do not overlap
# ---------------------------------------------------------------------------


def test_overlay_with_disjoint_map_says_the_inputs_do_not_overlap():
    """F176: overlaying two maps that share no sky raises a ValueError that
    says so, instead of geopandas' 'Assigning CRS to a GeoDataFrame without a
    geometry column'."""
    a = _two_region_map(RA, name="hi")
    b = _two_region_map(RA + 10.0, name="lo")
    with pytest.raises(ValueError, match="do not overlap"):
        a.overlay_with(b)


def test_overlay_with_disjoint_polygon_says_the_inputs_do_not_overlap():
    """F176: the same for a footprint polygon that misses every region."""
    a = _two_region_map(RA, name="hi")
    with pytest.raises(ValueError, match="do not overlap"):
        a.overlay_with(box(RA + 10.0, DEC - 1, RA + 11.0, DEC + 1))


def test_overlay_with_overlapping_inputs_still_returns_the_intersections():
    """F176: inputs that overlap give their intersections as before."""
    a = _two_region_map(RA, name="hi")
    out = a.overlay_with(box(RA - 0.5, DEC - 0.5, RA + 0.5, DEC + 0.5))
    assert len(out.regions) == 2
    assert list(out.regions["psf_key_1"]) == [0, 1]
