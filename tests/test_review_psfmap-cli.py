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


# ---------------------------------------------------------------------------
# F044: the encircled-energy cache follows assignments of psfs and pscale
# ---------------------------------------------------------------------------


def test_ee_box_follows_two_replacements_without_a_read_between():
    """F044: replacing ``psfs`` twice before the next read gives the encircled
    energy of the new stamps, also when the new array reuses the address of
    the one that was measured."""
    prm = _two_region_map()
    base = prm.ee_box.copy()
    for trial in range(50):
        prm.psfs = (prm.psfs * 2.0).astype(np.float32)
        prm.psfs = (prm.psfs * 1.5).astype(np.float32)
        np.testing.assert_allclose(prm.ee_box, 3.0 * base, rtol=1e-5, err_msg=f"trial {trial}")
        prm.psfs = (prm.psfs / 3.0).astype(np.float32)
        np.testing.assert_allclose(prm.ee_box, base, rtol=1e-5)


def test_r_lim_follows_a_pscale_change():
    """F044: setting ``pscale`` after the stamps were measured (as the
    pipeline does for maps stored without one) rescales ``r_lim``."""
    prm = _two_region_map()
    r_pix = prm.r_lim
    ee = prm.ee_rlim.copy()
    prm.pscale = 0.04
    assert prm.r_lim == pytest.approx(0.04 * r_pix)
    np.testing.assert_array_equal(prm.ee_rlim, ee)
