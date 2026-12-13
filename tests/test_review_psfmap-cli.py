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


# ---------------------------------------------------------------------------
# F045: to_file / from_geojson stamp sidecar for any region file name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, driver",
    [("map.gpkg", "GPKG"), ("map.json", "GeoJSON"), ("MAP.GEOJSON", "GeoJSON")],
)
def test_to_file_keeps_regions_and_stamps_apart(tmp_path, name, driver):
    """F045: a region file whose name lacks lowercase '.geojson' keeps its
    regions; the stamps go to the name with '.fits', and from_geojson reads
    both back."""
    prm = _two_region_map()
    path = tmp_path / name
    prm.to_file(path, driver=driver)
    assert not path.read_bytes().startswith(b"SIMPLE")
    assert path.with_suffix(".fits").exists()
    back = PSFRegionMap.from_geojson(path)
    assert len(back.regions) == 2
    np.testing.assert_array_equal(back.psfs, prm.psfs)


def test_to_file_refuses_a_region_file_named_like_its_stamp_cube(tmp_path):
    """F045: a region file named .fits would be overwritten by the stamps, so
    to_file raises instead of losing the regions."""
    prm = _two_region_map()
    with pytest.raises(ValueError, match="overwritten"):
        prm.to_file(tmp_path / "map.fits")
    assert not (tmp_path / "map.fits").exists()


def test_to_file_geojson_sidecar_name_is_unchanged(tmp_path):
    """F045: the release names keep their sidecar, <stem>.fits beside the
    .geojson."""
    prm = _two_region_map()
    prm.to_file(tmp_path / "run_psf_lo.geojson")
    assert (tmp_path / "run_psf_lo.fits").exists()
    np.testing.assert_array_equal(fits.getdata(tmp_path / "run_psf_lo.fits"), prm.psfs)


# ---------------------------------------------------------------------------
# F065: `mophongo psf` for a position off the map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ra, dec", [(RA + 3.0, DEC), (RA, DEC + 5.0)])
def test_psf_cli_flags_a_position_off_the_map(tmp_path, caplog, ra, dec):
    """F065: a position outside every region (east of the field, or north
    of it) still gets the nearest region's stamp, but with a warning
    and a PSFNEAR header card instead of silently."""
    from mophongo.cli import psf_to_fits

    _two_region_map().to_file(tmp_path / "x_psf_lo.geojson")
    out = tmp_path / "off.fits"
    with caplog.at_level(logging.WARNING, logger="mophongo.cli"):
        psf_to_fits(tmp_path / "x_psf_lo.geojson", ra, dec, out, pixel_scale=0.08)
    assert any("outside every region" in r.getMessage() for r in caplog.records)
    assert fits.getheader(out)["PSFNEAR"] is True


def test_psf_cli_position_on_the_map_is_unchanged(tmp_path, caplog):
    """F065: a position inside a region gets that region's stamp, no warning
    and no PSFNEAR card."""
    from mophongo.cli import psf_to_fits

    _two_region_map().to_file(tmp_path / "x_psf_lo.geojson")
    out = tmp_path / "on.fits"
    with caplog.at_level(logging.WARNING, logger="mophongo.cli"):
        psf_to_fits(tmp_path / "x_psf_lo.geojson", RA - 0.5, DEC, out, pixel_scale=0.08)
    assert not any("outside" in r.getMessage() for r in caplog.records)
    hdr = fits.getheader(out)
    assert hdr["PSFKEY"] == 1 and "PSFNEAR" not in hdr
    np.testing.assert_allclose(fits.getdata(out), _gauss(2.5), rtol=1e-6)


# ---------------------------------------------------------------------------
# F085: the config template states how relative paths resolve
# ---------------------------------------------------------------------------


def test_config_template_says_relative_paths_follow_the_working_directory(tmp_path):
    """F085: the header of `mophongo config` no longer claims that paths are
    resolved relative to the config; the pipeline resolves them against the
    working directory."""
    from mophongo.cli import write_default_config

    text = write_default_config(tmp_path / "run.json").read_text()
    header = " ".join(line.lstrip("# ") for line in text.splitlines() if line.startswith("#"))
    assert "resolved relative to the config" not in header
    assert "directory the command is run from" in header


# ---------------------------------------------------------------------------
# F101: value_added.relative_weight for positions off the map
# ---------------------------------------------------------------------------


def test_relative_weight_is_nan_off_the_map():
    """F101: a pixel off the weight map has no weight to report and gets NaN
    (masked in the catalog), on either side; before, a pixel 6 or more below
    the map edge got the median of nearly the whole map (about 1) through a
    negative slice stop."""
    from mophongo.value_added import relative_weight

    wht = np.ones((40, 40), dtype=np.float32)
    x = np.array([-20.0, -6.0, -3.0, 0.0, 20.0, 39.0, 42.0, 60.0, 20.0, 20.0])
    y = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, -10.0, 45.0])
    w = relative_weight(wht, x, y)
    on = (x >= 0) & (x < 40) & (y >= 0) & (y < 40)
    assert np.all(np.isnan(w[~on]))
    np.testing.assert_allclose(w[on], 1.0)


def test_relative_weight_on_the_map_is_unchanged():
    """F101: rows on the map keep their 9 x 9 box median over the 99th
    percentile, including clipped boxes at the edge and empty boxes."""
    from mophongo.value_added import relative_weight

    wht = np.zeros((40, 40), dtype=np.float32)
    wht[:, :20] = 1.0
    wht[:, 20:] = 4.0
    wht[30:, 30:] = 0.0
    w = relative_weight(wht, np.array([0.0, 10.0, 25.0, 39.0, 36.0, np.nan]),
                        np.array([0.0, 10.0, 25.0, 0.0, 36.0, 5.0]))
    np.testing.assert_allclose(w, [0.25, 0.25, 1.0, 1.0, 0.0, 0.0])
