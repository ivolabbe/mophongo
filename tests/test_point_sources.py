"""Stars fitted as point sources: a star that was taken off the detection image, and one that moved."""

import json

import geopandas as gpd
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table, vstack
from shapely.geometry import box

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.psf_map import PSFRegionMap
from mophongo.templates import Templates
from test_image_psf import _gauss, _mock, _wcs

K, S_HI = 6, 0.1


def test_a_removed_and_a_moved_star_come_back_with_their_flux(tmp_path):
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    hi, seg = fits.getdata(tmp_path / "hi_sci.fits"), fits.getdata(tmp_path / "seg.fits")
    hdr_hi, hdr_lo = fits.getheader(tmp_path / "hi_sci.fits"), fits.getheader(tmp_path / "lo.fits")
    lo = fits.getdata(tmp_path / "lo.fits").astype(float)
    n = hi.shape[0]
    add = lambda x, y, f: f * _gauss(n, 1.2 / S_HI, x, y).reshape(n // K, K, n // K, K).sum(axis=(1, 3))  # noqa: E731

    # a star that was taken off: its light is in the low-resolution image only, 1.3" from source 1
    x_off, y_off, f_off = float(cat["x"][0]) + 13.3, float(cat["y"][0]) + 2.6, 800.0
    lo += add(x_off, y_off, f_off)
    # source 2 moved by 0.9" between the epochs: its low-resolution light is not where the detection image has it
    dx = 9.0
    lo += add(cat["x"][1] + dx, cat["y"][1], cat["truth"][1]) - add(cat["x"][1], cat["y"][1], cat["truth"][1])
    fits.writeto(tmp_path / "lo.fits", lo.astype(np.float32), hdr_lo, overwrite=True)

    cat["point_source"] = np.arange(len(cat)) == 1
    cat["x_point"], cat["y_point"] = cat["x"] + np.where(cat["point_source"], dx, 0.0), cat["y"]
    star = Table({"id": [100], "x": [x_off], "y": [y_off], "ra": [cat["ra"][0]], "dec": [cat["dec"][0]], "truth": [f_off],
                  "point_source": [True], "x_point": [x_off], "y_point": [y_off]})
    vstack([cat, star]).write(tmp_path / "cat.fits", overwrite=True)

    pipe = pipeline.Pipeline.from_config(str(path))
    pipe.run_all()
    t = pipe.table
    flux = {int(i): float(f) for i, f in zip(t["id"], t[[c for c in t.colnames if c.startswith("flux") and c.endswith("total")][0]])}
    truth = {int(i): float(f) for i, f in zip(cat["id"], cat["truth"])} | {100: f_off}
    ratio = {i: flux[i] / truth[i] for i in truth}
    assert all(abs(r - 1) < 0.02 for r in ratio.values()), ratio


def _star_mock(tmp_path, **fit):
    """The mock with a star taken off the detection image (id 100) and one that moved by 0.9" (id 2), flagged in ``gaia``."""
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    n, dx = fits.getdata(tmp_path / "hi_sci.fits").shape[0], 9.0
    lo, hdr = fits.getdata(tmp_path / "lo.fits").astype(float), fits.getheader(tmp_path / "lo.fits")
    light = lambda x, y, f: f * _gauss(n, 1.2 / S_HI, x, y).reshape(n // K, K, n // K, K).sum(axis=(1, 3))  # noqa: E731
    x_off, y_off = float(cat["x"][0]) + 13.3, float(cat["y"][0]) + 2.6
    lo += light(x_off, y_off, 800.0) + light(cat["x"][1] + dx, cat["y"][1], cat["truth"][1]) - light(*cat["x", "y", "truth"][1])
    fits.writeto(tmp_path / "lo.fits", lo.astype(np.float32), hdr, overwrite=True)
    star = Table({"id": [100], "x": [x_off], "y": [y_off], "ra": [cat["ra"][0]], "dec": [cat["dec"][0]], "truth": [800.0]})
    cat = vstack([cat, star])
    cat["gaia"] = np.where(cat["id"] == 100, 2, np.where(cat["id"] == 2, 1, 0))  # two kinds of star
    cat["x_epoch"] = np.where(cat["id"] == 2, cat["x"] + dx, np.nan)  # no motion known for id 100: x, y
    cat["y_epoch"] = np.where(cat["id"] == 2, cat["y"], np.nan)
    cat.write(tmp_path / "cat.fits", overwrite=True)
    config = json.loads(path.read_text())
    config["fit"] = {**config.get("fit", {}), **fit}
    path.write_text(json.dumps(config))
    return path, cat


def _flux(table):
    name = next(c for c in table.colnames if c.startswith("flux") and c.endswith("total"))
    return {int(i): float(f) for i, f in zip(table["id"], table[name])}


STARS = {"star_column": "gaia", "star_values": [1, 2], "star_position_columns": ["x_epoch", "y_epoch"]}


def test_stars_of_a_configured_column_are_fitted_as_points(tmp_path):
    path, cat = _star_mock(tmp_path, fit_stars_as_points=True, **STARS)
    pipe = pipeline.Pipeline.from_config(str(path))
    pipe.run_all()
    flux = _flux(pipe.table)
    ratio = {int(r["id"]): flux[int(r["id"])] / r["truth"] for r in cat}
    assert all(abs(r - 1) < 0.02 for r in ratio.values()), ratio
    assert set(pipe.table["id"][pipe.table["point_source"]]) == {2, 100}  # the table names them, and holds every source
    assert len(pipe.table) == len(cat)


def test_a_star_column_alone_changes_nothing(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    tables = []
    for sub, fit in (("a", {}), ("b", STARS)):
        path, _ = _star_mock(tmp_path / sub, **fit)
        pipe = pipeline.Pipeline.from_config(str(path))
        pipe.run_all()
        tables.append(pipe.table)
    assert "point_source" not in tables[1].colnames
    np.testing.assert_array_equal(list(_flux(tables[0]).values()), list(_flux(tables[1]).values()))


def test_a_missing_star_column_stops_before_the_maps(tmp_path, monkeypatch):
    path, _ = _star_mock(tmp_path, fit_stars_as_points=True)  # flag_star, which the catalog lacks
    monkeypatch.setattr(pipeline.Pipeline, "_ensure_maps", lambda self: pytest.fail("maps were built"))
    with pytest.raises(ValueError, match="flag_star"):
        pipeline.Pipeline.from_config(str(path)).run()


def test_each_star_takes_the_psf_of_its_region():
    n, wcs = 200, _wcs(200, S_HI)
    left, right = (_gauss(31, w, 15, 15) for w in (2.5, 6.0))
    x, y = np.array([50.0, 150.0]), np.array([100.0, 100.0])
    ra, _ = wcs.all_pix2world([-50, 100, 250], [100] * 3, 0)
    d0, d1 = -52.7, -52.5
    regions = gpd.GeoDataFrame(
        {"psf_key": [0, 1]}, geometry=[box(ra[1], d0, ra[0], d1), box(ra[2], d0, ra[1], d1)], crs="EPSG:4326"
    )
    psf_map = PSFRegionMap(regions=regions, psfs=np.array([left, right]))
    cat = Table({"id": [1, 2], "x": x, "y": y, "flag_star": [1, 1]})
    image = np.zeros((n, n), np.float32)
    seg = np.zeros((n, n), np.int32)
    pipe = pipeline.Pipeline([image, image], seg, catalog=cat, psfs=[psf_map, None], wcs=[wcs, wcs])
    pipe.tmpls = Templates()
    pipe._set_point_sources(cat, FitConfig(fit_stars_as_points=True))
    peaks = [float(t.data.max()) for t in pipe.tmpls.templates]
    np.testing.assert_allclose(peaks, [left.max() / left.sum(), right.max() / right.sum()], rtol=1e-3)


def test_a_star_keeps_its_saturation_marks_and_one_off_the_image_its_template():
    image, seg = np.zeros((60, 60), np.float32), np.zeros((60, 60), np.int32)
    image[28:33, 28:33], seg[28:33, 28:33] = 1.0, 1
    cat = Table({"id": [1, 7], "x": [30.0, 500.0], "y": [30.0, 30.0], "flag_star": [1, 1]})
    pipe = pipeline.Pipeline([image, image], seg, catalog=cat, psfs=[_gauss(21, 3.0, 10, 10), None])
    pipe.tmpls = Templates()
    pipe.tmpls.extract_templates(image, seg, [(30.0, 30.0)], ids=[1], extend_mode="none")
    pipe.tmpls.templates[0].is_saturated, pipe.tmpls.templates[0].sat_group = True, 5
    pipe._set_point_sources(cat, FitConfig(fit_stars_as_points=True))
    star, = pipe.tmpls.templates
    assert star.is_star and star.is_saturated and star.sat_group == 5
    assert list(cat["point_source"]) == [True, False]
