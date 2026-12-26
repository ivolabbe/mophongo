"""Small defects of pipeline.py found in the review of 2026-12-25, one test per defect."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.templates import Template
from test_image_psf import _mock


def _config(path, *, fit: dict | None = None, **top) -> str:
    """Change keys of the run config that ``_mock`` wrote; ``fit`` is merged into its fit block."""
    cfg = json.loads(path.read_text())
    cfg["fit"].update(fit or {})
    cfg.update(top)
    path.write_text(json.dumps(cfg))
    return str(path)


def _messages(caplog, level: int = logging.WARNING) -> str:
    return "\n".join(r.getMessage() for r in caplog.records if r.levelno >= level)


def _write_plus_one_row(path) -> None:
    """Repeat the last row of an image, header unchanged."""
    data, header = fits.getdata(path, header=True)
    fits.writeto(path, np.vstack([data, data[-1:]]), header, overwrite=True)


def test_psf_size_cards_use_the_scale_of_the_stamps(tmp_path):
    """PSFSZ and RCIRC are the side and the inscribed radius of the lo-res stamps, which are on the
    detection grid: 0.1", not the 0.6" of the fitted band. The same after a photometry pass."""
    cfg = _config(_mock(tmp_path))
    pipe = pipeline.Pipeline.from_config(cfg)
    pipe.run_all()
    side = pipe.prm_lo.psfs.shape[-1] * pipe.prm_lo.pscale
    assert pipe.table.meta["PSFSZ1"][0] == pytest.approx(side)
    assert pipe.table.meta["RCIRC1"][0] == pytest.approx(side / 2)
    again = pipeline.Pipeline.from_config(cfg).rerun_photometry()
    assert again.table.meta["PSFSZ1"][0] == pytest.approx(side, rel=1e-5)
    assert again.table.meta["RCIRC1"][0] == pytest.approx(side / 2, rel=1e-5)


def test_integer_bad_value_keeps_float_columns(tmp_path):
    """``"bad_value": -99`` in a JSON config is an int; the columns made from it must stay float."""
    pipe = pipeline.Pipeline.from_config(_config(_mock(tmp_path), fit={"bad_value": -99}))
    table, _ = pipe.run()
    for col in ("flux_1", "err_1", "flux_1_total", "throughput_1", "ap_flux_1", "cor_1"):
        assert table[col].dtype.kind == "f", col
    assert np.any(np.asarray(table["flux_1"]) % 1 != 0)


def test_nonpositive_kron_flux_gives_no_total_correction(tmp_path, caplog):
    """Rebuilt from the Kron columns, a flux <= 0 is no total: totcor_cat and est3 stay unset."""
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    cat["f_kron"], cat["f_aper"], cat["r_kron"] = 150.0, 100.0, 0.6
    cat["f_kron"][:2] = [-5.0, 0.0]
    cat.write(tmp_path / "cat.fits", overwrite=True)
    phot = {"kron_flux_col": "f_kron", "aper_flux_col": "f_aper", "kron_radius_col": "r_kron"}
    pipe = pipeline.Pipeline.from_config(_config(path, fit={"phot": phot}))
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        table, _ = pipe.run()
    for col in ("totcor_cat", "ap_flux_est3_1", "ap_flux_cat_1"):
        assert np.all(np.isnan(table[col][:2])), col
        assert np.all(table[col][2:] > 0), col
    assert "2 of 12 sources" in _messages(caplog)
    assert "2 'f_kron' <= 0 or empty" in _messages(caplog)


@pytest.mark.parametrize("second", [0.86886, np.nan])
def test_missing_ee_is_counted_not_guessed_from_the_value(caplog, second):
    """With one PSF for the field every ee_psf_lo equals the filter mean; that is not a fallback."""
    pipe = object.__new__(pipeline.Pipeline)
    pipe.config = FitConfig()
    parent = np.zeros((60, 60), np.float32)
    templates = []
    for i, ee in ((1, 0.86886), (2, second)):
        t = Template(parent, (20.0 * i, 20.0), (11, 11), label=i)
        t.ee_psf_lo = ee
        templates.append(t)
    cat = Table({"id": [1, 2], "x": [20.0, 40.0], "y": [20.0, 20.0]})
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        pipe._update_catalog_with_fluxes(cat, templates, np.ones(2), np.ones(2), np.ones(2), 0.86886, 1)
    if np.isfinite(second):
        assert "no finite ee_psf_lo" not in _messages(caplog)
    else:
        assert "1 of 2 templates have no finite ee_psf_lo" in _messages(caplog)


def test_missing_psf_map_is_named_when_the_aperture_falls_back(tmp_path, caplog):
    """Without the lo-res PSF map the aperture is a fixed circle: warn how many sources, and the remedy."""
    cfg = _config(_mock(tmp_path))
    pipeline.Pipeline.from_config(cfg).run_all()
    pipe = pipeline.Pipeline.from_config(cfg)
    pipe.load_data(kernels=False)
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        pipe.rerun_photometry()
    text = _messages(caplog)
    assert "12 of 12 sources (100.0%)" in text
    assert "aperture_ee=0.5" in text
    assert "psfs phot" in text


@pytest.mark.parametrize("fit_sky", [False, True])
def test_phot_after_all_in_one_process_without_stamps(tmp_path, fit_sky):
    """run() releases the detection weight; the pass takes the fitted templates still in memory,
    and the image, from which the run has already subtracted the fitted sky."""
    path = _mock(tmp_path)
    with fits.open(tmp_path / "lo.fits", mode="update") as hdul:
        hdul[0].data += np.linspace(0, 2, 40, dtype=np.float32)  # sky of up to 40 times the noise
    pipeline.main([_config(path, fit={"fit_sky": fit_sky}), "all", "phot"])
    fit = Table.read(tmp_path / "out" / "imgpsf_fit_table.v1.fits", hdu=1)
    redone = Table.read(tmp_path / "out" / "imgpsf_fit_table.fits", hdu=1)
    for col in ("flux_1", "flux_1_total", "ap_flux_1", "ap_err_1", "ap_flux_corr_1", "ap_flux_obs_1"):
        np.testing.assert_allclose(redone[col], fit[col], rtol=1e-5, err_msg=col)


def test_load_then_phot_on_a_fit_without_sky_file(tmp_path):
    """A fit from before fit_sky has no sky file; ``load phot`` must do what ``phot`` alone does."""
    path = _mock(tmp_path)
    pipeline.Pipeline.from_config(_config(path, fit={"fit_sky": False}, save_stamps=True)).run_all()
    cfg = _config(path, fit={"fit_sky": True})
    alone = pipeline.Pipeline.from_config(cfg).rerun_photometry()
    pipe = pipeline.Pipeline.from_config(cfg).load_data()
    pipe.config.phot.aperture_diam = 2.0  # a setting changed after the load is kept
    pipe.rerun_photometry()
    np.testing.assert_array_equal(pipe.images[1], alone.images[1])
    assert np.allclose(pipe.table["aper_1"], 2.0)


def test_downsample_masks_and_apertures_are_on_the_fit_grid(tmp_path):
    """With ``multi_resolution_method: downsample`` the fit grid is the native one, 6 x coarser here.

    The sources are isolated: no other segment is in an aperture, so ap_res is the whole residual
    sum. The catalog aperture asked for is the one measured in.
    """
    fit = {"multi_resolution_method": "downsample", "fit_sky": False,
           "phot": {"aperture_catalog": 1.6}}
    pipe = pipeline.Pipeline.from_config(_config(_mock(tmp_path), fit=fit))
    table, residuals = pipe.run()
    assert residuals[0].shape == (40, 40)
    np.testing.assert_allclose(table["aper_1"], 1.6, rtol=1e-3)
    np.testing.assert_allclose(
        table["ap_res_1"], table["ap_flux_1"] - table["ap_model_1"], atol=1e-3)


def test_downsample_masks_a_neighbor_segment(tmp_path):
    """The neighbor's segment is still left out of the residual sum on the native grid."""
    fit = {"multi_resolution_method": "downsample", "fit_sky": False,
           "phot": {"aperture_catalog": 4.0}}
    pipe = pipeline.Pipeline.from_config(_config(_mock(tmp_path), fit=fit))
    table, residuals = pipe.run()
    seg = pipe.segmap[3::6, 3::6]
    yy, xx = np.mgrid[:40, :40]
    checked = 0
    for row in table:
        x, y = (row["x"] - 2.5) / 6, (row["y"] - 2.5) / 6
        disk = np.hypot(xx - x, yy - y) < 4.0 / 2 / 0.6 + 1
        others = disk & (seg != 0) & (seg != row["id"])
        differs = abs(row["ap_res_1"] - (row["ap_flux_1"] - row["ap_model_1"])) > 1e-3
        if differs:
            assert others.any()
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("psf_scale", [0.05, 0.6])
def test_fwhm_fallback_aperture_has_the_documented_diameter(tmp_path, psf_scale):
    """Without a diameter and an encircled energy the diameter is 1.5 x FWHM (1.2" here), also when
    the PSF stamps are not on the grid of the fit."""
    path = _mock(tmp_path, lo_psf_scale=psf_scale)
    pipe = pipeline.Pipeline.from_config(_config(path, fit={"phot": {"aperture_ee": None}}))
    table, _ = pipe.run()
    np.testing.assert_allclose(table["aper_1"], 1.5 * 1.2, rtol=0.03)


@pytest.mark.parametrize("bad", [0.0, np.nan])
def test_refresh_totals_falls_back_to_the_filter_mean(tmp_path, monkeypatch, caplog, bad):
    """A PSF stamp without a finite positive sum: the pass uses the filter mean, as the fit does."""
    cfg = _config(_mock(tmp_path))
    pipe = pipeline.Pipeline.from_config(cfg)
    pipe.run_all()
    again = pipeline.Pipeline.from_config(cfg)
    monkeypatch.setattr(pipeline.PSFRegionMap, "get_ee_box", lambda self, ra, dec: bad)
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        again.rerun_photometry()
    np.testing.assert_allclose(again.table["flux_1_total"], pipe.table["flux_1_total"], rtol=1e-5)
    np.testing.assert_allclose(again.table["err_1_total"], pipe.table["err_1_total"], rtol=1e-5)
    assert "12 of 12 templates" in _messages(caplog)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_nonfinite_detection_pixels_become_zero(tmp_path, value):
    """An infinite pixel became 3.4e38 and made its source's template a single pixel."""
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    y, x = int(cat["y"][0]) + 2, int(cat["x"][0])
    with fits.open(tmp_path / "hi_sci.fits", mode="update") as hdul:
        hdul[0].data[y, x] = value
    pipe = pipeline.Pipeline.from_config(_config(path)).load_data(kernels=False)
    assert pipe.images[0][y, x] == 0
    assert pipe.weights[0][y, x] == 0


@pytest.mark.parametrize("key, name", [
    ("segmap", "seg.fits"), ("wht_lo", "lo_rms.fits"), ("wht_hi", "hi_wht.fits")])
def test_map_of_another_shape_is_refused_by_name(tmp_path, key, name):
    """A segmap or weight map with one row more than its mosaic stops the load and is named."""
    path = _mock(tmp_path)
    _write_plus_one_row(tmp_path / name)
    with pytest.raises(ValueError, match=rf"{key}.*{name}"):
        pipeline.Pipeline.from_config(_config(path)).load_data(kernels=False)


def test_segmap_with_another_origin_is_reported(tmp_path, caplog):
    """The shape agrees and the header says the segmap starts two pixels away: warn, do not stop."""
    path = _mock(tmp_path)
    fits.setval(tmp_path / "seg.fits", "CRPIX2", value=fits.getval(tmp_path / "seg.fits", "CRPIX2") + 2)
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        pipeline.Pipeline.from_config(_config(path)).load_data(kernels=False)
    assert "segmap seg.fits: its WCS is 2.0 pixels off that of sci_hi" in _messages(caplog)
