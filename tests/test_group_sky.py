"""One sky level per scene, solved with the fluxes (FitConfig.fit_sky)."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from mophongo import group_sky, pipeline
from mophongo.fit import FitConfig
from mophongo.psf import PSF
from mophongo.scene_fitter import build_normal
from mophongo.templates import Templates
from test_image_psf import _mock, _wcs

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SHAPE = (400, 400)
FWHM = 14.0  # low-res FWHM [pix]: about one source per beam, no empty sky between them
SKY = -0.02  # per pixel: an image whose maker subtracted light of faint sources
NOISE = 0.02


def _field(halo: float = 0.0) -> tuple[np.ndarray, np.ndarray, Table, np.ndarray, np.ndarray]:
    """Crowded band: detection image, low-res image with sky SKY, catalog, fluxes, segmap."""
    rng = np.random.default_rng(5)
    g = (np.arange(18, 400, 14) + 0.0)
    x, y = (v.ravel() + rng.uniform(-2, 2, g.size**2) for v in np.meshgrid(g, g))
    flux = 10 ** rng.uniform(0.0, 2.0, x.size)
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    hi, lo, seg = np.zeros(SHAPE), np.full(SHAPE, SKY), np.zeros(SHAPE, np.int32)
    s_hi, s_lo = 3.0 / 2.3548, FWHM / 2.3548
    for i, (px, py, f) in enumerate(zip(x, y, flux), start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        hi += f * np.exp(-r2 / (2 * s_hi**2)) / (2 * np.pi * s_hi**2)
        lo += f * np.exp(-r2 / (2 * s_lo**2)) / (2 * np.pi * s_lo**2)
        seg[r2 < 16] = i
    lo += halo * (np.hypot(xx - 100, yy - 100) < 45)  # light without a template
    lo += rng.normal(0, NOISE, SHAPE)
    return hi, lo, Table({"id": np.arange(1, x.size + 1), "x": x, "y": y}), flux, seg


def _run(fit_sky: bool, halo: float = 0.0) -> tuple[np.ndarray, pipeline.Pipeline, np.ndarray]:
    hi, lo, cat, flux, seg = _field(halo)
    image = lo.copy()
    kernel = PSF.gaussian(61, fwhm=float(np.sqrt(FWHM**2 - 9.0))).array
    table, _res, pipe = pipeline.run(
        [hi, image], seg, catalog=cat, weights=[np.ones(SHAPE), np.full(SHAPE, NOISE**-2)],
        kernels=[None, kernel / kernel.sum()],
        psfs=[PSF.gaussian(61, fwhm=3.0).array, PSF.gaussian(61, fwhm=FWHM).array],
        config=FitConfig(fit_method="lls", fit_astrometry_niter=0, fit_astrometry_joint=False,
                         fit_sky=fit_sky, scene_minimum_anchors=10, scene_max_size=250),
    )
    assert np.array_equal(image, lo)  # the caller's image is not changed
    inner = (np.abs(cat["x"] - 200) < 140) & (np.abs(cat["y"] - 200) < 140)
    return np.asarray(table["flux_1"]) - flux, pipe, np.asarray(inner)


def test_free_sky_removes_the_constant_flux_offset() -> None:
    """A sky of SKY per pixel makes every flux low by the same amount; with fit_sky it does not."""
    off, _, inner = _run(False)
    on, pipe, _ = _run(True)
    assert np.median(off[inner]) < -3
    assert abs(np.median(on[inner])) < 0.5
    level = np.array([s.sky for s in pipe.scenes])
    assert len(level) > 2 and np.median(np.abs(level - SKY)) < 0.15 * abs(SKY)


@pytest.mark.parametrize("sources_outside, sky", [(False, SKY), (True, 8 * SKY)])
def test_margin_without_templates_does_not_move_the_sky(sources_outside: bool, sky: float) -> None:
    """A trial patch: templates inside a circle only, in a frame that goes on, with or without sources."""
    hi, lo, cat, flux, seg = _field()
    r = np.hypot(cat["x"] - 200, cat["y"] - 200)
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    if not sources_outside:
        for px, py, f in zip(cat["x"][r >= 140], cat["y"][r >= 140], flux[r >= 140]):
            s2 = (FWHM / 2.3548) ** 2
            lo -= f * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * s2)) / (2 * np.pi * s2)
    lo += sky - SKY
    kernel = PSF.gaussian(61, fwhm=float(np.sqrt(FWHM**2 - 9.0))).array
    table, _res, pipe = pipeline.run(
        [hi, lo], seg, catalog=cat[r < 140], weights=[np.ones(SHAPE), np.full(SHAPE, NOISE**-2)],
        kernels=[None, kernel / kernel.sum()],
        psfs=[PSF.gaussian(61, fwhm=3.0).array, PSF.gaussian(61, fwhm=FWHM).array],
        config=FitConfig(fit_method="lls", fit_astrometry_niter=0, fit_astrometry_joint=False,
                         fit_sky=True, scene_minimum_anchors=10, scene_max_size=250),
    )
    inner = np.asarray(r[r < 140] < 95)
    off = (np.asarray(table["flux_1"]) - flux[r < 140])[inner]
    assert abs(np.median(off)) < 0.8 * np.median(np.asarray(table["err_1"])[inner])
    assert max(abs(s.sky - sky) for s in pipe.scenes) < 0.15 * abs(SKY)


@pytest.mark.parametrize("x, y", [
    ([205.0, 225.0, 215.0], [205.0, 205.0, 225.0]),  # three close sources in one block
    (list(np.linspace(40, 360, 12)), list(200 + 4 * np.cos(np.arange(12.0)))),  # a strip 0.6 FWHM wide
], ids=["three close sources", "strip"])
def test_templates_that_enclose_no_block_center_still_get_a_sky(
    x: list[float], y: list[float], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """A tile with few sources, sky blocks of 50 px (3.6 FWHM, as in WISE): all blocks are used."""
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    hi, lo, seg = np.zeros(SHAPE), np.full(SHAPE, SKY), np.zeros(SHAPE, np.int32)
    for i, (px, py) in enumerate(zip(x, y), start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        for im, s in ((hi, 3.0 / 2.3548), (lo, FWHM / 2.3548)):
            im += 50 * np.exp(-r2 / (2 * s**2)) / (2 * np.pi * s**2)
        seg[r2 < 16] = i
    lo += np.random.default_rng(1).normal(0, NOISE, SHAPE)
    fit = group_sky.fit_group_sky
    monkeypatch.setattr(group_sky, "fit_group_sky", lambda *a: fit(*a[:-1], 50))
    kernel = PSF.gaussian(61, fwhm=float(np.sqrt(FWHM**2 - 9.0))).array
    with caplog.at_level(logging.WARNING, logger="mophongo.group_sky"):
        table, _res, pipe = pipeline.run(
            [hi, lo], seg, catalog=Table({"id": np.arange(1, len(x) + 1), "x": x, "y": y}),
            weights=[np.ones(SHAPE), np.full(SHAPE, NOISE**-2)], kernels=[None, kernel / kernel.sum()],
            psfs=[PSF.gaussian(61, fwhm=3.0).array, PSF.gaussian(61, fwhm=FWHM).array],
            config=FitConfig(fit_method="lls", fit_astrometry_niter=0, fit_astrometry_joint=False, fit_sky=True),
        )
    assert max(abs(s.sky - SKY) for s in pipe.scenes) < 0.05 * abs(SKY)
    assert abs(np.median((np.asarray(table["flux_1"]) - 50) / np.asarray(table["err_1"]))) < 1.5
    assert "all blocks used" in caplog.text


def test_most_templates_in_the_blocks_left_out() -> None:
    """Templates without data in the blocks that remain do not make the solve singular."""
    corner = np.array([(dx, dy) for dx in (30, 45, 60) for dy in (30, 45, 60)], float)
    xy = np.r_[[(200.0, 200.0), (170.0, 230.0)],
               np.concatenate([np.where([a, b], 400 - corner, corner) for a in (0, 1) for b in (0, 1)])]
    yy, xx = np.mgrid[: SHAPE[0], : SHAPE[1]]
    hi, seg = np.zeros(SHAPE), np.zeros(SHAPE, np.int32)
    for i, (px, py) in enumerate(xy, start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        hi += 50 * np.exp(-r2 / 8)
        seg[r2 < 25] = i
    ts = list(Templates.from_image(hi, seg, [tuple(p) for p in xy]))
    lo, w = hi + SKY + np.random.default_rng(1).normal(0, NOISE, SHAPE), np.full(SHAPE, NOISE**-2)
    ata, atb, _ = build_normal(ts, lo, w)
    sky, _ = group_sky.fit_group_sky(ts, np.ones(len(ts), int), lo, w, (ata, atb), 50)
    assert abs(sky.level[0] - SKY) < 0.05 * abs(SKY)


def test_light_without_a_template_is_not_taken_for_sky(monkeypatch: pytest.MonkeyPatch) -> None:
    """A halo five times brighter than the sky error covers 4% of the field: its blocks are left out."""
    def worst() -> float:
        return max(abs(s.sky - SKY) for s in _run(True, halo=0.1)[1].scenes)

    clipped = worst()
    monkeypatch.setattr(group_sky, "CLIP_SIGMA", np.inf)
    assert clipped < 0.5 * abs(SKY) < worst()


def test_block_sums_equal_pixel_sums() -> None:
    """The block bookkeeping reproduces the sums over full-size model images."""
    hi, lo, cat, _, seg = _field()
    tmpls = Templates.from_image(hi, seg, list(zip(cat["x"], cat["y"])))
    ts = list(tmpls)[:40]
    w = np.random.default_rng(1).uniform(0.5, 2.0, SHAPE)
    tw = group_sky.template_block_sums(ts, w, 24)
    for j in (0, 17, 39):
        full = np.zeros(SHAPE)
        full[ts[j].slices_original] = ts[j].data[ts[j].slices_cutout]
        np.testing.assert_allclose(tw[j].toarray().ravel(), group_sky._block_sums(w, 24, full).ravel(), rtol=1e-6)


def test_sky_map_subtraction_and_restore(tmp_path: Path) -> None:
    """The change of ATb belongs to the subtracted image, and a written sky restores exactly."""
    hi, lo, cat, _, seg = _field()
    ts = list(Templates.from_image(hi, seg, list(zip(cat["x"], cat["y"]))))
    w = np.full(SHAPE, NOISE**-2)
    ata, atb, _ = build_normal(ts, lo, w)
    labels = 1 + (np.asarray(cat["x"]) > 200).astype(int)
    sky, db = group_sky.fit_group_sky(ts, labels, lo, w, (ata, atb), 24)
    sub = lo.copy()
    sky.subtract_from(sub)
    np.testing.assert_allclose(build_normal(ts, sub, w)[1], atb - db, rtol=1e-6, atol=1e-6 * np.abs(atb).max())
    sky.write(tmp_path / "sky.fits")
    again = lo.copy()
    group_sky.read_sky_map(tmp_path / "sky.fits").subtract_from(again)
    np.testing.assert_array_equal(again, sub)


def test_levels_equal_the_full_solve_with_one_factorization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Levels and errors are those of fluxes and levels solved as one system; the flux matrix is factored once."""
    hi, _, cat, _, seg = _field()
    ts = list(Templates.from_image(hi, seg, list(zip(cat["x"], cat["y"]))))
    lo = hi + SKY + np.random.default_rng(1).normal(0, NOISE, SHAPE)
    lo[80:130, 80:130] += 0.1  # light without a template: its blocks are left out
    w, block = np.full(SHAPE, NOISE**-2), 16
    ata, atb, _ = build_normal(ts, lo, w)
    tw = group_sky.template_block_sums(ts, w, block)
    ww, dw = group_sky._block_sums(w, block), group_sky._block_sums(w, block, lo)
    group = np.repeat([[0] * 12 + [1] * 13], 25, axis=0)
    group[:, 0] = 2  # a third level, on blocks that may not be used below
    allowed = np.where(group == 2, -1, group)
    solve, sizes = group_sky.splu, []
    monkeypatch.setattr(group_sky, "splu", lambda m, **kw: sizes.append(m.shape[0]) or solve(m, **kw))
    monkeypatch.setattr(group_sky, "MAX_CHANGED", -1.0)  # all MAX_ITER passes: the levels have settled
    level, err, used = group_sky.solve_levels(ata, atb, tw, dw, ww, allowed, 3, ridge=1e-6)
    assert sizes == [len(ts)]
    assert 0 < np.count_nonzero(~used & (allowed >= 0)) < 0.5 * used.size
    assert np.isnan(err[2]) and level[2] == np.median(level[:2])  # no block: the median, no error
    # reference: one dense system, blocks left out held at the level found
    held = np.where((allowed >= 0) & ~used, level[np.maximum(allowed, 0)], 0.0).ravel()
    pick = np.stack([(used & (allowed == i)).ravel() for i in (0, 1)], axis=1).astype(float)
    c = tw @ pick
    full = np.block([[ata.toarray() + 1e-6 * np.eye(len(ts)), c], [c.T, np.diag(pick.T @ ww.ravel())]])
    x = np.linalg.solve(full, np.r_[atb - tw @ held, pick.T @ dw.ravel()])
    np.testing.assert_allclose(level[:2], x[-2:], rtol=1e-6)
    np.testing.assert_allclose(err[:2], np.sqrt(np.diag(np.linalg.inv(full))[-2:]), rtol=1e-6)


def test_off_in_the_python_api() -> None:
    """A bare FitConfig, on images the caller prepared, fits no sky."""
    assert FitConfig().fit_sky is False
    _, pipe, _ = _run(False)
    assert getattr(pipe, "group_sky", None) is None and all(s.sky is None for s in pipe.scenes)


def _config_run(path: Path, **fit: bool) -> pipeline.Pipeline:
    """Run the config at ``path`` with ``fit`` added to its fit block."""
    cfg = json.loads(path.read_text())
    cfg["fit"].update(fit)
    cfg["psf"]["ee_anchor"] = "none"  # a photometry pass would anchor the mock PSF anew
    path.write_text(json.dumps(cfg))
    return pipeline.Pipeline.from_config(path).run_all()


def test_config_runs_fit_the_sky_and_restore_it(tmp_path: Path) -> None:
    """A run config without fit_sky fits the sky; a photometry pass finds it again."""
    path = _mock(tmp_path)
    first = _config_run(path)
    assert first.config.fit_sky and first.f_sky.exists()
    scenes = Table.read(first.out_dir / "imgpsf_scene_catalog.csv", format="ascii.csv")
    assert np.all(np.abs(scenes["sky"]) < 5 * scenes["sky_err"] + 0.02)  # the mock has no sky
    again = pipeline.Pipeline.from_config(path).rerun_photometry()
    for col in ("ap_flux_obs_1", "ap_flux_1"):
        np.testing.assert_allclose(again.table[col], first.table[col], rtol=1e-4)


@pytest.mark.parametrize("fit_sky", [True, False])
def test_trial_residual_is_image_minus_model_in_the_whole_frame(tmp_path: Path, fit_sky: bool) -> None:
    """A trial run subtracts in its own box only: nothing outside the box is left out."""
    path = _mock(tmp_path, n_lo=100)
    cfg = json.loads(path.read_text())
    cfg["trial"] = {"center": [float(v) for v in _wcs(100, 0.6).wcs_pix2world(69.9, 47.04, 0)], "radius": 0.31, "margin": 0.0}
    path.write_text(json.dumps(cfg))
    pipe = _config_run(path, fit_sky=fit_sky)
    image, model = pipe.images[1], np.zeros(pipe.images[1].shape, dtype=">f4")
    for s in pipe.scenes:
        model[s.bbox[0]: s.bbox[1] + 1, s.bbox[2]: s.bbox[3] + 1] += s.model_image()
    np.testing.assert_array_equal(pipe.residuals[0], image - model)
    y0, y1, x0, x1 = pipe._residual_box(pipe.scenes, 6)
    assert (y1 - y0) * (x1 - x0) < 0.5 * image.size
    b = 6 * np.array(pipe.trial_box_lo)
    outside = np.ones(image.shape, bool)
    outside[b[0]: b[1], b[2]: b[3]] = False
    assert np.any(model[outside])  # a source at the edge: its template reaches beyond the box


def test_the_sky_is_subtracted_once_per_image(tmp_path: Path) -> None:
    """Photometry passes in the process of the fit, or repeated on one object, see the image of the fit."""
    path = _mock(tmp_path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "save_stamps": True}))  # a pass after the fit reads them
    first = _config_run(path)
    assert np.abs(first.group_sky.map).max() > 0
    image, obs = first.images[1].copy(), np.array(first.table["ap_flux_obs_1"])
    loaded = pipeline.Pipeline.from_config(path)
    for pipe in (first, loaded, loaded):  # as `mophongo run cfg.json all phot`, then two passes on one object
        pipe.rerun_photometry()
        np.testing.assert_array_equal(pipe.images[1], image)
        np.testing.assert_allclose(pipe.table["ap_flux_obs_1"], obs, rtol=1e-6)
    np.testing.assert_array_equal(loaded.load_data().load_fit().images[1], image)  # new data: subtracted again


def test_fits_without_a_sky_file_keep_the_background_map(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """A fit from before the option (no fit_sky in its config, no sky file) is restored as it was made."""
    path = _mock(tmp_path)
    old = _config_run(path, fit_sky=False)
    assert not old.f_sky.exists()
    cfg = json.loads(path.read_text())
    del cfg["fit"]["fit_sky"]
    path.write_text(json.dumps(cfg))
    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        again = pipeline.Pipeline.from_config(path).rerun_photometry()
    assert "subtracted the background map" in caplog.text
    np.testing.assert_allclose(again.table["ap_flux_obs_1"], old.table["ap_flux_obs_1"], rtol=1e-4)


def test_tracked_product_configs_keep_the_background_map() -> None:
    """MINERVA and Abell 2744 products are made with the map: their configs say so, whatever the default."""
    files = subprocess.run(["git", "ls-files", "*.json"], cwd=EXAMPLES, capture_output=True, text=True).stdout.split()
    if not files:
        pytest.skip("no git checkout")
    n = 0
    for f in files:
        lines = (EXAMPLES / f).read_text().splitlines()
        cfg = json.loads("\n".join(ln for ln in lines if not ln.lstrip().startswith("#")))
        if "sci_lo" in cfg and not cfg["name"].startswith("<"):  # not the template of defaults
            assert cfg["fit"].get("fit_sky") is False, f
            n += 1
    assert n > 80
