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
from test_image_psf import _mock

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
