"""Regression tests for the pipe-cache-io findings of the 2026-12-06 review.

The repair cache, a fit restored from its products, the photometry-only pass
and repeated runs in ``src/mophongo/pipeline.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import mophongo.utils as mutils
from mophongo.fit import FitConfig
from mophongo.pipeline import Pipeline, RunConfig, _apply_repair_patches
from utils import make_simple_data

REQUIRED = {
    "name": "review", "out_dir": "out", "sci_hi": "hi.fits",
    "segmap": "seg.fits", "catalog": "cat.fits", "sci_lo": "lo.fits",
    "wht_lo": "wht.fits", "csv_hi": "hi_wcs.csv", "csv_lo": "lo_wcs.csv",
}


def _config_pipeline(tmp_path: Path) -> Pipeline:
    """A config-driven Pipeline whose inputs are never read."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps({**REQUIRED, "out_dir": str(tmp_path / "out")}))
    return Pipeline.from_config(path)


def _mock_factory(root: Path) -> Callable[..., Pipeline]:
    """Fresh pipelines on one small mock, with a run config and out_dir.

    The images are passed as arrays; only ``sci_hi`` exists on disk, for the
    residual header that write_outputs copies.
    """
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=12, nsrc=12, size=101, ndilate=2, peak_snr=5.0)
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    w0 = WCS(naxis=2)
    w0.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w0.wcs.crval = [150.0, 2.0]
    w0.wcs.crpix = [51, 51]
    w0.wcs.cdelt = [-0.04 / 3600, 0.04 / 3600]
    (root / "out").mkdir(parents=True)
    fits.writeto(root / "hi.fits", images[0], w0.to_header())

    def fresh(scale: float = 1.0, save_stamps: bool = True,
              scene_plots: bool = False) -> Pipeline:
        cfg = RunConfig(**{**REQUIRED, "name": "t", "out_dir": str(root / "out"),
                           "sci_hi": str(root / "hi.fits")},
                        scene_plots=scene_plots, save_stamps=save_stamps)
        pipe = Pipeline(
            [images[0].copy(), images[1] * scale], segmap, catalog=catalog,
            weights=[wht[0].copy(), wht[1] / scale**2], kernels=[None, kernel],
            psfs=psfs, wcs=[w0.deepcopy(), w0.deepcopy()],
            config=FitConfig(fit_astrometry_niter=0),
        )
        pipe.run_config = cfg
        pipe.out_dir = root / "out"
        return pipe

    return fresh


# --- F081 ---


def test_truncated_repair_cache_counts_as_absent(tmp_path: Path) -> None:
    """F081: a cache cut inside its table data is re-run, not a crash.

    Every band of a field shares one cache file, so a reader can meet it
    half-written; astropy then raises TypeError, which the guard missed.
    """
    pipe = _config_pipeline(tmp_path)
    n = 500
    sci0 = np.zeros((100, 100), np.float32)
    wht0 = np.ones_like(sci0)
    seg0 = np.zeros((100, 100), np.int32)
    cat = Table({"id": np.arange(1, n + 1), "FLAG_SATURATED_TMPL": np.arange(1, n + 1)})
    rep = {"sci": sci0.copy(), "wht": wht0.copy(), "segmap": seg0.copy(), "catalog": cat}
    rep["sci"][20:80, 20:80] = 5.0
    path, prov = tmp_path / "cache.fits", {"sci_hi": "x"}
    pipe._save_repair_cache(path, prov, sci0, wht0, seg0, rep, cat)

    def load(p: Path):
        fresh = Table({"id": np.arange(1, n + 1)})
        return pipe._load_repair_cache(p, prov, sci0.copy(), wht0, seg0.copy(), fresh)

    assert load(path) is not None  # an intact cache is applied
    full = path.read_bytes()
    cut = tmp_path / "cut.fits"
    for frac in (0.3, 0.6, 0.9):
        cut.write_bytes(full[: int(len(full) * frac)])
        assert load(cut) is None, frac


# --- F084 ---


def test_repair_cache_skips_pixels_that_stay_nan(tmp_path: Path) -> None:
    """F084: a pixel NaN before and after the repair is not a patch.

    ``NaN != NaN``, so every NaN pixel of the mosaic went into the cache as a
    changed pixel. A NaN the repair fills is still a change.
    """
    pipe = _config_pipeline(tmp_path)
    sci0 = np.zeros((64, 64), np.float32)
    sci0[:, :8] = np.nan  # outside the footprint: 512 pixels
    sci0[40, 40] = np.nan  # a hole inside a core that the repair fills
    wht0 = np.ones_like(sci0)
    wht0[:, :8] = np.nan
    seg0 = np.zeros((64, 64), np.int32)
    cat = Table({"id": [1], "FLAG_SATURATED_TMPL": [0]})
    rep = {"sci": sci0.copy(), "wht": wht0.copy(), "segmap": seg0.copy(), "catalog": cat}
    rep["sci"][30:33, 30:33] = 7.0
    rep["sci"][40, 40] = 3.0

    pipe._save_repair_cache(tmp_path / "cache.fits", {"sci_hi": "x"},
                            sci0, wht0, seg0, rep, cat)

    assert len(pipe._repair_patches) == 10
    # replayed onto the original mosaic, the patches give the repaired image
    sci, seg = sci0.copy(), seg0.copy()
    _apply_repair_patches(pipe._repair_patches, sci, seg)
    np.testing.assert_array_equal(sci, rep["sci"])


# --- F031 ---


def test_photometry_pass_refuses_stamps_of_an_earlier_fit(tmp_path: Path) -> None:
    """F031: stamps left by an earlier fit in the out_dir are refused.

    The stamps are written last and only with save_stamps, so a second fit
    that did not write them left the first fit's amplitudes to be paired
    with the second fit's residual and flux columns.
    """
    fresh = _mock_factory(tmp_path)
    a = fresh(1.0, save_stamps=True)
    a.run()
    a.write_outputs()
    b = fresh(3.0, save_stamps=False)
    b.run()
    b.write_outputs()
    assert (tmp_path / "out" / "t_stamps.h5").exists()  # fit A's

    with pytest.raises(ValueError, match="does not match"):
        fresh(3.0, save_stamps=False).rerun_photometry()


def test_photometry_pass_accepts_the_stamps_of_its_own_fit(tmp_path: Path) -> None:
    """F031 control: stamps and template table of one fit pass the check."""
    fresh = _mock_factory(tmp_path)
    a = fresh()
    a.run()
    a.write_outputs()

    redone = fresh().rerun_photometry()
    np.testing.assert_allclose(redone.table["ap_model_1"], a.table["ap_model_1"],
                               rtol=2e-5, atol=1e-6, equal_nan=True)


# --- F086 ---


def test_write_outputs_of_a_restored_fit_refuses_before_writing(tmp_path: Path) -> None:
    """F086: write_outputs after load_fit leaves the run's products intact.

    load_fit restores no scene objects; write_outputs rewrote the fit table
    without its SCENES extension and the templates table with id_scene 0,
    then failed with a TypeError on the scene loop.
    """
    fresh = _mock_factory(tmp_path)
    a = fresh()
    a.run()
    a.write_outputs()
    products = (a.f_fit_table, a.f_templates, a.f_residual)
    before = [p.read_bytes() for p in products]

    again = fresh()
    again.load_fit()
    with pytest.raises(RuntimeError, match="load_fit"):
        again.write_outputs()
    for p, data in zip(products, before):
        assert p.read_bytes() == data, p.name


# --- F137 ---


def test_scene_chi2_dof_does_not_depend_on_scene_plots(tmp_path: Path) -> None:
    """F137: chi2_dof is computed when no scene figures are drawn.

    With scene_plots off, run() dropped the scene weights before the scene
    tables were written, and every chi2_dof came out NaN.
    """
    chi2 = {}
    for plots in (True, False):
        pipe = _mock_factory(tmp_path / f"plots_{plots}")(scene_plots=plots)
        pipe.run()
        chi2[plots] = np.asarray(pipe._scene_fit_table()["chi2_dof"], float)

    assert np.isfinite(chi2[True]).all()
    np.testing.assert_array_equal(chi2[False], chi2[True])


# --- F088 ---


def test_second_run_returns_only_its_own_residual() -> None:
    """F088: run() starts a fresh residual list.

    It appended to the list of the previous run, so residuals[0] (and the
    model images and scene chi2 that read it) stayed on the first run.
    """
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=3, nsrc=8, size=101, peak_snr=5.0)
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    pipe = Pipeline([im.copy() for im in images], segmap, catalog=catalog,
                    weights=[w.copy() for w in wht], kernels=[None, kernel],
                    psfs=psfs, config=FitConfig(fit_astrometry_niter=0))
    _, first = pipe.run()
    first = first[0].copy()
    pipe.images[1] = pipe.images[1] * 2.0  # the second run fits other data

    _, residuals = pipe.run()

    assert len(residuals) == 1
    assert not np.array_equal(residuals[0], first)
