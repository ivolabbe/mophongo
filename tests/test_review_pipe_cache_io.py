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
