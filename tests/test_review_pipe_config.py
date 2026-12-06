"""Regression tests for the pipe-config findings of the 2026-12-06 review.

Config validation, the nested-grid checks and the version string in
``src/mophongo/pipeline.py``.
"""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import mophongo.pipeline as pl
from mophongo.fit import FitConfig
from mophongo.pipeline import Pipeline, RunConfig

REQUIRED = {
    "name": "review", "out_dir": "out", "sci_hi": "hi.fits",
    "segmap": "seg.fits", "catalog": "cat.fits", "sci_lo": "lo.fits",
    "wht_lo": "wht.fits", "csv_hi": "hi_wcs.csv", "csv_lo": "lo_wcs.csv",
}


def _write_run(tmp_path: Path, **extra) -> Path:
    """A minimal run config file under ``tmp_path``."""
    path = tmp_path / "run.json"
    path.write_text(json.dumps(
        {**REQUIRED, "out_dir": str(tmp_path / "out"), **extra}))
    return path


# --- F133 ---


def test_trial_with_misspelled_radius_raises() -> None:
    """F133: an unknown trial key raises, even when no radius was read.

    A missing radius returned None (a full-field run) before the unknown-key
    check, so ``"raduis"`` silently turned a trial into a full-field run.
    """
    cfg = RunConfig(**REQUIRED, trial={"center": [150.0, 2.0], "raduis": 1.5})
    with pytest.raises(ValueError, match="unknown trial keys"):
        cfg.trial_geometry()

    # a deliberate radius of 0 is still the full-field switch
    full = RunConfig(**REQUIRED, trial={"center": [150.0, 2.0], "radius": 0})
    assert full.trial_geometry() is None
