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


# --- F070 ---

_S = 0.04 / 3600.0  # hi-res pixel scale, deg
_NH, _NL = 2000, 1000


def _corner_wcs(cd: np.ndarray, n: int) -> WCS:
    """TAN WCS whose reference point is the lower-left corner of pixel (0, 0)."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [0.5, 0.5]
    w.wcs.cd = cd
    w.pixel_shape = (n, n)
    return w


def _lo_cd(rot_deg: float = 0.0, yscale: float = 1.0) -> np.ndarray:
    t = np.deg2rad(rot_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return rot @ np.diag([-2 * _S, 2 * _S * yscale])


@pytest.mark.parametrize("rot_deg, yscale", [(0.3, 1.0), (0.0, 1.01)],
                         ids=["rotated_0.3deg", "yscale_1pct"])
def test_nested_grid_check_refuses_rotated_or_anisotropic_lo_grid(
    rot_deg: float, yscale: float,
) -> None:
    """F070: a lo-res grid sharing the first corner and the shape is not enough.

    Rotated by 0.3 deg or scaled by 1% on the second axis, the far corner of a
    1000-pixel lo-res grid lands 10 to 20 hi-res pixels from where the pixel
    pairing puts it; the check compared only the first corner and passed.
    """
    hi = _corner_wcs(np.diag([-_S, _S]), _NH)
    lo = _corner_wcs(_lo_cd(rot_deg, yscale), _NL)
    with pytest.raises(ValueError, match="not sci_hi binned by 2"):
        pl._check_nested_grids(hi, (_NH, _NH), lo, (_NL, _NL))


def test_nested_grid_check_accepts_a_nested_pair() -> None:
    """F070 control: a lo-res grid binned by 2 from the hi-res origin passes."""
    hi = _corner_wcs(np.diag([-_S, _S]), _NH)
    lo = _corner_wcs(_lo_cd(), _NL)
    pl._check_nested_grids(hi, (_NH, _NH), lo, (_NL, _NL))
