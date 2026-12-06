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


# --- F071 F242 ---

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=review",
         "-c", "user.email=review@example.com", "-c", "commit.gpgsign=false",
         *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def _package(pkg: Path) -> Path:
    """Write a stand-in ``mophongo`` package; return its ``pipeline.py``."""
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "pipeline.py").write_text("")
    return pkg / "pipeline.py"


def _checkout(root: Path) -> Path:
    """A mophongo checkout tagged v9.8.7 with one commit after the tag."""
    root.mkdir()
    _git(root, "init", "-q")
    (root / "README.md").write_text("docs\n")
    pipeline = _package(root / "src" / "mophongo")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "release")
    _git(root, "tag", "v9.8.7")
    (root / "src" / "mophongo" / "fit.py").write_text("")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "after the release")
    return pipeline


@needs_git
def test_source_version_release_names_the_checkout_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F071: in a checkout the release comes from its last version tag.

    An editable install keeps the version it was installed at in its
    metadata (0.0.1 in the release environment while pyproject said 0.1.0),
    and that stale number went into PHOTVER and MIRICODE.
    """
    pipeline = _checkout(tmp_path / "mophongo")
    monkeypatch.setattr(pl, "__file__", str(pipeline))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.0.1")
    sha = _git(tmp_path / "mophongo", "rev-parse", "--short", "HEAD")

    assert pl.source_version() == f"9.8.7 ({sha})"


@needs_git
def test_source_version_dirty_means_the_package_source_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F071: ``+dirty`` is set by an edit to the package, not to the docs."""
    pipeline = _checkout(tmp_path / "mophongo")
    monkeypatch.setattr(pl, "__file__", str(pipeline))

    (tmp_path / "mophongo" / "README.md").write_text("edited docs\n")
    assert not pl.source_version().endswith("+dirty)")

    (pipeline.parent / "__init__.py").write_text("# edited\n")
    assert pl.source_version().endswith("+dirty)")


@needs_git
def test_source_version_ignores_an_unrelated_enclosing_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F242: a package installed inside someone else's repo reports no commit.

    git searches parent directories, so a wheel in a virtualenv inside the
    user's analysis repository reported that repository's commit (and tag).
    """
    user = tmp_path / "analysis"
    user.mkdir()
    _git(user, "init", "-q")
    (user / "notes.md").write_text("mine\n")
    _git(user, "add", "-A")
    _git(user, "commit", "-qm", "user work")
    _git(user, "tag", "v5.0.0")
    pipeline = _package(user / ".venv" / "site-packages" / "mophongo")
    monkeypatch.setattr(pl, "__file__", str(pipeline))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.1.0")

    assert pl.source_version() == "0.1.0"


# --- F083 ---


@pytest.mark.parametrize("fit, exc", [
    ({"floor_sigm": 2.0}, TypeError),
    ({"fit_method": "NNLS"}, ValueError),
    ({"phot": {"apertur_ee": 0.5}}, ValueError),
], ids=["unknown_key", "bad_fit_method", "unknown_phot_key"])
def test_run_config_rejects_a_bad_fit_block_at_load(
    tmp_path: Path, fit: dict, exc: type[Exception],
) -> None:
    """F083: the fit block is checked when the config loads.

    It was first turned into a FitConfig at the end of load_data, after the
    PSF maps, the kernels and the mosaic reads of a cluster job.
    """
    with pytest.raises(exc):
        RunConfig.from_json(_write_run(tmp_path, fit=fit))


# --- F003 ---


@pytest.mark.parametrize("mode, other", [("wren", "classic_"), ("classic", "wren_")])
def test_save_config_snapshot_keeps_every_setting_but_the_other_scheme(
    tmp_path: Path, mode: str, other: str,
) -> None:
    """F003: a wren or classic snapshot keeps all settings it does not prune.

    The scheme prefix was a bare string, so every character was used as a
    prefix: a wren snapshot lost all astrom_* and scene_* settings, and a
    classic snapshot lost extend_mode itself and reopened as psf_wings.
    """
    fit = {"extend_mode": mode, "astrom_shift_tol": 0.05, "scene_max_size": 500,
           "reg_flux": 1e-5, "normal": "loop", "run_scene_solver": False}
    pipe = Pipeline.from_config(_write_run(tmp_path, fit=fit))

    snap = RunConfig.from_json(pipe.save_config()).fit

    want = {f.name for f in fields(FitConfig) if not f.name.startswith(other)}
    assert sorted(want - set(snap)) == []
    assert set(snap) == want
    assert {k: snap[k] for k in fit} == fit
