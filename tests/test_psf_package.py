"""The PSF code lives in the package psfquilt: the old names, the version guard, the pin."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import mophongo
import mophongo.utils

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", ["psf", "psf_map", "psf_factory", "jwst_psf", "ee_anchor"])
def test_old_module_name_is_the_module_of_the_package(module):
    """One module object, so that private names and patches reach the code through either name."""
    old, new = importlib.import_module(f"mophongo.{module}"), importlib.import_module(f"psfquilt.{module}")
    assert old is new
    assert getattr(mophongo, module) is new


def test_moved_utils_are_the_functions_of_the_package():
    """mophongo.utils holds no copy of a moved function."""
    new = importlib.import_module("psfquilt.utils")
    for name in ("matching_kernel", "fftconvolve", "fit_kernel_fourier", "pad_to_shape", "get_slice_wcs"):
        assert getattr(mophongo.utils, name) is getattr(new, name)


def _run(args: list[str], *first_on_path: Path) -> subprocess.CompletedProcess:
    """A fresh interpreter, with these folders in front of this process's import path."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*map(str, first_on_path), *filter(None, sys.path)])}
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=env, timeout=120)


def test_another_version_of_the_package_stops_the_import(tmp_path):
    """An environment that is older than the checkout fails with the remedy, not with other PSF code."""
    (tmp_path / "psfquilt").mkdir()
    (tmp_path / "psfquilt" / "__init__.py").write_text('__version__ = "0.0.1"\n')
    proc = _run(["-c", "import mophongo"], tmp_path)
    assert proc.returncode != 0
    assert f"needs psfquilt {mophongo._PSF_PACKAGE_VERSION} and found 0.0.1" in proc.stderr
    assert "pip install -e" in proc.stderr


def test_missing_package_stops_the_import_with_the_remedy(tmp_path):
    """The same when the package is not installed at all."""
    (tmp_path / "psfquilt.py").write_text("raise ModuleNotFoundError(\"No module named 'psfquilt'\")\n")
    proc = _run(["-c", "import mophongo"], tmp_path)
    assert proc.returncode != 0
    assert "which is not installed" in proc.stderr and "pip install -e" in proc.stderr


def test_ee_anchor_still_runs_as_a_module():
    """`python -m mophongo.ee_anchor` reaches the command line of the package."""
    proc = _run(["-m", "mophongo.ee_anchor", "--help"])
    assert proc.returncode == 0, proc.stderr
    assert "miri_apcorr" in proc.stdout


def test_console_of_a_run_shows_the_records_of_the_package(tmp_path):
    """Without a console handler of the caller, a run prints package records once, as it did under the old names."""
    proc = _run(["-c", (
        "import logging, pathlib, sys, types\n"
        "from mophongo.pipeline import Pipeline\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "logging.getLogger().handlers.clear()\n"
        "stub = types.SimpleNamespace(out_dir=out, run_config=types.SimpleNamespace(name='demo'))\n"
        "with Pipeline.log_run(stub, out / 'demo.log'):\n"
        "    logging.getLogger('mophongo.fit').info('record A')\n"
        "    logging.getLogger('psfquilt.psf').info('record B')\n"
    ), str(tmp_path)])
    assert proc.returncode == 0, proc.stderr
    log = (tmp_path / "demo.log").read_text()
    for record in ("record A", "record B"):
        assert proc.stdout.count(record) == log.count(record) == 1, (record, proc.stdout, log)


def test_dependency_line_pins_the_version_the_guard_wants():
    """The tag in pyproject.toml and the constant in mophongo/__init__.py move together."""
    lines = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    pin = [ln for ln in lines if ln.replace(" ", "").startswith("psfquilt")]
    if not pin:
        pytest.skip("pyproject.toml does not list psfquilt yet; `poetry add` writes the line once the tag exists")
    assert len(pin) == 1 and pin[0].endswith(f"@v{mophongo._PSF_PACKAGE_VERSION}"), pin
