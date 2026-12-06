"""Regression tests for the example scripts and configs (review group examples).

Nothing here reads survey data or reaches a cluster: the scripts run on small
synthetic inputs in temporary directories, shell scripts with stub executables,
and the example run scripts are checked by parsing them.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"


def _import_from(directory: Path, name: str) -> types.ModuleType:
    """Import ``name`` from ``directory`` without keeping its logging setup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(directory))
        root.handlers[:] = handlers
        root.setLevel(level)


# ------------------------------------------------------- minerva_latest.py (F214)

ARC = "arc:projects/minerva"


def _lister(files: list[str]):
    """An arc lister over file paths below ``ARC``, listing children in the given order."""
    def lister(node: str) -> dict[str, bool]:
        prefix = node.removeprefix(f"{ARC}/").rstrip("/") + "/"
        out: dict[str, bool] = {}
        for f in files:
            if f.startswith(prefix):
                rest = f[len(prefix):].split("/")
                out.setdefault(rest[0], len(rest) > 1)
        if not out:
            raise FileNotFoundError(node)
        return out
    return lister


#: UDS with one NIRCam catalog reissued against two MIRI reductions.
TIE = [
    "uds/catalogs/n3.0_m3.1_v1.2.1/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
    "uds/catalogs/n3.0_m3.2_v1.2.1/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_m3.2_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
    "uds/catalogs/n3.0_v1.2/ACS+WEBB_chi-mean/ancillary/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_SEGMAP.fits.gz",
    "uds/mosaics/nircam/n3.0/bkgsub/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_sci_bkgsub.fits.gz",
    "uds/mosaics/nircam/n3.0/grizli/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_wht.fits.gz",
    "uds/mosaics/nircam/n3.0/grizli/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_wcs.csv",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f770w_drz_sci_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/rms_maps/uds-sbkgsub-v3.2-80mas-f770w_drz_rms_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/uds-v3.2_f770_wcs.csv",
]


@pytest.fixture(scope="module")
def ml() -> types.ModuleType:
    return _import_from(EXAMPLES / "ozstar", "minerva_latest")


@pytest.mark.parametrize("order", ["listed", "reversed"])
def test_catalog_tie_goes_to_the_newer_miri_reduction(ml: types.ModuleType, order: str) -> None:
    """F214: two MIRI-added catalogs of one NIRCam catalog are ordered by the MIRI version, not by listing order."""
    files = TIE if order == "listed" else TIE[::-1]
    rel = ml.scan_field("uds", _lister(files))
    assert rel["versions"]["catalog"] == "n3.0_m3.2_v1.2.1"


#: The catalog each field took in the scan of 2026-12-05 (minerva_latest.json),
#: among the catalog directories of the local MINERVA mirror.
SCAN_2026_12_05 = {
    "uds": ("n3.0_v1.3", ["n2.2_m2.0_v1.0", "n3.0_v1.2", "n3.0_m3.1_v1.2.1", "n3.0_v1.3"]),
    "cosmos": ("n3.0_m3.0_v1.0.1", ["n3.0_v1.0", "n3.0_m3.0_v1.0.1"]),
    "egs": ("n2.0_m2.1_v1.3.1", ["n2.0_v1.3", "n2.0_m2.1_v1.3.1"]),
}


@pytest.mark.parametrize("field", sorted(SCAN_2026_12_05))
def test_catalog_choice_of_the_2026_12_05_scan_is_kept(ml: types.ModuleType, field: str) -> None:
    """F214 companion: the catalogs the committed scan chose are still the newest."""
    chosen, candidates = SCAN_2026_12_05[field]
    assert max(candidates, key=ml.catalog_key) == chosen
    assert max(candidates[::-1], key=ml.catalog_key) == chosen


# ------------------------------------------------------------ build_psfs.py (F208)

BUILD_PSFS = [EXAMPLES / "canfar" / "jobs" / "build_psfs.py",
              EXAMPLES / "ozstar" / "jobs" / "build_psfs.py"]

#: One MIRI and one NIRCam epoch, as epoch_tasks returns them.
EPOCHS = [("STDPSF_MIRI_F770W_MJD\\d+_GRID9_OS4", "lo.csv", "psf", None, 60000.0),
          ("STDPSF_NRCA5_F444W_MJD\\d+_GRID25_OS4", "hi.csv", "psf", None, 60001.0)]


# --------------------------------------------------------- minerva/default.json (F106)


# -------------------------------------------------- make_mmiri_catalog.py (F102)


# ----------------------------------------------------------- run_bcgsub.sh (F205)

#: Stands in for the venv python: records its arguments, and for the
#: subtraction step prints a traceback and fails when BCGSUB_FAIL is set.
PY_STUB = """#!/bin/bash
echo "$*" >> "$CALLS"
if [[ $* == *" bcgsub "* ]]; then
    if [[ -n ${BCGSUB_FAIL:-} ]]; then
        echo "Traceback (most recent call last):" >&2
        echo "ValueError: no bCG pieces in the weight map" >&2
        exit 1
    fi
    echo "a2744_f770w_bcgfit: 4 pieces fitted"
    echo "wrote abell2744clu-80mas-f770w_bcgsub_drz_sci.fits"
fi
exit 0
"""


# ------------------------------------------------------- example run scripts (F245)

#: Script -> fixed aperture diameter it asks for, in arcsec.
RUN_SCRIPTS = {"run_1280.py": 1.20, "run_1500.py": 1.20, "run_1800.py": 1.50,
               "run_mock.py": 0.5, "run_mock_hisnr.py": 0.5}
