"""Regression tests for review finding F104: ``--latest`` and the staged MINERVA catalogs.

``make_minerva_configs.py --latest <scan>`` wrote a field whose catalog had no
staged copy on the release columns (no ``tot_cor_cen``, Kron columns empty for
one source in six) with only a warning, and ``stage_catalogs.py`` could not stage
the catalog version the scan selects. Nothing here reads survey data: the scan,
the catalogs and the staging steps are synthetic.
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
import types
from pathlib import Path

import pytest
from astropy.table import Table

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"

#: what the 2026-12-05 scan selects for UDS, and what RELEASES names
UDS_LATEST = "MINERVA-UDS_n3.0_v1.3_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
UDS_RELEASE = "MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"
COSMOS_LATEST = "MINERVA-COSMOS_n3.0_m3.0_v1.0.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"
SCI_HI = "uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_sci_bkgsub.fits"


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


def _entry(versions: dict[str, str], catalog: str, sci_hi: str) -> dict:
    """One field of a ``minerva_latest.json`` scan, with one MIRI band."""
    return {"versions": versions,
            "inputs": {"sci_hi": {"name": sci_hi}, "wht_hi": {"name": "f444w_wht.fits"},
                       "csv_hi": {"name": "f444w_wcs.csv"}, "segmap": {"name": "SEGMAP.fits"},
                       "catalog": {"name": catalog}},
            "bands": {"f770w": {"sci_lo": {"name": "f770w_sci.fits"}, "wht_lo": {"name": "f770w_rms.fits"},
                                "csv_lo": {"name": "f770w_wcs.csv"}}}}


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, Path]:
    """The generator with its data, stage and output directories in ``tmp_path``; returns it and the scan."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    monkeypatch.setattr(mmc, "DATA", tmp_path / "data")
    monkeypatch.setattr(mmc, "STAGE", tmp_path / "data" / "stage" / "catalogs")
    monkeypatch.setattr(mmc, "OUT", tmp_path / "configs")
    scan = {"scanned": "2026-12-05T11:00:15Z", "fields": {
        "uds": _entry({"nircam": "n3.0", "miri": "m3.1", "catalog": "n3.0_v1.3", "segmap": "n3.0_v1.3"},
                      UDS_LATEST, SCI_HI),
        "cosmos": _entry({"nircam": "n3.0", "miri": "m3.0", "catalog": "n3.0_m3.0_v1.0.1",
                          "segmap": "n3.0_v1.0"}, COSMOS_LATEST, "cosmos_f444w_sci.fits")}}
    path = tmp_path / "minerva_latest.json"
    path.write_text(json.dumps(scan))
    return mmc, path


def _phot(config: Path) -> tuple[str, dict]:
    cfg = json.loads("\n".join(line for line in config.read_text().splitlines() if not line.startswith("#")))
    return Path(cfg["catalog"]).name, cfg["fit"]["phot"]


def test_latest_refuses_an_unstaged_offset_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """UDS on the scanned v1.3 catalog without a staged copy stops with what to stage; nothing is written."""
    mmc, scan = _setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match=r"is not staged.*stage_catalogs\.py --latest <scan> uds"):
        mmc.main(["--latest", str(scan), "uds"])
    assert not list((tmp_path / "configs").glob("uds_*.json"))


def test_latest_writes_an_unstaged_field_only_when_allowed(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """--allow-unstaged writes UDS on the release columns, as before; COSMOS (centered) needs no flag."""
    mmc, scan = _setup(tmp_path, monkeypatch)
    mmc.main(["--latest", str(scan), "cosmos"])
    name, phot = _phot(tmp_path / "configs" / "cosmos_f770w.json")
    assert name == COSMOS_LATEST and "totcor_col" not in phot
    mmc.main(["--latest", str(scan), "--allow-unstaged", "uds"])
    name, phot = _phot(tmp_path / "configs" / "uds_f770w.json")
    assert name == UDS_LATEST and phot["kron_radius_col"] == "kron_radius_circ" and "totcor_col" not in phot


def test_stage_catalogs_latest_stages_the_scanned_catalog(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """stage_catalogs.py --latest stages the v1.3 catalog the scan names, not the v1.2.1 of RELEASES;
    the generator then writes UDS on it with tot_cor_cen."""
    mmc, scan = _setup(tmp_path, monkeypatch)
    sc = _import_from(EXAMPLES / "minerva", "stage_catalogs")
    uds = tmp_path / "data" / "UDS"
    for path in (uds / "n3.0_m3.1_v1.2.1" / "ACS+WEBB_chi-mean" / UDS_RELEASE,
                 uds / "n3.0_v1.3" / "ACS+WEBB_chi-mean" / UDS_LATEST):
        path.parent.mkdir(parents=True)
        Table({"id": [1, 2], "x": [1.0, 2.0], "y": [1.0, 2.0]}).write(path)
    (uds / "n3.0").mkdir()
    (uds / "n3.0" / SCI_HI).write_bytes(b"")
    staged_from: list[str] = []

    def kron_fill(tab: Table, det: str) -> None:
        tab["fauto_filled"] = tab["kron_radius_circ_filled"] = 1.0

    def totcor_centered(tab: Table, sci_hi: Path) -> None:
        staged_from.append(Path(sci_hi).name)
        tab["tot_cor_cen"] = tab["tot_cor_cen_src"] = 1.0

    monkeypatch.setattr(sc.catalog_prep, "add_kron_fill", kron_fill)
    monkeypatch.setattr(sc.catalog_prep, "add_totcor_centered", totcor_centered)
    sc.main(["--latest", str(scan), "uds"])
    stage = tmp_path / "data" / "stage" / "catalogs"
    assert sorted(p.name for p in stage.glob("*.fits")) == [UDS_LATEST.replace(".fits", "_mophongo.fits")]
    assert staged_from == [SCI_HI]
    mmc.main(["--latest", str(scan), "uds"])
    name, phot = _phot(tmp_path / "configs" / "uds_f770w.json")
    assert name == UDS_LATEST.replace(".fits", "_mophongo.fits") and phot["totcor_col"] == "tot_cor_cen"
