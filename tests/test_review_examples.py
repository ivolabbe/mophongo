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
import re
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


def _load_build_psfs(path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, list]:
    """The script as a module, with the work list, the OPD fetch and the pool replaced."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    spec = importlib.util.spec_from_file_location(f"build_psfs_{path.parent.parent.name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root.handlers[:] = handlers
    root.setLevel(level)

    import mophongo.psf_factory

    fetched: list = []

    class NoPool:
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError("worker pool started")

    monkeypatch.setattr(mod, "pattern_tasks", lambda configs: [])
    monkeypatch.setattr(mod, "epoch_tasks", lambda tasks, mode: list(EPOCHS))
    monkeypatch.setattr(mod, "ProcessPoolExecutor", NoPool)
    monkeypatch.setattr(mophongo.psf_factory, "prewarm_opds",
                        lambda inst, dates: fetched.append((inst, list(dates))))
    return mod, fetched


@pytest.mark.parametrize("path", BUILD_PSFS, ids=["canfar", "ozstar"])
def test_build_psfs_prewarm_only_fetches_and_stops(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F208: --prewarm-only (passed by the CANFAR warm job) fetches the OPDs and builds nothing."""
    mod, fetched = _load_build_psfs(path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["build_psfs.py", "--workers", "1", "--prewarm-only", "x.json"])
    mod.main()
    assert fetched == [("NIRCAM", [60001.0]), ("MIRI", [60000.0])]


@pytest.mark.parametrize("path", BUILD_PSFS, ids=["canfar", "ozstar"])
def test_build_psfs_without_prewarm_only_still_builds(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F208 companion: a shard (no flag) fetches the OPDs and goes on to the worker pool."""
    mod, fetched = _load_build_psfs(path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["build_psfs.py", "--workers", "1", "x.json"])
    with pytest.raises(RuntimeError, match="worker pool started"):
        mod.main()
    assert len(fetched) == 2


def test_build_psfs_copies_are_identical() -> None:
    """F208: the CANFAR and OzStar copies of build_psfs.py stay identical, as their docstring says."""
    assert BUILD_PSFS[0].read_bytes() == BUILD_PSFS[1].read_bytes()


# --------------------------------------------------------- minerva/default.json (F106)

def test_minerva_default_config_loads() -> None:
    """F106: the tracked default config loads, fit block included."""
    from mophongo.fit import FitConfig
    from mophongo.pipeline import RunConfig

    cfg = RunConfig.from_json(EXAMPLES / "minerva" / "default.json")
    assert isinstance(FitConfig(**cfg.fit), FitConfig)


# -------------------------------------------------- make_mmiri_catalog.py (F102)

def _image(path: Path, n: int, scale: float, value: float) -> Path:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [34.3, -5.3]
    w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    w.wcs.cd = [[-scale / 3600, 0], [0, scale / 3600]]
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(np.full((n, n), value, np.float32), w.to_header()).writeto(path)
    return path


def _mmiri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fit_x: np.ndarray,
           phot: dict | None = None, photcfg: str | None = None, staged: bool = False) -> Path:
    """Run make_mmiri_catalog.main() for UDS F770W on synthetic inputs; return the output dir.

    The band config names the base catalog, which ``sites.find_input`` finds in
    the local tree; the fit table holds the same ids at the positions ``fit_x``.
    ``phot`` goes into the config as ``fit.phot``, ``photcfg`` into the fit
    table as the card a photometry pass writes.
    With ``staged`` the config names a staged copy (``staged_name``, header
    ``ORIGFILE``) instead.
    """
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    mm = _import_from(EXAMPLES / "minerva", "make_mmiri_catalog")
    data, cfgdir, tables, out = (tmp_path / d for d in ("data", "configs", "tables", "out"))
    sci_hi = _image(data / "UDS" / "n3.0" / "f444w_sci.fits", 400, 0.04, 0.0)
    sci_lo = _image(data / "UDS" / "m3.1" / "f770w_sci.fits", 200, 0.08, 0.0)
    wht_lo = _image(data / "UDS" / "m3.1" / "f770w_wht.fits", 200, 0.08, 1.0)
    ids = np.arange(1, 6)
    base = Table({"id": ids, "x": np.array([50.0, 100.0, 150.0, 250.0, 350.0]),
                  "y": np.full(5, 200.0), "f_f444w": np.full(5, 100.0, np.float32),
                  "e_f444w": np.ones(5, np.float32), "w_f444w": np.ones(5, np.float32)})
    cat = (data / "UDS" / "n3.0_v1.2" / "ACS+WEBB_chi-mean"
           / "MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits")
    cat.parent.mkdir(parents=True)
    base.write(cat)
    named = cat
    if staged:
        named = data / "stage" / "catalogs" / mmc.staged_name(cat.name)
        named.parent.mkdir(parents=True)
        copy = base.copy()
        copy["tot_cor_cen"] = np.ones(5)
        copy.meta["ORIGFILE"] = cat.name
        copy.write(named)
    cfgdir.mkdir()
    (cfgdir / "uds_f770w.json").write_text(json.dumps(
        {"name": "uds_f770w", "sci_hi": str(sci_hi), "sci_lo": str(sci_lo), "wht_lo": str(wht_lo),
         "catalog": str(named), **({"fit": {"phot": phot}} if phot else {})}))
    (tables / "uds_f770w").mkdir(parents=True)
    Table({"id": ids, "x": fit_x, "y": np.full(5, 200.0), "ap_flux_est3_1": 10.0 * ids,
           "ap_err_est3_1": np.ones(5), "flag_astrom_1": np.zeros(5, np.int16)},
          meta={"PHOTCFG": photcfg} if photcfg else {}
          ).write(tables / "uds_f770w" / "uds_f770w_fit_table.fits")
    monkeypatch.setattr(mmc, "DATA", data)
    monkeypatch.setattr(mm.sites, "HERE", cfgdir)
    monkeypatch.setattr(sys, "argv", ["make_mmiri_catalog.py", "uds", "--tables", str(tables),
                                      "--version", "v0.1", "--run", "run4", "--out", str(out),
                                      "--site", "local"])
    mm.main()
    return out


def test_mmiri_refuses_a_fit_on_another_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F102: a fit whose ids sit at other positions than in the base catalog is not joined by id."""
    renumbered = np.array([350.0, 250.0, 150.0, 100.0, 50.0])   # same ids, other sources
    with pytest.raises(SystemExit, match="was not fitted on"):
        _mmiri(tmp_path, monkeypatch, renumbered)
    assert not list((tmp_path / "out").glob("*.fits"))


def test_mmiri_joins_a_fit_on_the_base_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F102 companion: a fit on the base catalog's own positions is written as before."""
    out = _mmiri(tmp_path, monkeypatch, np.array([50.0, 100.0, 150.0, 250.0, 350.0]))
    tab = Table.read(next(out.glob("*_mMIRI_v0.1.fits")))
    assert list(tab["id"]) == [1, 2, 3, 4, 5]
    assert np.allclose(tab["f_f770w"], [10.0, 20.0, 30.0, 40.0, 50.0])


ON_CATALOG = np.array([50.0, 100.0, 150.0, 250.0, 350.0])


@pytest.mark.parametrize("phot, photcfg, label", [
    # est3 written by the fit itself (no phot pass): the config says which column
    ({"totcor_col": "tot_cor_cen"}, None, "tot_cor_cen, centered apertures"),
    (None, None, "rebuilt from the Kron columns"),
    # a phot pass records its own settings, and they win over the config
    (None, "PhotConfig(totcor_col='tot_cor_cen')", "tot_cor_cen, centered apertures"),
    ({"totcor_col": "tot_cor_cen"}, "PhotConfig(totcor_col=None)", "rebuilt from the Kron columns"),
], ids=["fit-config", "fit-kron", "phot-pass", "phot-pass-wins"])
def test_mmiri_totcor_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                            phot: dict | None, photcfg: str | None, label: str) -> None:
    """MIRITOT names the aperture-to-total the est3 totals used (COSMOS v1.3 mMIRI v0.3, 2026-12-20:
    fits with totcor_col tot_cor_cen and no phot pass were labelled Kron)."""
    out = _mmiri(tmp_path, monkeypatch, ON_CATALOG, phot=phot, photcfg=photcfg)
    assert fits.getheader(next(out.glob("*_mMIRI_v0.1.fits")), 1)["MIRITOT"] == label


def test_mmiri_adds_to_the_release_behind_a_staged_catalog(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit on a staged catalog (v1.2.0.3 here) gets its columns added to the release catalog."""
    out = _mmiri(tmp_path, monkeypatch, np.array([50.0, 100.0, 150.0, 250.0, 350.0]), staged=True)
    path = next(out.glob("*_mMIRI_v0.1.fits"))
    assert path.name == "MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG_mMIRI_v0.1.fits"
    tab = Table.read(path)
    assert "tot_cor_cen" not in tab.colnames
    assert tab.meta["MIRIBASE"] == "MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"


@pytest.mark.parametrize("release, staged", [
    ("MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
     "MINERVA-UDS_n3.0_m3.1_v1.2.1.3_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"),
    ("MINERVA-EGS_n2.0_m2.1_v1.3.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
     "MINERVA-EGS_n2.0_m2.1_v1.3.1.3_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"),
    ("MINERVA-COSMOS_n3.0_v1.3_ACS+WEBB_Kf444w_SUPER_CATALOG.fits",
     "MINERVA-COSMOS_n3.0_v1.3.0.3_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"),
])
def test_staged_catalog_name_adds_a_version_level(release: str, staged: str) -> None:
    """The staged catalog is the release with one more version level, never a later release number."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    assert mmc.staged_name(release) == staged
    with pytest.raises(ValueError, match="no release version"):
        mmc.staged_name(staged)  # four levels: already staged


def test_tracked_minerva_configs_name_the_staged_level_the_generator_writes() -> None:
    """Regenerating the configs must not move them to other catalogs (2026-12-24: .2 tracked, .1 written)."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    paths = sorted((EXAMPLES / "minerva").glob("*_f*w.json")) + sorted((EXAMPLES / "ozstar").glob("*_f*w_ozstar.json"))
    names = {p.name: re.search(r'"catalog": "([^"]+)"', p.read_text()).group(1) for p in paths}
    staged = {n: c for n, c in names.items() if "MINERVA-" in c}
    assert len(staged) == 34
    wrong = {n: Path(c).name for n, c in staged.items() if f".{mmc.STAGE_LEVEL}_ACS" not in c}
    assert not wrong


def test_catalog_staged_on_ozstar_counts_as_staged(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """A staged catalog listed in the fred: manifest is used without a local copy."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    staged = tmp_path / "MINERVA-COSMOS_n3.0_v1.3.0.1_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
    manifest = tmp_path / "fred_catalogs_stage.tsv"
    monkeypatch.setattr(mmc, "FRED_CATALOGS", manifest)
    assert not mmc.is_staged(staged)
    manifest.write_text(f"fred:/fred/oz030/x/data/{staged.name}\t{staged.name}\n")
    assert mmc.is_staged(staged)
    staged.write_text("")
    manifest.unlink()
    assert mmc.is_staged(staged)



def test_configs_need_a_staged_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a staged catalog the generator stops: the release Kron columns leave
    ``use_circle = 1`` sources without a total (est3 NaN)."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    monkeypatch.setattr(mmc, "STAGE", tmp_path)
    monkeypatch.setattr(mmc, "FRED_CATALOGS", tmp_path / "fred_catalogs_stage.tsv")
    cat = tmp_path / "MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"
    files = mmc.FieldFiles(*(tmp_path / n for n in ("sci", "wht", "csv", "seg")), cat)
    with pytest.raises(FileNotFoundError, match="stage_catalogs.py"):
        mmc.band_configs(mmc.RELEASES[0], files)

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


def _bcgsub(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess, Path, Path]:
    """Run a copy of run_bcgsub.sh for F770W with a stub python and DATA in tmp_path."""
    here = tmp_path / "examples" / "uncovered"
    here.mkdir(parents=True)
    script = here / "run_bcgsub.sh"
    script.write_text((EXAMPLES / "uncovered" / "run_bcgsub.sh").read_text())
    py = tmp_path / "python"
    py.write_text(PY_STUB)
    py.chmod(0o755)
    data = tmp_path / "my data"
    (data / "A2744" / "m0.2").mkdir(parents=True)
    (data / "A2744" / "m0.2" / "abell2744clu-80mas-f770w_wcs.csv").write_text("")
    calls = tmp_path / "calls.txt"
    proc = subprocess.run(["bash", str(script), "f770w"], cwd=tmp_path, capture_output=True,
                          text=True, timeout=60,
                          env={**os.environ, "PY": str(py), "DATA": str(data),
                               "CALLS": str(calls), **env})
    return proc, here, calls


def test_run_bcgsub_passes_its_data_tree_to_the_config_generator(tmp_path: Path) -> None:
    """F205: the configs are generated against $DATA, not the generator's built-in path."""
    proc, _, calls = _bcgsub(tmp_path)
    assert proc.returncode == 0, proc.stderr
    gen = [ln for ln in calls.read_text().splitlines() if "make_uncover_configs.py" in ln]
    assert gen and f"--data {tmp_path / 'my data'}" in gen[0]
    assert "4 pieces fitted" in proc.stdout and "wrote " in proc.stdout


def test_run_bcgsub_reports_a_failed_subtraction(tmp_path: Path) -> None:
    """F205: a failing subtraction step says so and keeps its traceback in a log."""
    proc, here, _ = _bcgsub(tmp_path, BCGSUB_FAIL="1")
    assert proc.returncode != 0
    assert "bcgsub_a2744_f770w_bcgfit.log" in proc.stderr
    assert "ValueError: no bCG pieces" in (here / "bcgsub_a2744_f770w_bcgfit.log").read_text()


# ------------------------------------------------------- make_uncover_configs.py: template S/N cut


def _stage_uncover(root: Path) -> None:
    """Empty stand-ins for one staged UNCOVER F770W band with its bCG models (release 0.2 names)."""
    nircam, cat, miri = root / "n7.2", root / "v5.4.1", root / "m0.2"
    for d in (nircam, cat, miri):
        d.mkdir(parents=True)
    for name in ("a_f444w_bcgs_sci_matched_row1.fits", "a_f444w_bcgs_wht_matched_row1.fits",
                 "a-f444w-clear_wcs.csv", "a_bcgs_models_row1.fits", "a_bcgs_models_cat_row1.fits"):
        (nircam / name).write_text("")
    hdr = fits.Header({"BCGRA": 3.58, "BCGDEC": -30.4, "BCGRAD": 0.5, "BCGMARG": 0.1})
    fits.PrimaryHDU(header=hdr).writeto(nircam / "a_bcgs_models_seg_row1.fits")
    for name in ("a_LW_SEGMAP_row1.fits", "a_LW_SUPER_CATALOG_row1.fits"):
        (cat / name).write_text("")
    stem = "a-uncovered-v0.2-80mas-f770w"
    for suffix in ("_drz_sci.fits", "_err.fits", "_wcs.csv", "_bcgfit_err.fits"):
        (miri / f"{stem}{suffix}").write_text("")


def test_uncover_configs_cut_faint_templates_but_fit_every_bcg_piece(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The standard configs get fit.template_min_snr = 5 (Ivo, 2026-12-16), the bCG fits 0."""
    muc = _import_from(EXAMPLES, "make_uncover_configs")
    _stage_uncover(tmp_path / "A2744")
    monkeypatch.setattr(muc, "DATA", tmp_path)
    rel = muc.RELEASES["0.2"]

    configs = {c["name"]: c for c in muc.band_configs(rel, 0.5, (3.58, -30.4))}
    assert set(configs) == {"a2744_f770w", "a2744_f770w_bcgfit"}
    assert configs["a2744_f770w"]["fit"]["template_min_snr"] == 5.0
    assert configs["a2744_f770w"]["wht_hi"]            # the cut needs the detection weight map
    assert configs["a2744_f770w_bcgfit"]["fit"]["template_min_snr"] == 0.0
    # the staged mosaics have no PIXFRAC and KERNEL cards: both configs state them
    for c in configs.values():
        assert (c["psf"]["pixfrac_lo"], c["psf"]["driz_kernel_lo"]) == (0.75, "square")

    nocut = muc.band_configs(rel, 0.5, (3.58, -30.4), min_snr=0)
    assert {c["fit"]["template_min_snr"] for c in nocut} == {0.0}


# ------------------------------------------------------- example run scripts (F245)

#: Script -> fixed aperture diameter it asks for, in arcsec.
RUN_SCRIPTS = {"run_1280.py": 1.20, "run_1500.py": 1.20, "run_1800.py": 1.50,
               "run_mock.py": 0.5, "run_mock_hisnr.py": 0.5}


@pytest.mark.parametrize("script", sorted(RUN_SCRIPTS))
def test_example_run_script_fit_config_is_current(script: str) -> None:
    """F245: the FitConfig call in the example script is accepted by the current FitConfig."""
    from mophongo.fit import FitConfig

    tree = ast.parse((EXAMPLES / script).read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == "FitConfig"]
    assert len(calls) == 1
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}
    config = FitConfig(**kwargs)
    assert config.phot.aperture_diam == RUN_SCRIPTS[script]


@pytest.mark.parametrize("script", ["run_mock.py", "run_mock_hisnr.py"])
def test_mock_run_script_psfs_match_the_mock(script: str) -> None:
    """SIM-07: the ePSF patterns are in the current file naming, the detection band has
    its PSF (psf_wings needs it), and the MIRI model gets the broadening the mock painted."""
    from mophongo.mock_mosaic import MockMosaic

    tree = ast.parse((EXAMPLES / script).read_text())
    assigned = {node.targets[0].id: node.value for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    values = {name: eval(compile(ast.Expression(assigned[name]), script, "eval"), {"miri_filt": "770"})
              for name in ("stpsf_444", "stpsf_miri")}
    assert values == {"stpsf_444": MockMosaic.default_stpsf_pattern("f444w"),
                      "stpsf_miri": MockMosaic.default_stpsf_pattern("f770w")}
    calls = {getattr(n.func, "id", None): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
    psfs = next(kw.value for kw in calls["Pipeline"].keywords if kw.arg == "psfs")
    assert [getattr(e, "id", None) for e in psfs.elts] == ["prm_444", "prm_miri"]
    assert "gaussian_blur_psf" in calls
