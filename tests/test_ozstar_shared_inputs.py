"""The OzStar scripts read their inputs from the group's shared directory and write outputs under the user's tree.

``ozroot.input_path`` is the one place that says where an input lives, by field, kind and version
(``<field>/catalogs/<n#[_m#]_v#>``, ``<field>/mosaics/nircam/<n#>``, ``<field>/mosaics/miri/<m#>``); ``stage.sh``,
``upload_local.py``, ``submit.py`` (what is already staged) and ``minerva/sites.py`` use it. Nothing here reaches a cluster.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
OZ = REPO / "examples" / "ozstar"
for p in (REPO / "examples" / "canfar", REPO / "examples" / "minerva", OZ):  # OZ last: it wins (its submit.py, not canfar's)
    sys.path.insert(0, str(p))

import ozroot  # noqa: E402

CATALOG = "MINERVA-UDS_n3.0_m3.1_v1.2.1.2_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits"
SEGMAP = "MINERVA-UDS_n3.0_v1.2_ACS+WEBB_SEGMAP.fits"
ZOUT = "SFHZ_BLUE_AGN_SUPER_ZPiterMINERVA-UDS_n3.0_v1.3_ACS+WEBB_Kf444w_SUPER_zpiter_CATALOG_sfhz_blue_agn.zout.fits"
MOSAIC = "uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_sci_bkgsub.fits"
FRAMES = "uds-v3.1_f770w_wcs.csv"
MIRI_MOSAIC = "uds-sbkgsub-v3.1-80mas-f770w_drz_sci_extrabkg.fits"

VERSIONED = [  # name -> directory below /fred/oz030/data/minerva
    (CATALOG, "uds/catalogs/n3.0_m3.1_v1.2.1.2"),
    ("MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits", "uds/catalogs/n3.0_m3.1_v1.2.1"),
    ("MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI_mophongo.fits", "uds/catalogs/n3.0_m3.1_v1.2.1"),
    (SEGMAP, "uds/catalogs/n3.0_v1.2"),
    (ZOUT, "uds/catalogs/n3.0_v1.3"),
    ("MINERVA-EGS_n2.0_v1.3_ACS+WEBB_SEGMAP.fits", "egs/catalogs/n2.0_v1.3"),
    ("MINERVA-EGS_n2.0_m2.1_v1.3.1.2_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits", "egs/catalogs/n2.0_m2.1_v1.3.1.2"),
    ("MINERVA-COSMOS_n3.0_v1.0_ACS+WEBB_Kf444w_SUPER_CATALOG.sfhz_blue_agn.ZPiter.eazy.h5", "cosmos/catalogs/n3.0_v1.0"),
    ("MINERVA-COSMOS_n3.0_m3.0_v1.0.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits", "cosmos/catalogs/n3.0_m3.0_v1.0.1"),
    (MOSAIC, "uds/mosaics/nircam/n3.0"),
    ("uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_wcs.csv", "uds/mosaics/nircam/n3.0"),
    ("egs-grizli-v8.0-minerva-v2.0-40mas-f444w-clear_drc_wht.fits", "egs/mosaics/nircam/n2.0"),
    (FRAMES, "uds/mosaics/miri/m3.1"),
    (MIRI_MOSAIC, "uds/mosaics/miri/m3.1"),
    ("uds-sbkgsub-v3.1-80mas-f1280w_drz_rms_extrabkg.fits", "uds/mosaics/miri/m3.1"),
    ("egs-sbkgsub-v2.1-80mas-f560w_drz_wht.fits", "egs/mosaics/miri/m2.1"),
    ("egs-m2.1_f560w_wcs.csv", "egs/mosaics/miri/m2.1"),
    ("cosmos-sbkgsub-v3.0-80mas-f2100w_drz_sci_extrabkg.fits", "cosmos/mosaics/miri/m3.0"),
    ("cosmos-v3.0_f770w_wcs.csv", "cosmos/mosaics/miri/m3.0"),
    ("cosmos-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_sci_bkgsub.fits", "cosmos/mosaics/nircam/n3.0"),
]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for var in ("OZSTAR_MINERVA", "OZSTAR_BASE", "OZSTAR_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OZSTAR_USER", "asebasti")
    monkeypatch.setenv("OZSTAR_RUN", "run2")


@pytest.mark.parametrize("name, where", VERSIONED)
def test_inputs_are_sorted_by_field_kind_and_version(name, where):
    assert ozroot.input_path(name) == f"/fred/oz030/data/minerva/{where}/{name}"


@pytest.mark.parametrize("name, where", VERSIONED)
def test_stage_sh_routes_every_input_the_way_ozroot_does(name, where, tmp_path):
    """The bash copy of the rule in jobs/stage.sh agrees with ozroot.input_dir."""
    stage = (OZ / "jobs" / "stage.sh").read_text()
    start = stage.index("dest_dir() {")
    func = stage[start: stage.index("\n}\n", start) + 3]
    script = f'M="{tmp_path}/m"\nDATA="{tmp_path}/flat"\n{func}\ndest_dir "{name}"\n'
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.strip()
    assert out == f"{tmp_path}/m/{where}"


def test_an_input_of_no_minerva_field_keeps_the_old_flat_directory():
    assert ozroot.input_field("a2744_f770w_sci.fits") is None
    assert ozroot.input_path("a2744_f770w_sci.fits") == "/fred/oz030/asebasti/mophongo/data/a2744_f770w_sci.fits"


def test_shared_inputs_need_no_setting_and_outputs_follow_the_user(monkeypatch):
    assert ozroot.minerva_dir() == "/fred/oz030/data/minerva"
    assert ozroot.out_dir("uds_f770w").startswith("/fred/oz030/asebasti/mophongo/run2/")
    assert ozroot.psf_dir() == "/fred/oz030/data/psf"  # the grids are shared too
    monkeypatch.setenv("OZSTAR_USER", "ilabbe")  # another user: same inputs, own outputs
    assert ozroot.input_path(MOSAIC).startswith("/fred/oz030/data/minerva/uds/mosaics/nircam/n3.0/")
    assert ozroot.out_dir("uds_f770w").startswith("/fred/oz030/ilabbe/mophongo/run2/")


def test_the_shared_location_can_be_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("OZSTAR_MINERVA", str(tmp_path))
    assert ozroot.input_path(CATALOG) == f"{tmp_path}/uds/catalogs/n3.0_m3.1_v1.2.1.2/{CATALOG}"


def _stage(tmp_path, monkeypatch, present: list[str], wanted: list[str]):
    """Run stage.sh on a temporary tree; return the process (it stops before CANFAR when nothing is missing)."""
    m = tmp_path / "minerva"
    monkeypatch.setenv("OZSTAR_MINERVA", str(m))
    for name in present:
        path = Path(ozroot.input_path(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    (cfgdir / "uds_f770w_stage.tsv").write_text("".join(f"arc:/x/{n}\t{n}\n" for n in wanted))
    env = {"PATH": "/usr/bin:/bin", "BASE": str(tmp_path), "RUN": str(tmp_path / "run"), "CFGDIR": str(cfgdir),
           "VENV": "x", "SRC": "x", "VOS": str(tmp_path / "vos"), "CFGS": "uds_f770w", "OZSTAR_MINERVA": str(m),
           "DATA": str(tmp_path / "data"), "HOME": str(tmp_path)}
    return subprocess.run(["bash", str(OZ / "jobs" / "stage.sh")], env=env, capture_output=True, text=True)


def test_stage_finds_what_is_already_in_the_version_directories(tmp_path, monkeypatch):
    names = [CATALOG, SEGMAP, MOSAIC, FRAMES, MIRI_MOSAIC]
    done = _stage(tmp_path, monkeypatch, present=names, wanted=names)
    assert done.returncode == 0, done.stderr
    assert "every input is already in" in done.stdout and "STAGE_DONE" in done.stdout


def test_stage_does_not_look_in_the_old_flat_directory_for_a_minerva_input(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / CATALOG).write_text("x")  # a MINERVA input in the old flat directory does not count
    done = _stage(tmp_path, monkeypatch, present=[MOSAIC], wanted=[CATALOG, MOSAIC])
    assert done.returncode != 0
    assert "to fetch: 1 of 2" in done.stdout  # the catalog is missing from its version directory, the mosaic is found


def test_upload_and_staging_checks_name_the_shared_directories(monkeypatch):
    import submit
    import upload_local

    seen: list[str] = []
    monkeypatch.setattr(submit, "ssh", lambda cmd, check=True: seen.append(cmd) or "")
    upload_local.remote_sizes()
    upload_local.remote_md5([CATALOG, MOSAIC])
    assert "/fred/oz030/data/minerva/*/mosaics" in seen[0] and "/fred/oz030/data/minerva/*/catalogs" in seen[0]
    assert f"/fred/oz030/data/minerva/uds/catalogs/n3.0_m3.1_v1.2.1.2/{CATALOG}" in seen[1]
    assert f"/fred/oz030/data/minerva/uds/mosaics/nircam/n3.0/{MOSAIC}" in seen[1]


def test_psf_grids_and_stpsf_data_are_one_group_directory_each(monkeypatch, tmp_path):
    monkeypatch.delenv("OZSTAR_PSF", raising=False)
    monkeypatch.delenv("OZSTAR_STPSF", raising=False)
    assert ozroot.psf_dir() == "/fred/oz030/data/psf"
    assert ozroot.stpsf_dir() == "/fred/oz030/data/stpsf-data"
    monkeypatch.setenv("OZSTAR_USER", "ilabbe")  # the same for every user
    assert ozroot.psf_dir() == "/fred/oz030/data/psf" and ozroot.stpsf_dir() == "/fred/oz030/data/stpsf-data"
    monkeypatch.setenv("OZSTAR_PSF", str(tmp_path / "psf"))
    monkeypatch.setenv("OZSTAR_STPSF", str(tmp_path / "stpsf"))
    assert ozroot.psf_dir() == str(tmp_path / "psf") and ozroot.stpsf_dir() == str(tmp_path / "stpsf")


@pytest.mark.parametrize("script", ["jobs/build_psfs.sh", "jobs/run.slurm", "jobs/stage.sh"])
def test_scripts_that_write_grids_leave_group_writable_files(script):
    text = (OZ / script).read_text()
    assert "umask 002" in text.split("set -euo pipefail")[1].splitlines()[1]


def test_shipped_grids_are_unpacked_group_writable(monkeypatch, tmp_path):
    import submit

    (tmp_path / "data" / "PSF").mkdir(parents=True)
    grid = "STDPSF_NRCA5_F444W_MJD59790_FOV4_GRID25_OS4.fits"
    (tmp_path / "data" / "PSF" / grid).write_bytes(b"x")
    seen: list = []
    monkeypatch.setattr(submit, "HERE", tmp_path / "examples" / "ozstar")
    monkeypatch.setattr(submit, "ssh", lambda cmd, check=True: seen.append(cmd) or "1")

    class _Run:
        returncode = 0

    def fake_run(cmd, stdin=None, **kw):
        seen.append(cmd)
        if stdin is not None:
            stdin.read()  # drain the tar stream, as ssh would
        return _Run()

    monkeypatch.setattr(submit.subprocess, "run", fake_run)
    submit.push_psf_grids(["STDPSF_NRC*_F444W_MJD*_FOV4_GRID25_OS4.fits"])
    assert any("umask 002 && mkdir -p /fred/oz030/data/psf" in str(c) for c in seen)
    assert any("umask 002 && tar -xf - -C /fred/oz030/data/psf" in str(c) for c in seen)


def test_staged_inputs_go_into_group_writable_directories():
    """stage.sh and upload_local.py create version directories with umask 002, so the next user can add to them."""
    assert "umask 002" in (OZ / "upload_local.py").read_text().split("def upload_one")[1]


@pytest.mark.parametrize("where, needs_job", [("shared", False), ("flat", True)])
def test_an_input_in_the_old_flat_directory_does_not_count_as_staged(monkeypatch, tmp_path, where, needs_job):
    """The configs read a MINERVA input from its shared directory only, so a copy in <base>/data needs a stage job."""
    import submit

    segmap = ozroot.input_path(SEGMAP) if where == "shared" else f"{ozroot.data_dir()}/{SEGMAP}"
    paths = [ozroot.input_path(MOSAIC), segmap]
    (tmp_path / "uds_f770w_stage.tsv").write_text("".join(f"arc:/x/{n}\t{n}\n" for n in (MOSAIC, SEGMAP)))
    monkeypatch.setattr(submit, "HERE", tmp_path)
    # what find prints: the name (%f) or the whole path (%p)
    monkeypatch.setattr(submit, "ssh", lambda cmd, check=True: "\n".join(
        Path(p).name if "%f" in cmd else p for p in paths))
    assert submit.fields_needing_stage(["uds_f770w"]) == ({"uds": ["uds_f770w"]} if needs_job else {})
