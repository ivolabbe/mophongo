"""Regression tests for the OzStar tooling in ``examples/ozstar`` (review group ozstar-tools).

The scripts drive a cluster, and nothing here reaches one. The Python helpers
run with ``submit.ssh`` and ``submit.upload`` replaced by recorders; the job
scripts run on temporary directories, with the remote commands (and, on a
machine without GNU findutils, ``find``, ``xargs`` and ``stat``) replaced by
stub executables placed first on ``PATH``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import types
from importlib import metadata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples" / "ozstar"
JOBS = EXAMPLES / "jobs"
BASE = "/fred/oz000/nobody/mophongo"


@pytest.fixture(scope="module")
def oz() -> types.SimpleNamespace:
    """The OzStar helper modules, imported without keeping their logging setup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    sys.path.insert(0, str(EXAMPLES))
    try:
        mods = {name: importlib.import_module(name)
                for name in ("ozroot", "submit", "upload_local", "campaign")}
    finally:
        sys.path.remove(str(EXAMPLES))
        root.handlers[:] = handlers
        root.setLevel(level)
    return types.SimpleNamespace(**mods)


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch, oz: types.SimpleNamespace) -> dict[str, list]:
    """Run3 of a cluster tree, with ssh and scp replaced by recorders."""
    monkeypatch.setenv("OZSTAR_USER", "nobody")
    monkeypatch.setenv("OZSTAR_BASE", BASE)
    monkeypatch.setenv("OZSTAR_RUN", "run3")
    calls: dict[str, list] = {"ssh": [], "upload": []}

    def ssh(command: str, check: bool = True) -> str:
        calls["ssh"].append(command)
        return ""

    def upload(paths: list[Path], dest: str) -> None:
        calls["upload"].append(([Path(p) for p in paths], dest))

    monkeypatch.setattr(oz.submit, "ssh", ssh)
    monkeypatch.setattr(oz.submit, "upload", upload)
    return calls


def _stub(path: Path, body: str) -> None:
    """Write an executable stub."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


# --------------------------------------------------------------- push_arc.sh

#: The CADC vos tools, with ``arc:<path>`` standing for ``$ARC_ROOT/<path>``.
#: ``vcp`` logs every transfer and fails for a destination containing
#: ``$VCP_FAIL``; ``sleep`` is a no-op so the retries cost nothing.
VOS_STUBS = {
    "vls": """#!/bin/bash
d="$ARC_ROOT/${1#arc:}"
[[ -d $d ]] || exit 1
cd "$d" && for f in *; do
    [[ -e $f ]] || continue
    if [[ -d $f ]]; then echo "$f/"; else echo "$f"; fi
done
""",
    "vcp": """#!/bin/bash
echo "${2#arc:}" >> "$ARC_ROOT/../vcp.log"
[[ -n ${VCP_FAIL:-} && $2 == *"$VCP_FAIL"* ]] && exit 1
cp "$1" "$ARC_ROOT/${2#arc:}"
""",
    "vmkdir": """#!/bin/bash
[[ $1 == -p ]] && shift
mkdir -p "$ARC_ROOT/${1#arc:}"
""",
    "vchmod": """#!/bin/bash
echo "$*" >> "$ARC_ROOT/../vchmod.log"
""",
    "openssl": """#!/bin/bash
echo "notAfter=Dec 16 00:00:00 2026 GMT"
""",
    "sleep": "#!/bin/bash\n",
}

#: Just the GNU behavior push_arc.sh relies on, for machines whose tools are BSD.
GNU_SHIMS = {
    "find": """
import os, sys
# find . -type f -printf '%P\\n'
root = sys.argv[1]
for d, _, files in os.walk(root):
    for f in files:
        print(os.path.relpath(os.path.join(d, f), root))
""",
    "stat": """
import os, sys
# stat -c %s FILE
print(os.path.getsize(sys.argv[-1]))
""",
    "xargs": """
import subprocess, sys
# xargs -d '\\n' -a FILE -P N -I {} CMD ...: CMD once per line, exit 123 if any failed
args, lines, rc = sys.argv[1:], [], 0
while args[0].startswith("-"):
    flag = args.pop(0)
    value = args.pop(0)
    if flag == "-a":
        lines = open(value).read().splitlines()
for line in lines:
    if subprocess.call([a.replace("{}", line) for a in args]) != 0:
        rc = 123
sys.exit(rc)
""",
}


def _is_gnu(tool: str) -> bool:
    proc = subprocess.run([tool, "--version"], capture_output=True, text=True)
    return proc.returncode == 0 and "GNU" in proc.stdout


@pytest.fixture
def arc(tmp_path: Path) -> dict:
    """A run directory on "/fred", an empty destination on "arc", and the stub tools."""
    vos = tmp_path / "venv-vos"
    for name, body in VOS_STUBS.items():
        _stub(vos / "bin" / name, body)
    for name, body in GNU_SHIMS.items():
        if not _is_gnu(name):
            _stub(vos / "bin" / name, f"#!{sys.executable}\n{body}")
    home = tmp_path / "home"
    (home / ".ssl").mkdir(parents=True)
    (home / ".ssl" / "cadcproxy.pem").write_text("certificate\n")
    arc_root = tmp_path / "arc"
    (arc_root / "projects" / "test" / "run3").mkdir(parents=True)

    run = tmp_path / "fred" / "run3"
    band = run / "uds" / "uds_f770w"
    (band / "stamps").mkdir(parents=True)
    (band / "uds_f770w_fit_table.fits").write_bytes(b"A" * 2880)
    (band / "uds_f770w.log").write_text("fit\n")
    (band / "stamps" / "s1.fits").write_bytes(b"\0" * 2880)
    (band / "stamps" / "s2.fits.gz").write_bytes(b"\x1f\x8b already gzipped")
    (run / "README.md").write_text("# run3\n")
    env = {**os.environ, "SRCDIR": str(run), "DEST": "arc:projects/test/run3",
           "VOS": str(vos), "JOBS": "2", "COMPRESS": "0", "DRYRUN": "0",
           "HOME": str(home), "ARC_ROOT": str(arc_root)}
    env.pop("VCP_FAIL", None)
    return {"run": run, "band": band, "env": env, "arc": arc_root / "projects" / "test" / "run3",
            "vcp_log": tmp_path / "vcp.log"}


def _push(arc: dict, **env: str) -> subprocess.CompletedProcess:
    """Run push_arc.sh once, as the datamover job would."""
    arc["vcp_log"].unlink(missing_ok=True)
    return subprocess.run(["bash", str(JOBS / "push_arc.sh")], env={**arc["env"], **env},
                          capture_output=True, text=True, timeout=120)


def _sent(arc: dict) -> list[str]:
    log = arc["vcp_log"]
    return log.read_text().split() if log.exists() else []


def test_push_arc_resends_tables_rewritten_in_place(arc: dict) -> None:
    """F108: after a photometry pass rewrites the fit table and log in place, a second push updates them on arc."""
    first = _push(arc)
    assert first.returncode == 0, first.stderr
    table = arc["band"] / "uds_f770w_fit_table.fits"
    # the pass archives the fit's table and writes the current one, same size
    shutil.copy(table, arc["band"] / "uds_f770w_fit_table.v1.fits")
    table.write_bytes(b"B" * 2880)
    with open(arc["band"] / "uds_f770w.log", "a") as handle:
        handle.write("phot pass\n")

    second = _push(arc)
    assert second.returncode == 0, second.stderr
    on_arc = arc["arc"] / "uds" / "uds_f770w"
    assert (on_arc / "uds_f770w_fit_table.fits").read_bytes() == table.read_bytes()
    assert (on_arc / "uds_f770w.log").read_text() == "fit\nphot pass\n"
    assert (on_arc / "uds_f770w_fit_table.v1.fits").read_bytes() == b"A" * 2880
    # what was not rewritten is not sent again
    assert "projects/test/run3/uds/uds_f770w/stamps/s1.fits" not in _sent(arc)


def test_push_arc_compressed_push_resumes(arc: dict) -> None:
    """F216: with COMPRESS=1 a resubmitted push skips files already stored as <name>.gz."""
    first = _push(arc, COMPRESS="1")
    assert first.returncode == 0, first.stderr
    stamps = arc["arc"] / "uds" / "uds_f770w" / "stamps"
    assert sorted(p.name for p in stamps.iterdir()) == ["s1.fits.gz", "s2.fits.gz"]

    second = _push(arc, COMPRESS="1")
    assert second.returncode == 0, second.stderr
    resent = [f for f in _sent(arc) if "/stamps/" in f]
    assert resent == [], f"resent on resume: {resent}"


def test_push_arc_fails_when_a_file_was_not_sent(arc: dict) -> None:
    """F217: a file vcp could not deliver makes the job exit non-zero without PUSH_DONE."""
    proc = _push(arc, VCP_FAIL="s1.fits")
    assert "FAILED uds/uds_f770w/stamps/s1.fits" in proc.stderr
    assert proc.returncode != 0
    assert "PUSH_DONE" not in proc.stdout
    assert "PUSH_INCOMPLETE" in proc.stderr


def test_push_arc_clean_push_reports_done(arc: dict) -> None:
    """F217 companion: a push where every file arrives still exits 0 with PUSH_DONE."""
    proc = _push(arc)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.rstrip().endswith("PUSH_DONE")
    assert (arc["arc"] / "uds" / "uds_f770w" / "stamps" / "s1.fits").exists()


# ------------------------------------------------------------- constraints


# ------------------------------------------------------------ upload_local.py

def _upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oz: types.SimpleNamespace,
            remote: dict[str, bytes], local: dict[str, bytes],
            extra: list[str]) -> tuple[list[str], list[str]]:
    """Run upload_local.main() against a fake data directory; return (uploaded, ssh commands)."""
    monkeypatch.setenv("OZSTAR_USER", "nobody")
    monkeypatch.setenv("OZSTAR_BASE", BASE)
    commands: list[str] = []
    sent: list[str] = []

    def ssh(command: str, check: bool = True) -> str:
        commands.append(command)
        if command.startswith("find "):
            return "".join(f"{len(b)} {n}\n" for n, b in remote.items())
        if "md5sum" in command:
            return "".join(f"{hashlib.md5(b).hexdigest()}  {n}\n"
                           for n, b in remote.items() if n in command)
        return ""

    keys = ["sci_lo", "catalog", "wht_lo"]
    cfg: dict[str, str] = {"name": "a2744_f770w"}
    for key, (name, data) in zip(keys, local.items()):
        path = tmp_path / name
        path.write_bytes(data)
        cfg[key] = str(path)
    cfg_path = tmp_path / "a2744_f770w.json"
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(oz.submit, "ssh", ssh)
    monkeypatch.setattr(oz.upload_local, "upload_one", lambda path, base: sent.append(base))
    monkeypatch.setattr(sys, "argv", ["upload_local.py", str(cfg_path), "--out-dir",
                                      str(tmp_path), *extra])
    oz.upload_local.main()
    return sent, commands


#: On /fred: the first bCG subtraction and a staged catalog.
REMOTE = {"sci.fits": b"1" * 2880, "cat.fits": b"c" * 5760}
#: On the laptop: the subtraction redone on the same grid (same size), the catalog unchanged.
LOCAL = {"sci.fits": b"7" * 2880, "cat.fits": b"c" * 5760}


# ------------------------------------------------------------------ submit.py

def _cluster_config(directory: Path, name: str, out_dir: str) -> None:
    """An ozify.py output pair for ``name`` with the given out_dir."""
    (directory / f"{name}_ozstar.json").write_text(json.dumps(
        {"name": name, "out_dir": out_dir, "psf": {"dir": f"{BASE}/PSF"}}))
    (directory / f"{name}_stage.tsv").write_text(f"arc:projects/x/{name}.fits\t{name}.fits\n")


# ---------------------------------------------------------------- campaign.py
