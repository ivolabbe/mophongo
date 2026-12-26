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

def test_push_sends_release_constraints_with_job_scripts(oz: types.SimpleNamespace,
                                                         cluster: dict) -> None:
    """F241: ``submit.py push`` ships the release venv's pins to ``bin/``, where setup_env.sh reads them."""
    oz.submit.push([])
    sent = [p.name for paths, dest in cluster["upload"] if dest == f"{BASE}/bin" for p in paths]
    assert "constraints.txt" in sent


def test_release_constraints_satisfy_pyproject() -> None:
    """F241: every dependency in pyproject.toml is pinned by jobs/constraints.txt, inside its range."""
    import tomllib

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    pins: dict[str, Version] = {}
    for line in (JOBS / "constraints.txt").read_text().splitlines():
        name, sep, version = line.strip().partition("==")
        if sep:
            pins[canonicalize_name(name)] = Version(version)
    deps = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["dependencies"]
    for dep in deps:
        req = Requirement(dep)
        if req.url:  # psfquilt: pinned by its git tag
            continue
        pin = pins.get(canonicalize_name(req.name))
        assert pin is not None, f"{req.name} is not pinned"
        assert pin in req.specifier, f"{req.name}=={pin} is outside {req.specifier}"


def test_setup_env_installs_against_pushed_constraints(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       oz: types.SimpleNamespace,
                                                       cluster: dict) -> None:
    """F241: after ``push``, setup_env.sh installs the run's venv with the release constraints."""
    root = tmp_path / "root"

    def copy_up(paths: list[Path], dest: str) -> None:
        target = root / dest.lstrip("/")
        target.mkdir(parents=True, exist_ok=True)
        for p in paths:
            shutil.copy(p, target / Path(p).name)

    monkeypatch.setattr(oz.submit, "upload", copy_up)
    oz.submit.push([])

    base = root / BASE.lstrip("/")
    run = base / "run3"
    venv, vos, src = run / "config" / "venv", base / "bin" / "venv-vos", run / "config" / "mophongo"
    (src / ".git").mkdir(parents=True)
    stubs = tmp_path / "stubs"
    _stub(stubs / "module", "#!/bin/bash\n")
    _stub(stubs / "git", "#!/bin/bash\n[[ $* == *rev-parse* ]] && echo abc1234\nexit 0\n")
    pip_log = tmp_path / "pip.log"
    for env_dir in (venv, vos):
        _stub(env_dir / "bin" / "python", "#!/bin/bash\necho stub\n")
        _stub(env_dir / "bin" / "pip", f'#!/bin/bash\necho "$@" >> {shlex.quote(str(pip_log))}\n')
    _stub(vos / "bin" / "vcp", "#!/bin/bash\n")
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "BASE": str(base),
           "RUN": str(run), "CFGDIR": str(run / "config"), "VENV": str(venv),
           "SRC": str(src), "VOS": str(vos), "STPSF": ""}
    env.pop("CONSTRAINTS", None)
    proc = subprocess.run(["bash", str(base / "bin" / "setup_env.sh")], env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ENV_DONE" in proc.stdout
    assert f"-c {base}/bin/constraints.txt -e {src}" in pip_log.read_text()


def test_run_log_records_dependency_versions(tmp_path: Path) -> None:
    """F241: the run log header names the numpy, scipy, astropy, photutils, drizzlepac and stpsf versions."""
    from mophongo.pipeline import Pipeline

    stub = types.SimpleNamespace(out_dir=tmp_path, run_config=types.SimpleNamespace(name="demo"))
    with Pipeline.log_run(stub, tmp_path / "demo.log"):
        pass
    lines = (tmp_path / "demo.log").read_text().splitlines()
    line = next((ln for ln in lines if ln.startswith("packages ")), "")
    for pkg in ("numpy", "scipy", "astropy", "photutils", "drizzlepac", "stpsf"):
        try:
            want = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            want = "not installed"
        assert f"{pkg} {want}" in line, f"run log has no {pkg} version: {line!r}"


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


def test_upload_local_stops_on_same_size_changed_input(tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch,
                                                       oz: types.SimpleNamespace) -> None:
    """F105: an input regenerated with the same byte count is not taken as staged; it asks for --replace."""
    with pytest.raises(SystemExit, match="--replace"):
        _upload(tmp_path, monkeypatch, oz, REMOTE, LOCAL, [])


def test_upload_local_replace_sends_same_size_changed_input(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch,
                                                            oz: types.SimpleNamespace) -> None:
    """F105: with --replace the regenerated same-size input is sent, and the unchanged one is not."""
    sent, _ = _upload(tmp_path, monkeypatch, oz, REMOTE, LOCAL, ["--replace"])
    assert sent == ["sci.fits"]


def test_upload_local_hashes_only_equal_size_inputs(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch,
                                                    oz: types.SimpleNamespace) -> None:
    """F105 companion: an identical input stays put, and a size mismatch is decided without hashing."""
    remote = {"sci.fits": b"1" * 2880, "cat.fits": b"c" * 5760}
    local = {"sci.fits": b"1" * 2880, "cat.fits": b"c" * 8640}
    sent, commands = _upload(tmp_path, monkeypatch, oz, remote, local, ["--replace"])
    assert sent == ["cat.fits"]
    assert not any("cat.fits" in c for c in commands if "md5sum" in c)


# ------------------------------------------------------------------ submit.py

def _cluster_config(directory: Path, name: str, out_dir: str) -> None:
    """An ozify.py output pair for ``name`` with the given out_dir."""
    (directory / f"{name}_ozstar.json").write_text(json.dumps(
        {"name": name, "out_dir": out_dir, "psf": {"dir": f"{BASE}/PSF"}}))
    (directory / f"{name}_stage.tsv").write_text(f"arc:projects/x/{name}.fits\t{name}.fits\n")


def test_push_refuses_config_written_for_another_run(tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch,
                                                     oz: types.SimpleNamespace,
                                                     cluster: dict) -> None:
    """F209: a config ozified under run2 is not pushed into run3, where its jobs would overwrite run2."""
    monkeypatch.setattr(oz.submit, "HERE", tmp_path)
    _cluster_config(tmp_path, "uds_f770w", f"{BASE}/run2/uds/uds_f770w")
    with pytest.raises(SystemExit, match="ozify"):
        oz.submit.push(["uds_f770w"])
    assert not any(dest == f"{BASE}/run3/config" for _, dest in cluster["upload"])


def test_push_uploads_config_written_for_this_run(tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch,
                                                  oz: types.SimpleNamespace,
                                                  cluster: dict) -> None:
    """F209 companion: a config ozified under the current run is pushed as before."""
    monkeypatch.setattr(oz.submit, "HERE", tmp_path)
    _cluster_config(tmp_path, "uds_f770w_trial", f"{BASE}/run3/uds/uds_f770w_trial")
    oz.submit.push(["uds_f770w_trial"])
    files = [tmp_path / "uds_f770w_trial_ozstar.json", tmp_path / "uds_f770w_trial_stage.tsv"]
    assert (files, f"{BASE}/run3/config") in cluster["upload"]


@pytest.mark.parametrize("aperture_ee, pushed", [(0.5, True), (0.7, False)])
def test_push_compares_the_settings_with_the_source_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           oz: types.SimpleNamespace, cluster: dict,
                                                           aperture_ee: float, pushed: bool) -> None:
    """F107: ozify.py changes paths and the trial patch only; any other difference is a source changed since then."""
    here = tmp_path / "ozstar"
    here.mkdir()
    (tmp_path / "minerva").mkdir()
    source = {"name": "uds_f770w", "out_dir": "uds_f770w", "sci_lo": "/data/UDS/m3.1/sci.fits",
              "trial": {"center": [34.3, -5.2], "radius": 0.5}, "psf": {"dir": "/data/PSF", "size": 4.0},
              "fit": {"phot": {"aperture_ee": 0.5}}}
    (tmp_path / "minerva" / "uds_f770w.json").write_text("# a comment line\n" + json.dumps(source))
    out_dir = f"{BASE}/run3/uds/uds_f770w_v"
    cluster_config = source | {
        "name": "uds_f770w_v", "out_dir": out_dir, "sci_lo": "/cluster/m/sci.fits", "trial": None,
        "repair_cache_path": "../uds_repair_cache.fits", "psf": {"dir": "/cluster/psf", "size": 4.0},
        "fit": {"phot": {"aperture_ee": aperture_ee}}}
    (here / "uds_f770w_v_ozstar.json").write_text(json.dumps(cluster_config))
    (here / "uds_f770w_v_stage.tsv").write_text("arc:projects/x/sci.fits\tsci.fits\n")
    monkeypatch.setattr(oz.submit, "HERE", here)
    if pushed:
        oz.submit.push(["uds_f770w_v"])
    else:
        with pytest.raises(SystemExit, match=r"fit\.phot\.aperture_ee 0\.7 \(source 0\.5\)"):
            oz.submit.push(["uds_f770w_v"])
    assert any(dest == f"{BASE}/run3/config" for _, dest in cluster["upload"]) == pushed


# ---------------------------------------------------------------- campaign.py

def test_run_readme_keeps_earlier_launches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                           oz: types.SimpleNamespace, cluster: dict) -> None:
    """F213: a run launched in two parts keeps both launches' bands and commits in its README."""
    monkeypatch.setenv("OZSTAR_RUN", "run5")
    remote: dict[str, str] = {}

    def ssh(command: str, check: bool = True) -> str:
        return remote.get(shlex.split(command)[1], "") if command.startswith("cat ") else ""

    def upload(paths: list[Path], dest: str) -> None:
        for p in paths:
            remote[f"{dest}/{Path(p).name}"] = Path(p).read_text()

    monkeypatch.setattr(oz.submit, "ssh", ssh)
    monkeypatch.setattr(oz.submit, "upload", upload)
    monkeypatch.setattr(oz.submit, "WORK", tmp_path / "work")

    def launch(stamp: str, commit: str, names: list[str], note: str) -> None:
        monkeypatch.setattr(oz.campaign, "LAUNCH", stamp, raising=False)
        monkeypatch.setattr(oz.campaign, "readme_commit", lambda ref, probe=True: commit)
        cfgs = []
        for name in names:
            cfg = tmp_path / f"{name}.json"
            cfg.write_text(json.dumps({"name": name}))
            cfgs.append(cfg)
        # written before setup and again after sync_src, as main() does
        oz.campaign.write_run_readme(names, cfgs, note, dry=False)
        oz.campaign.write_run_readme(names, cfgs, note, dry=False)

    launch("2026-12-01 10:00:00 UTC", "aaaaaaa", ["uds_f770w", "uds_f1000w"], "UDS release fit")
    launch("2026-12-08 09:00:00 UTC", "bbbbbbb", ["cosmos_f770w"], "")
    text = remote[f"{BASE}/run5/README.md"]
    assert text.splitlines().count("# run5") == 1
    assert "UDS release fit" in text and "uds_f1000w" in text and "`aaaaaaa`" in text
    assert "cosmos_f770w" in text and "`bbbbbbb`" in text
    assert text.count("`aaaaaaa`") == 1, "the second write of a launch duplicated it"


# ------------------------------------------------------------- sync and the venv

@pytest.mark.parametrize("script", ["ozstar/jobs/sync_src.sh", "canfar/jobs/update_src.sh"])
def test_sync_stops_when_the_dependencies_changed(tmp_path: Path, script: str) -> None:
    """A sync leaves the venv alone, so it may not bring in a commit with another pyproject.toml."""
    def git(where: Path, *args: str) -> str:
        cmd = ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@t", *args]
        return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()

    def commit(name: str, text: str) -> str:
        (origin / name).write_text(text)
        git(origin, "add", "-A")
        git(origin, "commit", "-qm", name)
        return git(origin, "rev-parse", "HEAD")

    origin, cfg = tmp_path / "origin", tmp_path / "run1" / "config"
    origin.mkdir()
    cfg.mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    commit("pyproject.toml", "old")
    git(tmp_path, "clone", "-q", str(origin), str(cfg / "mophongo"))
    _stub(tmp_path / "stubs" / "module", "#!/bin/bash\n")
    _stub(cfg / "venv" / "bin" / "python", "#!/bin/bash\n")
    env = {**os.environ, "PATH": f"{tmp_path / 'stubs'}:{os.environ['PATH']}", "BASE": str(tmp_path),
           "RUN": str(tmp_path), "CFGDIR": str(cfg), "VENV": str(cfg / "venv"), "SRC": str(cfg / "mophongo")}

    def sync() -> tuple[int, str]:
        proc = subprocess.run(["bash", str(REPO / "examples" / script)], env=env, capture_output=True, text=True)
        return proc.returncode, git(cfg / "mophongo", "rev-parse", "HEAD")

    code = commit("code.py", "new code")
    assert sync() == (0, code)
    commit("pyproject.toml", "new dependency")
    assert sync() == (1, code)


def test_sync_sends_its_own_script_first(oz: types.SimpleNamespace, cluster: dict,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The copy in ``bin/`` is as old as the last ``push`` and may lack the stop."""
    monkeypatch.setattr(oz.submit, "ssh_stream", lambda command: 0)
    oz.submit.sync_src()
    assert cluster["upload"] == [([JOBS / "sync_src.sh"], f"{BASE}/bin")]
