#!/usr/bin/env python
"""Drive mophongo runs on OzStar (Ngarrgu Tindebeek) over ssh and SLURM.

OzStar is the opposite of CANFAR in the two ways that shape this file. Compute
is ordinary ssh and ``sbatch`` rather than a REST API, so jobs chain with
``--dependency`` instead of a laptop-side process blocking on each stage. And
the MINERVA data are not there: everything a config names is copied from CANFAR
arc onto ``/fred`` first, by a job on the ``datamover`` partition, because
ordinary compute nodes have no internet at all. Those copies sit above the run
directory and are shared by every run in the tree, so ``stage`` submits a job
only for a field that is short of an input - which is what lets a re-fit of a
staged release run without touching CANFAR, or a CADC certificate, at all.

    python submit.py cert                    # push the CADC proxy certificate
    python submit.py setup                   # clone mophongo, build the venv
    python submit.py sync                    # git pull, leaving the venv alone
    python submit.py push  uds_f770w ...     # upload job scripts and configs
    python submit.py psf   uds_f770w ...     # build ePSF grids on the login node
    python submit.py latest [--get]          # newest MINERVA release on arc, scanned from OzStar
    python submit.py stage uds_f770w ...     # datamover job: arc -> /fred/data
    python submit.py run   uds_f770w ...     # one SLURM job per config
    python submit.py status                  # the queue
    python submit.py logs  uds_f770w         # tail a job's log
    python submit.py fetch uds_f770w         # pull the small outputs down
    python submit.py cancel                  # scancel the campaign

``stage`` and ``run`` print the job ids they submit and accept ``--after``, so a
campaign is a dependency graph submitted in one go and nothing afterwards
depends on the laptop staying awake.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shlex
import subprocess
import time
from pathlib import Path

import ozroot

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("submit")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                     # mophongo/
# This directory is staging only - launch scripts and configs, all tracked and
# all small. Anything a command produces goes under scratch/, which is
# gitignored: outputs must never land in the staging tree.
WORK = REPO / "scratch" / "ozstar"
JOB_PREFIX = "moph"

#: Staging needs internet, which only these nodes have. It has to be given on
#: the sbatch command line: a site plugin reassigns the partition of a job that
#: names it in a #SBATCH directive alone, and the job then lands on a compute
#: node that cannot reach CANFAR. Fits leave the partition to the scheduler.
STAGE_PARTITION = "datamover"

#: Cores per fit. The fitting path is largely serial - a full-field run
#: measured 6.1% of 16 cores - so these buy threaded BLAS in the dense scene
#: solves and, mostly, a share of the node rather than a linear speed-up.
#:
#: Wall clock per band, same code and data:
#:
#:     16 cores (v1.0b)   41-69 min
#:      8 cores (run3)    1h27-1h35
#:     32 cores (run4)    under test
#:
#: Halving the cores nearly doubled the time, and that is not arithmetic - it
#: is co-tenancy. What a request really buys is a share of one milan node
#: (64 cores, 250 GB), and whichever of cores or memory binds first sets how
#: many fits land on it:
#:
#:     16 cores / 96 GB  ->  memory binds, 2 fits per node   (v1.0b, fast)
#:      8 cores / 72 GB  ->  memory binds, 3 fits per node   (run3, slow)
#:     32 cores / 72 GB  ->  cores bind,   2 fits per node   (run4)
#:
#: Three memory-bound fits sharing one node's bandwidth is the slow case, so
#: the fix is anything that gets back to two. Cores are one lever; asking 96 GB
#: everywhere is the other, and it would buy OOM headroom at the same time
#: (cosmos_f770w peaked at 67.5 GB against a 72 GB request). Revert to 16 if 32
#: does not pay: the fair-share cost is real and doubles with the request.
DEFAULT_CORES = 32

#: GB per fit. 96 for every field, which does two jobs at once.
#:
#: Headroom: peak is set by the detection grid and segmap, so it tracks the
#: *field* rather than the band - the four UDS bands measured 53.3-57.4 GB, a
#: spread of 4 GB - but COSMOS F770W peaked at 67.5 GB, 94% of a 72 GB request.
#: A run that exceeds its request is killed with no Python traceback, which
#: reads as a mysterious silent failure; if a band dies without one, check
#: `sacct -j <id>.batch --format=MaxRSS` before anything else.
#:
#: Packing: 96 GB binds at two fits per milan node (250 GB) where 72 allowed
#: three, and three memory-bound fits sharing one node's bandwidth is what made
#: the run3 bands take 1h27-1h35 against 41-69 min at two per node. So the
#: larger request buys throughput and safety with the same knob.
#:
#: EGS measured lower than the others (29-59 GB), not higher as its 1.4x
#: detection grid suggested, so it no longer needs a special case.
DEFAULT_MEM_GB = 96
MEM_GB_BY_FIELD: dict[str, int] = {}


def mem_for(name: str, override: int | None = None) -> int:
    """GB to request for one config."""
    if override is not None:
        return override
    return MEM_GB_BY_FIELD.get(name.split("_")[0], DEFAULT_MEM_GB)

#: Outputs small enough to be worth having locally. The residual, the stamps
#: and the scene PNGs stay on /fred; a full field writes tens of GB of them.
FETCH = ["{name}_fit_table.fits", "{name}_scene_catalog.csv", "{name}.log"]
PSF_FETCH = ["{name}_psf_lo.fits", "{name}_psf_lo.geojson", "{name}_psf_hi.fits", "{name}_psf_hi.geojson"]


# --- plumbing ---------------------------------------------------------------


def ssh(command: str, check: bool = True) -> str:
    """Run one command on the login node and return its stdout."""
    proc = subprocess.run(["ssh", ozroot.ssh_target(), command],
                          capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"ssh failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def ssh_stream(command: str) -> int:
    """Run one command on the login node with its output on the terminal."""
    return subprocess.run(["ssh", ozroot.ssh_target(), command]).returncode


def job_env(extra: dict[str, str] | None = None) -> str:
    """``VAR=value ...`` prefix for a job script run directly on the login node."""
    env = {"BASE": ozroot.base_root(), "RUN": ozroot.run_root(),
           "CFGDIR": ozroot.config_dir(), "DATA": ozroot.data_dir(), "OZSTAR_MINERVA": ozroot.minerva_dir(),
           "PSFDIR": ozroot.psf_dir(), "BIN": ozroot.bin_dir(),
           "SRC": ozroot.src_dir(), "VENV": ozroot.venv_dir(),
           "VOS": ozroot.vos_dir(), "STPSF": ozroot.stpsf_dir(),
           **(extra or {})}
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())


def upload(paths: list[Path], dest: str) -> None:
    """Copy files to an absolute destination on the cluster with scp.

    Absolute rather than relative to the run tree: job scripts go to the shared
    ``bin/`` and configs to ``<run>/config/``, which are no longer siblings.

    scp rather than rsync: macOS ships openrsync, which does not have all of
    rsync's flags, and everything uploaded here is small - the mophongo source
    is cloned on the login node, not pushed.
    """
    if not paths:
        return
    ssh(f"mkdir -p {shlex.quote(dest)}")
    proc = subprocess.run(["scp", "-q", *[str(p) for p in paths],
                           f"{ozroot.ssh_target()}:{dest}/"])
    if proc.returncode != 0:
        raise SystemExit(f"scp failed ({proc.returncode})")


def sbatch(script: str, job_name: str, env: dict[str, str],
           after: str | None = None, extra: list[str] | None = None,
           log_dir: str | None = None) -> str:
    """Submit one job and return its id.

    Parameters go through ``--export`` rather than being baked into the script,
    so one script serves every config.

    ``log_dir`` is where the job's stdout lands, and for a fit it defaults to
    that band's ``out_dir``: the SLURM log belongs with the products it
    produced, alongside the pipeline's own ``<name>.log``, so a result and the
    record of how it was computed travel together. Jobs with no single output
    directory - staging a whole field, building grids - fall back to
    ``<run>/logs``. SLURM will not create the directory, so it is made here.
    """
    run = ozroot.run_root()
    exports = ",".join(f"{k}={v}" for k, v in
                       {"BASE": ozroot.base_root(), "RUN": run,
                        "CFGDIR": ozroot.config_dir(), "DATA": ozroot.data_dir(), "OZSTAR_MINERVA": ozroot.minerva_dir(),
                        "PSFDIR": ozroot.psf_dir(), "BIN": ozroot.bin_dir(),
                        "SRC": ozroot.src_dir(), "VENV": ozroot.venv_dir(),
                        "VOS": ozroot.vos_dir(),
                        "STPSF": ozroot.stpsf_dir(), **env}.items())
    dest = log_dir or f"{run}/logs"
    flags = ["--parsable", f"--job-name={job_name}",
             f"--output={dest}/{job_name}-%j.out",
             f"--export=ALL,{exports}"]
    if after:
        flags.append(f"--dependency=afterok:{after}")
    flags += extra or []
    command = (f"mkdir -p {shlex.quote(dest)} && cd {shlex.quote(run)} && sbatch "
               + " ".join(shlex.quote(f) for f in flags)
               + f" {shlex.quote(ozroot.bin_dir())}/{script}")
    jobid = ssh(command).strip().split(";")[0]
    log.info("%-30s %s%s", job_name, jobid, f"  (after {after})" if after else "")
    return jobid


def by_field(names: list[str]) -> dict[str, list[str]]:
    """Group config names by field, preserving order."""
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(name.split("_")[0], []).append(name)
    return groups


# --- steps (importable by campaign.py, which needs the job ids) --------------


#: PSF grid patterns worth shipping when they already exist locally: the F444W
#: photometry grids, the 30" halo grids `repair_saturated` uses, and the
#: per-band MIRI grids.
PSF_GLOBS = ["*_NRC*_F444W_MJD*_GRID25_OS4.fits",
             "*_NRC*_F444W_MJD*_FOV30_GRID1_OS4.fits",
             "*_MIRI_*_MJD*_GRID9_OS4.fits"]


def source_config(name: str, config_dir: Path | None = None) -> Path | None:
    """The run config that ozify.py rewrote into ``<name>_ozstar.json``.

    It has the same name, less an ozify ``--suffix`` (the longest match wins),
    in ``config_dir`` or, by default, in ``examples/minerva`` or
    ``examples/uncovered``. None when there is no such file.
    """
    dirs = [config_dir] if config_dir else [HERE.parent / "minerva", HERE.parent / "uncovered"]
    found = [p for d in dirs for p in sorted(d.glob("*.json")) if name.startswith(p.stem)]
    return max(found, key=lambda p: len(p.stem), default=None)


def run_settings(path: Path) -> dict[str, object]:
    """The settings of a run config that ozify.py does not change, nested keys joined by dots, paths as file names."""
    def flat(block: dict, prefix: str = "") -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in block.items():
            if isinstance(value, dict):
                out |= flat(value, f"{prefix}{key}.")
            else:
                out[prefix + key] = Path(value).name if isinstance(value, str) and "/" in value else value
        return out

    config = json.loads(re.sub(r"(?m)^\s*#.*$", "", path.read_text()))
    return {k: v for k, v in flat({k: v for k, v in config.items() if k != "trial"}).items()
            if k not in ("name", "out_dir", "repair_cache_path", "psf.dir")}


def check_against_source(name: str, config_dir: Path | None = None) -> None:
    """Stop when ``<name>_ozstar.json`` differs from its source config in more than paths and trial patch.

    A cluster config is a copy made when ozify.py last ran. After a change to
    the source, a push without ozify.py would run the old settings.
    """
    source = source_config(name, config_dir)
    if source is None:
        log.warning("%s: no source config found, settings not compared; give --config-dir", name)
        return
    want, got = run_settings(source), run_settings(HERE / f"{name}_ozstar.json")
    diff = [f"{k} {got.get(k, '(none)')} (source {want.get(k, '(none)')})"
            for k in sorted(want.keys() | got.keys()) if want.get(k, "(none)") != got.get(k, "(none)")]
    if diff:
        raise SystemExit(f"{name}_ozstar.json differs from {source}: {'; '.join(diff)}. Re-run ozify.py")


def push(names: list[str], psf_globs: list[str] | None = None,
         config_dir: Path | None = None) -> None:
    """Upload the job scripts and, if named, the rewritten configs.

    The mophongo source is not uploaded: ``setup`` clones it from GitHub on the
    login node, which reaches it far faster than a laptop uplink does.

    ``psf_globs`` additionally ships local ePSF grids. That is an optimisation,
    not a requirement - ``bin/build_psfs.sh`` builds whatever is missing - but
    building a grid needs a MAST query for the wavefront OPD and so can only
    happen on the login node, one field at a time. Grids that already exist on
    a laptop are much cheaper to copy than to rebuild.

    ``config_dir`` holds the source configs, see :func:`source_config`.
    """
    # files only: importing a job module leaves a __pycache__ directory here,
    # and scp refuses a directory without -r
    scripts = sorted(p for p in (HERE / "jobs").glob("*") if p.is_file())
    upload(scripts, ozroot.bin_dir())
    ssh(f"chmod +x {shlex.quote(ozroot.bin_dir())}/*")
    files: list[Path] = []
    for name in names:
        for suffix in (f"{name}_ozstar.json", f"{name}_stage.tsv"):
            path = HERE / suffix
            if not path.exists():
                raise SystemExit(f"missing {path}; run ozify.py first")
            files.append(path)
        # ozify.py froze the run into out_dir. A config written under another
        # OZSTAR_RUN or OZSTAR_BASE would write over that run's products.
        got = json.loads((HERE / f"{name}_ozstar.json").read_text()).get("out_dir")
        if got != ozroot.out_dir(name):
            raise SystemExit(f"{name}_ozstar.json writes to {got}, not "
                             f"{ozroot.out_dir(name)}; re-run ozify.py under the "
                             "current OZSTAR_RUN and OZSTAR_BASE")
        check_against_source(name, config_dir)
    upload(files, ozroot.config_dir())
    log.info("pushed %d job script(s), %d config file(s)", len(scripts), len(files))
    if psf_globs:
        push_psf_grids(psf_globs)


def push_psf_grids(psf_globs: list[str]) -> None:
    """Ship local ePSF grids as one tarball.

    Streamed through a single ssh rather than scp'd file by file: the grids are
    a few hundred files of a few MB each, and per-file round trips over this
    link ran at about four files a minute against a couple of minutes for the
    whole tar. Extraction overwrites, so a partial earlier copy is repaired
    rather than left truncated.
    """
    psf_dir = HERE.parent.parent / "data" / "PSF"
    grids = sorted({g for pat in psf_globs for g in psf_dir.glob(pat)})
    if not grids:
        raise SystemExit(f"no PSF grids matched {psf_globs} under {psf_dir}")
    total = sum(g.stat().st_size for g in grids)
    dest = ozroot.psf_dir()
    ssh(f"umask 002 && mkdir -p {shlex.quote(dest)}")
    log.info("shipping %d PSF grid(s), %.0f MB", len(grids), total / 1e6)
    tar = subprocess.Popen(
        ["tar", "-cf", "-", "-C", str(psf_dir), *[g.name for g in grids]],
        stdout=subprocess.PIPE)
    unpack = subprocess.run(
        ["ssh", ozroot.ssh_target(), f"umask 002 && tar -xf - -C {shlex.quote(dest)}"],
        stdin=tar.stdout)
    tar.stdout.close()
    if tar.wait() != 0 or unpack.returncode != 0:
        raise SystemExit("PSF grid transfer failed")
    log.info("PSF grids on %s: %s", dest,
             ssh(f"ls {shlex.quote(dest)} | wc -l").strip())


def build_psfs(names: list[str]) -> str:
    """Start the login-node ePSF build and return its log path.

    Not a SLURM job, and it cannot become one: stpsf resolves each exposure's
    date to a wavefront OPD by querying MAST, compute nodes have no DNS or
    route, and datamover nodes (which do have internet) have no module tree to
    run mophongo from.

    Detached rather than streamed. The build runs for hours, and the first
    attempt died partway through when the driving ssh dropped and the remote
    bash took the SIGHUP with it. Poll the returned log with
    :func:`wait_for_psf_build`.
    """
    script = f"{ozroot.bin_dir()}/build_psfs.sh"
    out = ssh(f"{job_env({'CFGS': ' '.join(names)})} bash {shlex.quote(script)}")
    log.info("%s", out.strip())
    for line in out.splitlines():
        if line.startswith("LOG="):
            return line[len("LOG="):].strip()
    raise SystemExit(f"PSF build did not report a log path: {out.strip()}")


def wait_for_psf_build(log_path: str, poll: int = 60, stall: int = 20) -> None:
    """Block until the detached grid build writes ``PSF_BUILD_DONE``.

    The build is the one part of an OzStar campaign that a SLURM dependency
    cannot express, because it is not a SLURM job: it is a detached process on
    the login node. So the laptop waits on it the way ``examples/canfar`` waits
    on its ``psf`` phase, and only for this one step - everything the campaign
    submits afterwards is chained with ``afterok`` and needs nobody watching.

    Liveness is judged by the log growing, not by the process existing.
    ``nt.swin.edu.au`` round-robins over four login nodes, so a second ssh
    usually lands somewhere the build's pid means nothing, while ``/fred`` shows
    its log from all of them. A log that has not grown for ``stall`` polls is
    reported as dead rather than waited on forever.
    """
    quoted = shlex.quote(log_path)
    last, idle = -1, 0
    while True:
        # Size and the done-marker in one round trip: this loops for hours.
        # `grep -q` rather than `grep -c`, because `grep -c` prints its count
        # *and* exits 1 when the count is zero, so `|| echo 0` fired as well
        # and the reply carried three tokens instead of two. The parse below
        # then fell to its (0, 0) branch on every poll, which reads as a log
        # that never grows: the wait killed every campaign at exactly `stall`
        # polls no matter how healthy the build was, and could never see the
        # marker it was waiting for.
        out = ssh(f"stat -c %s {quoted} 2>/dev/null || echo 0; "
                  f"grep -q PSF_BUILD_DONE {quoted} 2>/dev/null "
                  f"&& echo 1 || echo 0",
                  check=False).split()
        if len(out) != 2 or not all(t.isdigit() for t in out):
            # A dropped ssh is not evidence about the build. Say so and poll
            # again without counting it toward the stall, rather than reading
            # the silence as a size of zero.
            log.warning("  psf: could not read the build log this poll (%r)",
                        " ".join(out))
            time.sleep(poll)
            continue
        size, done = int(out[0]), int(out[1])
        if done:
            log.info("PSF build finished")
            log.info("%s", ssh(f"tail -n 3 {quoted}", check=False).rstrip())
            return
        idle = idle + 1 if size == last else 0
        last = size
        if idle >= stall:
            raise SystemExit(
                f"PSF build log has not grown for {idle * poll // 60} min and "
                f"never reported PSF_BUILD_DONE: {log_path}")
        tail = ssh(f"tail -n 1 {quoted}", check=False).strip()
        log.info("  psf: %s", tail or "(no output yet)")
        time.sleep(poll)


def git(*args: str) -> str:
    """Run git in the local repo and return its stdout, stripped."""
    proc = subprocess.run(["git", "-C", str(REPO), *args],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def resolve_ref(ref: str) -> str:
    """The sha a run should use for ``ref``: the remote's, when there is one.

    The clone on ``/fred`` is filled by pulling GitHub, so ``origin/<ref>`` is
    what a run will actually get. Resolving through it says whether the local
    checkout matches, without mutating the user's repo the way a pull would. A
    branch with no remote counterpart, or an unreachable network, falls back to
    the local ref and says so; an explicit sha or tag resolves unchanged.
    """
    local = git("rev-parse", ref)
    try:
        git("fetch", "--quiet", "origin", ref)
        remote = git("rev-parse", f"origin/{ref}")
    except SystemExit:
        log.warning("could not reach origin/%s; comparing against the local %s (%s)",
                    ref, ref, local[:9])
        return local
    if remote != local:
        log.info("%s: local is %s, origin/%s is %s; the cluster gets origin's",
                 ref, local[:9], ref, remote[:9])
    return remote


def src_version() -> str:
    """``<sha> <subject>`` of the clone on ``/fred``, or ``""`` if unreadable."""
    return ssh(f"git -C {shlex.quote(ozroot.src_dir())} log --oneline -1 2>/dev/null",
               check=False).strip()


#: One answer per ref per process. `run()` is called several times by a
#: campaign and the check is an ssh round trip; the clone does not move between
#: those calls, because `sync_src` runs before the first of them.
_SRC_CHECKED: dict[str, str] = {}


def check_src_current(ref: str = "main", force: bool = False) -> None:
    """Refuse to submit against a clone that is not at ``ref``.

    The pull happens on the login node, so what the cluster runs is
    ``origin/<ref>`` - not the working tree the change was written in. A commit
    that was never pushed is therefore absent from the run while every output
    looks entirely normal, which is the failure this catches. It also catches
    the plain case of a campaign submitted without ``setup`` or ``sync`` having
    moved the clone at all.

    Compared as a prefix in both directions: ``git log --oneline`` picks its own
    abbreviation length on the cluster, while this end takes nine characters.
    """
    want = resolve_ref(ref)[:9]
    have = _SRC_CHECKED.get(ref)
    if have is None:
        have = _SRC_CHECKED[ref] = src_version()
    sha = have.split()[0] if have else ""
    if sha and (sha.startswith(want) or want.startswith(sha)):
        log.info("source on /fred: %s", have)
        return
    problem = (f"no git clone at {ozroot.src_dir()}" if not have
               else f"/fred has [{have}], {ref} is {want}")
    if force:
        log.warning("%s (continuing anyway: --force-stale)", problem)
    else:
        raise SystemExit(f"refusing to run: {problem}. "
                         f"Run 'submit.py setup' (first run) or "
                         f"'submit.py sync' (code change). If the difference is "
                         f"a local commit, push it first.")


def manifest(name: str) -> list[str] | None:
    """Destination basenames one config's staging manifest names.

    ``None`` when the manifest is not on the laptop. That is not the same as an
    empty list: it means the question of what this config needs cannot be
    answered here, so the caller must stage rather than assume.
    """
    path = HERE / f"{name}_stage.tsv"
    if not path.is_file():
        return None
    return [line.split("\t")[1].strip()
            for line in path.read_text().splitlines() if "\t" in line]


def fields_needing_stage(names: list[str]) -> dict[str, list[str]]:
    """The fields whose inputs are not all on ``/fred`` yet, as field -> bands.

    Staged inputs live above the run directory and are shared by every run in
    the tree, so the second and every later campaign against a release has
    nothing to copy. Asking first is what keeps those campaigns off CANFAR
    entirely: no datamover job, no CADC certificate, no transfer that fails
    because one expired ten days ago.

    The listing is by full path: a file counts only where the configs read it
    (:func:`ozroot.input_path`), as in ``stage.sh``. A partly transferred file
    cannot be mistaken for a finished one, because ``stage.sh`` fetches to a
    hidden temporary name and moves it into place only once it is whole.
    """
    m = shlex.quote(ozroot.minerva_dir())
    listing = ssh(f"find {m}/*/mosaics {m}/*/catalogs {shlex.quote(ozroot.data_dir())} -type f -printf '%p\\n' 2>/dev/null",
                  check=False)
    present = set(listing.split())
    need: dict[str, list[str]] = {}
    for field, bands in by_field(names).items():
        wanted = [manifest(n) for n in bands]
        if any(m is None for m in wanted):
            log.info("stage %-8s no local manifest; staging", field)
            need[field] = bands
            continue
        inputs = {f for m in wanted for f in m}
        missing = {f for f in inputs if ozroot.input_path(f) not in present}
        if missing:
            log.info("stage %-8s %d of %d input(s) to copy from arc",
                     field, len(missing), len(inputs))
            need[field] = bands
        else:
            log.info("stage %-8s all %d input(s) already on /fred; skipping",
                     field, len(inputs))
    return need


def stage(names: list[str], after: str | None = None,
          walltime: str = "24:00:00") -> dict[str, str]:
    """One datamover job per field that needs one; returns field -> job id.

    Per field, not per band: the bands of a field share the F444W mosaic, its
    weight map and the segmap, several GB each that would otherwise cross the
    Pacific once per band. Within a job the destination list is deduplicated,
    and files already present are skipped, so resubmitting after a timeout
    resumes rather than restarts.

    A field whose inputs are all staged already gets no job at all, so the
    result can be short of a field the caller asked for - callers hang their
    fits off ``.get(field)``, which is then simply no dependency.
    """
    return {field: sbatch("stage.sh", f"{JOB_PREFIX}-stage-{field}",
                          {"CFGS": " ".join(bands)}, after=after,
                          extra=[f"--partition={STAGE_PARTITION}",
                                 f"--time={walltime}"])
            for field, bands in fields_needing_stage(names).items()}


#: What ``minerva_latest.py`` writes into the run's config directory.
LATEST_JSON = "minerva_latest.json"
LATEST_FIELDS = ("uds", "cosmos", "egs")


def latest(fields: list[str], get: bool = False, ref: str = "main",
           walltime: str = "24:00:00") -> dict[str, str]:
    """Scan arc for the newest MINERVA release from OzStar; with ``get``, stage it there.

    The scan runs on the login node, from this run's clone and with the
    transfer venv, so the release is chosen on the machine the data land on and
    nothing passes through the laptop (``minerva_latest.py`` says what it
    picks; MIRI is weighted with the rms maps, never ``_drz_wht``). It needs
    the CADC certificate on OzStar (``cert``) and a set-up run (``setup``).

    The JSON and the per-field manifests are written to ``<run>/config`` and
    copied here, where ``make_minerva_configs.py --latest`` builds configs from
    them and ``ozify.py`` finds every input's arc source without listing arc.
    ``get`` then submits one datamover job per field through ``stage.sh``,
    which copies only what the shared MINERVA directories do not hold yet. Returns
    field -> job id.
    """
    sync_src(ref)
    cfgdir = ozroot.config_dir()
    script = f"{ozroot.src_dir()}/examples/ozstar/minerva_latest.py"
    code = ssh_stream(f"{shlex.quote(ozroot.vos_dir())}/bin/python {shlex.quote(script)} "
                      f"--out {shlex.quote(cfgdir)} --fields {' '.join(fields)}")
    if code != 0:
        raise SystemExit(f"scan failed ({code})")
    for name in [LATEST_JSON, *(f"minerva_latest_{f}_stage.tsv" for f in fields)]:
        (HERE / name).write_text(ssh(f"cat {shlex.quote(f'{cfgdir}/{name}')}"))
        log.info("copied %s", name)
    if not get:
        return {}
    push([])                                   # stage.sh in bin/ must be current
    return {field: sbatch("stage.sh", f"{JOB_PREFIX}-stage-{field}",
                          {"CFGS": f"minerva_latest_{field}"},
                          extra=[f"--partition={STAGE_PARTITION}", f"--time={walltime}"])
            for field in fields}


def run(names: list[str], after: str | None = None, cores: int = DEFAULT_CORES,
        mem: int | None = None, walltime: str = "24:00:00", sync: bool = True,
        step: str = "all", ref: str = "main",
        force_stale: bool = False) -> list[str]:
    """One SLURM job per config; returns the job ids.

    ``mem`` is GB and overrides the per-field default; leave it None so each
    field gets :func:`mem_for`, since peak memory follows the field's detection
    grid rather than the band.

    ``step`` is the pipeline step. ``"repair"`` runs a field's saturation
    repair into its shared cache and stops, which is what a campaign submits
    once per field before the bands.

    The source is pulled to the head of ``ref`` first, unless ``sync`` is off.
    A run must not silently use whatever happened to be cloned weeks ago, and
    the pull is a second on the login node. It is safe mid-campaign: mophongo
    is installed editable, so running jobs keep the code they imported and only
    jobs that start afterwards pick this up.

    What was pulled is then checked against ``ref``, whether or not this call
    did the pulling - see :func:`check_src_current`. ``campaign.py`` pulls once
    for the whole campaign and passes ``sync=False`` here, so that every job it
    submits runs one version of the code rather than whatever ``main`` happened
    to be at each dispatch.
    """
    if sync:
        sync_src(ref)
    check_src_current(ref, force_stale)
    # the step goes in the job name so squeue can tell a field's prep job from
    # the band fits that follow it
    prefix = JOB_PREFIX if step == "all" else f"{JOB_PREFIX}-{step}"
    return [sbatch("run.slurm", f"{prefix}-{name.replace('_', '-')}",
                   {"CFG": name, "STEP": step}, after=after,
                   extra=[f"--cpus-per-task={cores}",
                          f"--mem={mem_for(name, mem)}g",
                          f"--time={walltime}"],
                   log_dir=ozroot.out_dir(name))
            for name in names]


def sync_src(branch: str = "main") -> None:
    """Pull the run tree's mophongo clone to the head of ``branch``.

    Stops when ``pyproject.toml`` changed (see ``sync_src.sh``). The script goes
    up first: the copy in ``bin/`` is as old as the last ``push``.
    """
    upload([HERE / "jobs" / "sync_src.sh"], ozroot.bin_dir())
    script = f"{ozroot.bin_dir()}/sync_src.sh"
    code = ssh_stream(f"{job_env({'BRANCH': branch})} bash {shlex.quote(script)}")
    if code != 0:
        raise SystemExit(f"sync failed ({code})")


# --- commands ---------------------------------------------------------------


def do_cert(args: argparse.Namespace) -> None:
    """Copy the local CADC proxy certificate to OzStar.

    ``stage`` reads arc with the vos tools, which authenticate with this
    certificate and nothing else. It is valid for ten days, so a campaign that
    outlives one needs this again; the symptom is a staging job that fails
    immediately with a permission error.
    """
    cert = Path.home() / ".ssl/cadcproxy.pem"
    if not cert.exists():
        raise SystemExit(f"no certificate at {cert}; run ../canfar/remote/canfar-cert.sh")
    # Existing is not the same as valid, and pushing an expired one installs a
    # staging failure ten minutes into the future rather than reporting it now.
    expired = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout",
                              "-checkend", "0"], capture_output=True)
    if expired.returncode != 0:
        raise SystemExit(
            f"{cert} has expired; run ../canfar/remote/canfar-cert.sh --force "
            "before pushing it, or the staging job fails on every file"
        )
    ssh("mkdir -p ~/.ssl")
    proc = subprocess.run(["scp", "-q", str(cert),
                           f"{ozroot.ssh_target()}:.ssl/cadcproxy.pem"])
    if proc.returncode != 0:
        raise SystemExit("scp of the certificate failed")
    ssh("chmod 600 ~/.ssl/cadcproxy.pem")
    log.info("certificate installed, %s",
             ssh("openssl x509 -in ~/.ssl/cadcproxy.pem -noout -enddate").strip())


def do_push(args: argparse.Namespace) -> None:
    push(args.names, PSF_GLOBS if args.psf else None, args.config_dir)


def do_psf(args: argparse.Namespace) -> None:
    path = build_psfs(args.names)
    if not args.no_wait:
        wait_for_psf_build(path)


def do_setup(args: argparse.Namespace) -> None:
    """Clone mophongo and build the venv, on the login node.

    Not a SLURM job: compute nodes reach neither GitHub nor PyPI.
    """
    extra = {"BRANCH": args.branch}
    if args.rebuild:
        extra["REBUILD"] = "1"
    script = f"{ozroot.bin_dir()}/setup_env.sh"
    code = ssh_stream(f"{job_env(extra)} bash {shlex.quote(script)}")
    if code != 0:
        raise SystemExit(f"setup failed ({code})")


def do_sync(args: argparse.Namespace) -> None:
    """git pull the source in place; the venv and queued jobs are untouched."""
    sync_src(args.branch)


def do_seed(args: argparse.Namespace) -> None:
    """Link cached PSF/kernel maps from one run into another."""
    pairs = ",".join(f"{src}:{dst}" for src, dst in
                     (p.split(":", 1) for p in args.pairs))
    script = f"{ozroot.bin_dir()}/seed_cache.sh"
    ssh_stream(f"{job_env({'PAIRS': pairs})} bash {shlex.quote(script)}")


def do_stage(args: argparse.Namespace) -> None:
    stage(args.names, args.after, args.time)


def do_latest(args: argparse.Namespace) -> None:
    jobs = latest(args.fields, get=args.get, ref=args.ref, walltime=args.time)
    for field, jobid in jobs.items():
        log.info("stage %-8s job %s", field, jobid)


def do_run(args: argparse.Namespace) -> None:
    run(args.names, args.after, args.cores, args.mem, args.time,
        sync=not args.no_sync, step=getattr(args, "step", "all"),
        ref=args.ref, force_stale=args.force_stale)


def push_arc(srcdir: str, dest: str, jobs: int = 6, compress: bool = False,
             dryrun: bool = False, walltime: str = "24:00:00") -> str:
    """Submit the datamover job that pushes a directory to CANFAR arc.

    A SLURM job, so it outlives the laptop, the ssh session and the terminal -
    which is the whole point for a transfer measured in hours.
    """
    return sbatch("push_arc.sh", f"{JOB_PREFIX}-push",
                  {"SRCDIR": srcdir, "DEST": dest, "JOBS": str(jobs),
                   "COMPRESS": "1" if compress else "0",
                   "DRYRUN": "1" if dryrun else "0"},
                  extra=[f"--partition={STAGE_PARTITION}", f"--time={walltime}"])


def do_push_arc(args: argparse.Namespace) -> None:
    push_arc(args.srcdir, args.dest, args.jobs, args.compress, args.dry_run,
             args.time)


def do_status(args: argparse.Namespace) -> None:
    fmt = "%.12i %.30j %.10P %.9T %.11M %.11l %.5C %.9m %R"
    print(ssh(f"squeue -u {ozroot.user()} -o {shlex.quote(fmt)}").rstrip())
    if args.done:
        print(ssh("sacct -X --format=JobID,JobName%30,State,Elapsed,MaxRSS,ReqMem "
                  f"-S {shlex.quote(args.done)}").rstrip())


def do_logs(args: argparse.Namespace) -> None:
    """Tail the newest log for a run name, a job name or a job id.

    Run names carry underscores (``uds_f770w``) and job names dashes
    (``moph-uds-f770w``), so both spellings are tried.
    """
    # A fit's log sits in its out_dir; jobs with no single output directory
    # (staging, grid builds) still land in <run>/logs, so search both.
    run = ozroot.run_root()
    roots = [f"{run}/*/*", f"{run}/logs"]
    globs = " ".join(f"{r}/*{p}*"
                     for r in roots
                     for p in dict.fromkeys([args.name, args.name.replace("_", "-")]))
    cmd = (f"f=$(ls -t {globs} 2>/dev/null | head -1); "
           f'[ -n "$f" ] || {{ echo "no log matching {args.name} under {run}"; exit 1; }}; '
           f'echo "--- $f"; tail -n {args.lines} "$f"')
    ssh_stream(cmd)


def do_fetch(args: argparse.Namespace) -> None:
    """Pull the small outputs down; the residual and the stamps stay on /fred."""
    templates = FETCH + (PSF_FETCH if args.psf else [])
    # the default keeps runs apart: scratch/ozstar/out/<run>/<name>
    into = Path(args.into) if args.into else WORK / "out" / ozroot.run_name()
    for name in args.names:
        dest = into / name
        dest.mkdir(parents=True, exist_ok=True)
        got = 0
        for template in templates:
            remote = f"{ozroot.out_dir(name)}/{template.format(name=name)}"
            proc = subprocess.run(["scp", "-q", f"{ozroot.ssh_target()}:{remote}",
                                   str(dest)], capture_output=True, text=True)
            if proc.returncode == 0:
                got += 1
            else:
                log.warning("  not on /fred: %s", Path(remote).name)
        log.info("%s -> %s (%d/%d files)", name, dest, got, len(templates))


def jobs_to_cancel(squeue: str, prefix: str, run_dir: str | None) -> list[str]:
    """Job ids from ``squeue -h -o '%i %j %Z'`` lines with the name prefix.

    With ``run_dir``, only jobs whose working directory is that run: every
    job is submitted from its run directory (:func:`sbatch` does ``cd``), and
    the name prefix alone is shared by the MINERVA and UNCOVER trees and by
    every run of each.
    """
    ids = []
    for row in squeue.splitlines():
        parts = row.split(maxsplit=2)
        if len(parts) < 2 or not parts[1].startswith(prefix):
            continue
        if run_dir is not None and (len(parts) < 3 or parts[2].rstrip("/") != run_dir.rstrip("/")):
            continue
        ids.append(parts[0])
    return ids


def do_cancel(args: argparse.Namespace) -> None:
    """Cancel this run's jobs (or, with --any-run, every job with the prefix)."""
    run_dir = None if args.any_run else ozroot.run_root()
    ids = jobs_to_cancel(ssh(f"squeue -u {ozroot.user()} -h -o '%i %j %Z'"), args.match, run_dir)
    where = "any run" if run_dir is None else run_dir
    if not ids:
        log.info("nothing queued matching %s in %s", args.match, where)
        return
    ssh(f"scancel {' '.join(ids)}")
    log.info("cancelled %d job(s) matching %s in %s", len(ids), args.match, where)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("cert", help="copy the CADC proxy certificate to OzStar")
    p.set_defaults(func=do_cert)

    p = sub.add_parser("push", help="upload job scripts and rewritten configs")
    p.add_argument("names", nargs="*")
    p.add_argument("--psf", action="store_true",
                   help="also ship the local ePSF grids, saving a login-node build")
    p.add_argument("--config-dir", type=Path, default=None,
                   help="where the source configs are (default ../minerva and ../uncovered); push "
                        "stops when a cluster config no longer has their settings")
    p.set_defaults(func=do_push)

    p = sub.add_parser("psf", help="build missing ePSF grids on the login node")
    p.add_argument("names", nargs="+")
    p.add_argument("--no-wait", action="store_true",
                   help="return as soon as the build is detached; it is not a "
                        "SLURM job, so nothing can be made to depend on it")
    p.set_defaults(func=do_psf)

    p = sub.add_parser("setup", help="clone mophongo and build the venv")
    p.add_argument("--branch", default="main")
    p.add_argument("--rebuild", action="store_true",
                   help="delete and rebuild the venv (breaks jobs using it)")
    p.set_defaults(func=do_setup)

    p = sub.add_parser("sync", help="git pull the source, leaving the venv alone")
    p.add_argument("--branch", default="main")
    p.set_defaults(func=do_sync)

    p = sub.add_parser("seed", help="link cached PSF/kernel maps between runs")
    p.add_argument("pairs", nargs="+", metavar="SRC:DST")
    p.set_defaults(func=do_seed)

    p = sub.add_parser("latest", help="scan arc from OzStar for the newest MINERVA release")
    p.add_argument("--fields", nargs="+", choices=LATEST_FIELDS, default=list(LATEST_FIELDS))
    p.add_argument("--get", action="store_true",
                   help="then copy it to /fred: one datamover job per field")
    p.add_argument("--ref", default="main", help="git ref of the clone that runs the scan")
    p.add_argument("--time", default="24:00:00", help="walltime of the staging jobs")
    p.set_defaults(func=do_latest)

    p = sub.add_parser("stage", help="copy a field's inputs from arc to /fred")
    p.add_argument("names", nargs="+")
    p.add_argument("--after", help="SLURM job id to depend on")
    p.add_argument("--time", default="24:00:00")
    p.set_defaults(func=do_stage)

    p = sub.add_parser("run", help="one SLURM job per config")
    p.add_argument("names", nargs="+")
    p.add_argument("--step", default="all",
                   help="pipeline step (default: all). 'repair' runs the "
                        "field's saturation repair into its shared cache and "
                        "stops, so the bands that follow start warm")
    p.add_argument("--after", help="SLURM job id to depend on")
    p.add_argument("--cores", type=int, default=DEFAULT_CORES)
    p.add_argument("--mem", type=int, default=None,
                   help="GB; default %d for every field%s" % (
                       DEFAULT_MEM_GB,
                       "" if not MEM_GB_BY_FIELD else
                       " except " + ", ".join(f"{k} {v}" for k, v in
                                              MEM_GB_BY_FIELD.items())))
    p.add_argument("--time", default="24:00:00")
    p.add_argument("--no-sync", action="store_true",
                   help="do not pull the latest main first (it is pulled by default, "
                        "so a run never uses a stale clone)")
    p.add_argument("--ref", default="main",
                   help="git ref the clone on /fred must match (default: main)")
    p.add_argument("--force-stale", action="store_true",
                   help="submit even though the clone is not that ref")
    p.set_defaults(func=do_run)

    p = sub.add_parser("push-arc", help="datamover job: push a directory to CANFAR arc")
    p.add_argument("srcdir", help="local directory on /fred")
    p.add_argument("dest", help="arc: URI to push into")
    p.add_argument("--jobs", type=int, default=6,
                   help="parallel streams; 6 measured 14 MB/s against 1.25 for one")
    p.add_argument("--compress", action="store_true",
                   help="gzip before sending; pays on zero-heavy products "
                        "(residuals, stamps), not on dense ePSF grids (1.1x)")
    p.add_argument("--dry-run", action="store_true", help="list what would be sent")
    p.add_argument("--time", default="24:00:00")
    p.set_defaults(func=do_push_arc)

    p = sub.add_parser("status", help="the queue")
    p.add_argument("--done", metavar="YYYY-MM-DD",
                   help="also list finished jobs since this date, with MaxRSS")
    p.set_defaults(func=do_status)

    p = sub.add_parser("logs", help="tail the newest log matching a name")
    p.add_argument("name")
    p.add_argument("-n", "--lines", type=int, default=60)
    p.set_defaults(func=do_logs)

    p = sub.add_parser("fetch", help="download the small outputs")
    p.add_argument("names", nargs="+")
    p.add_argument("--into", default=None,
                   help="local directory for the copies (default scratch/ozstar/out/<run>)")
    p.add_argument("--psf", action="store_true",
                   help="also the PSF maps")
    p.set_defaults(func=do_fetch)

    p = sub.add_parser("cancel", help="cancel the queued jobs of $OZSTAR_RUN")
    p.add_argument("--match", default=JOB_PREFIX, help="job-name prefix")
    p.add_argument("--any-run", action="store_true",
                   help="every job with the prefix, in any run of any tree")
    p.set_defaults(func=do_cancel)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
