# OzStar and CANFAR

Sources: `examples/ozstar/MANUAL.md` (from zero to one finished band),
`examples/ozstar/README.md` (reference), `examples/ozstar/ozroot.py` (tree and
environment), `examples/ozstar/submit.py`, `campaign.py`, `ozify.py`, `upload_local.py`;
`examples/canfar/README.md`, `examples/canfar/MANUAL.md`, `examples/canfar/runroot.py`;
`docs/campaigns.md` (why the campaign has its shape).

The toolkits run on the laptop and drive the cluster. Their interpreter is
`P=~/.venvs/canfar/bin/python` (`vos`, `cadcutils`, and `skaha` for CANFAR); commands
below run from `examples/ozstar/` or `examples/canfar/`.

## OzStar

### Access, set up by the human

- An account on `nt.swin.edu.au` in a project with `/fred` space; a CADC account in the
  `minerva` group for inputs on arc (`MANUAL.md` Part 1).
- Login needs a key passphrase and a 2FA code. The human opens one shared connection per
  work session in their own terminal, `ssh -fN nt.swin.edu.au`, with `ControlMaster`
  settings in `~/.ssh/config` (`MANUAL.md` 1.2); every `submit.py` and `campaign.py`
  command then reuses it. Without it, commands fail with
  `Permission denied (keyboard-interactive,hostbased)`: ask the human to reopen it. An
  agent never handles the key, passphrase or code. MANUAL 1.2 quotes the OzStar policy
  on sharing access with AI agents; the human decides whether an agent may use the open
  connection.
- CADC proxy certificate, 10 days: `../canfar/remote/canfar-cert.sh` (prompts for the
  CADC password, so the human runs it), then `$P submit.py cert` copies it to OzStar. A
  re-fit of a release already staged needs no certificate.

### Environment variables (`ozroot.py`)

| variable | default | |
|---|---|---|
| `OZSTAR_USER` | none, required | cluster username |
| `OZSTAR_PROJECT` | `oz030` | group allocation |
| `OZSTAR_BASE` | `/fred/<project>/<user>/mophongo` | must be under `/fred` (`/home` is 20 GB) |
| `OZSTAR_RUN` | none, required | run directory name, e.g. `run3`; new number for a new fit only |
| `OZSTAR_HOST` | `nt.swin.edu.au` | |
| `OZSTAR_STPSF` | `/fred/<project>/<user>/stpsf-data` | stpsf reference data |

### Layout

```
$OZSTAR_BASE/
├── bin/            job scripts; venv-vos (CADC tools, OS python, usable on datamover nodes)
├── PSF/            MJD-tagged ePSF grids, shared by every run
├── data/           inputs staged from arc, shared by every run
└── run<N>/         one fit of one release
    ├── README.md     commit, release versions, --note, changes against the previous run
    ├── config/       <name>_ozstar.json, <name>_stage.tsv; mophongo/ (this run's clone), venv/
    ├── logs/
    └── <field>/      <field>_repair_cache.fits, <field>_<band>/ (out_dir and SLURM log)
```

The version is the run directory, never a suffix: `ozify.py` refuses a `--suffix` that
looks like a version. `--suffix` is for variants such as `_trial`.

### A whole release

```bash
export OZSTAR_USER=<user> OZSTAR_RUN=run3
$P campaign.py --dry-run                    # the plan; submits nothing
$P campaign.py --fields uds --bands f770w   # one band of one field (trial patch)
$P campaign.py --r-trial 0 --note "..."     # full field
OZSTAR_RUN=run3 nohup ./release.sh > ../../scratch/ozstar/run3.log 2>&1 &   # the release recipe, detached
```

Steps: `ozify push setup seed psf stage repair run`; `--from STEP`, `--skip STEP ...`,
`--config-dir ../uncovered` for Abell 2744, `--check-versions` to report releases on arc
newer than the configs. Phases: `psf` builds grids on the login node and is waited on
(compute nodes have no internet, and stpsf asks MAST); `stage` is a datamover job, only
for a field short of an input; `repair` is one SLURM job per field; `run` fits every band
behind its field's repair with `--dependency=afterok`. Run it detached: closing the shell
kills the `psf` wait. Re-launching is safe (`push`, `setup`, `psf` are idempotent).

### Step by step

```bash
$P submit.py setup                             # clone mophongo into run<N>/config, build the venvs
$P ozify.py ../minerva/uds_f770w.json          # writes uds_f770w_ozstar.json and uds_f770w_stage.tsv
$P ozify.py ../minerva/uds_f770w.json --r-trial 1.5 --suffix _trial   # a small patch
$P submit.py push uds_f770w                    # configs and job scripts (--psf: local grids too); stops if settings are not the source's
$P submit.py psf uds_f770w                     # missing grids, login node; waits (--no-wait)
$P submit.py stage uds_f770w uds_f1280w        # datamover job, arc -> $OZSTAR_BASE/data; prints a job id
$P submit.py run uds_f770w --after <jobid>     # the fit
$P submit.py status [--done YYYY-MM-DD]        # the queue; finished jobs with MaxRSS
$P submit.py logs uds_f770w [-n 60]            # tail the newest log
$P submit.py fetch uds_f770w [--psf] [--into DIR]   # fit table, scene catalog, log
$P submit.py cancel                            # this run's jobs, by name prefix
```

`run` takes `--step` (any pipeline step, default `all`), `--cores` (32), `--mem` (96 GB),
`--time` (24:00:00), `--after`, `--no-sync`, `--ref`, `--force-stale`. `fetch` writes to
`scratch/ozstar/out/<run>/` in the checkout. `seed SRC:DST` links PSF and kernel maps
between runs; `push-arc <dir> arc:<uri>` sends results back to CANFAR as a datamover job;
`latest [--get]` scans arc from OzStar for the newest MINERVA release and stages it.

### The cluster runs origin, not your working tree

`submit.py run` pulls the run's clone to `--ref` (default `main`) before submitting and
refuses when the clone on `/fred` is not that ref:

```
refusing to run: /fred has [<sha> ...], main is <sha>. Run 'submit.py setup' (first run) or
'submit.py sync' (code change). If the difference is a local commit, push it first.
```

A code change reaches a campaign only after commit and push (by whoever owns the
change), then `submit.py sync`; when `pyproject.toml` changed, `sync` stops and
`submit.py setup` is needed. `--force-stale` overrides; do not use it to get past a
commit that was never pushed. Jobs already running keep the code they imported.

### A photometry pass on OzStar (`MANUAL.md` 3.6)

In the fit's own run, never a new one:

```bash
export OZSTAR_RUN=run3
$P submit.py setup                                 # moves the run's clone to origin/main
$P ozify.py ../minerva/uds_f770w.json --r-trial 0  # every band to redo; run3 is full field
$P submit.py push uds_f770w
$P submit.py run uds_f770w --step phot --time 01:00:00
$P submit.py fetch uds_f770w --psf
```

Inputs changed on the laptop (a staged catalog from `examples/minerva/stage_catalogs.py`)
go up first with `$P upload_local.py <configs>`; it sends only what `$OZSTAR_BASE/data`
lacks (`--dry-run`, `--replace`). This is for small local-only inputs (UDS staged
catalogs 0.5 GB, EGS 0.8 GB; the Abell 2744 inputs, which exist on no server the cluster
can reach). Bulk inputs come from arc through `stage`.

### Failures worth recognizing (`MANUAL.md`, Troubleshooting)

- Job ends with no Python traceback: out of memory. `sacct -j <id>.batch --format=MaxRSS`.
- Fit dies in 30 s with `NameResolutionError ... mast.stsci.edu`: it tried to build a PSF
  grid on a compute node. `submit.py push --psf` and/or `submit.py psf <configs>` first;
  never both at once.
- Fits stuck `PENDING (DependencyNeverSatisfied)`: their staging job failed.
- `No such file or directory` for an input: staging not finished, or the config was not
  pushed again after `ozify.py`.
- Outputs: a 3 arcmin UDS patch writes 8.4 GB, a full field about 8 times that. Watch
  `lfs quota -g <project> /fred`.

## CANFAR

Containers mount `/arc`, so inputs are read or decompressed on arc and nothing is copied
through a laptop. Compute is the skaha REST API, not ssh.

- One-time: `cp remote/canfar.conf.example remote/canfar.conf` (set `CANFAR_USER`),
  `remote/canfar-cert.sh` (the human, for the password), optional sshfs mount with
  `remote/canfar-mount.sh /projects/minerva ~/canfar_projects`.
- Run tree: `$CANFAR_RUN`, default `runroot.DEFAULT_RUN` (`/arc/projects/minerva/ifl/mophongo`
  in the code); a tree under `/arc/home` is refused. `$CANFAR_RUNNUM` (default 1) picks
  `run<N>`: bump it for a new fit rather than adding a suffix.
- Campaign: `$P campaign.py [--fields ...] [--bands ...] [--from STEP] [--skip STEP ...] [--dry-run]`,
  steps `push setup arcify seed psf stage repair run`. The laptop blocks while the
  per-field `prep` jobs run, then the band fits go up without waiting.
- By hand: `$P arcify.py ../minerva/uds_f770w.json` (`--r-trial`, `--suffix`,
  `--check-versions`, `--reindex`), then `$P submit.py stage|run|status|logs|fetch`.
  `submit.py run` takes `--step` (`prep` builds the field's shared grids and repair
  cache), `--cores` (16), `--ram` (96 GB), `--no-wait`, `--ref`, `--force-stale`, and
  refuses to submit when the source on arc does not match the ref. Other subcommands:
  `push`, `setup`, `sync`, `seed`, `psf`, `plots`, `clean`, `kill`.
- `fetch` brings back the fit table, scene catalog and log; residuals and stamps stay on
  arc.
