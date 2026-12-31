# Running mophongo on OzStar

The counterpart of `../canfar`, for Swinburne's OzStar / Ngarrgu Tindebeek.

OzStar cannot see the MINERVA release, so every input a config names is copied
onto `/fred` before anything runs. It does have a batch system, so a campaign is
one dependency graph submitted in a single command, and the laptop is free once
that command returns.

If you have not run this before, work through [MANUAL.md](./MANUAL.md) first. It
goes from an empty account to one finished band. This page is the reference.

## Layout

```
$OZSTAR_BASE/               default /fred/<project>/<user>/mophongo
├── bin/                job scripts, shared by every run
│   └── venv-vos/         CADC transfer tools (OS python)
├── PSF/                MJD-tagged ePSF grids
├── data/               inputs staged from arc, including the wcs csvs
└── run3/               one catalog version      $OZSTAR_RUN
    ├── README.md         what this run is and how it differs from the last
    ├── config/           <name>_ozstar.json, <name>_stage.tsv
    │   ├── mophongo/       this run's clone; git here is the version
    │   └── venv/           this run's environment (module python)
    ├── logs/             SLURM logs of jobs with no single output dir
    └── <field>/          uds, cosmos, egs
        ├── <field>_repair_cache.fits
        └── <field>_<band>/   the fit's out_dir, and its own SLURM log
```

Everything under `/fred`. `/home` has a 20 GB quota and one field's staged
inputs are about 15 GB.

**The version is the run directory, never a name suffix.** Outputs are
`run3/uds/uds_f770w`, not `run3/uds/uds_f770w_v3`. A suffix would repeat the
version in every path and every output filename, and two attempts at one release
could not be compared without renaming files. `ozify.py` refuses a `--suffix`
that looks like a version; bump `$OZSTAR_RUN` instead. `--suffix` is for genuine
variants, such as a `_trial` patch beside the full field.

`data/` and `PSF/` sit above the run because a release is re-fitted many times
against the same 64 GB of inputs and the same ~500 grids. Deleting a run then
destroys only that run.

**The clone and the science venv are per run**, under `run<N>/config/`. A run
pins one mophongo version, and a shared clone meant a `sync` for one run
silently changed the code under every other run in the tree. `git` in
`run<N>/config/mophongo` answers which source produced the outputs beside it.
`campaign.py` runs `setup` as its third step, so a new run gets its own checkout
automatically.

`venv-vos` stays shared under `bin/`. Datamover nodes are the only ones that can
reach CANFAR and they have no `/apps` module tree, so the module python the
science venv is built against does not exist there; `venv-vos` is built from the
OS python, which is on every node. A venv is not relocatable, because its shebangs
are absolute, so `setup` rebuilds rather than moves one.

## Prerequisites

```bash
export OZSTAR_USER=<your cluster username>   # ssh key access to nt.swin.edu.au
P=~/.venvs/canfar/bin/python                 # ozify.py needs the vos client
```

CANFAR access is needed for two steps only: `ozify` reads the release layout on
arc, and `stage` copies the files across. Both want a CADC proxy certificate,
which `../canfar/remote/` fetches — see the prerequisites there for the
one-time `canfar.conf`:

```bash
../canfar/remote/canfar-cert.sh              # ~/.ssl/cadcproxy.pem, 10 days
$P submit.py cert                            # copy it to OzStar for the staging job
```

Neither is needed once a release has been through the toolkit once. `data/`
sits above the run directory and is shared by every run in the tree, so a
second attempt at a release has nothing to copy: `campaign.py` lists what is
already on `/fred` and submits no staging job for a field that is short of
nothing. `ozify` likewise reads arc only for an input no manifest here already
names, which for a release it has seen before is none of them. So a re-fit
touches CANFAR nowhere, and runs with an expired certificate.

`../canfar/remote/ozstar-mount.sh` mounts `/fred` over sshfs at `~/ozstar`,
which is convenient for reading logs and fit tables directly. Nothing in the
toolkit depends on it.

## Everything at once

```bash
OZSTAR_RUN=run3 ./release.sh                # the full-field release
$P campaign.py --fields uds                 # one field
$P campaign.py --bands f770w                # one band of every field
$P campaign.py --skip psf repair            # grids and caches already in place
$P campaign.py --check-versions             # say what arc has moved on to
$P campaign.py --dry-run                    # print the plan, submit nothing
```

`release.sh` is the release recipe with the arguments filled in; `$OZSTAR_RUN`
chooses the run directory. Anything it does not recognise is passed through to
`campaign.py`.

The campaign rewrites the configs, uploads them, builds the environment, and
submits the work in three phases:

1. **`psf`**: every ePSF grid the configs name, built on the login node and
   *waited on*. Skipped when they are already on `/fred`, which is the usual
   case once a release has been fitted once.
2. **`repair`**: one saturation-repair job per field, behind that field's
   staging when there was one. Repair depends on the detection band alone, so
   one job fills the cache that every band of the field then reloads.
3. **`run`**: that field's band fits, chained behind its repair with
   `--dependency=afterok`.

Only the first phase blocks, and only because it cannot be a SLURM job: the
build queries MAST for each exposure's OPD and compute nodes have no route to
it, so nothing can be made to depend on it. Phases 2 and 3 go up as one
dependency graph.

Staging comes between the grids and the repair, and like the grid build it is
conditional. `campaign.py` lists the shared `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>` and submits a datamover
job only for a field that is actually short of an input, so the second campaign
against a release submits none: the inputs sit in the group's shared directory and are
copied once, for everyone. That is what keeps a re-fit off CANFAR — no transfer, and no CADC
certificate to have expired since the first one. `--skip stage` still exists,
and now means "do not even list what is there".

The step names and flags match `../canfar/campaign.py`, so a campaign reads the
same way on either platform. Each accepts the other's name for the config
rewrite, so `--from arcify` works here and `--from ozify` works there.

The source is pulled once, before the first job is submitted, and checked
against `--ref` (default `main`). A campaign has to run one version of the code
rather than whatever `main` happened to be at each dispatch. The check also
catches a commit that was never pushed, which would otherwise be absent from the
run while every output looked normal. `--force-stale` submits anyway.

Each campaign writes `$OZSTAR_RUN/README.md` before submitting anything: the
mophongo commit, the release versions each field is pinned to, whatever you pass
as `--note`, and what changed against the previous run. The commit it names is
the one in `run<N>/config/mophongo`, which is the source the jobs import, so it
is written once up front (naming the ref the run intends) and again after the
source sync, once the clone has actually moved.

Then watch with `submit.py status` / `logs` / `fetch`.

**Run the campaign detached.** The `psf` phase blocks for as long as the build
takes, and the process is a child of your shell. Closing the terminal kills it
mid-launch:

```bash
OZSTAR_RUN=run3 nohup ./release.sh > ../../scratch/ozstar/run3.log 2>&1 &
```

Nothing submitted is lost if it dies. `push`, `setup` and `psf` are idempotent,
and a re-launch picks up where it stopped.

## Step by step

The same thing by hand:

```bash
$P submit.py cert                              # certificate -> OzStar
$P submit.py setup                             # clone mophongo, build the venvs
$P ozify.py ../minerva/uds_f770w.json          # rewrite paths, list the inputs
$P submit.py push uds_f770w                    # upload config and job scripts
$P submit.py psf  uds_f770w                    # login-node grid build; waits
$P submit.py stage uds_f770w                   # datamover job: arc -> /fred/data
$P submit.py run   uds_f770w --after <jobid>   # the fit
$P submit.py fetch uds_f770w                   # bring the small outputs home
$P submit.py push-arc <dir> arc:<uri>          # datamover job: /fred -> CANFAR
```

A cheap smoke run on a small patch, without touching the source config:

```bash
$P ozify.py ../minerva/uds_f770w.json --r-trial 1.5 --suffix _trial
$P submit.py push uds_f770w_trial
$P submit.py run  uds_f770w_trial --time 06:00:00
```

To ship a code change into a campaign that is already set up, `submit.py sync`
does a `git pull` in the run tree and leaves the venv alone. mophongo is
installed editable, so that is enough unless `pyproject.toml` changed: then `sync`
stops, and `submit.py setup` installs the packages. Jobs already running keep the code they
imported; queued ones pick it up when they start.

## What ozify.py does

It rewrites every input path in a local `RunConfig` to
`$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>/<basename>`, writes the copy list to `<name>_stage.tsv`, and
points `out_dir` at `$OZSTAR_RUN/<field>/<name>` with a per-field
`repair_cache_path` one level above it. Unlike the CANFAR version it lists
*every* input, compressed or not: nothing can be read in place.

Two mismatches it resolves on the way. Most files on arc are gzipped and the
pipeline wants plain FITS, so `stage.sh` decompresses them. And MIRI frame
tables ship as `*_f770_wcs.csv` while the filter parser expects `f770w`, so the
staged copy carries the expected name.

Only one column of one file needs CANFAR: the arc source in
`<name>_stage.tsv`. The rewritten config is `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>/<basename>` throughout
and is known without leaving the laptop. So `ozify.py` answers from the
manifests already in this directory first and indexes
`arc:projects/minerva` — reusing `../canfar/arcify.py`, since finding the files
is the same problem on both platforms — only for a basename none of them names.
Every basename carries its release version
(`MINERVA-UDS_n3.0_v1.2_ACS+WEBB_SEGMAP.fits`), so a match is a match against
the same release and its arc path has not moved; a release that has moved on
brings new names, misses, and is looked up properly. Re-running the 17 release
configs costs no network at all, and works with an expired certificate.
`--reindex` lists arc regardless, for the case where a file moved on arc under
an unchanged name.

### Checking for a newer release

```bash
$P campaign.py --check-versions --dry-run     # as a pre-flight
$P ozify.py ../minerva/*.json --check-versions
```

Lists the release directories on arc, reads back the version each config is
pinned to from its own paths, and reports the pairs that are behind. This runs
on the laptop and needs only the CADC certificate; the datamover partition
exists to *copy* inputs to `/fred`, not to see what is on arc.

It rewrites nothing, and `campaign.py` warns and carries on rather than
refusing. Moving onto a new release changes the photometry, so it belongs to a
new run directory with a note saying why. On OzStar it also means re-staging:
`/fred` holds a copy of each input, so a new release is new files rather than an
in-place update.

### The newest release, scanned and staged from OzStar

```bash
$P submit.py latest                       # scan arc on the login node
$P submit.py latest --get                 # ... and stage it: one datamover job per field
python ../make_minerva_configs.py --latest minerva_latest.json   # configs from the scan
$P campaign.py --skip stage ...           # the usual campaign on them
```

`latest` runs `minerva_latest.py` on the login node from the run's clone with
the transfer venv (vos and the standard library), so the release is chosen on
the machine the data land on: nothing passes through the laptop but the scan's
manifests. Per field it takes the newest SUPER catalog with MIRI columns
(`catalogs/n*_m*_v*`), the segmap of the NIRCam catalog it was built on, the
F444W mosaic of that NIRCam version (the segmap lives on its grid, so not
simply the newest NIRCam), and the newest MIRI reduction. For each MIRI band it
takes the `_drz_sci_extrabkg` mosaic, the `rms_maps/..._drz_rms_extrabkg` noise
map and the frame table. Never `_drz_wht`, which is 1/VAR_RNOISE, read noise
only: the configs weight with the rms map (`"wht_lo_kind": "rms"`). A band
without an rms map is left out and reported.

It writes `minerva_latest.json` and `minerva_latest_<field>_stage.tsv` into
`<run>/config` and copies them here. `--get` hands the manifests to the
`stage.sh`, which copies only what the shared `{mosaics,catalogs}` lack. The
generator's `--latest` writes configs whose paths follow the staged layout;
`ozify.py` maps them to `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>` and finds every arc source in these
manifests, so it lists nothing on arc either. It needs the CADC certificate on
OzStar (`submit.py cert`) and a set-up run (`submit.py setup`).

Staged catalogs (`minerva/stage_catalogs.py`: the release catalog plus
`tot_cor_cen` and the filled Kron columns) are made on OzStar, next to the F444W
mosaics in the shared `$OZSTAR_MINERVA` (`catalogs/` and `mosaics/`), one SLURM task per catalog, under a minute each:

    M=$OZSTAR_MINERVA/<field>
    python minerva/stage_catalogs.py --catalog $M/catalogs/<version>/<release catalog> \
        --sci $M/mosaics/nircam/<n#>/<...>-f444w-clear_drc_sci_bkgsub.fits \
        --wht $M/mosaics/nircam/<n#>/<...>-f444w-clear_drc_wht.fits \
        --segmap $M/catalogs/<version>/<...>_SEGMAP.fits --out-dir $M/catalogs/<staged version>

The staged file is the release name with one more version level (`v1.2.1` ->
`v1.2.1.3`, `v1.3` -> `v1.3.0.3`; `make_minerva_configs.STAGE_LEVEL`; header `ORIGFILE` names the release). It goes
into `fred_catalogs_stage.tsv` here (`fred:` rows), which `ozify.py` reads like
any manifest and `make_minerva_configs.py` reads to point the configs at it.
Current, 2026-12-24 (`/fred/oz030/ilabbe/minerva/staged-catalogs/`): UDS v1.2.1.3 and
v1.3.0.3, EGS v1.3.1.3, COSMOS v1.3.0.3; COSMOS v1.0.1 cannot be staged
(centered apertures), so COSMOS moved to v1.3. Without a staged catalog the
generator still falls back to the release catalog and says so.

## A survey whose inputs are not on CANFAR

Everything above assumes the inputs can be copied from `arc:`. Abell 2744
(`../uncovered`) is the other case: its mosaics exist only on the laptop that
staged them, and no cluster node can reach back to a laptop. One script covers
the difference and the rest of the toolkit is used as is:

```bash
$P upload_local.py ../uncovered/*.json --dry-run    # what would be sent
$P upload_local.py ../uncovered/*.json              # manifests, then upload
$P campaign.py --config-dir ../uncovered            # the usual campaign
```

`upload_local.py` writes each config's `<name>_stage.tsv` with `local:<path>`
sources, so `ozify.py` resolves every input from the manifests here and never
reads arc, and it uploads whatever is not yet in `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>`,
gzip-compressed in transit and moved into place only when the size matches.
`campaign.py` then finds the field short of nothing and submits no staging job.
A staging job that does meet a `local:` source fails on that file and says to
upload it.

`../uncovered/release_ozstar.sh` wraps the two commands, and keeps that survey
in its own tree (`$OZSTAR_BASE` ending in `mophongo_uncover`).

## PSF grids must be built on the login node

This is the one structural difference from CANFAR, where `psf.autobuild` works
inside a run. `PSFFactory` generates MJD-tagged grids, and for each exposure
date `stpsf` resolves the wavefront OPD by querying MAST
(`load_wss_opd_by_date`, then `mast_wss_opds_around_date_query`). There is no
offline path for that query, and it happens before any PSF is computed.

A run that has to build a grid therefore dies seconds after starting, with
`NameResolutionError: Failed to resolve 'mast.stsci.edu'`, on any node without
DNS, which is every compute node. Datamover nodes have internet but no `/apps`
module tree, so mophongo cannot run there either. The login node is the only
machine with both.

Two ways to get the grids in place. They compose, because the build skips any
grid whose file already exists:

```bash
$P submit.py push --psf                  # ship grids that exist on the laptop
$P submit.py psf uds_f770w cosmos_f770w  # build the rest on the login node
```

Copying is much cheaper than rebuilding, so `push --psf` first and let `psf`
fill the gaps. Do not run the two at once: scp writes straight to the
destination name, the build skips a filename that exists, and a half-written
grid then reaches a fit as a truncated FITS.

`campaign.py` does both in order when given `--push-psf`, and otherwise runs
only the build. Either way it first lists `$OZSTAR_BASE/PSF` and skips the step
when every family the configs name is already there. `psf` blocks until the
build writes `PSF_BUILD_DONE`, judging liveness by the log growing rather than
by the process existing. `nt.swin.edu.au` round-robins over four login nodes,
so a second ssh usually lands somewhere the build's pid means nothing.
`--no-wait` returns as soon as it is detached.

Once `$OZSTAR_BASE/PSF` is populated the fits need no network at all. The grids
sit above the run directory and every later run reads them.

The build is parallel and deduplicated: it enumerates `(pattern, csv)` across
all configs, so a field's F444W set is built once rather than once per band, and
fans the epochs of each pattern over the cores the session may use. The shared
grids dominate: F444W is 25 PSFs per grid across every epoch plus the 30" halo
grids, against 9 per grid for a band's own MIRI set. Measured: 301 grids in
17.9 min against 3h44m serial.

A login session is cgroup-capped (four cores here) and
`nproc` under-reports it because the site sets `OMP_NUM_THREADS=1`, so the
worker count comes from `sched_getaffinity`. The workers also share one stpsf
OPD cache: on a cold cache two can read an OPD while a third is still downloading
it, which fails that epoch with `Empty or corrupt FITS file`. It fails loudly
per epoch and a re-run repairs it, but a first build against an empty
`$STPSF_PATH` is safest done serially.

The grids are one per epoch: `PSFFactory.date_mode` defaults to `"all"` (one per
unique integer MJD) and the configs state `psf.date_mode` explicitly. The old
default, `"modal"`, gave a single date for an exposure list spanning years,
which defeats the MJD-tagged lookup the grids exist for. `../canfar/README.md`
has the full account; it applies to both platforms.

## Sending results back to CANFAR

`push-arc` is a `datamover` job that copies a directory on `/fred` into `arc:`.
It has to be a SLURM job because a transfer measured in hours outlives the
laptop, the ssh session and the terminal.

```bash
$P submit.py push-arc /fred/.../mophongo/PSF arc:projects/minerva/ifl/mophongo/PSF
$P submit.py push-arc /fred/.../mophongo/run3 arc:.../mophongo/run3 --compress
```

It diffs the destination first and sends only what is missing, so a job that
hits the 24 h wall is resubmitted rather than restarted.

Measured throughput to arc: **1.25 MB/s on one stream, 14 MB/s on six**. The
bottleneck is per-connection latency to Canada, not bandwidth, which is why this
fans out rather than calling `vsync`. Many small files run slower than that
ceiling, because per-file round trips dominate.

A full campaign is ~520 GB, of which the photometry is ~350 MB, so it is worth
deciding what to send:

| product | share | regenerable |
|---|---|---|
| `*_stamps.h5` | ~30% | yes |
| `*_residual.fits` | ~11% | yes |
| `scenes/` (10k PNGs) | ~9% | yes, `scene_plots.py` redraws without refitting |
| **`*_fit_table.fits`** | **0.07%** | **no** |

`--compress` gzips before sending, which pays on the zero-heavy products and not
on ePSF grids (measured 1.1x, being dense float arrays). Two quirks are worked
around here: `vls -R` returns nothing, silently, so the
diff lists per directory instead; and `vcp` leaves files `0600`, useless in
shared project space, so the job opens read permission at the end.

## Resources

Defaults are **32 cores and 96 GB** per fit, for every field, 24 h walltime.
`--cores` and `--mem` override, and `submit.MEM_GB_BY_FIELD` exists for a
per-field exception if one is ever needed.

Measured CPU is ~6% of 16 cores, so the cores are not doing arithmetic. What the
request buys is a **share of one milan node** (64 cores, 250 GB), and whichever
of cores or memory binds first decides how many fits land on it:

| request | binds on | fits per node | measured wall |
|---|---|---|---|
| 16 cores / 96 GB | memory | 2 | 41-69 min |
| 8 cores / 72 GB | memory | 3 | 1h27-1h35 |
| 32 cores / 96 GB | either | 2 | current default |

Three memory-bound fits sharing one node's bandwidth is the slow case, and
halving the cores nearly doubled the wall clock without the CPU number moving.
The default uses both levers: 32 cores and 96 GB each bind at two fits per node,
and the memory buys OOM headroom. `cosmos_f770w` peaked at 67.5 GB, so 96 GB
runs at about 70% with ~28 GB spare. That headroom is deliberate. A run that
exceeds its request is killed with no Python traceback, so the failure gives you
nothing to go on. If a band dies without one, check `sacct -j <id>.batch
--format=MaxRSS` before anything else. 96 GB still fits every milan and skylake
node, so the headroom costs no scheduling reach.

EGS needs *less* memory than the others (29-59 GB), not more as its 1.4x
detection grid suggested, so it carries no special case.

Peak memory tracks the *field*, not the band: the detection grid and the segmap
are the same for every band of it, and the four UDS bands span only 4 GB. So the
request belongs per field rather than per run. Measured on the v1.0b campaign,
UDS bands at 16 cores / 96 GB:

| run | wall | peak RSS |
|---|---|---|
| 1.5' trial patch | 9m51s | 20.0 GB |
| F770W full field | 56m19s | 57.4 GB |
| F1280W full field | 69m25s | 53.3 GB |
| F1500W full field | 41m15s | 55.6 GB |

No partition is requested, so the scheduler picks. milan (64 cores / 256 GB,
147 nodes) and skylake (36 / 191, 118 nodes) both hold this, and constraining
the choice only lengthens the queue. `largemem` (`dave301-311`, 1 TB) is not
needed for any MINERVA field and would queue behind 11 contended nodes.

Staging is different: it must be `--partition=datamover`, and that has to be on
the `sbatch` command line. A site plugin reassigns the partition of a job that
names it in a `#SBATCH` directive alone, and the job then lands on a compute
node with no route to CANFAR. The symptom is `vcp` failing on every file at
once. Those nodes advertise 4000 MB, so `--mem=4g` (4096) is refused as an
impossible node configuration; the script asks for 3 GB.

## Notes

- Compute nodes have no internet. Anything that must be downloaded (the
  mophongo clone, pip wheels, the STPSF reference data) is fetched on the login
  node by `setup`, and the inputs by a datamover job.
- The venv's `bin/python` is a symlink into the module tree, so the same modules
  must be loaded to use it. Every job script loads the same `PYMODULES`;
  changing them means rebuilding the venv. Lmod here is hierarchical, so
  `python/3.12.3` is invisible until `gcccore/13.3.0` is loaded. The error
  names the parent, which is the only clue you get.
- The python module puts an EasyBuild shim ahead of the venv on `sys.path`. On
  some nodes that resolved `cryptography` to a build for another python and
  failed on a missing `libssl.so.1.1`, which surfaces as every `vcp` dying in an
  import. The job scripts `unset PYTHONPATH` after loading modules; the venv is
  self-contained and does not need it.
- `--dependency=afterok` means a failed stage leaves its fits queued as
  `DependencyNeverSatisfied` until SLURM cancels them. That is the wanted
  behaviour, since no fit should start on half-copied data, but it reads as jobs
  silently disappearing if you do not know it.
- Staging is per field, not per band: the bands of a field share the F444W
  mosaic, its weight map and the segmap. Fields are independent, so their
  staging jobs run concurrently, one per datamover node.
- A cancelled staging job leaves `.<name>.<pid>` temporaries of several GB. The
  next staging job for that field sweeps the ones over six hours old; fresher
  ones are left alone because a concurrent job's temporaries look the same.
- `submit.py cancel` cancels by job-name prefix (`moph`), not the whole account,
  so it will not touch your other work on the cluster.
- Outputs are large. A 3 arcmin patch of UDS writes 8.4 GB, of which 4.2 GB is
  `stamps.fits` and 3.5 GB the residual; a full field scales with the source
  count, roughly 8x. Set `save_stamps` or `scene_plots` false in the config when
  the diagnostics are not wanted, and watch `lfs quota -g <project> /fred`.
- The PSF and kernel maps are cached in `out_dir` and do not depend on the trial
  patch, so `submit.py seed <patch-run>:<full-run>` links them across and saves
  about half an hour per band.

For the CANFAR equivalent and the reasoning behind the shared parts, see
`../canfar/README.md`. Cluster-level reference (partitions, modules, quotas) is
in `~/.claude/ozstar.md`.

## Where inputs and outputs live (2026-12-21)

Inputs are shared by the whole group, outputs are per user:

| what | where |
|---|---|
| catalogs, segmaps, release photo-z (EAZY) | `$OZSTAR_MINERVA/<field>/catalogs/<n#[_m#]_v#>/` = `/fred/<project>/data/minerva/<field>/catalogs/n3.0_m3.1_v1.2.1.2/` |
| NIRCam F444W mosaic, weight, frame table | `$OZSTAR_MINERVA/<field>/mosaics/nircam/<n#>/` (e.g. `n3.0`) |
| MIRI mosaics, rms and weight maps, frame tables | `$OZSTAR_MINERVA/<field>/mosaics/miri/<m#>/` (e.g. `m3.1`) |
| ePSF grids (shared, group-writable) | `$OZSTAR_PSF` = `/fred/<project>/data/psf/` |
| STPSF reference data (shared, group-writable) | `$OZSTAR_STPSF` = `/fred/<project>/data/stpsf-data/` |
| job scripts, runs, outputs | `<base>` = `/fred/<project>/<user>/mophongo/` (`$OZSTAR_USER`; `bin/`, `run<N>/`) |

`ozroot.input_path(name)` is the one function that says where an input lives (the field comes from the name:
`MINERVA-UDS_...` or `uds-...`; names starting `MINERVA-` or `SFHZ_BLUE_AGN_` are catalogs, everything else is a mosaic or
frame table; an input of no MINERVA field stays in the old flat `<base>/data`); `ozify.py`, `submit.py`, `stage.sh`,
`upload_local.py` and `minerva/sites.py` all use it. A user's `ozify.py` run writes `out_dir` and `psf.dir` under
that user's own `<base>`, so Alma's fits land in `/fred/oz030/asebasti/mophongo/<run>/` and Ivo's in his, from the
same inputs. New inputs are staged once into the shared directories (`stage.sh` routes by name).
