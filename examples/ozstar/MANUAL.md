# Running mophongo on OzStar, from zero

Start to finish, ending in a completed `uds_f770w` run on the current MINERVA
release. The data live on CANFAR and the compute is at Swinburne, so you need an
account on both.

Placeholders: `<user>` is your OzStar username, `<cadc>` your CADC username,
`<project>` your group allocation (`oz030` here).

After that, [README.md](./README.md) is the reference: layout, every flag,
resources, and the failure modes worth knowing in advance.

---

## Part 1. Accounts and access

### 1.1 OzStar

Access goes through Swinburne's supercomputing team. You need a login on
`nt.swin.edu.au` and membership of a project with an allocation under `/fred`.
Check both:

```bash
ssh <user>@nt.swin.edu.au
ls -d /fred/<project>/<user>          # your directory in the allocation
lfs quota -g <project> /fred          # what is left of the 10 TB
```

Put an ssh key in place (`ssh-copy-id`) and give it a passphrase: OzStar's
policy forbids keys without one (see the end of 1.2).

### 1.2 Two-factor login: one code per work session

A login to OzStar needs a six-digit code from an authenticator app after the
key or password. Set it up once in the
[accounts portal](https://supercomputing.swin.edu.au/account-management/)
("Two-Factor Authentication") and keep the recovery codes.

The toolkit runs many short `ssh` and `scp` commands, and a code prompt on
each is unworkable. ssh can instead share one authenticated connection, the
*master*, among all later commands to the same host. This is the route the
OzStar documentation gives for interactive work
([Access, "Reusing SSH connections"](https://supercomputing.swin.edu.au/docs/1-getting_started/Access.html)).

**Once.** Add to `~/.ssh/config`:

```
Host nt nt.swin.edu.au ozstar.swin.edu.au *.hpc.swin.edu.au
    User <user>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h_%p
    ControlPersist 24h
    ServerAliveInterval 60

Host nt
    HostName nt.swin.edu.au
```

**Each work session**, in your own terminal:

```bash
ssh -fN nt.swin.edu.au        # key passphrase, then the code; the prompt returns
ssh -O check nt.swin.edu.au   # "Master running (pid=...)"
```

After that every `submit.py` and `campaign.py` command, and `scp`, `rsync` or
`sshfs` to `nt.swin.edu.au`, goes through the master with no prompt.
`ssh -O exit nt.swin.edu.au` closes it.

Checked on 2026-11-25 with the master open: three consecutive `ssh` commands
took 0.45 s each with no prompt and reached the same login node, `scp` worked
in both directions, and `submit.py status` ran.

What the settings mean:

- `ControlMaster auto` and `ControlPath`: a later connection finds the open
  one through the socket file and reuses it.
- `ControlPersist 24h` is an idle timer, not a session limit. The master
  closes 24 hours after the last command that used it ends, and every use
  restarts the clock, so a campaign that polls every few minutes keeps it open
  for as long as it runs.
- `ServerAliveInterval 60` sends a keepalive every minute, so an idle link is
  not dropped and a dead one is noticed.
- `nt.swin.edu.au` hands each new login to one of its login nodes. The master
  stays on the node it landed on, so every command of a session reaches the
  same node.

The master ends early when the laptop sleeps, the network or VPN changes, or
the machine restarts. Logins then need a code again: open the master afresh
with `ssh -fN nt.swin.edu.au` before rerunning toolkit commands. A command
with no terminal (a `nohup` job, a scheduled task, a coding agent) cannot be
asked for a code and fails with
`Permission denied (keyboard-interactive,hostbased)`.
Jobs already in SLURM are not affected, only the commands on the
laptop that watch them. On a Mac, `caffeinate -i <command>` keeps the machine
awake for a long campaign.

**Policy.** The OzStar login bulletin of 2026-09-21 reads: "Our security
policy prohibits sharing of access credentials (including with AI agents),
and the use of passphraseless SSH keys. All SSH keys must have a strong
passphrase." Three consequences for this toolkit:

- Running it yourself over a shared connection is ordinary interactive use and
  needs no exemption.
- While the master is open, any program running under your account on the
  laptop can use it without a code. That includes an AI coding agent. Do not
  let one use your key or your open connection unless HPC support has agreed;
  close the master (`ssh -O exit`) when you are done.
- A job that logs in with nobody present (a nightly `rsync`, a scheduled
  campaign) cannot enter a code. It needs a separate, restricted key that HPC
  support approves (hpc-support@swin.edu.au), never your own login key.

### 1.3 CADC and the MINERVA group

Inputs are copied from `arc:projects/minerva`, which needs a CADC account that
is a member of the `minerva` group. `../canfar/MANUAL.md` Part 1 covers getting
both. You do not need Science Portal access, only read access to the data.

Verify locally:

```bash
~/.venvs/canfar/bin/vls arc:projects/minerva/uds/mosaics/miri/m3.1
```

If that lists files, you are set. If `vls` is missing:

```bash
python -m venv ~/.venvs/canfar
~/.venvs/canfar/bin/pip install vos cadcutils
```

---

## Part 2. One-time setup

### 2.1 Environment

```bash
cd mophongo/examples/ozstar
export OZSTAR_USER=<user>
export OZSTAR_PROJECT=<project>          # default oz030
export OZSTAR_RUN=run3                   # no default: the run to work on (a new number only for a new fit)
P=~/.venvs/canfar/bin/python
```

The shared tree is `/fred/<project>/<user>/mophongo` (`$OZSTAR_BASE`), and the
run directory is `$OZSTAR_BASE/$OZSTAR_RUN`. It must be under `/fred`, because
`/home` has a 20 GB quota and one field's staged inputs are about 15 GB.

`$OZSTAR_RUN` is how versions are kept apart. Bump it for a new attempt; the
staged inputs, the PSF grids and the job scripts above it are reused.

### 2.2 Certificate

```bash
../canfar/remote/canfar-cert.sh          # prompts for the CADC password
$P submit.py cert                        # copies it to OzStar
```

`canfar-cert.sh` is one of the shell helpers in `../canfar/remote/`; it wants a
`canfar.conf` naming your CADC username, which `../canfar/MANUAL.md` Part 5
sets up. It writes `~/.ssl/cadcproxy.pem`, and refreshes it only when it is
close to expiring.

Valid for ten days. The staging job authenticates with this and nothing else, so
a campaign that has to stage after one expires needs both commands again. The
symptom otherwise is a staging job failing immediately on every file.

Only two things use it, and both ask first whether they have to. `ozify.py`
reads arc to find an input no manifest here already names; the staging job
copies an input that is not on `/fred` yet. For a release the toolkit has been
through once, neither has anything to do, so a re-fit needs no certificate and
does not notice that one has expired.

A certificate that exists but has expired used to be the confusing case:
`ozify.py` reported the release "not found on arc" and `submit.py cert`
installed the dead certificate on the cluster for the staging job to fail on.
Both now check the expiry rather than the file, and say so.

### 2.3 The run tree

```bash
$P submit.py push        # job scripts
$P submit.py setup       # clone mophongo, build the two venvs
```

`setup` runs on the login node, the only place with both internet and the module
system, and is idempotent. It builds:

- `$OZSTAR_RUN/config/venv`: mophongo and its dependencies, from the
  `python/3.12.3` module. The fits use this. It is per run, so a run's outputs
  can always be tied to the source that produced them. Its `bin/python` is a
  symlink into the module tree, so the same modules have to be loaded to use it.
- `bin/venv-vos`: the CADC transfer tools, from `/usr/bin/python3`. Shared
  across runs. Staging uses it, because staging runs on the datamover partition
  and those nodes have no `/apps` module tree at all.

It also checks the STPSF reference data (about 250 MB, at
`/fred/<project>/<user>/stpsf-data` by default, `OZSTAR_STPSF` to override).
Compute nodes have no internet, so a run that has to build a PSF grid cannot
fetch this itself; it has to be there first. `setup` prints the download
command if it is missing.

### 2.4 PSF grids

Grids cannot be built inside a fit here, the way they are on CANFAR. Building
one makes `stpsf` query MAST for the wavefront OPD at each exposure's date, and
compute nodes have no DNS, so the fit dies in half a minute with
`NameResolutionError: Failed to resolve 'mast.stsci.edu'`. The login node is the
only machine with both internet and the module stack.

```bash
$P submit.py push --psf                     # grids that already exist locally
$P submit.py psf uds_f770w cosmos_f770w     # build the rest on the login node
```

The two compose, because the build skips any grid whose file already exists, so
ship what you have and build the gaps. Do not run them concurrently: scp writes
straight to the destination name, and a half-written grid would be skipped by
the build and later read as a truncated FITS.

Grids live in `$OZSTAR_BASE/PSF`, above the run directory, so every later run
reads them. Once it is populated, fits need no network at all.

---

## Part 3. One band, end to end

### 3.1 Rewrite the config

```bash
$P ozify.py ../minerva/uds_f770w.json
```

writes two files: `uds_f770w_ozstar.json`, the same config with every input path
pointed at `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>`, and `uds_f770w_stage.tsv`, the list of eight
files to copy from arc.

The first run of this lists `arc:projects/minerva` to find where those eight
files live, and needs the certificate from 2.2. Later ones re-read the arc
sources out of the manifests already in the directory and go nowhere: only a
basename no manifest names sends it back to arc, and a basename carries its
release version, so that means a genuinely new release. `--reindex` forces the
listing if a file has moved on arc without being renamed.

For a first pass use a small patch. It takes minutes rather than the better part
of an hour, and reads only its own pixels off disk:

```bash
$P ozify.py ../minerva/uds_f770w.json --r-trial 1.5 --suffix _trial
```

**Rewrite the cluster configs after any significant config-related code
change.** The `_ozstar.json` files are generated, untracked copies of the
source configs, frozen at the moment `ozify.py` ran. After a change to the
config code (a field of `RunConfig`, `FitConfig`, `PhotConfig` or `PsfConfig`
added, renamed or given a new default; a catalog column that `fit.phot` should
name; a new staged input), regenerate the source configs
(`examples/make_minerva_configs.py`, `examples/make_uncover_configs.py`), then
rewrite and push the cluster ones (`ozify.py`, `submit.py push`) before the
next job. A campaign does the rewrite as its first step; a job started with
`submit.py run` alone, such as a photometry pass (3.6), runs whatever config
was pushed last. `submit.py push` compares each cluster config with its source
and stops when a setting differs; paths, the run name and the trial patch may
differ. `--config-dir` names a source directory other than `../minerva` and
`../uncovered`. The September 2026 MINERVA configs, for example, predate the
catalog columns of `fit.phot` and would give `ap_flux_est3` NaN.

### 3.2 Stage the inputs

```bash
$P submit.py push  uds_f770w_trial
$P submit.py stage uds_f770w_trial
```

This submits a job to the `datamover` partition, which copies each file from arc
and decompresses the gzipped ones. About 15 GB per field; UDS takes tens of
minutes. Files already present are skipped, so the job can be resubmitted after
a timeout and will resume.

`stage` first lists the shared `$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>` and submits nothing for a
field whose inputs are all there, which is the usual case for every run after the first,
since they sit in the group's directory and are shared. Nothing then contacts
CANFAR, which is why a re-fit works with an expired certificate. The job itself
makes the same check before reaching for `vcp`.

Pass several bands of a field in one call and they share a single job, since the
bands of a field share the F444W mosaic, its weight map and the segmap:

```bash
$P submit.py stage uds_f770w uds_f1280w uds_f1500w uds_f1800w
```

### 3.3 Run

`stage` prints its job id. Hang the fit off it so it cannot start on half-copied
data:

```bash
$P submit.py run uds_f770w_trial --after <jobid> --time 06:00:00
```

or without `--after` if the inputs are already there. Defaults are 32 cores,
96 GB and 24 hours.

### 3.4 Watch it

```bash
$P submit.py status                     # the queue
$P submit.py status --done 2026-08-17   # finished jobs, with MaxRSS
$P submit.py logs uds_f770w_trial       # tail the newest matching log
```

### 3.5 Results

```bash
$P submit.py fetch uds_f770w_trial   # fit table, scene catalog, log
```

The rest stays on `/fred`, since a full field writes tens of GB of residual and
stamps:

| file | what |
|---|---|
| `<name>_fit_table.fits` | the photometry: `flux_<i>`, `flux_<i>_total`, `err_<i>` |
| `<name>_residual.fits` | data minus model, the first thing to check |
| `scenes/<name>_scene_*.png` | per-scene diagnostics |
| `<name>_kernel.fits`, `<name>_psf_*.fits` | PSF and kernel maps |
| `<name>.log` | the run log |

### 3.6 Redo the photometry without refitting

The fit takes nearly all of a run. The aperture photometry that follows only
reads what the fit left on disk (templates, fitted amplitudes and shifts, the
residual), so a fix to the photometry code, a change to the `fit.phot` block
of a config, or a new PSF scale (`psf.ee_anchor`) does not need a new fit. The
`phot` step redoes that pass alone.

**A photometry pass stays in the run that made the fit.** A new run directory
is for a new fit only; every photometry pass over a fit runs in that fit's own
run, and its tables are versioned there (below). So the MINERVA passes go into
run3:

```bash
export OZSTAR_RUN=run3
$P upload_local.py ../minerva/uds_f*w.json ../minerva/egs_f*w.json   # sends what /fred lacks: the staged catalogs
$P submit.py setup                                       # the run's clone to origin/main, new dependencies into its venv
$P ozify.py ../minerva/uds_f770w.json ../minerva/egs_f770w.json --r-trial 0   # ... every band (3.1); run3 is full field
$P submit.py push uds_f770w egs_f770w
$P submit.py run uds_f770w --step phot --time 01:00:00   # one band first
$P submit.py run egs_f770w uds_f1280w --step phot        # then the rest
$P submit.py fetch uds_f770w --psf                       # tables, logs and the PSF maps
```

`setup` moves the run's clone to the current code and installs what that
code needs into the run's venv (pinned by `bin/constraints.txt` where it
exists). The fit itself is not redone; each table records the code of its
pass (`PHOTVER`), and the clone's reflog keeps the commit of the fit. Locally the same step is
`python -m mophongo.pipeline <config>.json phot`.

What it does:

- Restores the finished fit from `<name>_stamps.h5`, `<name>_templates.fits`
  and `<name>_residual.fits`. No scene is solved; the fitted amplitudes
  (`flux`, `err`, `err_pred`), scene and astrometry flags stay as they are.
- Reads the PSF maps of the run directory and, with `psf.ee_anchor = "crds"`
  (the default), ties their stamps to the CRDS encircled-energy curves for
  this pass. The factor is in the table header (`EESCL<i>`). The PSF and kernel
  maps on disk stay as the fit left them; a missing map, or a kernel map that
  does not fit the PSF maps, stops the pass.
- Rewrites the total-flux columns (`flux_<i>_total`, `err_<i>_total`): a total
  is the fitted amplitude over the stamp sum `ee_psf_lo` of the PSF map, so it
  follows the scale of the stamps.
- Recomputes every aperture column (`ap_*`, `aper_*`, `stampcor`, `totcor`,
  `cor`, `ee_psf_lo`, `totcor_cat`, `ap_flux_est3`) with the code and config
  now in place.
- Versions the table instead of overwriting it. `<name>_fit_table.fits` is
  always the current one; the table it replaces is archived as
  `<name>_fit_table.v<N>.fits` (`v1` is the fit's own, `v2` the first redo,
  and so on). The header cards `TABVER`, `PHOTVER` and `PHOTCFG` give each
  table's version number, the code version and the `fit.phot` settings.

The config of the pass comes from `ozify.py` and the source config as it is
now (3.1), so the new run gets today's `fit.phot` and catalog. Inputs that
changed on the laptop (a staged catalog, `examples/minerva/stage_catalogs.py`)
go up with `upload_local.py` first. A code fix needs a commit and a push:
`submit.py run` pulls the clone on `/fred` before it submits.

The pass compares its config with the fit's own snapshot, `<name>.json` in the
run directory, by file name. Every input that differs gives a warning in the log
and is named in the header card `PHOTDIFF`; the pass goes on. The one to watch
is `trial`: the source configs carry a 3 arcmin trial patch and run3 was fitted
full field, hence `--r-trial 0` above. Without it the sources outside the patch
get no `ap_flux_est3`. When both maps cover the same pixels, a different
`wht_lo` or `wht_lo_kind` changes the aperture errors, and `ap_flux_obs` by a
small part of its error; the other fluxes stay. The errors then take their pixel
variances from the new map while `err` and `err_pred` keep the fit's
calibration. Sources outside the footprint of the new map lose `ap_flux_est3`,
and the warning counts them. A newly staged catalog with another file name is
named too; that is as intended when its ids are the fit's. The source configs
now name the rms maps and run3 was fitted with the `_drz_wht` maps; to keep the
errors on the fit's calibration, point `wht_lo` of the cluster config back at
the `_drz_wht` map with `wht_lo_kind` `ivar`. The cards `PHOTWHT`, `PHOTWKND`,
`PHOTCAT` and `PHOTTRIA` record the weight map, its kind, the catalog and the
patch of each pass.

On a 1.5 arcmin COSMOS F770W patch (8290 sources) the step took 1 minute
against 14 for the full run, and reproduced the fit's own aperture columns to
4e-5. It has not been timed on a full field yet; expect minutes, and keep the
fit's memory request until that is measured. If the stamps file is missing the
templates are rebuilt through the fit's own template path and a stamps file is
written, which costs the convolution time and the disk space of a normal run.

---

## Part 4. A whole campaign

```bash
$P campaign.py --dry-run                        # the plan
$P campaign.py --check-versions --dry-run       # ... and what arc moved on to
$P campaign.py                                  # trial patches, every config
$P campaign.py --fields uds --bands f770w       # one band of one field
$P campaign.py --r-trial 0 --note "n3.0 UDS"    # the full-field release
./release.sh                                    # the same, arguments filled in
```

One command rewrites all 17 configs, uploads them, builds the environment, and
submits the work in the same three phases `../canfar/campaign.py` uses (`psf`,
`repair`, `run`) with the same step names and flags. Each even accepts the
other's name for the config rewrite, so `--from arcify` works here and
`--from ozify` works there. `--check-versions` reports configs pinned to an older
release than arc now holds, then carries on with the pinned ones.

Run it detached. The `psf` phase blocks, and the process is a child of your
shell:

```bash
OZSTAR_RUN=run3 nohup ./release.sh > ../../scratch/ozstar/run3.log 2>&1 &
```

If it does die mid-launch, nothing is lost: `push`, `setup` and `psf` are
idempotent, and a re-launch continues from where it stopped. Check
`submit.py status` first to see what was already submitted.

Only `psf` blocks. It cannot be a SLURM job, because the build resolves each
exposure's wavefront by querying MAST and compute nodes have no route to it, so
it is a detached login-node process the laptop polls. Everything after it is
submitted with `--dependency=afterok` and returns immediately: staging per
field, then that field's repair, then its band fits.

Three behaviours to expect:

- each field's repair waits on that field's staging with `afterok`, and its fits
  on the repair. A failed stage therefore leaves everything behind it queued as
  `DependencyNeverSatisfied` until SLURM cancels them, which is what you want and
  looks like jobs vanishing if you do not expect it;
- with both preparation phases skipped, a field whose PSF grids do not exist yet
  sends one band ahead of the rest. With no grid matching the config pattern the
  pipeline builds one, and several bands of a field would otherwise build the
  same grids concurrently into a single `psf_dir`;
- the source is pulled once for the whole campaign and checked against `--ref`,
  so every job runs one version of the code. The check refuses to submit when the
  clone on `/fred` is not that ref, including when the difference is a local
  commit you never pushed, since the cluster pulls GitHub. `--force-stale`
  overrides.

Each campaign writes `$OZSTAR_RUN/README.md` before submitting: the mophongo
commit, the release version each field is pinned to, your `--note`, and what
changed against the previous run directory. The commit is read from
`run<N>/config/mophongo`, not from your laptop, so it is the source that
actually ran.

To stop everything:

```bash
$P submit.py cancel        # by job-name prefix, not the whole account
```

To ship a code change mid-campaign:

```bash
$P submit.py sync          # git pull; the venv and running jobs are untouched
```

`sync` (and `run`, which calls it) stops when `pyproject.toml` changed, because it does not
install packages. Then run `submit.py setup` when no job of the run is running or queued.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ssh failed (255): ... Permission denied (keyboard-interactive,hostbased)`, or every command asks for a 2FA code | no shared connection is open. `ssh -fN nt.swin.edu.au` in your own terminal, then rerun (Part 1.2) |
| `Lmod has detected the following error: Parent modules not loaded` | Lmod is hierarchical: `python/3.12.3` needs `gcccore/13.3.0` first. The error names the parent |
| `ozify.py` says an input is `not found on arc`, or `none of the N arc subtrees listed` | usually an expired certificate rather than a missing file. `../canfar/remote/canfar-cert.sh --force`, then `submit.py cert` |
| Every `vcp` dies in `ImportError: libssl.so.1.1` | the EasyBuild shim on `PYTHONPATH` shadowed the venv. The job scripts `unset PYTHONPATH`; if you run something by hand, do the same |
| Staging job runs on a compute node and fails on every file | `--partition=datamover` was only in a `#SBATCH` directive, which a site plugin overrides. It has to be on the `sbatch` command line |
| `Memory specification can not be satisfied` for a stage job | datamover nodes advertise 4000 MB, so `--mem=4g` (4096) is impossible. Ask for 3 GB |
| `bad interpreter: .../venv/bin/python: No such file` on a datamover node | those nodes have no `/apps`, so the module python is not there. Use `venv-vos` |
| Fits stuck in `PENDING (DependencyNeverSatisfied)` | their staging job failed. Read its log, fix, resubmit staging, resubmit the fits |
| Job dies with no Python traceback | out of memory. Check `sacct -j <id>.batch --format=MaxRSS`, resubmit with more `--mem` |
| `stpsf` cannot find its data | `STPSF_PATH`. Compute nodes have no internet, so it must already be on `/fred` |
| Fit dies in 30 s with `NameResolutionError: Failed to resolve 'mast.stsci.edu'` | it tried to build a PSF grid, and stpsf resolves each exposure's OPD by querying MAST. Build the grids first: `submit.py push --psf` and/or `submit.py psf <configs>` (Part 2.4) |
| `refusing to run: /fred has [...], main is ...` | the clone was never moved to that ref, or the difference is a local commit you did not push. `submit.py sync`, or `git push`, then resubmit. `--force-stale` submits anyway |
| `STOP: pyproject.toml of origin/main differs`, or a job dies with `mophongo needs psfquilt ...` | the venv is older than the code. `submit.py setup`, then resubmit |
| `PSF build log has not grown for N min` | the detached login-node build died. Read the log path it names; a first build against an empty `$STPSF_PATH` is the usual cause |
| `No such file or directory` for an input | the staging job has not finished, or the config was not re-pushed after `ozify.py` |
| Campaign exits during `setup` or `psf` with no error | the shell it was a child of closed. Re-launch under `nohup`; the completed steps are idempotent |

## Reference

- Cluster reference (partitions, modules, quotas, SLURM): `~/.claude/ozstar.md`
- The CANFAR equivalent of this toolkit: `../canfar/README.md`, `../canfar/MANUAL.md`
- What the MINERVA products are and where: `MINERVA/data/00WHERE`
- CADC certificate, sshfs mounts, `vsync`: `../canfar/remote/`
- Getting data off CANFAR: `MINERVA/data/00CANFAR`
