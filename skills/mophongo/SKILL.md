---
name: mophongo
description: "Run mophongo, the template-fitting photometry code behind the MINERVA and UNCOVER (Abell 2744) MIRI catalogs, and read its products: install (poetry or pip -e), run configs (JSON with # comments; RunConfig, PsfConfig, FitConfig, PhotConfig), the config generators make_minerva_configs.py and make_uncover_configs.py, the mophongo CLI (run, info, psf, stamps, diag, config) and mophongo-repair, the flux solve (fit_method floor), fit-table columns (flux_1_total, ap_flux_est3_1, flag_astrom_1), photometry passes without refitting, and campaigns on OzStar and CANFAR (campaign.py, submit.py, run directories). Use for 'run mophongo on <field> <band>', 'fit MIRI photometry with an F444W template', 'which column is the total flux', 'submit a MINERVA or UNCOVER run on OzStar or CANFAR', 'redo the aperture photometry', 'fetch the fit tables', or any question about a mophongo config, run directory or fit table. Adding the MIRI fluxes to a catalog is the mophongo-catalog skill; EAZY photo-z with them is mophongo-photoz."
---

# mophongo: template-fitting photometry

mophongo fits templates cut from a high-resolution detection image (F444W), PSF-matched
to a low-resolution band (usually MIRI), scene by scene, for the fluxes in that band.
Paths are relative to the checkout. The repository docs are the authority, the code wins
where they disagree. Long material: `reference/running.md` (config fields, generators, CLI
flags, Python API, `phot`), `reference/outputs.md` (files, columns, flags),
`reference/clusters.md` (OzStar and CANFAR commands and failures).

## Where to read

| need | read |
|---|---|
| index of the user docs (also https://mophongo.readthedocs.io) | `docs/index.md` |
| install, first run; every config field, step, the `phot` pass | `docs/quickstart.md`, `docs/pipeline.md` |
| output files and columns; the solve, errors, scenes | `docs/outputs.md`, `docs/fitting.md` |
| CLI, restoring a run, per-source figures; star repair | `docs/diagnostics.md`, `docs/repair.md` |
| campaigns, run trees, memory | `docs/campaigns.md` |
| OzStar, CANFAR: `MANUAL.md` from zero, then `README.md` | `examples/ozstar/`, `examples/canfar/` |
| Abell 2744 inputs, bCG subtraction, run1; conventions | `examples/uncovered/README.md`; `GUIDE.md` |

## Install

```bash
git clone https://github.com/ivolabbe/mophongo.git && cd mophongo
poetry install                 # into .venv/ in the checkout; or: pip install -e .
poetry run mophongo --help     # or: source .venv/bin/activate
```

Python >= 3.11, < 3.13. Building ePSF grids needs `stpsf`, its reference data
(`STPSF_PATH`) and internet: stpsf asks MAST for each exposure date's wavefront.

## Run one band

One run fits one detection band against one low-resolution band, described by a JSON
`RunConfig`; `#` lines are comments, unknown keys raise.

```bash
mophongo config default.json              # every setting at its default; fill in the <...> paths
mophongo run f770w.json                   # all steps; = python -m mophongo.pipeline f770w.json
mophongo run f770w.json psfs kernels      # steps: psfs kernels prep repair load loadfit info fit outputs phot all
mophongo info <out_dir>                   # summarize a run without reading pixels
mophongo run f770w.json phot              # redo the aperture photometry, no refit
```

Iterate on `"trial": {"center": [ra, dec], "radius": <arcmin>}`, then `"trial": null` for
the full field (PSF and kernel caches in `out_dir` are reused). Since 2026-12 the lo-res
PSFs are drizzled onto the detection grid, and every PSF sits at the center of its stamp: in a
run directory from older code, `psfs` and `kernels` rebuild once (log: "cached PSF maps ...
disagree on 'grid'", or 'center'). Relative paths resolve
against the working directory. MINERVA and UNCOVER configs come from
`examples/make_minerva_configs.py` (`examples/minerva/<field>_<band>.json`) and
`examples/make_uncover_configs.py` (`examples/uncovered/a2744_<band>.json`).

## Rules

1. **The version is the run directory, never a name suffix**: `run3/uds/uds_f770w`, not
   `uds_f770w_v3`. A new run number is for a new fit only.
2. **A photometry pass stays in the fit's run.** `phot` rewrites `<name>_fit_table.fits`
   and archives the old table as `<name>_fit_table.v<N>.fits`.
3. **Bulk data move cluster to cluster** (OzStar `submit.py stage` from CANFAR arc; CANFAR
   reads `/arc` in place): mosaics, residuals and stamps never pass through a laptop, and
   `submit.py fetch` returns only the fit table, scene catalog and log. Ask your human
   before moving more than about 1 GB to or from a laptop.
4. **ssh to OzStar only through your human's own open connection** (`ssh -fN
   nt.swin.edu.au` in their terminal, `examples/ozstar/MANUAL.md` 1.2); never handle keys,
   passphrases or 2FA codes. MANUAL 1.2 quotes OzStar's policy on AI agents: your human
   decides whether you may use the connection.
5. **MIRI is weighted with its rms map** (`"wht_lo_kind": "rms"`: MINERVA
   `rms_maps/*_drz_rms_extrabkg.fits`, UNCOVER ERR), never `_drz_wht` or the WHT
   extension, which is read noise only (`docs/pipeline.md`, `wht_lo_kind`).
6. **After a config-related code change, regenerate** the source configs, then
   `ozify.py`/`arcify.py` and `submit.py push` before the next cluster job (`AGENTS.md`,
   MANUAL 3.1). Cluster configs (`*_ozstar.json`, `*_canfar.json`) are generated: never hand-edit them.

## Flux solve

`FitConfig.fit_method` defaults to `"floor"` since 2026-12-05: least squares with every
flux at or above `-floor_sigma * err_pred`, `floor_sigma = 1.5`. `"nnls"` is the previous
default, `"clip"` the one before, `"lls"` unconstrained (`"fit": {"fit_method": "nnls"}`).
Why: `docs/fitting.md`, "The SceneFitter solver" (NNLS biases neighbors' photometry).

## Columns people take

Config runs fit one band, so columns end in `_1`; units are the fitted mosaic's `BUNIT`.

| column | meaning |
|---|---|
| `flux_1`, `err_1` | raw template amplitude, no correction past the PSF stamp; solver error |
| `flux_1_total`, `err_1_total` | total: amplitude over the stamp's encircled energy `ee_psf_lo_1` |
| `ap_flux_est3_1`, `ap_err_est3_1` | Estimator 3, a total on the detection catalog's convention; the mMIRI `f_`, `e_` |
| `aper_1` | aperture diameter actually used, arcsec |
| `flag_astrom_1` | 0 scene astrometry converged, 1 not converged (fitted at zero shift), -1 no shift fitted or no template, 2 shift taken from the neighboring scenes (`fit.astrom_field_check`, off by default) |
| `scene_1`, `FLAG_SATURATED_*` | scene id; saturation flags copied from the input catalog |

`ap_flux_est3_1` is NaN unless `fit.phot.totcor_col` or the three Kron columns are set.
All columns, flags, formulas: `reference/outputs.md`.

## Clusters

OzStar (`examples/ozstar/`): tree `/fred/<project>/<user>/mophongo/{bin,PSF,data,run<N>}`,
one clone per run in `run<N>/config/mophongo`, `campaign.py` for a release, `submit.py`
for single steps and `fetch`. CANFAR (`examples/canfar/`): the same layout under
`/arc/projects`, through the skaha API. Commands and failures: `reference/clusters.md`.

## Value-added MIRI catalog (mMIRI)

Adding the MIRI fluxes to the release catalog: the `mophongo-catalog` skill (`skills/mophongo-catalog/`).

## Photometric redshifts (EAZY)

Rerunning the release EAZY run with the MIRI bands: the `mophongo-photoz` skill (`skills/mophongo-photoz/`).

## Keeping this skill true

Checked against the code (`--help`, argparse, imports in the repository `.venv`) on
2026-12-07 at `860fe2a`. A change to behavior documented here updates this skill in the same
change: the code wins, the skill gets fixed. `skills/install.sh` links it, so `git pull` updates it.
