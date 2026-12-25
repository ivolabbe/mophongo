---
name: mophongo-photoz
description: "Rerun the MINERVA release EAZY photometric redshifts with the mophongo MIRI bands added: mophongo.photoz (EazySetup.from_dir/read/with_bands/write, run, mask_flagged, uvj_class, dz_stats, MIRI_FILTERS), examples/minerva/run_eazy.py, the release setups in examples/minerva/eazy/ (the NIRCam SUPER sfhz_blue_agn ZPiter run is the reference; Y. Asada's _wMIRI runs differ), the eazy-photoz checkout ($EAZYCODE) and the eazy-py install, the subset check against the release zout before a full field, masking flagged MIRI fluxes, OzStar compute-node jobs, and the SED overview pages. Use for 'rerun eazy with the MIRI bands', 'photo-z of the mMIRI catalog', 'compare with the release photo-z', 'reproduce Asada's wMIRI run', 'set up eazy-photoz for mophongo', 'UVJ classes from the new run', or 'SED pages of the new photo-z'."
---

# EAZY with the mophongo MIRI bands

A release photo-z run is described by three small files: `.param`, `.translate` and
`.zeropoint`. `mophongo.photoz` reads them, adds the MIRI bands of an mMIRI catalog at
zeropoint 1, and fits with that setup, so the MIRI bands are the only difference from
the release run. Input: an mMIRI catalog (the `mophongo-catalog` skill). Code:
`src/mophongo/photoz.py`, `examples/minerva/run_eazy.py`, the setups in
`examples/minerva/eazy/` (with `README.md`). API and setup details:
`reference/photoz.md`.

## Set up once (the person running it)

- **eazy-py** in a venv with mophongo installed: `pip install eazy==0.8.6`. Never
  `pip install --target`. mophongo does not depend on it; `photoz.run` imports it.
- **eazy-photoz** (templates and filters), cloned by you, on a login node on OzStar
  (compute nodes have no internet):

  ```bash
  git clone https://github.com/gbrammer/eazy-photoz && cd eazy-photoz
  git checkout 0499b4b                          # the commit UNCOVER used
  ln -s filters/FILTER.RES.latest . && ln -s filters/FILTER.RES.latest.info .
  export EAZYCODE=$PWD                          # or pass --inputs
  ```

  `photoz.link_inputs` needs `templates/`, `FILTER.RES.latest` and `FILTER.RES.latest.info`
  at the top of the checkout, and links them into each output directory.

## The reference run

By default `run_eazy.py` repeats the **NIRCam SUPER `sfhz_blue_agn` ZPiter** release run of
the catalog the MIRI columns went into: it reads the header `MIRIBASE` and maps the
catalog to its NIRCam setup (`n3.0_m3.1_v1.2.1` -> `eazy/uds_n3.0_v1.2`). It adds every MIRI
band with an `f_<band>` column at zeropoint 1; Asada's `f_aper_<band>` are not fitted.
Y. Asada's `_wMIRI` runs are a different setup (`Z_STEP` 0.01 against 0.005, `N_MIN_COLORS`
5 against 2, `USE_ZSPEC_FOR_REST y`): use one only with `--setup` to reproduce her run,
never as the comparison for the mophongo bands.

## Run

```bash
cd examples/minerva
# 1. control: the setup alone reproduces the release on 2000 random use_phot objects
python run_eazy.py <mMIRI catalog> --out <dir>/control --no-miri --subset 2000 --release-zout <staged zout name>
# 2. the full field with the MIRI bands
python run_eazy.py <mMIRI catalog> --out <dir>/v0.1
# variant: leave out MIRI fluxes whose miri_flag_<band> has bit 4
python run_eazy.py <mMIRI catalog> --out <dir>/v0.1_mask4 --mask-flag 4
```

Flags: `--inputs` (default `$EAZYCODE`), `--out` (required; a version directory), `--site
{local,ozstar}`, `--setup <dir>`, `--no-miri`, `--mask-flag <bits>`, `--subset <n>`,
`--release-zout` (a path, or a file name looked up at the site), `--n-proc` (8).

**Where.** Full fields (UDS 346k objects, EGS 521k) belong on a compute node; 2000 objects
fit in 7.6 s on 4 processes after about 4 min of template setup. On OzStar submit
`examples/ozstar/jobs/eazy.slurm` (its header has the `sbatch --export` line: `PYTHON`, `SRC`,
`CATALOG`, `OUT`, `EAZYCODE`, `RELEASE_ZOUT`, `DATA`): the control above, then the full field.
A worked instance is `/fred/oz030/ilabbe/mophongo/photoz/uds/v0.1/eazy.sbatch` (UDS, job
22379503). The release zout and h5 to compare with are staged into `$OZSTAR_BASE/data` by
`submit.py latest --get` (`examples/ozstar/minerva_latest.py`, its `eazy` entry: the NIRCam
ZPiter zout and h5 only), so `--release-zout` takes the staged file name there.

**Validation.** Reproducing Asada's UDS `_wMIRI` run with this module on 2000 random
`use_phot` objects: n 1967, median |dz|/(1+z) 0, 95th percentile 2.2e-7, none above 0.02
(eazy 0.8.6 against her 0.8.5). The control on OzStar (NIRCam bands of the UDS mMIRI v0.1
catalog against the release `n3.0_v1.2` ZPiter zout): n 1980, median 0, 95th percentile
1.5e-7, none above 0.02. EGS (mMIRI v0.1 on `n2.0_m2.1_v1.3.1` against the release `n2.0_v1.3`
zout, 2026-12-12): n 1972, median 1.6e-8, 95th percentile 1.1e-6, but 32 (1.6%) above 0.02. All
32 are objects whose NIRCam/HST photometry changed between the catalogs: `n2.0_v1.3` stores masked
fluxes as `f_<band>.mask` columns and the release EAzY run fitted the masked values; `v1.3.1`
(the wMIRI base) has them as NaN (49,976 band values in 21,417 objects, 4.1%; nothing else
differs). The setup itself reproduces the release, and a release-vs-mMIRI difference for such an
object is partly this, not MIRI.

## Outputs in `--out`

| file | content |
|---|---|
| `<stem>.eazypy.zout.fits` | the release zout columns plus `u_v`, `v_j`, `uvj_class` (1 quiescent, 0 star forming, -1 out of bounds or no fit); header `EZSETUP`, `EZCAT` |
| `<stem>.eazypy.h5` | the fit, for SED plots |
| `<stem>.zphot.param`, `.translate`, `.zeropoint` | the setup actually run |
| `<stem>.subset.fits` | with `--subset`: `id`, `z_phot`; the dz statistics go to the log |
| `<stem>_masked<bits>.fits` | with `--mask-flag`: the catalog fitted |

`<stem>` is the catalog's file stem. Versions are directories: a new setup or catalog is
a new `--out`, never a renamed file.

## SED overview and source pages

Ported from the UNCOVER MIRI diagnostics (`eazy/diagnostics.py`, `objects/v2/`). Library:
`src/mophongo/sed_pages.py` (`select_classes`, `extract_fits`, `overview_page`,
`photoz_comparison`, `residual_page`, `cut_stamps`, `fetch_cutout`, `summary_page`); driver:
`examples/sed_pages.py`, one subcommand per step, all reading and writing `--out`
(a version directory). **Any survey** (since 2026-12-11): an aperpy NIRCam catalog with the
mophongo MIRI columns added (MINERVA UDS, COSMOS, EGS; UNCOVER), its EAZY run with MIRI, the
release EAZY run, and the mophongo run configs. Nothing in the driver names a survey:

```bash
python examples/sed_pages.py select   --catalog <mMIRI> --zout <new zout> --release-zout <zout> --out <dir>
python examples/sed_pages.py fits     --catalog <mMIRI> --h5 <new h5> --release-h5 <h5> --out <dir>
python examples/sed_pages.py stamps   --catalog <mMIRI> --configs <run>/config --out <dir>
python examples/sed_pages.py dja      --catalog <mMIRI> --out <dir>
python examples/sed_pages.py overview --catalog <mMIRI> --zout ... --release-zout ... --out <dir>
python examples/sed_pages.py pages    --catalog <mMIRI> --zout ... --release-zout ... --out <dir>
```

- **One source by id, no `select`:** give `--ids <id> ...` to `fits`, `stamps`, `dja` and
  `pages`. Ids that no class holds join the class `requested` in `targets.json` (created if
  need be; a later `select` keeps them); the page is `requested/<NN>_<id>_summary.png`.
- `--configs`: the run configs (files, a directory of them, or a glob such as
  `run1/config/uds_*_ozstar.json`). The run named `<field>_<band>` is that band's
  (`uds_f770w_trial` is not); two runs of one band stop the step. From it `stamps` cuts
  `sci_lo` (the image fitted), `segmap`, and the residual `<out_dir>/<name>_residual.fits`
  (`--run-dir <dir>` reads `<dir>/<name>/` instead, for a run that moved).
- Where mophongo fitted another image than the observed one (UNCOVER: bCG-subtracted
  mosaics), give the observed mosaics with `--observed f770w=<path> ...` to `stamps` and
  `pages`, and `--fitted-label bCG-subtracted`: the band stamps then show the mosaics as
  observed, the model and residual panels the fitted image (stamp kind `miri_fit`).
- Page titles: `--survey` (default: the catalog file name up to its first underscore,
  `MINERVA-UDS_...` -> "MINERVA UDS", `UNCOVER_...` -> "UNCOVER"), `--miri-version` and
  `--mophongo-run` (default: catalog header `MIRIVER`, `MIRIRUN`), `--eazy-run` (default:
  the directory of `--zout`).

- Classes (`CLASSES`): `stars`, `red` (red F444W-F770W), `red_flagged`, `z9`, `lrds`,
  `highz`, `quiescent` (UVJ). `select` takes the first `--per-class` (default **5**) of each
  into `targets.json`; more only on request (`--per-class`, or `--ids` on later steps).
  `lrds` stays empty unless `--lrds <table with ra, dec>` is given. Spectroscopic redshifts
  are the catalog's `z_spec` where positive.
- **With a z_spec, every SED fit on the pages is drawn at z_spec only** (Ivo, 2026-12-10):
  `fits` refits each run there from the saved h5 (`show_fit(zshow=z_spec)`, template
  coefficients at fixed z, no new photo-z run) and `shown_fit` picks that fit, with its
  model band fluxes and chi2. No SED is drawn at the photo-z of such a source; the p(z)
  panel and the panel text keep the photo-z of both runs. A run whose photo-z failed
  (`z_phot = -1`, chi2 minimum on the grid edge, e.g. extreme LRDs) still gets its SED.
- `fits` and `residuals` load both full EAZY runs (`eazy.hdf5.initialize_from_hdf5`
  refits every object at z_best, and the chi2 grid of a 350k-object field is over 1 GB):
  run them where eazy-py and the h5 files are, on a compute node for a full field.
- **macOS: call eazy only from a script with `if __name__ == "__main__":`** (`run_eazy.py`
  and `sed_pages.py` have one). eazy fits through `mp.Pool`, and macOS spawns workers by re-importing the
  main script: without the guard each worker reruns the top level, dies, and is replaced,
  and the job hangs with no output (a top-level `extract_fits` check ran 4.5 h on
  2026-12-07). Linux (OzStar) forks and is not affected.
- `dja` fetches HST and NIRCam cutouts over HTTP from the DJA cutout service: laptop or
  OzStar login node only (compute nodes have no internet); copy `cutouts/dja_*` to the
  `--out` where `pages` runs. The service has no cutouts of some bands (UDS: f775w,
  f850lp, f098m, f105w, f335m, f430m, f480m on 2026-12-11); those stamps are empty.
- The photometry on the pages and in `miri_fit_residuals` is catalog flux times the run's
  zeropoint per band, the scale of the model (`fitted_photometry`); magnitudes in the text
  are the catalog's. An `eazy_fits.pkl` from before 2026-12-25 holds plain catalog fluxes:
  run `fits` again.
- Outputs: `sed_<class>.png`, `photoz_comparison.png`, `diagnostics.md`,
  `miri_fit_residuals.png/.csv`, and `<class>/<NN>_<id>_summary.png` (NN is the panel on
  `sed_<class>.png`).

**Validated (2026-12-07):** `select` reproduces the UNCOVER red lists exactly and in order
(67 + 119 sources) when given UNCOVER's spectroscopic redshifts; `select`, `stamps` and `dja`
run on the UDS `_wMIRI` catalog. **2026-12-11:** `fits`, `stamps` and `pages` end to end on
OzStar for UDS sources by id (mMIRI v0.1 of Alma's run1, its EAZY run and the release ZPiter
run; about 8 min for one source, most of it loading the two h5 files); the generic driver's
page equals the MINERVA driver's pixel for pixel; `tests/test_sed_pages.py` (19 tests).
**Not yet validated:** `fits` against the UNCOVER `objects/v2/eazy_fits.pkl`, an UNCOVER page
through this driver (`--observed`, `--fitted-label`), and `overview` on a real EAZY run.

## Keeping this skill true

Flags and imports checked against the code in the repository `.venv` on 2026-12-07
(eazy-py itself is not installed there, so `photoz.run` was not executed). A change to
the behavior documented here updates this skill in the same change.
