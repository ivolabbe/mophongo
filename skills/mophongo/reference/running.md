# Running mophongo

Sources: `docs/quickstart.md`, `docs/pipeline.md`, `docs/diagnostics.md`, `docs/repair.md`,
`src/mophongo/pipeline.py` (`RunConfig`, `PsfConfig`), `src/mophongo/fit.py` (`FitConfig`,
`PhotConfig`), `src/mophongo/cli.py`, the two generators in `examples/`.

## Install and environment

- `poetry install` puts the environment in `.venv/` inside the checkout and not on `PATH`:
  prefix commands with `poetry run`, or `eval $(poetry env activate)` (Poetry >= 2.0), or
  `source .venv/bin/activate`. `pip install -e .` works in an environment you manage.
- Console scripts (`pyproject.toml`): `mophongo` (`mophongo.cli:main`) and
  `mophongo-repair` (`mophongo.repair:main`).
- Tests: `poetry run pytest`, or one file: `poetry run pytest tests/test_<module>.py`.
- ePSF grids: with `psf.autobuild` (default true) a run builds missing grids with
  `mophongo.psf_factory.PSFFactory` into `psf.dir`, once. stpsf queries MAST for the
  wavefront at each exposure date, so the build needs internet; OzStar compute nodes
  have none (see `clusters.md`). `stpsf` is pinned below 2.3, which refuses the 2.1.0
  reference data the MINERVA and UNCOVER grids use.

## The config

Required: `name` (prefixes every output), `out_dir`, `sci_hi`, `segmap`, `catalog`
(`id`, `x`, `y` on the detection grid, 0-indexed), `sci_lo`, `wht_lo`, `csv_hi`,
`csv_lo` (grizli `_wcs.csv` frame tables that drive the drizzled PSFs).

| field | default | notes |
|---|---|---|
| `wht_hi` | `null` | derived from `sci_hi` by `_sci.fits` -> `_wht.fits`; must exist |
| `wht_lo_kind` | `"ivar"` | `"rms"` reads `wht_lo` as 1/rms**2; use it for MIRI |
| `filter_lo` | `""` | fallback only; the `FILTER` card of `sci_lo` is read first |
| `psf` | block | `dir` (`data/PSF`), `pattern_hi`, `pattern_lo` (STDPSF regexes), `size` 4.0 arcsec, `autobuild` true, `provenance` `"warn"`, `ee_anchor` `"crds"`, `workers` 1, `date_mode` `"all"`, `blur_fwhm` `"default"`; `pixfrac_hi/lo`, `driz_kernel_hi/lo` `null` = the `PIXFRAC`/`KERNEL` cards of the mosaic, and the run stops when a card is missing too (A2744 MIRI: set in the config) |
| `trial` | `null` | `{"center": [ra, dec], "radius": arcmin, "margin": arcsec}`; reads only the patch; not for release numbers |
| `repair_saturated` | `false` | in-memory saturated-star repair at load time; the MINERVA configs set it |
| `repair_cache_path` | `".."` | relative to `out_dir`; bands of a field share one cache |
| `bg_filter_sigma` | 64.0 | background filter of the low-resolution band: weight calibration, and the map subtracted with `fit.fit_sky: false` |
| `bg_mask_passes` | 0 | 3 makes the source mask of that background again, so that the high end of a sky gradient is not masked; helps in Abell 2744, takes a little too much in UDS F770W |
| `fit.fit_sky` | true | one sky level per scene, solved with the fluxes; `false` subtracts the background map (runs before 2026-12-24) |
| `footprint_filter` | true | keep sources where `wht_lo > 0` |
| `scene_plots`, `scene_plots_max` | true, 200 | per-scene PNGs, capped |
| `save_stamps` | true | `<name>_stamps.h5`; the bulk of a run's disk use |
| `fitsmap_url` | `null` | FITSMap root for the scene-catalog link column |
| `fit` | `{}` | `FitConfig` keywords, including a nested `phot` block |

`FitConfig` fields commonly set: `fit_method` (`"floor"`), `floor_sigma` (1.5),
`fit_astrometry_joint` (true), `fit_astrometry_niter` (5; 0 disables shifts),
`extend_mode` (`"psf_wings"`), `scene_max_size` (1000), `scene_max_merge_radius` (1500 px),
`scene_cut_overlap` (false; true corrects sources at scene cuts in crowded fields, see `scene_leak_1`),
`template_min_snr` (0, off; 5 for the MINERVA and UNCOVER runs from 2026-12-16: sources below
that isophotal S/N on the template image get no template, see `snr_tmpl`),
`psf_wings_norm_after_zeroing` (false; true counts the wing light of a blend once, which
lowers `flux_1_total` of blended sources and leaves `ap_flux_est3_1` alone; set it before the
fit, `docs/templates.md`, "Normalization order").
`PhotConfig` (`fit.phot`): `aperture_diam` (`null`: size by `aperture_ee` instead),
`aperture_ee` (0.50; 0.70 until 2026-12-05), `aperture_catalog` (diameter or a catalog
column, e.g. `"use_aper"`), `units` (`"arcsec"`), `totcor_col`, `kron_flux_col`,
`aper_flux_col`, `kron_radius_col`, `kron_k` (1.0), `aperture_neighbor_scaling` (false; true
puts the est3 colors of blended sources on the scale of an aperpy catalog, and their totals
take over its excess: `docs/TOTAL_CORRECTIONS.md`, section 6). The measured aperture per source is
the larger of the catalog and encircled-energy apertures (`docs/outputs.md`).

Refused on load, with a message saying what replaced them: `r_trial` and `trial_center`
(now `trial`), the flat `psf_*` keys and `expect_frames` (now the `psf` block),
`extend_templates` (now `fit.extend_mode`). `run()` writes a fully explicit snapshot of
the executed config to `<out_dir>/<name>.json`, so a finished run reopens from its
directory alone.

## The generators

`examples/make_minerva_configs.py`, run from `examples/`:

```bash
python make_minerva_configs.py                 # every staged field and band
python make_minerva_configs.py uds egs         # selected fields
python make_minerva_configs.py --latest ozstar/minerva_latest.json   # the release scanned on arc
```

It reads the staged release under the module constant `DATA` (the maintainer's laptop
path; there is no flag, so edit it on another machine) and the versions in `RELEASES`,
and writes `examples/minerva/<field>_<band>.json` with a 3 arcmin trial patch at the
deepest covered spot, `wht_lo_kind: "rms"`, `repair_saturated: true`,
`fit.phot.aperture_ee: 0.5` and the SUPER catalog columns. `APERTURE_DIAM_ARCSEC` keeps
the IDL-matched diameters for runs that must tie to Y. Asada's catalog; it is not used
by default. The tracked configs carry the maintainer's absolute paths; for OzStar only
the basenames matter, since `ozify.py` rewrites every input to `$OZSTAR_BASE/data/<basename>`.

`examples/make_uncover_configs.py`, run from `examples/`, flags `--radius` (0 for full
field), `--center RA DEC`, `--suffix`, `--release {0.2,0.3}`, `--catalog <dir>` (e.g.
`v5.5-setB`: the catalog's own `tot_cor`; v5.4.1 uses the staged `tot_cor_cen`, v5.5-setC the staged `tot_cor_c`),
`--miri-version BAND=VER` (e.g. `f1000w=0.3.1`, a band's mosaic from another MIRI
version staged beside the release's), `--data`, `--out`. It takes
every non-path setting from `examples/minerva/uds_f770w.json` and writes
`examples/uncovered/a2744_<band>.json` plus `a2744_<band>_bcgfit.json`; the bCG fit and
subtraction order is in `examples/uncovered/README.md`.

## The CLI

Every subcommand takes the config JSON or the run's `out_dir`.

| command | flags |
|---|---|
| `mophongo run <config> [step ...]` | steps from `mophongo.pipeline.STEPS`; default `all` |
| `mophongo info <config>` | none; reads no pixels |
| `mophongo psf <map or config> <ra> <dec>` | `-o OUT`, `--map-kind {psf_hi,psf_lo,kernel}`, `--pixel-scale` |
| `mophongo stamps <config> <id> [id ...]` | `--ifilt`, `--half-size`, `-o OUT_DIR` |
| `mophongo diag <config> <id> [id ...]` | `--ifilt`, `--style {subphot,stages}`, `--size`, `--half-size`, `-o OUT_DIR` |
| `mophongo astrometry <out_dir>` (or a directory of out_dirs, or a config) | `--ifilt`, `-o OUT_DIR`; lists scenes whose shift disagrees with their neighbors, no refit |
| `mophongo config <out.json>` | `--force` to overwrite |
| `mophongo-repair <sci> <wht>` | `--filter`, `--csv`, `--psf-dir`, `--psf-pattern`, `--no-build-psf`, `--catalog`, `--segmap`, `--flux-frac`, `--merge`, `--out-dir`, `--mode {repair,subtract}`, `--plots`, ... (`docs/repair.md`) |

`psf` reads only the cached region map and is instant; `stamps` and `diag` restore the
run with `load_fit()`, which reads the mosaics. `prep` (`build_psfs` then the repair
cache) and `repair` (the repair cache alone) exist for campaigns (`docs/campaigns.md`).

## Python

```python
from mophongo.pipeline import Pipeline

pipe = Pipeline.from_config("f770w.json")   # a JSON, a run directory, or a RunConfig; lazy
pipe.run_all()                              # build_psfs, build_kernels, run, write_outputs; log in <out_dir>/<name>.log
pipe.table                                  # the fit table

pipe = Pipeline.from_config("<out_dir>").load_fit()   # restore a finished run, no refit
pipe.show_sources([4711])                             # image / model / residual per source
pipe = Pipeline.from_config("f770w.json").rerun_photometry()   # the phot pass
```

`load_outputs()` reloads the catalog-level products without pixels. The array interface
(`mophongo.pipeline.run(images, segmap, catalog=..., ...)`) suits mocks and experiments
and is described in `docs/quickstart.md`.

## The phot pass

Redoes the aperture photometry of a finished run from what the fit wrote, without
refitting: after a fix to the photometry code, a change to `fit.phot`, or a new PSF
scale (`psf.ee_anchor`). Use the finished run's config with the `fit.phot` changes you
want; an input that differs from the fit's (trial patch, image, segmap, catalog,
weight map, sky, PSF file) gives a warning and is named in the header card `PHOTDIFF`.
It needs `<name>_fit_table.fits`, `<name>_residual.fits`, `<name>_stamps.h5` (or
`<name>_templates.fits`, then templates are rebuilt and a stamps file written), the PSF
and kernel maps of the fit (read, never rebuilt or rewritten; a missing or wrong one is an
error) and the inputs the config names. The fit's own columns (`flux`, `err`, `err_pred`, scene and
astrometry) stay as they are; the aperture columns and `totcor_cat` are recomputed, and
in the current code the total-flux columns too (`Pipeline.rerun_photometry` docstring;
`docs/pipeline.md` still says the totals are kept). Tables are versioned
(`<name>_fit_table.v<N>.fits`, header `TABVER`, `PHOTVER`, `PHOTCFG`). One band per call.
A 1.5 arcmin COSMOS F770W patch took 1 minute against 14 for the fit.

## Disk

A full-field band writes roughly 12 GB (a 3.5 GB residual and 8 to 11 GB of stamps).
`"save_stamps": false` and `"scene_plots": false` cut that when the diagnostics are not
wanted; without stamps, `load_fit` and `phot` rebuild the templates.
