---
name: mophongo-catalog
description: "Add the mophongo MIRI photometry to a release catalog (the mMIRI value-added catalog, 'catalog addition') for MINERVA (UDS, COSMOS, EGS) or UNCOVER (Abell 2744): mophongo.value_added (band_columns, add_band_columns, rename_aperture_columns, anchor_meta), examples/minerva/make_mmiri_catalog.py with --site local|ozstar (examples/minerva/sites.py), UNCOVER's make_miri_catalog.py, the f_/e_/w_ columns from ap_flux_est3_1 and ap_err_est3_1, the miri_flag_<band> bits, the header cards, and the phot pass that fit tables without the est3 columns need. Use for 'make the mMIRI catalog for uds', 'add the MIRI fluxes to the SUPER catalog', 'what does miri_flag_f770w = 4 mean', 'the table has no ap_err_est3_1', or 'which catalog did the MIRI columns go into'."
---

# mMIRI: the mophongo MIRI fluxes added to the release catalog

The release catalog, row for row, with per MIRI band `f_<band>`, `e_<band>`, `w_<band>`
after the last NIRCam band and `miri_flag_<band>` at the end. `f_` and `e_` are the fit
tables' `ap_flux_est3_1` and `ap_err_est3_1`: totals on the catalog's own aperture-to-total
convention (`docs/TOTAL_CORRECTIONS.md`), so colors against the other `f_` columns are
aperture-matched. Unit `10 nJy`, the catalogs' own.

Code: `src/mophongo/value_added.py` (the columns), `examples/minerva/make_mmiri_catalog.py`
with `examples/minerva/sites.py` (MINERVA), and for Abell 2744 the UNCOVER project's
`sci/miri/catalogs/make_miri_catalog.py` (outside this repository). Fitting and fit tables:
the `mophongo` skill. Photo-z on the result: the `mophongo-photoz` skill.
API, header cards, UNCOVER details: `reference/value_added.md`.

## Requirements

1. **Fit tables with `id`, `ap_flux_est3_1`, `ap_err_est3_1` and `flag_astrom_1`.**
   `value_added.band_columns` raises a `ValueError` naming what is missing. Both est3
   columns need `fit.phot.totcor_col` (or the three Kron columns) and current code; a
   `phot` pass writes them without refitting, in the fit's own run
   (`examples/ozstar/MANUAL.md` 3.6). The MINERVA run3 tables on OzStar have
   `ap_flux_est3_1` but not `ap_err_est3_1`, so run3 needs that pass first.
2. **The run's band configs and the inputs they name, on the machine that runs the
   script.** It reads each config's `catalog`, `sci_hi` and `sci_lo` (headers, for the bin
   factor) and `wht_lo` (the full map, for `w_`). Run it where the data are: on OzStar,
   not on a laptop.
3. **One catalog.** Every band config must name the same catalog.

## MINERVA: `make_mmiri_catalog.py`

```bash
cd examples/minerva
python make_mmiri_catalog.py {uds,cosmos,egs} --tables <dir> --version v0.1 --run <run> \
    --out <versioned dir> [--site local|ozstar]
```

- `--tables` holds `<field>_<band>/<field>_<band>_fit_table.fits`: on OzStar the run's field
  directory (`$OZSTAR_BASE/<run>/uds`), elsewhere what `submit.py fetch` wrote. Every band
  found is added, in MIRI wavelength order.
- `--site` (`sites.py`) defaults to `ozstar` when `/fred` exists or `$OZSTAR_BASE` is set,
  else `local`.
  - `ozstar`: configs `$CFGDIR/<field>_<band>_ozstar.json` (default
    `$OZSTAR_BASE/$OZSTAR_RUN/config`), inputs by file name in `$DATA` (default
    `$OZSTAR_BASE/data`). A missing input exits with "stage it".
  - `local`: configs `examples/minerva/<field>_<band>.json`, inputs found anywhere below
    `make_minerva_configs.DATA`.
- The base is the release catalog the configs name, with the `_mophongo` suffix of a
  locally staged copy stripped, so its ids are the fit tables' ids. A `_wMIRI` base
  (Y. Asada's aperture MIRI added) keeps those columns as `f_aper_<band>`, `e_aper_<band>`,
  `w_aper_<band>`.
- `--version` names the mMIRI version (file name and `MIRIVER`); `--run` is recorded as
  `MIRIRUN` and may name another user's run (`asebasti/run1`).
- Output: `<out>/<base stem>_mMIRI_<version>.fits`. Put `--out` in a versioned directory.

### Worked example (OzStar, verified 2026-12-07)

```bash
CFGDIR=/fred/oz030/asebasti/mophongo/run1/config DATA=/fred/oz030/asebasti/mophongo/data \
python make_mmiri_catalog.py uds --tables /fred/oz030/asebasti/mophongo/run1/uds \
    --version v0.1 --run asebasti/run1 --out /fred/oz030/ilabbe/mophongo/photoz/uds/v0.1
```

Wrote `MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI_mMIRI_v0.1.fits`:
345792 rows, 194 columns (16 new: four bands times `f_`, `e_`, `w_`, `miri_flag_`), finite
MIRI fluxes f770w 119042, f1280w 120888, f1500w 120917, f1800w 118098. `CFGDIR` and `DATA`
point the `ozstar` site at another user's run tree, which the script only reads.

## `miri_flag_<band>`

| bit | constant | set where |
|---|---|---|
| 1 | `FLAG_ASTROMETRY` | the source's scene astrometry is flagged (`flag_astrom_1 != 0`): not converged, or no shift fitted (no anchors, or a saturated group with `fit.astrom_saturated_shift` `false`), or the shift taken from the neighboring scenes (`fit.astrom_field_check`) |
| 2 | `FLAG_SATURATED` | the fit table's `FLAG_SATURATED_TMPL` is set |
| 4 | `FLAG_NO_COUNTERPART` | S/N > 5 in the band while the catalog's F444W S/N < 5 |
| 8 | `FLAG_NO_REFERENCE` | S/N > 5 in the band and the catalog has no F444W measurement |

Bit 4: F444W is 3 magnitudes or more deeper than any MIRI band, so a MIRI detection of
an F444W non-detection is not that source's light. A row without both a finite flux and
a positive error gets NaN (masked) `f_` and `e_` and flag 0. UNCOVER v0.1 set bit 4 in
both cases (`unmeasured_as_faint=True`). EAZY can leave flagged fluxes out (`--mask-flag`,
the `mophongo-photoz` skill).

## Check `w_<band>` before using it

`w_` is the median positive value of `wht_path` in a 9 x 9 box at the source over the
map's 99th percentile (the SUPER catalogs' definition, for a weight map).
`make_mmiri_catalog.py` passes the config's `wht_lo` whatever its `wht_lo_kind`, and the
current MINERVA configs name the rms map there (`"wht_lo_kind": "rms"`). For such a run
`w_` is a ratio of rms values, high where the data are shallow. Look at the run's
`wht_lo_kind` first.
