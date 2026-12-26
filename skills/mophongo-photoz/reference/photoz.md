# `mophongo.photoz` and the release setups

Sources: `src/mophongo/photoz.py`, `examples/minerva/run_eazy.py`,
`examples/minerva/eazy/README.md`, `tests/test_photoz.py`.

## The release setups (`examples/minerva/eazy/`)

Copied from `arc:projects/minerva/<field>/catalogs/<version>/ACS+WEBB_chi-mean/EAzY/` on
2026-12-07, run paths removed (`photoz.run` sets them). Each `.param` names its source on
its first line.

| directory | catalog | MIRI fitted |
|---|---|---|
| `uds_n3.0_v1.2` | UDS `n3.0_v1.2` SUPER, the NIRCam photometry of `n3.0_m3.1_v1.2.1` | none |
| `uds_n3.0_v1.3` | UDS `n3.0_v1.3` SUPER | none |
| `cosmos_n3.0_v1.0` | COSMOS `n3.0_v1.0` SUPER, the NIRCam photometry of `n3.0_m3.0_v1.0.1` | none |
| `egs_n2.0_v1.3` | EGS `n2.0_v1.3` SUPER, the NIRCam photometry of `n2.0_m2.1_v1.3.1` | none |
| `uds_n3.0_m3.1_v1.2.1_wMIRI` | UDS `_wMIRI` (Y. Asada) | aperture F770W, F1280W, F1500W, F1800W |
| `cosmos_n3.0_m3.0_v1.0.1_wMIRI` | COSMOS `_wMIRI` (Y. Asada) | aperture MIRI |
| `egs_n2.0_m2.1_v1.3.1_wMIRI` | EGS `_wMIRI` (Y. Asada) | aperture MIRI |

Shared by all: templates `templates/sfhz/agn_blue_sfhz_13.param`, `template_error_10`,
`SYS_ERR` 0.05, no prior (`APPLY_PRIOR n`), IGM with the CGM damping wing (`ADD_CGM y`),
catalog fluxes already corrected for Galactic extinction, eazy-py 0.8.5. NIRCam runs:
`Z_MIN` 0.01, `Z_MAX` 20, `Z_STEP` 0.005 in (1 + z), `N_MIN_COLORS` 2, iterated zeropoints
(`ZPiter`, in the `.zeropoint`; the `noZPiter` twin is not kept). `_wMIRI` runs: the NIRCam
zeropoints with MIRI fixed at 1, `Z_STEP` 0.01, `N_MIN_COLORS` 5, `USE_ZSPEC_FOR_REST y`.
The release zout and h5 are on arc beside these files (UDS `n3.0_v1.2`: zout 571 MB, h5
972 MB) and are not copied into the repository.

`run_eazy.nircam_setup` maps a catalog to its NIRCam setup from `MIRIBASE` (or the file
name): `MINERVA-<FIELD>_<n>[_<m>]_v<version>_...`, dropping the patch number of a MIRI
catalog version (`v1.2.1` -> `v1.2`). A catalog that does not parse, or has no matching
directory, needs `--setup`.

## API

```python
from mophongo import photoz

setup = photoz.EazySetup.from_dir("examples/minerva/eazy/uds_n3.0_v1.2")   # one *.param, *.translate, optional *.zeropoint
setup = photoz.EazySetup.read(param, translate, zeropoint)                  # the same from explicit files
setup.bands()                                   # {"f444w": 377, ...}: f_<band> columns of the translate file
setup = setup.with_bands({"f770w": photoz.MIRI_FILTERS["f770w"]}, zeropoint=1.0)
setup.write(out, stem, catalog)                 # <stem>.zphot.{param,translate,zeropoint}, run keys set
zout = photoz.run(catalog, setup, out, inputs, n_proc=8, mask_flag=0, mask_bands=None,
                  subset=0, seed=1, write_h5=True)   # returns the zout path (or the subset table)
photoz.mask_flagged(cat, ["f770w"], 4)          # masks f_/e_<band> where miri_flag_<band> & 4; returns counts
photoz.rest_colors(zout)                        # U-V, V-J from restU, restV, restJ; NaN without a fit (-99)
photoz.uvj_class(u_v, v_j)                      # 1 quiescent, 0 star forming, -1 out of bounds or no color
photoz.dz_stats(z_new, z_ref)                   # n, median, p95, above_0.02, above_0.15 of |dz|/(1+z)
```

- `MIRI_FILTERS`: band to `FILTER.RES.latest` number, `f560w` 395 through `f2550w` 403.
- `with_bands` gives a band the setup already fits the new zeropoint and keeps its filter.
  It also sets `NOT_OBS_THRESHOLD` to -1e9: eazy leaves out every flux below that value, and the
  release's -90 drops real, noisy MIRI fluxes in units of 10 nJy.
- With that threshold `run` calls `leave_out`, which takes out what -90 used to catch by accident:
  missing bands (eazy turns an error of -99 into +99) and artifacts below -5 sigma.
- Read a `.eazypy.h5` with `photoz.load_h5`, not with `eazy.hdf5.initialize_from_hdf5`: eazy gives
  missing bands -99 +- 99 and fits them when the threshold is below -99. The file therefore carries
  `NOT_OBS_THRESHOLD` -90 for other readers, and the value of the fit in `NOT_OBS_THRESHOLD_FIT`.
- `run` links the eazy-photoz inputs, writes the setup (`RUN_KEYS`: `CATALOG_FILE`,
  `CATALOG_FORMAT`, `MAIN_OUTPUT_FILE`, `OUTPUT_DIRECTORY`, `FILTERS_RES` are set; every
  other parameter is the release's), fills masked fluxes with -99, applies the setup's
  `SYS_ERR`, fits in parallel, and writes `standard_output` with the rest-frame filters
  `RF_FILTERS` besides U, B, V, J. `subset` draws from `use_phot == 1` rows where the column
  exists.
- `run_eazy.py` exits with `lacks <columns>` when the catalog misses a column the translate
  file names, and applies `--mask-flag` only to MIRI bands that are fitted and have a
  `miri_flag_<band>` column.

## Checking a new setup against the release

Run `--subset` with `--release-zout` before any full field. With the setup alone
(`--no-miri`) the subset should reproduce the release to numerical precision; the
validation of Asada's UDS run gave median |dz|/(1+z) 0 and 95th percentile 2.2e-7 on
1967 objects. A large dz there means a wrong setup, filter file or template set, not a
MIRI effect.
