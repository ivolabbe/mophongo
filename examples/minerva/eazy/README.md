# MINERVA release EAzY setups

The parameter, translate and zeropoint files of the MINERVA photo-z runs, copied
from `arc:projects/minerva/<field>/catalogs/<version>/ACS+WEBB_chi-mean/EAzY/`
on 2026-12-07 (each `.param` names its source in its first line). The run paths
(`CATALOG_FILE`, `MAIN_OUTPUT_FILE`, `OUTPUT_DIRECTORY`) are removed;
`mophongo.photoz.run` sets them for the run it starts. `../run_eazy.py` uses
these to repeat a release run with the mophongo MIRI bands added.

| directory | catalog | run | MIRI fitted |
|---|---|---|---|
| `uds_n3.0_v1.2` | UDS `n3.0_v1.2` SUPER (the NIRCam photometry of `n3.0_m3.1_v1.2.1`) | `SFHZ_BLUE_AGN/SUPER/ZPiter`, Feb 2026 | none |
| `uds_n3.0_v1.3` | UDS `n3.0_v1.3` SUPER | `SFHZ_BLUE_AGN_SUPER_ZPiter`, Aug 2026 | none |
| `cosmos_n3.0_v1.0` | COSMOS `n3.0_v1.0` SUPER (the NIRCam photometry of `n3.0_m3.0_v1.0.1`) | `SFHZ_BLUE_AGN/SUPER/ZPiter`, Jul 2026 | none |
| `egs_n2.0_v1.3` | EGS `n2.0_v1.3` SUPER (the NIRCam photometry of `n2.0_m2.1_v1.3.1`) | `SFHZ_BLUE_AGN/SUPER/ZPiter`, Jul 2026 | none |
| `uds_n3.0_m3.1_v1.2.1_wMIRI` | UDS `_wMIRI` (Y. Asada) | `EAzY/`, Apr 2026 | aperture F770W, F1280W, F1500W, F1800W |
| `cosmos_n3.0_m3.0_v1.0.1_wMIRI` | COSMOS `_wMIRI` (Y. Asada) | `EAzY/`, Jul 2026 | aperture MIRI |
| `egs_n2.0_m2.1_v1.3.1_wMIRI` | EGS `_wMIRI` (Y. Asada) | `EAzY/`, Aug 2026 | aperture MIRI |

All runs share the UNCOVER release setup: template set `agn_blue_sfhz_13`
(eazy-photoz `templates/sfhz`), `template_error_10`, `SYS_ERR` 0.05, no prior,
IGM with the Asada CGM damping wing (`ADD_CGM y`), catalog fluxes already
corrected for Galactic extinction, eazy-py 0.8.5. The NIRCam runs fit z = 0.01
to 20 in steps of 0.005 (1 + z) with `N_MIN_COLORS` 2. Each NIRCam run exists
as `ZPiter` (iterated zeropoints, in the `.zeropoint` here) and `noZPiter`
(same parameters, no corrections); `ZPiter` is the one kept here, since the
`_wMIRI` runs build on its zeropoints. The `_wMIRI` runs use those NIRCam
zeropoints with MIRI fixed at 1, and differ from the NIRCam runs in
`Z_STEP` 0.01, `N_MIN_COLORS` 5 and `USE_ZSPEC_FOR_REST y`.

The `zout` tables and `.eazypy.h5` of these runs are on arc next to the files
(UDS `n3.0_v1.2` zout 571 MB, h5 972 MB); they are not copied here.
