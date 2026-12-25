# Outputs

Sources: `docs/outputs.md` (authoritative column list), `docs/fitting.md` (errors),
`docs/TOTAL_CORRECTIONS.md`.

## Files in `out_dir`

| file | contents |
|---|---|
| `<name>_fit_table.fits` | the photometry, one row per catalog source that survived the footprint and trial cuts |
| `<name>_fit_table.v<N>.fits` | earlier versions, archived by each `phot` pass (`v1` is the fit's own) |
| `<name>_residual.fits` | data minus model on the detection grid; the first thing to look at |
| `<name>_templates.fits` | per-template amplitudes, shifts and scene ids |
| `<name>_stamps.h5` | per-source template stamps (`write_stamps` in the code; several docs still say `_stamps.fits`) |
| `<name>_scene_catalog.csv` | one row per scene: position, shift, `flag_astrom`, `chi2_dof`, viewer link |
| `<name>_psf_hi.geojson`, `<name>_psf_lo.geojson`, `<name>_kernel.geojson` | cached PSF and kernel region maps |
| `scenes/<name>_scene_<id>.png`, `<name>_shift_field.png` | diagnostics |
| `<name>.json`, `<name>.log` | explicit config snapshot; the run log |

Only the fit table, scene catalog and log are small; residuals and stamps are GB.

## Fit-table columns

`<i>` is the fitted band, 1 for a config run. Positions `x`, `y` are 0-indexed pixels of
the detection image. Sources with no template carry NaN (`FitConfig.bad_value`); so do the
flux and error of a template without any weighted pixel (`err_pred_<i>` is infinite).

| column | meaning |
|---|---|
| `flux_<i>` | raw fitted amplitude: flux inside the modeled PSF support, uncorrected |
| `err_<i>` | solver error `sqrt(diag(A^-1))`, includes covariance with neighbors |
| `err_pred_<i>` | covariance-free error `1/sqrt(sum w T^2)`; `err/err_pred` well above 1 means blending |
| `throughput_<i>` | band-mean PSF stamp sum, fallback encircled energy |
| `flux_<i>_total`, `err_<i>_total`, `err_pred_<i>_total` | the three above divided by `ee_psf_lo` at the source: the total flux of a point source |
| `aper_<i>`, `aper_ee_<i>` | diameter used (larger of catalog and encircled-energy aperture), and the EE one |
| `ap_flux_<i>`, `ap_err_<i>` | raw sum on model + residual in `aper_<i>` |
| `ap_model_<i>`, `ap_res_<i>` | the source's own model, and the residual with other segments zeroed, in the same disk |
| `ap_flux_obs_<i>`, `ap_err_obs_<i>` | raw sum on the fitted image itself (no model removed) in the same disk, and its pixel noise; `ap_flux_obs - ap_flux` is the neighbors' model light there |
| `ap_flux_corr_<i>`, `ap_err_corr_<i>` | `ap_flux * totcor`: aperture flux to total, mophongo's own convention |
| `ap_flux_cat_<i>`, `ap_err_cat_<i>` | `ap_flux * cor * totcor_cat`: on the catalog's Kron total convention |
| `ap_flux_est3_<i>`, `ap_err_est3_<i>` | Estimator 3, `ap_model * cor * totcor_cat + ap_res` |
| `totcor_<i>`, `stampcor_<i>`, `cor_<i>`, `totcor_cat` | the corrections; see the naming rule in `docs/outputs.md` |
| `ee_psf_lo_<i>`, `ee_psf_hi` | encircled energy of the band and detection PSF stamps at the source |
| `scene_<i>` | scene id (-1 without a template); not stable across runs |
| `flag_astrom_<i>` | 0 converged, 1 still moving after `fit_astrometry_niter` passes and therefore fitted at zero shift, -1 no shift fitted or no template, 2 re-solved at the shift field of the neighboring scenes (only with `fit.astrom_field_check`, off by default) |
| `flag_bound_<i>` | 1 where the flux sits at the lower bound of the solve (`-floor_sigma * err_pred`, or 0 for `nnls` and `clip`), 0 free, -1 no template |
| `scene_leak_<i>` | flux offset expected from the light of other scenes, in flux errors; 0 away from scene cuts and saturated stars. Above 0.3 the flux is contaminated, unless `fit.scene_cut_overlap` was on (then it was corrected) |
| `astrom_weight_<i>` | weight as an astrometric anchor (1.0 non-anchor, 0.0 rejected) |
| `is_deblended`, `deblend_*`, `FLAG_SATURATED_*` | copied through from the input catalog when present |
| `snr_tmpl` | isophotal S/N on the template image; written when `fit.template_min_snr > 0`, and sources below that cut have no template |

The template flag bitmask (`FLAG_VALID`, `FLAG_SUM_ZERO`, `FLAG_PSF_EXTENDED`,
`FLAG_NO_COVERAGE`, ...) lives in the stamps file as `flag` and `flag_hi`, not in the fit
table (`docs/outputs.md`, "Template flag bits"; the code writes no `flag` column there).

Which flux to take:

- a total for a point source, or a quick look: `flux_1_total`. In a blend it is too high,
  most for the fainter source (point-source pairs at 0.25" to 1.0": +5%, pair sum +2%),
  unless the fit ran with `fit.psf_wings_norm_after_zeroing`. For a finished fit, multiply
  by `ee_tmpl` from the stamps file; a phot pass rebuilds that file when it is missing;
- colors against the detection catalog's other `f_` columns: `ap_flux_est3_1`, which is
  what the mMIRI catalogs carry. It is written only where `totcor_cat` and `cor_1` are
  finite, so the config needs `fit.phot.totcor_col` (MINERVA staged and UNCOVER
  catalogs: `tot_cor_cen`) or `kron_flux_col`, `aper_flux_col` and `kron_radius_col`.
  Results on it compare only against the release catalog's convention.
- `aper_1` is the realized aperture; quote it with any aperture flux.

Errors: the aperture errors are exact for an isolated source and an upper bound in a
blend; on mocks the scatter is 1.00 (isolated) and 0.96 (pairs) times the error column
(`tests/test_aperture_errors.py`). They share the weight map's calibration, so a wrong
`wht_lo` or `wht_lo_kind` scales every error.

Header cards: `EEBOX<i>`, `PSFSZ<i>`, `EECIRC<i>`, `RCIRC<i>` (PSF stamps actually used);
`TABVER`, `PHOTVER`, `PHOTCFG` (table version, code version and `fit.phot` of the pass);
`PHOTWHT`, `PHOTWKND`, `PHOTCAT`, `PHOTTRIA` (weight map, its kind, catalog and trial patch of the
pass), `PHOTDIFF` (inputs of the pass that differ from the fit's, `none` if all agree);
`EEANC<i>`, `EESCL<i>` (PSF scale anchor and factor, `psf.ee_anchor`).

## The mMIRI value-added catalog

Carrying these fit tables into the release catalog as `f_`, `e_`, `w_` and `miri_flag_`
columns is the `mophongo-catalog` skill (`skills/mophongo-catalog/`).
