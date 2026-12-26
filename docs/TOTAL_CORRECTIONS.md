# PSF, aperture and total corrections in est3: what went wrong and how it was found

Research note, 2026-12-03. Written after the Abell 2744 (UNCOVER) MIRI runs showed
`ap_flux_est3` off by 5 to 45% depending on the catalog aperture. Four separate
causes were found. Three were in mophongo's accounting and are fixed; the fourth
is in the detection catalog. This note records the accounting that is now in
the code, the tests that pin it, and the method that found the errors, so that
the next correction is derived and checked instead of tuned.

Column definitions are in {doc}`outputs`. The estimator itself is discussed in
`FLUX_ESTIMATORS.md`.

## The accounting

For a point source with true band total `F`:

| symbol | meaning | Abell 2744 value |
|---|---|---|
| `ee_psf_lo` | fraction of the band PSF inside its stamp (4" box) | 0.905 (F770W) |
| `ee_psf_hi` | fraction of the F444W PSF inside its stamp | 0.964 |
| `flux` | fitted flux, the flux inside the band's stamp | `F * ee_psf_lo` |
| `flux_total` | `flux / ee_psf_lo` | `F` |
| `L(R)` | fraction of the convolved template inside the measured aperture `R` | template sums to 1 over the stamp |
| `H(R_cat)` | fraction of the F444W template inside the catalog aperture | template sums to 1 over the stamp |
| `ap_model` | `flux * L(R)`, the true model flux inside `R` | |
| `cor` | `H(R_cat) * ee_psf_hi / (L(R) * ee_psf_lo)` | |
| `totcor_cat` | total over the flux in the catalog aperture, absolute | catalog `tot_cor` |

```
est3 = ap_model * cor * totcor_cat + ap_res
     = flux_total * [H(R_cat) * ee_psf_hi] * totcor_cat + ap_res
```

`H(R_cat) * ee_psf_hi` is the absolute fraction of the source's F444W light
inside the catalog aperture, and `totcor_cat` is its inverse on the catalog's
convention, so for a point source the model term is `flux_total = F`.

`ee_psf_lo` per band: F560W 0.897, F770W 0.905, F1000W 0.920, F1130W 0.921,
F1280W 0.914, F1500W 0.906, F1800W 0.884, F2100W 0.872, F2550W 0.864.

Two rules follow, and each of the errors below broke one of them:

1. **`totcor_cat` corrects the flux inside the catalog aperture and nothing
   else.** Whatever aperture the band was measured in, the high-resolution side
   of `cor` has to be evaluated at the catalog aperture.
2. **Every encircled energy is absolute, or its stamp loss cancels inside the
   same band.** A fraction of a template that sums to one over a finite stamp is
   not a fraction of the source.

## What went wrong

### 1. Both sums of `psfcor` at the measured radius (fixed, commit `31c8f47`)

The band is measured in the larger of the catalog aperture and the 70%
encircled-energy aperture (0.82" at F770W, 1.7" at F2550W). `psfcor` took both
of its sums at that measured radius. Where the encircled-energy aperture had
replaced a smaller catalog aperture, the F444W light between the two radii was
counted twice: once in `psfcor`, once in `totcor_cat`.

- Size: a point source at F770W was high by 1.31, 1.14 and 1.01 for catalog
  apertures of 0.32", 0.48" and 0.70"; extended sources by more.
- Reach: 93% of the fitted Abell 2744 sources in F560W to F1130W, and every
  source from F1800W on.
- Fix: `cor` takes the F444W sum at the catalog aperture. The column was
  renamed from `psfcor_<i>` because it is no longer a PSF correction alone.

### 2. Stamp-relative fractions (fixed 2026-12-03)

`cor` was a ratio of two stamp-relative fractions, and `totcor_cat` was rebuilt
with the F444W encircled energy relative to its stamp. The F444W stamp loss
then cancels between the two. The MIRI stamp loss has nothing to cancel
against: `ap_model * cor * totcor_cat` came out as `flux`, which is
`ee_psf_lo * F`. est3 was low by `ee_psf_lo` for every source, 9.5% at F770W.

- Fix: `cor` carries `ee_psf_hi / ee_psf_lo`, which makes it a ratio of
  absolute encircled energies. Equivalent to building the model term on
  `flux_total`.
- Not double counting: the wing term inside `totcor_cat` is F444W light outside
  the Kron aperture, `ee_psf_lo` is MIRI light outside the MIRI stamp.
- A noise-free simulation with unit-sum stamps cannot show this error. The test
  now uses stamps that hold 96% and 90%.

### 3. `totcor_cat` rebuilt on a different scale than the catalog's (fixed 2026-12-03)

`totcor_cat` was rebuilt from the catalog's `fauto`, `faper`, Kron radius and
mophongo's F444W PSF, with the encircled energy relative to the PSF stamp. It
came out at 0.958 of the catalog's own `tot_cor`, which is absolute. Reading
`tot_cor` directly without `ee_psf_hi` in `cor` was 4% high, which is how a
first trial of that route went wrong.

- Fix: the rebuilt value uses the absolute encircled energy, and
  `phot.totcor_col` reads the catalog column directly, which needs no Kron
  column. With both set the column is used and the log reports the comparison.
- Abell 2744 F770W: the rebuilt value is 0.9855 of `tot_cor` in the median over
  45551 sources, scatter 0.95%, none more than 5% off.

### 4. The UNCOVER catalog measured its apertures one pixel off (catalog, open)

The catalog code (aperpy, `src/source_extract.py` line 297 at commit `abe3b57`)
converts the source positions for the photometry with
`photwcs.wcs_world2pix(catalog['RA'], catalog['DEC'], 1)`. That returns
1-indexed (FITS) pixel coordinates, which are then passed to `sep.sum_circle`,
`sep.kron_radius`, `sep.sum_ellipse` and `sep.flux_radius`, all of which count
from 0. Every aperture sits at (x + 1, y + 1). Fix proposed upstream:
<https://github.com/astrowhit/aperpy/pull/1>.

```{figure} images/uncover_aperture_offset_stars.png
:width: 100%
:alt: Ratio of mosaic to catalog aperture flux for 38 stars against the aperture offset, with a sharp minimum of the star-to-star scatter at one pixel in x and y.

UNCOVER v5.4.1, F444W, 38 isolated unsaturated stars. The catalog flux inside
the 0.32" aperture (`f_f444w / tot_cor`) is reproduced to machine precision by
an aperture at (x + 1, y + 1), and is 6% below the aperture centered on the
star.
```

- Measured: at (x + 1, y + 1) the ratio is 0.9992 with zero scatter, for the 38
  stars and for 1794 bright isolated galaxies in all five aperture sizes. The
  0.9992 is one constant factor of the catalog.
- Effect on the 0.32" aperture: 6.0% for stars (0.3 to 10% star by star), 1.6%
  for bright galaxies. Larger apertures: 0.3% (0.48"), 1.0% (0.70"), 0.2%
  (1.0"), 0.1% (1.4").
- Why the catalog totals are still right: `tot_cor` is built from
  `fauto / faper`, and `faper` carries the same loss, so the two cancel in
  `f = faper * tot_cor`. Stars: catalog total over direct total 1.013 +- 0.006.
- Why est3 is not: `cor` supplies a centered aperture fraction and `tot_cor`
  expects an off-center one. est3 is 6% high for point sources on 0.32".
- Workaround until the catalog is redone: the staging adds `tot_cor_cen`,
  `tot_cor` times the F444W flux in the catalog aperture at (x + 1, y + 1)
  over that at (x, y), and the configs name it in `phot.totcor_col`. It is the
  catalog total over the flux of a centered aperture, so the catalog's colors
  are kept. The ratio is measured per source where the catalog F444W S/N is at
  least 10 (28% of the catalog). Below that it is noise (16th to 84th
  percentile 0.73 to 1.17 at S/N under 3), and those sources get the median
  ratio of their aperture class: 0.944, 0.978, 0.989, 0.997 and 0.998 for
  0.32" to 1.4". So a typical faint source's 0.32" catalog aperture flux is 6%
  low as well.
- MINERVA (UDS, EGS, COSMOS; Ivo, 2026-12-21): each source's own ratio, at any S/N,
  with aperpy's recipe (catalog RA, DEC, weight mask, other sources' segments left
  out). It is measured where `f_f444w` and both sums are positive. Every other
  source has NaN and no est3. `catalog_prep.add_totcor_per_source`; staged
  catalogs from level `.2` on. The median above is UNCOVER only.

```{figure} images/staged_level_1_vs_3.png
:width: 100%
:alt: Ratio of the pooled-median correction to the per-source correction against F444W signal-to-noise for UDS, EGS and COSMOS, equal above S/N 10 and scattered below.

`tot_cor_cen` of the first MINERVA staged catalogs (level `.1`, class median below
S/N 10) over the per-source value (level `.3`), sources with `use_phot = 1`. Above
S/N 10 both are the source's own ratio.
```

The MINERVA SUPER catalogs, same test on their F444W mosaics (2026-12-04,
`scratch/minerva_catalog_checks/`):

| catalog | stars | smallest star-to-star scatter | mosaic over catalog, 0.2" aperture at catalog (x, y) |
|---|---|---|---|
| UDS `n3.0_m3.1_v1.2.1` | 562 | 0.000% at (x + 1, y + 1), ratio 0.9987 | 1.223 (scatter 5.1%) |
| EGS `n2.0_m2.1_v1.3.1` | 336 | 0.000% at (x + 1, y + 1), ratio 0.9995 | 1.220 (scatter 4.5%) |
| COSMOS `n3.0_m3.0_v1.0.1` | 775 | 0.71% at (x, y), ratio 1.109 | 1.109 (scatter 0.7%) |
| COSMOS `n3.0_v1.3` | 746 | 0.000% at (x + 1, y + 1), ratio 0.9990 | |

UDS and EGS carry the same offset, and on their 0.2" apertures it costs 22%
of a star's light. COSMOS v1.0.1 (author `gsarrouh`) is centered, but its
catalog aperture fluxes are 0.90 of the sums on the `n3.0` mosaic and are not
reproduced exactly, so it was measured on another image or with another
convention; it also has no `flag_artifact` column. Its F444W star totals are
0.76 of a direct total (mosaic flux within 0.6" over the CRDS encircled
energy, 398 stars), where the aperpy catalogs give 1.018 (COSMOS v1.3), 1.016
(UDS v1.2) and 1.035 (EGS v1.3). COSMOS v1.3 (aperpy, July 2026) has the
offset like the others. The `tot_cor_cen` workaround applies to UDS, EGS and
COSMOS v1.3 as it is; its premise check refuses COSMOS v1.0.1.

### 5. The scale of the PSF stamps depended on the field of view of the stpsf grid (fixed 2026-12-03)

The stamp sums `ee_psf_lo` and `ee_psf_hi` were taken as absolute encircled
energies because stpsf normalizes a PSF at the entrance pupil. For MIRI below
13 micron that does not hold. stpsf adds the detector scattering (the
cruciform) with a kernel built on the PSF array, arms falling as
exp(-x / 25 pixels) = 2.75", and then rescales the array to the sum it had
before (`stpsf.detectors.apply_miri_scattering`, stpsf 2.1.0). A PSF computed
on a small field scatters less light and keeps all of it.

Light of one stpsf F770W PSF with detector effects, by field of view:

| field | inside 0.46" | inside 0.98" | inside 1.61" | 4" box |
|---|---|---|---|---|
| 8.1" | 0.752 | 0.842 | 0.884 | 0.910 |
| 11.2" (101 native pixels, the default of the grids) | 0.740 | 0.829 | 0.870 | 0.896 |
| 20.1" | 0.726 | 0.813 | 0.854 | 0.879 |
| 40" and 80" | 0.722 | 0.809 | 0.849 | 0.874 |
| CRDS `jwst_miri_apcorr_0014` | 0.700 | 0.800 | 0.850 | |

F560W is 4% high on the default field, F1000W under 1%, F1500W and redder not
at all (no cruciform in stpsf). The ratios between radii are the same for
every field to four decimals: the shape inside the stamp does not depend on
the field, only the scale. The fit works with unit-sum shapes, so fitted
amplitudes were right and every total was low by the factor.

Stars showed it first: Phoenix models fitted to the NIRCam photometry of the
catalog's stars predicted MIRI fluxes 4.6% (F560W) and 6.0% (F770W) above the
catalog (`UNCOVER/sci/miri/checks/`, `star_flux_scale.py`, `stpsf_vs_crds.py`).

**Fix: `psf.ee_anchor = "crds"` (default), `ee_anchor.py` of the package `psfquilt`.** The
JWST flux calibration is defined together with the encircled-energy curves of
the CRDS aperture corrections (MIRI: Gordon et al. 2025, AJ 169, 6, section
2.1), so the stamps are tied to those curves:

- one factor per band, `EE_reference(r) / median stamp EE(r)`, at the largest
  radius the reference tabulates inside the stamp (MIRI: the 80% radius, 0.74"
  to 1.54"; NIRCam: 1.95" for a 4" stamp);
- applied to the stamps where a PSF map is built or read (`build_psfs`,
  `_read_psf_map`), so `ee_psf_lo`, `ee_psf_hi`, the filter throughput, the
  `aperture_ee` radius and `EEBOX` all follow;
- recorded on the map (`ee_anchor`, `ee_scale`, `ee_radius`, `ee_value`,
  `ee_file`) and in the table header (`EEANC<i>`, `EESCL<i>`, `EERAD<i>`,
  `EEVAL<i>`, `EEREF<i>`; band 0 is the template band). The stamp sum the grids
  gave is `EEBOX / EESCL`;
- a JWST band missing from the reference is an error; a band of another
  telescope is left alone with a warning; `"none"` restores the old behavior.

The reference is `src/psfquilt/data/ee_reference.ecsv` in the psfquilt repository, made
from the CRDS files by `python -m psfquilt.ee_anchor <miri apcorr> <nircam apcorr>`; its
header records file names, URLs, checksums, pedigree and history.

A finished fit needs no refit: `rerun_photometry` takes `ee_psf_lo` from the
PSF map as it is now and rewrites the total-flux columns.

Abell 2744 `run1` stamps (4", 80 mas; F444W 40 mas):

| band | stamp sum from the grids | factor | stamp sum after |
|---|---|---|---|
| F444W | 0.964 | 0.995 | 0.958 |
| F560W | 0.896 | 0.951 | 0.852 |
| F770W | 0.904 | 0.958 | 0.866 |
| F1000W | 0.920 | 0.965 | 0.888 |
| F1130W | 0.920 | 0.966 | 0.889 |
| F1280W | 0.914 | 0.984 | 0.899 |
| F1500W | 0.905 | 0.993 | 0.898 |
| F1800W | 0.883 | 1.002 | 0.885 |
| F2100W | 0.872 | 0.993 | 0.866 |
| F2550W | 0.876 | 0.991 | 0.868 |

Checked on the full-field F770W run (`scratch/uncover/phot3_dryrun/`, clones
of the cluster run): with the anchor off the new code reproduces the old
code's table to 3e-6; with it on, `flux_1` is unchanged, `flux_1_total` is
1 / 0.95804 of before for every source, est3 of sources above S/N 20 is
1.0385 of before (`ee_psf_hi / ee_psf_lo` factors: 0.9947 / 0.9580), and the
70% aperture grows from 0.82" to 0.91" across (CRDS: 0.93").

Limits:

- The factor depends on the anchor radius where the stamps and the reference
  differ in shape: 0.5% in most bands, 1.5% in F560W and F770W between the 70%
  and 85% radii. Inside the 60% radius the curves differ by 2 to 7% (core:
  pixel size, drizzling, broadening); that does not enter.
- The anchor absorbs, and does not explain, a 0.5 to 0.7% excess of the
  drizzled stamps over their grids, in MIRI and in F444W alike.
- Building the MIRI grids on a wide field (40" is converged) and cropping
  would fix the cause; with the anchor in place it no longer changes totals.

### 6. The catalog scales its aperture sums for the area of neighbors, the template does not (2026-12-25, option)

aperpy (MINERVA, UNCOVER v5.5) calls `sep.sum_circle` with `mask=`, `segmap=` and
`seg_id=`. sep then leaves out the pixels of other segments and multiplies the sum by
(full area) / (area kept). `tot_cor_cen` (MINERVA) and `tot_cor` (UNCOVER v5.5) are totals
over such a scaled flux. The template is zero on other segments, and its sum in the
catalog aperture is not scaled. With `q` the area fraction of the catalog aperture that
other segments cover, est3 is `1 - q` times the flux on the catalog's scale: the color
against `f_f444w` is wrong by that factor. Sources with `q = 0` are not affected.

**Option: `phot.aperture_neighbor_scaling` (default `false`).** With it on, `ap_hi`, the
template's sum in the catalog aperture, is multiplied by `1 / (1 - q)`, and with it
`cor_<i>`, `ap_flux_cat_<i>`, `ap_flux_est3_<i>` (its model term) and their errors.
`q` is measured on the segmentation map and `wht_hi` of the run config, as the files are
(`Pipeline._neighbor_area_scaling`). A finished run needs a `phot` pass, no refit.

- Pixels without weight: the catalog leaves them out and scales for them too. Its
  aperture-to-total carries that part already, so they count in neither area of `q`.
- An aperture with no pixel left outside other segments gets no est3.
- Use it only with a catalog measured this way. UNCOVER v5.4.1 has plain apertures.

It corrects the color and not the total. Injected pairs 0.2" to 0.8" apart with a catalog
measured this way (whole-field UDS mock, F770W S/N > 20; medians, error of the median 0.1
to 3.4):

| q | n | color error, off | on | est3 / true - 1, off | on | `f_f444w` / true - 1 |
|---|---|---|---|---|---|---|
| 0 | 44 | +0.5% | +0.5% | +4.3% | +4.3% | +3.2% |
| 0.03-0.10 | 63 | -7.2% | +0.1% | +11.5% | +20.0% | +19.4% |
| 0.10-0.20 | 100 | -14.5% | -0.1% | +6.0% | +23.3% | +22.8% |
| 0.20-0.35 | 60 | -23.9% | 0.0% | +3.3% | +41.7% | +43.0% |

The catalog's own F444W totals of these sources are too high: the scaling gives the
covered area the mean surface brightness of the rest of the aperture, and the source is
fainter there. The same sums without the scaling give 1.01 of the true total at every `q`
in these pairs. UDS v1.2.1 shows the same trend against totals fitted with its own
templates (407 sources, F444W S/N > 20): 1.31, 1.58 and 1.69 at `q` of 0.03 to 0.1,
0.1 to 0.2 and above 0.2, relative to sources with `q = 0`. So the option puts all bands
on one scale, for colors and SED fits, and the totals carry the catalog's error.
`flux_<i>_total` of the same pairs is within 6% of the truth at `q` up to 0.35.

### Checked and not a problem

- **Template extension.** The templates are extended outside the segment with
  the PSF scaled to the data inside it (`psf_wings`), over the full 4" stamp.
  Star templates follow the PSF model at every radius (0.694 against 0.689
  inside 0.32") and hold 0.946 of the direct total against 0.964 for the stamp.
- **F444W PSF model.** Absolute encircled energy 0.666, 0.753, 0.856 and 0.913
  inside radii of 0.16", 0.24", 0.41" and 0.82", stamp 0.964. CRDS APCORR:
  0.638, 0.747, 0.851, 0.908, and 0.960 at the stamp's equivalent radius.
- **MIRI PSF model.** Not fine after all: see item 5 above. The F770W model
  held 4 to 5% more than CRDS APCORR at every radius from 0.3" to 1.0" (0.835
  against 0.800 at 0.98"), which was first read as a growth curve calibrated
  to observations. It was the scale of the stpsf grids.

### Still open

- Templates of small faint galaxies (segment radius 0.47", F444W AB 25.4) hold
  0.90 of the direct F444W total against 0.964 for the stamp. PSF-scaled wings
  beyond a small segment are fainter than an extended source's outskirts.
  Effect on the fitted totals not measured.
- Sources measured above their catalog aperture are still 4% high after
  everything (1.04 +- 0.03, 68 galaxies), which is not significant.

## Tests

**Known truth.** `tests/test_aperture_ee.py`: a noise-free two-band run of a
point source and a galaxy, each with a catalog aperture below and above the
encircled-energy aperture, with PSF stamps holding 96% (hi) and 90% (band).
est3 returns the true total to 1e-3 with the catalog column, with the rebuilt
correction, and with both. Before fix 1 the two small apertures gave 1.45 and
2.40 times the truth; before fix 2 every source gave 0.90.

**Real data.** 642 isolated Abell 2744 F770W sources more than 60" from the
core, with no bCG model under them and under 2% of their F444W light from other
segments. The reference is independent of the templates: the flux in a 0.82"
radius aperture in both bands, local sky from an annulus, divided by the PSF
encircled energy. est3 is right when it stands to the direct MIRI total as the
catalog's F444W total stands to the direct F444W total:

```
Q = (est3 / T_miri) / (f_f444w / T_444) = 1
```

| sample (S/N > 10) | n | fitted total | old code | fix 1 | fixes 1 to 3, rebuilt | fixes 1 to 3, `tot_cor` | plus centered `tot_cor` |
|---|---|---|---|---|---|---|---|
| stars, all on 0.32" | 15 | 0.98 +- 0.03 | 1.23 +- 0.03 | 0.95 +- 0.01 | 1.05 +- 0.02 | 1.06 +- 0.02 | 1.00 +- 0.02 |
| galaxies above `use_aper` | 68 | 1.01 +- 0.04 | 1.00 +- 0.03 | 0.94 +- 0.03 | 1.04 +- 0.03 | 1.05 +- 0.03 | 1.04 +- 0.03 |
| galaxies at `use_aper` | 559 | 1.02 +- 0.01 | 0.909 +- 0.003 | 0.909 +- 0.003 | 1.007 +- 0.004 | 1.012 +- 0.004 | 1.010 +- 0.004 |

The old code's 1.00 for the small galaxies was two errors canceling. A ratio
against the fitted total alone would not have shown any of this, because the
catalog and the template fit define "total" differently.

## How the errors were found

1. Write the estimator in terms of the true total and absolute encircled
   energies, and say for each factor what it must equal for a point source.
2. Check each factor against its own independent measurement: the template
   fraction against the image, the catalog aperture flux against the image, the
   PSF model against CRDS and against stars, the fitted total against a direct
   large-aperture total.
3. Only then change the code. A factor added because the answer moves toward 1
   is not a fix: the first trial of `ee_psf_lo` was that, and it left a 5%
   excess for stars that turned out to be the catalog.
4. When a number is off by a clean amount, test geometry first. The 6% of the
   stars was scanned against aperture offset and aperture radius; only the
   offset (+1, +1) reproduced every star.

## Files

- Code: `Pipeline._totcor_cat`, `Pipeline._add_aperture_photometry`
  (`src/mophongo/pipeline.py`), `PhotConfig.totcor_col`,
  `PhotConfig.aperture_neighbor_scaling` (`src/mophongo/fit.py`).
- Scale of the PSF stamps: `ee_anchor.py` and `data/ee_reference.ecsv` of the
  package `psfquilt`; `PsfConfig.ee_anchor`,
  `_anchor_psf_map`, `Pipeline._read_psf_map`, `Pipeline._refresh_totals`.
- Tests: `tests/test_aperture_ee.py`, `tests/test_rerun_photometry.py`,
  `tests/test_ee_anchor.py`.
- Real-data checks (not in the suite): `scratch/uncover/check_est3_truth.py`,
  `check_est3_totcor.py`, `inspect_templates.py`, `sim_est3_closure.py`.
- Catalog checks, with the data: `UNCOVER/sci/miri/data/stage/catalog_checks/`
  (`aperture_offset.py`, `verify_aperpy_fix.py`, figure, logs).
