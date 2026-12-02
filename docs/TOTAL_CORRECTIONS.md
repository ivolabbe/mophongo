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

### Checked and not a problem

- **Template extension.** The templates are extended outside the segment with
  the PSF scaled to the data inside it (`psf_wings`), over the full 4" stamp.
  Star templates follow the PSF model at every radius (0.694 against 0.689
  inside 0.32") and hold 0.946 of the direct total against 0.964 for the stamp.
- **F444W PSF model.** Absolute encircled energy 0.666, 0.753, 0.856 and 0.913
  inside radii of 0.16", 0.24", 0.41" and 0.82", stamp 0.964. CRDS APCORR:
  0.638, 0.747, 0.851, 0.908, and 0.960 at the stamp's equivalent radius.
- **MIRI PSF model.** The F770W model holds 4 to 5% more than CRDS APCORR at
  every radius from 0.3" to 1.0" (0.835 against 0.800 at 0.98"). That is
  intended: the model's growth curve is calibrated to observations (Ivo,
  2026-12-03). Do not move MIRI totals to the CRDS curve.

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
  (`src/mophongo/pipeline.py`), `PhotConfig.totcor_col` (`src/mophongo/fit.py`).
- Tests: `tests/test_aperture_ee.py`, `tests/test_rerun_photometry.py`.
- Real-data checks (not in the suite): `scratch/uncover/check_est3_truth.py`,
  `check_est3_totcor.py`, `inspect_templates.py`, `sim_est3_closure.py`.
- Catalog checks, with the data: `UNCOVER/sci/miri/data/stage/catalog_checks/`
  (`aperture_offset.py`, `verify_aperpy_fix.py`, figure, logs).
