# UNCOVER runs: Abell 2744, the UNCOVERed MIRI bands

Generated configs, two per staged MIRI band. The standard one,
`a2744_<band>.json`, is fitted the MINERVA way: the F444W mosaic on the 40 mas
NIRCam grid as the template image, the release segmentation map and SUPER
catalog, and one 80 mas MIRI band as the image to fit. The other,
`a2744_<band>_bcgfit.json`, comes first and takes the bCGs out of that MIRI
band (next section but one).

Every fit, PSF and repair setting is read from `../minerva/uds_f770w.json` when
the configs are generated, so the two surveys are run identically unless a
config here is edited by hand. The generator owns only the inputs, the run
name, the trial patch, the names of the catalog columns in `fit.phot`, and the
drizzle parameters of the MIRI mosaics (`psf.pixfrac_lo`, `psf.driz_kernel_lo`),
which the staged headers do not carry. `pixfrac_lo` is 0.75, the value of every
catalog so far; the delivered mosaics say 1.0 (`MIRI_DRIZZLE` in the generator).

| | |
|---|---|
| `run_bcgsub.sh` | bCG subtraction of the MIRI bands, on this machine; writes the configs |
| `release_ozstar.sh` | everything to OzStar and the fits submitted: trial patch or full field |
| `fetch_public_ozstar.py` | the inputs that are public on the web, fetched by the cluster itself |
| `oz.sh` | `../ozstar/submit.py` for this tree: `status`, `logs`, `fetch` |
| `residual_rgb.py` | full-field RGB of three bands' residuals, and of the data with the same scaling |
| `publish_drive.sh` | copies the run, the catalog and the EAZY runs into the team's Drive folder |

## Catalog columns

`fit.phot` names five columns of the staged v5.4.1 SUPER catalog. `use_aper` is
the color aperture. `tot_cor_cen` (`phot.totcor_col`) is the catalog's
aperture-to-total for a centered aperture, added at staging from the catalog's
`tot_cor` because v5.4.1 measured its apertures one pixel off the sources; it
is what the run uses (name `tot_cor` there once the catalog is remade). The
other three, `faper_f277w+f356w+f444w`, `fauto_filled` and
`kron_radius_circ_filled`, only serve a comparison in the log of the
correction rebuilt from them. The last two are added at staging. The catalog leaves `kron_radius_circ` empty
for the 39% of its sources it corrects as point sources (`use_circle = 1`), and
with the catalog's own columns their `totcor_cat`, `ap_flux_cat` and
`ap_flux_est3` stay unset. The filled columns give those sources the catalog's
convention (Kron flux = aperture flux, Kron radius = aperture radius) and equal
`fauto_f277w+f356w+f444w` and `kron_radius_circ` for the rest. In the F770W
core patch `ap_flux_est3` is then set for 1951 of 1958 sources, against 894.

## Inputs

Staged by `UNCOVER/sci/miri/data/stage/stage_uncover.py` (see its README) into
`UNCOVER/sci/miri/data/A2744/`:

| | Version | File |
|---|---|---|
| Template image | grizli v7.2, bCG-subtracted | `n7.2/uncover_v7.2_abell2744clu_f444w_bcgs_sci_f444w-matched_row1.fits` |
| Its weight | | `n7.2/uncover_v7.2_abell2744clu_f444w_bcgs_wht_f444w-matched_row1.fits` |
| Its frame table | DJA | `n7.2/abell2744clu-grizli-v7.2-f444w-clear_wcs.csv` |
| Segmentation map | v5.4.1, LW detection | `v5.4.1/UNCOVER_v5.4.1_LW_SEGMAP_row1.fits` |
| Catalog | v5.4.1, LW SUPER | `v5.4.1/UNCOVER_v5.4.1_LW_SUPER_CATALOG_row1.fits` |
| MIRI band | UNCOVERed v0.2, bCGs subtracted here | `m0.2/abell2744clu-uncovered-v0.2-80mas-<band>_bcgsub_drz_sci.fits`, `..._err.fits` (ERR, read as 1/ERR², `"wht_lo_kind": "rms"`), `..._wcs.csv` |
| bCG models, for the bCG fit | UNCOVER v7.2 | `n7.2/uncover_v7.2_abell2744clu_f444w_bcgs_models{,_seg,_cat}_row1.fits`, `m0.2/..._bcgfit_ivar.fits` |

The MIRI mosaics are delivered in the STScI resample layout and are split into
grizli-style files at staging. Their frame tables come from
`mophongo.utils.reconstruct_wcs_from_hdrtab`.

The pipeline needs the MIRI mosaic to be the F444W grid binned by two from the
same corner, and reads no WCS offset between them. The v0.2 mosaics are on
another grid, one 40 mas row out of step, so the staging crops one row off the
F444W image, weight and segmentation map (`_row1`, catalog `y` minus 1) and
copies each MIRI mosaic into the matching 80 mas array. No pixel is resampled.
A pair that is not nested is now refused when the data are loaded.

## bCGs

The template image has the models of 121 cluster galaxies subtracted, and the
catalog and segmentation map were made on it. The MIRI mosaics still hold those
galaxies. They are subtracted from MIRI the way they were from F444W, with this
pipeline doing the scaling: `a2744_<band>_bcgfit.json` fits the F444W models to
the MIRI mosaic, one amplitude per galaxy, and the staging step `bcgsub` turns
the residual of that run into the `_bcgsub` mosaic the standard run fits.

The bCG-fit config is the standard one with four changes: the model image as
`sci_hi`, with a label map and catalog that split it into one piece per galaxy;
a weight map that is zero wherever the model is zero; `fit.extend_mode: "none"`,
because the pieces tile the model and PSF wings would add flux across the cuts;
and no star repair. Its patch is the bounding box of the models. The staging
README has the reasoning and the checks.

## Generating and running

```
./run_bcgsub.sh                    # every staged band: configs, bCG fit, subtraction
./run_bcgsub.sh f770w f1000w       # these bands
python -m mophongo.pipeline a2744_f770w.json               # the standard run, here
python -m mophongo.pipeline a2744_f770w.json psfs kernels  # selected steps
```

`run_bcgsub.sh` does, per band, what these do by hand:

```
(cd .. && python make_uncover_configs.py --center 3.58641 -30.39428)
STAGE=~/Astro/PROJECTS/UNCOVER/sci/miri/data/stage/stage_uncover.py
python $STAGE bcgs --bands f770w                           # weight map of the bCG fit
python -m mophongo.pipeline a2744_f770w_bcgfit.json        # fit the bCG models
python $STAGE bcgsub --config a2744_f770w_bcgfit.json      # subtract them
```

Outputs go to `a2744_<band>/` and `a2744_<band>_bcgfit/` next to the configs.
The bCG fit of a band is done once; the standard run can be repeated on its
result. Both runs share the band's PSF and kernel maps if those of one are
linked into the output directory of the other under its run name.

Configs ship with a 0.5 arcmin trial patch. `run_bcgsub.sh` puts it on the
cluster core in every band (`--center`); without `--center` the generator takes
the deepest covered position of each band's weight map. `--radius 0` writes
full-field configs.

The first run of a band builds its ePSF grids (`psf.autobuild`): 14 epochs of
F444W on two detectors, the same again for the 30 arcsec halo grids of the
saturation repair, and the band's own MIRI epochs (13 for F770W). At about
45 s a grid that is the better part of an hour, once.

## Trial results, F770W

Two 0.5 arcmin patches, PSF grids at FOV8. "As delivered" is the run of
2026-11-25 on the MIRI mosaic with its bCGs (mophongo `c9f47d5`; fit table,
scene catalog and log kept in `a2744_f770w/asdelivered/`). "bCGs subtracted" is
the run of 2026-12-02 (mophongo `7774760`), both with the nested-grid check
(then local, since `a759fe4`). Colors are for `use_phot` sources.

| | core, as delivered | core, bCGs subtracted | off-core (3.1 arcmin SE) |
|---|---|---|---|
| center | 3.58641, -30.39428 | same | 3.61649, -30.43959 |
| sources, S/N > 5 | 1958, 707 | 1958, 191 | 1046, 96 |
| scenes converged | 6 of 9 | 5 of 6 | 5 of 5 |
| chi2 per degree of freedom | 3.3 to 37, median 14.6 | 0.3 to 8.1, median 2.4 | 0.1 to 1.5 (one 3-template scene: 33) |
| 5 sigma depth, median | 27.3 AB | 27.2 AB | 26.6 AB |
| [F444W] - [F770W], S/N > 20 | -0.40 | -0.77 | -0.53 |
| [F444W] - [F770W], S/N > 5 | +1.32 | -0.48 | -0.33 |
| wall time, PSF maps in place | 6.5 min | 1.0 min | 1.4 min |

The bCG fit behind the middle column: 121 galaxies in 28 scenes, all converged,
2.1 min and 12 GB. Their F770W to F444W flux ratio has a median of 0.42, that
is [F444W] - [F770W] = -0.94, so the bluer bright sources of the core after the
subtraction are what cluster members should look like.

The off-core patch lies outside the bCG models, and its fluxes are unchanged by
the subtraction (ratio 1.00). In the core the number of sources above S/N 5
drops from 707 to 191: as delivered, bCG light went to whatever template lay
over it. The first runs took longer because they built the PSF grids (41 min
once).

One core scene still fails after the subtraction: 113 faint sources with 3
astrometric anchors, a fitted shift of 3.2 pixels in both axes, flagged
(`flag_astrom`). With the bCGs gone the core has few bright anchors left. The
bCG fit measures the shift field there with 121 bright galaxies; the pipeline
has no setting yet that takes a shift field from another run.

The off-core scenes report a shift of -1.0 pixel in y that is not on the sky:
the F770W and F444W centroids of compact sources agree to 2 mas there, and the
shift matches the 38 mas difference between the centroids of the two model PSF
stamps of that region.

The off-core config is a variant written with
`make_uncover_configs.py --center 3.61649 -30.43959 --suffix _offcore`.

## Full-field runs, all nine bands (OzStar `run1`, 2026-12-02)

mophongo `7774760`, every band on its bCG-subtracted mosaic, catalog v5.4.1
with the filled Kron columns, MINERVA settings. Outputs are in
`/fred/oz030/<user>/mophongo_uncover/run1/a2744/a2744_<band>/` (85 GB in all);
the fit tables, scene catalogs and logs were fetched to
`scratch/ozstar/out/a2744_<band>/` with `./oz.sh fetch`. The table is
`run1_summary.md`, written by `summarize_runs.py`.

| run | sources | S/N > 5 | 5 sigma (AB) | [F444W] - band, S/N > 5 (n) | S/N > 20 (n) | scenes | scenes flagged | sources in flagged scenes | chi2/dof median | est3 set | wall (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a2744_f560w | 46126 | 4933 | 26.20 | -0.15 (4353) | -0.24 (1767) | 235 | 14 | 1.8% | 0.18 | 99.9% | 24 |
| a2744_f770w | 45587 | 4001 | 26.07 | -0.36 (3484) | -0.41 (1456) | 224 | 15 | 2.7% | 0.18 | 99.9% | 23 |
| a2744_f1000w | 44830 | 2728 | 25.08 | -0.23 (2367) | -0.33 (926) | 211 | 24 | 5.7% | 0.14 | 99.9% | 22 |
| a2744_f1130w | 38103 | 1309 | 24.54 | -0.16 (1136) | +0.08 (490) | 173 | 20 | 6.5% | 0.09 | 99.9% | 17 |
| a2744_f1280w | 40604 | 1304 | 24.39 | -0.04 (1144) | +0.30 (543) | 183 | 23 | 8.9% | 0.09 | 99.9% | 21 |
| a2744_f1500w | 39932 | 1293 | 24.02 | +0.59 (1129) | +0.97 (523) | 180 | 26 | 11.8% | 0.08 | 99.9% | 20 |
| a2744_f1800w | 41418 | 1073 | 23.23 | +1.09 (951) | +1.50 (424) | 181 | 29 | 10.6% | 0.10 | 99.9% | 21 |
| a2744_f2100w | 8877 | 147 | 21.90 | +1.61 (119) | +1.87 (45) | 36 | 10 | 24.6% | 0.08 | 99.9% | 7 |
| a2744_f2550w | 5399 | 47 | 20.67 | +2.23 (41) | +2.18 (18) | 21 | 10 | 40.9% | 0.09 | 99.9% | 5 |

Colors are medians for `use_phot` sources against the catalog's F444W flux;
the depth is the median 5 sigma total-flux error over all fitted sources, so it
is set by the shallow outer field (the F770W core patch reaches 27.2). One job
per band took 5 to 24 minutes on 32 cores and peaked at 13 GB, against a
request of 96 GB.

What to know before using them:

- **Astrometry flags.** A scene whose shift fit did not converge, or that has
  no source bright enough to anchor it, is flagged, and the share of sources in
  such scenes grows with wavelength: 2 to 3% in F560W and F770W, 6 to 12% from
  F1000W to F1800W, 25% in F2100W and 41% in F2550W. `flag_astrom_1` in the
  fit table marks them. The same thing in a 0.5 arcmin trial patch looks far
  worse (F1000W core: 61% flagged) because the patch cuts the scenes off from
  their neighbours; in the full field that core has no flagged scene.
- **F2550W** has a frame table without SIP terms (staging README).
- **F1130W and F2550W** have no default PSF broadening.
- **Trials before the release.** The F770W core patch on OzStar reproduced the
  local run: the same 1958 sources, flux ratio 1.00 (16 to 84%: 1.00 to 1.00),
  the same scenes, chi-square and colors, although the cluster built its PSF
  grids at another field of view (FOV6 and FOV11 against FOV8 here) and with
  stpsf 2.2.0 against 2.1.0.

## Photometry pass 2, catalog and EAZY (2026-12-03)

The aperture photometry of `run1` was redone on OzStar without a refit, after
the fixes to est3 (mophongo `31c8f47`, `f98ccb9`; `docs/TOTAL_CORRECTIONS.md`):

```bash
# configs name totcor_col = tot_cor_cen; the staged catalog went up with upload_local.py --replace
cd ../ozstar
python ozify.py ../uncovered/a2744_f770w.json ... --r-trial 0
python submit.py push a2744_f770w ...
python submit.py run a2744_f560w ... a2744_f2550w --step phot --time 01:00:00
```

Nine jobs (22198808 to 22198816), 2 to 5 minutes each. Fit tables are version
2; the fit's own are `*_fit_table.v1.fits`. Against version 1, `ap_flux_est3_1`
is 9 to 13% higher for sources measured at their catalog aperture and a factor
0.4 to 0.7 for sources on the 0.32" aperture.

What was made from it, outside this repository:

| what | where |
|---|---|
| MIRI-added catalog `UNCOVER_v5.4.1_LW_SUPER_CATALOG_mMIRI.fits` | `UNCOVER/sci/miri/catalogs/v1/` (`make_miri_catalog.py`, README) |
| EAZY `sfhz_blue_agn` on it, with diagnostics | `UNCOVER/sci/miri/eazy/v1`, `v2` (`run_eazy.py`, `diagnostics.py`, README) |
| full-field RGB of the residuals | `scratch/ozstar/out/rgb/` (`residual_rgb.py`) |
| everything, for the team | Drive `UNCOVER/Data/UNCOVERed_MIRI/mophongo` (`publish_drive.sh light|heavy|inputs`) |
| the catalog in the release | Drive `PhotCatalog_Releases/v5.4.1/catalogs/` and `README_mMIRI.txt` |

## OzStar

```
export OZSTAR_USER=<cluster username>
./release_ozstar.sh --dry-run                      # the plan
./release_ozstar.sh --trial --bands f770w f1000w   # trial patch, a2744_<band>_trial
./release_ozstar.sh                                # every band, full field
./oz.sh status                                     # the queue
./oz.sh logs a2744_f770w_trial                     # a run's log
./oz.sh fetch a2744_f770w_trial                    # its small outputs
```

This is `../ozstar/release.sh` with two steps in front. MINERVA's inputs reach
`/fred` from CANFAR through a datamover job; these are staged on this machine,
whose uplink is slow (0.4 MB/s when this was set up).

1. `fetch_public_ozstar.py` has the cluster fetch what is public on the web:
   the F444W bCG-subtracted image (a public UNCOVER DR3 file on Google Drive),
   the F444W weight and the frame table (DJA, S3). The staged files differ
   from the public ones by a crop and their header, so the script sends each
   staged header and MD5, and the cluster installs its rebuilt file only when
   the MD5 matches. Both images came out identical: 2.8 GB in under 2 minutes
   that would have taken two hours from here.
2. `../ozstar/upload_local.py` sends the rest, which is on no public server:
   the segmentation map and catalog (private Drive, v5.4.1) and per band the
   bCG-subtracted MIRI image, its ERR map and frame table (about 140 MB
   compressed). It writes the staging manifests that let `ozify.py` rewrite
   the configs without reading CANFAR.

From there the campaign is `../ozstar/campaign.py --config-dir .`: environment,
PSF grids on the login node, one repair job, the band fits behind it.
`../ozstar/README.md` is the reference for all of it. The script refuses a
band whose config does not name a bCG-subtracted mosaic.

The MIRI v0.2 mosaics themselves could go from Drive to the cluster directly
only with Google credentials there (the folders refuse an unauthenticated
download, and the cluster has no Drive client).

**Environment.** `setup_env.sh` installs mophongo's dependencies unpinned, and
a venv built on 2026-12-02 took stpsf 2.3.1, which refuses the stpsf reference
data on `/fred` (2.1.0) that the MINERVA runs read with stpsf 2.2.0: no PSF
grid could be built. `$OZSTAR_BASE/bin/constraints.txt` now pins this tree to
the package versions of MINERVA `run3` (`pip freeze` of its venv), and
`setup_env.sh` applies a constraints file found there.

The bCG fits are not part of the campaign. They run here, once per band, before
the release (2 min and 12 GB for F770W), and the `_bcgsub` mosaics go to
`/fred` with the other inputs because the standard configs name them. The
script picks up `a2744_f*w.json` only, which leaves the `_bcgfit` configs out.

The tree is `/fred/<project>/<user>/mophongo_uncover`, separate from MINERVA's,
with its own `data/`, `PSF/` and run numbers starting at `run1`.

Before a launch, commit and push what the fits need: the cluster runs
`origin/main`. In this directory git tracks the configs, scripts and notes
(`*.json`, `*.py`, `*.sh`, `*.md`); logs and run output are ignored.

## Caveats

- **bCGs and ICL.** The bCG subtraction removes what the F444W models
  describe, scaled per galaxy. A galaxy whose MIRI light is distributed
  differently from its F444W light (dust, an active nucleus) leaves a residual,
  and the catalog entries that sit on the 121 galaxy centers measure residuals,
  as they do in every UNCOVER band. Intracluster light outside the models is
  left to the background filter (`bg_filter_sigma`, 64 pixels of the 40 mas
  grid). Neither the subtraction's uncertainty nor the Poisson noise of the bCG
  light is in the flux errors.
- **Weights.** Since 2026-12-05 the standard configs weight MIRI with the ERR
  map, read as 1/ERR² (`_err.fits`, `"wht_lo_kind": "rms"`); `get_bg_and_ivar`
  still calibrates its scale on the pixels. The bCG fits use the same 1/ERR²,
  zeroed outside the models (`_bcgfit_ivar.fits`, kind `ivar`). run1 and run2
  (MIRI catalogs v0.1 and v0.2) were fitted with the WHT extension, 1/VAR_RNOISE,
  read noise only, as were the bCG fits behind the current `_bcgsub` mosaics.
  Its ratio to 1/ERR² changes with each program's readout, and one scale could
  not follow it: the v0.2 F770W errors are about 10% too large over most of the
  field and 1.25-1.75x too small in program 4530's footprint
  (`UNCOVER/sci/miri/noise_calib/v2`). The next run refits with the ERR maps.
- **F1130W and F2550W** have no default PSF broadening, so
  `psf.blur_fwhm: "default"` applies none in those two bands.
- **Frame tables.** 16 of the 105 F770W exposures (program 7078) are not yet
  public, and carry the SIP distortion terms of a public exposure of the same
  detector and filter. Their footprints agree with the pipeline's own to 1 mas.
- `psf.size` is 4.0 arcsec in every band, inherited from MINERVA along with its
  caveat about the reddest bands.
