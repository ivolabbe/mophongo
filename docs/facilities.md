# Beyond JWST: other facilities

mophongo fits a low-resolution image with templates cut from a sharper one.
Nothing in the solve is specific to JWST: the JWST parts are the inputs, the
STDPSF ePSF grids drizzled through grizli exposure tables. With
`psf.file_hi` / `psf.file_lo` ({doc}`pipeline`, "PSFs from image files") a
config run needs only

1. a hi-res science mosaic, its weight, a segmentation map and a catalog
   (`id` = segmentation label, `x`, `y` on the hi-res grid, `ra`, `dec`);
2. a lo-res science mosaic and its rms (or inverse variance) on the hi-res
   grid binned k-fold **from the same origin** (`_check_nested_grids`
   refuses anything else);
3. one PSF stamp per band (`PIXSCALE` card), the lo-res one sampled at the
   hi-res scale or finer and *without* the lo-res pixel.

Units: the fitted fluxes are in the lo-res image's units per pixel summed,
so convert the lo-res image to flux per pixel (nJy) before fitting.

## Worked case: Spitzer and unWISE on Roman WFI (Abell 3128, 2026-12)

Odyssey's `pipelines/roman` (stage 10, `mophongo_inputs.py`,
`mophongo_tiles.py`) runs IRAC 1-4 and unWISE W1/W2 on the Roman detection
mosaic:

- reference: Roman L3 skycells pasted into one frame and binned 2x (0.11"),
  inverse variance of the block mean, global segmentation relabeled to the
  merged catalog;
- lo-res grid: the reference binned 6x (0.66"); IRAC SEIP mosaics (0.6",
  MJy/sr) and unWISE coadds (2.75", Vega DN) resampled onto it (bilinear in
  surface brightness, times the pixel area), the rms scaled to the lo-res
  pixel area and then by the measured noise of box sums in source-free sky
  (correlated noise from the resampling);
- lo-res PSF: forward-modeled from Gaia stars as a fine PSF whose k x k
  block sums match the stars (`odyssey.roman.lowres.fit_block_psf`), at 3x (IRAC) or 2x
  (WISE) the lo-res sampling; mophongo resamples it onto the 0.11" grid;
- the field (48' x 66') as trial patches: square ownership cells of 6', each
  fitted as a trial circle reaching 30" past the cell corners, merged by
  ownership.

## Other pairings that fit the same mould

| hi-res templates | lo-res bands | notes |
|---|---|---|
| Roman WFI F158/F213 or detection stack | Spitzer IRAC, unWISE, Euclid NISP, VISTA/VIDEO, Rubin u | the case above; NISP and VISTA have position-dependent PSFs |
| Euclid VIS (0.1") | Euclid NISP Y J H, IRAC, unWISE | MER tiles put NISP on the VIS 0.1" grid, so k = 1 works as delivered; binning NISP 3x from the tile origin (0.3", its native scale) cuts memory 9x |
| HST ACS/WFC3 (0.03-0.06") | Spitzer IRAC, ground-based K, WFC3/IR | the classic TFIT / T-PHOT use |
| HSC or Legacy Survey (0.17-0.26") | unWISE, IRAC (SWIRE, SERVS), GALEX | ground-based templates: seeing varies per tile, so one PSF per tile |
| JWST NIRCam | Herschel/SCUBA-2/ALMA continuum maps | prior-based deblending of far-IR maps: point-source templates (segments of a few pixels), a 3-20" PSF, fit only sources above a prior flux cut |

## What would make this easier

- **PSFs that vary with position** from files: a list of (footprint polygon,
  file) pairs written as a multi-region `PSFRegionMap`. The kernel and fit
  code already handle several regions; only the builder is missing
  (`TODO.md`).
- **Block-sum PSF fitting in mophongo**: the forward model in
  `odyssey.roman.lowres.fit_block_psf` (sparse least squares for a fine PSF
  whose k x k block sums match stars, with re-centering, pixel and star
  clipping, neighbor masks from the reference segmentation) belongs next to
  `PSF.optimize_matching_kernel_regularization`: it gives the lo-res PSF
  integrated over the finer pixels, which is what the fit needs, for any
  facility.
- **A nesting helper**: `mophongo nest <lo.fits> --ref <hi.fits> --k 6`
  that resamples a mosaic and its rms onto the hi-res grid binned k-fold,
  with the unit conversion (MJy/sr, AB zeropoint, Vega DN) and the
  correlated-noise scaling. Every non-JWST run starts with this step.
- **Proper motions and epochs**: stars move between a 2008 IRAC epoch and a
  2026 Roman epoch (0.1-0.3" for G 16-19 stars). The scene astrometry
  (`fit_astrometry_niter`) absorbs a constant offset per scene; stars that
  enter as templates still sit at the reference epoch. A per-source shift
  for Gaia stars (positions propagated to the lo-res epoch) would remove the
  star residuals.
- **Saturation repair** without STDPSF halos: the repair needs only a halo
  model per band, which an image-file PSF with extended wings could give.
