# The pipeline

{class}`mophongo.pipeline.Pipeline` orchestrates a full template-fitting
photometry run: it extracts per-source templates from a high-resolution
detection image, PSF-matches them to each low-resolution band, solves for the
template amplitudes scene by scene, and writes a flux catalog with residual
images. The module-level {func}`mophongo.pipeline.run` function is a
backward-compatible wrapper around the class.

There are two ways to drive it:

- **In memory**: construct a `Pipeline` from arrays you have already loaded
  (images, segmentation map, catalog, PSFs, kernels) and call
  {meth}`~mophongo.pipeline.Pipeline.run`.
- **Config-driven**: describe one hi-res + one lo-res band pair in a JSON file
  ({class}`~mophongo.pipeline.RunConfig`), then
  `Pipeline.from_config("run.json").run_all()`, or run individual steps. The
  same flow is available from the command line:

```
python -m mophongo.pipeline run.json [steps]
```

where `steps` is any of `psfs`, `kernels`, `load`, `loadfit`, `info`, `fit`,
`outputs`, `phot`, `all` (default `all`).

`phot` redoes the aperture photometry of a finished run without refitting; see
*Redoing the photometry without refitting* below.

## Processing flow

`Pipeline.run()` executes the following stages. Image index 0 is always the
high-resolution reference (detection) image; indices 1 and up are the bands to
fit.

1. **Catalog skeleton.** The output table starts from the input catalog's
   `id`, `x`, `y` columns, plus deblending provenance
   (`is_deblended`, `deblend_parent_label`, `deblend_nchildren`) and any
   `FLAG_SATURATED_*` columns when present. Flux columns are appended per
   fitted band.

2. **Template extraction.** {class}`mophongo.templates.Templates` cuts one
   template per source from `images[0]` using the segmentation map: pixels
   inside a source's segment (optionally dilated by
   `FitConfig.template_dilate_segmap`) form its template. Sources flagged as
   stars (`flag_star` catalog column) or saturated are marked on their
   templates; saturated sources are later isolated into their own scenes. A
   prebuilt `Templates` collection can be passed instead via the `templates`
   argument, in which case extraction and the build scheme are skipped. See
   {doc}`templates`.

3. **Template build scheme** (`FitConfig.extend_mode`, default
   `"psf_wings"`). Segment-truncated templates miss PSF-wing flux, which
   biases total fluxes low, most severely for faint sources. One selector
   chooses among the schemes, so they can be compared on identical inputs:

   - `"psf_wings"` (the default; `"default"` is an accepted spelling for it):
     {func}`mophongo.template_schemes.composite_psf_wings` builds the
     template during extraction. The halo is the detection PSF scaled by its
     least-squares fit to the segment data; the in-segment data are blended
     towards that scaled PSF as the segment signal-to-noise falls below
     `FitConfig.psf_wings_snrlo`, reaching a pure PSF profile at zero
     signal-to-noise. The composite is normalized over the whole stamp
     *before* pixels owned by a neighbouring segment are zeroed
     (`FitConfig.extend_wings_background_only`), so the template of a blended
     source sums to less than one. The wing light it drops is counted in the
     fitted flux of both sources: {doc}`templates`, *Normalization order*,
     gives the size of this bias. `FitConfig.psf_wings_norm_after_zeroing`
     normalizes after the zeroing instead and counts that light once.
   - `"none"`: segment-masked detection data only, left truncated at the
     segment boundary.
   - `"psf_convolution"` (deprecated alias `"psf"`): `"none"` followed by
     {meth}`mophongo.templates.Templates.extend_with_psf`, which fills the
     zero-valued pixels with the template convolved with the detection PSF,
     not the least-squares scaled-PSF wings of `"psf_wings"`.
   - `"psf_model"`: `"none"` followed by
     {meth}`mophongo.templates.Templates.extend_with_psf_model`, replacing
     the template by the PSF model.
   - `"wren"` and `"classic"`: ports of the wren fork's composite and of the
     IDL `subphot.pro` build, kept for one-to-one comparison against
     `"psf_wings"`. See {doc}`templates`.

   `"psf_wings"`, `"wren"` and `"classic"` build their composite inside
   `extract_templates`; `"psf_convolution"` and `"psf_model"` reshape the
   cutout afterwards. Every scheme except `"none"` needs the detection-band PSF in
   `psfs[0]` (an array or a {class}`mophongo.psf_map.PSFRegionMap`), and no
   other index is substituted for it: a lower-resolution PSF would give wrong
   wings and wrong extension radii without failing. The schemes that grade
   data against a PSF model by signal-to-noise (`"psf_wings"`, `"wren"`,
   `"classic"`) additionally read the detection-band inverse variance from
   `weights[0]`; without one they fall back to a single scalar noise estimate
   for the whole detection image, which `FitConfig.psf_wings_rms`,
   `classic_rms` and `wren_bg_rms` can set explicitly. Building a template is
   a shape operation: PSF stamps are normalized to unit sum internally and
   the native finite-support sum is kept only as throughput metadata (see
   below).

   The constructor argument `extend_mode` names a scheme when given, and
   then overrides the config field (`extend_templates` is its deprecated
   alias and logs a warning). Left at `None` (its default) the scheme is
   whatever `FitConfig.extend_mode` says, which is how both entry points end
   up at `"psf_wings"` unless told otherwise. The resolved scheme is stored
   as `Pipeline.extend_mode`.

4. **Per-band loop.** For each fitted image `i >= 1`:

   - **Convolution.** Templates are convolved with the matching kernel
     `kernels[i]` (a static array or a `PSFRegionMap` for spatially varying
     kernels) to match the band's PSF.
   - **Multi-resolution binning.** The integer bin factor between the
     reference and band grids is derived from the two WCS objects
     ({func}`mophongo.utils.bin_factor_from_wcs`). With the default
     `multi_resolution_method="upsample"`, the band's science image is
     block-replicated onto the reference grid with flux conservation, and its
     inverse-variance map is copied to the subpixels and multiplied by
     `factor**2` (this preserves the native chi-square; flux-conserving
     replication must not be used for weights). Convolved templates are then
     projected onto the block-replicated grid. With `"downsample"`, templates
     and kernels are instead downsampled to the band's native grid.
   - **Scene generation.** Templates are grouped into scenes of coupled
     sources ({func}`mophongo.scene.generate_scenes`), controlled by
     `FitConfig.scene_coupling_thresh`, `scene_max_size`,
     `scene_minimum_anchors`, and `scene_max_merge_radius`. See {doc}`fitting`.
   - **Fitting.** Each scene is solved for template amplitudes, iterating up
     to `FitConfig.fit_astrometry_niter` passes with per-template astrometric
     shifts applied between passes, damped by `FitConfig.astrom_damping` and
     stopping early once the largest applied shift increment falls below
     `FitConfig.astrom_shift_tol` (fit-grid pixels).
   - **Residual and model.** The summed scene models are subtracted from the
     band image to form the residual; the model image is kept as well.
   - **Flux columns.** Fitted amplitudes, uncertainties, predicted errors,
     the filter throughput, throughput-corrected totals, and the scene each
     source was fitted in are written into the catalog (see {doc}`outputs`).
     Aperture photometry on model+residual follows, using the configured
     aperture or its FWHM-based default.

5. **Return.** `Pipeline.run()` returns `(table, residuals)`; the module-level
   {func}`mophongo.pipeline.run` returns `(table, residuals, pipeline)`. The
   fitted state stays on the instance: `table`, `residuals`, `model_images`,
   `all_templates`, `all_scenes`, `tmpls` (hi-res templates),
   `templates_extracted`, and `templates_extended`.

### Conventions

- **Weights are inverse variance.** `1/sqrt(wht)` is the per-pixel RMS.
- **PSF shape vs throughput.** Fitting uses unit-sum PSF shapes; the finite
  stamp sum is filter-level throughput metadata. `flux_<i>` holds the raw
  fitted template amplitude; `flux_<i>_total` divides by the encircled energy
  of the low-resolution PSF stamp at each source position (per-source
  `ee_psf_lo` where available, else the filter-mean stamp sum). Native PSF
  stamps are never silently renormalized in a way that loses the throughput.
- **Coordinates.** Catalog `x`, `y` are 0-indexed pixels on the
  high-resolution grid (numpy convention). External catalogs written with
  the 1-based FITS convention must be shifted by one pixel on input;
  templates carry both original-image and cutout coordinate systems.

```{figure} images/flux_scale_flow.png
:width: 100%
:alt: Flow diagram of the flux scale through the pipeline, from PSF grid to fit

The flux-scale path through a run. The native stamp sum measured after
drizzling is stored untouched, while everything that enters the fit (PSF
copies, matching kernels, templates, convolved cutouts) is normalized to
unit sum; the stored encircled energy is applied once at the end, converting
the fitted amplitude into a total flux.
```

```{figure} images/stamp_encircled_energy.png
:width: 100%
:alt: Cumulative PSF flux versus radius from the stamp centre

Cumulative flux of a PSF stamp against radius from the stamp centre. The
curve flattens well inside the stamp, and the full stamp sum (dashed) sits
slightly above the encircled energy at the largest enclosed circle (dotted)
because the stamp corners hold flux outside that radius. This finite stamp
sum is the throughput that `flux_<i>_total` divides out.
```

## `pipeline.run()` and the `Pipeline` constructor

{func}`mophongo.pipeline.run` and `Pipeline.__init__` take the same
arguments; the wrapper constructs a `Pipeline`, calls its
{meth}`~mophongo.pipeline.Pipeline.run` method, and additionally returns the
pipeline instance.

```python
import mophongo

table, residuals, pipe = mophongo.pipeline.run(
    [hires, lowres],          # images: index 0 = detection, 1.. = fitted bands
    segmap,                   # segmentation map on the hi-res grid
    catalog=cat,              # astropy Table with id, x, y
    psfs=[psf_hi, psf_lo],    # per-image PSFs (arrays or PSFRegionMaps)
    weights=[ivar_hi, ivar_lo],  # inverse-variance maps
    kernels=[None, kernel],   # matching kernels for images[1:]
    wcs=[wcs_hi, wcs_lo],
    config=mophongo.fit.FitConfig(extend_mode="psf_wings"),
)
```

All arguments after `images` and `segmap` are keyword-only:

- `images` (*Sequence[np.ndarray]*, required): image list; `images[0]` is
  the high-resolution reference, `images[1:]` are fitted.
- `segmap` (*np.ndarray*, required): segmentation map on the reference grid;
  pixel labels are catalog ids.
- `catalog` (*astropy.table.Table | None*, default `None`): source catalog
  with at least `id`, `x`, `y` (reference-grid pixels). Required in practice:
  catalog generation from the segmentation map is not implemented as of this
  writing.
- `psfs` (*Sequence[np.ndarray | PSFRegionMap] | None*, default `None`): one
  PSF per image; `psfs[0]` is the high-resolution PSF the template build
  scheme uses. Every scheme but `"none"` requires it, so with the default
  `extend_mode` an array-level run without `psfs[0]` raises. Must match
  `len(images)` when given.
- `weights` (*Sequence[np.ndarray] | None*, default `None`): inverse-variance
  maps, one per image (`None` entries allowed). Must match `len(images)`.
- `wht_images` (*Sequence[np.ndarray] | None*, default `None`): alias for
  `weights`, used only when `weights` is not given.
- `kernels` (*Sequence[np.ndarray | PSFRegionMap] | None*, default `None`):
  PSF-matching kernels per image (`kernels[0]` unused). A
  {class}`~mophongo.psf_map.PSFRegionMap` gives spatially varying kernels.
- `psf_throughputs` (*Sequence[float] | None*, default `None`): explicit
  filter-level finite-support PSF sums, one per image, used for
  `flux_<i>_total` when callers pass unit-sum PSF shapes in `psfs`. Must
  match `len(images)` when given. When `None`, the throughput is measured as
  the mean stamp sum of `psfs[i]`.
- `wcs` (*Sequence[astropy.wcs.WCS] | None*, default `None`): one WCS per
  image; needed for multi-resolution bin factors, PSF-map lookups by sky
  position, and arcsec apertures.
- `window` (default `None`): accepted and stored, but not used anywhere in
  the pipeline as of this writing.
- `extend_mode` (*str | None*, default `None`): constructor override for
  the template build scheme. When given it names a scheme (`"none"`,
  `"psf_wings"`, `"psf_convolution"`, `"psf_model"`, `"wren"`, `"classic"`,
  or the aliases `"default"` for `"psf_wings"` and `"psf"` for
  `"psf_convolution"`; anything else raises) and overrides the config field.
  `None` leaves the choice to `FitConfig.extend_mode`, whose own default is
  `"psf_wings"`, so `None` does *not* mean "no extension", which is
  `"none"`. `extend_templates` is a deprecated alias for this argument and
  logs a warning. The resolved scheme is stored as `Pipeline.extend_mode`.
- `templates` (*Templates | Sequence[Template] | None*, default `None`):
  prebuilt templates; skips extraction and the build scheme when given.
- `config` (*FitConfig | None*, default `None`): fitting configuration; a
  default {class}`mophongo.fit.FitConfig` is created when `None`.

{meth}`Pipeline.run <mophongo.pipeline.Pipeline.run>` itself takes one
optional argument:

- `config` (*FitConfig | None*, default `None`): when given, replaces the
  stored configuration (it stays on the instance for later calls).

## `RunConfig`: config-driven runs

{class}`mophongo.pipeline.RunConfig` holds the inputs for one filter fit (one
hi-res + one lo-res band). It loads from JSON with
{meth}`~mophongo.pipeline.RunConfig.from_json` (lines starting with `#` are
stripped, so the file can carry comments); unknown keys raise an error.
Configs written before the scheme merge that carry the removed
`extend_templates` key fail to load for that reason: move the value into
the `fit` dict as `"fit": {"extend_mode": "psf_wings"}`.
{meth}`Pipeline.from_config <mophongo.pipeline.Pipeline.from_config>` accepts
a config JSON path, a directory containing exactly one `*.json`, or a
`RunConfig` instance, and defers data loading until
{meth}`~mophongo.pipeline.Pipeline.run` or
{meth}`~mophongo.pipeline.Pipeline.load_data`. `run()` first writes a fully
explicit snapshot of the executed config to `<out_dir>/<name>.json`
({meth}`~mophongo.pipeline.Pipeline.save_config`): every `RunConfig` field
and every used `FitConfig` setting with its resolved value, so the run stays
repeatable when code defaults change later (knobs of the build schemes the
run did not select are omitted). A finished run therefore reopens from its
output directory alone, with `Pipeline.from_config(out_dir)` followed by
{meth}`~mophongo.pipeline.Pipeline.load_outputs` for the catalog-level
products or {meth}`~mophongo.pipeline.Pipeline.load_fit` for the full
post-run state. Relative paths inside a config resolve against the process
working directory, not the config file's location, so reopen from the same
working directory as the original run.

```python
from mophongo.pipeline import Pipeline

pipe = Pipeline.from_config("run.json")
pipe.info()        # inspect inputs without loading pixel data
pipe.run_all()     # build_psfs + build_kernels + run + write_outputs, logged
```

Required fields:

- `name` (*str*): run label; prefixes every output file.
- `out_dir` (*str*): output directory for products and the geojson PSF and
  kernel caches (never inputs).
- `sci_hi` (*str*): high-resolution template (detection) image, FITS.
- `segmap` (*str*): segmentation map on the hi-res grid; labels are catalog
  ids.
- `catalog` (*str*): source catalog, in any format `Table.read` infers from
  the extension (FITS, ECSV, CSV). Needs `id`, `x`, `y` on the hi-res pixel
  grid, plus `ra`, `dec` when `trial` cuts a trial patch. Column names are
  matched literally; see "Running with an external input catalog" in
  {doc}`catalog` for the optional and configuration-named columns.
- `sci_lo` (*str*): low-resolution science mosaic to fit.
- `wht_lo` (*str*): low-resolution noise map: an inverse variance, or a
  1-sigma rms map with `wht_lo_kind = "rms"`.

  `segmap` and `wht_hi` must have the shape of `sci_hi`, `wht_lo` that of
  `sci_lo`: the load stops with the name of the file otherwise, and warns when
  the header of the map places its corners more than half a pixel away.
- `csv_hi`, `csv_lo` (*str*): per-frame WCS csv of the hi-res and lo-res
  mosaics, used by {class}`mophongo.psf.DrizzlePSF` to drizzle position-
  dependent PSFs. See "Per-frame WCS CSVs" below for the file contents and
  how to generate them. Not needed when `psf.file_hi` and `psf.file_lo` give
  the PSFs as image files ("PSFs from image files" below).

Optional fields:

- `wht_lo_kind` (*str*, default `"ivar"`): what the pixels of `wht_lo` are.
  `"ivar"`: an inverse variance, or any map proportional to one. `"rms"`: a
  1-sigma noise map in the science units, read as 1/rms**2 (weight 0 where rms
  is not finite or not positive). For MIRI mosaics use `"rms"` with the
  mosaic's full noise map (ERR of the STScI pipeline, the MINERVA
  `rms_maps/*_drz_rms_extrabkg.fits`), never the WHT extension: jwst resample's
  WHT is 1/VAR_RNOISE, read noise only (header `RESWHT = ivm`), and its ratio to
  the real inverse variance changes with each program's sky-to-read-noise
  ratio. `get_bg_and_ivar` rescales the map by one number, which cannot
  follow that: on such a map the errors were off by up to 4x between programs
  (MINERVA COSMOS F770W; Abell 2744 F770W in program 4530).
- `wht_hi` (*str | None*, default `None`): detection-band weight map, the
  counterpart of `wht_lo` and what turns the detection image into a
  calibrated inverse variance. `None` derives it from `sci_hi` by the
  standard `_sci.fits` -> `_wht.fits` substitution. The path is resolved on
  every run and its absence raises
  ({meth}`~mophongo.pipeline.Pipeline.resolve_wht_hi`), but the pixels are
  read only by the build schemes that weight data against a PSF model by
  signal-to-noise (`"psf_wings"`, `"wren"`, `"classic"`), since a full-field
  high-resolution weight map costs as much memory as the mosaic. The
  detection background is measured alongside it but, unlike the low-resolution
  side, not subtracted.
- `filter_lo` (*str*, default `""`): lo-res filter name (e.g. `"f770w"`),
  used for the default Gaussian-blur lookup and for figure labels. A fallback
  only: the `FILTER` card of `sci_lo` is read first, since the mosaic header
  cannot disagree with the pixels being fitted. Set this for a mosaic whose
  header carries no filter, or to override one that carries the wrong one.
- `psf` (*dict*, default `{}`): the PSF block, loaded into a
  {class}`mophongo.pipeline.PsfConfig` (see below). Like `fit`, it is a
  nested object in the JSON rather than a row of top-level keys.
- `bg_filter_sigma` (*float*, default `64.0`): background filter scale
  passed to {func}`mophongo.catalog.get_bg_and_ivar`, which calibrates the
  weights on the scatter around that background. The background itself is
  subtracted only with `"fit_sky": false`.
- `bg_mask_passes` (*int*, default `0`): how often the source mask of that
  background is made again on the low-resolution image minus the background
  (3 is enough). The one mask of `0` takes the high end of a sky gradient for
  sources and leaves that sky in. Use it for a mosaic with a gradient or
  diffuse light, such as Abell 2744; where the sky is flat it can take a
  little too much (UDS F770W, see {doc}`catalog`).
- `footprint_filter` (*bool*, default `True`): keep only catalog sources
  where `wht_lo > 0`.
- `trial` (*dict | None*, default `None`): trial patch for fast
  iteration: `{"center": [ra, dec], "radius": 1.5}` (degrees, arcmin),
  optionally `"margin"` in arcsec (default 60). `None` or a radius of 0 fits
  the full field. Only the patch plus the margin is read off disk and only
  sources inside `radius` are fitted; the background and noise calibration are
  measured on the patch, so the errors differ from a full-field run. The
  former `r_trial` and `trial_center` keys raise.
- `fit` (*dict*, default `{}`): keyword arguments forwarded to
  {class}`mophongo.fit.FitConfig`. The template build scheme is one of them
  (`fit: {"extend_mode": ...}`); there is no separate config field for it.
- `scene_plots` (*bool*, default `True`): write per-scene diagnostic PNGs
  in {meth}`~mophongo.pipeline.Pipeline.write_outputs`.
- `scene_plots_max` (*int*, default `200`): how many of those PNGs to write:
  half the budget on the worst `chi2_dof`, half on the largest
  `astrom_floor`. `0` or negative writes one per scene, which on a full field
  is ~1600 figures.
- `save_stamps` (*bool*, default `True`): write the per-source stamps file
  `<name>_stamps.h5` (native-size hi/lo templates plus fit metadata; see
  {meth}`~mophongo.pipeline.Pipeline.write_stamps`).
- `fitsmap_url` (*str | None*, default `None`): FITSMap root for the
  `minerva_link` column of the scene catalog ({doc}`outputs`); unset or empty
  drops the column.
- `repair_saturated` (*bool*, default `False`): repair saturated star cores
  in memory at load time and flag the star-dominated segments ({doc}`repair`).
- `repair_kwargs` (*dict*, default `{}`): tuning options forwarded to the
  repair, e.g. `min_buffer_snr`.
- `repair_psf_pattern` (*str*, default `""`): large-FOV STDPSF pattern of
  the repair's halo model; empty derives
  `{prefix}_{det}_{filt}_MJD\d+_FOV30_GRID1_OS4` from `psf.pattern_hi`.
- `repair_reuse` (*bool*, default `True`): reuse a previous repair from
  the cache file when its recorded inputs (paths and modification times of
  `sci_hi`, `wht_hi`, `segmap` and `catalog`, the patterns, `repair_kwargs`,
  the trial patch) and the version of the repair code match; the PSF fit is
  then skipped. A cache without one of these records counts as stale.
- `repair_cache_path` (*str | None*, default `".."`): the repair cache.
  Relative paths resolve against `out_dir`, and a directory gets
  `repair_cache.fits` appended, so the default is
  `<out_dir>/../repair_cache.fits`, shared by every band whose `out_dir` sits
  in the same field directory. `None` keeps a per-run cache in
  `out_dir/repaired/`.

### The `psf` block

{class}`mophongo.pipeline.PsfConfig` holds everything that decides which ePSF
grids a run uses and what the delivered stamps look like. A JSON `"psf"`
object is coerced to it on load; unknown keys raise, and omitted ones keep
their defaults.

```json
"psf": {
  "dir": "data/PSF",
  "pattern_hi": "STDPSF_NRC.._F444W_MJD\\d+_GRID25_OS4",
  "pattern_lo": "STDPSF_MIRI_F770W_MJD\\d+_GRID9_OS4",
  "size": 4.0,
  "date_mode": "all",
  "provenance": "warn",
  "blur_fwhm": "default"
}
```

- `dir` (*str*, default `"data/PSF"`): directory of STDPSF grid files;
  generated grids are cached here too.
- `pattern_hi` (*str*, default `"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4"`):
  STDPSF filename regex of the high-resolution band. Grid files are named
  `{prefix}_{DET}_{FILT}[_MJD{int}][_FOV{int}]_GRID{N}_{OS4|DET}`; a pattern
  without an `_FOV` token matches any field of view (see {doc}`psf`). A JSON
  string writes the backslash twice, as in the example above.
- `pattern_lo` (*str*, default `"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4"`): the
  same for the low-resolution band. The defaults are the MINERVA pair; change
  the filter token for another band.
- `file_hi`, `file_lo` (*str | None*, default `None`): one FITS PSF image per
  band in place of the drizzled STDPSF grids; see "PSFs from image files"
  below.
- `size` (*float | None*, default `4.0`): PSF stamp size in arcsec; `None`
  keeps the full native ePSF stamp.
- `autobuild` (*bool*, default `True`): generate missing PSF grids with
  {class}`mophongo.psf_factory.PSFFactory` (see caching below).
- `ee_anchor` (*str*, default `"crds"`): absolute scale of the PSF stamps,
  whose sums turn fitted amplitudes and aperture fluxes into totals.
  `"crds"` rescales every stamp of a band by one factor so that the encircled
  energy at the largest CRDS aperture-correction radius inside the stamp
  equals the CRDS value (reference curves in
  `src/mophongo/data/ee_reference.ecsv`); a JWST band the reference lacks is
  an error, a band of another telescope is left alone with a warning.
  `"none"` keeps the grids' own scale. The factor is recorded in the fit
  table header ({doc}`outputs`); see {doc}`psf`.
- `provenance` (*str*, default `"warn"`): what to do when the exposure list
  implies epochs no grid provides and `autobuild` is off: `"warn"` names them
  and fits with the grids that exist, `"error"` refuses to run, `"off"` skips
  the check.
- `workers` (*int*, default `1`): processes used when building ePSF grids;
  it parallelises within one pattern only, since bands of a field share
  `pattern_hi` and would race on the same filenames.
- `fov_arcsec` (*float | None*, default `None`): PSFFactory field of view;
  `None` uses the backend default.
- `date_mode` (*str | float*, default `"all"`): which exposure dates get
  their own grid when autobuilding (`"all"` = one per unique integer MJD; see
  {func}`mophongo.psf_factory.dates_from_csv`).
- `blur_fwhm` (*float | str | None*, default `"default"`): extra Gaussian
  broadening of the lo-res model PSF (FWHM, arcsec). `"default"` looks up a
  per-filter value keyed by `filter_lo`; a band without a value (F1130W,
  F2550W, every non-MIRI band) gets no broadening and a warning in the log. A
  number applies that value; `None` applies no broadening.
- `pixfrac_hi`, `pixfrac_lo` (*float | None*, default `None`): drizzle pixfrac
  of the mosaics. The model PSFs are drizzled with it, so a wrong value changes
  every flux (F560W: 1.0 in place of 0.75, at the same `blur_fwhm`, raises point
  sources by 2%). `None`
  reads the `PIXFRAC` card of `sci_hi` and `sci_lo`; a value here goes before
  the card, with a warning when they differ. With neither, the run stops.
- `driz_kernel_hi`, `driz_kernel_lo` (*str | None*, default `None`): the drizzle
  kernel of the mosaics, in the same way (`KERNEL` card).

### PSFs from image files (any facility)

`psf.file_hi` and `psf.file_lo` (*str | None*, default `None`) name one FITS
PSF stamp per band. Set both, or neither; with both set, `csv_hi`/`csv_lo`,
the STDPSF grids, `pattern_*`, `autobuild` and `ee_anchor` are not used. This
is the path for mosaics without JWST exposure tables (Roman, Euclid, HST,
Spitzer, WISE, ground-based): one PSF per band for the whole mosaic, written
as a single-region PSF map, so templates, kernels and totals work as with the
drizzled ePSFs.

```json
"psf": {"file_hi": "psf_det.fits", "file_lo": "IRAC1_psf.fits",
        "size": 24.0, "blur_fwhm": null, "ee_anchor": "none"}
```

- The stamp's scale comes from its `PIXSCALE` card (arcsec), else its
  celestial WCS, else it is taken to be the mosaic's. A stamp on another
  scale is resampled (cubic, about its center) and keeps its sum, which is
  the throughput; `psf.size` crops it. The center is pixel `(n - 1) / 2`,
  counted from 0. Give an odd side, with the PSF on the middle pixel. An
  even side has its center between the four middle pixels: the stamp is
  resampled by half a pixel onto an odd one, with a warning.
- A file on finer pixels than the target grid is summed over the target
  pixels, as binning the image does; its values are taken to be integrated
  over the file's own pixels.
- The hi-res PSF goes onto the hi-res grid. The lo-res PSF goes onto the
  lo-res grid, unless its file is sampled finer than the lo-res pixel: then
  it goes onto the hi-res grid. Give the lo-res PSF that way, integrated over
  hi-res pixels (or sampled finer), not over the lo-res pixel. A stamp on the
  lo-res grid is resized onto the hi-res grid by the kernel step, which
  shifts the model by half a hi-res pixel at k = 2 and changes its shape:
  +3.6% in flux at a 6x nesting, +0.7% at 3x, for a PSF stacked on the
  lo-res pixels of the mock in `tests/test_image_psf.py`; at 2x (MIRI on
  F444W) -1.1% to -0.3% without the astrometry fit and +0.6% to 0.0% with it
  (`TODO.md`). Before this rule a finer file was resampled onto the lo-res
  grid (point-sampled), which gave -1.1% and -0.6%; now +0.1% at both. A
  file coarser than the hi-res pixel logs a warning.
- A PSF measured on the lo-res image itself (star stacks) includes the
  lo-res pixel. One way to remove it: odyssey's
  `odyssey.roman.lowres.fit_block_psf` solves for the PSF on a finer grid
  whose k x k block sums match the stars, which is the PSF integrated over
  the finer pixels.
- Saturation repair (`repair_saturated`) needs the STDPSF halo grids and is
  refused in this mode.
- Use `fit.multi_resolution_method = "upsample"` (the default). With
  `"downsample"` the template blocks are not aligned to the lo-res pixels and
  flux is lost (-14% at 6x and -1.5% at 3x on the same mock).

### Per-frame WCS CSVs

`csv_hi` and `csv_lo` follow grizli's `_wcs.csv` companion-file convention:
one row per exposure that entered the mosaic, holding the frame name and SCI
extension index, the frame's WCS keywords (`crpix*`, `crval*`, the CD
matrix, SIP `a_*`/`b_*` distortion coefficients), array sizes (`naxis*`),
exposure time, and observation dates (`mjd-beg`, `mjd-avg`, `mjd-end`). From
these rows {class}`mophongo.psf.DrizzlePSF` rebuilds each frame's WCS and
sky footprint, so it can drizzle a position-dependent PSF from the exposures
(and observation dates) that cover a given position.

{func}`mophongo.utils.reconstruct_wcs` generates the file from public MAST
data without downloading any frames: per frame it fetches only the header
byte range of the `_cal.fits` file and writes one CSV row.

```python
from mophongo.utils import reconstruct_wcs

reconstruct_wcs("mosaic-f770w_drz_sci.fits", out_csv="frames_lo.csv")
```

Parameters (all but `mosaic` keyword-only):

- `mosaic` (*str | Path*, required): drizzled mosaic FITS path.
- `out_csv` (*str | Path | None*, default `None`): output CSV path; `None`
  writes `<stem>_wcs.recon.csv` next to the mosaic.
- `source` (*str*, default `"s3"`): where headers are fetched from: the
  public MAST S3 bucket (`"s3"`) or the MAST download API (`"mast"`).
- `workers` (*int*, default `32`): parallel header fetches.
- `filelist` (*str | Path | None*, default `None`): text file with one
  input frame name per line, overriding the frame-list discovery below.
- `limit` (*int*, default `0`): when positive, reconstruct only the first
  `limit` frames (debugging).
- `companion_csv` (*str | Path | None*, default `None`): fallback
  frame-list source (its `file` column) when the mosaic header names no
  frames.

The function returns the table as a `pandas.DataFrame` and writes it to
`out_csv`. The frame list is discovered from, in order: `filelist` when
given; `FLT*` keys in the mosaic primary header; the
`Files used to create mosaic` COMMENT block; the `file` column of
`companion_csv` (or of an existing `<stem>_wcs.csv` next to the mosaic).
When none of these is available the function raises.

{func}`mophongo.utils.write_wcs_csv` is meant to build the same table by
reading the frame headers themselves, for the case where the stage-2 frames
are on local disk:

- `mosaic_or_glob` (*Path | str*, required): a glob pattern matching local
  stage-2 frames (e.g. `"data/*/F770W/stage2/*_cal.fits"`), or a mosaic
  FITS whose primary-header COMMENT cards name the JWST datasets (the frame
  headers are then read from MAST).
- `out_csv` (*str | None*, default `None`): output path; `None` derives
  `<stem>_wcs.csv` from the mosaic (or first matched frame) name by
  stripping any `_drz_wht`/`_drz_sci`/`_i2d`/`_wht`/`_sci` suffix.

It writes one row per frame whose header it can read, with the WCS that
header carries, and raises, writing nothing, when it can read none.

**Auto-reconstruction.** The CSVs need not exist before a run.
{meth}`mophongo.psf.DrizzlePSF.read_wcs_csv` derives the CSV path from the
mosaic name when none is given (stripping `_drz_sci`/`_drc_sci`/`_sci`
and appending `_wcs.csv`), and when the file is missing and
`auto_reconstruct=True` (the default) it calls
{func}`mophongo.utils.reconstruct_wcs` to create it at that path. In
config-driven runs the pipeline passes `csv_hi`/`csv_lo` explicitly, so a
missing file is reconstructed at the configured path on first use. When no
frame header can be fetched (no network, archive refusing every frame),
`reconstruct_wcs` raises and writes no file. A file written after a partial
fetch holds only the frames that were fetched and is reused as it is by
later runs; delete it to fetch again.

### Step methods

Config-driven runs decompose into steps; the state-carrying ones return `self`
so they chain (`run` returns `(table, residuals)` and `info` returns its
summary text). Expensive products are cached in `out_dir`:

- {meth}`~mophongo.pipeline.Pipeline.build_psfs` `(overwrite=False)`: build
  or reload the per-band PSF region maps, with PSFs drizzled at each map's own
  region centroids.
- {meth}`~mophongo.pipeline.Pipeline.build_kernels` `(overwrite=False,
  method="wiener", reg=None)`: build or reload the matching-kernel map on
  the hi/lo overlay. `method` is passed to
  {func}`mophongo.utils.matching_kernel`; when `reg` is `None` and the
  method is regularized, the regularization is optimized once on the median
  PSF shape and reused for every region. Kernels are matched between
  unit-sum PSF shapes and renormalized to unit sum, so the kernel carries no
  flux scale of its own.
- {meth}`~mophongo.pipeline.Pipeline.load_data` `(kernels=True)`: read
  images, segmentation map, and catalog; subtract the low-resolution
  background; zero non-finite pixels in both image and weight; apply the
  footprint and trial filters. The detection-band weight map is resolved
  here as well, and read into `weights[0]` when the selected build scheme
  uses it. With `kernels=False` the PSF/kernel maps are skipped for quick
  inspection and built later by `run()`.
- {meth}`~mophongo.pipeline.Pipeline.run`: the fit itself (loads data
  and maps first when needed, after snapshotting the config).
- {meth}`~mophongo.pipeline.Pipeline.write_outputs`: write
  `<name>_residual.fits` (on the hi-res reference grid, with the `sci_hi`
  header), `<name>_fit_table.fits`, `<name>_templates.fits` (the per-template
  fit state: component amplitudes, applied shifts, scene membership), the
  stamps file (when `save_stamps`), a scene catalog CSV (`id`,
  `n_templates`, `is_bright`, `ra`, `dec`, and a per-scene image-viewer URL),
  and optional per-scene PNGs.
- {meth}`~mophongo.pipeline.Pipeline.run_all`: all of the above in
  order, with everything the run emits (logging, `print`, progress bars)
  captured to `<out_dir>/<name>.log`.
- {meth}`~mophongo.pipeline.Pipeline.load_outputs`: reload a finished run's
  catalog-level products into a fresh session: the fit table, the residual
  image, and the per-template fit table when present. Pixel data are not
  read, so catalog diagnostics work but image-based ones still need
  `load_data`.
- {meth}`~mophongo.pipeline.Pipeline.load_fit` `(ifilt=1)`: restore the full
  post-run state without refitting: calls `load_data` and `load_outputs`,
  then rebuilds the fitted templates from the stamps file. When the stamps
  file is missing the templates are regenerated through the run's own
  template path, the fitted amplitudes and shifts are reapplied from
  `<name>_templates.fits` (falling back to the fit table for runs written
  before that file existed), and the stamps file is written back. The scene
  objects themselves are not persisted, so `all_scenes` stays empty; scene
  membership survives per template as `id_scene` and per source as the
  `scene_<i>` catalog column.
- {meth}`~mophongo.pipeline.Pipeline.rerun_photometry` `(ifilt=1)`: redo the
  aperture photometry of a finished run from its written products, without
  refitting, and rewrite the fit table. See the next section.
- {meth}`~mophongo.pipeline.Pipeline.info`: print a summary of config,
  inputs, cache state, loaded data, and results at any stage.

Inspection and diagnostic helpers
({meth}`~mophongo.pipeline.Pipeline.plot_inputs`,
{meth}`~mophongo.pipeline.Pipeline.show_sources`,
{meth}`~mophongo.pipeline.Pipeline.diagnose_sources`,
{meth}`~mophongo.pipeline.Pipeline.source_products`,
{meth}`~mophongo.pipeline.Pipeline.plot_subphot`) are described in
{doc}`diagnostics`.

### Redoing the photometry without refitting

The fit takes nearly all of a run. The aperture photometry that follows it
only reads what the fit wrote: the fitted templates with their amplitudes and
shifts, and the residual image. So a fix to the photometry code, or a change
to the `fit.phot` block of a config (aperture size, catalog aperture, the
catalog columns behind `ap_flux_cat` and `ap_flux_est3`), does not need a new
fit. The `phot` step redoes that pass alone on a finished run:

```
python -m mophongo.pipeline run.json phot
mophongo run run.json phot                    # the same, through the console script
```

or from Python:

```python
from mophongo.pipeline import Pipeline

pipe = Pipeline.from_config("run.json").rerun_photometry()
pipe.table["ap_flux_1", "ap_err_1"]
```

`run.json` is the config of the finished run, with whatever changes to
`fit.phot` you want applied. For example, to add the catalog-tied estimators
to a run that was fitted without them:

```json
"fit": {
  "phot": {
    "aperture_ee": 0.5,
    "aperture_catalog": "use_aper",
    "kron_flux_col": "fauto_KRON",
    "aper_flux_col": "faper_KRON",
    "kron_radius_col": "kron_radius_circ"
  }
}
```

The step needs the run's output directory as the fit left it
(`<name>_fit_table.fits`, `<name>_residual.fits`, `<name>_stamps.h5` or
`<name>_templates.fits`, and the PSF and kernel maps) and the inputs the config
names, since the mosaics, segmentation map and catalog are read again. The PSF
and kernel maps are not changed; a missing or wrong one stops the step.

What it writes:

- Every aperture column is recomputed: `ap_*`, `aper_*`, `stampcor`, `totcor`,
  `cor`, `ee_psf_lo` and `totcor_cat` ({doc}`outputs`). A column the new
  settings no longer produce is reset, so no value of an earlier pass is left
  behind.
- The column named by `phot.aperture_catalog` is taken from the current
  catalog, as `totcor_cat` is, since the correction belongs to that aperture. A
  warning says for how many sources it differs from the fit's. A catalog without
  that column leaves the apertures of the fit, also with a warning.
- The columns the fit produced are not touched: `flux`, `err`, `err_pred`, the
  `_total` columns, and the scene and astrometry columns. The `SCENES`
  extension is carried over.
- A fitted source that the catalog of the pass lacks (another trial patch,
  footprint or catalog than the fit's) gets no `ap_flux_cat` and
  `ap_flux_est3`. Its raw aperture flux is measured in the catalog aperture
  that the fit table holds, or in the encircled-energy aperture when the table
  holds none. Its `ap_err` stays unset where the pass has no weight, as outside
  a trial patch. A warning counts these sources and names up to ten ids.
- Tables are versioned and never overwritten. `<name>_fit_table.fits` is
  always the current one. The table a pass replaces is archived beside it as
  `<name>_fit_table.v<N>.fits`: `v1` is the table the fit wrote, `v2` the
  result of the first `phot` pass, and so on. A before-and-after comparison is
  then direct:

  ```python
  from astropy.table import Table

  new = Table.read("out/run_fit_table.fits", hdu=1)
  old = Table.read("out/run_fit_table.v1.fits", hdu=1)
  ```

- Each table says what it is in its header: `TABVER` is its version number,
  and `PHOTVER` and `PHOTCFG` are the code version and the `fit.phot` settings
  its aperture columns were written with. `PHOTWHT`, `PHOTWKND`, `PHOTCAT` and
  `PHOTTRIA` name the weight map, its kind, the catalog and the trial patch
  the pass read. The config copy in the output directory still describes the
  fit.
- The config of the pass is compared with that copy, by file name. Each of
  `trial`, `sci_hi`, `sci_lo`, `segmap`, `catalog`, `wht_lo`, `wht_lo_kind`,
  `fit.fit_sky`, `psf.file_hi` and `psf.file_lo` that differs is logged as a
  warning that says what it does to the table, and is named in the card
  `PHOTDIFF` (`none` when all agree). The pass measures the fit's templates and
  residual, so these should be the fit's: set them as in the copy and redo the
  pass. A new `catalog` can be meant (a new aperture-to-total); its ids must be
  those of the fit. A file replaced under the same name is not noticed.

With a stamps file the fitted templates are read back as they were. Without
one they are rebuilt through the fit's own template path, with the fitted
shifts reapplied, and a stamps file is written. On a 1.5 arcmin COSMOS F770W
patch (8290 sources, templates rebuilt) the step took 1 minute against 14 for
the full run, returned the fit's columns bit for bit, and reproduced the fit's
own aperture columns to 4e-5.

Two limits. The step redoes the aperture pass only, so `flux_<i>_total`, which
is also derived after the fit, is kept as written. And it covers one fitted
band, like {meth}`~mophongo.pipeline.Pipeline.load_fit`.

## `FitConfig` reference

{class}`mophongo.fit.FitConfig` configures the solver, astrometry, apertures,
the template build scheme, and scene processing. In config-driven runs its
fields come from the `fit` dict of the JSON config.

Solver:

- `fit_method` (*str*, default `"floor"`): how the flux block is solved:
  `"lls"` keeps negative fluxes, `"clip"` clamps them to zero after an
  unconstrained solve, `"nnls"` re-solves under `x >= 0`, and `"floor"`
  re-solves under `x >= -floor_sigma * err_pred`. Any other value raises.
- `floor_sigma` (*float*, default `1.5`): lower bound of `"floor"`, in units
  of each flux's covariance-free error `err_pred`; ignored by the other
  methods.
- `floor_sigma_touching` (*float or None*, default `None`): lower bound of
  `"floor"` for sources whose segment touches another one, in the same units
  (0: no negative flux). The rows set in the catalog column `flux_positive` get
  the same bound ({doc}`catalog`). `None`: `floor_sigma` for every source.
- `reg_flux` (*float | None*, default `None`): ridge added to the flux block
  diagonal: `None` is adaptive (`1e-6` times the median positive diagonal of
  the normal matrix), `0.0` none at all, a positive value that value.
- `bad_value` (*float*, default `np.nan`): fill value for catalog entries of
  sources that were not fitted.
- `normal` (*str*, default `"tree"`): normal-matrix assembly strategy. Only
  `"tree"` (STRtree overlap search) is implemented; any other value raises.
- `multi_resolution_method` (*str*, default `"upsample"`): `"upsample"`
  (block-replicate the lo-res image onto the reference grid) or
  `"downsample"` (downsample templates and kernels to the lo-res grid).

Astrometry:

- `fit_astrometry_niter` (*int*, default `5`): maximum astrometry
  refinement passes; `0` disables shift fitting (one fitting pass still
  runs).
- `astrom_shift_tol` (*float*, default `0.1`): stop iterating a scene once its
  largest per-template shift increment of a pass drops below this tolerance
  (fit-grid pixels). The increment compared is the damped one that was
  actually applied.
- `astrom_damping` (*float*, default `0.8`): factor applied to each pass's
  predicted shift before it moves the templates. The central-difference
  shift basis underestimates the gradients of sharp structure, so the
  linearized step can overshoot; damping keeps the iteration contracting for
  scenes dominated by marginally sampled cores, at the cost of roughly one
  extra pass. `1.0` is undamped.
- `fit_astrometry_joint` (*bool*, default `True`): solve shifts jointly
  with fluxes rather than as a separate step.
- `astrom_reg` (*float*, default `1e-4`): regularization of the astrometric
  shift solve.
- `astrom_minimum_snr` (*float*, default `15.0`): minimum SNR for a source
  to constrain astrometry; `0` keeps all sources.
- `astrom_isolation_thresh` (*float*, default `0.7`): minimum flux
  dominance (0–1) for inclusion in the astrometric fit; `0.0` applies no
  cut. In effect a separation cut: 0.6 admits blends down to ~1.2 PSF sigma,
  0.7 to ~2. `astrom_robust` does not replace it: a blended anchor's implied
  shift is shrunk toward zero *coherently*, so blended anchors agree with one
  another and a robust estimator follows them instead of rejecting them.
- `astrom_leverage_cap` (*float | None*, default `0.9`): cap each anchor's
  leverage at this quantile of the scene's anchor information, so one bright
  source cannot carry the shift field; `None` leaves the weights alone.
  Applies only in scenes `astrom_robust` declines to judge.
- `astrom_robust` (*bool*, default `True`): weight each anchor by its
  agreement with the shift field its neighbours define, and by how well its
  own stamp fits once it is allowed to move. Catches the bright extended
  source whose colour gradient reads as a displacement, which the flux²
  weighting of the plain solve lets carry a scene on its own.
  Gated on `scene_minimum_anchors` anchors, and where it is active it
  supersedes `astrom_leverage_cap`: both bound how much one anchor can move
  the field, but this one sets the ceiling from the anchors' measured scatter
  rather than from a quantile.
- `astrom_exclude_stars` (*bool*, default `False`): exclude sources flagged
  `is_star` from the shift fit. Off by default: unsaturated stars are good
  astrometric anchors, and saturated ones are already isolated into their
  own scenes.
- `star_column` (*str*, default `"flag_star"`): the catalog column that says which
  rows are stars, for `astrom_exclude_stars` and `fit_stars_as_points`.
- `star_values` (*list*, default `[1]`): the values of that column that count as
  a star.
- `fit_stars_as_points` (*bool*, default `False`): fit those rows with the PSF of
  the detection band instead of their stamp of the detection image. A star flag
  made from sizes also marks compact AGN and galaxies: read "Stars as point
  sources" in {doc}`templates` first. A missing `star_column` is an error.
- `star_position_columns` (*list or None*, default `None`): two columns with the
  x, y of point sources at the epoch of the fitted band. `None`: `x_point`,
  `y_point` where the catalog has them, else `x`, `y`.
- `astrom_saturated_shift` (*bool*, default `True`): fit one rigid shift
  to each scene of saturated templates, every fragment an anchor. `False`
  solves those scenes flux-only with no anchors (`flag_astrom` `-1`): a
  saturated group is often a bright galaxy shredded into blended fragments,
  whose rigid shift often did not converge in the Abell 2744 run4 fits.
- `astrom_model` (*str*, default `"poly"`): spatial shift model,
  `"poly"` or `"gp"`; any other value raises. Read only by the non-joint
  astrometry step; the joint path (the default) always uses the polynomial
  basis at `astrom_kwargs["poly"]["order"]`.
- `astrom_centroid` (*str*, default `"centroid"`): shift measurement,
  `"centroid"` or `"correlation"`.
- `astrom_kwargs` (*dict*, default
  `{"poly": {"order": 0}, "gp": {"length_scale": 400}}`): per-model
  parameters.
- `astrom_field_check` (*bool*, default `False`): after all scenes of a band
  are solved, re-solve every scene whose shift went wild, and every scene
  with no anchor, at the shift field of its trusted neighbors, flux-only,
  and flag it `flag_astrom` `2` ({doc}`fitting`, "Post-run field check").
  Off by default. Shifts below are in fit-grid pixels.
- `astrom_field_min_anchors` (*int*, default `5`): anchors a converged scene
  needs to be trusted by the field check.
- `astrom_field_radius_arcmin` (*float*, default `1.0`): the field at a scene
  is the median shift of the trusted scenes within this radius.
- `astrom_field_nsigma` (*float*, default `5.0`): a scene is wild beyond
  this many sigma of the trusted scenes' scatter about the field ...
- `astrom_field_floor_px` (*float*, default `1.0`): ... and never closer
  than this.
- `astrom_field_min_trusted` (*int*, default `10`): fewer trusted scenes in
  the band: no field, the reference is zero shift.
- `astrom_field_abs_px` (*float*, default `3.0`): without a field, a scene is
  wild beyond this shift.

Apertures: all of these live in the `phot` block of `fit`, e.g.
`"fit": {"phot": {"aperture_diam": 0.7}}`, and are read as
`FitConfig.phot.<name>`:

- `aperture_diam` (*float | np.ndarray | None*, default `None`):
  measurement aperture **diameter** on the fitted image: a scalar applies to
  all bands, an array of length `len(images) - 1` gives one per band, and
  `None` hands the sizing to `aperture_ee`. An explicit diameter always wins,
  so a run tied to an external catalog's aperture is never resized.
- `aperture_ee` (*float | None*, default `0.50`): aperture size as a
  fraction of the band's encircled energy, used when `aperture_diam` is
  `None`: the diameter enclosing that fraction of the band's model PSF. Where
  the stamp never reaches the requested fraction, the run warns and falls back
  to 1.5 times the band PSF FWHM (3.0-pixel radius with no PSF at all). See
  {doc}`outputs` for why EE sizing keeps a colour aperture-correction-free.
- `aperture_catalog` (*float | str | None*, default `None`): catalog
  aperture: a fixed diameter, the name of a catalog column with per-source
  diameters, or `None`.
- `units` (*str*, default `"arcsec"`): units of the aperture settings
  above, `"arcsec"` or `"pix"`.
- `aperture_neighbor_scaling` (*bool*, default `False`): scale the template's
  sum in the catalog aperture up for the area that other segments cover, as
  aperpy (sep) scales the catalog's aperture flux. The `ap_flux_est3` colors of
  blended sources then agree with the catalog's bands, and their totals take
  over the catalog's own excess. Only for catalogs measured that way (MINERVA,
  UNCOVER v5.5). See `docs/TOTAL_CORRECTIONS.md`, section 6.
- `totcor_col` (*str | None*, default `None`): name of the input catalog's
  aperture-to-total column (`tot_cor` in the UNCOVER and MINERVA SUPER
  catalogs). Read as given into `totcor_cat`; no Kron column is needed.
- `kron_flux_col`, `aper_flux_col`, `kron_radius_col` (*str | None*, default
  `None`): names of the input catalog's Kron (AUTO) flux, own-aperture flux
  and circularized Kron radius (arcsec) columns. Without `totcor_col`, all
  three are needed to rebuild the catalog-side aperture-to-total `totcor_cat`;
  with any of them unset or absent from the table the column is skipped and a
  warning is logged. With `totcor_col` they only serve a comparison in the
  log.
- `kron_k` (*float*, default `1.0`): multiplies the Kron radius column before
  the high-resolution PSF encircled energy is evaluated there. Leave it at 1
  when the column is already the radius of the Kron aperture, as
  `kron_radius_circ` in the MINERVA SUPER catalogs is. Set the catalog's Kron
  factor only for a column that holds the unscaled radius.

Templates:

- `template_dilate_segmap` (*int*, default `0`): dilate each segment by
  this disk radius (pixels) before extraction. Off by default: dilation
  mostly adds a ring of sky noise, and wing recovery is the job of the
  build scheme.
- `template_min_snr` (*float*, default `0`): sources whose isophotal S/N on
  the template image (segment sum over `sqrt(sum 1/ivar)`, calibrated
  detection inverse variance) is below this get no template and keep
  `bad_value`; every row gets `snr_tmpl`. 0 fits every source; the MINERVA
  and UNCOVER runs use 5 (2026-12-16).
- `skip_template_extension_for_deblended` (*bool*, default `False`): leave
  catalog deblend children unextended. Applies to the post-extraction modes
  `"psf"` and `"psf_model"` only; the build-time schemes ignore it.
- `extend_wings_background_only` (*bool*, default `True`): wing completion
  keeps only pixels that no other segment owns, so blended neighbours keep
  their own pixels. With `"psf_wings"` the wing flux that falls on them is
  then counted in both fitted fluxes ({doc}`templates`, *Normalization
  order*). `False` keeps every filled pixel. Used by `"psf_wings"` and
  `"psf"`.

Template build scheme (see the flow above; the per-scheme knobs are ignored
by the other schemes):

- `extend_mode` (*str*, default `"psf_wings"`): one of `"none"`,
  `"psf_wings"`, `"psf"`, `"psf_model"`, `"wren"`, `"classic"`, with
  `"default"` accepted as a spelling of `"psf_wings"`. Any other value
  raises.
- `psf_wings_snrlo` (*float*, default `5.0`): in-segment signal-to-noise at
  which a `"psf_wings"` template is pure data; below it the core rolls off
  towards the scaled PSF, reaching a pure point source at zero.
- `psf_wings_blend_p` (*float*, default `2.0`): rolloff exponent of that
  blend weight.
- `psf_wings_rms` (*float | None*, default `None`): scalar detection-image
  noise used for the signal-to-noise when no detection weight map is
  available; `None` measures it from the detection image itself. A run with
  neither a weight map nor a positive measured value raises rather than
  evaluating the faint limit against zero noise.
- `psf_wings_norm_after_zeroing` (*bool*, default `False`): normalize a
  `"psf_wings"` template after the pixels of neighbouring segments are zeroed,
  not before. The wing light on a neighbour's segment is then counted once.
  `flux_<i>_total` becomes the default one times the default's `ee_tmpl`;
  `ap_flux_est3_<i>` does not change. Sizes are in {doc}`templates`,
  *Normalization order*. Set it before the fit, not for a photometry pass only.
  No effect with `extend_wings_background_only=False`.
- `wren_ee_fraction` (*float*, default `0.95`): encircled-energy fraction
  setting the support cap of a `"wren"` template.
- `wren_fit_snrlo_psf` (*float*, default `10.0`): core-weight onset of
  `"wren"` is 1.5 times this value.
- `wren_wings_snr_psf` (*float*, default `3.0`): per-annulus weight onset.
- `wren_blend_p` (*float*, default `2.0`): rolloff exponent of the wren
  blend weight.
- `wren_blend_annulus` (*float*, default `0.15`): halo annulus width in
  arcsec (four detection pixels when no WCS is available).
- `wren_bg_rms` (*float | None*, default `None`): detection-image sky rms
  for `"wren"` when no detection weight map is given; `None` measures it.
  Every wren weight comes from a signal-to-noise, so a run with neither
  raises instead of turning every template into a bare point source.
- `classic_tmpl_snrlo` (*float*, default `15.0`): in-segment
  signal-to-noise below which the IDL scheme replaces the template by a pure
  point source; `0` disables the branch, as in the original.
- `classic_rms` (*float | None*, default `None`): the same scalar-noise
  fallback for `"classic"`.

Scenes:

- `run_scene_solver` (*bool*, default `True`): must stay `True`; the scene
  solver is the only fitting path and `False` raises.
- `scene_coupling_thresh` (*float*, default `1e-3`): template-coupling
  (leakage) threshold for splitting scenes.
- `scene_max_size` (*int | None*, default `1000`): soft cap on templates per
  scene; oversized components are split by raising the coupling threshold
  locally. `None` disables the cap.
- `scene_max_merge_radius` (*float*, default `1500.0`): the scene length
  scale in pixels, read three ways: a scene wider than this is split along its
  longer axis, an underfilled scene looks no further than this for a merge
  partner, and a merge that would leave the scene wider than this is refused.
  `np.inf` disables all three. The size cap above bounds a scene's template
  count and leaves its shape free; this bounds the shape.
- `scene_minimum_anchors` (*int*, default `10`): minimum number of bright
  anchors per scene. Also the gate below which `astrom_robust` declines to
  judge a scene, which raises it to `max(scene_minimum_anchors, 2p)` for a
  `p`-term shift field, so a wider astrometric basis does not need this
  changed with it.
- `fit_sky` (*bool*, default `False`): fit one constant sky level per scene
  together with all fluxes ({mod}`mophongo.group_sky`). A run config that does
  not set it has it on; `"fit_sky": false` there subtracts the smooth background
  map of `bg_filter_sigma` before the fit, as every run before 2026-12-24 did. In a
  confused image (WISE, IRAC) the light between the detections comes from
  faint sources that have templates. A map measured on it, by mophongo or by
  the maker of the mosaic, leaves every flux too low by the same amount (2 to
  3 uJy in unWISE W1 and W2, 0.27 uJy in IRAC1, 0.003 uJy in MIRI F770W).
  Blocks of 8 x 8 native pixels whose residual is off by more than 4 sigma are
  left out (halos of bright stars, sources without a template). So are the blocks
  outside the convex hull of the templates and those next to them, where sources
  have no template (the margin of a trial patch). If the templates enclose no
  block center (a few sources close together, a narrow strip), all blocks are
  used, with a warning: light of sources around them then counts as sky.
  Levels and errors per scene, in image units per native pixel, are in the scene catalog
  (`sky`, `sky_err`), the map in `<name>_sky.fits`. A finished fit without
  that file is restored with the background map.

  ```{image} images/fit_sky_before_after.png
  :alt: WISE over IRAC flux against magnitude and zero-flux sources, before and after
  ```
- `generate_scene_catalog` (*bool*, default `False`): write a scene catalog
  (`scene_catalog_<i>.ecsv`) and exit without fitting.

## Caching, provenance, and PSF auto-build

Config-driven runs cache the expensive PSF products as geojson region maps in
`out_dir` (see {doc}`psf_maps`):

- `<name>_psf_hi.geojson`, `<name>_psf_lo.geojson`: per-band
  {class}`~mophongo.psf_map.PSFRegionMap` objects: exposure-overlap regions
  with a PSF drizzled at each region centroid. The lo-res map already
  includes the configured Gaussian broadening.
- `<name>_kernel.geojson`: the matching-kernel map on the hi/lo region
  overlay. Each overlay region lies inside one hi and one lo region, and its
  kernel is matched between those regions' PSF stamps (`psf_key_1`,
  `psf_key_2`); nothing is drizzled again.

Each cached map carries provenance columns recording what produced it. PSF
maps record the STDPSF `pattern`, `psf_size`, `blur_fwhm`, `driz_kernel`,
`pixfrac` and `center`; the kernel map
records `kernel_method`, `kernel_reg`, and `psf_size`. On reload,
`build_psfs` compares the cached provenance against the current config and
rebuilds when any field disagrees or is missing (a map from before the field
was recorded), and then removes the kernel map matched between the old
ones. `build_kernels` reuses a cached map only when its recorded method and
`psf_size` match the requested ones: the matching method changes the
flux scale at the percent level, so a map built another way is rebuilt rather
than silently reused. Passing `overwrite=True` to either step forces a
rebuild. Reading a finished fit rebuilds nothing ({doc}`psf_maps`).

**PSF grid auto-build.** Loading the ePSF grids matches files under `psf.dir`
against `psf.pattern_hi`/`psf.pattern_lo`. When no file matches and
`psf.autobuild`
is `True` (the default), the pipeline derives the generator settings
(prefix, grid size, oversampling, detector sampling, MJD tagging) from the
pattern itself, runs {class}`mophongo.psf_factory.PSFFactory` over the band's
exposure csv, writes the grids into `psf.dir`, and loads them; deriving the
settings from the search pattern guarantees the generated files are found
again. This step is slow (it generates PSFs with stpsf). With
`psf.autobuild` false a missing grid raises `FileNotFoundError` instead of
letting the run continue without a PSF. See {doc}`psf`.

Other cached state: the stamps file (`<name>_stamps.h5`) records the grid
shapes it was written for, and {meth}`~mophongo.pipeline.Pipeline.load_fit`
rejects a stamps file whose grids no longer match the loaded images.

For the catalog columns the run produces, see {doc}`outputs`; for the
detection side, see {doc}`catalog`; for building test data with injected
truth, see {doc}`simulation`.
