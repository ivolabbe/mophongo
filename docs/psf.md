# PSF models and matching kernels

A drizzled mosaic has no single PSF. Every exposure that contributes to a
pixel brings its own PSF, set by the detector, the position on it, the roll
angle of the telescope and the wavefront at that epoch, and drizzling then
resamples all of them onto the output grid with its own kernel. Mophongo
models the mosaic PSF the way the mosaic was made: it evaluates a model PSF in
every exposure that covers a position and drizzles those stamps onto the
mosaic grid. Everything downstream uses these drizzled stamps: the PSF region
maps, the matching kernels, the template extension, and the conversion from a
fitted amplitude to a total flux.

Three pieces do the work:

- {class}`psfquilt.psf.DrizzlePSF` produces the mosaic PSF at any sky
  position from the per-exposure WCS table and a set of model ePSF grids.
  This is the PSF every run fits with.
- {class}`psfquilt.psf_factory.PSFFactory` builds those grids with `stpsf`,
  one per detector, filter and observation epoch, and caches them on disk.
- {class}`psfquilt.psf.PSF` holds a single stamp and computes PSF-matching
  kernels between two stamps, with optimizers for the kernel regularization.
  Its analytic constructors (Moffat, Gaussian, delta) serve tests, mocks and
  examples.

In a run the pieces connect as follows. The
{class}`~mophongo.pipeline.Pipeline` builds one `DrizzlePSF` per band from the
band's mosaic and per-exposure WCS table, loads the grids that match the
configured filename pattern, and builds any epoch that is missing.
{meth}`~mophongo.pipeline.Pipeline.build_psfs` then drizzles one stamp per
region of a {class}`~psfquilt.psf_map.PSFRegionMap` (a region being an area
covered by one fixed set of exposures; see {doc}`psf_maps`), and
{meth}`~mophongo.pipeline.Pipeline.build_kernels` turns each high- and
low-resolution pair into a matching kernel. The run settings are in
{doc}`pipeline`; kernel and PSF diagnostics are in {doc}`diagnostics`.

## Shape versus throughput convention

Fitting uses unit-sum PSF *shapes*. A realistic pixelated PSF stamp sums to
less than one because flux exists outside the finite stamp; that stamp sum is
kept separately as throughput metadata. The consequences:

- Pipeline-facing code normalizes PSF stamps to unit sum before building
  matching kernels or extending templates, and keeps the native stamp sum.
- {func}`psfquilt.utils.matching_kernel` does not normalize its inputs or
  output: if `sum(psf_lo) / sum(psf_hi)` is not one, that ratio propagates
  into `sum(kernel)`. Pass unit-sum shapes unless you deliberately want a
  throughput-carrying diagnostic kernel.
- {meth}`mophongo.pipeline.Pipeline.run` writes raw fitted template
  amplitudes as `flux_<i>` and throughput-corrected totals as
  `flux_<i>_total` (see {doc}`outputs`).
- The native stamp sums are put on the absolute scale of the JWST flux
  calibration by one factor per band (`psf.ee_anchor`, described below).

## `DrizzlePSF`: the PSF of a drizzled mosaic

### What one stamp is

{meth}`~psfquilt.psf.DrizzlePSF.get_psf` builds the PSF at one sky position
in six steps:

1. **Exposures.** It selects the exposures whose sky footprint contains the
   position. A position outside every footprint (the centroid of a thin
   region can fall there) gets the PSF of the nearest exposure, with a
   warning.
2. **Detector position.** It converts the position to pixel coordinates of
   each exposure through that exposure's full WCS, including the SIP
   distortion, and splits the result into an integer pixel and a sub-pixel
   phase.
3. **Grid.** It resolves the configured filename pattern to one loaded grid
   per exposure: the NIRCam detector is decoded from the exposure filename,
   and among grids of several epochs the one nearest the exposure's
   `mjd-avg` is taken (see "Epoch-aware grid selection" below).
4. **PSF within the grid.** It interpolates bilinearly between the PSFs of
   the grid (3×3 across the MIRI imager, 5×5 across a NIRCam detector in
   the pipeline's grids) to the detector position.
5. **Evaluation.** It evaluates the oversampled ePSF with cubic interpolation
   on the detector pixels around the source, at the source's sub-pixel phase.
   Outside the field of view of the grid the model is zero.
6. **Drizzle.** It drizzles this detector-frame stamp through the exposure WCS
   onto the output WCS, with the mosaic's drizzle kernel and `pixfrac`, and
   weights it by the exposure time. The roll angle and the geometric
   distortion of each exposure enter here.

The stamp is the sum of these drizzled contributions. It is not renormalized:
the loaded grids are on an absolute flux scale, so the stamp sum is the
fraction of a point source's light that lands inside the stamp, a realized
encircled energy (0.963 for a 4 arcsec F444W stamp in the example below).

```{figure} images/drizzle_psf_anatomy.png
:width: 100%
:alt: Drizzled F444W PSFs from six single visits at one position, the composite of all thirteen exposures, a difference image between two roll angles, and growth-curve ratios

The drizzled F444W PSF at one position in UDS, covered by 13 exposures from
six visits at roll angles between −110° and +47° and five epochs. Top: the
exposures of each visit drizzled alone onto the same 4 arcsec stamp (log
stretch). Bottom left: all 13 drizzled together, the stamp the pipeline uses.
Bottom center: the +47° visit minus a −110° visit as unit-sum shapes, on a
symmetric logarithmic scale: the diffraction spikes are rotated by the
157° roll difference, and the core differs at the 10% level of the peak
because two or three exposures sample the sub-pixel phase differently. Bottom
right: the growth curve of each visit divided by that of the composite.
Beyond 0.5 arcsec they agree to 0.5%; inside 0.2 arcsec they differ by up to
2.4%.
```

### Building one

A `DrizzlePSF` needs two inputs. The drizzled mosaic (`driz_image`) supplies
the output WCS, the pixel scale and, through its `KERNEL` and `PIXFRAC`
header keywords, the drizzle parameters. For a mosaic without these keywords,
pass `kernel=` and `pixfrac=` (`psf.driz_kernel_lo` and `psf.pixfrac_lo` in a
run config): nothing is assumed, and drizzling stops with an error when a
value is missing. The per-exposure WCS table
(`csv_file`, a `*_wcs.csv`) holds one row per exposure that entered the
mosaic: file name and extension, the WCS keywords with SIP distortion,
exposure time and observation dates. Its format and how to generate it from
public MAST headers are in {doc}`pipeline` ("Per-frame WCS CSVs"). When
`csv_file` is not given, the path is derived from the mosaic name, and a
missing table is reconstructed from MAST; the parser is the static method
{meth}`~psfquilt.psf.DrizzlePSF.read_wcs_csv`.

`grid_image` (optional) puts the stamps on another mosaic's grid: the
pipeline drizzles the lo-res PSFs onto the detection grid that the lo-res
mosaic nests in, so the matching kernel needs no resize. `driz_image` still
gives the drizzle parameters and `driz_footprint`; the 2x2 block sums of a
stamp on the 0.04" grid are the stamp on the 0.08" grid. On the lo-res grid
the kernel step resized the stamps, which changed their shape and biased
MIRI fluxes on F444W high: +1.3% F560W, +0.7% F770W, +0.2% F1000W, 0.0%
F1800W on a mock with centered stamps.

Two attributes expose the exposure geometry: `footprint`, a dict mapping each
exposure key to the sky area where it has data in the mosaic (`shapely`
Polygon or MultiPolygon), and `driz_footprint`, the mosaic outline. The region
maps of {doc}`psf_maps` are built from them, and an exposure enters the PSF only
at positions inside its own footprint. For a full-array MIRI image the footprint
is the imager and the Lyot field: the mosaics have no data from the 4QPM
coronagraphs, a quarter of the array. Until 2026-12-25 the whole array counted;
PSF maps built before that keep those stacks until they are rebuilt.

```python
from mophongo.psf import DrizzlePSF

dpsf = DrizzlePSF(driz_image="data/uds-test-f444w_sci.fits",
                  csv_file="data/uds-test-f444w_wcs.csv")
dpsf.load_jwst_stdpsf(local_dir="data/PSF",
                      filter_pattern=r"STDPSF_NRC.._F444W_MJD\d+_FOV8_GRID25_OS4")
cube = dpsf.get_psf_radec([(34.30323, -5.11131)], size=4.0)
print(len(dpsf.flt_keys), cube.shape, f"{dpsf.ee_box:.3f}")  # 297 (1, 100, 100) 0.963
```

The mosaic and its WCS table are in the repository; the grids under
`data/PSF` are not, and are built by {class}`~psfquilt.psf_factory.PSFFactory`
(below). The table lists all 297 exposures behind the mosaic; five of them
cover this position.

### Loading ePSF grids

{meth}`~psfquilt.psf.DrizzlePSF.load_jwst_stdpsf` forwards to
`EffectivePSF.load_jwst_stdpsf`, which fills the `epsf` dictionary keyed by
the grid filename without `.fits`. With `local_dir` and `filter_pattern`
given (the mode the pipeline uses), it loads every `*.fits` file under
`local_dir`, recursively, whose name matches the `filter_pattern` regex:

- A pattern without an `_FOV` token also matches names that carry one
  ({func}`psfquilt.jwst_psf.fov_agnostic_pattern`), so patterns written
  before grids were named by field of view still find them. A pattern that
  names a field of view matches only that one.
- Each grid gets a cosine edge taper, 4 native pixels wide by default
  (`edge_taper_pixels`), which removes the discontinuity at the edge of the
  finite grid without renormalizing it.
- Each grid records its PSF positions on the detector (`IPSFX*`/`JPSFY*`
  header keywords), its oversampling (`OVERSAMP`, default 4), its epoch
  (`MJD-AVG`) and its field of view (`FOV`).

Without `local_dir` and `filter_pattern` the method downloads library STDPSF
files from the STScI JWST1PASS archive instead. Those carry no epoch, so the
pipeline does not use them.

### Epoch-aware grid selection

When `get_psf` looks up the grid for an exposure, the filename pattern is
resolved per exposure: a literal `NRC..` token is replaced by the NIRCam
detector decoded from the exposure filename (so one pattern covers all
detectors), the pattern is matched against the loaded grid names, and when
several epochs match, the grid whose `MJD-AVG` is nearest the exposure's
`mjd-avg` is chosen; of two grids of one epoch, the one with the larger field
of view. Loading one grid per observation date therefore gives
each exposure the wavefront model of its own epoch.

### Stamps and stamp sizes

{meth}`~psfquilt.psf.DrizzlePSF.get_psf` drizzles the PSF at one position
onto an output WCS, by default the full mosaic grid; callers pass the WCS of
a small cutout instead. It uses the drizzle kernel and `pixfrac` exactly as
passed.

{meth}`~psfquilt.psf.DrizzlePSF.get_psf_radec` returns a `(N, size, size)`
cube of drizzled PSFs at a list of `(ra, dec)` positions, with the drizzle
kernel and `pixfrac` of the mosaic. It is what the pipeline calls
for every region map. The stamp side is given by `size` (a float in arcsec,
an integer in output pixels) or, when `size` is `None`, by the native ePSF
stamp or by a requested absolute encircled-energy fraction `ee_fraction`.
Sizes derived from `ee_fraction` are rounded up to a multiple of 0.160 arcsec
so that mosaics on the nested 20/40/80 mas pixel ladder share integer pixel
ratios. An odd pixel count is bumped to the next even one by default
(`parity="even"`), and no stamp is smaller than 9 pixels. Runs use
`psf.size`, 4 arcsec by default.

By default the stamp keeps the pixels of the mosaic, so the PSF sits up to
half a pixel from the stamp center, depending on where the position falls.
With `center=True` the output grid moves by that fraction of a pixel and every
PSF sits at `(size - 1) / 2`. The pipeline uses this for its region maps: a
kernel matched between two stamps carries the difference of their offsets into
the model position.

A stamp wider than the field of view of the grid it comes from is padded with
zeros: the wings outside the grid are missing from the kernel and from every
template. The pipeline warns when `psf.size` exceeds the `FOV` of any loaded
grid.

After each call, the properties of the delivered (not the requested) cube are
stored on the instance: `psf_size`, `ee_box`, `ee_circ`, `r_circ`, `r_ee`.
They describe the cube as returned; re-measure if you modify it afterwards,
as the pipeline does after broadening the low-resolution stamps.

```python
cube = dpsf.get_psf_radec(positions, size=4.0)
```

The measurement is {func}`psfquilt.psf.stamp_encircled_energy`, which works
on one stamp or a whole cube: its `ee_box` (the full square-stamp sum) is the
quantity that converts a fitted template amplitude into a total flux, while
`ee_circ` (the sum inside the inscribed circle) is what to compare against
tabulated encircled-energy curves.

```python
import numpy as np
from mophongo.psf import PSF, stamp_encircled_energy

wide = PSF.gaussian(101, fwhm=10.0).array   # unit flux on the large grid
stamp = wide[38:63, 38:63]                  # 25x25 crop truncates the wings
ee = stamp_encircled_energy(stamp, pscale=0.04)
print(f"ee_box={ee['ee_box']:.3f}  ee_circ={ee['ee_circ']:.3f}")  # ee_box=0.994  ee_circ=0.987
```

### Cutouts and registration

{meth}`~psfquilt.psf.DrizzlePSF.get_driz_cutout` returns an
`astropy.nddata.Cutout2D` of the mosaic, with WCS, around a position; the
cutout WCS is what `get_psf_radec` drizzles onto.
{meth}`~psfquilt.psf.DrizzlePSF.register` iteratively shifts the model
position until the centroid of the drizzled PSF matches the centroid of the
data and returns `((ra, dec), data_cutout, psf_model)`. It is useful for
checking the astrometric registration against isolated stars.

### In the pipeline

The pipeline creates the high- and low-resolution `DrizzlePSF` from
`sci_hi`/`csv_hi` and `sci_lo`/`csv_lo`, and loads the grids that match
`psf.pattern_hi` and `psf.pattern_lo` under `psf.dir`. Before loading, it
compares the epochs the exposure list implies (under `psf.date_mode`) with the
`_MJD` tokens of the grids on disk, and with `psf.autobuild` on (the default)
builds the missing epochs with `PSFFactory`; nothing already on disk is
rebuilt. {meth}`~mophongo.pipeline.Pipeline.build_psfs` then drizzles one
stamp per region at the region centroid, broadens the low-resolution stamps
(`psf.blur_fwhm`), puts both maps on the absolute scale (`psf.ee_anchor`) and
writes them to the run directory, where later runs reuse them while the
pattern, stamp size, broadening and drizzle parameters are unchanged.

### Broadening the MIRI model

The low-resolution model PSF can be broadened by an extra Gaussian before the
kernels are built (`psf.blur_fwhm`). The `"default"` setting looks the FWHM up
per filter in `mophongo.mock_mosaic.DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC`, which
holds MIRI values (0.08 arcsec at F560W and F770W rising to 0.30 arcsec at
F2100W; no broadening and a warning for filters it does not list, F1130W and
F2550W among them: measure those on stars of the mosaic). The broadening accounts
for real MIRI mosaics being broader than the optical `stpsf` model. Keep it on
for MIRI bands in production; disable it (`psf.blur_fwhm` null) only to test
the unbroadened model, for example when comparing drizzled model PSFs with
real stars to measure the broadening itself.

```{figure} images/star_vs_model_f770w.png
:width: 100%
:alt: Real F770W star compared with the drizzled model PSF, with residuals, radial profiles, and growth curves

A drizzled F770W model PSF compared with a real star: star cutout, model,
and residuals before and after convolving the model with a small Gaussian
diffusion kernel, with radial profiles and growth curves below. The
unmodified model growth curve runs a few percent low in the core; the
broadened model tracks the star to within a percent at all radii.
```

```{figure} images/miri_blur_growth_curves.png
:width: 100%
:alt: Stacked star-to-model growth-curve ratios per band, before and after a single per-band Gaussian blur

Stacked star-to-model growth-curve ratios per band. Against the raw model
(top) the ratio falls below one in the core, increasingly so toward longer
MIRI wavelengths; a single per-band Gaussian (bottom, best-fit FWHM rising
from 0.03 arcsec at F444W to 0.25 arcsec at F1800W) flattens the median
ratio, which is what the per-filter defaults encode.
```

### Absolute scale: `psf.ee_anchor`

The stamp sums convert fitted amplitudes and aperture fluxes into totals, so
they must be on an absolute scale, and `stpsf` does not guarantee one. For
MIRI below 13 µm it adds the detector-scattering cruciform on the PSF array
and rescales the array to its previous sum, so a grid computed on a small
field of view scatters less light and keeps all of it: between an 11 and a 40
arcsec field the light inside 4 arcsec differs by 4% at F560W and 2.5% at
F770W, while the shape inside the stamp agrees to four decimals.

With `psf.ee_anchor = "crds"` (the default), the pipeline ties each band's
stamps to the encircled-energy curve of the CRDS aperture-correction
reference files, with which the JWST flux calibration is defined (for MIRI,
Gordon et al. 2025, AJ 169, 6). One factor per band makes the median stamp
hold the reference encircled energy inside the largest reference radius that
fits in the stamp; the shapes are not changed. The factor and the radius are
recorded on the map (`ee_scale`, `ee_radius`) and in the catalog header, and
the pipeline warns when the stamps and the reference curve differ by more
than 2% at another radius or when the factor is more than 10% from one.
`"none"` uses the stamp sums as the grids give them. The reference table and
its CRDS sources are in {mod}`psfquilt.ee_anchor`.

## `PSFFactory`: building the grids

{class}`psfquilt.psf_factory.PSFFactory` is a configure-once dataclass that
dispatches grid construction to a telescope backend registered in
`mophongo.psf_factory.BACKENDS` (currently JWST, through
{class}`psfquilt.jwst_psf.JWSTBackend`; another telescope registers a backend
with the same small protocol). The factory holds the grid layout and
sampling, the output directory and the epoch selection; every field can be
overridden per call.

A grid depends on the instrument, detector, filter, epoch and field of view,
and not on the sky field, so one file serves every field observed at that
epoch. Saved grids are named

`{prefix}_{DET}_{FILT}[_MJD{int}][_FOV{int}]_GRID{N}_{OS4|DET}.fits`

for example `STDPSF_NRCA5_F444W_MJD60308_FOV6_GRID25_OS4.fits`, with prefix
`STDPSF` by default. The field-of-view token is always written; without an
explicit `fov_arcsec` the grid is 101 native pixels wide, 6.35 arcsec on the
NIRCam long-wavelength detectors (`FOV6`) and 11.2 arcsec for MIRI (`FOV11`).
`DrizzlePSF` finds the epoch of a grid from its `MJD-AVG` header keyword.

{meth}`~psfquilt.psf_factory.PSFFactory.build` builds one grid for a given
telescope, instrument, filter and detector, with the wavefront model (OPD)
measured nearest the requested date.
{meth}`~psfquilt.psf_factory.PSFFactory.from_csv` builds every grid a mosaic
needs from its per-exposure WCS table: it decodes telescope, instrument,
filter and detectors from the table and writes one file per
`(detector, date)` pair, skipping existing files unless `overwrite` is set.
The dates come from {func}`~psfquilt.psf_factory.dates_from_csv` under the
`date_mode` setting. The factory default is `"all"`, one grid per unique
integer MJD in the table: because each exposure takes the grid nearest its
own date, collapsing a list that spans years onto one date (`"modal"`, the
centre of the densest 5-day window) or a few (`"cluster"`) would give most
exposures another epoch's wavefront. A literal date is used as given.
`workers` builds several grids in parallel processes.

```python
from mophongo.psf_factory import PSFFactory

fac = PSFFactory(outdir="data/PSF", num_psfs=25)
fac.from_csv("data/uds-test-f444w_wcs.csv", save=True)

grid = fac.build(telescope="JWST", instrument="NIRCAM",
                 detector="NRCA5", filter="F444W", date=60000.0)
```

## The `PSF` class: stamps and matching kernels

{class}`psfquilt.psf.PSF` is a small dataclass wrapping one pixel-grid PSF
stamp (`array`, with optional `wcs` and `pos` metadata). In a run it holds
the median unit-sum high- and low-resolution shapes on which the kernel
regularization is optimized; elsewhere it carries analytic or measured
stamps. Analytic stamps come from {meth}`~psfquilt.psf.PSF.moffat`,
{meth}`~psfquilt.psf.PSF.gaussian` and {meth}`~psfquilt.psf.PSF.delta` (a
single unit pixel, useful as an identity PSF). The analytic profiles have
unit flux to infinity and are not renormalized on the finite stamp.
{meth}`~psfquilt.psf.PSF.from_array` wraps an existing array, such as a
drizzled stamp, unchanged, and {meth}`~psfquilt.psf.PSF.from_data` cuts a
stamp out of an image around a star given in pixel or sky coordinates,
optionally recentering on the quadratic centroid and keeping the cutout WCS.

The stamps a run matches are drizzled ones. The example below drizzles the
F444W and F770W PSFs at one UDS position, wraps their unit-sum shapes in
`PSF`, and builds the Wiener kernel with the regularization optimized as the
pipeline does it:

```python
import numpy as np
from mophongo.psf import PSF, DrizzlePSF
from mophongo.utils import fftconvolve

pos = [(34.30323, -5.11131)]
hi = DrizzlePSF(driz_image="data/uds-test-f444w_sci.fits",
                csv_file="data/uds-test-f444w_wcs.csv")
hi.load_jwst_stdpsf(local_dir="data/PSF",
                    filter_pattern=r"STDPSF_NRC.._F444W_MJD\d+_FOV8_GRID25_OS4")
lo = DrizzlePSF(driz_image="data/uds-test-f770w_sci.fits",
                csv_file="data/uds-v2.3_f770_wcs.csv")
lo.load_jwst_stdpsf(local_dir="data/PSF",
                    filter_pattern=r"STDPSF_MIRI_F770W_MJD\d+_FOV11_GRID9_OS4")

stamp_hi = hi.get_psf_radec(pos, size=4.0)[0]       # native sums: 0.963, 0.906
stamp_lo = lo.get_psf_radec(pos, size=4.0)[0]
psf_hi = PSF.from_array(stamp_hi / stamp_hi.sum())  # unit-sum shapes for matching
psf_lo = PSF.from_array(stamp_lo / stamp_lo.sum())

fit = psf_hi.optimize_matching_kernel_regularization(psf_lo, method="wiener")
matched = fftconvolve(psf_hi.array, fit.kernel)
print(f"sums {stamp_hi.sum():.3f} {stamp_lo.sum():.3f}, reg {fit.reg:.1e}, "
      f"max|matched - lo| / peak {np.abs(matched - psf_lo.array).max() / psf_lo.array.max():.3f}")
# sums 0.963 0.906, reg 3.2e-03, max|matched - lo| / peak 0.063
```

```{figure} images/psf_drizzled_kernel.png
:width: 100%
:alt: Drizzled F444W and F770W PSF stamps, the Wiener matching kernel between them, and the residual of the matched stamp

The example above. From left: the drizzled F444W and F770W stamps as unit-sum
shapes (log stretch, both at 0.04 arcsec per pixel), the Wiener kernel
(symmetric log scale), and the matched F444W stamp minus the F770W stamp in
units of the F770W peak. The residual is confined to the core, where four
MIRI exposures drizzled from 0.11 arcsec pixels leave a pixel pattern that no
smooth kernel reproduces; the growth curve of the matched stamp is within 1%
of the F770W one beyond 0.2 arcsec and within 0.4% beyond 0.35 arcsec.
```

Analytic stamps need no inputs and are what the tests and the examples below
use:

```python
import numpy as np
from mophongo.psf import PSF

psf_hi = PSF.moffat(101, fwhm_x=2.5, fwhm_y=2.5, beta=2.8)  # detection band
psf_lo = PSF.moffat(101, fwhm_x=6.0, fwhm_y=6.0, beta=2.8)  # broader band
print(psf_hi.array.shape, round(psf_hi.array.sum(), 4), round(psf_lo.array.sum(), 4))  # (101, 101) 1.0 0.9997
```

### Building a matching kernel

{meth}`~psfquilt.psf.PSF.matching_kernel` returns the convolution kernel `k`
such that `psf_hi * k ≈ psf_lo` (as `float32`), zeroing non-finite pixels
and zero-padding PSFs of unequal shape to a common grid first. The `method`
argument selects the regularization: `"window"` (the default of this
method), `"tikhonov"`, `"wiener"` or `"forward"`, described below, with a
single dimensionless scalar, `reg` (default `1e-3`), controlling the
non-window methods.

```python
kernel = psf_hi.matching_kernel(psf_lo, method="wiener", reg=3e-4)
```

The pipeline does not use the window method. The window low-passes the model,
which biases every fitted amplitude high (by 2.2% for the F444W/F770W pair,
independent of stamp size), so
{meth}`~mophongo.pipeline.Pipeline.build_kernels` uses `"wiener"`, with `reg`
optimized once on the median PSF shapes of the run and reused for every
region.

The underlying function is {func}`psfquilt.utils.matching_kernel`, which adds
a `pixel_ratio` argument for PSFs sampled on different pixel scales: the pair
is brought onto a common grid with flux-conserving cubic interpolation before
Fourier inversion, keeping integer scale ratios registered with the
pipeline's nested block grids. Kernel convolution throughout mophongo uses
{func}`psfquilt.utils.fftconvolve`, which crops the full convolution from
`kernel.shape // 2` so odd- and even-sized centered kernels follow the same
convention (SciPy's `mode="same"` is offset by one pixel for even kernels).

```python
import numpy as np
from mophongo.psf import PSF
from mophongo.utils import fftconvolve

psf_hi = PSF.moffat(101, fwhm_x=2.5, fwhm_y=2.5, beta=2.8)
psf_lo = PSF.moffat(101, fwhm_x=6.0, fwhm_y=6.0, beta=2.8)
kernel = psf_hi.matching_kernel(psf_lo, method="tikhonov", reg=1e-5)
matched = fftconvolve(psf_hi.array, kernel)
print(f"{np.abs(matched - psf_lo.array).max():.1e}")  # 7.1e-07
```

### `matching_kernel()` parameters

{func}`psfquilt.utils.matching_kernel` preserves the input sums: if
`sum(psf_lo) / sum(psf_hi)` is not one, that ratio propagates into `sum(k)`,
which is why pipeline-facing calls pass unit-sum shapes.

`psf_hi_in`, `psf_lo_in` (`np.ndarray`, required)
: High- and low-resolution PSF arrays.

`window` (default `None`)
: Fourier-domain window for `method="window"`; defaults to
  `photutils.psf.matching.SplitCosineBellWindow(alpha=0.4, beta=0.1)`.

`recenter` (`bool`, default `False`)
: Shift the kernel to its measured centroid with bicubic interpolation.

`pixel_ratio` (`float`, default `1.0`)
: Pixel-scale ratio between the two PSF grids; a non-unity value resamples
  one PSF onto the other's grid with flux-conserving cubic interpolation
  before the kernel is computed.

`method` (`str`, default `"window"`)
: Kernel algorithm: `"window"`, `"tikhonov"`, `"wiener"`, or `"forward"`
  (see below).

`reg` (`float`, default `1e-3`)
: Regularization strength for the `tikhonov`, `wiener`, and `forward`
  methods.

`wavelet` (`str`, default `"db4"`), `levels` (`int`, default `3`),
`threshold_factor` (`float`, default `3.0`), `noise_sigma`
(`float | None`, default `None`), `forward_wavelet_wiener` (`bool`,
default `True`)
: Wavelet-denoising controls for `method="forward"`.

`signal_psd` (`np.ndarray | None`, default `None`)
: Optional signal power spectrum for `method="wiener"`.

### Regularization methods

**`"window"`**
Direct Fourier ratio `H_lo / H_hi` apodized by a window function.
  Accepted aliases: `"scb"`, `"split_cosine_bell"`, `"tukey"`. The window
  object is any callable of the stamp shape, typically photutils'
  `SplitCosineBellWindow(alpha, beta)` (`beta` is the flat inner fraction,
  `alpha` the tapered fraction) or `TukeyWindow`.

**`"tikhonov"`** (alias `"ridge"`)
`K = conj(H_hi) H_lo / (|H_hi|^2 + lambda)` with
  `lambda = reg * max(|H_hi|^2)`.

**`"wiener"`**
`K = conj(H_hi) P_xx H_lo / (|H_hi|^2 P_xx + lambda)`. With the default
  flat `signal_psd` this is mathematically identical to Tikhonov; pass an
  explicit prior (e.g. `|H_lo|^2`) to differ.

**`"forward"`** (aliases `"forwardrd"`, `"fourier_wavelet"`)
ForWaRD Fourier + wavelet regularized deconvolution (Neelamani et al.
  2004): a Tikhonov Fourier inverse followed by stationary-wavelet hard
  thresholding and an optional wavelet-domain Wiener step.

### Optimizing the kernel parameters

All optimizers share one figure of merit: mean squared encircled-energy
(growth-curve) mismatch, plus mean squared log radial-profile mismatch inside
a core radius, plus a kernel-stability penalty
`R(K) = w_hf * HF(K) + w_c * C(K)^2`, where `HF` is the fraction of kernel
Fourier power near the Nyquist scale and `C = sum(|K|)/|sum(K)| - 1`
measures positive/negative flux cancellation.

For the regularized methods,
{meth}`~psfquilt.psf.PSF.optimize_matching_kernel_regularization` scans the
scalar regularization parameter over a logarithmic grid using this figure of
merit and returns a {class}`psfquilt.psf.MatchingKernelRegFit` with the best
`reg`, kernel, matched PSF, and scan vectors. This is the scan the pipeline
runs. Its `diagnostic_path` option writes the standard diagnostic figure; use
it rather than inventing ad hoc kernel diagnostics.

```python
import numpy as np
from mophongo.psf import PSF

rng = np.random.default_rng(11)
psf_hi = PSF.moffat(101, fwhm_x=2.5, fwhm_y=2.5, beta=2.8)
target = PSF.moffat(101, fwhm_x=6.0, fwhm_y=6.0, beta=2.8).array
target += rng.normal(0, 2e-5, target.shape)   # a realistically noisy target
fit = psf_hi.optimize_matching_kernel_regularization(
    PSF.from_array(target), method="wiener")
print(f"best reg = {fit.reg:.2e}, kernel {fit.kernel.shape}")  # best reg = 5.62e-03, kernel (101, 101)
```

```{figure} images/kernel_diagnostic.png
:width: 100%
:alt: Regularization-scan diagnostic with FOM scan, profiles, growth-curve ratio, PSF stamps, kernel, matched PSF, and residual

The standard diagnostic written by `optimize_matching_kernel_regularization`
(here a Wiener scan matching an F444W PSF to a blurred F770W target). The top
row shows the figure-of-merit scan over lambda with the selected minimum, the
matched versus target radial profiles, and their growth-curve ratio against
the ±2% band; below are the source and target PSFs, the kernel, the matched
PSF, and the residual, with the scan configuration and error terms listed.
```

For the window method, {meth}`~psfquilt.psf.PSF.auto_matching_kernel_window`
grid-searches the split-cosine-bell parameters and returns the
`SplitCosineBellWindow` to pass to {meth}`~psfquilt.psf.PSF.matching_kernel`.
A named figure-of-merit preset (`fom`, default `"c2"`: growth MSE + core MSE
+ `1e-3 * C(K)^2`) sets the stability weights, and `diagnostic_path` writes
the standard PNG diagnostic. It wraps
{meth}`~psfquilt.psf.PSF.optimize_matching_kernel_window`, the underlying grid
search with explicit stability weights, which returns a
{class}`psfquilt.psf.MatchingKernelWindowFit` carrying the best window
parameters, kernel, matched PSF, and the full score and error-component
grids.

```python
import numpy as np
from mophongo.psf import PSF

psf_hi = PSF.from_array(stamp_hi / stamp_hi.sum())  # unit-sum shapes
psf_lo = PSF.from_array(stamp_lo / stamp_lo.sum())

window = psf_hi.auto_matching_kernel_window(psf_lo, diagnostic_path="diag/")
kernel = psf_hi.matching_kernel(psf_lo, window=window)
```

{meth}`~psfquilt.psf.PSF.matching_kernel_basis` builds an alternative kernel
from a linear fit to a stack of kernel basis images
({func}`psfquilt.utils.fit_kernel_fourier`).

## `jwst_psf` utilities

{func}`~psfquilt.jwst_psf.build_jwst_psf` is the low-level `stpsf` wrapper
returning a `photutils.psf.GriddedPSFModel` for one instrument and filter
(and detector, for NIRCam), using the measured wavefront OPD nearest `date`
and recording the epoch as `MJD-AVG`. Without `fov_arcsec` it builds the
grid 101 native pixels wide (`DEFAULT_FOV_PIXELS`), as `PSFFactory` does.

{func}`~psfquilt.jwst_psf.blend_psf` blends an empirical PSF core into a
theoretical halo with a linear taper and matched enclosed flux.

{func}`~psfquilt.jwst_psf.make_extended_grid` applies
{func}`~psfquilt.jwst_psf.blend_psf` to every position of an empirical
`STDPSFGrid`, attaching `stpsf` theoretical wings out to a given radius.

{func}`~psfquilt.jwst_psf.write_stdpsf` writes a grid (a
`GriddedPSFModel`/`STDPSFGrid` or a raw cube with knot arrays) in the
STDPSF FITS format that `EffectivePSF.load_jwst_stdpsf` reads.

The full signatures of everything above are in the {doc}`api` reference.
