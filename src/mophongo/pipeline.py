"""Simple pipeline orchestrator.

This module exposes the :func:`run_photometry` function which ties together the
high level steps of the photometry pipeline. The actual implementation of the
template extraction and sparse fitting are delegated to the ``templates`` and
``fit`` modules which will be implemented separately.
"""

from __future__ import annotations

import json
import os
import re
import warnings
import psutil
import h5py
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Sequence
from copy import copy, deepcopy
import logging
import numpy as np
from collections import defaultdict
from collections.abc import Iterator, Sequence as _SequenceABC

from astropy.table import Table
from astropy.wcs import WCS
from astropy.nddata import Cutout2D, block_replicate, block_reduce
from astropy.stats import mad_std
from photutils.aperture import CircularAperture
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.wcs.utils import proj_plane_pixel_scales

from .psf_map import PSFRegionMap
from .utils import as_label_array, bin_factor_from_wcs, downsample_psf, bin_remap
from .templates import EXTEND_MODE_ALIASES, EXTEND_MODES, Templates, Template, _slices_from_bbox
from . import template_schemes
from .fit import FitConfig as _FitConfig
from .scene import generate_scenes

import logging

logger = logging.getLogger(__name__)

memory = lambda: psutil.Process(os.getpid()).memory_info().rss / 1e9


def _fmt_hms(seconds: float) -> str:
    """``1h02m03s`` / ``2m03s`` / ``3.4s`` -- whichever fits the magnitude."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, sec = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{sec:02d}s" if h else f"{m}m{sec:02d}s"


_FROM_DISK = " (from disk)"


@dataclass
class _PhaseTag:
    """Handle yielded by :meth:`Pipeline._phase`.

    A phase that can either do its work or reload the result of an earlier run
    only knows which one it did partway through. :meth:`from_disk` retags it so
    the breakdown never reports a cache hit under the name of the work it stood
    in for.
    """

    name: str

    def from_disk(self) -> None:
        """Mark this phase as having reloaded its product instead of building it."""
        if not self.name.endswith(_FROM_DISK):
            self.name += _FROM_DISK


def human_bytes(n: float, binary: bool = True) -> str:
    """Format a byte count with a unit that keeps it readable.

    Run logs quote sizes spanning kilobytes (one PSF stamp) to tens of
    gigabytes (a full-field stamps file), and a fixed unit makes one end or
    the other unreadable -- "12005.8 MB" is a number nobody parses at a
    glance. Binary units by default, since these are memory and array sizes.

    Args:
        n: Size in bytes.
        binary: Use KiB/MiB/GiB (1024) rather than kB/MB/GB (1000).

    Returns:
        The size and its unit, e.g. ``"11.7 GiB"``.
    """
    step = 1024.0 if binary else 1000.0
    units = ("B", "KiB", "MiB", "GiB", "TiB") if binary else ("B", "kB", "MB", "GB", "TB")
    size = float(n)
    for unit in units[:-1]:
        if abs(size) < step:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= step
    return f"{size:.1f} {units[-1]}"


#: Template pixels written to or read from a stamps file at a time (64 MiB)
_STAMP_RUN = 1 << 24


def _stamp_runs(offset: np.ndarray) -> Iterator[tuple[int, int]]:
    """Runs ``(i, j)`` of consecutive templates with at most ``_STAMP_RUN`` pixels, or one larger template.

    Template ``k`` has the pixels ``offset[k]`` to ``offset[k + 1]`` of its band.
    """
    i = 0
    while i < len(offset) - 1:
        j = max(i + 1, int(np.searchsorted(offset, offset[i] + _STAMP_RUN, side="right")) - 1)
        yield i, j
        i = j


def _ignore_hierarch_warnings() -> None:
    """Install the filter that silences astropy's per-card HIERARCH warning.

    Keywords longer than eight characters -- ``PHOT_UNIT``, ``WEBBSTARFILT``,
    ``APER_DIAM``, ``SHRINK_FACTOR`` and the rest of what an input catalog
    carries in ``Table.meta`` -- round-trip as HIERARCH cards by design.
    Astropy warns once per card, and twice per card once its own warning
    logging has a handler, which at run scale is pure noise.

    The caller is responsible for restoring ``warnings.filters``; use
    :func:`_quiet_hierarch_warnings` unless the filter state is already being
    saved (:meth:`Pipeline.log_run`).
    """
    from astropy.io.fits.verify import VerifyWarning

    warnings.filterwarnings(
        "ignore",
        category=VerifyWarning,
        message=".*a HIERARCH card will be created.*",
    )


@contextmanager
def _quiet_hierarch_warnings():
    """Scoped form of :func:`_ignore_hierarch_warnings` for a write path.

    ``log_run`` filters these for everything it wraps, which since 2026-08-13
    is every CLI invocation. It is not the only way in: a notebook or script
    driving :class:`Pipeline` directly never enters that block, and the filter
    belongs with the writes that provoke the warning in any case.
    """
    with warnings.catch_warnings():
        _ignore_hierarch_warnings()
        yield


# shift-field arrows span this fraction of a scene's template extent, so that
# the outermost samples stay inside the scene rather than sitting on its edge
_SHIFT_SAMPLE_SPREAD = 0.7

#: Host serving the FITSMap viewers, prefixed to a config that gives a bare
#: ``<field>/<release>`` path rather than a full URL. Not tied to any one
#: survey: point ``RunConfig.fitsmap_url`` at another host and it is used
#: as given.
FITSMAP_URL = "https://minerva.colorado.edu"


def _cheb_order_from_coeffs(shifts: Sequence[float] | None) -> int | None:
    """Chebyshev order behind a flat ``[bx | by]`` coefficient vector.

    Inverts ``n_terms(order) = (order+1)(order+2)/2`` on half the vector, and
    returns None when the length matches no order -- which is the signal that
    the coefficients cannot be interpreted, not that the scene has none.
    """
    from .astrometry import n_terms

    if shifts is None or len(shifts) < 2:
        return None
    p = len(shifts) // 2
    order = int(round((np.sqrt(8.0 * p + 1.0) - 3.0) / 2.0))
    return order if order >= 0 and n_terms(order) == p else None


def _scene_flag_astrom(scene: Any) -> int:
    """The scene's ``flag_astrom``: how its astrometric shift ended.

    2 when the post-run field check replaced the shift by the field of the
    scene's neighbors, or by zero in a band without a field
    (:meth:`Pipeline._astrom_field_check`); otherwise the convergence verdict:
    0 converged, 1 not converged (fitted at zero shift), -1 no shift fitted.
    """
    if getattr(scene, "astrom_field_replaced", False):
        return 2
    return -1 if scene.astrom_converged is None else int(not scene.astrom_converged)


def _set_template_shift(templates: Sequence[Template], dx: float, dy: float) -> None:
    """Put templates at the total shift ``(dx, dy)``, whatever they had.

    :meth:`Templates.apply_template_shifts` resamples each template once from
    its pre-shift pixels to the new total, so the result is what the passes
    would have produced had they stopped at ``(dx, dy)``. It raises when those
    pixels have been released (``Pipeline.run`` drops them after the solve).
    """
    for tmpl in templates:
        tmpl.shifted[:] = 0.0
        tmpl.to_shift[:] = (float(dx), float(dy))
    Templates.apply_template_shifts(templates, min_step=0.0)


@dataclass
class PsfConfig:
    """PSF grid selection and stamp settings of a run (the ``psf`` config block).

    Everything that decides *which* ePSF grids a run uses and what the
    delivered stamps look like. Loaded from the ``"psf"`` object of the run
    JSON; unknown keys raise.
    """

    # directory of STDPSF grid files (generated grids are cached here too)
    dir: str = "data/PSF"
    # STDPSF filename regexes, hi-res and lo-res band. The grids carry no field
    # in their names: stpsf takes instrument, detector, filter, OPD date and
    # grid geometry, and no sky position, so a grid is a property of the
    # instrument and the epoch rather than of the field it was built for. The
    # defaults are the MINERVA pair, F444W against F770W; override the filter
    # token for another band.
    pattern_hi: str = r"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4"
    pattern_lo: str = r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4"
    # PSF stamp size in arcsec; None = full native ePSF stamp as generated
    size: float | None = 4.0
    autobuild: bool = True  # generate missing PSF grids with PSFFactory
    # What to do when the exposure list implies epochs that no grid provides
    # and `autobuild` is off (see Pipeline._missing_psf_dates). With autobuild
    # on -- the default -- the missing epochs are simply built and this never
    # applies.
    #   "warn"  - name the missing epochs and fit with the ones that exist
    #   "error" - refuse to run
    #   "off"   - do not look; load whatever matches the pattern
    # Grids themselves carry no provenance: a grid is its detector, filter,
    # epoch and field of view, all of them in its filename, and none of them
    # a function of the rest of the exposure list. Adding a frame to that list
    # leaves every existing grid correct and asks for at most one more.
    provenance: str = "warn"
    # Absolute scale of the PSF stamps, whose sums are the encircled energies
    # that turn fitted amplitudes and aperture fluxes into totals.
    #   "crds" - one factor per band ties the stamps to the encircled-energy
    #            curve of the CRDS aperture corrections, at the largest radius
    #            the reference tabulates inside the stamp (see ee_anchor.py).
    #            The JWST flux calibration is defined with those curves, and
    #            stpsf's own scale depends on the field of view of the grid
    #            for MIRI below 13 micron. A JWST band the reference does not
    #            have is an error; a band of another telescope is left alone,
    #            with a warning.
    #   "none" - use the stamp sums as the grids give them
    ee_anchor: str = "crds"
    # Processes used when building ePSF grids. One (detector, date) grid is an
    # independent job of tens to low hundreds of MB, so this scales with cores
    # rather than with memory. It parallelises within one pattern only: bands
    # of a field share pattern_hi, so two bands building at once still race on
    # the same F444W filenames -- which is why a campaign builds one band of a
    # field first and fans out afterwards (see docs/campaigns.md).
    workers: int = 1
    fov_arcsec: float | None = None  # PSFFactory field of view; None = backend default
    # Which exposure dates get their own grid when autobuilding. "all" (one
    # per unique integer MJD) is the default because the grids are MJD-tagged
    # and looked up by nearest date: collapsing an exposure list that spans
    # years onto one date ("modal") or a few ("cluster") silently discards
    # that. See psf_factory.dates_from_csv for the full set of modes.
    date_mode: str | float = "all"
    # extra Gaussian broadening of the lo-res model PSF (FWHM arcsec);
    # "default" = mock_mosaic.DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC[filter_lo],
    # a number = that value, None = no broadening
    blur_fwhm: float | str | None = "default"
    # Spatially constant PSFs read from image files, for facilities without
    # STDPSF grids or grizli per-frame WCS tables (Roman, Euclid, HST, Spitzer,
    # WISE, ground-based imaging). Each file is a centered stamp in the primary
    # HDU, best with an odd side; its pixel scale comes from a PIXSCALE card (arcsec) or its celestial
    # WCS, and is otherwise taken to be the band's mosaic scale. Stamps on
    # another scale are resampled onto the mosaic grid. The stamp sum is the PSF
    # throughput (encircled energy inside the stamp), so normalize the file to
    # the total flux of a point source. Set both or neither; with both set,
    # csv_hi / csv_lo are not needed and ee_anchor does not apply (it is a JWST
    # CRDS convention).
    file_hi: str | None = None
    file_lo: str | None = None
    # How the mosaics were drizzled: the pixfrac and the drizzle kernel, which
    # set the width of the model PSFs. None reads the PIXFRAC and KERNEL cards
    # of sci_hi / sci_lo; a value here goes before the card. With neither, the
    # run stops: nothing is assumed.
    pixfrac_hi: float | None = None
    pixfrac_lo: float | None = None
    driz_kernel_hi: str | None = None
    driz_kernel_lo: str | None = None


@dataclass
class RunConfig:
    """Config-file inputs for one filter fit (one hi-res + one lo-res band).

    Loaded from JSON (``#``-comment lines allowed) via :meth:`from_json` and
    consumed by :meth:`Pipeline.from_config`. Unknown keys raise, so typos
    fail loudly.
    """

    # run label; prefixes every output file
    name: str
    # output directory: products + psf/kernel geojson caches (never inputs)
    out_dir: str
    # --- inputs -----------------------------------------------------------
    sci_hi: str  # high-resolution template image (FITS)
    segmap: str  # segmentation map on the hi-res grid (labels = catalog ids)
    catalog: str  # source catalog with id, x, y (hi-res pixels), ra, dec
    sci_lo: str  # low-resolution science mosaic to fit
    wht_lo: str  # low-resolution noise map: inverse variance or rms, see wht_lo_kind
    # per-frame WCS csv of the hi-res / lo-res mosaic (grizli _wcs.csv), which
    # drives the drizzled JWST PSFs; not needed with psf.file_hi / psf.file_lo
    csv_hi: str | None = None
    csv_lo: str | None = None
    # High-resolution weight map: the detection-band counterpart of wht_lo, and
    # what turns the detection image into a calibrated inverse variance. Every
    # run must have one, so the path is resolved (and its absence raised) on
    # every run; the pixels are read only when the selected extend_mode uses
    # them, since a full-field hi-res weight map costs as much memory as the
    # mosaic itself. None means "derive from sci_hi by the standard
    # '_sci' -> '_wht' naming" (see :meth:`Pipeline.resolve_wht_hi`).
    wht_hi: str | None = None
    # What the pixels of wht_lo are. "ivar": an inverse variance (or any map
    # proportional to one). "rms": a 1-sigma noise map in the science units,
    # read as 1/rms**2 (weight 0 where rms is not finite or not positive).
    # MIRI mosaics need "rms" with their full noise map: the WHT extension
    # of jwst resample is 1/VAR_RNOISE (read noise only, header RESWHT =
    # ivm), whose ratio to the real inverse variance changes with each
    # program's sky-to-read-noise ratio, and get_bg_and_ivar's single scale
    # cannot follow that (errors off by up to 4x between programs; MINERVA
    # COSMOS F770W, Abell 2744 F770W program 4530).
    wht_lo_kind: str = "ivar"
    # --- PSFs -------------------------------------------------------------
    # Lo-res filter name, e.g. "f770w" (blur lookup, plot labels). Fallback
    # only: `Pipeline._filter_lo` reads the FILTER card of `sci_lo` first,
    # since the mosaic header cannot disagree with the pixels being fitted.
    # Set this for a mosaic whose header carries no filter, or to override one
    # that carries the wrong one.
    filter_lo: str = ""
    # Grid selection and stamp settings; a plain dict in the JSON is coerced
    # to a PsfConfig by __post_init__.
    psf: PsfConfig = field(default_factory=PsfConfig)
    # --- templates --------------------------------------------------------
    # The template build scheme is selected by ``fit["extend_mode"]``
    # (FitConfig.extend_mode): 'default' -> 'psf_wings'. Without an extension
    # the total flux is biased low, badly so for faint sources.
    # --- preprocessing ----------------------------------------------------
    # In-memory saturated-star repair at load time: fill wht=0 cores in
    # sci_hi/wht_hi with the fitted PSF model and flag the star-dominated
    # segments in the catalog (FLAG_SATURATED_TMPL group ids; one scene per
    # star). Nothing on disk changes; diagnostics go to out_dir/repaired/.
    repair_saturated: bool = False
    # extra kwargs for mophongo.repair.repair_in_memory (e.g. min_buffer_snr,
    # flux_frac, min_snr, stamp_npix)
    repair_kwargs: dict[str, Any] = field(default_factory=dict)
    # Large-FOV STDPSF pattern for the repair's halo model (full halo +
    # diffraction spikes, so segments far from the core can be flagged).
    # Empty (default) derives '{prefix}_{det}_{filt}_MJD\d+_FOV30_GRID1_OS4'
    # from psf.pattern_hi and, with psf.autobuild, generates the grids once
    # (~minutes; cached in psf.dir). The core fit always keeps the
    # MJD-matched psf.pattern_hi ePSFs; the halo model is grafted outside
    # their support.
    repair_psf_pattern: str = ""
    # Reuse a previous run's repair from the cache file when its recorded
    # inputs (sci_hi/wht_hi/segmap/catalog paths + mtimes, patterns,
    # repair_kwargs, REPAIR_CACHE_VERSION) match;
    # the PSF fit is then skipped and the cached pixel patches and catalog
    # flags are applied instead.
    repair_reuse: bool = True
    # Cache location. Relative paths resolve against out_dir (never the
    # CWD); a directory-valued path gets "repair_cache.fits" appended. The
    # repair depends only on detection-side inputs, so the default ".."
    # (= <out_dir>/../repair_cache.fits) is shared by every band whose
    # out_dir sits in the same field directory: band 1 fits, bands 2..N
    # reload. Set None for a per-run cache in out_dir/repaired/.
    repair_cache_path: str | None = ".."
    bg_filter_sigma: float = 64.0  # get_bg_and_ivar background filter
    # How often get_bg_and_ivar makes its source mask again on the lo-res image
    # minus the background, to release the high end of a sky gradient. 0: one mask.
    bg_mask_passes: int = 0
    footprint_filter: bool = True  # keep only sources with wht_lo > 0
    # Trial patch for fast iteration: ``{"center": [ra, dec], "radius": 1.5}``
    # (degrees, arcmin), optionally ``"margin"`` in arcsec. ``None`` = full
    # field. When set, only the patch is read off disk and only sources inside
    # ``radius`` are fitted, but every array keeps its full-frame shape so
    # pixel coordinates, slices and WCS are unchanged.
    #
    # The margin covers what reaches outside the patch: PSF support (half of
    # ``psf.size`` — 4" for production and canfar runs, 8" for the verification
    # runs), template stamps and convolution wings. The 60" default clears
    # both by a wide margin and still reads a few per cent of a mosaic.
    #
    # A trial run is not a subset of a production run: the background and the
    # ivar calibration are measured on the patch, so ``sigma_true`` and hence
    # the flux errors differ from a full-field run. Use it to iterate, not to
    # produce release numbers.
    trial: dict[str, Any] | None = None
    # FITSMap root for the scene-catalog `minerva_link` column, as a full URL:
    # "https://minerva.colorado.edu/cosmos" or ".../uds/DR0". Fields do not
    # agree on whether a release is part of the path, so the config states the
    # root rather than the code assembling one from the field name. A bare
    # `<field>/<release>` is accepted and gets FITSMAP_URL in front. None or ""
    # drops the column, because a guessed link is worse than no link.
    #
    # This was `minerva_viewer` beside a `minerva_release` that nothing read:
    # the release is already part of the path when a field wants one, so the
    # second field could only ever disagree with the first.
    fitsmap_url: str | None = None
    # --- fitting ----------------------------------------------------------
    # FitConfig kwargs. One default differs from FitConfig's: ``fit_sky`` is on, so a
    # run fits its sky per scene. ``"fit_sky": false`` subtracts the smooth background
    # map of get_bg_and_ivar instead, as every run before 2026-12-24 did.
    fit: dict[str, Any] = field(default_factory=dict)
    scene_plots: bool = True  # write per-scene diagnostic PNGs
    # Cap on how many of those PNGs get written. A full field solves ~1600
    # scenes, and rendering all of them costs the better part of an hour and
    # several GB, for a set nobody opens. The cap keeps the scenes worth
    # looking at: half by worst reduced chi2, half by largest astrometric
    # systematic floor. 0 or negative writes every scene.
    scene_plots_max: int = 200
    # per-source stamps FITS: tmpl_hi/tmpl_lo at native sizes + per-source PSF
    # region keys (PSF stamps stay in the cached <name>_psf_*.geojson maps)
    save_stamps: bool = True

    def __post_init__(self) -> None:
        """Coerce a JSON ``psf`` object into a :class:`PsfConfig`; check ``wht_lo_kind``."""
        if self.wht_lo_kind not in WEIGHT_KINDS:
            raise ValueError(
                f"wht_lo_kind must be one of {WEIGHT_KINDS}, not {self.wht_lo_kind!r}"
            )
        if isinstance(self.psf, dict):
            known = {f.name for f in fields(PsfConfig)}
            unknown = set(self.psf) - known
            if unknown:
                raise ValueError(f"unknown psf config keys: {sorted(unknown)}")
            self.psf = PsfConfig(**self.psf)
        self.fit = {"fit_sky": True, **self.fit}
        # Check the fit block now: it is first used at the end of load_data,
        # after the PSF maps, the kernels and the mosaic reads of a run.
        _FitConfig(**self.fit)
        files = (self.psf.file_hi, self.psf.file_lo)
        if any(files) and not all(files):
            raise ValueError("psf.file_hi and psf.file_lo go together: set both or neither")
        if not all(files) and (not self.csv_hi or not self.csv_lo):
            raise ValueError(
                "csv_hi and csv_lo (per-frame WCS tables for the drizzled JWST PSFs) are "
                "required unless psf.file_hi and psf.file_lo give the PSFs as image files"
            )

    @property
    def image_psfs(self) -> bool:
        """True when the PSFs come from ``psf.file_hi`` / ``psf.file_lo`` image files."""
        return bool(self.psf.file_hi and self.psf.file_lo)

    @classmethod
    def from_json(cls, path: str | Path) -> "RunConfig":
        """Load a config from JSON; ``#``-comment lines are stripped."""
        text = Path(path).read_text()
        clean = "\n".join(
            ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
        )
        data = json.loads(clean)
        known = {f.name for f in fields(cls)}
        renamed = {"minerva_viewer": "fitsmap_url"}
        for was, now in renamed.items():
            if was in data:
                # `minerva_release` never had a reader, so it is dropped rather
                # than migrated; the release belongs in the URL path.
                data.setdefault(now, data.pop(was))
        data.pop("minerva_release", None)

        legacy = {"r_trial", "trial_center"} & set(data)
        if legacy:
            raise ValueError(
                f"{sorted(legacy)} were replaced by a single `trial` field: "
                'trial={"center": [ra, dec], "radius": <arcmin>}. '
                "Regenerate the config (examples/make_minerva_configs.py) or "
                "edit it by hand."
            )
        # The flat psf_* keys moved into a `psf` block, mirroring `fit`, and
        # expect_frames was dropped: it asserted the row counts of the very
        # csvs the run reads, so it only ever fired when the exposure list
        # changed, which is when a run wants the new frames rather than a
        # raise.
        moved = {
            "psf_dir": "dir", "pattern_hi": "pattern_hi",
            "pattern_lo": "pattern_lo", "psf_size": "size",
            "psf_autobuild": "autobuild", "psf_provenance": "provenance",
            "psf_workers": "workers", "psf_fov_arcsec": "fov_arcsec",
            "psf_date_mode": "date_mode", "psf_blur_fwhm": "blur_fwhm",
        }
        flat = set(moved) & set(data)
        if flat or "expect_frames" in data:
            nested = ", ".join(f'"{moved[k]}"' for k in sorted(flat)) or "..."
            raise ValueError(
                f"{sorted(flat | ({'expect_frames'} & set(data)))} are no "
                'longer top-level config keys: the psf settings live in a '
                f'"psf" block ({{{nested}}}) and expect_frames was removed. '
                "Regenerate the config (examples/make_minerva_configs.py) or "
                "edit it by hand."
            )
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_json(self, path: str | Path) -> None:
        from dataclasses import asdict

        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    def trial_geometry(self) -> tuple[tuple[float, float], float, float] | None:
        """``((ra, dec), radius_arcmin, margin_arcsec)``, or None for a full run.

        Raises:
            ValueError: ``trial`` is set but incomplete.
        """
        if not self.trial:
            return None
        unknown = set(self.trial) - {"center", "radius", "margin"}
        if unknown:
            raise ValueError(f"unknown trial keys: {sorted(unknown)}")
        center = self.trial.get("center")
        radius = float(self.trial.get("radius") or 0.0)
        margin = float(self.trial.get("margin", 60.0))
        if radius <= 0:
            return None
        if center is None or len(center) != 2:
            raise ValueError(
                'trial needs {"center": [ra, dec], "radius": <arcmin>}; '
                f"got center={center!r}"
            )
        return (float(center[0]), float(center[1])), radius, margin


def _check_nested_grids(
    wcs_hi: WCS, shape_hi: tuple[int, int], wcs_lo: WCS, shape_lo: tuple[int, int],
) -> None:
    """Raise unless the lo-res mosaic is the hi-res grid binned from its origin.

    The fit pairs lo-res pixel ``(i, j)`` with hi-res pixels ``(k i .. k i + k -
    1, k j .. k j + k - 1)`` by the pixel-scale ratio alone, and reads no WCS
    offset between the mosaics. A lo-res mosaic on any other grid, even one
    whose pixel edges line up with the hi-res ones, is fitted against the
    wrong part of the sky without an error: bright sources come out near zero
    and their flux lands on whatever templates sit under it. Refusing here is
    what turns that into a message.

    The line is drawn at the pairing, not at the WCS: an offset under
    ``_NEST_TOL`` hi-res pixels leaves every lo-res pixel paired with the right
    block and is an astrometric offset, which the fit solves for. It is logged
    and accepted.

    Raises:
        ValueError: the lo-res origin or far corner is ``_NEST_TOL`` hi-res
            pixels or more from the hi-res one, or the shapes are not in the
            ratio of the pixel scales.
    """
    k = bin_factor_from_wcs(wcs_hi, wcs_lo)
    # lower-left corner of lo-res pixel (0, 0), as a hi-res pixel-edge offset
    ra, dec = wcs_lo.all_pix2world([[-0.5, -0.5]], 0)[0]
    x, y = wcs_hi.all_world2pix([[ra, dec]], 0)[0]
    off = (float(x) + 0.5, float(y) + 0.5)
    worst = max(abs(off[0]), abs(off[1]))
    # upper-right corner of the last lo-res pixel: a rotation, a scale that
    # differs on the second axis or another projection keeps the first corner
    # and the shape, and shows only here
    ra, dec = wcs_lo.all_pix2world([[shape_lo[1] - 0.5, shape_lo[0] - 0.5]], 0)[0]
    x, y = wcs_hi.all_world2pix([[ra, dec]], 0)[0]
    far = (float(x) - (shape_hi[1] - 0.5), float(y) - (shape_hi[0] - 0.5))
    want = (shape_lo[0] * k, shape_lo[1] * k)
    if (worst >= _NEST_TOL or max(abs(far[0]), abs(far[1])) >= _NEST_TOL
            or tuple(shape_hi) != want):
        raise ValueError(
            f"sci_lo is not sci_hi binned by {k} from a common origin: its "
            f"first pixel starts {off[0]:+.2f}, {off[1]:+.2f} hi-res pixels "
            f"(x, y) from the first hi-res pixel, its last pixel ends "
            f"{far[0]:+.2f}, {far[1]:+.2f} from the last hi-res pixel, "
            f"and its shape {shape_lo} "
            f"times {k} is {want} against {tuple(shape_hi)}. The fit reads no "
            "offset between the two mosaics, so put them on one nested pair "
            "of grids first (crop or pad, without resampling)."
        )
    if worst > 0.05:
        logger.warning(
            "sci_lo starts %+.2f, %+.2f hi-res pixels (x, y) from the sci_hi "
            "origin: the pixel pairing is right, and the fit treats the rest "
            "as an astrometric offset", off[0], off[1],
        )


#: Largest offset, in hi-res pixels, between the lo-res and hi-res origins that
#: still pairs every lo-res pixel with its own block of hi-res pixels. Under one
#: pixel, with margin for a header written to a few decimals.
_NEST_TOL = 0.75


def _check_map_grid(key: str, path: str | Path, ref_key: str, wcs_ref: WCS) -> None:
    """Raise unless a segmentation or weight map has the shape of its mosaic.

    The maps are used by array index. Where the shapes agree but the map's own
    header places its corners more than half a pixel away, warn: the header may
    be the wrong part.

    Args:
        key: Config key of the map, for the message.
        path: The map; its first 2-D HDU is the one :func:`_read_image` takes.
        ref_key: Config key of the mosaic it belongs to.
        wcs_ref: WCS of that mosaic, with its ``array_shape``.

    Raises:
        ValueError: the shapes differ.
    """
    from astropy.io import fits

    with fits.open(path, memmap=True) as hdul:
        header = next((h.header for h in hdul if int(h.header.get("NAXIS", 0)) == 2), None)
    if header is None:
        raise ValueError(f"{key}: no 2-D image HDU in {path}")
    ny, nx = int(header["NAXIS2"]), int(header["NAXIS1"])
    if (ny, nx) != tuple(wcs_ref.array_shape):
        raise ValueError(
            f"{key}: {path} has {ny} x {nx} pixels (rows x columns), {ref_key} has "
            f"{wcs_ref.array_shape[0]} x {wcs_ref.array_shape[1]}. The map is used by pixel "
            "index, so it must be on the grid of its mosaic."
        )
    wcs = WCS(header)
    if not (wcs.has_celestial and wcs_ref.has_celestial):
        return
    corners = np.array([[0.0, 0.0], [nx - 1.0, ny - 1.0]])
    off = np.abs(wcs_ref.wcs_world2pix(wcs.wcs_pix2world(corners, 0), 0) - corners).max()
    if not off <= 0.5:
        logger.warning(
            "%s %s: its WCS is %.1f pixels off that of %s at a corner; the map is used by pixel "
            "index and its WCS is ignored, so check that it was made for this mosaic",
            key, Path(path).name, off, ref_key,
        )


def _trial_pixel_box(
    wcs: WCS, shape: tuple[int, int], center: tuple[float, float],
    radius_arcmin: float, margin_arcsec: float,
) -> tuple[int, int, int, int]:
    """Pixel ``(y0, y1, x0, x1)`` of the trial patch, clipped to ``shape``.

    The margin covers what reaches outside the patch: PSF support, template
    stamps and convolution wings. Sources are still selected on ``radius``;
    the margin only widens the pixels that are read.
    """
    scale = float(proj_plane_pixel_scales(wcs)[0]) * 3600.0  # arcsec / pixel
    x, y = wcs.all_world2pix(center[0], center[1], 0)
    half = (radius_arcmin * 60.0 + margin_arcsec) / scale
    y0 = max(0, int(np.floor(float(y) - half)))
    y1 = min(int(shape[0]), int(np.ceil(float(y) + half)) + 1)
    x0 = max(0, int(np.floor(float(x) - half)))
    x1 = min(int(shape[1]), int(np.ceil(float(x) + half)) + 1)
    if y0 >= y1 or x0 >= x1:
        raise ValueError(
            f"trial patch at {center} falls outside the image ({shape})"
        )
    return y0, y1, x0, x1


def _box_slice(box: tuple[int, int, int, int] | None) -> tuple[slice, slice]:
    """``box`` as a 2-D slice, or the whole array when there is no box.

    Basic slicing gives a *view*, so writing through it edits the parent
    array in place and touches only the box's pages.
    """
    if box is None:
        return (slice(None), slice(None))
    y0, y1, x0, x1 = box
    return (slice(y0, y1), slice(x0, x1))


def _upsample_boxed(
    image: np.ndarray,
    weight: np.ndarray | None,
    factor: int,
    box: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``_upsample_flux_conserving_image_and_ivar`` over ``box`` only.

    The upsampled arrays are full-size on the reference grid, so pixel
    coordinates are unchanged, but only the box is replicated and written.
    On a trial patch the alternative is materialising the whole reference
    grid (876 Mpx = 3.5 GB per array for a MINERVA mosaic) to hold data that
    was never read.
    """
    k = int(factor)
    if box is None:
        return _upsample_flux_conserving_image_and_ivar(image, weight, k)

    y0, y1, x0, x1 = box
    sub_img, sub_wht = _upsample_flux_conserving_image_and_ivar(
        image[y0:y1, x0:x1], None if weight is None else weight[y0:y1, x0:x1], k
    )
    shape_hi = (image.shape[0] * k, image.shape[1] * k)
    hi_sl = (slice(y0 * k, y1 * k), slice(x0 * k, x1 * k))
    image_hi = np.zeros(shape_hi, dtype=sub_img.dtype)
    image_hi[hi_sl] = sub_img
    weight_hi = None
    if sub_wht is not None:
        weight_hi = np.zeros(shape_hi, dtype=sub_wht.dtype)
        weight_hi[hi_sl] = sub_wht
    return image_hi, weight_hi


def _read_image(path: str | Path, box: tuple[int, int, int, int] | None = None):
    """Read a 2-D image, optionally only the pixels inside ``box``.

    With a box, ``hdu.section`` reads just those rows off disk and the result
    is placed into a full-shape array. Untouched pages of that array are never
    faulted in, so it costs the box in resident memory while every pixel
    coordinate, slice and WCS in the pipeline keeps its full-frame meaning.
    """
    from astropy.io import fits

    # memmap left at astropy's default: plain images are still memory-mapped,
    # while scaled ones (BZERO/BSCALE/BLANK, e.g. uint16/uint32 label maps) are
    # read into memory. An explicit memmap=True makes astropy refuse those.
    with fits.open(path) as hdul:
        idx = next(
            (i for i, h in enumerate(hdul) if int(h.header.get("NAXIS", 0)) == 2),
            None,
        )
        if idx is None:
            raise ValueError(f"no 2-D image HDU in {path}")
        hdu = hdul[idx]
        shape = (int(hdu.header["NAXIS2"]), int(hdu.header["NAXIS1"]))
        if box is None:
            return np.asarray(hdu.data)
        y0, y1, x0, x1 = box
        sub = np.asarray(hdu.section[y0:y1, x0:x1])
        full = np.zeros(shape, dtype=sub.dtype)
        full[y0:y1, x0:x1] = sub
        return full


#: The pixel conventions ``RunConfig.wht_lo_kind`` accepts.
WEIGHT_KINDS = ("ivar", "rms")


def ivar_from_rms(rms: np.ndarray) -> np.ndarray:
    """Inverse variance 1/rms**2 of a 1-sigma noise map, 0 where rms is not finite or not positive.

    Returns float32, the dtype the weight maps are read in. Zero is "no data"
    for every consumer of the weight (footprint filter, fit, errors), so an
    uncovered pixel, which noise maps mark with 0 or NaN, stays uncovered.
    """
    rms = np.asarray(rms, dtype=np.float32)
    good = np.isfinite(rms) & (rms > 0)
    out = np.zeros(rms.shape, dtype=np.float32)
    np.divide(1.0, np.square(rms, where=good), out=out, where=good)
    return out


def _read_weight(path: str | Path, box: tuple[int, int, int, int] | None = None,
                 kind: str = "ivar") -> np.ndarray:
    """Read a weight map as an inverse variance; ``kind="rms"`` converts a noise map.

    See ``RunConfig.wht_lo_kind``. Outside ``box`` the array is zero either
    way, which reads as no coverage.
    """
    if kind not in WEIGHT_KINDS:
        raise ValueError(f"weight kind must be one of {WEIGHT_KINDS}, not {kind!r}")
    data = _read_image(path, box)
    return ivar_from_rms(data) if kind == "rms" else data


def _apply_repair_patches(
    patches: Table, sci: np.ndarray, segmap: np.ndarray
) -> None:
    """Write a repair patch table's sci/segmap pixels into ``sci``/``segmap``.

    Shared by the cache-reuse path and the fresh-repair path so both end up
    with the same representation: the original mosaics, patched in place over
    the saturated cores only.
    """
    yy = np.asarray(patches["y"])
    xx = np.asarray(patches["x"])
    sci[yy, xx] = np.asarray(patches["sci"], sci.dtype)
    segmap[yy, xx] = np.asarray(patches["seg"], segmap.dtype)


def _upsample_flux_conserving_image_and_ivar(
    image: np.ndarray,
    weight: np.ndarray | None,
    factor: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Upsample a low-res image and inverse variance onto the reference grid.

    Flux-conserving block replication divides each native pixel value across
    ``factor**2`` subpixels. To preserve the native chi-square on that
    replicated basis, per-subpixel inverse variance must be multiplied by
    ``factor**2``. Do not use the flux-conserving default for weights.
    """
    k = int(factor)
    # conserve_sum=True divides by k**2 in float64, so on a full field it
    # builds a 7 GB intermediate to deliver a 3.5 GB float32 array. Replicate
    # without it (float32 in, float32 out) and do the same division in place;
    # dividing by an integer square is exact in binary floating point.
    image_hi = block_replicate(image, k, conserve_sum=False).astype(np.float32, copy=False)
    image_hi /= np.float32(k * k)
    weight_hi = None
    if weight is not None:
        weight_hi = block_replicate(weight, k, conserve_sum=False).astype(np.float32, copy=False)
        weight_hi *= np.float32(k * k)
    return image_hi, weight_hi


# should support PSFRegionMap as well, like in template.convolve_templates
#   ra, dec = tmpl.wcs.wcs_pix2world(x, y, 0)
# else:
#     ra, dec = x, y
# kern = kernel.get_psf(ra, dec)


def _extract_psf_at(tmpl: Template, psf: np.ndarray | PSFRegionMap) -> np.ndarray:
    """Return a PSF stamp matching the template size.

    Parameters
    ----------
    tmpl : Template
        Template object providing position and size information
    psf : np.ndarray or PSFRegionMap
        Either a static PSF array or a PSFRegionMap for spatially varying PSFs

    Returns
    -------
    np.ndarray
        PSF stamp normalized to sum=1, matching template size
    """
    from scipy.ndimage import shift

    # Get the PSF array - either directly or via lookup
    if isinstance(psf, PSFRegionMap):
        # Look up PSF at template position
        x, y = tmpl.input_position_original
        w_lookup = tmpl.wcs_original if getattr(tmpl, "wcs_original", None) is not None else tmpl.wcs
        if w_lookup is not None:
            ra, dec = w_lookup.wcs_pix2world(x, y, 0)
        else:
            ra, dec = x, y
        psf_array = psf.get_psf(ra, dec)
        if psf_array is None:
            raise ValueError(f"No PSF found at position ({ra}, {dec})")
    else:
        # Use static PSF array
        psf_array = psf

    ny, nx = tmpl.data.shape
    cx_psf, cy_psf = psf_array.shape[1] // 2, psf_array.shape[0] // 2

    xc, yc = tmpl.input_position_cutout
    dx = xc - (nx // 2)
    dy = yc - (ny // 2)

    shifted = shift(psf_array, shift=(dy, dx), order=3, mode="constant", cval=0.0, prefilter=False)
    cut = Cutout2D(
        shifted,
        (cx_psf, cy_psf),
        tmpl.data.shape,
        mode="partial",
        fill_value=0.0,
    )
    stamp = cut.data.copy()
    s = stamp.sum()
    if s > 0:
        stamp /= s
    return stamp


def normalize(arr: np.ndarray) -> np.ndarray:
    """Return ``arr`` scaled to unit sum, leaving non-positive sums untouched.

    Separates PSF *shape* from PSF *throughput*: the caller keeps the native
    stamp sum as metadata and passes the shape on to kernel construction.
    """
    a = np.asarray(arr, dtype=float)
    s = float(np.nansum(a))
    return a / s if np.isfinite(s) and s > 0.0 else a


_PSF_PATTERN_RE = re.compile(
    r"^(?P<prefix>[A-Za-z0-9+-]+)_(?P<det>.+?)_(?P<filt>[Ff]\d+[A-Za-z]*)"
    r"(?P<mjd>_MJD[^_]+)?(?:_FOV(?P<fov>\d+))?_GRID(?P<n>\d+)_(?P<samp>OS\d+|DET)$"
)


def _psf_factory_kwargs(pattern: str) -> dict[str, Any]:
    """Recover PSFFactory settings from an STDPSF filename pattern.

    The pattern is what the loader searches with, so deriving the generator
    settings from it is what guarantees the generated files are found again.
    ``PSFFactory.filename`` builds
    ``{prefix}_{DET}_{FILT}[_MJD{int}]_GRID{N}_{OS4|DET}.fits``; the detector is
    left to the factory, which decodes it per exposure from the CSV.
    """
    m = _PSF_PATTERN_RE.match(pattern.strip())
    if m is None:
        raise ValueError(
            f"cannot derive PSFFactory settings from pattern {pattern!r}; "
            "expected {prefix}_{DET}_{FILT}[_MJD..]_GRID{N}_{OS4|DET}"
        )
    samp = m.group("samp")
    return {
        "prefix": m.group("prefix"),
        "num_psfs": int(m.group("n")),
        "oversample": 4 if samp == "DET" else int(samp[2:]),
        "use_detsampled_psf": samp == "DET",
        "include_mjd": m.group("mjd") is not None,
        # FOV token (e.g. _FOV30 on the large halo grids): generate at
        # that field of view and keep the token in the saved filenames.
        **(
            {"fov_arcsec": float(m.group("fov")), "include_fov": True}
            if m.group("fov") is not None else {}
        ),
    }


# Where build_kernels got the PSF pair it matched.  Stamped on the kernel map
# and required of a cached one, so a map built by the older path -- which
# re-drizzled both bands at the overlay centroids -- is rebuilt rather than
# silently reused. "lo-on-detection-grid": the lo-res stamps are drizzled onto
# the detection grid, so a kernel matched to lo-res-grid stamps is rebuilt too.
_KERNEL_PSF_SOURCE = "region-map-index, lo-on-detection-grid"

# Version of what the saturation-repair cache holds, recorded in its key by
# Pipeline._repair_provenance. Bump it whenever saturate.py, repair_in_memory
# or the FLAG_SATURATED_* flagging change their output, so caches written by
# the older code are rebuilt instead of replayed. Caches from before this key
# existed count as version 1.
REPAIR_CACHE_VERSION = "3"


def _stamp_provenance(prm: PSFRegionMap, **fields: Any) -> None:
    """Record on a region map what produced it, as geojson-round-tripping columns."""
    for key, value in fields.items():
        prm.regions[key] = value


def _provenance(prm: PSFRegionMap, key: str) -> Any:
    """Read one provenance field back, or None when the map predates it."""
    if key not in prm.regions.columns or not len(prm.regions):
        return None
    return prm.regions[key].iloc[0]


def _provenance_matches(prm: PSFRegionMap, want: dict[str, Any]) -> str | None:
    """Return the first field that disagrees with *want*, or None if all match."""
    for key, value in want.items():
        got = _provenance(prm, key)
        if got is None:
            return key
        if isinstance(value, float):
            if not np.isclose(float(got), value, rtol=0, atol=1e-9):
                return key
        elif str(got) != str(value):
            return key
    return None


def _kernel_misfit(prm_hi: PSFRegionMap, prm_lo: PSFRegionMap, prm_kern: PSFRegionMap,
                   tol: float = 0.1) -> str | None:
    """Say why a kernel map cannot belong to a pair of PSF maps, or None when it can.

    Convolves the hi-res PSF of the first region with its kernel and fits the
    lo-res PSF with the result, as the fit does with a point source. The right
    kernel returns the flux to 1%. A kernel matched to stamps read at half their
    pixel scale, which the provenance columns do not show, returns about half.

    Args:
        prm_hi, prm_lo: PSF maps, each with the pixel scale of its stamps.
        prm_kern: Kernel map on their overlay, on the hi-res pixel grid.
        tol: Largest accepted flux error of the point source.
    """
    from . import utils

    if any(p.psfs is None or not len(p.psfs) for p in (prm_hi, prm_lo, prm_kern)):
        return "the kernel map or a PSF map carries no stamps"
    keys = [prm_kern.regions[c].to_numpy(dtype=int) if c in prm_kern.regions else None
            for c in ("psf_key_1", "psf_key_2")]
    if any(k is None or k.max() >= len(p.psfs) for k, p in zip(keys, (prm_hi, prm_lo))):
        return "its regions are not the overlay of these PSF maps"
    hi, lo = (np.asarray(p.psfs[k[0]], dtype=float) for k, p in zip(keys, (prm_hi, prm_lo)))
    ratio = round(prm_lo.pscale / prm_hi.pscale)
    if ratio > 1:
        lo = utils.resize_flux_conserving_inter_cubic(lo, ratio)
    shape = tuple(np.maximum(hi.shape, lo.shape))
    model = normalize(utils.convolve2d(utils.pad_to_shape(hi, shape), np.asarray(prm_kern.psfs[0], float)))
    flux = float((normalize(utils.pad_to_shape(lo, shape)) * model).sum() / (model * model).sum())
    if abs(flux - 1.0) > tol:
        return f"with it a point source gets {flux:.2f} of its flux"
    return None


def _anchor_psf_map(prm: PSFRegionMap, pattern: str, mode: str, label: str) -> bool:
    """Put the stamps of a PSF map on the absolute scale ``psf.ee_anchor`` asks for.

    The factor applied is recorded on the map (``ee_scale``), so the scale the
    grids gave can be recovered, and a map is measured again on every load: a
    map that is already on the reference is left as it is, one from before the
    anchor existed is scaled, and one scaled under another setting is undone
    first.

    Args:
        prm: Map with its stamps; changed in place.
        pattern: STDPSF grid pattern of the band, which names instrument and filter.
        mode: ``"crds"`` or ``"none"``.
        label: Band label for the log.

    Returns:
        True when the stamps were changed.
    """
    from . import ee_anchor

    if mode not in ("crds", "none"):
        raise ValueError(f"psf.ee_anchor must be 'crds' or 'none'; got {mode!r}")
    have = _provenance(prm, "ee_anchor")
    have = "none" if have is None else str(have)
    applied = float(_provenance(prm, "ee_scale")) if have != "none" else 1.0
    target = ee_anchor.band_from_pattern(pattern) if mode == "crds" else None
    if mode == "crds" and target is None:
        logger.warning(
            "%s: PSF pattern %r names no JWST band, so its stamps are not tied to an "
            "encircled-energy reference; their sums are used as the grids give them",
            label, pattern,
        )
    if target is None:
        if have != "none":
            prm.psfs = (np.asarray(prm.psfs, dtype=float) / applied).astype(np.float32)
            logger.info("%s: encircled-energy anchor removed, stamps divided by %.5f", label, applied)
        _stamp_provenance(prm, ee_anchor="none", ee_scale=1.0, ee_radius=np.nan,
                          ee_value=np.nan, ee_file="")
        return have != "none"

    raw = np.asarray(prm.psfs, dtype=float) / applied
    anchor = ee_anchor.measure_anchor(raw, prm.pscale, *target)
    if (have == "crds" and np.isclose(applied, anchor.scale, rtol=1e-5, atol=0)
            and str(_provenance(prm, "ee_file")) == anchor.reference):
        return False
    prm.psfs = (raw * anchor.scale).astype(np.float32)
    _stamp_provenance(prm, ee_anchor="crds", ee_scale=anchor.scale, ee_radius=anchor.radius,
                      ee_value=anchor.ee_ref, ee_file=anchor.reference)
    logger.info(
        "%s: PSF stamps tied to the %s %s encircled energy of %s, %.4f inside %.3f arcsec: "
        "the stamps held %.4f there (scatter %.2f%% over %d stamps), factor %.4f; "
        "largest difference at another reference radius %+.2f%% at %.3f arcsec",
        label, anchor.instrument, anchor.band, anchor.reference, anchor.ee_ref, anchor.radius,
        anchor.ee_stamp, 100 * anchor.scatter, anchor.n_stamps, anchor.scale,
        100 * anchor.shape_dev, anchor.shape_radius,
    )
    if abs(anchor.shape_dev) > ee_anchor.SHAPE_TOLERANCE:
        logger.warning(
            "%s: the stamps and the reference curve differ in shape by %+.1f%% at %.3f arcsec; "
            "the factor depends on the anchor radius by about that much",
            label, 100 * anchor.shape_dev, anchor.shape_radius,
        )
    if abs(anchor.scale - 1.0) > ee_anchor.SCALE_TOLERANCE:
        logger.warning(
            "%s: the encircled-energy factor %.3f is far from 1; check the PSF grids", label, anchor.scale,
        )
    return True


def _record_ee_anchor(cat: Table, psf: np.ndarray | PSFRegionMap | None, idx: int) -> None:
    """Write the encircled-energy anchor of a band's PSF map into ``cat.meta`` (band ``idx``)."""
    if not isinstance(psf, PSFRegionMap):
        return
    mode = _provenance(psf, "ee_anchor")
    if mode is None:
        return
    cat.meta[f"EEANC{idx}"] = (str(mode), "absolute scale of the PSF stamps (psf.ee_anchor)")
    if str(mode) == "none":
        return
    cat.meta[f"EESCL{idx}"] = (float(_provenance(psf, "ee_scale")), "factor applied to the PSF stamps")
    cat.meta[f"EERAD{idx}"] = (float(_provenance(psf, "ee_radius")), "anchor radius [arcsec]")
    cat.meta[f"EEVAL{idx}"] = (float(_provenance(psf, "ee_value")),
                               f"reference encircled energy within EERAD{idx}")
    cat.meta[f"EEREF{idx}"] = (str(_provenance(psf, "ee_file")), "encircled-energy reference")


class _ModelImages(_SequenceABC):
    """Lazy ``image - residual`` per fitted band, in place of a stored list.

    The model image is fully determined by two arrays the run already keeps,
    so storing it as well costs a third full-field array per band (3.5 GB on a
    MINERVA mosaic) for a value nothing in the fit reads -- only the
    diagnostics do. Those index this exactly like the list it replaces; the
    band asked for last is cached, so a per-source loop subtracts the mosaic
    once rather than once per source.
    """

    def __init__(self, pipeline: "Pipeline") -> None:
        self._pipeline = pipeline
        self._cache: tuple[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(getattr(self._pipeline, "residuals", []) or [])

    def __getitem__(self, idx: int) -> np.ndarray:
        n = len(self)
        i = idx + n if idx < 0 else idx
        if not 0 <= i < n:
            raise IndexError(f"no model image for band index {idx}")
        if self._cache is not None and self._cache[0] == i:
            return self._cache[1]
        # residual i belongs to image i + 1: index 0 is the detection band
        model = self._pipeline.images[i + 1] - self._pipeline.residuals[i]
        self._cache = (i, model)
        return model



def source_version() -> str:
    """``<package version> (<git sha>)`` of the mophongo being run.

    The git commit is the part that matters. Two runs can share a config, a
    package version and a release and still differ in science, because a
    *default* moved -- a config that never named `fit_method` got a clipped
    solve before this line existed and an NNLS one after, with nothing in the
    config or the outputs to tell them apart. The commit is what distinguishes
    them, so it belongs in the log the run writes.

    Read from the checkout the installed package lives in, which is the one
    that ran: an editable install from `run<N>/config/mophongo` reports that
    clone's HEAD. Falls back to the package version alone where the source is
    not a git checkout (a wheel, a tarball), rather than failing a run over
    provenance.

    In a checkout the release is its last ``v<N>`` tag: an editable install
    keeps the version it was installed at in its metadata, which then names
    older code. ``+dirty`` means a modified file in the package itself, not
    anywhere in the repository.
    """
    import subprocess
    from importlib.metadata import PackageNotFoundError, version as pkg_version

    try:
        release = pkg_version("mophongo")
    except PackageNotFoundError:  # not installed, e.g. a source-tree import
        release = "unknown"

    try:
        proc = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent),
             "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        sha = proc.stdout.strip() if proc.returncode == 0 else ""
        # git searches parent directories: a wheel in a virtualenv inside
        # someone else's repository would report that repository's commit
        tracked = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent),
             "ls-files", "--error-unmatch", Path(__file__).name],
            capture_output=True, text=True, timeout=5,
        )
        if tracked.returncode != 0:
            sha = ""
    except Exception:  # noqa: BLE001 - provenance is not worth failing a run
        sha = ""
    dirty = ""
    if sha:
        try:
            proc = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent),
                 "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*"],
                capture_output=True, text=True, timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                release = proc.stdout.strip().removeprefix("v")
        except Exception:  # noqa: BLE001 - a tagless clone keeps the metadata
            pass
        try:
            proc = subprocess.run(
                ["git", "-C", str(Path(__file__).resolve().parent),
                 "status", "--porcelain", "-uno", "--", "."],
                capture_output=True, text=True, timeout=5,
            )
            dirty = "+dirty" if proc.stdout.strip() else ""
        except Exception:  # noqa: BLE001
            dirty = ""
    return f"{release} ({sha}{dirty})" if sha else release

class _Tee:
    """Write to a stream and a log file at once, one whole line at a time.

    Progress bars rewrite a line with carriage returns; only the last state of
    such a line reaches the file, so the log stays readable.
    """

    def __init__(self, stream, handle) -> None:
        self._stream = stream
        self._handle = handle
        self._buf = ""

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle.write(line.rsplit("\r", 1)[-1] + "\n")
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()
        self._handle.flush()

    def isatty(self) -> bool:
        return self._stream.isatty()

    def fileno(self) -> int:
        return self._stream.fileno()


def _filter_psf_throughput(
    psf: np.ndarray | PSFRegionMap | None,
    explicit_throughput: float | None = None,
) -> float:
    """Return one finite-support PSF throughput correction for a fitted filter.

    For absolutely calibrated PSF stamps this mean stamp sum *is* the realized
    encircled energy of the square stamp (``ee_box`` in
    :func:`mophongo.psf.stamp_encircled_energy`), measured on the PSFs the
    pipeline actually uses -- after drizzling and after any broadening -- so it
    needs no correction for distortion or size quantization.

    The PSF core may vary spatially, but the missing far-wing flux correction is
    treated as a single filter-level scalar.  Pipeline-facing callers that pass
    unit-sum PSF shapes should provide ``explicit_throughput`` when the native
    finite PSF support sum is not one.
    """
    if explicit_throughput is not None and np.isfinite(explicit_throughput) and explicit_throughput > 0.0:
        return float(explicit_throughput)
    if psf is None:
        return 1.0
    arr = psf.psfs if isinstance(psf, PSFRegionMap) else psf
    if arr is None:
        return 1.0
    sums = np.nansum(np.where(np.isfinite(arr), arr, 0.0), axis=(-2, -1))
    sums = np.asarray(sums, dtype=float)
    valid = np.isfinite(sums) & (sums > 0.0)
    if np.any(valid):
        if not np.all(valid):
            logger.warning(
                "%d of %d PSF stamps have a non-finite or non-positive sum; "
                "the filter throughput averages the remaining %d",
                int(np.sum(~valid)), sums.size, int(np.sum(valid)),
            )
        return float(np.nanmean(sums[valid]))
    logger.warning(
        "no PSF stamp has a finite positive sum; filter throughput set to 1 "
        "(NO missing-flux correction will be applied)"
    )
    return 1.0


def _record_psf_ee(
    cat: Table,
    psf: np.ndarray | PSFRegionMap | None,
    pscale: float | None,
    idx: int,
    throughput: float,
) -> None:
    """Record realized PSF encircled energy for filter ``idx`` in ``cat.meta``.

    ``throughput`` is the square-stamp sum already applied to convert fitted
    amplitudes into ``flux_<idx>_total``, so writing it alongside the circular
    numbers keeps the aperture-correction reference with the catalog that used
    it.  All values come from the final PSF stamps, i.e. post-drizzle and
    post-broadening; nothing here is a request. ``pscale`` [arcsec] is used for
    a bare stamp array and for a map that does not record its own pixel scale.

    Keys are kept to eight characters so they survive a FITS header without
    HIERARCH, and carry their description as the card comment.
    """
    from .psf import stamp_encircled_energy

    cat.meta[f"EEBOX{idx}"] = (
        float(throughput),
        "realized PSF encircled energy, full stamp",
    )
    _record_ee_anchor(cat, psf, idx)
    arr = psf.psfs if isinstance(psf, PSFRegionMap) else psf
    if arr is None or not pscale or pscale <= 0.0:
        return
    arr = np.asarray(arr, dtype=float)
    if arr.ndim < 2:
        return
    # a map knows the scale of its stamps (1.0: not recorded); the band's is k times theirs
    if isinstance(psf, PSFRegionMap) and psf.pscale != 1.0:
        pscale = psf.pscale

    ee = stamp_encircled_energy(arr, float(pscale))
    cat.meta[f"PSFSZ{idx}"] = (
        float(arr.shape[-1]) * float(pscale),
        "delivered PSF stamp side [arcsec]",
    )
    cat.meta[f"EECIRC{idx}"] = (
        ee["ee_circ"],
        f"realized PSF encircled energy within RCIRC{idx}",
    )
    cat.meta[f"RCIRC{idx}"] = (
        ee["r_circ"],
        "inscribed-circle radius of PSF stamp [arcsec]",
    )


def _aperture_column_names(idx: int) -> tuple[str, ...]:
    """The per-band columns :meth:`Pipeline._add_aperture_photometry` writes.

    One list, so that :meth:`Pipeline.rerun_photometry` drops exactly the
    columns a new aperture pass will write again.
    """
    return (
        f"ap_model_{idx}", f"ap_flux_{idx}", f"ee_psf_lo_{idx}",
        f"stampcor_{idx}", f"totcor_{idx}", f"cor_{idx}",
        f"ap_flux_corr_{idx}", f"ap_flux_cat_{idx}",
        f"ap_flux_ee_{idx}", f"ap_flux_catap_{idx}",
        f"aper_{idx}", f"aper_ee_{idx}",
        f"ap_res_{idx}", f"ap_flux_est3_{idx}",
        f"ap_err_{idx}", f"ap_err_corr_{idx}",
        f"ap_err_cat_{idx}", f"ap_err_est3_{idx}",
        f"ap_flux_obs_{idx}", f"ap_err_obs_{idx}",
    )


def _aperture_weights(
    x: float, y: float, r: float, shape: tuple[int, int]
) -> tuple[tuple[slice, slice], np.ndarray]:
    """Box of a circular aperture in an array, and the covered fraction of each pixel in it.

    Both are empty for an aperture that lies outside the array.

    Args:
        x, y: Center in pixels of the array.
        r: Radius in pixels.
        shape: Shape of the array.
    """
    mask = CircularAperture((float(x), float(y)), r=float(r)).to_mask(method="exact")
    box, in_mask = mask.get_overlap_slices(shape)
    if box is None:
        return (slice(0, 0), slice(0, 0)), np.zeros((0, 0))
    return box, mask.data[in_mask]


def _weighted_sum(values: np.ndarray, weights: np.ndarray) -> float:
    """Aperture sum: ``values`` in the box of :func:`_aperture_weights` times its weights.

    The arithmetic, and so the last digit, is that of
    ``photutils.aperture.aperture_photometry(..., method="exact")``, without
    the table that builds for every sum. NaN for an empty box.
    """
    if not weights.size:
        return np.nan
    inside = weights > 0
    return float((values[inside] * weights[inside]).sum())


def _aperture_variances(
    v_disk: float,
    v_omega: float,
    t_disk: float,
    t_omega: float,
    err: float,
    err_pred: float,
    t_disk_valid: float | None = None,
) -> tuple[float, float]:
    """Variances of the two aperture sums the flux estimators are built from.

    Every aperture estimator is ``alpha * A + sum_region(res)``: a multiple of
    the fitted amplitude ``A`` plus the residual summed over a region. In a
    weighted least-squares fit the residual is uncorrelated with every fitted
    amplitude, so the two terms add in quadrature, and the residual sum has
    the pixel variance of its region *minus* the variance of the model flux
    the fit placed there. Keeping only this source's share of that model
    variance, ``(t * err_pred)**2``, never over-subtracts, so both results are
    exact for an isolated source and conservative for a blended one.

    The residual sums skip pixels without weight, where the model alone
    stands in for the data, so the share the fit removed from them is the
    template summed over the pixels with weight: ``t_omega`` and
    ``t_disk_valid``. ``t_disk`` is the model term's sum over the whole disk.

    Args:
        v_disk: Pixel variance of the aperture sum over the disk, the sum of
            ``m**2 / w`` with ``m`` the fraction of each pixel covered.
        v_omega: The same over Omega, the disk without other sources' segments.
        t_disk: Aperture sum of this source's template over the disk.
        t_omega: The same over the pixels of Omega with weight.
        err: Solver error on the amplitude, including blending covariance.
        err_pred: Covariance-free error on the amplitude, ``1/sqrt(sum w T^2)``.
        t_disk_valid: Aperture sum of this source's template over the pixels
            of the disk with weight. Defaults to ``t_disk``, a fully covered
            disk.

    Returns:
        ``(var_ap, var_res)``: the variance of the raw aperture sum on model
        plus residual, ``v_disk + t_disk**2 * (err**2 - err_pred**2)
        + (t_disk**2 - t_disk_valid**2) * err_pred**2``, and of the residual
        summed over Omega, ``v_omega - (t_omega * err_pred)**2``. Both are NaN
        when an input is not finite or the disk holds no valid pixel.
    """
    if t_disk_valid is None:
        t_disk_valid = t_disk
    values = (v_disk, v_omega, t_disk, t_omega, err, err_pred, t_disk_valid)
    if not all(np.isfinite(v) for v in values) or v_disk <= 0.0:
        return np.nan, np.nan
    # err < err_pred happens only at rounding level; clip rather than let it
    # pull the aperture variance below its pixel noise
    blend_var = max(err**2 - err_pred**2, 0.0)
    # the model term, err**2 over the whole disk, less the share the fit took
    # out of the pixels with weight; the last term is 0 on a covered disk
    var_ap = v_disk + t_disk**2 * blend_var + (t_disk**2 - t_disk_valid**2) * err_pred**2
    var_res = max(v_omega - (t_omega * err_pred) ** 2, 0.0)
    return float(var_ap), float(var_res)


def _bytscl(a: np.ndarray, mn: float, mx: float) -> np.ndarray:
    """IDL ``bytscl``: linear byte scale, ``floor(255.9999*(x-mn)/(mx-mn))``."""
    f = (np.clip(np.asarray(a, dtype=float), mn, mx) - mn) * (255.9999 / (mx - mn))
    return np.minimum(f, 255.0).astype(np.uint8)


def _idl_robust_sigma(a: np.ndarray) -> float:
    """IDL ``robust_sigma``: Tukey biweight scale with tuning constant 6."""
    from astropy.stats import biweight_scale

    s = float(biweight_scale(np.asarray(a, dtype=float).ravel(), c=6.0))
    if not np.isfinite(s) or s <= 0.0:
        s = float(np.std(a))
    if not np.isfinite(s) or s <= 0.0:
        s = 1.0
    return s


def _region_outlines_pixels(
    prm: PSFRegionMap | None, wcs: WCS | None
) -> list[np.ndarray]:
    """Boundary rings of a PSF region map, as fit-grid pixel paths.

    One ``(N, 2)`` array of ``(x, y)`` vertices per ring, exteriors and holes
    alike, projected through ``wcs``. Flat arrays rather than the map itself:
    the scene figure draws them and has no business knowing about region maps.
    """
    regions = getattr(prm, "regions", None)
    if regions is None or wcs is None or not len(regions):
        return []
    rings: list[np.ndarray] = []
    for geom in regions.geometry:
        if geom is None or geom.is_empty:
            continue
        for part in getattr(geom, "geoms", [geom]):
            for ring in (part.exterior, *part.interiors):
                lon, lat = np.asarray(ring.coords, dtype=float).T[:2]
                x, y = wcs.wcs_world2pix(lon, lat, 0)
                rings.append(np.column_stack([x, y]))
    return rings


def _fptv_panel(
    img: np.ndarray,
    *,
    mm: tuple[float, float] | None = None,
    fac: float = 5.0,
    bin: int = 1,
    os: int = 2,
) -> np.ndarray:
    """One diagnostic panel, replicating IDL subphot's ``fptv``.

    Optional SNR-preserving display binning (block mean times ``sqrt(bin)``,
    then nearest-neighbour replication), byte scaling to ``mm`` or, when ``mm``
    is None, to ``median(img) +- fac*robust_sigma(img)``, and ``os``-times
    nearest-neighbour upsampling.
    """
    img = np.asarray(img, dtype=float).copy()
    sz = img.shape[0]
    b = int(bin)
    if b > 1:
        bsz = sz // b
        n = bsz * b
        blk = img[:n, :n].reshape(bsz, b, bsz, b).mean(axis=(1, 3)) * np.sqrt(b)
        img[:n, :n] = np.repeat(np.repeat(blk, b, axis=0), b, axis=1)
    if mm is None:
        rms = _idl_robust_sigma(img)
        img = img - np.median(img)
        mm = (-fac * rms, fac * rms)
    out = _bytscl(img, mm[0], mm[1])
    return np.repeat(np.repeat(out, os, axis=0), os, axis=1)


def _subphot_overlays(
    rgb: "Image.Image",
    *,
    size: int,
    os: int,
    src_xy: tuple[float, float],
    ap_xy: tuple[float, float],
    r_ap: float,
    source_id: int,
    neighbors: list[tuple[int, float, float]],
) -> "Image.Image":
    """Crosshairs, aperture circle and segment ids on a 2x3 subphot canvas.

    Positions are stamp pixel coordinates (origin at the stamp's lower-left
    pixel centre, as in the arrays before the display flip); ``os`` is the
    display zoom. Each panel gets its own layer, so nothing spills into the
    next panel.

    Args:
        rgb: The rendered canvas, ``(2*os*size, 3*os*size)`` RGB.
        size: Stamp side in pixels.
        os: Display zoom factor.
        src_xy: Source (catalog) position, where the crosshairs point.
        ap_xy: Aperture centre, the fitted position the photometry used.
        r_ap: Aperture radius in stamp pixels.
        source_id: Id written in yellow on the seg panel.
        neighbors: ``(id, x, y)`` of the sources to label on the seg panel,
            the source itself included; drawn only inside the stamp.

    Returns:
        The annotated canvas as RGB.
    """
    from PIL import Image, ImageDraw, ImageFont

    t2 = os * size

    def disp(x: float, y: float) -> tuple[float, float]:
        # stamp pixel centre -> PIL pixel coordinate in a flipped, zoomed panel
        return os * (x + 0.5) - 0.5, t2 - os * (y + 0.5) - 0.5

    cross = (90, 230, 255, 255)
    circle = (255, 70, 70, 140)  # alpha 140: half opaque
    layer = Image.new("RGBA", (t2, t2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    ax, ay = disp(*ap_xy)
    ra = os * float(r_ap)
    if np.isfinite(ra) and ra > 0:
        box = (ax - ra, ay - ra, ax + ra, ay + ra)
        for start in range(0, 360, 15):  # 24 dashes, 9 deg drawn and 6 deg open
            draw.arc(box, start, start + 9, fill=circle, width=2)
    sx, sy = disp(*src_xy)
    gap = max(ra + 3.0, 6.0) if np.isfinite(ra) else 6.0
    arm = max(0.12 * t2, 8.0)
    draw.line((sx - gap - arm, sy, sx - gap, sy), fill=cross, width=2)  # left arm
    draw.line((sx, sy - gap - arm, sx, sy - gap), fill=cross, width=2)  # top arm

    try:
        import matplotlib

        font = ImageFont.truetype(
            str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"), 12
        )
    except Exception:
        font = ImageFont.load_default()
    seg_layer = layer.copy()
    sdraw = ImageDraw.Draw(seg_layer)
    # the source's own id last, so a crowded neighbor label never covers it
    for sid, x, y in sorted(neighbors, key=lambda n: int(n[0]) == int(source_id)):
        if not (0 <= x < size and 0 <= y < size):
            continue
        fill = (255, 230, 0, 255) if int(sid) == int(source_id) else (255, 255, 255, 255)
        try:
            sdraw.text(disp(x, y), str(int(sid)), fill=fill, font=font, anchor="mm",
                       stroke_width=2, stroke_fill=(0, 0, 0, 255))
        except (TypeError, ValueError):
            sdraw.text(disp(x, y), str(int(sid)), fill=fill, font=font)

    out = rgb.convert("RGBA")
    for i in range(6):
        r, c = divmod(i, 3)
        out.alpha_composite(seg_layer if i == 2 else layer, dest=(c * t2, r * t2))
    return out.convert("RGB")


@dataclass
class SceneRefit:
    """One scene solved once or twice, and the comparison between the two.

    Produced by :meth:`Pipeline.refit_scene`. ``baseline`` is ``None`` when
    nothing was changed (or ``baseline=False``), in which case the deltas are
    against the scene's own solve and therefore zero.
    """

    id_scene: int
    ids: np.ndarray
    changed: dict[str, tuple]
    variant: Any
    baseline: Any
    pipeline: Any
    ifilt: int = 1

    def _chi2(self, scene) -> float:
        """Weighted chi2 over the scene's bounding box.

        The one scalar worth comparing: same pixels, same weights, both sides.
        """
        from .templates import _slices_from_bbox

        # Scene.residual() and .model_image() are already bbox-sized; only the
        # full-frame arrays need slicing.
        sl = _slices_from_bbox(scene.bbox)
        w = scene.weights[sl]
        r = scene.residual()
        good = np.isfinite(r) & np.isfinite(w) & (w > 0)
        return float(np.sum(w[good] * r[good] ** 2))

    @property
    def chi2(self) -> float:
        return self._chi2(self.variant)

    @property
    def dchi2(self) -> float:
        """Variant minus baseline; negative means the change helped."""
        if self.baseline is None:
            return 0.0
        return self._chi2(self.variant) - self._chi2(self.baseline)

    def table(self):
        """Per-source fluxes of both solves, with the fractional change."""
        from astropy.table import Table

        var = {int(t.id): t for t in self.variant.templates}
        rows = {"id": [], "flux": [], "err": []}
        if self.baseline is not None:
            rows |= {"flux_base": [], "err_base": [], "dflux_sigma": []}
            base = {int(t.id): t for t in self.baseline.templates}
        for sid in sorted(var):
            t = var[sid]
            rows["id"].append(sid)
            rows["flux"].append(float(t.flux))
            rows["err"].append(float(t.err))
            if self.baseline is not None:
                b = base.get(sid)
                rows["flux_base"].append(float(b.flux) if b else np.nan)
                rows["err_base"].append(float(b.err) if b else np.nan)
                # in units of the baseline error: "did this move by more than
                # the fit claims it knows the flux to"
                denom = float(b.err) if b and b.err else np.nan
                rows["dflux_sigma"].append((float(t.flux) - float(b.flux)) / denom
                                           if denom and np.isfinite(denom) else np.nan)
        return Table(rows)

    @property
    def leakage(self) -> float:
        """Largest coupling between this scene and a source outside it.

        Freezing membership is the control for an A/B, but it assumes the
        frozen set is still separable from its neighbours. This measures that
        assumption the way ``generate_scenes`` defines it -- the relative flux
        one source's template can absorb from another -- so a value above
        ``FitConfig.scene_coupling_thresh`` says the partition would have
        changed and the comparison has stopped being clean.

        Uses the restored fit's templates for the outsiders, which is what a
        rerun would have grouped against. ``nan`` when no restored template
        overlaps the scene.
        """
        from .scene_fitter import build_normal

        outside = [t for t in (getattr(self.pipeline, "templates", None) or [])
                   if int(t.id) not in set(int(i) for i in self.ids)
                   and _bbox_overlaps(getattr(t, "bbox", None), self.variant.bbox)]
        if not outside:
            return float("nan")
        members = list(self.variant.templates)
        ata, _, _ = build_normal(members + outside, self.variant.image,
                                 self.variant.weights)
        ata = ata.tocsr()
        flux = np.array([float(t.flux) for t in members + outside])
        diag = np.abs(ata.diagonal())
        n_in = len(members)
        worst = 0.0
        for i in range(n_in):
            for j in range(n_in, len(flux)):
                aij = abs(ata[i, j])
                if not aij:
                    continue
                fi, fj = abs(flux[i]), abs(flux[j])
                if diag[i] * fi > 0:
                    worst = max(worst, aij * fj / (diag[i] * fi))
                if diag[j] * fj > 0:
                    worst = max(worst, aij * fi / (diag[j] * fj))
        return float(worst)

    def plot_scene(self, which: str = "variant", *, display_sig: float = 5.0,
                   path: str | Path | None = None, **kwargs):
        """The run's own six-panel scene diagnostic, for a refitted scene.

        The same figure ``write_outputs`` writes to ``scenes/`` -- template,
        image, model, segmap, residual, colour composite, with the fitted shift
        field on the model panel -- drawn from this refit's solve rather than
        the run's. Takes the detection image and segmap from the pipeline, as
        the run does.

        The residual panel shows this scene's own residual, not the global one:
        the saved full-field residual has the *run's* model subtracted, so
        using it here would show the old fit under a new solve.

        Args:
            which: ``"variant"`` (default) or ``"baseline"``.
            display_sig: greyscale stretch, as in :meth:`Scene.plot`.
            path: save here when given.
            **kwargs: forwarded to :meth:`Scene.plot`.
        """
        scene = self.baseline if which == "baseline" else self.variant
        if scene is None:
            raise ValueError(f"no {which} solve on this refit")
        # same PSF-region boundaries the written figure carries
        kwargs.setdefault("region_outlines", _region_outlines_pixels(
            getattr(self.pipeline, "prm_lo", None),
            self.pipeline.wcs[0] if self.pipeline.wcs is not None else None,
        ))
        fig, _ = scene.plot(self.pipeline.images[0], self.pipeline.segmap,
                            display_sig=display_sig, **kwargs)
        if path is not None:
            fig.savefig(path, dpi=200, bbox_inches="tight")
        return fig

    def plot(self, path: str | Path | None = None):
        """Data, both models and both residuals, on one stretch."""
        import matplotlib.pyplot as plt

        scenes = [("variant", self.variant)]
        if self.baseline is not None:
            scenes.insert(0, ("baseline", self.baseline))
        from .templates import _slices_from_bbox

        sl = _slices_from_bbox(self.variant.bbox)
        data = np.asarray(self.variant.image)[sl]
        vmax = float(np.nanpercentile(data, 99.5)) or 1.0
        kw = dict(origin="lower", vmin=-0.1 * vmax, vmax=vmax, cmap="gray_r")

        ncol = 1 + 2 * len(scenes)
        fig, axes = plt.subplots(1, ncol, figsize=(3.1 * ncol, 3.4))
        axes[0].imshow(data, **kw)
        axes[0].set_title(f"scene {self.id_scene}  ({len(self.ids)} src)")
        for k, (label, scene) in enumerate(scenes):
            model = np.asarray(scene.model_image())
            resid = np.asarray(scene.residual())
            axes[1 + 2 * k].imshow(model, **kw)
            axes[1 + 2 * k].set_title(f"model {label}")
            axes[2 + 2 * k].imshow(resid, **kw)
            axes[2 + 2 * k].set_title(f"resid {label}  chi2={self._chi2(scene):.4g}")
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        if self.changed:
            fig.suptitle(", ".join(f"{k}: {a!r} -> {b!r}"
                                   for k, (a, b) in self.changed.items()), fontsize=9)
        fig.tight_layout()
        if path is not None:
            fig.savefig(path, dpi=130, bbox_inches="tight")
        return fig


def _config_values_equal(a, b) -> bool:
    """Whether two config values are the same, counting NaN as itself.

    Several ``FitConfig`` defaults are NaN sentinels, and ``nan != nan`` would
    report every one of them as a change on every refit.
    """
    if a is b:
        return True
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:      # non-numeric (strings, dicts, None)
        return bool(a == b)


def _bbox_overlaps(a, b) -> bool:
    """Whether two ``(y0, y1, x0, x1)`` boxes intersect; ``None`` never does."""
    if a is None or b is None:
        return False
    return not (a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2])


class Pipeline:
    """Photometry pipeline orchestrator.

    Parameters mirror :func:`run` for backwards compatibility. After
    calling :meth:`run` the resulting catalog, residual images and fitter
    instance are stored on the object and returned.
    """

    #: Kernel map of a finished fit, set by :meth:`_load_fit_maps`; :meth:`run` does not fit with it.
    _fit_kernel: PSFRegionMap | None = None

    def __init__(
        self,
        images: Sequence[np.ndarray],
        segmap: np.ndarray,
        *,
        catalog: Table | None = None,
        psfs: Sequence[np.ndarray] | None = None,
        weights: Sequence[np.ndarray] | None = None,
        wht_images: Sequence[np.ndarray] | None = None,
        kernels: Sequence[np.ndarray | PSFRegionMap] | None = None,
        psf_throughputs: Sequence[float] | None = None,
        wcs: Sequence[WCS] | None = None,
        window: Window | None = None,
        extend_mode: str | None = None,
        extend_templates: str | None = None,
        templates: Templates | Sequence[Template] | None = None,
        config: FitConfig | None = None,
    ) -> None:
        if psfs is not None and len(images) != len(psfs):
            raise ValueError("Number of images and PSFs must match")
        if extend_templates is not None:
            if extend_mode is not None:
                raise ValueError("pass extend_mode only; extend_templates is its deprecated alias")
            logger.warning("Pipeline(extend_templates=...) is deprecated; use extend_mode=...")
            extend_mode = extend_templates
        if weights is None and wht_images is not None:
            weights = wht_images
        if weights is not None and len(weights) != len(images):
            raise ValueError("Number of weight images must match number of images")
        if psf_throughputs is not None and len(psf_throughputs) != len(images):
            raise ValueError("Number of PSF throughputs must match number of images")

        if config is None:
            config = _FitConfig()

        # Own lists, not the caller's: the multi-resolution path assigns the
        # upsampled band and the reference WCS into them, which fails on a tuple
        # and would rewrite the caller's list.
        self.images = list(images)
        self.segmap = segmap
        self.catalog = catalog
        self.psfs = psfs
        self.weights = None if weights is None else list(weights)
        self.kernels = None if kernels is None else list(kernels)
        self.psf_throughputs = psf_throughputs
        self.wcs = None if wcs is None else list(wcs)
        self.window = window
        # Constructor override; None -> FitConfig.extend_mode decides (see
        # _resolve_extend_mode). The resolved scheme lives in self.extend_mode.
        self.extend_mode_override = extend_mode
        self.input_templates = templates
        self.config = config
        self.extend_mode = self._resolve_extend_mode(config)

        if kernels is None:
            kernels = [None] * len(images)
        if psfs is None:
            psfs = [None] * len(images)

        self.residuals: list[np.ndarray] = []
        # Pixel box of the trial patch on the hi/lo grids, or None for a
        # full-field run; set by load_data and used to scope the whole-array
        # passes (background/ivar, saturation repair).
        self.trial_box_hi: tuple[int, int, int, int] | None = None
        self.trial_box_lo: tuple[int, int, int, int] | None = None
        # band -> bin factor of its native grid, once image, weight and WCS of
        # the band are on the reference grid (_bin_factor)
        self._upsampled: dict[int, int] = {}
        self.fit: list[np.ndarray] = []
        self.astro: list[np.ndarray] = []
        #        self.templates: list[np.ndarray] = []
        self.infos: list[dict] = []
        self.tmpls: Templates | None = None
        self.templates_extracted: Templates | None = None
        self.templates_extended: Templates | None = None
        # sky per scene (FitConfig.fit_sky); set when it is subtracted from the image
        self.group_sky = None
        # derived from images/residuals on access, never stored (see _ModelImages)
        self.model_images = _ModelImages(self)

        if not hasattr(self, "run_config"):
            self.run_config = None

        logger.info("Pipeline (init) memory: %.1f GB", memory())

    # ------------------------------------------------------------------
    # Config-driven runs: Pipeline.from_config("run.json") + step methods.
    # Notebook-friendly: every step is one call, every intermediate stays
    # on the instance, expensive products are geojson-cached in out_dir.
    #
    #   pipe = Pipeline.from_config("uds_770_dr0.json")
    #   pipe.run_all()          # or: build_psfs / build_kernels / run /
    #                           #     write_outputs individually
    #
    # Command line:  python -m mophongo.pipeline uds_770_dr0.json [steps]
    #
    # PSF/kernel alignment: each band map carries PSFs drizzled at its OWN
    # region centroids (safe for position lookups), while matching kernels
    # are built from PSF pairs drizzled at the hi/lo overlay centroids.
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_config_path(path: str | Path) -> Path:
        """Resolve a config argument that may be a JSON file or a run directory.

        A directory resolves to ``<dir>/<dirname>.json`` (the snapshot written
        by :meth:`save_config`), or to the single ``*.json`` file it contains.
        """
        p = Path(path)
        if not p.is_dir():
            return p
        named = p / f"{p.name}.json"
        if named.exists():
            return named
        candidates = sorted(p.glob("*.json"))
        if len(candidates) == 1:
            return candidates[0]
        found = [f.name for f in candidates] or "none"
        raise FileNotFoundError(
            f"expected one run config JSON in {p}, found {found}"
        )

    @classmethod
    def from_config(cls, path: str | Path | RunConfig) -> "Pipeline":
        """Create a deferred Pipeline from a JSON run config.

        ``path`` may be the config JSON, a run directory containing one (see
        :meth:`_resolve_config_path`; e.g. a finished run's ``out_dir``), or
        a :class:`RunConfig`. Data are loaded lazily: :meth:`run` (or
        :meth:`load_data`) reads the images and finishes construction;
        :meth:`load_outputs` resumes a finished run. Relative paths inside
        the config still resolve against the process working directory.
        """
        cfg = path if isinstance(path, RunConfig) else RunConfig.from_json(cls._resolve_config_path(path))
        obj = cls.__new__(cls)
        obj.run_config = cfg
        obj.out_dir = Path(cfg.out_dir)
        obj.out_dir.mkdir(parents=True, exist_ok=True)
        obj.images = None
        obj.table = None
        obj.dpsf_hi = None
        obj.dpsf_lo = None
        obj.prm_hi = None
        obj.prm_lo = None
        obj.prm_kern = None
        obj._epsf_loaded = False
        return obj

    # -- cache paths -------------------------------------------------------
    @property
    def f_psf_hi(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_psf_hi.geojson"

    @property
    def f_psf_lo(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_psf_lo.geojson"

    @property
    def f_kernel(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_kernel.geojson"

    # -- output paths ------------------------------------------------------
    @property
    def f_config(self) -> Path:
        return self.out_dir / f"{self.run_config.name}.json"

    @property
    def f_fit_table(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_fit_table.fits"

    @property
    def f_residual(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_residual.fits"

    @property
    def f_templates(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_templates.fits"

    @property
    def f_sky(self) -> Path:
        return self.out_dir / f"{self.run_config.name}_sky.fits"

    @property
    def scenes(self):
        """Scenes of the (first) fitted band, once :meth:`run` has completed."""
        return self.all_scenes[0] if getattr(self, "all_scenes", None) else None

    def scene_ids(self, ifilt: int = 1) -> np.ndarray:
        """Scene labels present in a loaded fit, largest scene first."""
        table = self._scene_membership_table()
        labels, counts = np.unique(np.asarray(table["id_scene"], int), return_counts=True)
        return labels[np.argsort(-counts)]

    def _scene_membership_table(self):
        """``id``/``id_scene`` for this run, however it is currently held.

        Live scenes when the fit is still in memory, otherwise the per-template
        table :meth:`load_outputs` reads -- scene objects are not persisted, but
        their membership is, which is the whole reason a refit can freeze it.
        """
        scenes = self.scenes
        if scenes:
            return Table({
                "id": [int(t.id) for s in scenes for t in s.templates],
                "id_scene": [int(s.id) for s in scenes for t in s.templates],
            })
        for name in ("template_table", "table"):
            tab = getattr(self, name, None)
            if tab is not None and "id_scene" in tab.colnames:
                return tab
        raise RuntimeError(
            "no scene membership available: run() or load_fit() first, and for "
            "a restored fit make sure <name>_templates.fits is beside the fit "
            "table (it carries id_scene; the fit table does not)"
        )

    def refit_scene(
        self,
        id_scene: int,
        *,
        ifilt: int = 1,
        config: "_FitConfig | None" = None,
        baseline: bool = True,
        **overrides,
    ) -> "SceneRefit":
        """Re-extract and re-solve one scene, optionally against a baseline.

        The point is an A/B on exactly the same sources: membership is frozen
        to the ``id_scene`` the run recorded, so the source set, the segmap,
        the band pixels and the weights are identical on both sides and the
        only thing that varies is what you changed. Everything downstream of
        hi-res extraction is fair game -- ``extend_mode`` and the build-scheme
        parameters, the solver and astrometry settings -- because both sides
        are rebuilt through the same path the run used
        (:meth:`_prepare_hi_templates` then :meth:`_convolved_templates`).

        Extraction of a subset is exact rather than approximate:
        ``extract_templates`` is positions-driven, each cutout is that source's
        own segment bbox, and the build schemes are per-template leaf
        functions. Ten sources extracted alone are the same pixels as those ten
        extracted alongside a hundred thousand others.

        Args:
            id_scene: scene label from the restored fit.
            ifilt: fitted image index (1-based).
            config: complete replacement :class:`FitConfig`.
            baseline: also solve with the run's own config, for comparison.
                Always re-derived here rather than read from the fit table, so
                both sides have been resampled the same number of times.
            **overrides: individual ``FitConfig`` fields, applied to the run's
                config with :func:`dataclasses.replace`.

        Returns:
            :class:`SceneRefit` holding both scenes, the flux table, chi2 over
            the scene bbox, and the coupling to sources outside the frozen set.

        Two caveats this cannot remove. Freezing membership is the control for
        an A/B, but it is not what a full rerun would do: a change that widens
        the templates could merge or split scenes, and ``leakage`` is the
        measurement that says when that has started to matter. And a
        scene-level improvement is a screening result, not a field-level one.
        """
        if getattr(self, "run_config", None) is None:
            raise RuntimeError("refit_scene requires a config-driven pipeline")
        if self.images is None:
            raise RuntimeError("call load_fit() (or load_data()) first")

        base_cfg = self.config
        if config is not None and overrides:
            raise ValueError("pass either config= or individual overrides, not both")
        if config is not None:
            variant_cfg = config
        elif overrides:
            known = {f.name for f in fields(base_cfg)}
            unknown = set(overrides) - known
            if unknown:
                raise ValueError(
                    f"unknown FitConfig field(s): {sorted(unknown)}; "
                    f"known fields include {sorted(known)[:8]} ..."
                )
            variant_cfg = replace(base_cfg, **overrides)
        else:
            variant_cfg = base_cfg

        table = self._scene_membership_table()
        ids = np.asarray(table["id"], int)[np.asarray(table["id_scene"], int) == int(id_scene)]
        if not len(ids):
            raise ValueError(f"no sources with id_scene == {id_scene}")
        logger.info("scene %d: %d source(s) frozen from the recorded fit",
                    id_scene, len(ids))

        changed = {f.name: (getattr(base_cfg, f.name), getattr(variant_cfg, f.name))
                   for f in fields(base_cfg)
                   if not _config_values_equal(getattr(base_cfg, f.name),
                                               getattr(variant_cfg, f.name))}

        var_scene = self._solve_frozen_scene(id_scene, ids, variant_cfg, ifilt)
        base_scene = (self._solve_frozen_scene(id_scene, ids, base_cfg, ifilt)
                      if baseline and changed else None)
        return SceneRefit(id_scene=int(id_scene), ids=ids, changed=changed,
                          variant=var_scene, baseline=base_scene, pipeline=self,
                          ifilt=ifilt)

    def _refine_scene_astrometry(self, scene, config: "_FitConfig") -> bool | None:
        """Drive one scene through the astrometric refinement to convergence.

        Up to ``config.fit_astrometry_niter`` solve/apply passes, each damped
        by ``astrom_damping``, stopping once the largest per-template increment
        drops below ``astrom_shift_tol``; then one flux-only solve on the final
        templates.

        That closing solve is not optional bookkeeping. Every pass fits fluxes
        on the templates as they stood *before* that pass's shift was applied,
        so without it the stored fluxes, errors and model belong to a basis
        that no longer exists and the last shift is never accounted for.

        Records ``astrom_step``, ``astrom_niter`` and ``astrom_converged`` on
        the scene. ``astrom_converged`` stays ``None`` where no shift was ever
        fitted -- a flux-only run, or a scene with too few anchors to carry a
        shift block -- because calling that "converged" would claim an
        astrometric solution that was never solved for.

        A scene that does not converge (``astrom_converged`` False) falls back
        to zero shift: its templates are returned to their catalog positions
        before the closing solve, so its fluxes are measured unshifted and
        ``Template.shifted`` (hence the reported ``dx``, ``dy``) reads zero.
        The last iterate of such a scene can be far off: 4 to 14 fit pixels,
        one at 41, in the Abell 2744 full-field fits of 2026-12-07, where
        converged scenes with five or more anchors sit at a median below one
        pixel. The scene stays flagged; its ``shifts`` and ``shift_cov`` still
        describe the last pass, as a record of what was rejected.

        Both :meth:`run` and :meth:`_solve_frozen_scene` go through here, so a
        refit is refined exactly as the run refined it. A refit that took a
        single pass would not be comparable with anything the run wrote: the
        scene catalog and the scene figures report the accumulated shift after
        this loop.

        Args:
            scene: a :class:`~mophongo.scene.Scene` with its band already set.
            config: the fit configuration to refine under.

        Returns:
            ``scene.astrom_converged``.
        """
        from dataclasses import replace

        niter = max(int(config.fit_astrometry_niter), 1)
        shift_tol = float(getattr(config, "astrom_shift_tol", 0.02))
        final_cfg = (
            replace(config, fit_astrometry_niter=0)
            if config.fit_astrometry_niter > 0
            else None
        )

        # The templates arrive unshifted; apply_template_shifts rebinds
        # tmpl.data, so these references keep the unshifted pixels.
        unshifted = [t.data for t in scene.templates]
        with self._phase("astrometry passes"):
            for j in range(niter):
                prev = np.array([t.shifted[:2] for t in scene.templates], dtype=float)
                scene.solve(config=config, apply_shifts=True)
                cur = np.array([t.shifted[:2] for t in scene.templates], dtype=float)
                step = (
                    float(np.max(np.abs(cur - prev)))
                    if prev.size and cur.shape == prev.shape
                    else 0.0
                )
                scene.astrom_step, scene.astrom_niter = step, j + 1
                if scene.shifts is not None and len(scene.shifts) > 0:
                    scene.astrom_converged = step < shift_tol
                if scene.astrom_converged is not False:
                    break

        if scene.astrom_converged is False:
            # Not converged: undo the accumulated shift so the closing solve
            # runs on the templates at their catalog positions. The original
            # pixels, not a shift back, which would resample them.
            for tmpl, data in zip(scene.templates, unshifted):
                tmpl.data = data
                tmpl.shifted[:] = 0.0
                tmpl.to_shift[:] = 0.0
                tmpl.flag &= ~Template.FLAG_SHIFTED
            scene.A, scene.b = None, None  # rebuild against the restored templates

        if final_cfg is not None:
            with self._phase("final flux solve"):
                scene.solve(config=final_cfg)

        logger.debug(
            "[Scenes] scene %s: %d pass(es), last increment %.4f pix, %s",
            scene.id, scene.astrom_niter, scene.astrom_step or 0.0,
            "converged" if scene.astrom_converged
            else ("no shift fitted" if scene.astrom_converged is None
                  else "not converged, fitted at zero shift"),
        )
        return scene.astrom_converged

    def _solve_field_fluxes(
        self, ifilt: int, scenes: list[Scene], templates: list[Template],
        weight: np.ndarray | None, config: "_FitConfig",
    ) -> None:
        """Solve the fluxes of the whole field together, on the final templates.

        Scenes serve the astrometry. Where one ends, its last source still shares light with
        the first of the next, so fluxes solved scene by scene count that light twice. A
        saturated star has a scene of its own, and its neighbors would keep its light.
        """
        from .scene_fitter import SceneFitter, build_normal, touching_labels

        if weight is None:
            weight = np.ones(self.images[ifilt].shape, dtype=np.float32)
        A, b, _ = build_normal(list(templates), self.images[ifilt], weight)
        touching, positive = None, self._marked_rows("flux_positive")
        if config.floor_sigma_touching is not None:
            ids = [t.id for t in templates]
            touching = np.isin(ids, touching_labels(self.segmap))
            logger.info("field flux solve: %d of %d segments touch another", touching.sum(), touching.size)
            if positive is not None:
                named = np.isin(ids, np.asarray(self.catalog["id"], int)[positive])
                logger.info("field flux solve: %d more sources have the same bound (catalog column flux_positive)",
                            (named & ~touching).sum())
                touching |= named
        elif positive is not None and positive.any():
            logger.warning("the catalog column flux_positive has no effect: fit.floor_sigma_touching is not set")
        sol = SceneFitter.solve_field(A, b, config, touching, getattr(self, "weight_noise", 1.0))
        for tmpl, flux, err, held in zip(templates, sol.flux, sol.err, sol.at_bound):
            tmpl.flux, tmpl.err, tmpl.at_bound = flux, err, bool(held)
        for scene in scenes:
            scene.solution.flux = np.array([t.flux for t in scene.templates])
            scene.solution.err = np.array([t.err for t in scene.templates])

    def _solve_frozen_scene(self, id_scene: int, ids: np.ndarray,
                            config: "_FitConfig", ifilt: int):
        """Extract, convolve and solve one frozen source set. Restores state.

        The scene is driven through the same astrometric refinement
        :meth:`run` uses -- up to ``fit_astrometry_niter`` solve/apply passes,
        damped by ``astrom_damping``, stopping at ``astrom_shift_tol``, then a
        closing flux-only solve on the final templates. A single pass would not
        be comparable with anything the run wrote: the run's scene catalog and
        scene figures report the *accumulated* shift after that loop, so a
        one-pass refit would be measured against a converged result and read as
        a large disagreement when it is only an unfinished one.

        ``_convolved_templates`` is not idempotent: on the upsample path it
        rebinds ``images[ifilt]`` and ``wcs[ifilt]`` to their reference-grid
        versions, and it appends to ``fit_bin_factors``, so everything it
        touches is snapshotted and put back.
        """
        from .scene import Scene, _bbox_union
        from .scene_fitter import SceneFitter

        snapshot = {
            "images": list(self.images),
            "wcs": list(self.wcs) if self.wcs is not None else None,
            "weights": list(self.weights) if self.weights is not None else None,
            "fit_bin_factors": list(getattr(self, "fit_bin_factors", [])),
            "tmpls": getattr(self, "tmpls", None),
            "templates_extracted": getattr(self, "templates_extracted", None),
            "templates_extended": getattr(self, "templates_extended", None),
            "extend_mode": getattr(self, "extend_mode", None),
            # _convolved_templates also rebinds these: the fit's lo-band
            # templates, and the native scale read off the rebound WCS
            "templates": getattr(self, "templates", None),
            "native_pscales": dict(getattr(self, "native_pscales", {})),
            "_upsampled": dict(self._upsampled),
        }
        try:
            cat_ids = np.asarray(self.catalog["id"], int)
            cat = self.catalog[np.isin(cat_ids, ids)]
            # Extraction is positions-driven, so a frozen id that is not a row
            # of self.catalog contributes nothing: the scene came back short --
            # or, when nothing matched, empty, and the failure surfaced far
            # downstream as "No templates to convolve".
            #
            # A shortfall does not invalidate the comparison, so it is a
            # warning: both sides of a refit are built from this same subset,
            # so the A/B stays internally consistent. It does mean the refit is
            # not the run's own scene, which matters when reading either side
            # against what the run wrote. The usual cause is version skew --
            # the catalog is re-derived by today's `load_data` while the fit on
            # disk was written by an earlier one (the detection-coverage cut in
            # ff3b8d4 drops 569 COSMOS F770W sources an older run kept) -- or a
            # config whose footprint or trial cut differs from the run's.
            if len(cat) != len(ids):
                missing = np.setdiff1d(ids, cat_ids)
                if not len(cat):
                    raise RuntimeError(
                        f"scene {id_scene}: none of its {len(ids)} frozen "
                        f"source id(s) are rows of the pipeline catalog, so "
                        f"there is nothing to rebuild. The membership table "
                        f"and the catalog describe different source sets. "
                        f"Catalog holds {len(cat_ids)} source(s) "
                        f"(ids {cat_ids[:3].tolist()} ...); wanted "
                        f"{ids[:3].tolist()} ..."
                    )
                logger.warning(
                    "scene %d: %d of %d frozen source id(s) are missing from "
                    "the pipeline catalog and cannot be rebuilt; refitting the "
                    "remaining %d. Both sides use this same subset, so the "
                    "comparison holds, but neither is the run's own scene. "
                    "Missing %s%s",
                    id_scene, len(missing), len(ids), len(cat),
                    missing[:5].tolist(), " ..." if missing.size > 5 else "",
                )
            self._prepare_hi_templates(cat, config)
            templates, weights_i = self._convolved_templates(ifilt, config)
            scene = Scene(id=int(id_scene), templates=templates,
                          fitter=SceneFitter(), bbox=_bbox_union(templates))
            scene.set_band(self.images[ifilt], weights_i, config=config)
            self._refine_scene_astrometry(scene, config)
            # the band arrays the scene keeps are the ones it was solved
            # against, which on the upsample path are NOT the restored ones
            return scene
        finally:
            self.images = snapshot["images"]
            if snapshot["wcs"] is not None:
                self.wcs = snapshot["wcs"]
            if snapshot["weights"] is not None:
                self.weights = snapshot["weights"]
            self.fit_bin_factors = snapshot["fit_bin_factors"]
            self.native_pscales = snapshot["native_pscales"]
            self._upsampled = snapshot["_upsampled"]
            for key in ("tmpls", "templates_extracted", "templates_extended",
                        "extend_mode", "templates"):
                if snapshot[key] is not None:
                    setattr(self, key, snapshot[key])

    def _scene_check_inputs(self, scenes: Sequence[Any]) -> Table:
        """One band's scenes as the input table of :func:`astrom_field.check_table`.

        Positions are the scene centers as :meth:`write_scene_catalog` gives
        them; ``dx_fit``, ``dy_fit`` the shift the scene's own fit left (its
        mean template shift before the check, or now when the check did not
        run); ``flag`` the convergence verdict; ``saturated`` whether every
        member is a saturated template.
        """
        rows = []
        for s in scenes:
            xy = np.mean([t.position_original for t in s.templates], axis=0)
            ra, dec = self.wcs[0].wcs_pix2world([xy], 0)[0]
            fit = s.astrom_fit_shift if s.astrom_fit_shift is not None else s.mean_shift()
            rows.append((
                int(s.id), float(ra), float(dec),
                0 if s.is_bright is None else int(np.sum(s.is_bright)),
                float(fit[0]), float(fit[1]),
                -1 if s.astrom_converged is None else int(not s.astrom_converged),
                bool(s.templates) and all(getattr(t, "is_saturated", False) for t in s.templates),
            ))
        names = ["id", "ra", "dec", "n_anchor", "dx_fit", "dy_fit", "flag", "saturated"]
        dtype = [int, float, float, int, float, float, int, bool]
        if not rows:
            return Table(names=names, dtype=dtype)
        return Table(rows=rows, names=names, dtype=dtype)

    def _astrom_field_check(
        self, scenes: Sequence[Any], config: "_FitConfig", ifilt: int
    ) -> None:
        """Re-solve the scenes whose shift went wild at the field of their neighbors.

        Runs after every scene of the band has been through
        :meth:`_refine_scene_astrometry`. The rule is
        :func:`mophongo.astrom_field.field_check` with the ``astrom_field_*``
        options: a scene that did not converge, a saturated group, a scene
        whose shift is far off the median shift of its trusted neighbors
        (review finding F094), and, where the band has a field, a scene that
        fitted no shift (F148) is set to that field value and solved
        flux-only, as the closing solve of the refinement does. The field is
        taken from neighbors only (trusted within the radius, trusted within
        twice it, then all fitted scenes within twice it); a scene with none
        is left alone. Where the band has too few trusted scenes for a field
        the reference is zero shift, and a scene already at zero is left as it
        is. A re-solved scene gets ``astrom_field_replaced`` (written as
        ``flag_astrom`` 2); every scene records ``astrom_fit_shift``,
        ``astrom_field`` and ``astrom_field_source``. The anchor mask of the shift fit is kept, so
        ``n_anchor`` still describes that fit. The per-scene check table
        (:func:`~mophongo.astrom_field.check_table`) is kept as
        ``astrom_field_tables[ifilt]`` for the figure :meth:`write_outputs`
        draws.

        Needs the pre-shift pixels of the templates, so it runs before
        :meth:`run` releases them.
        """
        from .astrom_field import FieldRule, check_table

        if self.wcs is None or self.wcs[0] is None:
            logger.warning("[Scenes] no reference WCS: astrometric field check skipped")
            return
        for s in scenes:
            s.astrom_fit_shift = tuple(float(v) for v in s.mean_shift())
        table, chk = check_table(self._scene_check_inputs(scenes), FieldRule.from_config(config))
        self.astrom_field_tables[ifilt] = table
        final_cfg = replace(config, fit_astrometry_niter=0)
        for s, fx, fy, src, move in zip(scenes, chk.dx_field, chk.dy_field,
                                        chk.field_source, chk.replace):
            # no neighbors to take a field from: no field, the scene is left alone
            s.astrom_field = (float(fx), float(fy)) if np.isfinite([fx, fy]).all() else None
            s.astrom_field_source = str(src)
            if not move:
                continue
            anchors = None if s.is_bright is None else np.array(s.is_bright, copy=True)
            _set_template_shift(s.templates, fx, fy)
            s.A, s.b = None, None  # rebuild against the moved templates
            s.solve(config=final_cfg)
            if anchors is not None:
                s.is_bright = anchors
                for t, a in zip(s.templates, anchors):
                    t.is_bright = bool(a)
            s.astrom_field_replaced = True

        moved = [i for i in range(len(scenes)) if chk.replace[i]]
        ref = (f"field of trusted neighbors, sigma {chk.sigma:.3f} px"
               if chk.has_field else "zero shift (too few trusted scenes for a field)")
        logger.info(
            "[Scenes] field check: %d of %d scene(s) trusted; reference %s; "
            "threshold %.2f px; %d scene(s) re-solved at the reference shift%s",
            chk.n_trusted, len(scenes), ref, chk.threshold, len(moved),
            "" if not moved else ": " + ", ".join(
                f"scene {scenes[i].id} ({chk.deviation[i]:.2f} px, {chk.reason[i]})"
                for i in sorted(moved, key=lambda i: -chk.deviation[i])[:8]
            ) + (" ..." if len(moved) > 8 else ""),
        )

    # -- shared helpers ----------------------------------------------------
    def _filter_lo(self) -> str:
        """The low-resolution band's filter, lowercased, or ``""``.

        Read from the ``FILTER`` card of ``sci_lo`` first, because the mosaic
        header is the thing that cannot disagree with the pixels being fitted.
        ``RunConfig.filter_lo`` is the fallback for mosaics whose header
        carries no filter, and the override for one that carries the wrong
        one. Not cached: ``fits.getheader`` reads header blocks rather than
        pixels, and caching would make a config edited between calls -- which
        is what the tests and any interactive session do -- silently inert.
        """
        from astropy.io import fits

        filt = ""
        sci_lo = getattr(self.run_config, "sci_lo", None)
        if sci_lo and Path(sci_lo).exists():
            try:
                for hdu in range(2):
                    card = fits.getheader(sci_lo, hdu).get("FILTER")
                    if card:
                        filt = str(card).strip().lower()
                        break
            except Exception as exc:  # noqa: BLE001 - a header is best effort
                logger.debug("no FILTER in %s (%s)", sci_lo, exc)
        if not filt:
            filt = (self.run_config.filter_lo or "").strip().lower()
        return filt

    def _blur_fwhm(self) -> float | None:
        blur = self.run_config.psf.blur_fwhm
        if blur == "default":
            from .mock_mosaic import DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC

            band = self._filter_lo()
            fwhm = DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC.get(band)
            if fwhm is None and not getattr(self, "_warned_no_blur", False):
                self._warned_no_blur = True
                logger.warning(
                    'psf.blur_fwhm is "default", but %s has no entry in '
                    "DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC (it has %s): the lo-res PSF model is NOT "
                    "broadened. Measure the broadening on stars of this mosaic and set "
                    "psf.blur_fwhm to it (FWHM in arcsec), or to null if none is intended.",
                    band.upper() or "a band without a name",
                    ", ".join(b.upper() for b in DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC),
                )
            return fwhm
        return float(blur) if blur else None

    def _size_kw(self) -> dict:
        if self.run_config.psf.size is not None:
            # arcsec; get_psf_radec reads an int as drizzle pixels
            return dict(size=float(self.run_config.psf.size))
        return dict(size=None, ee_fraction=None)

    def _ensure_dpsfs(self, load_epsf: bool = False) -> None:
        """Instantiate the DrizzlePSF pair (and optionally load the ePSFs)."""
        from .psf import DrizzlePSF

        cfg = self.run_config
        if self.dpsf_hi is None:
            self.dpsf_hi = DrizzlePSF(
                driz_image=str(cfg.sci_hi), csv_file=str(cfg.csv_hi),
                kernel=cfg.psf.driz_kernel_hi, pixfrac=cfg.psf.pixfrac_hi,
            )
            # Lo-res stamps go onto the detection grid that sci_lo nests in. On
            # sci_lo's own grid the kernel step resized them k-fold, which changed
            # their shape: fluxes +1.3% F560W, +0.7% F770W, +0.2% F1000W, 0.0%
            # F1800W (MIRI on F444W mock, centered even stamps); exact on the
            # detection grid.
            self.dpsf_lo = DrizzlePSF(
                driz_image=str(cfg.sci_lo), csv_file=str(cfg.csv_lo),
                grid_image=str(cfg.sci_hi),
                kernel=cfg.psf.driz_kernel_lo, pixfrac=cfg.psf.pixfrac_lo,
            )
            logger.info(
                "exposures behind the mosaics: hi %d, lo %d",
                len(self.dpsf_hi.footprint), len(self.dpsf_lo.footprint),
            )
        if load_epsf and not self._epsf_loaded:
            self._load_epsf(self.dpsf_hi, cfg.psf.pattern_hi, cfg.csv_hi, "hi")
            self._load_epsf(self.dpsf_lo, cfg.psf.pattern_lo, cfg.csv_lo, "lo")
            self._epsf_loaded = True

    def _release_epsf(self) -> None:
        """Drop the ePSF grids once the maps and the saturation repair are made.

        Nothing in a fit or a photometry pass reads them, and a shared ``psf.dir`` holds
        gigabytes of them; :meth:`_ensure_dpsfs` loads them again if a map is rebuilt.
        """
        if not getattr(self, "_epsf_loaded", False):
            return
        for dpsf in (self.dpsf_hi, self.dpsf_lo):
            dpsf.epsf_obj.epsf.clear()
        self._epsf_loaded = False
        logger.info("released the ePSF grids; memory: %.1f GB", memory())

    def _missing_psf_dates(self, pattern: str, csv: str) -> list[float]:
        """Epochs this band needs for which no grid file exists.

        A grid is a function of its detector, filter, epoch and field of view,
        and every one of those is in its own filename. Whether the *set* is
        complete is a different question, and not one any single file can
        answer: it is the dates the exposure list implies under
        ``psf.date_mode``, minus the dates already on disk. Asking it this way
        is what makes adding a frame to the exposure list cost one grid instead
        of all of them -- the existing epochs are still exactly right.

        Matching is on the ``_MJD<int>`` token, which is how the files are
        named (:meth:`PSFFactory.filename` rounds), so it works for the
        non-integer dates ``cluster`` and ``modal`` produce as well as for the
        integer ones of ``all``. Field of view is deliberately not compared:
        the drizzled stamp may be smaller than the grid it comes from, and
        :meth:`_check_psf_size_fits_grids` is what says so when it is not.
        """
        from .jwst_psf import fov_agnostic_pattern
        from .psf_factory import dates_from_csv

        cfg = self.run_config
        if str(cfg.psf.provenance).lower() == "off":
            return []
        want = dates_from_csv(csv, cfg.psf.date_mode)
        psf_dir = Path(cfg.psf.dir)
        rx = re.compile(fov_agnostic_pattern(pattern))
        have: set[int] = set()
        if psf_dir.is_dir():
            for path in psf_dir.glob("*.fits"):
                if not rx.search(path.name):
                    continue
                token = re.search(r"_MJD(\d+)", path.name)
                if token:
                    have.add(int(token.group(1)))
        return [d for d in want if int(round(d)) not in have]

    def _existing_grid_fov(self, pattern: str) -> float | None:
        """Largest field of view already on disk for ``pattern``, if any.

        Neither the pattern nor ``psf.fov_arcsec`` is required to name a
        field of view. When one isn't given, a missing epoch should still
        match whatever this band's grids already use rather than falling
        back to the backend default -- otherwise one config can quietly
        produce a mixed FOV4/FOV6 set. First-ever build for a pattern has
        nothing to match, so this returns ``None`` and the backend default
        applies; :meth:`_check_psf_size_fits_grids` warns afterwards if the
        result is too small for ``psf.size``.
        """
        from .jwst_psf import fov_agnostic_pattern

        psf_dir = Path(self.run_config.psf.dir)
        if not psf_dir.is_dir():
            return None
        rx = re.compile(fov_agnostic_pattern(pattern))
        fovs = [
            float(m.group(1))
            for path in psf_dir.glob("*.fits")
            if rx.search(path.name)
            for m in [re.search(r"_FOV(\d+)", path.name)]
            if m
        ]
        return max(fovs) if fovs else None

    def _load_epsf(self, dpsf, pattern: str, csv: str, band: str) -> None:
        """Load the ePSF grids for one band, building the epochs that are absent.

        Completeness is a question about dates, not about files: the exposure
        list under ``psf.date_mode`` says which epochs this band needs, and
        :meth:`_missing_psf_dates` says which of them no file provides. Only
        those are built, one call per epoch, so a band already holding 99 of
        100 epochs costs one grid rather than a hundred.

        This is what catches the case a match count cannot: a set built under
        the old ``date_mode="modal"`` default holds one grid for a band whose
        exposures span years, matches the pattern, loads, and looks fine. Here
        it is one epoch present and the rest missing.
        """
        cfg = self.run_config
        try:
            kw = _psf_factory_kwargs(pattern)
        except ValueError:
            # the parse only serves building missing grids; a grid on disk
            # under another name (a library STDPSF) loads without it
            if cfg.psf.autobuild:
                raise
            kw = {}
        fov = kw.get("fov_arcsec", cfg.psf.fov_arcsec)
        if fov is None:
            fov = self._existing_grid_fov(pattern)
        missing = self._missing_psf_dates(pattern, csv)
        mode = str(cfg.psf.provenance).lower()

        if missing and not cfg.psf.autobuild:
            summary = (
                f"{band}-res band: {len(missing)} of "
                f"{len(missing) + len(set(dpsf.epsf_obj.epsf))} epoch(s) that "
                f"{Path(csv).name} implies under date_mode="
                f"{cfg.psf.date_mode!r} have no grid under {cfg.psf.dir} "
                f"(first MJD{int(round(missing[0]))}), and psf.autobuild is off"
            )
            if mode == "error":
                raise FileNotFoundError(summary)
            logger.warning("%s; fitting with the epochs that are there", summary)

        if missing and cfg.psf.autobuild:
            from .psf_factory import PSFFactory

            logger.warning(
                "%s-res band: building %d missing epoch(s) for %r from %s "
                "(minutes each, cached in %s)",
                band, len(missing), pattern, Path(csv).name, cfg.psf.dir,
            )
            Path(cfg.psf.dir).mkdir(parents=True, exist_ok=True)
            # An _FOV token in the pattern carries its own field of view;
            # otherwise psf.fov_arcsec applies, then the FOV already on disk
            # (`fov`, resolved above), then the backend default.
            kw.pop("fov_arcsec", None)
            # One call per epoch: a literal MJD as date_mode selects exactly
            # that date (psf_factory.dates_from_csv), so nothing already on
            # disk is touched and no other epoch is recomputed.
            for mjd in missing:
                PSFFactory(outdir=str(cfg.psf.dir), fov_arcsec=fov,
                           date_mode=float(mjd),
                           workers=int(cfg.psf.workers or 1),
                           **kw).from_csv(str(csv), save=True)

        dpsf.epsf_obj.load_jwst_stdpsf(local_dir=str(cfg.psf.dir), filter_pattern=pattern)
        if not dpsf.epsf_obj.epsf:
            raise FileNotFoundError(
                f"no PSF grids under {cfg.psf.dir} match {pattern!r} for the "
                f"{band}-res band"
                + ("" if cfg.psf.autobuild else " and psf.autobuild is off")
            )
        logger.info(
            "%s-res band: loaded %d ePSF grid(s) matching %r",
            band, len(dpsf.epsf_obj.epsf), pattern,
        )
        self._check_psf_size_fits_grids(dpsf, band)

    def _check_psf_size_fits_grids(self, dpsf, band: str) -> None:
        """Warn when the requested stamp is wider than the grids that feed it.

        ``psf.size`` is the drizzled stamp side in arcsec; a grid's ``FOV``
        header is its own side in arcsec. Asking for more than the grid holds
        does not fail: ``eval_ePSF`` returns zero outside the grid's support,
        so the stamp is simply padded with zeros and the missing wings are
        quietly absent from the kernel and from every template. That is worth
        a line in the log rather than a silent truncation of the PSF.
        """
        size = self.run_config.psf.size
        if not size:
            return
        meta_by_key = getattr(dpsf.epsf_obj, "epsf_meta", None) or {}
        fovs = {key: meta.get("fov") for key, meta in meta_by_key.items()}
        short = {key: fov for key, fov in fovs.items()
                 if fov is not None and float(size) > float(fov)}
        if not short:
            return
        worst = min(short, key=lambda k: short[k])
        logger.warning(
            "%s-res band: psf.size=%.3g\" exceeds the field of view of %d of "
            "%d ePSF grid(s); the stamp is zero-padded beyond the grid and the "
            "PSF wings outside it are lost. Smallest: %s at FOV=%.3g\". Rebuild "
            "those grids at a larger fov_arcsec, or lower psf.size.",
            band, float(size), len(short), len(fovs), worst, short[worst],
        )

    def _region_maps(self):
        """Region maps for both bands (geometry only, deterministic)."""
        prm_hi = PSFRegionMap.from_footprints(
            self.dpsf_hi.footprint, name="hi"
        ).overlay_with(self.dpsf_hi.driz_footprint)
        prm_lo = PSFRegionMap.from_footprints(
            self.dpsf_lo.footprint, name="lo"
        ).overlay_with(self.dpsf_lo.driz_footprint)
        # The stamps of both bands are drizzled onto the detection grid (the
        # lo-res DrizzlePSF has grid_image=sci_hi), so that is the scale of
        # every radius later measured off them. Without it the map
        # keeps the 1.0 "radii in pixels" default and callers reading a radius
        # as arcsec are wrong by 1/driz_pscale.
        prm_hi.pscale = float(self.dpsf_hi.driz_pscale)
        prm_lo.pscale = float(self.dpsf_lo.driz_pscale)
        return prm_hi, prm_lo

    @staticmethod
    def _centroids(prm) -> list[np.ndarray]:
        # do NOT drop any region: the PSF cube must stay index-aligned
        # The centroid of a concave or multi-part region can lie outside it, where
        # other exposures overlap: take a point inside the region then.
        geoms = prm.regions.geometry
        return [np.squeeze((c if g.contains(c) else g.representative_point()).xy)
                for g, c in zip(geoms, geoms.centroid)]

    def _drizzle_lo_blurred(self, positions) -> np.ndarray:
        """Lo-res PSF cube at ``positions`` with the configured broadening."""
        cube = self.dpsf_lo.get_psf_radec(positions, center=True, **self._size_kw())
        blur = self._blur_fwhm()
        if blur:
            from .mock_mosaic import gaussian_blur_psf

            cube = gaussian_blur_psf(cube, blur, self.dpsf_lo.driz_pscale)
        return cube

    def _anchor_psf_maps(self, prm_hi: PSFRegionMap, prm_lo: PSFRegionMap, write: bool) -> None:
        """Apply ``psf.ee_anchor`` to both maps; with ``write``, save a map whose stamps changed."""
        cfg = self.run_config
        for prm, pattern, path, label in (
            (prm_hi, cfg.psf.pattern_hi, self.f_psf_hi, "hi-res band"),
            (prm_lo, cfg.psf.pattern_lo, self.f_psf_lo, "lo-res band"),
        ):
            if _anchor_psf_map(prm, pattern, cfg.psf.ee_anchor, label) and write:
                prm.to_file(path)
                logger.info("%s: PSF map rewritten on the new scale, %s", label, path.name)

    def _read_psf_map(self, band: str) -> PSFRegionMap:
        """A band's PSF map from the run directory, on the scale ``psf.ee_anchor`` asks for.

        Every read of a stored map outside :meth:`build_psfs` goes through here,
        so that no path hands out stamps on another scale than the run's. The
        file itself is never changed.

        Args:
            band: ``"hi"`` or ``"lo"``.
        """
        cfg = self.run_config
        path, pattern = ((self.f_psf_hi, cfg.psf.pattern_hi) if band == "hi"
                         else (self.f_psf_lo, cfg.psf.pattern_lo))
        prm = PSFRegionMap.from_geojson(str(path))
        # PSF image files are used as given; the patterns then hold the default JWST bands
        mode = "none" if cfg.image_psfs else cfg.psf.ee_anchor
        if prm.psfs is not None:
            if not cfg.image_psfs:
                # lo-res stamps without the grid field are on the lo-res grid (before 2026-12-13);
                # the stored scale is absent on older maps, and may be that of the wrong grid
                from astropy.io import fits

                native = band == "lo" and _provenance(prm, "grid") != "detection"
                scale = self._pixel_scale_arcsec(WCS(fits.getheader(cfg.sci_lo if native else cfg.sci_hi)))
                if not np.isclose(prm.pscale, scale, rtol=1e-3):
                    logger.info("%s: stamps are %.4f arcsec/pix (stored: %.4f)", path.name, scale, prm.pscale)
                    prm.pscale = scale
            _anchor_psf_map(prm, pattern, mode, f"{band}-res band")
        return prm

    def _image_psf_stamp(self, path: str, mosaic: str,
                         finer: str | None = None) -> tuple[np.ndarray, float, WCS]:
        """A PSF image file on a pixel grid: (stamp, the grid's scale in arcsec, ``mosaic``'s WCS).

        The file's scale comes from PIXSCALE (arcsec) or its celestial WCS, else it is
        taken to be the mosaic's. The target grid is ``mosaic``'s; with ``finer`` (the
        detection mosaic) and a file sampled finer than ``mosaic``, the target is
        ``finer``'s grid instead, so the matching kernel needs no resize. A stamp on the
        lo-res grid is resized to the detection grid by the kernel step, which shifts
        the model by half a detection pixel (k = 2) and changes its shape: +3.6% flux at
        a 6x nesting, +0.7% at 3x (tests/test_image_psf.py mock); at 2x, -1.1% to -0.3%
        without the astrometry fit and +0.6% to 0.0% with it (TODO.md).
        The center of the file is ``(n - 1) / 2``: its middle pixel, or for an even side the
        corner between the four middle pixels. The stamp returned has an odd side with the
        PSF on its middle pixel, so an even file is resampled also at the same scale.
        Resampling is cubic about the center and keeps the sum, which is the
        throughput. A target pixel larger than the file's gets the sum over its area,
        as when the image is binned; the file's values are taken to be integrated over
        the file's own pixels. ``psf.size`` crops the stamp.
        """
        from astropy.io import fits
        from astropy.wcs.utils import proj_plane_pixel_scales
        from scipy.ndimage import map_coordinates, spline_filter

        hdr_m = fits.getheader(mosaic)
        wcs_m = WCS(hdr_m).celestial
        scale_m = float(np.mean(proj_plane_pixel_scales(wcs_m)) * 3600.0)
        wcs_out = wcs_m
        data, hdr = fits.getdata(path, header=True)
        stamp = np.asarray(data, float)
        if "PIXSCALE" in hdr:
            scale_p = float(hdr["PIXSCALE"])
        else:
            w = WCS(hdr).celestial
            scale_p = (float(np.mean(proj_plane_pixel_scales(w)) * 3600.0)
                       if w.has_celestial else scale_m)
        total = float(stamp.sum())
        if finer is not None and scale_p < scale_m * (1 - 1e-3):
            scale_m = float(np.mean(proj_plane_pixel_scales(WCS(fits.getheader(finer)).celestial)) * 3600.0)
        even = any(side % 2 == 0 for side in stamp.shape)
        if even:
            logger.warning("%s: even-sided PSF stamp %s; its center is taken to be between the middle pixels "
                           "and it is resampled onto an odd side, which blurs a sharp PSF. Give an odd side", Path(path).name, stamp.shape)
        if even or abs(scale_p / scale_m - 1.0) > 1e-3:
            half_arcsec = (min(stamp.shape) - 1) / 2 * scale_p
            n = 2 * int(np.floor(half_arcsec / scale_m)) + 1
            c_in = (np.array(stamp.shape) - 1) / 2.0
            g = (np.arange(n) - (n - 1) / 2.0) * scale_m / scale_p
            # A coarser pixel sums the file over its area: m x m samples, spaced so that they add
            # the second moment of the larger pixel, (r^2 - 1) / 12. For an integer ratio r this
            # is the r x r block sum.
            r = max(scale_m / scale_p, 1.0)
            m = int(np.ceil(r - 1e-3))
            step = np.sqrt((r**2 - 1) / (m**2 - 1)) if m > 1 else 0.0
            sub = (np.arange(m) - (m - 1) / 2.0) * step
            coef = spline_filter(stamp, order=3)  # once, not for each of the m x m samples
            out = sum(map_coordinates(coef, np.meshgrid(g + c_in[0] + dy, g + c_in[1] + dx, indexing="ij"),
                                      order=3, mode="constant", cval=0.0, prefilter=False)
                      for dy in sub for dx in sub)
            stamp = out * (total / out.sum()) if out.sum() != 0 else out
            logger.info("%s: resampled PSF from %.4f to %.4f arcsec/pix (%dx%d)",
                        Path(path).name, scale_p, scale_m, n, n)
        size = self.run_config.psf.size
        if size:
            half = int(round(size / 2.0 / scale_m))
            cy, cx = (np.array(stamp.shape) - 1) // 2
            if half < cy:
                stamp = stamp[cy - half:cy + half + 1, cx - half:cx + half + 1]
        return stamp.astype(np.float64), scale_m, wcs_out

    def _drop_kernel_map(self) -> None:
        """Remove the kernel map; it was matched between the PSF maps about to be replaced.

        In a seeded run directory this removes the link, not the map it points to.
        """
        for path in (self.f_kernel, self.f_kernel.with_suffix(".fits")):
            path.unlink(missing_ok=True)
        self.prm_kern = None

    def _build_image_psf_maps(self) -> "Pipeline":
        """PSF maps with one region (the mosaic footprint) per band, from ``psf.file_*``."""
        from shapely.geometry import Polygon

        cfg = self.run_config
        with self._phase("psf maps"):
            maps = {}
            for band, path, mosaic in (("hi", cfg.psf.file_hi, cfg.sci_hi),
                                       ("lo", cfg.psf.file_lo, cfg.sci_lo)):
                stamp, scale, wcs_m = self._image_psf_stamp(
                    path, mosaic, finer=cfg.sci_hi if band == "lo" else None)
                if band == "lo" and scale / maps["hi"].pscale > 1.001:
                    logger.warning(
                        "lo-res PSF %s is sampled at %.3f\" (%.1fx the detection pixel): the kernel "
                        "step resizes it onto the detection grid, which shifts and reshapes the "
                        "model (fluxes off by up to 1%% at 2x, +3.6%% at 6x). Give the PSF at the "
                        "detection scale or finer.", Path(path).name, scale,
                        scale / maps["hi"].pscale)
                if band == "lo":
                    blur = self._blur_fwhm()
                    if blur:
                        from .mock_mosaic import gaussian_blur_psf

                        stamp = gaussian_blur_psf(stamp[None], blur, scale)[0]
                        logger.info('applied %.3f" FWHM Gaussian broadening to the lo-res PSF', blur)
                foot = Polygon(wcs_m.calc_footprint())
                prm = PSFRegionMap.from_footprints({"mosaic": foot}, name=band)
                prm.psfs = stamp[None, :, :]
                prm.pscale = scale
                _stamp_provenance(prm, pattern=f"file:{Path(path).name}",
                                  psf_size=float(cfg.psf.size or 0.0),
                                  blur_fwhm=float(self._blur_fwhm() or 0.0) if band == "lo" else 0.0)
                prm.to_file(self.f_psf_hi if band == "hi" else self.f_psf_lo)
                maps[band] = prm
            self._drop_kernel_map()
            self.prm_hi, self.prm_lo = maps["hi"], maps["lo"]
        if cfg.psf.ee_anchor != "none":
            logger.info("psf.ee_anchor=%r does not apply to PSF image files; stamps used as given",
                        cfg.psf.ee_anchor)
        logger.info("PSF image files: hi %s (%.4f\"/px), lo %s (%.4f\"/px)",
                    Path(cfg.psf.file_hi).name, self.prm_hi.pscale, Path(cfg.psf.file_lo).name,
                    self.prm_lo.pscale)
        return self

    # -- step 1: per-band PSF region maps ---------------------------------
    def build_psfs(self, overwrite: bool = False) -> "Pipeline":
        """Build (or reload) per-band PSF maps with PSFs at their own centroids."""
        if self.run_config.image_psfs:
            return self._build_image_psf_maps()
        with self._phase("epsf grids"):
            self._ensure_dpsfs()
        cfg = self.run_config
        # "center": maps without it hold PSFs up to half a pixel off the stamp center,
        # another offset in every region: rebuild them
        # a map that does not record its drizzle parameters is rebuilt: which ones made
        # it cannot be told once the mosaic header has changed
        kern_hi, pixfrac_hi = self.dpsf_hi.drizzle_params()
        kern_lo, pixfrac_lo = self.dpsf_lo.drizzle_params()
        want_hi = {"pattern": cfg.psf.pattern_hi, "psf_size": float(cfg.psf.size or 0.0),
                   "blur_fwhm": 0.0, "driz_kernel": kern_hi, "pixfrac": pixfrac_hi, "center": "stamp"}
        want_lo = {"pattern": cfg.psf.pattern_lo, "psf_size": float(cfg.psf.size or 0.0),
                   "blur_fwhm": float(self._blur_fwhm() or 0.0),
                   # maps without it hold stamps on the lo-res grid: rebuild them
                   "grid": "detection", "driz_kernel": kern_lo, "pixfrac": pixfrac_lo, "center": "stamp"}
        if self.f_psf_hi.exists() and self.f_psf_lo.exists() and not overwrite:
            with self._phase("psf maps") as phase:
                cached_hi = PSFRegionMap.from_geojson(str(self.f_psf_hi))
                cached_lo = PSFRegionMap.from_geojson(str(self.f_psf_lo))
                stale = (_provenance_matches(cached_hi, want_hi)
                         or _provenance_matches(cached_lo, want_lo))
                if stale is None:
                    phase.from_disk()
                    # maps written before pscale round-tripped come back on the
                    # 1.0 pixel default; the dpsf pair knows the real grids
                    cached_hi.pscale = float(self.dpsf_hi.driz_pscale)
                    cached_lo.pscale = float(self.dpsf_lo.driz_pscale)
                    self._anchor_psf_maps(cached_hi, cached_lo, write=True)
                    self.prm_hi, self.prm_lo = cached_hi, cached_lo
                    logger.info(
                        "loaded cached PSF maps from %s (psf_size=%.3g, blur=%.3g, "
                        "pixfrac hi=%.3g lo=%.3g)",
                        self.out_dir, want_lo["psf_size"], want_lo["blur_fwhm"],
                        pixfrac_hi, pixfrac_lo,
                    )
                    return self
            logger.warning(
                "cached PSF maps in %s disagree on %r; rebuilding",
                self.out_dir, stale,
            )

        with self._phase("epsf grids"):
            self._ensure_dpsfs(load_epsf=True)
        with self._phase("psf maps"):
            prm_hi, prm_lo = self._region_maps()
            prm_hi.psfs = self.dpsf_hi.get_psf_radec(
                self._centroids(prm_hi), center=True, **self._size_kw()
            )
            prm_lo.psfs = self._drizzle_lo_blurred(self._centroids(prm_lo))
            blur = self._blur_fwhm()
            if blur:
                logger.info('applied %.3f" FWHM Gaussian broadening to lo-res PSFs', blur)
            _stamp_provenance(prm_hi, **want_hi)
            _stamp_provenance(prm_lo, **want_lo)
            self._anchor_psf_maps(prm_hi, prm_lo, write=False)
            self._drop_kernel_map()
            prm_hi.to_file(self.f_psf_hi)
            prm_lo.to_file(self.f_psf_lo)
            self.prm_hi, self.prm_lo = prm_hi, prm_lo
        logger.info(
            "drizzled %d hi-res and %d lo-res PSF stamp(s)",
            len(prm_hi.psfs), len(prm_lo.psfs),
        )
        return self

    # -- step 2: matching-kernel map --------------------------------------
    def build_kernels(
        self,
        overwrite: bool = False,
        *,
        method: str = "wiener",
        reg: float | None = None,
    ) -> "Pipeline":
        """Build (or reload) the matching-kernel map on the hi/lo overlay.

        Args:
            overwrite: Rebuild even if a cached kernel map exists.
            method: Matching method passed to :func:`mophongo.utils.matching_kernel`.
                Defaults to ``"wiener"``, matching the verification harness.
            reg: Regularization parameter. When ``None`` and the method is
                regularized, it is optimized once on a representative region.

        A cached map records the method and regularization that produced it and
        is reused only when the method and ``psf.size`` match; otherwise it is
        rebuilt. :meth:`build_psfs` removes it whenever it writes new PSF maps,
        so a kernel never outlives the PSF pair it was matched between. The
        matching method is worth a few percent in the flux scale
        (docs/ENCIRCLED_ENERGY.pdf), so silently reusing a map built another way
        would apply a correction the run did not ask for.
        """
        from . import utils

        if self.f_kernel.exists() and not overwrite:
            with self._phase("matching kernels") as phase:
                cached = PSFRegionMap.from_geojson(str(self.f_kernel))
                cached_method = _provenance(cached, "kernel_method")
                cached_reg = _provenance(cached, "kernel_reg")
                cached_reg = float("nan") if cached_reg is None else float(cached_reg)
                cached_source = _provenance(cached, "kernel_psf_source")
                want_size = float(self.run_config.psf.size or 0.0)
                misfit = None
                if self.prm_hi is not None and self.prm_lo is not None:
                    misfit = _kernel_misfit(self.prm_hi, self.prm_lo, cached)
                if (cached_method is not None and str(cached_method) == method
                        and str(cached_source) == _KERNEL_PSF_SOURCE and misfit is None
                        and _provenance_matches(cached, {"psf_size": want_size}) is None):
                    phase.from_disk()
                    self.prm_kern = cached
                    logger.info(
                        "loaded cached kernel map %s (method=%s, reg=%.4g)",
                        self.f_kernel, cached_method, cached_reg,
                    )
                    return self
            logger.warning(
                "cached kernel map %s was built with method=%s from %s at psf_size=%s; "
                "this run wants %s from %s at psf_size=%.3g%s, so it is being rebuilt",
                self.f_kernel, cached_method or "unrecorded",
                cached_source or "unrecorded", _provenance(cached, "psf_size"),
                method, _KERNEL_PSF_SOURCE, want_size,
                f", and {misfit}" if misfit else "",
            )

        if not self.run_config.image_psfs:
            with self._phase("epsf grids"):
                self._ensure_dpsfs()
        # outside the phase below: build_psfs times itself, and phases must not
        # nest or the two would both charge for the same seconds
        if self.prm_hi is None or self.prm_lo is None:
            self.build_psfs()
        with self._phase("matching kernels"):
            prm_hi, prm_lo = self.prm_hi, self.prm_lo
            if prm_hi.psfs is None or prm_lo.psfs is None:
                raise ValueError(
                    "the PSF region maps carry no stamps; rebuild them with "
                    "build_psfs(overwrite=True)"
                )
            prm_kern = prm_hi.overlay_with(prm_lo)

            # An overlay region lies inside exactly one hi and one lo region, and a
            # region map defines the PSF as constant within a region: the pair for
            # overlay row i *is* (prm_hi.psfs[psf_key_1], prm_lo.psfs[psf_key_2]),
            # which is what ``prm_hi.get_psf(ra, dec)`` returns anywhere inside it.
            # Re-drizzling at the overlay centroid would cost 2 x N_overlay stamps
            # to match the kernel against a PSF the fit never looks up.
            psf_hi = np.asarray(prm_hi.psfs)[
                prm_kern.regions["psf_key_1"].to_numpy(dtype=int)
            ]
            psf_lo = np.asarray(prm_lo.psfs)[
                prm_kern.regions["psf_key_2"].to_numpy(dtype=int)
            ]

            # from the maps, not from the DrizzlePSF pair: the stamps may be older than its grid
            pixel_ratio = round(prm_lo.pscale / prm_hi.pscale)
            # Kernels are matched between unit-sum PSF *shapes*
            # (docs/PSF_SHAPE_THROUGHPUT_CONVENTION.md).  Feeding native-sum stamps
            # would make sum(kernel) carry sum(psf_lo)/sum(psf_hi), which then hides
            # the kernel's own fidelity error inside a throughput factor.  The maps
            # written by :meth:`build_psfs` keep their native sums; only the copies
            # used here are normalized.
            shapes_hi = [normalize(p) for p in psf_hi]
            shapes_lo = [normalize(p) for p in psf_lo]

            # The default SplitCosineBell window low-passes the model, which biases
            # every fitted amplitude high by sum(W|P|^2)/sum(W^2|P|^2) -- 2.2% on the
            # F444W/F770W pair, independent of stamp size.  A regularized method with
            # an optimized parameter avoids it (docs/ENCIRCLED_ENERGY.pdf).
            kw: dict[str, Any] = {"method": method}
            if method.strip().lower() != "window":
                if reg is None:
                    # One scan on the median shape, reused for every region: a
                    # per-region grid search would cost 21 kernels per region.
                    from .psf import PSF

                    med_hi = normalize(np.median(np.asarray(shapes_hi), axis=0))
                    med_lo = normalize(np.median(np.asarray(shapes_lo), axis=0))
                    fit = PSF.from_array(med_hi).optimize_matching_kernel_regularization(
                        PSF.from_array(med_lo),
                        method=method,
                        pixel_ratio=pixel_ratio,
                        recenter=False,
                        growth_weight=1.0,
                        core_weight=1.0,
                        l2_weight=1.0,
                        kernel_regularization_weight=1e-3,
                    )
                    reg = float(fit.reg)
                    logger.info(
                        "%s regularization from a %d-point scan on the median PSF: "
                        "reg=%.4g (score %.5g)",
                        method, len(fit.reg_grid), reg, float(fit.score),
                    )
                kw["reg"] = reg
            kernels = [
                utils.matching_kernel(s_hi, s_lo, pixel_ratio=pixel_ratio, **kw)
                for s_hi, s_lo in zip(shapes_hi, shapes_lo)
            ]
            # Renormalize to unit sum.  Unit-sum inputs already put sum(k) within a
            # part in 1e3 of one, so this only removes the residual regularization
            # DC, but it guarantees the kernel carries no flux scale of its own:
            # the total flux correction is then ee_psf_lo and nothing else.  It says
            # nothing about whether the kernel has the right *shape*, which is a
            # separate term (docs/ENCIRCLED_ENERGY.pdf).
            raw_sums = np.array([float(np.nansum(k)) for k in kernels])
            prm_kern.psfs = np.asarray([normalize(k) for k in kernels])
            # Stamp the provenance so a cached map is never reused under a
            # different method.  These round-trip through the geojson as columns.
            _stamp_provenance(
                prm_kern,
                kernel_method=method,
                kernel_reg=float("nan") if reg is None else float(reg),
                kernel_psf_source=_KERNEL_PSF_SOURCE,
                psf_size=float(self.run_config.psf.size or 0.0),
            )
            logger.info(
                "kernel map: method=%s reg=%s, DC before renormalization "
                "mean %.6f, range %.6f-%.6f; renormalized to 1",
                method, "n/a" if reg is None else f"{reg:.4g}",
                float(np.nanmean(raw_sums)),
                float(np.nanmin(raw_sums)),
                float(np.nanmax(raw_sums)),
            )
            prm_kern.to_file(self.f_kernel)
            self.prm_kern = prm_kern
        return self

    def _load_fit_maps(self) -> None:
        """Load the PSF and kernel maps a finished fit used, and change none of them.

        A kernel map of any age and method is accepted: it is the one behind the
        stored fluxes. Lo-res stamps from before 2026-12-13 are on the lo-res
        grid and are read at that scale.

        Raises:
            FileNotFoundError: A map, or its stamps, is missing.
            ValueError: The kernel map does not belong to the PSF maps.
        """
        files = [f for g in (self.f_psf_hi, self.f_psf_lo, self.f_kernel)
                 for f in (g, g.with_suffix(".fits"))]
        missing = [f.name for f in files if not f.exists()]
        remedy = (f"The maps of a finished fit are not rebuilt on reading. To make new ones: "
                  f"mophongo run {self.f_config} psfs kernels")
        if missing:
            raise FileNotFoundError(
                f"{self.out_dir} holds a finished fit without {', '.join(missing)}. {remedy}")
        with self._phase("psf maps" + _FROM_DISK):
            self.prm_hi, self.prm_lo = self._read_psf_map("hi"), self._read_psf_map("lo")
        with self._phase("matching kernels" + _FROM_DISK):
            prm_kern = PSFRegionMap.from_geojson(str(self.f_kernel))
            misfit = _kernel_misfit(self.prm_hi, self.prm_lo, prm_kern)
            if misfit is not None:
                raise ValueError(f"{self.f_kernel} does not fit the PSF maps beside it: {misfit}. {remedy}")
            self.prm_kern = self._fit_kernel = prm_kern
        logger.info("loaded the PSF and kernel maps of the fit from %s (kernel: %s, from %s)", self.out_dir,
                    _provenance(prm_kern, "kernel_method"), _provenance(prm_kern, "kernel_psf_source"))

    def _ensure_maps(self) -> None:
        """Load the cached PSF maps and build the kernel map if missing, for a new fit.

        The hi-res map is needed as well as the lo-res one: it is the
        detection-band PSF the template build scheme reads from ``psfs[0]``
        (every ``extend_mode`` except ``'none'``).
        """
        if self.prm_lo is None or self.prm_hi is None:
            with self._phase("psf maps" + _FROM_DISK):
                if self.prm_lo is None and self.f_psf_lo.exists():
                    self.prm_lo = self._read_psf_map("lo")
                if self.prm_hi is None and self.f_psf_hi.exists():
                    self.prm_hi = self._read_psf_map("hi")
            if (not self.run_config.image_psfs and self.prm_lo is not None
                    and _provenance(self.prm_lo, "grid") != "detection"):
                self.build_psfs()  # stamps on the lo-res grid, from before 2026-12-13
        if self.prm_kern is None:
            self.build_kernels()

    def resolve_wht_hi(self) -> Path:
        """Resolve the detection-band weight map, raising if there is none.

        ``RunConfig.wht_hi`` when set, else ``sci_hi`` with the standard
        ``_sci.fits`` -> ``_wht.fits`` substitution. A run without a detection
        weight map has no calibrated detection noise, so this raises rather
        than degrading: the SNR-weighted build schemes would silently fall back
        to one sky-sigma scalar for the whole mosaic.
        """
        cfg = self.run_config
        if cfg.wht_hi is not None:
            path = Path(cfg.wht_hi)
            if not path.exists():
                raise FileNotFoundError(f"wht_hi does not exist: {path}")
            return path
        guess = Path(str(cfg.sci_hi).replace("_sci.fits", "_wht.fits"))
        if guess == Path(cfg.sci_hi) or not guess.exists():
            raise FileNotFoundError(
                "no detection-band weight map: wht_hi is unset and the standard "
                f"'_sci.fits' -> '_wht.fits' sibling of sci_hi does not exist ({guess}). "
                "Set wht_hi in the run config -- without it the detection noise is "
                "uncalibrated and the SNR-weighted build schemes fall back to a "
                "single sky-sigma scalar for the whole mosaic."
            )
        return guess

    @staticmethod
    def _bg_and_ivar_boxed(
        sci: np.ndarray,
        wht: np.ndarray,
        box: tuple[int, int, int, int] | None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``get_bg_and_ivar`` restricted to ``box``, returned full-shape.

        A trial run's arrays are full-shape but only the box was read, so the
        rest is zero. Estimating on the whole array would both fault in the
        entire mosaic and measure the noise of a field of zeros; running on
        the slice keeps the cost and the statistics on real pixels. Outside
        the box the returned ivar is zero, so those pixels carry no weight.
        """
        from .catalog import get_bg_and_ivar

        if box is None:
            return get_bg_and_ivar(sci, wht, **kwargs)
        y0, y1, x0, x1 = box
        bg_sub, ivar_sub = get_bg_and_ivar(sci[y0:y1, x0:x1], wht[y0:y1, x0:x1], **kwargs)
        ivar = np.zeros(sci.shape, dtype=ivar_sub.dtype)
        ivar[y0:y1, x0:x1] = ivar_sub
        del ivar_sub
        if bg_sub is None:  # need_bg=False
            return None, ivar
        bg = np.zeros(sci.shape, dtype=bg_sub.dtype)
        bg[y0:y1, x0:x1] = bg_sub
        return bg, ivar

    def _repair_provenance(self, pattern_halo: str) -> dict[str, str]:
        """What the repair depended on; a cache is valid only if all match."""
        cfg = self.run_config
        prov: dict[str, str] = {
            "sci_hi": str(cfg.sci_hi),
            "wht_hi": str(self.resolve_wht_hi()),
            "pattern": cfg.psf.pattern_hi,
            "halo": pattern_halo or "",
            "kwargs": json.dumps(cfg.repair_kwargs or {}, sort_keys=True),
            # A trial run only repairs its own patch, so its cache must not
            # satisfy a full-field run (or a differently-placed patch).
            "trial_box": json.dumps(getattr(self, "trial_box_hi", None)),
            # The cache holds segmap labels and FLAG_SATURATED_* values keyed
            # by catalog id, so it is only valid for the segmap and catalog it
            # was built with, and for the repair code that built it.
            "segmap": str(cfg.segmap),
            "catalog": str(cfg.catalog),
            "version": REPAIR_CACHE_VERSION,
        }
        if cfg.psf.pixfrac_hi is not None or cfg.psf.driz_kernel_hi is not None:
            prov["drizzle"] = f"{cfg.psf.driz_kernel_hi} {cfg.psf.pixfrac_hi}"
        for key in ("sci_hi", "wht_hi", "segmap", "catalog"):
            prov[key + "_mtime"] = str(int(Path(prov[key]).stat().st_mtime))
        return prov

    def _save_repair_cache(
        self,
        path: Path,
        prov: dict[str, str],
        sci0: np.ndarray, wht0: np.ndarray, seg0: np.ndarray,
        rep: dict[str, Any],
        cat0: Table,
    ) -> None:
        """Persist the repair as pixel patches + catalog flag columns.

        The repair only touches saturated cores and flag columns, so the
        cache stores diffs, not mosaics: a PATCHES bintable of changed
        pixels (sci/wht/segmap values) and a FLAGS bintable of the
        catalog's ``FLAG_SATURATED_*`` columns, holding only the ids that
        carry a nonzero flag.

        The patch table is also left on the instance as ``_repair_patches``,
        so :meth:`load_data` can replay it onto a fresh memory map instead of
        holding the repaired mosaics in anonymous memory.
        """
        from astropy.io import fits

        # Changed pixels, found one band of rows at a time. The whole-array
        # form builds three full-field boolean arrays plus the temporaries of
        # the two ORs -- 4.4 GB on a MINERVA detection grid -- at the one
        # moment the pre-repair and post-repair mosaics are both in memory.
        sci_new = np.asarray(rep["sci"])
        wht_new = np.asarray(rep["wht"])
        seg_new = np.asarray(rep["segmap"])
        ny, nx = sci0.shape
        band = max(1, (1 << 22) // max(nx, 1))  # ~4 Mpx of booleans per pass
        ys: list[np.ndarray] = []
        xs: list[np.ndarray] = []
        for y0 in range(0, ny, band):
            y1 = min(y0 + band, ny)
            # NaN != NaN: a pixel NaN before and after the repair is no change
            a, b = sci_new[y0:y1], sci0[y0:y1]
            changed = (a != b) & ~(np.isnan(a) & np.isnan(b))
            a, b = wht_new[y0:y1], wht0[y0:y1]
            changed |= (a != b) & ~(np.isnan(a) & np.isnan(b))
            changed |= seg_new[y0:y1] != seg0[y0:y1]
            by, bx = np.nonzero(changed)
            if by.size:
                ys.append(by + y0)
                xs.append(bx)
        yy = np.concatenate(ys) if ys else np.zeros(0, dtype=np.int64)
        xx = np.concatenate(xs) if xs else np.zeros(0, dtype=np.int64)
        patches = Table({
            "y": yy.astype(np.int32), "x": xx.astype(np.int32),
            "sci": np.asarray(rep["sci"])[yy, xx].astype(np.float32),
            "wht": np.asarray(rep["wht"])[yy, xx].astype(np.float32),
            "seg": np.asarray(rep["segmap"])[yy, xx].astype(np.int64),
        })
        cat = rep["catalog"]
        self._repair_patches = patches
        flag_cols = [c for c in cat.colnames if c.startswith("FLAG_SATURATED_")]
        # Only the flagged ids. A field flags a few hundred segments out of a
        # few hundred thousand sources, and the loader rebuilds each column
        # from zero, so the unflagged rows carry no information.
        keep = np.zeros(len(cat), dtype=bool)
        for c in flag_cols:
            keep |= np.asarray(cat[c]) != 0
        flags = Table({"id": np.asarray(cat["id"], np.int64)[keep]})
        for c in flag_cols:
            flags[c] = np.asarray(cat[c])[keep]
        hdr = fits.Header()
        for key, value in prov.items():
            hdr[f"HIERARCH REPAIR {key.upper()}"] = value
        hdr["NPATCH"] = len(patches)
        path.parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([
            fits.PrimaryHDU(header=hdr),
            fits.BinTableHDU(patches, name="PATCHES"),
            fits.BinTableHDU(flags, name="FLAGS"),
        ]).writeto(path, overwrite=True)
        logger.info("repair cache written: %d pixel patches, %d flag rows -> %s",
                    len(patches), len(flags), path)

    def _load_repair_cache(
        self,
        path: Path,
        prov: dict[str, str],
        sci: np.ndarray, wht0: np.ndarray, seg: np.ndarray,
        cat: Table,
    ) -> tuple[np.ndarray, np.ndarray, Table, np.ndarray] | None:
        """Apply a matching repair cache; None when absent, stale, or unreadable.

        Unreadable counts as absent. The cache is a plain optimisation -- the
        repair can always be re-run -- and by default every band of a field
        shares one path (``repair_cache_path`` resolves to ``out_dir/..``), so
        a campaign that submits its bands together can have one job reading the
        file while another is still writing it. Letting a truncated read kill
        the run would trade a recomputable cache for a lost fit.
        """
        from astropy.io import fits

        if not path.exists():
            return None
        try:
            with fits.open(path) as hdul:
                hdr = hdul[0].header
                for key, value in prov.items():
                    got = hdr.get(f"REPAIR {key.upper()}")
                    if got is None or str(got) != value:
                        logger.warning(
                            "repair cache %s is stale (%s changed); re-running repair",
                            path.name, key,
                        )
                        return None
                patches = Table(hdul["PATCHES"].data)
                flags = Table(hdul["FLAGS"].data)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            # truncated or half-written file, or one missing its tables
            # (astropy raises TypeError on table data cut short)
            logger.warning(
                "repair cache %s is unreadable (%s: %s); re-running repair",
                path.name, type(exc).__name__, exc,
            )
            return None
        wht = wht0.copy()
        _apply_repair_patches(patches, sci, seg)
        yy, xx = np.asarray(patches["y"]), np.asarray(patches["x"])
        wht[yy, xx] = np.asarray(patches["wht"], wht.dtype)
        by_id = {int(i): k for k, i in enumerate(cat["id"])}
        rows = np.array([by_id.get(int(i), -1) for i in flags["id"]], dtype=np.int64)
        hit = rows >= 0
        for col in flags.colnames:
            if col == "id":
                continue
            # rebuilt from zero, not merged: the cache lists only flagged ids,
            # so an unlisted id means "not flagged" rather than "unknown"
            cat[col] = np.zeros(len(cat), dtype=np.asarray(flags[col]).dtype)
            cat[col][rows[hit]] = np.asarray(flags[col])[hit]
        n_flagged = int(np.sum(np.any(np.column_stack(
            [np.asarray(flags[c]) != 0 for c in flags.colnames if c != "id"]
        ), axis=1))) if len(flags.colnames) > 1 else 0
        logger.info(
            "repair reloaded from cache: %d pixel patches, %d flagged rows (%s)",
            len(patches), n_flagged, path.name,
        )
        return sci, wht, cat, seg

    def _repair_halo_pattern(self) -> str:
        """Canonical large-FOV halo-grid pattern derived from ``psf.pattern_hi``.

        Keeps the prefix/detector/filter of the photometry grids and swaps
        the sampling tail for the 30" single-position halo layout:
        ``{prefix}_{det}_{filt}_MJD\\d+_FOV30_GRID1_OS4``. Building these
        is a one-off of a few minutes per detector (stpsf at 30" FOV),
        cached in ``psf.dir``; :meth:`_load_epsf` handles the build when
        ``psf.autobuild`` is on.
        """
        m = _PSF_PATTERN_RE.match(self.run_config.psf.pattern_hi.strip())
        if m is None:
            logger.warning(
                "cannot derive a halo-grid pattern from psf.pattern_hi=%r; "
                "set repair_psf_pattern explicitly",
                self.run_config.psf.pattern_hi,
            )
            return ""
        return (
            f"{m.group('prefix')}_{m.group('det')}_{m.group('filt')}"
            r"_MJD\d+_FOV30_GRID1_OS4"
        )

    def _load_halo_dpsf(self, pattern: str) -> tuple[Any, str]:
        """The PSF of the halo model of the saturation repair, with its grids loaded.

        Large-FOV grids for the halo model (halo + spikes); the core fit keeps the
        MJD-matched ``psf.pattern_hi`` ePSFs and the halo is grafted outside their
        support. Same two-PSF split as the original standalone repair flow.

        Returns:
            The ``DrizzlePSF`` and ``pattern``; ``None`` and ``""`` where the grids are
            not to be had, and ``None`` where ``pattern`` is ``psf.pattern_hi`` itself.
        """
        from .psf import DrizzlePSF

        cfg = self.run_config
        if not pattern or pattern == cfg.psf.pattern_hi:
            return None, pattern
        dpsf = DrizzlePSF(
            driz_image=str(cfg.sci_hi),
            info=(self.dpsf_hi.flt_keys, self.dpsf_hi.wcs,
                  self.dpsf_hi.footprint, self.dpsf_hi.hdrs),
            kernel=cfg.psf.driz_kernel_hi, pixfrac=cfg.psf.pixfrac_hi,
        )
        try:
            self._load_epsf(dpsf, pattern, cfg.csv_hi, "halo")
        except (FileNotFoundError, ValueError) as exc:
            # Missing grids with autobuild off, or a pattern the autobuild grammar cannot
            # parse (e.g. a legacy-order spelling): degrade to the psf.pattern_hi reach
            # instead of failing the run — the repair itself is unaffected.
            logger.warning(
                "halo PSF grids unavailable for %r (%s); flag reach "
                "limited to the psf.pattern_hi field of view",
                pattern, exc,
            )
            return None, ""
        return dpsf, pattern

    def _load_detection_ivar(
        self, sci_hi: np.ndarray, wht_hi: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Detection-band inverse variance, or None when the run does not read it.

        The weight map is always resolved (:meth:`resolve_wht_hi`, which raises
        if there is none), but its pixels are read only by the build schemes
        that weight real data against a PSF model by SNR: ``'wren'`` for every
        weight, ``'classic'`` for its low-SNR point-source branch; and by
        ``template_min_snr`` when it is positive (:meth:`_template_snr`).
        ``'default'`` and ``'psf_convolution'`` never touch ``weights[0]``, and a
        full-field hi-res weight map costs as much memory as the mosaic itself.

        Args:
            wht_hi: In-memory weight override — the saturation-repaired
                weights when ``repair_saturated`` is on, so the filled cores
                keep their restored (non-zero) weights.
        """
        from astropy.io import fits
        from .catalog import get_bg_and_ivar

        cfg = self.run_config
        path = self.resolve_wht_hi()
        mode = str(cfg.fit.get("extend_mode", _FitConfig.extend_mode) or "none").lower()
        mode = EXTEND_MODE_ALIASES.get(mode, mode)
        min_snr = float(cfg.fit.get("template_min_snr", _FitConfig.template_min_snr) or 0.0)
        if mode not in ("psf_wings", "wren", "classic") and min_snr <= 0:
            logger.info("detection weight map %s (not read: extend_mode=%r)", path.name, mode)
            return None

        if wht_hi is None:
            _check_map_grid("wht_hi", path, "sci_hi", WCS(fits.getheader(cfg.sci_hi)))
        box_hi = getattr(self, "trial_box_hi", None)
        # The detection background is measured but NOT subtracted: that would
        # change 'default' templates too. It matters for the extended schemes,
        # which blend raw data over a large halo, so get_bg_and_ivar reports its
        # median -- which is the only use this path ever had for it, hence
        # need_bg=False rather than a second mosaic-sized array here.
        _, ivar_hi = self._bg_and_ivar_boxed(
            sci_hi,
            wht_hi if wht_hi is not None else _read_image(path, box_hi),
            box_hi,
            bg_filter_sigma=cfg.bg_filter_sigma,
            label=f"detection band, {path.name}",
            need_bg=False,
        )
        logger.info("detection ivar from %s (background not subtracted)", path.name)
        return ivar_hi

    # -- step 3: data ------------------------------------------------------
    def load_data(self, kernels: bool = True) -> "Pipeline":
        """Load images/segmap/catalog, preprocess, and finish construction.

        Args:
            kernels: When ``False``, skip loading/building the PSF and kernel
                maps so data can be loaded and inspected quickly before a run
                (:meth:`run` finishes the maps later). When ``True`` and the
                run directory holds a finished fit, the maps of that fit are
                loaded as they are (:meth:`_load_fit_maps`); :meth:`run`
                reads them again and checks them against the config.
        """
        from astropy.io import fits
        from .catalog import get_bg_and_ivar

        cfg = self.run_config
        wcs_hi = WCS(fits.getheader(cfg.sci_hi))
        wcs_lo = WCS(fits.getheader(cfg.sci_lo))
        # The WCS comes from the primary header (here, in DrizzlePSF and for
        # the residual) while _read_image takes the first 2-D HDU, so a
        # multi-extension mosaic would get a blank WCS and a bin factor of 1.
        for key, w in (("sci_hi", wcs_hi), ("sci_lo", wcs_lo)):
            if w.array_shape is None:
                raise ValueError(
                    f"{key}: {getattr(cfg, key)} has no 2-D image in its primary "
                    "HDU. Write the image plane of a multi-extension mosaic as a "
                    "single-HDU file first."
                )
        # Before anything is read: a lo-res mosaic that is not nested in the
        # hi-res grid fits without an error and returns nonsense.
        _check_nested_grids(wcs_hi, wcs_hi.array_shape, wcs_lo, wcs_lo.array_shape)
        _check_map_grid("segmap", cfg.segmap, "sci_hi", wcs_hi)
        _check_map_grid("wht_lo", cfg.wht_lo, "sci_lo", wcs_lo)

        # Trial patch: read only those pixels, but into full-shape arrays so
        # nothing downstream has to know. self.trial_box_hi/_lo also scope the
        # whole-array passes (background/ivar, saturation repair), which would
        # otherwise fault in the entire mosaic and undo the saving.
        geom = cfg.trial_geometry()
        box_hi = box_lo = None
        if geom is not None:
            center, radius, margin = geom
            hdr_hi = fits.getheader(cfg.sci_hi)
            hdr_lo = fits.getheader(cfg.sci_lo)
            shape_hi = (int(hdr_hi["NAXIS2"]), int(hdr_hi["NAXIS1"]))
            shape_lo = (int(hdr_lo["NAXIS2"]), int(hdr_lo["NAXIS1"]))
            box_hi = _trial_pixel_box(wcs_hi, shape_hi, center, radius, margin)
            box_lo = _trial_pixel_box(wcs_lo, shape_lo, center, radius, margin)
            logger.warning(
                "TRIAL RUN: r=%.2f' + %.0f\" margin at (%.5f, %.5f); reading "
                "hi %dx%d of %dx%d (%.1f%%), lo %dx%d of %dx%d. Background and "
                "ivar are calibrated on the patch, so fluxes and errors will "
                "NOT match a full-field run — iterate with this, do not "
                "release it.",
                radius, margin, center[0], center[1],
                box_hi[1] - box_hi[0], box_hi[3] - box_hi[2], *shape_hi,
                100.0 * (box_hi[1] - box_hi[0]) * (box_hi[3] - box_hi[2])
                / float(shape_hi[0] * shape_hi[1]),
                box_lo[1] - box_lo[0], box_lo[3] - box_lo[2], *shape_lo,
            )
        self.trial_box_hi, self.trial_box_lo = box_hi, box_lo

        with self._phase("read inputs"):
            tmpl_hi = _read_image(cfg.sci_hi, box_hi)
            sci_lo = _read_image(cfg.sci_lo, box_lo)
            wht_lo = _read_weight(cfg.wht_lo, box_lo, cfg.wht_lo_kind)
            # Normalise the label dtype once, here at the boundary: releases differ
            # (MINERVA COSMOS ships float64 where UDS and EGS ship int32) and every
            # downstream SegmentationImage would otherwise have to defend itself.
            segmap = as_label_array(_read_image(cfg.segmap, box_hi))
            cat = Table.read(cfg.catalog)

        wht_hi_repaired: np.ndarray | None = None
        if cfg.repair_saturated and cfg.image_psfs:
            raise ValueError(
                "repair_saturated needs the STDPSF halo grids of the drizzled-PSF path; "
                "it is not available with psf.file_hi / psf.file_lo"
            )
        if cfg.repair_saturated:
            with self._phase("saturation repair") as phase:
                from .repair import repair_in_memory

                pattern_halo = cfg.repair_psf_pattern or self._repair_halo_pattern()
                _check_map_grid("wht_hi", self.resolve_wht_hi(), "sci_hi", wcs_hi)
                wht0 = _read_image(self.resolve_wht_hi(), box_hi)
                if cfg.repair_cache_path:
                    cache_path = Path(cfg.repair_cache_path)
                    if not cache_path.is_absolute():
                        # resolves against out_dir, NOT the process CWD: multi-band
                        # configs whose out_dirs share a field directory can all
                        # point at "../<field>_repair_cache.fits"
                        cache_path = self.out_dir / cache_path
                    if cache_path.is_dir() or not cache_path.suffix:
                        cache_path = cache_path / "repair_cache.fits"
                else:
                    cache_path = self.out_dir / "repaired" / "repair_cache.fits"
                prov = self._repair_provenance(pattern_halo)
                cached = None
                if cfg.repair_reuse:
                    cached = self._load_repair_cache(
                        cache_path, prov, tmpl_hi, wht0, segmap, cat
                    )
                if cached is None:
                    # only now the ePSF grids, gigabytes of them: a cached repair needs none
                    self._ensure_dpsfs(load_epsf=True)
                    wanted = pattern_halo
                    stamp_dpsf, pattern_halo = self._load_halo_dpsf(wanted)
                    if pattern_halo != wanted:  # no halo grids: a repair made without them will do
                        prov = self._repair_provenance(pattern_halo)
                        if cfg.repair_reuse:
                            cached = self._load_repair_cache(
                                cache_path, prov, tmpl_hi, wht0, segmap, cat
                            )
                if cached is not None:
                    phase.from_disk()
                    tmpl_hi, wht_hi_repaired, cat = cached[0], cached[1], cached[2]
                    segmap = as_label_array(cached[3])
                else:
                    sci0 = tmpl_hi.copy()
                    seg0 = segmap.copy()
                    rep = repair_in_memory(
                        tmpl_hi, wht0,
                        dpsf=self.dpsf_hi, wcs=wcs_hi, psf_pattern=cfg.psf.pattern_hi,
                        catalog=cat, segmap=segmap,
                        stamp_dpsf=stamp_dpsf,
                        stamp_pattern=pattern_halo or None,
                        out_dir=self.out_dir / "repaired",
                        plots=cfg.scene_plots,
                        **(cfg.repair_kwargs or {}),
                    )
                    self._save_repair_cache(cache_path, prov, sci0, wht0, seg0, rep, cat)
                    # the pre-repair snapshots exist only to be written to the
                    # cache, and they are two mosaic-sized arrays
                    del sci0, seg0
                    wht_hi_repaired = rep["wht"]
                    cat = rep["catalog"]
                    # `repair_saturated_holes` returns fresh full-field copies of
                    # sci and segmap (saturate.py:733), so holding them costs two
                    # mosaics of anonymous memory for a result that differs from
                    # the inputs only over the saturated cores. Replay the patch
                    # table onto fresh maps of the originals instead, exactly as
                    # the reuse path above does: astropy maps a read-only HDU
                    # copy-on-write, so only the patched pages go private and the
                    # rest stays evictable page cache.
                    tmpl_hi = _read_image(cfg.sci_hi, box_hi)
                    segmap = as_label_array(_read_image(cfg.segmap, box_hi))
                    _apply_repair_patches(self._repair_patches, tmpl_hi, segmap)
                    del rep
                # the raw hi-res weight map is superseded by the repaired one
                del wht0

        if cfg.footprint_filter:
            scale_hi = proj_plane_pixel_scales(wcs_hi)[0]
            scale_lo = proj_plane_pixel_scales(wcs_lo)[0]
            k = round(float(scale_lo / scale_hi))
            ix = np.clip((np.asarray(cat["x"]) / k).astype(int), 0, wht_lo.shape[1] - 1)
            iy = np.clip((np.asarray(cat["y"]) / k).astype(int), 0, wht_lo.shape[0] - 1)
            cat = cat[wht_lo[iy, ix] > 0]
            logger.info("%d sources inside the lo-res footprint", len(cat))
            # And inside the *detection* footprint. A combined catalog and
            # segmap can name sources another band saw and this one did not:
            # the segment is there, the data are not, and a template built on
            # blank pixels fits nothing while absorbing its neighbours' flux.
            # extract_templates makes the same test per source; doing it here
            # too keeps them out of the catalog the fit reports on.
            if wht_hi_repaired is not None and np.any(wht_hi_repaired > 0):
                jx = np.clip(np.asarray(cat["x"]).astype(int), 0,
                             wht_hi_repaired.shape[1] - 1)
                jy = np.clip(np.asarray(cat["y"]).astype(int), 0,
                             wht_hi_repaired.shape[0] - 1)
                covered = np.asarray(wht_hi_repaired[jy, jx]) > 0
                if not covered.all():
                    logger.info(
                        "%d source(s) dropped: no detection-band coverage",
                        int((~covered).sum()),
                    )
                    cat = cat[covered]

        if geom is not None:
            import astropy.units as u
            from astropy.coordinates import SkyCoord

            center, radius, _margin = geom
            coords = SkyCoord(
                ra=np.asarray(cat["ra"], float) * u.deg,
                dec=np.asarray(cat["dec"], float) * u.deg,
            )
            ref = SkyCoord(ra=center[0] * u.deg, dec=center[1] * u.deg)
            cat = cat[coords.separation(ref) < radius * u.arcmin]
            logger.info("trial radius %.2f': %d sources", radius, len(cat))

        with self._phase("background + ivar"):
            bg, ivar = self._bg_and_ivar_boxed(
                sci_lo, wht_lo, box_lo,
                bg_filter_sigma=cfg.bg_filter_sigma,
                mask_passes=cfg.bg_mask_passes,
                label=f"{self._filter_lo() or 'lo band'}, {Path(cfg.wht_lo).name}"
                      f"{' (1/rms^2)' if cfg.wht_lo_kind == 'rms' else ''}",
            )
            sky_start = 0.0
            if cfg.fit["fit_sky"]:
                # the fit finds the sky per scene (group_sky.py): take off one
                # constant only, so that the grouping starts near zero sky
                sky_start = float(np.median(bg[bg != 0])) if np.any(bg) else 0.0
                bg[bg != 0] = sky_start
                logger.info("fit_sky: background map not subtracted, only its median %.4g", sky_start)
            # Background subtraction and the non-finite guard, over the trial box
            # only. Whole-array arithmetic here would touch every page and fault
            # the mosaic that was deliberately not read back into memory; outside
            # the box the arrays are zero, which is already what the guard wants.
            sl_lo = _box_slice(box_lo)
            # np.zeros, not np.zeros_like: zeros_like is empty_like + memset and
            # so writes every page, which on a trial run materialises the whole
            # grid that was deliberately never read
            sci_fit = np.zeros(sci_lo.shape, dtype=sci_lo.dtype)
            sub = sci_lo[sl_lo] - bg[sl_lo]
            # zero non-finite pixels in image AND weight so they carry no information
            bad = ~np.isfinite(sub)
            sub[bad] = 0.0
            sci_fit[sl_lo] = sub
            ivar_box = ivar[sl_lo]
            # the noise of a noise map over that of the calibrated weights (1 / sigma_true):
            # the draws behind the errors under a flux bound take the former. A weight map in
            # arbitrary units (ivar) has no noise of its own to take
            seen = (wht_lo[sl_lo] > 0) & (ivar_box > 0)
            if cfg.wht_lo_kind == "rms" and seen.any():
                self.weight_noise = float(np.sqrt(np.median(ivar_box[seen] / wht_lo[sl_lo][seen])))
            ivar_box[bad] = 0.0
            ivar_box[~np.isfinite(ivar_box)] = 0.0

            ivar_hi = self._load_detection_ivar(tmpl_hi, wht_hi=wht_hi_repaired)
            sl_hi = _box_slice(box_hi)
            tmpl_box = tmpl_hi[sl_hi]
            bad_hi = ~np.isfinite(tmpl_box)
            tmpl_box[bad_hi] = 0.0
            if ivar_hi is not None:
                ivar_hi_box = ivar_hi[sl_hi]
                ivar_hi_box[bad_hi] = 0.0
                ivar_hi_box[~np.isfinite(ivar_hi_box)] = 0.0

        if kernels:
            if self.prm_kern is None and self.f_fit_table.exists():
                self._load_fit_maps()
            else:
                self._ensure_maps()
            self._release_epsf()

        # finish construction: regular __init__ on the loaded products.
        # psfs[0] is the hi-res map, which template extension needs; it is None
        # only when the maps were skipped (``kernels=False``), and `run` builds
        # them before it reaches the extension.
        Pipeline.__init__(
            self,
            [tmpl_hi, sci_fit],
            segmap,
            weights=[ivar_hi, ivar],
            catalog=cat,
            # psfs[0] is the detection-band map: template extension / the
            # 'wren' and 'classic' build schemes look up their detection PSF
            # there. Only fitted bands (ifilt >= 1) feed the throughput and
            # PSF-EE bookkeeping, so index 0 is inert for those.
            psfs=[self.prm_hi, self.prm_lo],
            kernels=[None, self.prm_kern],
            wcs=[wcs_hi, wcs_lo],
            config=_FitConfig(**cfg.fit),
        )
        self.sky_start = sky_start
        # __init__ resets the trial boxes; they describe the data just loaded,
        # so restore them for the repair provenance and the detection-band ivar
        self.trial_box_hi, self.trial_box_lo = box_hi, box_lo
        return self

    # -- config snapshot + resume ------------------------------------------
    def save_config(self, path: str | Path | None = None) -> Path:
        """Write the fully-explicit run config to ``out_dir/<name>.json``.

        Every :class:`RunConfig` field and every *used* :class:`FitConfig`
        setting is written with its resolved value, so the run stays
        repeatable even if code defaults change later. Settings of template
        build schemes the run did not select (``wren_*``/``classic_*`` for
        other ``extend_mode`` values) are omitted. :meth:`run` calls this
        automatically; :meth:`from_config` accepts the snapshot (or its
        directory) back.
        """
        from dataclasses import asdict, replace
        from datetime import date

        if getattr(self, "config", None) is not None:
            fit = asdict(self.config)
        else:
            fit = asdict(_FitConfig(**self.run_config.fit))
        # drop settings of template build schemes this run did not use
        mode = fit.get("extend_mode", "default")
        for prefix in {"wren": ("classic_",), "classic": ("wren_",)}.get(
            mode, ("wren_", "classic_")
        ):
            fit = {k: v for k, v in fit.items() if not k.startswith(prefix)}
        cfg = replace(self.run_config, fit=fit)
        out = Path(path) if path is not None else self.f_config
        header = (
            f"# full '{cfg.name}' run config snapshot, {date.today()}: all\n"
            "# RunConfig and FitConfig settings explicit (Pipeline.save_config)\n"
        )
        out.write_text(header + json.dumps(asdict(cfg), indent=2) + "\n")
        logger.info("wrote full run config to %s", out)
        return out

    def load_outputs(self) -> "Pipeline":
        """Load a previous run's products from ``out_dir`` (fresh-session resume).

        Reads the fit table and residual image written by :meth:`write_outputs`.
        Catalog-level diagnostics work directly on ``self.table``; image-based
        diagnostics additionally need :meth:`load_data`.
        """
        from astropy.io import fits

        if getattr(self, "run_config", None) is None:
            raise RuntimeError("load_outputs requires a config-driven Pipeline")
        self.scene_fit = None
        if self.f_fit_table.exists():
            # hdu=1 explicitly: the file carries a SCENES extension too, and a
            # bare read warns about the ambiguity before picking this one
            self.table = Table.read(self.f_fit_table, hdu=1)
            logger.info("loaded %s (%d rows)", self.f_fit_table.name, len(self.table))
            with fits.open(self.f_fit_table) as hdul:
                has_scenes = "SCENES" in [h.name for h in hdul]
            if has_scenes:
                self.scene_fit = Table.read(self.f_fit_table, hdu="SCENES")
                logger.info("loaded %s[SCENES] (%d scenes)",
                            self.f_fit_table.name, len(self.scene_fit))
        else:
            logger.warning("no fit table %s", self.f_fit_table)
        if self.f_residual.exists():
            self.residuals = [fits.getdata(self.f_residual)]
            logger.info("loaded %s", self.f_residual.name)
        else:
            logger.warning("no residual image %s", self.f_residual)
        if self.f_templates.exists():
            self.template_table = Table.read(self.f_templates)
            logger.info(
                "loaded %s (%d templates)", self.f_templates.name, len(self.template_table)
            )
        else:
            self.template_table = None
            logger.warning("no template table %s (older run?)", self.f_templates)
        return self

    def _allocate_residual(self, image: np.ndarray, ifilt: int) -> np.ndarray:
        """Zero-filled residual accumulator, file-backed where possible.

        The residual is written to :attr:`f_residual` at the end of the run
        either way, so mapping that file's data section costs no extra disk
        and turns a full reference-grid array of dirty anonymous pages (3.5 GB
        on a MINERVA field) into file pages the kernel can flush and evict.
        The access pattern suits it: scattered writes over scene bounding
        boxes, then one sequential subtract, then stamp-sized reads.

        Falls back to anonymous memory for API-driven runs (no output path)
        and for bands past the first, which have nowhere distinct to live.
        """
        if getattr(self, "run_config", None) is None or ifilt != 1:
            return np.zeros(image.shape, dtype=image.dtype)
        try:
            return self._residual_memmap(image.shape)
        except OSError as exc:
            logger.warning(
                "could not map %s (%s); accumulating the residual in memory",
                self.f_residual.name, exc,
            )
            return np.zeros(image.shape, dtype=image.dtype)

    def _residual_box(self, scenes: Sequence["Scene"], k: int) -> tuple[int, int, int, int] | None:
        """Pixels of the fit grid where a trial run's image or model is not zero; None for a full field.

        The trial box, out to whole sky blocks (8 native pixels of ``k`` fit pixels, the unit in
        which ``fit_sky`` subtracts the sky), and the scenes that reach beyond it.
        """
        if self.trial_box_lo is None:
            return None
        y0, y1, x0, x1 = self.trial_box_lo
        b = 8 * k
        y0, y1, x0, x1 = zip((y0 // 8 * b, -(-y1 // 8) * b - 1, x0 // 8 * b, -(-x1 // 8) * b - 1),
                             *(s.bbox for s in scenes))
        return min(y0), max(y1) + 1, min(x0), max(x1) + 1

    def _residual_memmap(self, shape: tuple[int, int]) -> np.memmap:
        """Create ``f_residual`` at full size and map its data section.

        Writes the FITS header, then extends the file with ``truncate`` --
        which leaves it sparse, so blocks are allocated only as pages are
        written, and a trial patch costs the patch. The map is big-endian
        because that is what FITS stores; numpy handles the mixed byte order
        in the accumulate and the subtract, and :meth:`write_outputs` then has
        only the header left to finish.
        """
        from astropy.io import fits

        cfg = self.run_config
        path = self.f_residual
        path.parent.mkdir(parents=True, exist_ok=True)
        with _quiet_hierarch_warnings():
            hdr = fits.getheader(cfg.sci_hi).copy()
            for key in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
                        "EXTEND", "BSCALE", "BZERO"):
                hdr.remove(key, ignore_missing=True, remove_all=True)
            hdu = fits.PrimaryHDU(data=np.zeros((1, 1), dtype=np.float32), header=hdr)
            hdu.header["NAXIS1"] = int(shape[1])
            hdu.header["NAXIS2"] = int(shape[0])
            head = hdu.header.tostring(padding=True).encode("ascii")
        nbytes = int(shape[0]) * int(shape[1]) * 4
        total = len(head) + nbytes
        with open(path, "wb") as fh:
            fh.write(head)
            fh.truncate(-(-total // 2880) * 2880)  # FITS pads to 2880 blocks
        res = np.memmap(path, dtype=">f4", mode="r+", offset=len(head), shape=shape)
        logger.info("residual accumulating into %s (%s, file-backed)",
                    path.name, human_bytes(nbytes))
        return res

    def _scene_pixels_needed(self) -> bool:
        """Whether anything after the solve still reads a scene's band pixels.

        ``Scene.plot`` and ``Scene.residual`` mask on ``scene.weights``, so the
        weight map survives the end of the solve only until the scene figures
        are drawn. A run driven directly through the API (no ``run_config``)
        keeps everything: the caller owns the instance and may plot at any
        point.
        """
        cfg = getattr(self, "run_config", None)
        return cfg is None or bool(cfg.scene_plots)

    def _release_scene_weights(self, scenes: Sequence["Scene"] | None = None) -> None:
        """Drop the band weight map from scenes once nothing reads it.

        The weights are last read by the aperture errors and by the scene
        figures; on the upsample path they are a full reference-grid
        array (3.5 GB on a MINERVA field) that every ``Scene`` holds a
        reference to, so without this they would stay alive to the end of the
        process. ``Scene.solve`` refuses to run without them, which is the
        intended failure: the fit is over.

        Args:
            scenes: One band's scenes. Defaults to every band recorded on the
                instance.
        """
        bands = [scenes] if scenes is not None else (getattr(self, "all_scenes", []) or [])
        released = 0
        for band in bands:
            for s in band:
                if getattr(s, "weights", None) is not None:
                    s.weights = None
                    released += 1
        if released:
            logger.info(
                "released the band weight map from %d scene(s); memory: %.1f GB",
                released, memory(),
            )

    def _template_fit_table(self) -> Table:
        """Per-template fit state of the first fitted band as a flat table.

        Records what a deterministic template rebuild cannot re-derive:
        per-component fitted amplitudes/errors, the applied astrometric
        shifts, and scene membership.
        """
        scene_of = {id(t): s.id for s in (self.scenes or []) for t in s.templates}
        rows = []
        for t in self.all_templates[0]:
            pid = t.id_parent if getattr(t, "parent_id", None) is not None else t.id
            x, y = t.position_original
            dx, dy = (float(v) for v in t.shifted[:2])
            rows.append(
                (int(t.id), int(pid), float(x), float(y), dx, dy,
                 float(t.flux), float(t.err), int(scene_of.get(id(t), 0)))
            )
        return Table(
            rows=rows,
            names=["id", "id_parent", "x", "y", "dx", "dy", "flux", "err", "id_scene"],
        )

    def write_scene_catalog(self, path: str | Path) -> Table:
        """Write the human-readable per-scene summary and return it.

        Deliberately short: this file is for reading. Everything the solver
        recorded per scene -- iteration counts, step sizes, the robust-pass
        verdict, and the shift coefficients -- is in the ``SCENES`` extension
        of the fit table, which is what a machine should read.

        ``dx``, ``dy`` are the *applied* shift field sampled at the scene
        centre, so they stay a summary of what the sources actually moved
        rather than the last pass's coefficients, which is a different and
        smaller thing. ``flag_astrom`` is 0 converged, 1 not converged and
        therefore fitted at zero shift (``dx``, ``dy`` read 0), -1 no shift
        fitted.

        Public because a run that died drawing figures re-emits this from a
        reloaded fit, and it has to be the same file either way.

        ``dx_fit``, ``dy_fit`` are the shift the scene's own fit left and
        ``dx_field``, ``dy_field`` the shift field of its trusted neighbors
        from the post-run field check (NaN where it did not run). They differ
        from ``dx``, ``dy`` only where the check replaced the shift by the
        field (``flag_astrom`` 2).
        """
        cfg = self.run_config
        # chi2 is judged against the residual with *every* scene's model
        # subtracted; Scene.residual() keeps the neighbours' light and would
        # charge it to this scene.
        residuals = getattr(self, "residuals", None)
        global_residual = residuals[0] if residuals else None
        rows = []
        for s in self.scenes:
            xy = np.mean([t.position_original for t in s.templates], axis=0)
            ra, dec = self.wcs[0].wcs_pix2world([xy], 0)[0]
            # The scene's total shift at the centroid of its own templates,
            # taken as the plain mean of what was actually applied. See
            # Scene.mean_shift for why this is not a field evaluation.
            dx, dy = s.mean_shift()
            fit = getattr(s, "astrom_fit_shift", None) or (dx, dy)
            fld = getattr(s, "astrom_field", None) or (np.nan, np.nan)
            anchors = getattr(s, "is_bright", None)
            rep = getattr(s, "anchor_report", None)
            applied = bool(rep is not None and rep.applied)
            rows.append(
                (s.id, len(s.templates),
                 0 if anchors is None else int(np.sum(anchors)), ra, dec,
                 float(dx), float(dy), float(fit[0]), float(fit[1]),
                 float(fld[0]), float(fld[1]), s.shift_error(), s.shift_scatter(),
                 float(rep.sys_floor) if applied else np.nan,
                 s.chi2_dof(global_residual),
                 _scene_flag_astrom(s))
            )
        table = Table(
            rows=rows,
            names=["id", "n_templates", "n_anchor", "ra", "dec", "dx", "dy",
                   "dx_fit", "dy_fit", "dx_field", "dy_field",
                   "sigma_shift", "shift_rms", "astrom_floor", "chi2_dof",
                   "flag_astrom"],
        )
        if any(s.sky is not None for s in self.scenes):  # FitConfig.fit_sky
            table["sky"] = [s.sky for s in self.scenes]
            table["sky_err"] = [s.sky_err for s in self.scenes]
        # No viewer, no column: a guessed URL is worse than none, since the
        # fields do not agree on whether the release is part of the path.
        viewer = (cfg.fitsmap_url or "") if cfg is not None else ""
        if viewer and "://" not in viewer:
            viewer = f"{FITSMAP_URL}/{viewer.strip('/')}"  # bare <field>/<release>
        if viewer:
            table["minerva_link"] = [
                f"{viewer.rstrip('/')}/?ra={ra:.7f}&dec={dec:.7f}&zoom=7"
                for ra, dec in zip(table["ra"], table["dec"])
            ]
        table.write(str(path), format="ascii.csv", overwrite=True)
        return table

    def _scenes_to_plot(self, table: Table) -> list:
        """The scenes that get a diagnostic PNG, capped by ``scene_plots_max``.

        A full field solves ~1600 scenes and nobody reads 1600 figures, so the
        cap keeps the two kinds worth reading: the worst-fitted, by reduced
        chi2 over the global residual, and the ones whose anchors disagreed
        most, by the robust pass's systematic floor. Half the budget each.

        The floor is NaN wherever the robust pass declined to judge (too few
        usable anchors for ``FitConfig.scene_minimum_anchors``), which on a
        real field is most scenes, so its half tops up from the chi2 ranking
        rather than going unspent.

        Args:
            table: the scene catalog as :meth:`write_scene_catalog` returned
                it, in ``self.scenes`` order.

        Returns:
            Scenes to plot, in scene order.
        """
        cfg = self.run_config
        n_max = int(getattr(cfg, "scene_plots_max", 0) or 0)
        if n_max <= 0 or len(self.scenes) <= n_max:
            return list(self.scenes)

        def _rank(column: str) -> list[int]:
            """Scene ids by descending ``column``, dropping non-finite rows."""
            v = np.asarray(table[column], dtype=float)
            ids = np.asarray(table["id"], dtype=int)
            keep = np.flatnonzero(np.isfinite(v))
            return [int(i) for i in ids[keep[np.argsort(-v[keep])]]]

        by_chi2, by_floor = _rank("chi2_dof"), _rank("astrom_floor")
        picked: list[int] = []
        seen: set[int] = set()

        def _take(ids: list[int], upto: int) -> None:
            for sid in ids:
                if len(picked) >= upto:
                    return
                if sid not in seen:
                    seen.add(sid)
                    picked.append(sid)

        _take(by_chi2, n_max // 2)
        n_chi2 = len(picked)
        _take(by_floor, n_max)  # the other half, skipping any already picked
        n_floor = len(picked) - n_chi2
        _take(by_chi2, n_max)  # ... and back to chi2 if the floors ran out
        logger.info(
            "[scenes] plotting %d of %d scenes (scene_plots_max=%d): %d worst "
            "chi2_dof, %d largest astrom_floor, %d further chi2_dof",
            len(picked), len(self.scenes), n_max, n_chi2, n_floor,
            len(picked) - n_chi2 - n_floor,
        )
        return [s for s in self.scenes if int(s.id) in seen]

    def restore_scene_fit(self, scenes: Sequence[Any]) -> int:
        """Put the ``SCENES`` extension back onto regrouped scene objects.

        ``load_fit`` does not rebuild scenes -- membership survives as
        ``id_scene`` and the caller regroups from it -- so the solver state
        those scenes never had is reattached here, matched by scene id.
        Restores the shift coefficients and their basis, the astrometry
        counters and the robust-pass verdict, which is everything
        :meth:`write_scene_catalog` and :meth:`plot_shift_field` read.

        Returns the number of scenes matched, and does nothing when the fit
        table has no such extension -- runs written before it existed reload
        exactly as they did.
        """
        table = getattr(self, "scene_fit", None)
        if table is None:
            return 0
        by_id = {int(r["id"]): r for r in table}
        matched = 0
        for s in scenes:
            row = by_id.get(int(s.id))
            if row is None:
                continue
            order = int(row["shift_order"])
            if order >= 0 and int(row["n_coeff"]) > 0:
                s.shifts = np.asarray(row["shift_coeff"][: int(row["n_coeff"])], float)
                # `basis` is the per-template design, rebuilt on demand by the
                # evaluators; only the normalisation has to survive the trip
                s.shift_basis = [None,
                                 (float(row["shift_x0"]), float(row["shift_y0"])),
                                 (float(row["shift_sx"]), float(row["shift_sy"]))]
            s.astrom_niter = int(row["astrom_niter"])
            conv = int(row["astrom_converged"])
            s.astrom_converged = None if conv < 0 else bool(conv)
            step = float(row["astrom_step"])
            s.astrom_step = None if np.isnan(step) else step
            if "astrom_replaced" in table.colnames:  # the post-run field check
                fit = (float(row["dx_fit"]), float(row["dy_fit"]))
                fld = (float(row["dx_field"]), float(row["dy_field"]))
                s.astrom_fit_shift = None if np.isnan(fit).any() else fit
                s.astrom_field = None if np.isnan(fld).any() else fld
                s.astrom_field_replaced = bool(row["astrom_replaced"])
                if "field_source" in table.colnames:
                    s.astrom_field_source = str(row["field_source"]).strip() or None
            matched += 1
        return matched

    def _band_label(self, ifilt: int) -> str:
        """Name one of ``self.images`` for a log line.

        ``image 1`` says nothing in a run log that is read weeks later beside
        sixteen other bands, so name the file. A run config describes one
        reference and one lo-res band; a pipeline driven directly can hold
        more, and those keep the index rather than borrowing a name.
        """
        cfg = getattr(self, "run_config", None)
        path = None if cfg is None else (cfg.sci_hi, cfg.sci_lo)[ifilt] if ifilt < 2 else None
        if not path:
            return f"image {ifilt}"
        name = Path(path).name
        filt = self._filter_lo() if ifilt else ""
        return f"{filt} ({name})" if filt else name

    def _scene_fit_table(self) -> Table:
        """Per-scene fit state: the shift field the anchors solved.

        The per-template table records the shift each source *received*; this
        records where that came from. ``shift_coeff`` with ``shift_order`` and
        the ``(x0, y0, sx, sy)`` normalisation are exactly the arguments of
        :meth:`AstroCorrect.build_poly_predictor`, so the field can be
        evaluated anywhere rather than only at the sources that sampled it.

        Two things it is not, both of which matter when reading it back:

        * **The last pass, not the sum of them.** ``Scene.solve`` overwrites
          ``shifts`` on every astrometric pass, so a scene with
          ``astrom_niter`` above 1 kept only the final pass's coefficients.
          The total offset a source ended up with is the per-template ``dx``,
          ``dy`` of ``<name>_templates.fits``, and refitting those is what
          :meth:`_scene_shift_samples` does.
        * **Undamped.** The applied shift is ``astrom_damping`` times this
          field, so the factor is stored beside it rather than left to the
          config that happened to be in force.

        ``shift_coeff`` is padded with NaN to the widest order in the run and
        cut back with ``n_coeff``; ``shift_order`` is -1 for a scene that
        solved no shifts, which includes every scene when astrometry is off.
        Order is per scene, not per run -- a saturated scene is forced to 0 so
        its fragments move rigidly.
        """
        damping = float(getattr(self.config, "astrom_damping", 1.0))
        widths = [len(s.shifts) for s in self.scenes
                  if getattr(s, "shifts", None) is not None]
        nmax = max(widths) if widths else 1
        coeff = np.full((len(self.scenes), nmax), np.nan)
        residuals = getattr(self, "residuals", None)
        sc_residual = residuals[0] if residuals else None

        rows = []
        for i, s in enumerate(self.scenes):
            xy = np.mean([t.position_original for t in s.templates], axis=0)
            ra, dec = self.wcs[0].wcs_pix2world([xy], 0)[0]

            shifts = getattr(s, "shifts", None)
            basis = getattr(s, "shift_basis", None)
            order = _cheb_order_from_coeffs(shifts)
            if order is None or basis is None:
                order, ncoef = -1, 0
                x0 = y0 = sx = sy = np.nan
            else:
                ncoef = len(shifts)
                coeff[i, :ncoef] = np.asarray(shifts, dtype=float)
                _, (x0, y0), (sx, sy) = basis

            rep = getattr(s, "anchor_report", None)
            applied = bool(rep is not None and rep.applied)
            anchors = getattr(s, "is_bright", None)
            rows.append(
                (int(s.id), len(s.templates),
                 0 if anchors is None else int(anchors.sum()),
                 float(xy[0]), float(xy[1]), float(ra), float(dec),
                 int(order), int(ncoef),
                 float(x0), float(y0), float(sx), float(sy),
                 damping if order >= 0 else np.nan,
                 int(s.astrom_niter),
                 -1 if s.astrom_converged is None else int(s.astrom_converged),
                 float(s.astrom_step if s.astrom_step is not None else np.nan),
                 int(applied),
                 int(rep.n_rejected) if applied else -1,
                 float(rep.sys_floor) if applied else np.nan,
                 float(rep.n_eff) if applied else np.nan,
                 s.shift_scatter(), s.shift_error(), s.chi2_dof(sc_residual))
            )
        table = Table(
            rows=rows,
            names=["id", "n_templates", "n_anchor", "x", "y", "ra", "dec",
                   "shift_order", "n_coeff",
                   "shift_x0", "shift_y0", "shift_sx", "shift_sy",
                   "astrom_damping",
                   "astrom_niter", "astrom_converged", "astrom_step",
                   "astrom_robust", "astrom_nreject", "astrom_floor",
                   "astrom_neff", "shift_rms", "sigma_shift", "chi2_dof"],
        )
        # The post-run field check, for write_scene_catalog after a reload:
        # the shift the scene's own fit left, the field of its neighbors (NaN
        # where the check did not run or found no neighbors), where that field
        # came from ("" without the check) and whether it replaced the shift.
        fit = [getattr(s, "astrom_fit_shift", None) or (np.nan, np.nan) for s in self.scenes]
        fld = [getattr(s, "astrom_field", None) or (np.nan, np.nan) for s in self.scenes]
        table["dx_fit"] = np.array([f[0] for f in fit], dtype=float)
        table["dy_fit"] = np.array([f[1] for f in fit], dtype=float)
        table["dx_field"] = np.array([f[0] for f in fld], dtype=float)
        table["dy_field"] = np.array([f[1] for f in fld], dtype=float)
        table["field_source"] = np.array(
            [getattr(s, "astrom_field_source", None) or "" for s in self.scenes], dtype="U10"
        )
        table["astrom_replaced"] = np.array(
            [int(getattr(s, "astrom_field_replaced", False)) for s in self.scenes], dtype=int
        )
        table["shift_coeff"] = coeff
        return table

    # -- inspection --------------------------------------------------------
    def __repr__(self) -> str:
        cfg = getattr(self, "run_config", None)
        name = f" {cfg.name!r}" if cfg is not None else ""
        if getattr(self, "table", None) is not None:
            stage = "fitted"
        elif getattr(self, "images", None) is None:
            stage = "configured"
        else:
            stage = "loaded"
        nimg = len(self.images) if getattr(self, "images", None) is not None else 0
        cat = getattr(self, "catalog", None)
        nsrc = len(cat) if cat is not None else 0
        return f"<Pipeline{name} [{stage}] images={nimg} sources={nsrc}>"

    def info(self) -> str:
        """Print and return a summary of config, inputs, data, maps, and results.

        Usable at every stage: after :meth:`from_config` it reports the input
        files (existence, size, shape from the FITS headers, frame counts)
        without reading pixel data; after :meth:`load_data` it adds the loaded
        images/segmap/catalog; after :meth:`run` the fit products.
        """
        from astropy.io import fits

        lines = [repr(self)]
        cfg = getattr(self, "run_config", None)
        if cfg is not None:
            lines.append(f"config: out_dir={self.out_dir}")
            keys = ["sci_hi", "wht_hi", "segmap", "catalog", "sci_lo", "wht_lo",
                    "csv_hi", "csv_lo"]
            for key in keys:
                if key == "wht_hi":
                    try:  # unset -> derived from sci_hi; report what will be used
                        path = self.resolve_wht_hi()
                    except FileNotFoundError:
                        lines.append(f"  {key:8s} MISSING  (unset, no '_wht' sibling of sci_hi)")
                        continue
                else:
                    if getattr(cfg, key) is None:
                        lines.append(f"  {key:8s} unset    (PSFs from psf.file_hi / psf.file_lo)")
                        continue
                    path = Path(getattr(cfg, key))
                if not path.exists():
                    lines.append(f"  {key:8s} MISSING  {path}")
                    continue
                desc = f"{human_bytes(path.stat().st_size):>10s}"
                try:
                    if path.suffix == ".csv":
                        desc += f"  {sum(1 for _ in open(path)) - 1} frames"
                    elif key == "catalog":
                        desc += f"  {fits.getheader(path, 1)['NAXIS2']} rows"
                    else:
                        hdr = fits.getheader(path)
                        desc += f"  {hdr['NAXIS2']}x{hdr['NAXIS1']}"
                except Exception as exc:
                    desc += f"  (unreadable: {exc})"
                lines.append(f"  {key:8s} {desc}  {path}")
            for label, f in (
                ("psf_hi", self.f_psf_hi),
                ("psf_lo", self.f_psf_lo),
                ("kernel", self.f_kernel),
            ):
                state = "cached" if f.exists() else "not built"
                lines.append(f"  map {label:6s} {state}  {f.name}")
            for label, f in (
                ("config", self.f_config),
                ("table", self.f_fit_table),
                ("residual", self.f_residual),
            ):
                state = "present" if f.exists() else "absent"
                lines.append(f"  out {label:8s} {state}  {f.name}")

        if getattr(self, "images", None) is None:
            lines.append("data: not loaded (load_data() reads images and catalog)")
        else:
            lines.append("data:")
            for i, img in enumerate(self.images):
                if img is None:
                    continue
                ps = self._pixel_scale_arcsec(self.wcs[i]) if self.wcs is not None else None
                pstxt = f"  {ps * 1000:.0f} mas/pix" if ps else ""
                wht = self.weights[i] if self.weights is not None else None
                whttxt = "  +weight" if wht is not None else ""
                lines.append(
                    f"  image[{i}]  {img.shape[0]}x{img.shape[1]} {img.dtype}{pstxt}{whttxt}"
                )
            seg = np.asarray(self.segmap)
            lines.append(f"  segmap    {seg.shape[0]}x{seg.shape[1]}  max label {int(seg.max())}")
            cat = getattr(self, "catalog", None)
            if cat is not None:
                cols = ", ".join(cat.colnames[:10])
                more = f" (+{len(cat.colnames) - 10} more)" if len(cat.colnames) > 10 else ""
                lines.append(f"  catalog   {len(cat)} rows: {cols}{more}")

        for label in ("prm_hi", "prm_lo", "prm_kern"):
            prm = getattr(self, label, None)
            if prm is None:
                continue
            stamp = ""
            if getattr(prm, "psfs", None) is not None:
                stamp = f", stamps {np.asarray(prm.psfs).shape[-1]} px"
            lines.append(f"  {label:8s} {len(prm.regions)} regions{stamp}")

        table = getattr(self, "table", None)
        if table is not None:
            fluxcols = [c for c in table.colnames if c.startswith("flux_")]
            lines.append(
                f"results: table {len(table)} rows ({', '.join(fluxcols)}); "
                f"{len(getattr(self, 'residuals', []))} residual image(s)"
            )
            if getattr(self, "all_scenes", None):
                lines.append(f"  scenes per band: {[len(s) for s in self.all_scenes]}")

        text = "\n".join(lines)
        print(text)
        return text

    def plot_inputs(
        self,
        *,
        sources: bool = True,
        save: str | os.PathLike | None = None,
    ):
        """Quicklook of the loaded inputs: hi-res, lo-res, weight, and segmap.

        Shows ``images[0]``, the last low-resolution image, that image's
        inverse-variance weight map (panel left blank when no weights are
        loaded), and the segmentation map.  Requires loaded data (after
        :meth:`load_data` or the array constructor).

        Args:
            sources: Overlay catalog positions on the hi-res panel.
            save: Optional path to save the figure to.

        Returns:
            Tuple of the created figure and its flat array of axes.
        """
        import matplotlib.pyplot as plt
        from photutils.segmentation import SegmentationImage

        if getattr(self, "images", None) is None:
            raise RuntimeError("no data loaded; call load_data() first")

        img_hi = self.images[0]
        img_lo = self.images[-1]
        wht_lo = self.weights[-1] if self.weights is not None else None
        seg = np.asarray(self.segmap)

        fig, axes = plt.subplots(2, 2, figsize=(12, 12 * img_hi.shape[0] / img_hi.shape[1]))
        axes = axes.flatten()

        self._imshow_scaled(axes[0], img_hi)
        axes[0].set_title(f"images[0] hi-res {img_hi.shape[0]}x{img_hi.shape[1]}")
        cat = getattr(self, "catalog", None)
        if sources and cat is not None:
            axes[0].scatter(
                cat["x"], cat["y"], s=8, facecolors="none", edgecolors="tab:red", lw=0.5
            )
        self._imshow_scaled(axes[1], img_lo)
        axes[1].set_title(f"images[{len(self.images) - 1}] lo-res {img_lo.shape[0]}x{img_lo.shape[1]}")
        if wht_lo is not None:
            self._imshow_scaled(axes[2], wht_lo)
            axes[2].set_title("weight (inverse variance)")
        else:
            axes[2].set_axis_off()
        if seg.max() > 0:
            axes[3].imshow(
                seg, origin="lower", cmap=SegmentationImage(seg).cmap, interpolation="nearest"
            )
        else:
            axes[3].imshow(seg, origin="lower", cmap="gray")
        axes[3].set_title(f"segmap (max label {int(seg.max())})")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=180, bbox_inches="tight")
        return fig, axes

    def _scene_shift_samples(
        self, scene, *, at: Sequence[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample one scene's total shift field.

        Without ``at``, the number of samples follows the Chebyshev order of
        the scene's shift basis: ``2**order``, laid out as ``nx x ny`` with the
        longer side along the scene's longer axis. Order 0 gives a single
        sample at the scene center, order 1 two spread along that axis, order 2
        a 2x2 grid.

        ``Scene.shifts`` holds only the last astrometric iteration, so the
        field is refit at the same order to the accumulated
        ``Template.shifted`` values, which are the total applied offsets.

        Args:
            scene: A :class:`~mophongo.scene.Scene` that solved for shifts.
            at: Evaluate at this single ``(x, y)`` instead of on the grid.

        Returns:
            ``(xy, dxy)`` in reference-image pixels, both ``(n, 2)``, or None
            when the scene has no usable shift solution.
        """
        from .astrometry import cheb_basis

        shifts = getattr(scene, "shifts", None)
        basis = getattr(scene, "shift_basis", None)
        if shifts is None or basis is None or len(shifts) < 2 or not scene.templates:
            return None
        _, (x0, y0), (Sx, Sy) = basis
        order = _cheb_order_from_coeffs(shifts)
        if order is None:
            logger.warning(
                "scene %s: %d shift coefficients match no Chebyshev order; skipped",
                getattr(scene, "id", -1), len(shifts),
            )
            return None

        pos = np.array([t.position_original for t in scene.templates], dtype=float)
        sh = np.array([t.shifted[:2] for t in scene.templates], dtype=float)
        ok = np.isfinite(pos).all(axis=1) & np.isfinite(sh).all(axis=1)
        if not ok.any():
            return None
        design = np.vstack(
            [cheb_basis((px - x0) / Sx, (py - y0) / Sy, order) for px, py in pos[ok]]
        )
        beta, *_ = np.linalg.lstsq(design, sh[ok], rcond=None)  # (p, 2)

        if at is not None:
            xs, ys = np.atleast_1d(float(at[0])), np.atleast_1d(float(at[1]))
        else:
            # sample grid: 2**order points spread over the scene's own extent
            nx, ny = 2 ** ((order + 1) // 2), 2 ** (order // 2)
            span = pos[ok].max(axis=0) - pos[ok].min(axis=0)
            if span[1] > span[0]:
                nx, ny = ny, nx

            def step(n: int) -> np.ndarray:
                return np.zeros(1) if n == 1 else np.linspace(-0.5, 0.5, n)

            gu, gv = np.meshgrid(step(nx), step(ny))
            xs = pos[ok][:, 0].mean() + gu.ravel() * span[0] * _SHIFT_SAMPLE_SPREAD
            ys = pos[ok][:, 1].mean() + gv.ravel() * span[1] * _SHIFT_SAMPLE_SPREAD

        phi = np.vstack(
            [cheb_basis((x - x0) / Sx, (y - y0) / Sy, order) for x, y in zip(xs, ys)]
        )
        return np.column_stack([xs, ys]), phi @ beta

    def plot_shift_field(
        self,
        *,
        save: str | os.PathLike | None = None,
        arrow_frac: float = 0.05,
    ):
        """Map of the fitted astrometric shift field over the whole field.

        One arrow per sample point of every scene that solved for astrometry
        (see :meth:`_scene_shift_samples` for the sampling), drawn from the
        template position toward where the source is measured in the fitted
        band. Shifts are sub-pixel, so arrows carry a common magnification and
        the legend arrow gives the true scale; the scene id labels each scene
        in light gray.

        Args:
            save: Optional path to save the figure to.
            arrow_frac: Median arrow length as a fraction of the field span.

        Returns:
            ``(fig, ax)``, or None when no scene solved for astrometry.
        """
        import matplotlib.pyplot as plt

        wcs = self.wcs[0] if getattr(self, "wcs", None) is not None else None
        if wcs is None:
            logger.warning("no reference WCS; skipping the shift field plot")
            return None

        xy, dxy, ids, anchors = [], [], [], []
        for s in self.scenes or []:
            sampled = self._scene_shift_samples(s)
            if sampled is None:
                continue
            pix, shift = sampled
            xy.append(pix)
            dxy.append(shift)
            ids.append(int(s.id))
            # label sits by the first arrow, which for order 0 is the scene centre
            anchors.append(pix[0])
        if not xy:
            logger.info("no scene solved for astrometry; no shift field plot")
            return None
        xy, dxy = np.vstack(xy), np.vstack(dxy)
        anchors = np.vstack(anchors)

        # positions and shift vectors on the sky; RA differences are tiny, so
        # wrap only guards a field straddling RA = 0
        ra, dec = wcs.wcs_pix2world(xy[:, 0], xy[:, 1], 0)
        ra2, dec2 = wcs.wcs_pix2world(xy[:, 0] + dxy[:, 0], xy[:, 1] + dxy[:, 1], 0)
        dra = (ra2 - ra + 180.0) % 360.0 - 180.0
        ddec = dec2 - dec
        ra_lab, dec_lab = wcs.wcs_pix2world(anchors[:, 0], anchors[:, 1], 0)

        # display in raw RA/Dec degrees with aspect 1/cos(dec) so that angles
        # are undistorted; all angular lengths below carry the same cos factor
        cosd = float(np.cos(np.deg2rad(np.mean(dec))))
        ang = np.hypot(dra * cosd, ddec)
        span = max((ra.max() - ra.min()) * cosd, dec.max() - dec.min()) or 60.0 / 3600.0
        # scale off a high percentile, not the median: a single scene with a
        # runaway solution would otherwise shrink every other arrow to nothing
        ref_ang = float(np.percentile(ang, 90)) if np.any(ang > 0) else 0.0
        gain = arrow_frac * span / ref_ang if ref_ang > 0 else 1.0

        fig, ax = plt.subplots(figsize=(9, 8))
        # Arrows carry a common magnification, so length alone cannot be read
        # off the plot: colour them by their true magnitude and give the bar
        # the units. The key below still sets the length scale; together they
        # say both "how long is an arrow" and "how big is this one".
        mag = np.hypot(dxy[:, 0], dxy[:, 1])
        q = ax.quiver(
            ra, dec, dra * gain, ddec * gain, mag,
            angles="xy", scale_units="xy", scale=1,
            cmap="viridis", width=0.003, headwidth=4, headlength=5,
        )
        pscale_cb = self._pixel_scale_arcsec(wcs)
        cbar = fig.colorbar(q, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("|shift| (pix)" + (f'   [1 pix = {pscale_cb:.3f}"]'
                                          if pscale_cb else ""))
        for sid, rl, dl in zip(ids, np.atleast_1d(ra_lab), np.atleast_1d(dec_lab)):
            ax.text(rl, dl, str(sid), color="0.7", fontsize=7, ha="left", va="bottom")
        if ref_ang > 0:
            ref_pix = float(np.percentile(mag, 90))
            pscale = self._pixel_scale_arcsec(wcs)
            key = f"{ref_pix:.3f} pix" + (f' = {ref_pix * pscale:.3f}"' if pscale else "")
            # quiverkey draws along x, whose data unit is RA degrees
            ax.quiverkey(
                q, 1.0 - arrow_frac, 1.02, arrow_frac * span / cosd, key,
                labelpos="W", coordinates="axes", color="k", fontproperties={"size": 9},
            )
        ax.set_aspect(1.0 / cosd)
        ax.invert_xaxis()
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.tick_params(axis="x", labelrotation=30)
        ax.set_xlabel("RA (deg)")
        ax.set_ylabel("Dec (deg)")
        ax.set_title(
            f"{self.run_config.name if getattr(self, 'run_config', None) else 'shift field'}"
            f": {len(ids)} scenes, {len(xy)} samples, "
            f"median {np.median(mag):.3f} pix, max {mag.max():.3f} pix",
            loc="left",
        )
        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=180, bbox_inches="tight")
        return fig, ax

    def plot_field_check(
        self, *, ifilt: int = 1, save: str | os.PathLike | None = None
    ):
        """Sky map of the post-run astrometric field check of one band.

        Every scene's fitted shift on the sky, saturated groups, scenes that
        did not converge or fitted no shift, and the re-solved scenes ringed
        with the reference shift they were given
        (:func:`mophongo.astrom_field.plot_field_check`).

        Args:
            ifilt: Fitted image index.
            save: Optional path to save the figure to.

        Returns:
            ``(fig, ax)``, or None when the check did not run on that band.
        """
        from .astrom_field import plot_field_check

        table = getattr(self, "astrom_field_tables", {}).get(ifilt)
        wcs = self.wcs[0] if getattr(self, "wcs", None) is not None else None
        if table is None or wcs is None:
            return None
        cd = np.asarray(wcs.pixel_scale_matrix, dtype=float)
        pscale = self._pixel_scale_arcsec(wcs)
        name = self.run_config.name if getattr(self, "run_config", None) else "field check"
        return plot_field_check(
            table, save=save, title=name,
            pix_to_sky=cd / np.sqrt(abs(np.linalg.det(cd))),
            pixel_scale_mas=pscale * 1000.0 if pscale else None,
        )

    # -- step 4: outputs ---------------------------------------------------
    def write_outputs(self) -> "Pipeline":
        """Write residual FITS, fit table, and scene diagnostics."""
        from astropy.io import fits

        if self.table is None:
            raise RuntimeError("run() first")
        if self.scenes is None:
            # load_fit restores no scene objects: going on would rewrite the
            # fit table without SCENES and the templates table with id_scene
            # 0, then fail in the scene loop below
            raise RuntimeError(
                "write_outputs needs the scenes of run(); a fit restored with "
                "load_fit has none, and its tables would be rewritten without them"
            )
        cfg = self.run_config
        stem = self.out_dir / cfg.name
        # residual is on the hi-res reference grid (upsample path)
        with self._phase("write residual + tables"), _quiet_hierarch_warnings():
            if isinstance(self.residuals[0], np.memmap):
                # already written: run() accumulated straight into the file's
                # data section (see _residual_memmap), so only the pages still
                # held by the kernel are outstanding
                self.residuals[0].flush()
                logger.info("residual flushed to %s", self.f_residual.name)
            else:
                fits.writeto(
                    self.f_residual,
                    self.residuals[0],
                    fits.getheader(cfg.sci_hi),
                    overwrite=True,
                )
            self.table.write(self.f_fit_table, overwrite=True)
            if getattr(self, "group_sky", None) is not None:
                self.group_sky.write(self.f_sky)

            # per-template fit state: everything the solve produced that a
            # rebuild cannot re-derive (component amplitudes, astrometric
            # shifts, scenes)
            if getattr(self, "all_templates", None):
                self._template_fit_table().write(self.f_templates, overwrite=True)

            # Per-scene fit state, as a SCENES extension of the fit table.
            # Written here rather than beside the scene catalog further down,
            # because everything below this point draws figures, and the
            # figure loop is where a band dies: three of the seventeen in the
            # 2026-08-16 campaign stopped inside it, and the solution they had
            # already found went with them. Read it back with
            # ``Table.read(f_fit_table, hdu="SCENES")``.
            if self.scenes:
                scene_hdu = fits.BinTableHDU(
                    self._scene_fit_table().as_array(), name="SCENES"
                )
                fits.append(self.f_fit_table, scene_hdu.data, scene_hdu.header)

        scene_dir = self.out_dir / "scenes"
        if cfg.scene_plots and self.scenes:
            scene_dir.mkdir(parents=True, exist_ok=True)

        # Saturated stars' segment ids: kept out of the display scale of every
        # OTHER scene's image panel (their brightness would dominate it) and
        # nulled in that scene's residual panel; see Scene.plot.
        sat_ids = [
            int(t.id)
            for s in self.scenes
            for t in s.templates
            if getattr(t, "is_saturated", False)
        ]
        with self._phase("write residual + tables"):
            scene_table = self.write_scene_catalog(f"{stem}_scene_catalog.csv")

        if cfg.scene_plots:
            import matplotlib.pyplot as plt
            from .verification import diagnostic_pixel_sampling_dpi

            with self._phase("scene figures"):
                drawn = 0
                # projected once: every scene draws the same rings, clipped to
                # its own bbox
                outlines = _region_outlines_pixels(
                    getattr(self, "prm_lo", None),
                    self.wcs[0] if self.wcs is not None else None,
                )
                for s in self._scenes_to_plot(scene_table):
                    fig, _ = s.plot(
                        self.images[0], self.segmap, display_sig=5,
                        null_segments=sat_ids, region_outlines=outlines,
                    )
                    # A fixed 300 dpi drew every scene onto the same 4500x3000
                    # canvas, which is where the time went -- rendering and PNG
                    # encoding both scale with the canvas, not with the scene. Ask
                    # instead for one output pixel per scene pixel, which is all
                    # the figure can show.
                    dpi = diagnostic_pixel_sampling_dpi(
                        [s.image[_slices_from_bbox(s.bbox)]],
                        figsize=(15, 10), nrows=2, ncols=3,
                        min_dpi=100, max_dpi=300, oversample=1.0,
                    )
                    fig.savefig(scene_dir / f"{cfg.name}_scene_{s.id}.png", dpi=dpi)
                    plt.close(fig)
                    drawn += 1
            logger.info("wrote %d scene diagnostic PNG(s) to %s", drawn, scene_dir)

        # Two full-field views of the partition, answering different
        # questions, side by side in one figure and sharing one colour per
        # scene. The left panel paints every segment with the colour of the
        # scene that fitted it, so it says which source went where; it reads
        # the mosaic and the segmap to do it. The right draws each scene as
        # the hull of its templates with its id, so it says where the scenes
        # are and how big they got -- pure vector, no raster, no decimation.
        if cfg.scene_plots and self.scenes:
            from .verification import save_scene_partition

            with self._phase("field figures"):
                save_scene_partition(
                    self.images[0], self.segmap, self.scenes,
                    f"{stem}_scenes.png",
                )

        # shift field: only exists when astrometry was actually solved
        with self._phase("field figures"):
            out = self.plot_shift_field(save=f"{stem}_shift_field.png")
        if out is not None:
            import matplotlib.pyplot as plt

            plt.close(out[0])

        # the post-run astrometric field check: only where it ran
        with self._phase("field figures"):
            out = self.plot_field_check(save=f"{stem}_shift_check.png")
        if out is not None:
            import matplotlib.pyplot as plt

            plt.close(out[0])

        # Everything that reads a scene's band pixels has now run. The stamps
        # come last on purpose: writing them is the run's other memory peak
        # (two full template sets, plus one stamp in flight), and the band
        # weight map -- a full reference-grid array on the upsample path -- is
        # dead from the moment the fluxes were solved. Releasing it here keeps
        # it out of that peak. run() does the same release earlier for runs
        # that plot nothing at all.
        self._release_scene_weights()
        if cfg.save_stamps:
            with self._phase("write stamps"), _quiet_hierarch_warnings():
                self.write_stamps()

        logger.info("outputs written to %s", self.out_dir)
        return self

    def _stamps_header(self, ifilt: int, nsrc: int) -> "fits.Header":
        """Primary header of a stamps file: minimal pointers, no duplication.

        Everything else already has its own save data — the run config in its
        JSON file, the PSF/kernel maps in ``<name>_*.geojson``, WCS and grids
        in the input images, fit results in ``<name>_fit_table.fits``.  The
        header only names the run (to locate those files) and records the grid
        shapes :meth:`load_fit` uses to reject a stale stamps file.
        """
        from astropy.io import fits

        hdr = fits.Header()
        hdr["NSRC"] = (nsrc, "number of SOURCES rows")
        hdr["IFILT"] = (ifilt, "fitted image index of the *_lo columns")
        if getattr(self, "run_config", None) is not None:
            hdr["RUNNAME"] = (
                self.run_config.name,
                "run whose json/geojson save data these stamps use",
            )
        ny, nx = self.images[0].shape
        hdr["NX_HI"] = (nx, "reference-grid width [pix]")
        hdr["NY_HI"] = (ny, "reference-grid height [pix]")
        ny, nx = self.images[ifilt].shape
        hdr["NX_LO"] = (nx, "fitting-grid width [pix]")
        hdr["NY_LO"] = (ny, "fitting-grid height [pix]")
        return hdr

    def _band_psfs(
        self, ifilt: int
    ) -> tuple[np.ndarray | PSFRegionMap | None, np.ndarray | PSFRegionMap | None]:
        """The hi/lo PSF inputs (map or static array) for band ``ifilt``.

        Falls back to the cached hi-res geojson map for config-driven runs
        whose in-memory ``psfs[0]`` is unset.
        """
        psfs = self.psfs if self.psfs is not None else []
        psf_hi = psfs[0] if len(psfs) > 0 else None
        if psf_hi is None:
            psf_hi = getattr(self, "prm_hi", None)
        if (
            psf_hi is None
            and getattr(self, "run_config", None) is not None
            and self.f_psf_hi.exists()
        ):
            psf_hi = self.prm_hi = self._read_psf_map("hi")
        psf_lo = psfs[ifilt] if len(psfs) > ifilt else None
        return psf_hi, psf_lo

    def write_stamps(
        self,
        path: str | os.PathLike | None = None,
        *,
        ifilt: int = 1,
    ) -> Path:
        """Write the per-source template stamps to one HDF5 file.

        Stamps keep their native, per-source sizes: each band's templates are
        stored flattened and concatenated in the ``pixels`` dataset of the
        ``tmpl_hi``/``tmpl_lo`` group, template ``j`` at
        ``pixels[offset[j]:offset[j + 1]]``, and the ``sources`` group holds
        its shape, grid origin, and source position, so nothing is padded to
        a common size.  Data that already
        have their own save files are not duplicated here: PSFs stay in the
        cached ``<name>_psf_*.geojson`` region maps and each source only
        carries its region key (``key_psf_hi``/``key_psf_lo``; 0 for a static
        PSF, -1 when the band has none), the run/fit configuration stays in
        the run's JSON, and the file attributes hold just the pointers and
        grid shapes (:meth:`_stamps_header`).  Together with the fit table
        and residual this file restores the post-run state via
        :meth:`load_fit`; :meth:`read_stamps` gets the stamps back as 2D
        arrays.

        ``sources`` columns:

        - ``id, x, y``: source id and reference-grid position
        - ``flux, err``: fitted amplitude and uncertainty
        - ``ny_hi, nx_hi, x0_hi, y0_hi, xs_hi, ys_hi``: shape of the hi-res
          template (reshape its pixels to ``(ny, nx)``), the original-grid
          pixel of ``data[0, 0]`` (``x0, y0``), and the source position on
          that grid (``xs, ys``)
        - ``ny_lo, nx_lo, x0_lo, y0_lo, xs_lo, ys_lo``: same for the
          convolved template on the fitting grid
        - ``key_psf_hi, key_psf_lo``: psf_key into the band's PSF region map
        - ``flag_hi, flag, id_parent, id_scene, ee_psf_lo, ee_tmpl,
          err_pred, astrom_weight, shift_x, shift_y``: per-template fit
          metadata, restored by :meth:`load_fit`

        Args:
            path: Output file.  Defaults to ``<out_dir>/<name>_stamps.h5``
                for config-driven runs.
            ifilt: Fitted image index (1-based, as elsewhere).

        Returns:
            Path of the written file.
        """
        from astropy.io import fits

        if not getattr(self, "all_templates", None):
            raise RuntimeError("run() first")
        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("ifilt must be between 1 and len(images)-1")
        if path is None:
            if getattr(self, "run_config", None) is None:
                raise ValueError("path is required when not running from a config")
            path = self.out_dir / f"{self.run_config.name}_stamps.h5"
        path = Path(path)
        if path.suffix.lower() in (".fits", ".fit"):
            # stamps are HDF5 now; a .fits name on an HDF5 file would be a
            # trap for anything that opens it by extension
            path = path.with_suffix(".h5")
            logger.info("stamps are written as HDF5; using %s", path.name)

        conv = self.all_templates[ifilt - 1]
        if not conv:
            raise RuntimeError("no fitted templates to write stamps for")
        hi_by_id = {int(t.id): t for t in self.tmpls.templates}

        psf_hi, psf_lo = self._band_psfs(ifilt)
        for band, p in (("hi", psf_hi), ("lo", psf_lo)):
            if p is None:
                logger.warning("no %s-res PSF available; its stamp key is -1", band)

        def psf_key(
            p: np.ndarray | PSFRegionMap | None, ra: float | None, dec: float | None
        ) -> int:
            if p is None:
                return -1
            if isinstance(p, PSFRegionMap):
                key = p.lookup_key(ra, dec) if ra is not None and dec is not None else None
                return int(key) if key is not None else 0
            return 0

        wcs_hi = self.wcs[0] if self.wcs is not None else None
        rows: dict[str, list] = defaultdict(list)
        for t_lo in conv:
            t_hi = hi_by_id.get(int(t_lo.id))
            if t_hi is None:
                logger.warning(
                    "no hi-res template for source id %d; tmpl_hi is empty", int(t_lo.id)
                )
            src = t_hi if t_hi is not None else t_lo
            x, y = src.input_position_original
            ra = dec = None
            if wcs_hi is not None and t_hi is not None:
                ra, dec = (float(v) for v in wcs_hi.wcs_pix2world(x, y, 0))
            for tag, t in (("hi", t_hi), ("lo", t_lo)):
                if t is None:
                    shape = (0, 0)
                    x0 = y0 = -1
                    xs = ys = np.nan
                else:
                    # shape only: the pixels are written in the second pass
                    # below, straight into their slot in the dataset
                    shape = t.data.shape
                    # data[0, 0] sits at this original-grid pixel (may be
                    # negative for cutouts padded past the image edge)
                    x0, y0 = (int(v) for v in t._origin_original_true)
                    xs, ys = (float(v) for v in t.input_position_original)
                rows[f"ny_{tag}"].append(shape[0])
                rows[f"nx_{tag}"].append(shape[1])
                rows[f"x0_{tag}"].append(x0)
                rows[f"y0_{tag}"].append(y0)
                rows[f"xs_{tag}"].append(xs)
                rows[f"ys_{tag}"].append(ys)
            flux = getattr(t_lo, "flux", None)
            err = getattr(t_lo, "err", None)
            rows["id"].append(int(t_lo.id))
            rows["x"].append(float(x))
            rows["y"].append(float(y))
            rows["flux"].append(float(flux) if flux is not None else np.nan)
            rows["err"].append(float(err) if err is not None else np.nan)
            rows["key_psf_hi"].append(psf_key(psf_hi, ra, dec))
            rows["key_psf_lo"].append(psf_key(psf_lo, ra, dec))
            # per-template fit metadata, so load_fit restores the full state
            rows["flag_hi"].append(int(getattr(t_hi, "flag", 0)) if t_hi is not None else 0)
            rows["flag"].append(int(getattr(t_lo, "flag", 0)))
            rows["id_parent"].append(int(getattr(t_lo, "id_parent", None) or t_lo.id))
            rows["id_scene"].append(int(getattr(t_lo, "id_scene", 1)))
            rows["ee_psf_lo"].append(float(getattr(t_lo, "ee_psf_lo", np.nan)))
            rows["ee_tmpl"].append(float(getattr(t_lo, "ee_tmpl", np.nan)))
            rows["err_pred"].append(float(getattr(t_lo, "err_pred", np.nan)))
            # Weight this source carried as an astrometric anchor. 1.0 unless
            # FitConfig.astrom_robust downweighted it, 0.0 if it was rejected;
            # 1.0 for every non-anchor. Written so an A/B pair of runs can be
            # compared source by source, not just scene by scene.
            rows["astrom_weight"].append(float(getattr(t_lo, "astrom_weight", 1.0)))
            shift = np.asarray(getattr(t_lo, "shifted", (0.0, 0.0)), dtype=float)
            rows["shift_x"].append(float(shift[0]))
            rows["shift_y"].append(float(shift[1]))

        # One flat float32 buffer per band plus per-source offsets, rather
        # than one dataset per source: 138,610 HDF5 datasets would spend more
        # on object headers than on pixels, and the ragged concatenation is
        # what both readers want anyway.
        #
        # Offsets come from the shapes recorded above, so each dataset is
        # created at its final size and written in runs of _STAMP_RUN pixels.
        # Collecting all flattened stamps first held a full extra copy of every
        # stamp -- 12 GB on a MINERVA field -- at the very end of the run, on
        # top of the two template sets that are still alive here.
        hdr = self._stamps_header(ifilt, len(conv))
        offs = {}
        for tag in ("hi", "lo"):
            sizes = (np.asarray(rows[f"ny_{tag}"], dtype=np.int64)
                     * np.asarray(rows[f"nx_{tag}"], dtype=np.int64))
            offs[tag] = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        npix = int(offs["hi"][-1]) + int(offs["lo"][-1])
        with h5py.File(path, "w") as h5:
            for key in hdr:
                if key in ("COMMENT", "HISTORY", ""):
                    continue
                value = hdr[key]
                h5.attrs[key] = value if isinstance(value, (int, float, str)) else str(value)
            for tag, tmpls in (("hi", [hi_by_id.get(int(t.id)) for t in conv]), ("lo", conv)):
                grp, off = h5.create_group(f"tmpl_{tag}"), offs[tag]
                # Uncompressed: gzip-1 bought 26% on a full field (11.2 ->
                # 8.3 GiB) for 206 s of the 1112 s run, and these files are
                # working products read back by the diagnostics, not archive.
                # Not chunked: file writes are then megabytes with any HDF5
                # version, and a single source is read on its own.
                pixels = grp.create_dataset("pixels", shape=(int(off[-1]),), dtype="f4")
                grp.create_dataset("offset", data=off, dtype="i8")
                for i, j in _stamp_runs(off):
                    flat = [t.data.ravel() for t in tmpls[i:j] if t is not None]
                    if flat:
                        pixels[off[i] : off[j]] = np.concatenate(flat, dtype=np.float32)
            src = h5.create_group("sources")
            for name, values in rows.items():
                arr = np.asarray(values)
                if arr.dtype.kind not in "iuf":
                    arr = arr.astype(np.float64)
                src.create_dataset(name, data=arr)
        logger.info(
            "wrote %d sources (%s of template pixels, %s on disk) to %s",
            len(conv), human_bytes(npix * 4),
            human_bytes(Path(path).stat().st_size), path,
        )
        return path

    @staticmethod
    def read_stamps(path: str | os.PathLike) -> list[dict]:
        """Read a :meth:`write_stamps` file back into per-source dicts.

        Each dict holds the scalar ``SOURCES`` columns plus the 2D
        ``tmpl_hi``/``tmpl_lo`` arrays.  PSF stamps are not stored in the
        file; ``key_psf_hi``/``key_psf_lo`` index ``psfs`` of the band's
        cached PSF region map (``<name>_psf_*.geojson``).
        """
        path = Path(path)
        if h5py.is_hdf5(path):
            return list(Pipeline._iter_stamps_h5(path))
        # a stamps file written before the HDF5 switch
        logger.info("reading legacy FITS stamps %s", path.name)
        return Pipeline._read_stamps_fits(path)

    @staticmethod
    def _iter_stamps_h5(path: Path) -> Iterator[dict]:
        """The per-source dicts of an HDF5 stamps file; the arrays are views into one run of stamps."""

        def stamps(grp: h5py.Group) -> Iterator[np.ndarray]:
            off = grp["offset"][:]
            for i, j in _stamp_runs(off):
                flat = np.asarray(grp["pixels"][off[i] : off[j]], dtype=np.float32)
                yield from (flat[off[k] - off[i] : off[k + 1] - off[i]] for k in range(i, j))

        with h5py.File(path, "r") as h5:
            cols = {name: ds[:] for name, ds in h5["sources"].items()}
            for *values, hi, lo in zip(
                *cols.values(), stamps(h5["tmpl_hi"]), stamps(h5["tmpl_lo"]), strict=True
            ):
                rec = dict(zip(cols, values))
                rec["tmpl_hi"] = hi.reshape(int(rec["ny_hi"]), int(rec["nx_hi"]))
                rec["tmpl_lo"] = lo.reshape(int(rec["ny_lo"]), int(rec["nx_lo"]))
                yield rec

    @staticmethod
    def _read_stamps_fits(path: Path) -> list[dict]:
        from astropy.io import fits

        out: list[dict] = []
        with fits.open(path) as hdul:
            data = hdul["SOURCES"].data
            for row in data:
                rec = {
                    name: row[name]
                    for name in data.names
                    if not name.startswith("tmpl_")
                }
                for tag in ("hi", "lo"):
                    rec[f"tmpl_{tag}"] = np.array(
                        row[f"tmpl_{tag}"], dtype=np.float32
                    ).reshape(int(row[f"ny_{tag}"]), int(row[f"nx_{tag}"]))
                out.append(rec)
        return out

    def _templates_from_stamps(self, path: Path, ifilt: int) -> None:
        """Rebuild ``tmpls`` and ``all_templates`` from a stamps file.

        Applies :meth:`run`'s grid transform (image upsampling) first, then
        reconstructs every template with :meth:`Template.from_stamp` and
        restores its fit metadata from the ``SOURCES`` columns.
        """
        from astropy.io import fits

        config = self.config
        # replicate run()'s pre-fit grid transform so shapes and coordinates
        # match the templates the stamps were written from
        k = self._bin_factor(ifilt, config)
        self.fit_bin_factors.append(k)
        if k > 1 and config.multi_resolution_method == "upsample" and ifilt not in self._upsampled:
            logger.info("upsampling %s by factor %d", self._band_label(ifilt), k)
            # The weight goes with the image, or the restored instance carries
            # a native-grid weight beside a reference-grid image while
            # `wcs[ifilt] = wcs[0]` hides the discrepancy from the next caller
            # (see _convolved_templates).
            w_i = self.weights[ifilt] if self.weights is not None else None
            self.images[ifilt], w_i = _upsample_boxed(
                self.images[ifilt], w_i, k, self.trial_box_lo
            )
            if self.weights is not None:
                self.weights[ifilt] = w_i
            self.wcs[ifilt] = self.wcs[0]
            self._upsampled[ifilt] = k

        shape_hi = self.images[0].shape
        shape_lo = self.images[ifilt].shape
        wcs_hi = self.wcs[0] if self.wcs is not None else None
        wcs_lo = self.wcs[ifilt] if self.wcs is not None else None

        # header/attrs and rows through the format-dispatching readers, so an
        # HDF5 file and a pre-switch FITS one both restore the same state
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as h5:
                hdr = dict(h5.attrs)
        else:
            hdr = dict(fits.getheader(path))
        # one source at a time: a list would hold every stamp twice until the end
        src = Pipeline._iter_stamps_h5(path) if h5py.is_hdf5(path) else Pipeline.read_stamps(path)
        if True:
            if int(hdr.get("IFILT", ifilt)) != int(ifilt):
                raise ValueError(
                    f"stamps file {path.name} was written for ifilt={hdr['IFILT']}"
                )
            if (hdr.get("NX_HI"), hdr.get("NY_HI")) != (shape_hi[1], shape_hi[0]) or (
                hdr.get("NX_LO"), hdr.get("NY_LO")
            ) != (shape_lo[1], shape_lo[0]):
                raise ValueError(
                    f"stamps file {path.name} grids do not match the loaded "
                    "images; stale file? Delete it to regenerate."
                )
            buf_hi = np.zeros(shape_hi, dtype=np.float32)
            buf_lo = np.zeros(shape_lo, dtype=np.float32)
            hi_templates: list[Template] = []
            lo_templates: list[Template] = []
            for row in src:
                sid = int(row["id"])
                if row["tmpl_hi"].size:
                    t_hi = Template.from_stamp(
                        row["tmpl_hi"],
                        (int(row["x0_hi"]), int(row["y0_hi"])),
                        (float(row["xs_hi"]), float(row["ys_hi"])),
                        shape_hi,
                        wcs=wcs_hi,
                        label=sid,
                        parent_image=buf_hi,
                    )
                    t_hi.flag = int(row["flag_hi"])
                    hi_templates.append(t_hi)
                t_lo = Template.from_stamp(
                    row["tmpl_lo"],
                    (int(row["x0_lo"]), int(row["y0_lo"])),
                    (float(row["xs_lo"]), float(row["ys_lo"])),
                    shape_lo,
                    wcs=wcs_lo,
                    label=sid,
                    parent_image=buf_lo,
                )
                t_lo.flux = float(row["flux"])
                t_lo.err = float(row["err"])
                t_lo.err_pred = float(row["err_pred"])
                t_lo.flag = int(row["flag"])
                t_lo.id_parent = int(row["id_parent"])
                t_lo.id_scene = int(row["id_scene"])
                t_lo.ee_psf_lo = float(row["ee_psf_lo"])
                t_lo.ee_tmpl = float(row["ee_tmpl"])
                # absent from stamp files written before astrom_robust existed
                if "astrom_weight" in row:
                    t_lo.astrom_weight = float(row["astrom_weight"])
                t_lo.shifted = np.array(
                    [float(row["shift_x"]), float(row["shift_y"])], dtype=float
                )
                lo_templates.append(t_lo)
            # The stamps are written last, and only with save_stamps, so a
            # later fit in this out_dir that stopped in the figure loop or ran
            # without stamps leaves an earlier fit's file beside its own
            # tables. The template table is written early, from the same
            # templates in the same order.
            ttab = getattr(self, "template_table", None)
            if ttab is not None and not (
                len(ttab) == len(lo_templates)
                and np.array_equal([t.id for t in lo_templates], np.asarray(ttab["id"], int))
                and np.allclose([t.flux for t in lo_templates],
                                np.asarray(ttab["flux"], float),
                                rtol=1e-5, atol=0, equal_nan=True)
            ):
                raise ValueError(
                    f"stamps file {path.name} does not match "
                    f"{self.f_templates.name}; written by an earlier fit? "
                    "Delete it to regenerate."
                )

        tmpls = Templates()
        tmpls.original_shape = shape_hi
        tmpls.wcs = wcs_hi
        tmpls._templates = hi_templates
        self.tmpls = tmpls
        # stamps carry the post-extension pixels only, so both build stages are
        # the same object here (see _prepare_hi_templates)
        self.templates_extracted = tmpls
        self.templates_extended = tmpls
        self.templates = lo_templates
        self.all_templates = [lo_templates]
        logger.info(
            "restored %d hi-res + %d fitted templates from %s",
            len(hi_templates), len(lo_templates), path.name,
        )

    def load_fit(self, ifilt: int = 1) -> "Pipeline":
        """Restore the post-run state from written outputs without refitting.

        Counterpart of :meth:`load_data` (pre-run state): reads
        ``<name>_fit_table.fits`` and ``<name>_residual.fits`` written by
        :meth:`write_outputs`, rebuilds the fitted templates from
        ``<name>_stamps.h5``, and recreates the derived state (grid
        upsampling, model image) so the instance matches a completed
        :meth:`run`.  When the stamps file is missing it is regenerated
        through the same template path :meth:`run` uses — fluxes then come
        from the fit table — and written back to disk.

        Not restored: ``all_scenes`` (scene objects are not persisted; scene
        membership survives as ``id_scene``), and the pre-extension pixels of
        ``templates_extracted`` when loading from a stamps file (it then
        equals ``templates_extended``).  Regeneration reapplies the fitted
        per-template amplitudes and astrometric shifts from
        ``<name>_templates.fits`` when present; without it, fluxes come from
        the fit table and the rebuild is exact only for runs that applied no
        shifts.

        Args:
            ifilt: Fitted image index (1-based, as elsewhere).

        Returns:
            self, in the post-run state.
        """
        if getattr(self, "run_config", None) is None:
            raise RuntimeError("load_fit requires a config-driven pipeline")
        if not self.f_fit_table.exists() or not self.f_residual.exists():
            raise FileNotFoundError(
                f"run outputs not found under {self.out_dir}; expected "
                f"{self.f_fit_table.name} and {self.f_residual.name} — run() "
                "and write_outputs() first"
            )
        loaded_config = None
        fit_sky = self.run_config.fit["fit_sky"] if self.images is None else self.config.fit_sky
        if fit_sky and not self.f_sky.exists() and getattr(self, "group_sky", None) is None:
            # fits before 2026-12-24 had no such option and left no sky file
            logger.warning(
                "no %s: this fit subtracted the background map, so the same is done "
                'here (as with "fit_sky": false)', self.f_sky.name,
            )
            self.run_config.fit["fit_sky"] = False
            if self.images is not None:
                # loaded with only the median of the background taken off: load again
                loaded_config, self.images = replace(self.config, fit_sky=False), None
        # data first: load_data() finishes construction via __init__, which
        # resets the product lists that load_outputs() fills
        if self.images is None:
            self.load_data()
            if loaded_config is not None:
                self.config = loaded_config
        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("ifilt must be between 1 and len(images)-1")
        config = self.config
        self.load_outputs()
        residual = np.asarray(self.residuals[0], dtype=np.float32)

        in_memory = getattr(self, "all_templates", None) or []
        bin_factors = getattr(self, "fit_bin_factors", [])
        self.fit_bin_factors = []
        self.all_scenes = []
        # prefer HDF5, fall back to a stamps file written before the switch
        stem = self.out_dir / f"{self.run_config.name}_stamps"
        f_stamps = next(
            (p for p in (stem.with_suffix(".h5"), stem.with_suffix(".fits")) if p.exists()),
            stem.with_suffix(".h5"),
        )
        if f_stamps.exists():
            self._templates_from_stamps(f_stamps, ifilt)
        elif getattr(self, "_det_weight_released", False) and len(in_memory) >= ifilt:
            # run() on this instance: a rebuild needs the detection weight it
            # released, and the fitted templates are still here
            templates = in_memory[ifilt - 1]
            ttab = getattr(self, "template_table", None)
            if ttab is None or not np.array_equal(
                [t.flux for t in in_memory[0]], np.asarray(ttab["flux"], float), equal_nan=True
            ):
                raise ValueError(
                    f"{self.f_templates.name} is not from the fit in memory: call "
                    "write_outputs() first, or use a fresh Pipeline"
                )
            logger.info("no stamps file: using the fitted templates in memory")
            self.fit_bin_factors = [bin_factors[ifilt - 1]]
            self.templates = templates
            self.all_templates = [templates]
        else:
            logger.warning(
                "stamps file %s not found; regenerating templates through the "
                "run() template path", f_stamps.name,
            )
            cat = self._fit_catalog(config)
            self._prepare_hi_templates(cat, config)
            templates, weights_i = self._convolved_templates(ifilt, config)
            # fitted amplitudes/errors/shifts: the saved per-template table is
            # exact (per component, pre-aggregation); the fit table is the
            # fallback for runs that predate it
            ttab = getattr(self, "template_table", None)
            if ttab is not None:
                by_id = {int(i): j for j, i in enumerate(ttab["id"])}
                for t in templates:
                    row = by_id.get(int(t.id))
                    if row is None:
                        continue
                    t.flux = float(ttab["flux"][row])
                    t.err = float(ttab["err"][row])
                    t.id_scene = int(ttab["id_scene"][row])
                    t.to_shift = np.array(
                        [float(ttab["dx"][row]), float(ttab["dy"][row])], dtype=float
                    )
                Templates.apply_template_shifts(templates)
            else:
                flux_col, err_col = f"flux_{ifilt}", f"err_{ifilt}"
                by_id = {int(i): j for j, i in enumerate(self.table["id"])}
                for t in templates:
                    row = by_id.get(int(t.id))
                    if row is None:
                        continue
                    if flux_col in self.table.colnames:
                        t.flux = float(self.table[flux_col][row])
                    if err_col in self.table.colnames:
                        t.err = float(self.table[err_col][row])
            # populate err_pred the same way run() does
            Templates.predicted_errors(templates, weights_i)
            self.all_templates = [templates]
            self.write_stamps(ifilt=ifilt)

        # once only: after a run or an earlier load_fit the image has no sky left
        if config.fit_sky and self.group_sky is None:
            from .group_sky import read_sky_map

            # the residual was made with the fitted sky subtracted
            self.group_sky = read_sky_map(self.f_sky)
            self.group_sky.subtract_from(self.images[ifilt])

        if self.images[ifilt].shape != residual.shape:
            raise ValueError(
                f"residual shape {residual.shape} does not match "
                f"image shape {self.images[ifilt].shape}"
            )
        self.residuals = [residual]
        self.model_images = _ModelImages(self)
        logger.info("post-run state restored from %s", self.out_dir)
        return self

    def _refresh_totals(
        self,
        cat: Table,
        templates: list[Template],
        psf: PSFRegionMap,
        idx: int,
        throughput: float,
    ) -> None:
        """Take ``ee_psf_lo`` from the PSF map as it is now and rewrite the total-flux columns.

        A restored template carries the ``ee_psf_lo`` of the fit. The PSF map is
        the authority: every template gets the stamp sum at its source position
        again, looked up as :meth:`Templates.convolve_templates` did, and the
        totals are summed per source as in :meth:`_update_catalog_with_fluxes`.
        Without a change of the map this reproduces the columns of the fit.

        Args:
            cat: Fit table, changed in place.
            templates: Fitted templates with their amplitudes and errors.
            psf: PSF map of the fitted band.
            idx: Fitted image index.
            throughput: Filter-mean stamp sum, written as ``throughput_<idx>`` and
                used, as in the fit, where a stamp has no finite positive sum.
        """
        hi_by_id = {}
        if getattr(self, "tmpls", None) is not None:
            hi_by_id = {int(t.id): t for t in self.tmpls.templates}
        row_of = {int(i): k for k, i in enumerate(cat["id"])}
        flux_total: defaultdict[int, float] = defaultdict(float)
        var_total: defaultdict[int, float] = defaultdict(float)
        var_pred_total: defaultdict[int, float] = defaultdict(float)
        change = []
        n_fallback = 0
        for tmpl in templates:
            # the position the fit used: the source on the grid of the template image
            ref, w = hi_by_id.get(int(tmpl.id)), self.wcs[0] if self.wcs is not None else None
            if ref is None or w is None:
                ref, w = tmpl, (self.wcs[idx] if self.wcs is not None else None)
            ra = dec = None
            if w is not None:
                ra, dec = (float(v) for v in w.wcs_pix2world(*ref.position_original, 0))
            ee = psf.get_ee_box(ra, dec)
            if not np.isfinite(ee) or ee <= 0.0:
                ee = throughput
                n_fallback += 1
            old = float(getattr(tmpl, "ee_psf_lo", np.nan))
            if np.isfinite(old) and old > 0:
                change.append(ee / old)
            tmpl.ee_psf_lo = ee
            pid = tmpl.id_parent if getattr(tmpl, "parent_id", None) is not None else tmpl.id
            flux_total[pid] += tmpl.flux / ee
            var_total[pid] += (tmpl.err / ee) ** 2
            var_pred_total[pid] += (getattr(tmpl, "err_pred", np.nan) / ee) ** 2
        for pid, total in flux_total.items():
            row = row_of.get(int(pid))
            if row is None:
                continue
            # a template without weight has no flux: as in _update_catalog_with_fluxes
            measured = not np.isinf(var_pred_total[pid])
            cat[f"flux_{idx}_total"][row] = total if measured else self.config.bad_value
            cat[f"err_{idx}_total"][row] = (
                np.sqrt(var_total[pid]) if measured else self.config.bad_value
            )
            cat[f"err_pred_{idx}_total"][row] = np.sqrt(var_pred_total[pid])
            cat[f"throughput_{idx}"][row] = throughput
        if n_fallback:
            logger.warning(
                "filter %d: the PSF stamp of %d of %d templates has no finite positive sum; "
                "their flux_%d_total uses the filter-mean EE %.5f",
                idx, n_fallback, len(templates), idx, throughput,
            )
        if change:
            change = np.asarray(change)
            logger.info(
                "ee_psf_lo taken from the PSF map for %d templates: median %.5f times the value "
                "of the fit (range %.5f to %.5f); total-flux columns rewritten",
                change.size, float(np.median(change)), float(change.min()), float(change.max()),
            )

    def _check_pass_inputs(self, cat: Table) -> str:
        """Warn where the inputs of a photometry pass are not those of the fit it redoes.

        The pass measures the fit's templates and residual, but reads the
        images, segmap, weight map and catalog anew from its own config, cut
        to that config's trial patch. The fit's config is the snapshot
        :meth:`run` left in ``out_dir`` (:meth:`save_config`). File names are
        compared, not paths, since ``ozify.py`` points every input at
        ``<base>/data``. A difference never stops the pass: the table it
        replaces is archived, and the pass is cheap to redo.

        Args:
            cat: Table of the fit, for the number of sources affected.

        Returns:
            The keys that differ, for the ``PHOTDIFF`` header card: comma
            separated, ``"none"``, or ``"not checked"`` without a snapshot.
        """
        cfg = self.run_config
        try:
            text = self.f_config.read_text()
            fit = RunConfig.from_json(self.f_config)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "inputs of this photometry pass not checked against the fit's: "
                "cannot read its config snapshot %s (%s)", self.f_config, exc,
            )
            return "not checked"
        # a snapshot without the key is from before 2026-12-24, when every fit
        # subtracted the background map; RunConfig would fill in its own default
        fit_sky = bool(fit.fit["fit_sky"]) and '"fit_sky"' in text

        def file(path: str | None) -> str | None:
            return Path(path).name if path else None

        n = len(cat)
        lost = int(np.sum(~np.isin(np.asarray(cat["id"]), np.asarray(self.catalog["id"]))))
        every = f"all {n} sources"
        # load_data drops the sources outside the footprint of its weight map
        dropped = (f"; {lost} of {n} sources ({100.0 * lost / max(n, 1):.1f}%) are not in the catalog "
                   "of the pass and get no ap_flux_cat and ap_flux_est3" if lost else "")
        errors = (f"the aperture errors (ap_err_*) of {every} use the pixel noise of the new map, and "
                  f"stay unset where it has no data{dropped}")
        maps = ("the pass keeps the PSF maps of the run directory and ignores this file, so "
                "the totals still rest on the fit's PSF")
        checks = [
            ("trial", fit.trial_geometry(), cfg.trial_geometry(),
             f"{lost} of {n} sources ({100.0 * lost / max(n, 1):.1f}%) are not in the catalog of the "
             f"pass and get no ap_flux_cat and ap_flux_est3; the aperture errors of {every} are "
             "calibrated on the new patch, and stay unset outside it"),
            ("sci_hi", file(fit.sci_hi), file(cfg.sci_hi),
             "the templates are the fit's, cut from its own image, unless the stamps file is missing"),
            ("sci_lo", file(fit.sci_lo), file(cfg.sci_lo),
             "the fluxes still come from the residual of the fit; only ap_flux_obs and the noise "
             f"scale of {every} follow the new image"),
            ("segmap", file(fit.segmap), file(cfg.segmap),
             f"the neighbor mask of ap_res and ap_flux_est3 changes, for up to {every}"),
            ("catalog", file(fit.catalog), file(cfg.catalog),
             f"ap_flux_cat and ap_flux_est3 of {every} take their aperture-to-total from the new "
             f"catalog by id, which is right only if its ids are the fit's{dropped}"),
            ("wht_lo", file(fit.wht_lo), file(cfg.wht_lo), errors),
            ("wht_lo_kind", fit.wht_lo_kind, cfg.wht_lo_kind, errors),
            ("fit_sky", fit_sky, bool(self.config.fit_sky),
             f"ap_flux_obs of {every} has another sky subtracted than the residual of the fit"),
            ("bg_mask_passes", fit.bg_mask_passes, cfg.bg_mask_passes,
             f"ap_flux_obs of {every} has another sky subtracted than the residual of the fit"),
            ("psf.file_hi", file(fit.psf.file_hi), file(cfg.psf.file_hi), maps),
            ("psf.file_lo", file(fit.psf.file_lo), file(cfg.psf.file_lo), maps),
        ]
        differ = [c for c in checks if c[1] != c[2]]
        for key, old, new, effect in differ:
            logger.warning(
                "photometry pass: %s is %r, the fit used %r: %s. To fix, set it as in %s and "
                "redo the pass (mophongo run <config> phot), or refit",
                key, new, old, effect, self.f_config,
            )
        return ", ".join(c[0] for c in differ) or "none"

    def rerun_photometry(self, ifilt: int = 1) -> "Pipeline":
        """Redo the aperture photometry of a finished run without refitting.

        The fit is the expensive part of a run and the aperture pass only reads
        its products, so a change to the photometry code or to ``fit.phot``
        does not need a new fit. This restores the fit with :meth:`load_fit`
        (fitted templates with their amplitudes and shifts, residual, inverse
        variance), runs :meth:`_add_aperture_photometry` again, and rewrites
        ``<name>_fit_table.fits``.

        Only the aperture columns, ``totcor_cat``, the catalog aperture
        (``phot.aperture_catalog``) and the total-flux columns are replaced.
        The totals are the fitted amplitudes over ``ee_psf_lo``,
        and that is taken from the PSF map as it is now: the scale of the
        stamps can change after a fit (``psf.ee_anchor``), the amplitudes
        cannot. The other columns the fit produced (``flux``, ``err``,
        ``err_pred``, scene and astrometry flags) are kept as written, and the
        ``SCENES`` extension is carried over.

        Tables are versioned, never overwritten. ``<name>_fit_table.fits`` is
        always the current one; the table a pass replaces is archived beside it
        as ``<name>_fit_table.v<N>.fits``, with ``v1`` the table the fit wrote
        and ``N`` counting up with every pass. Each new table carries its own
        number in the header card ``TABVER``, and ``PHOTVER`` and ``PHOTCFG``
        record the code version and the ``fit.phot`` settings its aperture
        columns were written with.

        The config of the pass is compared with the fit's snapshot
        (:meth:`_check_pass_inputs`): each input that differs is logged as a
        warning and named in the header card ``PHOTDIFF``. ``PHOTWHT``,
        ``PHOTWKND``, ``PHOTCAT`` and ``PHOTTRIA`` record the weight map, its
        kind, the catalog and the trial patch of the pass.

        Args:
            ifilt: Fitted image index (1-based, as elsewhere).

        Returns:
            self, in the post-run state with the new table.
        """
        from astropy.io import fits

        self.load_fit(ifilt)
        config = self.config
        cat = self.table
        differ = self._check_pass_inputs(cat)
        templates = self.all_templates[0]

        # psfcor_<i> is the name cor_<i> had before it became a joint PSF and
        # aperture correction; a table from then must not keep it beside cor_<i>
        stale = [c for c in (*_aperture_column_names(ifilt), "totcor_cat",
                             "ee_psf_hi", f"psfcor_{ifilt}")
                 if c in cat.colnames]
        cat.remove_columns(stale)
        # load_data cut this catalog with the config of the pass, which can drop
        # sources the fit has
        by_id = {int(i): k for k, i in enumerate(self.catalog["id"])}
        rows = np.array([by_id.get(int(i), -1) for i in cat["id"]], dtype=int)
        absent = rows < 0
        if absent.any():
            ids = [int(i) for i in cat["id"][absent]]
            logger.warning(
                "%d of %d fitted sources (%.1f%%) are not in the catalog of this pass (ids %s%s): "
                "their ap_flux_cat and ap_flux_est3 stay unset. The trial patch, wht_lo "
                "(footprint_filter) or catalog of its config differs from the fit's. To fix, set "
                "them as in %s and redo the pass: mophongo run <config> phot",
                len(ids), len(cat), 100.0 * len(ids) / len(cat), ids[:10],
                " ..." if len(ids) > 10 else "", self.f_config,
            )
        # a fit run without a catalog aperture never copied that column over
        col = config.phot.aperture_catalog
        if isinstance(col, str) and col not in cat.colnames:
            if absent.any():
                # NaN: measured in the encircled-energy aperture (aper_<i>)
                cat[col] = np.nan
                cat[col][~absent] = self.catalog[col][rows[~absent]]
            else:
                cat[col] = self.catalog[col][rows]

        self._refresh_catalog_aperture(cat, col)
        psf = self.psfs[ifilt] if self.psfs is not None else None
        throughput = _filter_psf_throughput(
            psf,
            None if self.psf_throughputs is None else self.psf_throughputs[ifilt],
        )
        if isinstance(psf, PSFRegionMap):
            self._refresh_totals(cat, templates, psf, ifilt, throughput)
        _record_psf_ee(
            cat,
            psf,
            getattr(self, "native_pscales", {}).get(ifilt)
            or self._pixel_scale_arcsec(self.wcs[ifilt] if self.wcs is not None else None),
            ifilt,
            throughput,
        )
        _record_ee_anchor(cat, self.psfs[0] if self.psfs is not None else None, 0)
        with self._phase("aperture photometry"):
            self._add_aperture_photometry(
                cat,
                templates,
                [t.flux for t in templates],
                self.residuals[0],
                psf,
                ifilt,
                throughput=throughput,
                weights=self.weights[ifilt] if self.weights is not None else None,
                image=self.images[ifilt],
            )
        # The config snapshot in out_dir still describes the fit, so the table
        # itself says which code and which settings its aperture columns are from.
        cat.meta["PHOTVER"] = (
            source_version(), "mophongo that wrote the aperture columns"
        )
        cat.meta["PHOTCFG"] = (str(config.phot), "settings of the aperture pass")
        # what this pass read beside the fit's products: the weight map of the
        # aperture errors, the catalog of the catalog-side columns, the patch
        rc = self.run_config
        cat.meta["PHOTWHT"] = (Path(rc.wht_lo).name, "weight map of the aperture errors")
        cat.meta["PHOTWKND"] = (rc.wht_lo_kind, "wht_lo_kind of that map")
        cat.meta["PHOTCAT"] = (Path(rc.catalog).name, "catalog of the aperture pass")
        cat.meta["PHOTTRIA"] = (json.dumps(rc.trial) if rc.trial else "none", "trial patch")
        cat.meta["PHOTDIFF"] = (differ, "inputs unlike the fit's")
        logger.info("aperture pass settings: %s", config.phot)

        # No table is ever overwritten: the one being replaced is archived under
        # the next free version number, and the new one says which it is.
        stem = self.f_fit_table.stem
        pattern = re.compile(rf"{re.escape(stem)}\.v(\d+)\.fits")
        archived = [
            int(m.group(1))
            for p in self.out_dir.glob(f"{stem}.v*.fits")
            if (m := pattern.fullmatch(p.name))
        ]
        version = max(archived, default=0) + 1
        previous = self.f_fit_table.with_name(f"{stem}.v{version}.fits")
        cat.meta["TABVER"] = (version + 1, "table version; older: _fit_table.v<N>.fits")
        os.replace(self.f_fit_table, previous)
        with self._phase("write residual + tables"), _quiet_hierarch_warnings():
            cat.write(self.f_fit_table, overwrite=True)
            with fits.open(previous) as hdul:
                if "SCENES" in hdul:
                    fits.append(
                        self.f_fit_table, hdul["SCENES"].data, hdul["SCENES"].header
                    )
        logger.info(
            "aperture photometry redone for %d templates: %s is now version %d "
            "(%d column(s) replaced), version %d archived as %s",
            len(templates), self.f_fit_table.name, version + 1, len(stale),
            version, previous.name,
        )
        return self

    def _refresh_catalog_aperture(self, cat: Table, col: str | float | None) -> None:
        """Take the catalog aperture of the fitted sources from the catalog of this pass.

        ``totcor_cat`` is read from that catalog and corrects the flux in its
        aperture, so the copy of the column that the fit left in its table must
        not be used with it. A source that the catalog no longer has keeps the
        fit's value; it gets no ``totcor_cat`` either. A catalog without the
        column leaves all values of the fit, with a warning.

        Args:
            cat: The fit table, changed in place.
            col: ``phot.aperture_catalog``; only a column name does something.
        """
        if not isinstance(col, str):
            return
        if col not in self.catalog.colnames:
            logger.warning(
                "the catalog of this pass has no column %s: the pass measures in the apertures "
                "of the fit, for which its total correction may not have been made", col,
            )
            return
        by_id = {int(i): k for k, i in enumerate(self.catalog["id"])}
        known = np.flatnonzero([int(i) in by_id for i in cat["id"]])
        rows = [by_id[int(i)] for i in cat["id"][known]]
        new = np.ma.filled(np.ma.asarray(self.catalog[col], dtype=float), np.nan)[rows]
        old = np.ma.filled(np.ma.asarray(cat[col], dtype=float), np.nan)[known]
        changed = ~np.isclose(new, old, rtol=1e-5, atol=0.0, equal_nan=True)
        if changed.any():
            cat[col][known[changed]] = new[changed]
            logger.warning(
                "the catalog aperture %s of %d of %d sources (%.1f%%) is not the one in the fit "
                "table (median %.3g, was %.3g): the pass measures in the new one, for which the "
                "catalog's total correction was made",
                col, int(changed.sum()), len(cat), 100.0 * changed.mean(),
                np.nanmedian(new[changed]), np.nanmedian(old[changed]),
            )

    @contextmanager
    def log_run(self, path: str | Path | None = None):
        """Capture everything the run emits into ``<out_dir>/<name>.log``.

        Both ``logging`` records and bare ``print``/``tqdm`` output go to the
        file, since the package emits through both. The console is unchanged.
        Appends, so successive runs against one output directory accumulate
        rather than overwrite.

        Three channels are captured for the duration of the block: all
        library loggers (a file handler on the root logger, so astropy,
        drizzlepac, and stpsf records reach the file even when the caller
        configured logging first; the root level is raised to INFO if unset
        or higher), ``warnings.warn`` messages (via
        ``logging.captureWarnings``, reset first so an earlier hook does not
        shadow it), and teed stdout/stderr.  Each entry starts with a header
        recording the run name, timestamp, Python version, platform, the
        versions of the main dependencies (numpy, scipy, astropy, photutils,
        drizzlepac, stpsf) and output directory, and ends with the elapsed
        time; if the block raises, a ``FAILED after <t>s`` line is written and
        the exception propagates.  All logging state is restored on exit.

        Args:
            path: Log file; parent directories are created. Defaults to
                ``<out_dir>/<name>.log`` for config-driven runs.

        Yields:
            Path of the log file.
        """
        import platform
        import sys
        import time
        import warnings
        from importlib import metadata

        path = Path(path) if path is not None else self.out_dir / f"{self.run_config.name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)

        # Reentrant: `main` wraps whatever steps were named, and one of those
        # steps may be `all`, which opens its own block. Nesting would tee
        # every line twice and stack two handlers on the root logger, so an
        # inner call just hands back the path the outer one is already using.
        if getattr(self, "_log_run_path", None) is not None:
            yield self._log_run_path
            return
        self._log_run_path = path
        handle = open(path, "a", buffering=1)
        started = time.time()
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        handle.write(f"\n{'=' * 78}\nmophongo run {self.run_config.name}  {stamp}\n")
        handle.write(f"mophongo {source_version()}\n")
        handle.write(f"python {platform.python_version()} on {platform.platform()}\n")
        # the dependencies that set the numbers, so a run says which it used
        versions = []
        for pkg in ("numpy", "scipy", "astropy", "photutils", "drizzlepac", "stpsf"):
            try:
                versions.append(f"{pkg} {metadata.version(pkg)}")
            except metadata.PackageNotFoundError:
                versions.append(f"{pkg} not installed")
        handle.write(f"packages {', '.join(versions)}\n")
        handle.write(f"out_dir {self.out_dir}\n{'=' * 78}\n")

        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, handle), _Tee(old_err, handle)

        fmt = logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"
        )
        # Everything, not just mophongo: astropy, drizzlepac and stpsf log
        # through their own loggers, and a caller that ran basicConfig before
        # this point holds a handler bound to the *original* stderr, so those
        # records would never reach the file. One handler on the root logger
        # catches the lot, and captureWarnings routes warnings.warn there too.
        root = logging.getLogger()
        # remember whether a console handler existed before ours: if it did
        # (e.g. main()'s basicConfig), the package handler below must not be
        # added or every record would print twice on the console
        had_console_handler = bool(root.handlers)
        file_handler = logging.StreamHandler(handle)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        old_root_level = root.level
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
        old_showwarning = warnings.showwarning
        # Long keywords from the input catalog's meta (PHOT_UNIT,
        # WEBBSTARFILT, ...) round-trip as HIERARCH cards by design; the
        # per-card VerifyWarning about it is pure noise at run scale. The write
        # paths filter these themselves as well, for the step-at-a-time
        # invocations that never enter this block.
        old_filters = warnings.filters[:]
        _ignore_hierarch_warnings()
        # captureWarnings is a latch: if some earlier code in this process left
        # it on, another True call is a no-op and whatever hook is currently
        # installed (e.g. pytest's) stays in place. Reset it first so the
        # logging hook is installed now, over the current showwarning.
        logging.captureWarnings(False)
        logging.captureWarnings(True)

        # Console output for package records, but only when nothing else is
        # consuming them. It writes to the real stdout rather than the tee:
        # the file copy already arrives through the root handler above, and
        # teeing here would duplicate every line in the file.
        pkg = logging.getLogger("mophongo")
        handler = None
        if not pkg.handlers and not had_console_handler:
            handler = logging.StreamHandler(old_out)
            handler.setFormatter(fmt)
            pkg.addHandler(handler)
            if pkg.level == logging.NOTSET:
                pkg.setLevel(logging.INFO)
        try:
            yield path
        except BaseException as exc:
            handle.write(f"FAILED after {time.time() - started:.1f}s: "
                         f"{type(exc).__name__}: {exc}\n")
            raise
        else:
            handle.write(f"finished in {time.time() - started:.1f}s\n")
        finally:
            if handler is not None:
                pkg.removeHandler(handler)
            root.removeHandler(file_handler)
            root.setLevel(old_root_level)
            # captureWarnings(False) first: it clears logging's internal "already
            # capturing" flag. Restoring showwarning alone leaves that flag set,
            # and the *next* run's captureWarnings(True) silently does nothing.
            logging.captureWarnings(False)
            warnings.showwarning = old_showwarning
            warnings.filters[:] = old_filters
            self._log_run_path = None
            sys.stdout, sys.stderr = old_out, old_err
            handle.close()

    @contextmanager
    def _phase(self, name: str):
        """Accumulate wall time under ``name`` for the end-of-run breakdown.

        Re-entering a name adds to it, so a phase inside a per-band loop
        reports its total across bands rather than the last one.

        Phases must not nest: :meth:`report_timings` reports them against the
        whole invocation, so a phase inside another would be counted twice and
        would hide the unaccounted remainder. Yields a :class:`_PhaseTag` whose
        :meth:`~_PhaseTag.from_disk` retags a phase that reloaded its product.
        """
        if not hasattr(self, "_timings"):
            self._timings: dict[str, float] = {}
        if name.startswith("step: "):
            # a caller is partitioning the whole invocation and will report
            # once at the end; run() must not report its own half-finished view
            self._defer_timings = True
        tag = _PhaseTag(name)
        started = time.perf_counter()
        try:
            yield tag
        finally:
            dt = time.perf_counter() - started
            self._timings[tag.name] = self._timings.get(tag.name, 0.0) + dt

    def report_timings(self, total: float | None = None) -> None:
        """Log the per-section wall-clock breakdown, longest first."""
        timings = getattr(self, "_timings", None)
        if not timings:
            return
        # Two levels, reported separately: CLI steps partition the invocation
        # coarsely, the phases partition it finely. Listing both in one table
        # would double-count and the percentages would exceed 100. Both are
        # reported against the same denominator -- the whole invocation -- so
        # the phase table's ``(other)`` row is the genuinely untimed remainder.
        steps = {k[len("step: "):]: v for k, v in timings.items() if k.startswith("step: ")}
        inner = {k: v for k, v in timings.items() if not k.startswith("step: ")}
        total = total if total is not None else sum(steps.values()) or sum(inner.values())
        width = max(len(k) for k in list(steps) + list(inner))

        def _table(title: str, items: dict[str, float], denom: float) -> None:
            if not items:
                return
            logger.info("%s (%s):", title, _fmt_hms(denom))
            for name, dt in sorted(items.items(), key=lambda kv: -kv[1]):
                logger.info("  %-*s  %9s  %5.1f%%", width, name,
                            _fmt_hms(dt), 100.0 * dt / max(denom, 1e-9))
            rest = denom - sum(items.values())
            if rest > 0.02 * denom:
                logger.info("  %-*s  %9s  %5.1f%%", width, "(other)",
                            _fmt_hms(rest), 100.0 * rest / max(denom, 1e-9))

        _table("time by step", steps, total)
        _table("time by phase", inner, total)

    def build_repair_cache(self) -> "Pipeline":
        """Run the saturation repair, write its cache, and stop before the fit.

        A campaign submits a field's bands together, and each would otherwise
        re-run the same repair: it depends on the detection image, its weight,
        the segmap and catalog, ``psf.pattern_hi``, the halo pattern,
        ``repair_kwargs``, the trial box and the repair code version
        (:meth:`_repair_provenance`), and on nothing that varies between bands.
        Running it once per field turns that duplicated work into a cache hit,
        and removes the concurrent writes to a shared cache file that come with
        submitting the bands together.

        ``kernels=False`` stops :meth:`load_data` building a matching-kernel
        map, which is per-band and not shared.

        Needs the detection-band and halo ePSF grids to exist already. On a
        cluster whose compute nodes have no route to MAST — OzStar — build them
        on the login node first (``examples/ozstar/jobs/build_psfs.sh``); where
        compute has internet, :meth:`prep` does both in one job.
        """
        cfg = self.run_config
        if cfg is None:
            raise RuntimeError("build_repair_cache needs a config-driven run")
        if not cfg.repair_saturated:
            logger.info("repair_saturated is off: no cache to build")
            return self
        with self.log_run() as log_path:
            logger.info("logging this repair to %s", log_path)
            self.load_data(kernels=False)
        return self

    def prep(self) -> "Pipeline":
        """Build what every band of this field shares, and stop.

        :meth:`build_psfs` — which builds or reloads the ePSF grids and writes
        this band's PSF region maps, the ones ``seed_cache.sh`` links into the
        other bands' run directories — followed by
        :meth:`build_repair_cache`.

        One job, so this suits a cluster whose compute nodes can reach MAST.
        Where they cannot, run the two halves on the machines that can: grids
        on the login node, then the ``repair`` step as an ordinary job.
        """
        self.build_psfs()
        return self.build_repair_cache()

    def run_all(self) -> "Pipeline":
        """All steps in order: psfs, kernels, fit, outputs.

        Everything the run emits is also written to ``<out_dir>/<name>.log``.
        """
        with self.log_run() as log_path:
            logger.info("logging this run to %s", log_path)
            started = time.perf_counter()
            # run() reports its own breakdown when it is the whole job; here it
            # is a quarter of one, so hold the report until the outputs are
            # written. `outer` is the CLI running `all` as a step: it reports.
            outer = getattr(self, "_defer_timings", False)
            self._defer_timings = True
            self.build_psfs()
            self.build_kernels()
            self.run()
            self.write_outputs()
            if not outer:
                self._defer_timings = False
                self.report_timings(time.perf_counter() - started)
        return self

    def _update_catalog_with_fluxes(
        self,
        cat: Table,
        templates: list[Template],
        fluxes: np.ndarray,
        errs: np.ndarray,
        err_pred: np.ndarray,
        throughput: float,
        idx: int,
        scene_ids: np.ndarray | list[int] | None = None,
        scene_flags: dict[int, int] | None = None,
    ) -> None:
        """Insert measured fluxes into the output catalog.

        Parameters
        ----------
        cat
            Catalog to update.
        templates
            Templates associated with the fitted sources.
        fluxes, errs, err_pred
            Model-template flux measurements and their uncertainties.
        throughput
            Filter-level finite-support PSF sum, used only for templates whose
            per-source ``ee_psf_lo`` is missing.  Total-flux columns divide
            model fluxes/errors by the encircled energy of the low-resolution
            PSF stamp at each source position, which is the one factor between
            the fitted amplitude and a total flux.  A value of 1 applies no
            missing-PSF-support correction.
        idx
            Index of the current image (used for column naming).
        scene_ids
            Scene id of each template, in ``templates`` order. Written as
            ``scene_<idx>`` so scene membership survives the run: scenes are not
            persisted otherwise, and without it ``load_fit`` cannot rebuild them
            and the scene diagnostics can only be regenerated by refitting.
            Sources with no template keep -1.
        scene_flags
            Scene-level astrometry verdict per scene id, inherited by every
            source fitted in that scene and written as ``flag_astrom_<idx>``
            (0 converged, 1 still moving when the pass budget ran out and
            therefore fitted at zero shift).
            Sources with no template, and scenes with no verdict, keep -1.
            2: the post-run field check replaced the scene's shift by the
            shift field of its neighbors (``FitConfig.astrom_field_check``).
        """

        parent_ids = [
            tmpl.id_parent if getattr(tmpl, "parent_id", None) is not None else tmpl.id
            for tmpl in templates
        ]
        id_to_index = {id_: i for i, id_ in enumerate(cat["id"])}
        cat[f"flux_{idx}"] = self.config.bad_value
        cat[f"err_{idx}"] = self.config.bad_value
        cat[f"err_pred_{idx}"] = self.config.bad_value
        cat[f"throughput_{idx}"] = self.config.bad_value
        cat[f"flux_{idx}_total"] = self.config.bad_value
        cat[f"err_{idx}_total"] = self.config.bad_value
        cat[f"err_pred_{idx}_total"] = self.config.bad_value
        cat[f"scene_{idx}"] = -1
        # Scene-level astrometry verdict, inherited by every member source.
        # int16, not int8: astropy writes an int8 column as a FITS logical,
        # and -1 comes back as True.
        cat[f"flag_astrom_{idx}"] = np.full(len(cat), -1, dtype=np.int16)
        # 1 where the solve held the flux at its lower bound (FitConfig.fit_method)
        cat[f"flag_bound_{idx}"] = np.full(len(cat), -1, dtype=np.int16)
        # Anchor weight from FitConfig.astrom_robust: 1.0 when the pass is off,
        # declined, or found nothing to downweight; 0.0 for a rejected anchor.
        # Always written, so an A/B pair of runs differs in the column values
        # rather than in the schema.
        cat[f"astrom_weight_{idx}"] = np.ones(len(cat), dtype=np.float32)

        if not np.isfinite(throughput) or throughput <= 0.0:
            logger.warning(
                "filter %d: PSF throughput is %r (non-finite or <= 0); applying "
                "NO missing-flux correction (=1). flux_%d_total will equal "
                "flux_%d for sources without a per-source ee_psf_lo.",
                idx, throughput, idx, idx,
            )
            throughput = 1.0
        throughput = float(throughput)

        flux_sum: defaultdict[int, float] = defaultdict(float)
        err_sum: defaultdict[int, float] = defaultdict(float)
        err_pred_sum: defaultdict[int, float] = defaultdict(float)
        flux_total_sum: defaultdict[int, float] = defaultdict(float)
        err_total_sum: defaultdict[int, float] = defaultdict(float)
        err_pred_total_sum: defaultdict[int, float] = defaultdict(float)
        # ee_psf_lo is measured on the drizzled stamp at each source position
        # (PSFRegionMap.get_ee_box, recorded by Templates.convolve_templates).
        # The filter-level mean is the fallback for templates that never saw a
        # PSF map.  ee_tmpl is not applied here: flux_<i>_total of a blend then
        # counts the wing light on a neighbour's segment in both sources, unless
        # psf_wings_norm_after_zeroing is set (docs/templates.md, "Normalization
        # order").
        ee_used: list[float] = []
        n_fallback = 0
        # first template wins for a parent: deblend children of one source share
        # a scene, so any of them names it
        scene_of_parent: dict[int, int] = {}
        # Weakest anchor weight among a parent's templates: a source whose only
        # fragment was rejected reads 0, one never downweighted reads 1. The
        # minimum rather than a mean, because the question the column answers
        # is whether any part of this source was thrown out of the shift fit.
        astrom_w_of_parent: dict[int, float] = {}
        bound_of_parent: dict[int, bool] = {}
        for k, (tmpl, pid, fl, er, ep) in enumerate(
            zip(templates, parent_ids, fluxes, errs, err_pred)
        ):
            if pid is None:
                continue
            if scene_ids is not None and k < len(scene_ids):
                scene_of_parent.setdefault(pid, int(scene_ids[k]))
            aw = float(getattr(tmpl, "astrom_weight", 1.0))
            astrom_w_of_parent[pid] = min(astrom_w_of_parent.get(pid, 1.0), aw)
            bound_of_parent[pid] = bound_of_parent.get(pid, False) or bool(
                getattr(tmpl, "at_bound", False)
            )
            ee = getattr(tmpl, "ee_psf_lo", np.nan)
            if not np.isfinite(ee) or ee <= 0.0:
                ee = throughput
                n_fallback += 1
            ee = float(ee)
            ee_used.append(ee)
            flux_sum[pid] += fl
            err_sum[pid] = float(np.sqrt(err_sum[pid] ** 2 + er**2))
            err_pred_sum[pid] = float(np.sqrt(err_pred_sum[pid] ** 2 + ep**2))
            flux_total_sum[pid] += fl / ee
            err_total_sum[pid] = float(
                np.sqrt(err_total_sum[pid] ** 2 + (er / ee) ** 2)
            )
            err_pred_total_sum[pid] = float(
                np.sqrt(err_pred_total_sum[pid] ** 2 + (ep / ee) ** 2)
            )
        if ee_used:
            arr = np.asarray(ee_used)
            logger.info(
                "flux_%d_total divided by ee_psf_lo: median %.5f, range %.5f-%.5f "
                "over %d templates (%d fell back to the filter mean %.5f)",
                idx, float(np.median(arr)), float(arr.min()), float(arr.max()),
                arr.size, n_fallback, throughput,
            )
            # per-source EE missing on some sources is a broken propagation
            # chain (resampling/restore dropped ee_psf_lo), not a normal state:
            # their totals silently degrade to the filter-mean correction.
            if 0 < n_fallback:
                logger.warning(
                    "filter %d: %d of %d templates have no finite ee_psf_lo; "
                    "their flux_%d_total uses the filter-mean EE %.5f instead "
                    "of the per-source value",
                    idx, n_fallback, arr.size, idx, throughput,
                )

        n_no_weight = 0
        for pid, fl in flux_sum.items():
            ci = id_to_index.get(pid)
            if ci is None:
                continue
            if np.isinf(err_pred_sum[pid]):
                # No pixel with weight: the ridge alone set the solver's flux
                # (0) and its error, so both stay at bad_value.
                n_no_weight += 1
            else:
                cat[f"flux_{idx}"][ci] = fl
                cat[f"err_{idx}"][ci] = err_sum[pid]
                cat[f"flux_{idx}_total"][ci] = flux_total_sum[pid]
                cat[f"err_{idx}_total"][ci] = err_total_sum[pid]
            cat[f"err_pred_{idx}"][ci] = err_pred_sum[pid]
            cat[f"err_pred_{idx}_total"][ci] = err_pred_total_sum[pid]
            cat[f"throughput_{idx}"][ci] = throughput
            cat[f"astrom_weight_{idx}"][ci] = astrom_w_of_parent.get(pid, 1.0)
            cat[f"flag_bound_{idx}"][ci] = int(bound_of_parent[pid])
            sid = scene_of_parent.get(pid, -1)
            cat[f"scene_{idx}"][ci] = sid
            if scene_flags:
                cat[f"flag_astrom_{idx}"][ci] = scene_flags.get(sid, -1)
        if n_no_weight:
            logger.warning(
                "filter %d: %d of %d fitted sources have no pixel with weight under "
                "their template; flux_%d and err_%d are not set for them",
                idx, n_no_weight, len(flux_sum), idx, idx,
            )

    # ------------------------------------------------------------------
    # template build scheme (extend_mode) resolution
    # ------------------------------------------------------------------
    #: Accepted constructor-override spellings -> canonical ``extend_mode``.
    _LEGACY_EXTEND_MODES = {
        None: "none",
        "none": "none",
        "default": "psf_wings",
        "psf_wings": "psf_wings",
        "psf": "psf_convolution",
        "psf_convolution": "psf_convolution",
        "psf_model": "psf_model",
        "wren": "wren",
        "classic": "classic",
    }

    def _resolve_extend_mode(self, config: FitConfig) -> str:
        """Return the active build scheme.

        ``Pipeline(extend_mode=...)`` overrides when given (used by tests and
        verification runs); otherwise ``FitConfig.extend_mode`` decides.
        """
        if self.extend_mode_override is not None:
            key = str(self.extend_mode_override).lower()
            if key not in self._LEGACY_EXTEND_MODES:
                raise ValueError(f"Unknown extend_mode {self.extend_mode_override!r}")
            return self._LEGACY_EXTEND_MODES[key]
        mode = str(getattr(config, "extend_mode", "default") or "default").lower()
        mode = EXTEND_MODE_ALIASES.get(mode, mode)
        if mode not in EXTEND_MODES:
            raise ValueError(f"Unknown extend_mode {mode!r}; expected one of {EXTEND_MODES}")
        return mode

    def _extend_scheme_kwargs(self, mode: str, config: FitConfig) -> dict:
        """``extract_templates`` kwargs for the ``'wren'``/``'classic'`` schemes.

        The two reference codes size their stamps globally before extraction.
        ``classic`` needs only the detection PSF; ``wren`` also needs the fill
        radius ``r_fill = max(R_ee, r_aper + kernel_half_width)`` so the
        template covers the measurement aperture plus a convolution margin.
        """
        if mode not in ("psf_wings", "wren", "classic"):
            return {}

        weights = self.weights if self.weights is not None else []
        det_weight = weights[0] if len(weights) > 0 else None
        if det_weight is None and getattr(self, "_det_weight_released", False):
            raise RuntimeError(
                f"extend_mode={mode!r} needs the detection-band weight map, which "
                "run() released after building the templates (it is as large as "
                "the detection mosaic and the fit never reads it again). Build a "
                "fresh Pipeline to fit these data again."
            )
        kwargs: dict = {
            "extend_mode": mode,
            "detection_psf": self._psf_for_template_extension(),
            "detection_weight": det_weight,
        }
        if mode == "psf_wings":
            kwargs["psf_wings"] = template_schemes.PsfWingsParams(
                snrlo_psf=float(config.psf_wings_snrlo),
                blend_p=float(config.psf_wings_blend_p),
                background_only=bool(config.extend_wings_background_only),
                rms=None if config.psf_wings_rms is None else float(config.psf_wings_rms),
                norm_after_zeroing=bool(config.psf_wings_norm_after_zeroing),
            )
            return kwargs
        if mode == "classic":
            kwargs["classic"] = template_schemes.ClassicParams(
                tmpl_snrlo=float(config.classic_tmpl_snrlo),
                rms=None if config.classic_rms is None else float(config.classic_rms),
            )
            return kwargs

        # Detection-grid aperture radius (scalar apertures only; a per-band
        # array leaves it None, which only disables the flux_beyond_aper
        # crowding bookkeeping).
        r_ap = None
        scalar_ap = np.isscalar(config.phot.aperture_diam) and not isinstance(config.phot.aperture_diam, str)
        if scalar_ap:
            if config.phot.units == "arcsec":
                pscale = self._pixel_scale_arcsec(self.wcs[0] if self.wcs is not None else None)
                if pscale:
                    r_ap = 0.5 * float(config.phot.aperture_diam) / pscale
            else:
                r_ap = 0.5 * float(config.phot.aperture_diam)

        # Largest matching-kernel effective half-width over the fitted bands
        # (95% encircled radius of |K|, not the zero-padded array size).
        kernel_hw = 0.0
        for kern in (self.kernels or []):
            arr = None
            if isinstance(kern, PSFRegionMap):
                arr = np.asarray(kern.psfs[0], dtype=float) if len(kern.psfs) else None
            elif kern is not None:
                arr = np.asarray(kern, dtype=float)
            if arr is not None and arr.ndim == 2 and np.abs(arr).sum() > 0:
                try:
                    kernel_hw = max(kernel_hw, template_schemes.psf_ee_radius_pix(np.abs(arr), 0.95))
                except ValueError:  # pragma: no cover - degenerate kernel
                    pass

        psf_rep = template_schemes.representative_psf(
            kwargs["detection_psf"], float(config.wren_ee_fraction)
        )
        ee_reach = template_schemes.psf_ee_radius_pix(psf_rep, float(config.wren_ee_fraction))
        r_fill = template_schemes.wren_fill_radius(
            psf_rep,
            ee_fraction=float(config.wren_ee_fraction),
            aperture_radius_pix=r_ap,
            kernel_half_width=kernel_hw,
        )
        logger.info(
            "Template build scheme 'wren': fill radius %.1f pix, PSF-wing reach "
            "%.1f pix @ %.0f%% EE", r_fill, ee_reach, 100.0 * float(config.wren_ee_fraction)
        )
        kwargs["wren"] = template_schemes.WrenParams(
            max_radius_pix=float(r_fill),
            psf_ee_radius_pix=float(ee_reach),
            aperture_radius_pix=None if r_ap is None else float(r_ap),
            ee_fraction=float(config.wren_ee_fraction),
            fit_snrlo_psf=float(config.wren_fit_snrlo_psf),
            wings_snr_psf=float(config.wren_wings_snr_psf),
            blend_p=float(config.wren_blend_p),
            blend_annulus=float(config.wren_blend_annulus),
            bg_rms=None if config.wren_bg_rms is None else float(config.wren_bg_rms),
        )
        return kwargs

    def _apply_extension_pass(self, tmpls: Templates, mode: str, config: FitConfig) -> None:
        """Run the post-extraction extension for ``'psf_convolution'``/``'psf_model'``."""
        if mode == "psf_convolution":
            tmpls.extend_with_psf(
                self._psf_for_template_extension(),
                skip_deblended=bool(config.skip_template_extension_for_deblended),
                background_only=bool(config.extend_wings_background_only),
                inplace=True,
            )
        elif mode == "psf_model":
            tmpls.extend_with_psf_model(
                self._psf_for_template_extension(),
                mode="model",
                skip_deblended=bool(config.skip_template_extension_for_deblended),
                inplace=True,
            )

    def _pixel_scale_arcsec(self, w: WCS | None) -> float | None:
        try:
            if w is None:
                return None
            # (dy, dx) scale; pick x
            return float(proj_plane_pixel_scales(w)[0] * 3600.0)
        except Exception:
            return None

    def _gaussian_fwhm_pix(self, psf: np.ndarray | None) -> float | None:
        if psf is None:
            return None
        try:
            from .utils import measure_shape

            mask = psf > (0.0 if np.min(psf) >= 0 else np.median(psf))
            _, _, sx, sy, _ = measure_shape(psf.astype(np.float32), mask.astype(bool))
            return 2.354820045 * float(np.sqrt(sx * sy))
        except Exception:
            return None

    def _ee_ap_diam_arcsec(self, idx: int, ee_fraction: float) -> float | None:
        """Diameter [arcsec] enclosing ``ee_fraction`` of band ``idx``'s model PSF.

        Measured on the drizzled stamp *after* the Gaussian diffusion blur --
        ``self.psfs[idx]`` is the blurred map (`build_psfs` assigns
        ``prm_lo``), which is the PSF the matching kernel was built against.
        Measuring the model rather than an empirical star is deliberate: the
        blur is already fitted to the model/star mismatch, so the model curve
        is the one the corrections are consistent with.

        Returns ``None`` when there is no usable PSF, the map does not know the
        scale of its own stamps, or the stamp never reaches ``ee_fraction``
        inside its inscribed circle, which leaves the caller on its FWHM
        fallback rather than inventing a radius.
        """
        from .psf import stamp_encircled_energy

        if self.psfs is None or len(self.psfs) <= idx or self.psfs[idx] is None:
            return None
        psf_i = self.psfs[idx]

        if isinstance(psf_i, np.ndarray):
            cube, pscale_psf = psf_i, self._pixel_scale_arcsec(
                self.wcs[idx] if self.wcs is not None else None
            )
        else:  # PSFRegionMap: average over the map, and it knows its own scale
            cube = np.asarray(getattr(psf_i, "psfs", None))
            pscale_psf = float(getattr(psf_i, "pscale", 0.0)) or None
            # 1.0 is the field's "unknown, radii in pixels" default, not a real
            # mosaic scale. Reading it as arcsec is how this returned a 9.6"
            # aperture for F770W; refuse it instead of scaling by 1/pscale.
            if pscale_psf == 1.0:
                logger.warning(
                    "image %d: PSF map %r carries no pixel scale (pscale=1.0); "
                    "cannot size an aperture by encircled energy from it, "
                    "falling back to 1.5x FWHM. Rebuild the PSF maps.",
                    idx, getattr(psf_i, "name", None),
                )
                return None
        if cube is None or cube.size == 0 or not pscale_psf or pscale_psf <= 0:
            return None

        ee = stamp_encircled_energy(cube, pscale_psf, ee_fraction=float(ee_fraction))
        r_ee = float(ee.get("r_ee", np.nan))
        if not np.isfinite(r_ee) or r_ee <= 0:
            logger.warning(
                "aperture_ee=%.3f not reached within the PSF stamp for image %d "
                "(inscribed circle holds %.4f); falling back to 1.5x FWHM",
                ee_fraction, idx, float(ee.get("ee_circ", np.nan)),
            )
            return None
        return 2.0 * r_ee

    def _resolve_image_ap_radius_pix(self, idx: int, cfg: _FitConfig) -> float:
        """
        Diameter source: cfg.phot.aperture_diam
        - float/int => same for all images
        - np.ndarray(len(images)-1) => per image (idx>=1), pick [idx-1]
        - None => the diameter enclosing cfg.phot.aperture_ee of image idx's
                    model PSF; then 1.5 × FWHM of PSF[idx], fallback a
                    *radius* of 3.0 pixels of image idx if PSF is missing.
        Units: cfg.phot.units ("arcsec" or "pix"); the encircled-energy path is
        always in arcsec, since that is what the PSF stamp measures.
        """
        diam = None
        if isinstance(cfg.phot.aperture_diam, (int, float, np.integer, np.floating)):
            diam = float(cfg.phot.aperture_diam)
        elif isinstance(cfg.phot.aperture_diam, (np.ndarray, list, tuple)):
            # array (or the list a JSON config gives) corresponds to images[1:], so use [idx-1]
            if np.size(cfg.phot.aperture_diam) != (len(self.images) - 1):
                raise ValueError("aperture_diam array must have len(images)-1 elements")
            diam = float(cfg.phot.aperture_diam[idx - 1])  # idx>=1 by construction here

        if diam is None and cfg.phot.aperture_ee is not None:
            ee_diam = self._ee_ap_diam_arcsec(idx, float(cfg.phot.aperture_ee))
            if ee_diam is not None:
                pscale = self._pixel_scale_arcsec(
                    self.wcs[idx] if self.wcs is not None else None
                )
                if not pscale or pscale <= 0:
                    raise ValueError("aperture_ee requires valid WCS for each image")
                logger.info(
                    'image %d: aperture_ee=%.3f -> %.3f" diameter (%.2f pix)',
                    idx, float(cfg.phot.aperture_ee), ee_diam, ee_diam / pscale,
                )
                return float(ee_diam / (2.0 * pscale))

        if diam is None:
            # default: a diameter of 1.5×FWHM of this image PSF (pixels)
            psf_i = None
            if self.psfs is not None and len(self.psfs) > idx:
                psf_i = self.psfs[idx]
                if isinstance(psf_i, np.ndarray):
                    fwhm_pix = self._gaussian_fwhm_pix(psf_i)
                else:
                    # PSFRegionMap: use the first PSF as a representative
                    try:
                        fwhm_pix = self._gaussian_fwhm_pix(psf_i.psfs[0])
                    except Exception:
                        fwhm_pix = None
                    # stamp pixels -> pixels of the fit grid (1.0: scale not recorded)
                    pscale = self._pixel_scale_arcsec(self.wcs[idx] if self.wcs is not None else None)
                    if fwhm_pix and pscale and getattr(psf_i, "pscale", 1.0) != 1.0:
                        fwhm_pix *= psf_i.pscale / pscale
            else:
                fwhm_pix = None
            rad_pix = 0.75 * fwhm_pix if fwhm_pix and fwhm_pix > 0 else 3.0
            logger.info(f"Using aperture diam 1.5x fwhm {2*rad_pix:.2f} pix for image {idx}")
            return float(rad_pix)

        # convert diameter to pixels if needed
        if cfg.phot.units.lower().startswith("arc"):
            pscale = self._pixel_scale_arcsec(self.wcs[idx] if self.wcs is not None else None)
            if not pscale or pscale <= 0:
                raise ValueError("aperture_diam in arcsec requires valid WCS for each image")
            return float(diam / (2.0 * pscale))
        else:
            return float(diam / 2.0)  # already in pixels

    def _resolve_catalog_ap_radius_pix(
        self, cat: Table, cfg: _FitConfig, r_default: float | None = None
    ) -> dict[int, float]:
        """
        Return per-source catalog aperture *radius in pixels of the reference image (idx=0)*.

        Source:
        - str => table column name with per-source *diameters*
        - float/int => fixed *diameter* for all sources
        - None => default 1.5 × FWHM of PSF[0] in pixels (fallback 3.0)

        Units: cfg.phot.units ("arcsec" or "pix")
        """
        # get reference pixel scale
        pscale_ref = self._pixel_scale_arcsec(self.wcs[0] if self.wcs is not None else None)

        out: dict[int, float] = {}

        # if no catalog, default to r_default for all (if given)
        if cfg.phot.aperture_catalog is None:
            for i, _ in enumerate(cat["id"]):
                out[int(cat["id"][i])] = r_default
            return out

        # get from catalog
        if isinstance(cfg.phot.aperture_catalog, (int, float)):
            diam = float(cfg.phot.aperture_catalog)
            if cfg.phot.units.lower().startswith("arc"):
                if not pscale_ref or pscale_ref <= 0:
                    raise ValueError("aperture_catalog in arcsec requires valid ref WCS")
                rad = diam / (2.0 * pscale_ref)
            else:
                rad = diam / 2.0
            for i, _ in enumerate(cat["id"]):
                out[int(cat["id"][i])] = float(rad)
            return out

        # string column name
        col = str(cfg.phot.aperture_catalog)
        if col not in cat.colnames:
            raise ValueError(f"aperture_catalog column '{col}' not found in table")
        if cfg.phot.units.lower().startswith("arc"):
            if not pscale_ref or pscale_ref <= 0:
                raise ValueError("aperture_catalog in arcsec requires valid ref WCS")
            for i, _ in enumerate(cat["id"]):
                diam = float(cat[col][i])
                out[int(cat["id"][i])] = float(diam / (2.0 * pscale_ref))
        else:
            for i, _ in enumerate(cat["id"]):
                diam = float(cat[col][i])
                out[int(cat["id"][i])] = float(diam / 2.0)

        return out

    def _aperture_sum_on_template(
        self, tmpl: Template, radius_pix: float,
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> float:
        """Exact aperture sum on a template image centered on its own center.

        ``offset`` displaces the aperture from the catalog position — pass
        the template's accumulated astrometric shift so the aperture follows
        the source the template was resampled onto.
        """
        x0 = tmpl.input_position_cutout[0] + float(offset[0])
        y0 = tmpl.input_position_cutout[1] + float(offset[1])
        box, frac = _aperture_weights(x0, y0, radius_pix, tmpl.data.shape)
        return _weighted_sum(tmpl.data[box], frac)

    def _catalog_aperture_maps(self) -> tuple[np.ndarray, np.ndarray | None]:
        """Segmentation map and detection weight the catalog apertures were measured with.

        A config-driven run maps its files again and reads only the pixels under
        the apertures: :meth:`run` has released the weight by then, and the
        saturation repair changes both maps in memory.
        """
        cfg = getattr(self, "run_config", None)
        if cfg is not None:
            return _read_image(cfg.segmap), _read_image(self.resolve_wht_hi())
        if self.segmap is None:
            raise ValueError("phot.aperture_neighbor_scaling needs a segmentation map")
        return self.segmap, self.weights[0] if self.weights else None

    @staticmethod
    def _neighbor_area_scaling(
        position: tuple[float, float], radius_pix: float, own: tuple[int, ...],
        segmap: np.ndarray, weight: np.ndarray | None,
    ) -> float:
        """Area of an aperture over its part outside other segments; NaN if none is left.

        This is the factor by which ``sep.sum_circle`` with ``segmap`` and
        ``seg_id`` scales a sum up for the pixels of other segments. Pixels
        without weight count in neither area: the catalog scales for them as
        well, but its aperture-to-total already carries that part.
        """
        mask = CircularAperture(position, r=float(radius_pix)).to_mask(method="exact")
        sl, sl_mask = mask.get_overlap_slices(segmap.shape)
        if sl is None:
            return np.nan
        area, seg = mask.data[sl_mask], segmap[sl]
        if weight is not None:
            w = weight[sl]
            area = np.where(np.isfinite(w) & (w > 0), area, 0.0)
        kept = np.where((seg == 0) | np.isin(seg, own), area, 0.0).sum()
        return float(area.sum() / kept) if kept > 0 else np.nan

    def _totcor_cat(self, cat: Table) -> tuple[dict[int, float], dict[int, float]]:
        """Catalog-side aperture-to-total and hi-res stamp EE, per source id.

        ``totcor_cat`` is the total flux over the flux inside the catalog
        aperture, on the detection catalog's convention. Two routes:

        * ``phot.totcor_col`` names the catalog column that holds it, read as
          given.
        * Otherwise it is rebuilt from three catalog columns as

              totcor_cat = (f_kron / f_aper) / EE_H(k * R_kron)

          the catalog's Kron-to-aperture flux ratio times the inverse
          encircled energy of the high-resolution PSF at the Kron radius (the
          flux-estimator report's ``tcorH``). The radius column is in arcsec
          and is taken as the radius of the Kron aperture; ``phot.kron_k``
          (default 1) multiplies a column that holds the unscaled radius.

        ``EE_H`` is absolute: the fraction of a point source's total flux
        inside the radius, which is the stamp-relative fraction times
        ``ee_psf_hi``, the fraction of that total the finite PSF stamp holds
        (its sum for an absolutely calibrated stamp, or the explicit
        throughput of the high-resolution band). A catalog column is absolute
        too, so the two routes are on one scale. With both set the column is
        used, and the rebuilt value is compared against it in the log.

        Both are band-independent and written once, to ``totcor_cat`` and
        ``ee_psf_hi``.

        Returns:
            ``totcor_cat`` and ``ee_psf_hi`` by source id. Empty when neither
            route is configured.
        """
        cfg = self.config
        col = cfg.phot.totcor_col
        kron_cols = (cfg.phot.kron_flux_col, cfg.phot.aper_flux_col, cfg.phot.kron_radius_col)
        rebuild = all(c is not None for c in kron_cols)
        source_cat = self.catalog
        if source_cat is None or (col is None and not rebuild):
            return {}, {}
        if col is not None and col not in source_cat.colnames:
            raise ValueError(f"totcor_col column '{col}' not found in the catalog")
        if rebuild:
            missing = [c for c in kron_cols if c not in source_cat.colnames]
            if missing:
                logger.warning("totcor_cat not rebuilt: catalog lacks column(s) %s", missing)
                rebuild = False
        psf_hi, _ = self._band_psfs(1)
        pscale = self._pixel_scale_arcsec(self.wcs[0] if self.wcs is not None else None)
        if rebuild and psf_hi is None:
            logger.warning("totcor_cat not rebuilt: no high-resolution PSF available")
            rebuild = False
        if rebuild and (not pscale or pscale <= 0):
            logger.warning("totcor_cat not rebuilt: no reference pixel scale")
            rebuild = False
        if col is None and not rebuild:
            return {}, {}
        if psf_hi is None:
            logger.warning(
                "no high-resolution PSF available: ee_psf_hi is taken as the "
                "explicit throughput of that band, or 1"
            )
        explicit = None if self.psf_throughputs is None else self.psf_throughputs[0]
        if not (explicit is not None and np.isfinite(explicit) and explicit > 0.0):
            explicit = None

        for name in ("totcor_cat", "ee_psf_hi"):
            if name not in cat.colnames:
                cat[name] = cfg.bad_value
        id_to_row = {int(i): k for k, i in enumerate(cat["id"])}
        wcs_hi = self.wcs[0] if self.wcs is not None else None

        def _values(name: str) -> np.ndarray:
            """A catalog column as plain floats, NaN where it is masked."""
            return np.ma.filled(np.ma.asarray(source_cat[name]).astype(float), np.nan)

        radec = None
        if psf_hi is not None and wcs_hi is not None:
            radec = np.column_stack(wcs_hi.wcs_pix2world(_values("x"), _values("y"), 0)).tolist()
        totcor = _values(col) if col is not None else None
        if rebuild:
            kron_flux, aper_flux, kron_radius = (_values(c) for c in kron_cols)
        # the sum of each PSF stamp, by its index: a region holds many sources
        stamp_sums: dict[int, float] = {}

        col_tcc, col_ee = cat["totcor_cat"], cat["ee_psf_hi"]
        out: dict[int, float] = {}
        ee_hi_by_id: dict[int, float] = {}
        both: list[tuple[float, float]] = []  # (rebuilt, column) where both exist
        n_bad = 0
        # Kron-route sources without a total, by catalog input (one source can count twice)
        why = {"kron_flux": 0, "aper_flux": 0, "kron_radius": 0}
        for n, sid in enumerate(int(i) for i in source_cat["id"]):
            ci = id_to_row.get(sid)
            if ci is None:
                continue
            stamp, tot = None, np.nan
            if psf_hi is not None:
                key = 0
                if isinstance(psf_hi, PSFRegionMap):
                    key = psf_hi.stamp_index(*(radec[n] if radec is not None else (None, None)))
                    stamp = psf_hi.psfs[key]
                else:
                    stamp = np.asarray(psf_hi)
                if key not in stamp_sums:
                    stamp_sums[key] = float(np.nansum(stamp))
                tot = stamp_sums[key]
            # fraction of a point source's light inside the hi-res PSF stamp
            if explicit is not None:
                ee_hi = float(explicit)
            elif np.isfinite(tot) and tot > 0:
                ee_hi = min(tot, 1.0)
            else:
                ee_hi = 1.0
            ee_hi_by_id[sid] = ee_hi
            col_ee[ci] = ee_hi

            rebuilt = np.nan
            if rebuild and stamp is not None and np.isfinite(tot) and tot > 0:
                f_kron, f_aper = float(kron_flux[n]), float(aper_flux[n])
                r_kron = float(kron_radius[n])  # arcsec
                if (np.isfinite(f_kron) and f_kron > 0 and np.isfinite(f_aper) and f_aper > 0
                        and np.isfinite(r_kron) and r_kron > 0):
                    r_pix = float(cfg.phot.kron_k) * r_kron / pscale
                    cy, cx = (stamp.shape[0] - 1) / 2.0, (stamp.shape[1] - 1) / 2.0
                    box, frac = _aperture_weights(cx, cy, max(r_pix, 0.5), stamp.shape)
                    inside = _weighted_sum(stamp[box], frac)
                    if np.isfinite(inside) and inside > 0:
                        # absolute: stamp-relative fraction times the stamp's own EE
                        ee_h = min(inside / tot * ee_hi, 1.0)
                        rebuilt = (f_kron / f_aper) / ee_h

            if col is not None:
                tcc = float(totcor[n])
                if not (np.isfinite(tcc) and tcc > 0):
                    tcc = np.nan
                elif np.isfinite(rebuilt):
                    both.append((rebuilt, tcc))
            else:
                tcc = rebuilt
            if not np.isfinite(tcc):
                n_bad += 1
                if col is None and rebuild:
                    f_kron, f_aper, r_kron = kron_flux[n], aper_flux[n], kron_radius[n]
                    why["kron_flux"] += not (np.isfinite(f_kron) and f_kron > 0)
                    why["aper_flux"] += not (np.isfinite(f_aper) and f_aper > 0)
                    why["kron_radius"] += not (np.isfinite(r_kron) and r_kron > 0)
                continue
            out[sid] = tcc
            col_tcc[ci] = tcc
        if n_bad:
            if col is not None:
                cause = f"column '{col}' empty or <= 0"
                fix = (f"fill '{col}' in the catalog (MINERVA's tot_cor_cen is empty on purpose "
                       "where the F444W flux or an aperture sum is not positive)")
            else:
                cause = "rebuilt from the Kron columns: " + ", ".join([
                    f"{why['kron_flux']} '{cfg.phot.kron_flux_col}' <= 0 or empty",
                    f"{why['aper_flux']} '{cfg.phot.aper_flux_col}' <= 0 or empty",
                    f"{why['kron_radius']} '{cfg.phot.kron_radius_col}' empty",
                ])
                fix = ("set phot.totcor_col to a catalog column with the aperture-to-total "
                       "(MINERVA: tot_cor_cen of a staged catalog)")
            logger.warning(
                "totcor_cat: %d of %d sources (%.1f%%) have no aperture-to-total (%s); "
                "their ap_flux_cat and ap_flux_est3 (the catalog f_<band>) stay unset. "
                "To fill them, %s, then redo only the photometry: mophongo run <config> phot",
                n_bad, len(source_cat), 100.0 * n_bad / len(source_cat), cause, fix,
            )
        if both:
            ratio = np.array([r / c for r, c in both])
            med = float(np.median(ratio))
            scatter = 1.4826 * float(np.median(np.abs(ratio - med)))
            logger.info(
                "totcor_cat: column '%s' used; rebuilt from the Kron columns it is "
                "%.4f of the column in the median (scatter %.4f, %d sources, %d "
                "differ by more than 5%%)",
                col, med, scatter, ratio.size, int(np.sum(np.abs(ratio - 1.0) > 0.05)),
            )
        return out, ee_hi_by_id

    def _add_aperture_photometry(
        self,
        cat: Table,
        templates: list[Template],  # post-conv templates (current band)
        fluxes: np.ndarray,  # best-fit per-template fluxes
        residual: np.ndarray,  # residual image (same grid as ref if you upsampled)
        psf: np.ndarray | PSFRegionMap | None,
        idx: int,  # current image index (>=1)
        throughput: float = np.nan,  # filter-mean EE fallback for ee_psf_lo
        weights: np.ndarray | None = None,  # inverse variance on the residual's grid
        image: np.ndarray | None = None,  # the fitted image the residual was taken from
    ) -> None:
        """
        Aperture photometry on (model + residual), with the classic-mophongo
        (IDL subphot) correction names.  With ``src_tmpl`` the unit-normalized
        high-resolution composite ``H`` and ``src_img`` the unit-normalized
        band-convolved composite ``H*K``:

            ap_hi = aper(src_tmpl, R_cat)  EE of the hi-res composite at the
                                           catalog aperture R_cat
            ap_lo = aper(src_img,  R)      EE of the band-convolved composite at
                                           the measured radius R
            cor = (ap_hi * ee_psf_hi)      flux measured in R at the band's PSF
                  / (ap_lo * ee_psf_lo)    -> flux in R_cat at the hi-res PSF: a
                                           joint PSF and aperture correction.
                                           ap_hi and ap_lo are fractions of
                                           templates that sum to one over a
                                           finite stamp; ee_psf_hi and ee_psf_lo
                                           are the fractions of a source's light
                                           those stamps hold, which makes the
                                           two encircled energies absolute
            totcor = 1/(ap_lo*ee_psf_lo)   aperture -> genuine total: ap_lo is
                                          the model-support EE and ee_psf_lo
                                          the recorded flux fraction of the
                                          finite PSF support itself, the same
                                          factor ``flux_<i>_total`` divides by

        (IDL's ``totcor`` is 1/ap_lo alone: reconstruct it from the written
        columns as ``totcor * ee_psf_lo`` for like-for-like comparisons.)

        Writes:
        ap_flux_{idx}        – raw aperture sum on model+residual
        ee_psf_lo_{idx}      – per-source box EE used (fallback: filter mean)
        stampcor_{idx}       – 1/ap_lo alone: aperture to the total of the
                               model's own finite support, NO EE factor.  Named
                               ``stampcor`` and not ``tot*`` deliberately: a
                               correction that stops at the edge of the support
                               is not a total (flux_estimator_comparison.tex,
                               Sec. "Naming").  This is the like-for-like
                               quantity against classic IDL's released
                               ``totcor``, which is misnamed by the same rule —
                               but only when the two runs share a PSF support.
        totcor_{idx}         – 1/(ap_lo * ee_psf_lo): ``totcor`` earns the name
                               because it ALWAYS includes the beyond-support
                               EE, like a catalog aperture-to-total
        cor_{idx}            – ap_hi(R_cat)*ee_psf_hi / (ap_lo(R)*ee_psf_lo):
                               corrects the measured aperture flux to the
                               catalog aperture and the hi-res PSF, which is
                               the flux ``totcor_cat`` applies to.  Both
                               encircled energies are absolute.  The classic
                               ``psfcor`` (the name of this column before) had
                               both sums at one radius and both relative to
                               their stamps: equal to this wherever R = R_cat
                               and the two stamps hold the same fraction.
                               ``phot.aperture_neighbor_scaling`` multiplies
                               ap_hi by :meth:`_neighbor_area_scaling`
        ee_psf_hi            – fraction of a point source's light the hi-res
                               PSF stamp holds (band-independent)
        ap_flux_corr_{idx}   – ap_flux * totcor: total flux
        totcor_cat           – catalog-side aperture-to-total (band-independent):
                               the catalog column ``phot.totcor_col``, or
                               rebuilt as (f_kron/f_aper) / EE_H(k*R_kron) from
                               the three Kron column knobs (the flux-estimator
                               report's ``tcorH``, renamed), EE_H absolute
        ap_flux_cat_{idx}    – ap_flux * cor * totcor_cat: total flux on the
                               detection catalog's Kron convention
        aper_{idx}           – diameter actually measured in, arcsec, per source
        aper_ee_{idx}        – the encircled-energy aperture, arcsec
        ap_flux_ee_{idx}     – raw sum in the encircled-energy aperture
        ap_flux_catap_{idx}  – raw sum in the catalog aperture
        ap_res_{idx}         – sum_Omega(res): the residual over disk(R) with
                               other sources' segment pixels zeroed
        ap_flux_est3_{idx}   – Estimator 3 (Eq. 12 of the flux-estimator
                               report): ap_model * cor * totcor_cat + ap_res.
                               The correction scales the model term only, and
                               the residual is added unscaled; that is what
                               separates it from ap_flux_cat_{idx}, which
                               scales the residual along with the model
        ap_err_{idx}         – 1-sigma error on ap_flux_{idx}
        ap_err_corr_{idx}    – ap_err * totcor: error on ap_flux_corr_{idx}
        ap_err_cat_{idx}     – ap_err * cor * totcor_cat: error on
                               ap_flux_cat_{idx}
        ap_err_est3_{idx}    – error on ap_flux_est3_{idx}
        ap_flux_obs_{idx}    – raw sum on the fitted image itself (background
                               subtracted, no model): same aperture and
                               position as ap_flux_{idx}, nothing subtracted,
                               no correction. ap_flux_obs - ap_flux is the
                               light of the neighbours' models in the
                               aperture. Written only when ``image`` is given
        ap_err_obs_{idx}     – its pixel-noise error, sqrt(V_disk)

        **Errors.** Written only when ``weights`` (the band's inverse variance,
        on the residual's grid) is given. With ``m`` the fraction of a pixel
        the aperture covers, ``V`` the sum of ``m^2/w`` over a region, ``t``
        the aperture sum of the source's own template over it, ``err`` the
        solver error and ``err_pred`` the covariance-free one
        (:func:`_aperture_variances`):

            ap_err^2      = V_disk + t_disk^2 * (err^2 - err_pred^2)
                            + (t_disk^2 - t_disk_w^2) * err_pred^2
            ap_err_est3^2 = (ap_model/flux * cor * totcor_cat * err)^2
                            + V_Omega - (t_Omega_w * err_pred)^2

        The first is the pixel noise in the aperture plus the amplitude
        uncertainty that blending adds; for an isolated source it is the pixel
        noise alone. The second adds the error of the corrected model term to
        that of the unscaled residual sum. The corrections are treated as
        noiseless. A pixel without weight holds no data, so the residual is
        zeroed there: the source's own model stands in for it in the raw sums,
        and the residual sums skip it. It adds no pixel variance, the ``_w``
        sums of ``t`` run over the pixels with weight only, and the last term
        of ``ap_err^2`` (0 for a covered disk) is the error of the model on
        the missing pixels. A source whose aperture holds no valid pixel gets
        no error. The
        variances are sums over independent pixels of the same inverse
        variance the fit used, so they share its calibration: correlated noise
        enters only through the scale ``get_bg_and_ivar`` measured on block
        sums. On an upsampled grid the replicated subpixels of an edge pixel
        are counted as independent, which overstates ``V`` by a few percent.

        **Which radius is used.** Per source, the larger of the catalog
        aperture and the encircled-energy aperture. The two failure modes it
        avoids sit at opposite ends of the catalog:

        * A bright, extended source has a large catalog aperture. Measuring the
          band in that same aperture makes ``cor`` a pure PSF correction over a
          *shared* radius, with no aperture-size mismatch left to model.
        * A faint source sits on the catalog's aperture floor (72.4% of the
          MINERVA SUPER catalog is on 0.2"), which at MIRI resolution is far
          inside the PSF core. The encircled-energy aperture is the floor that
          catches it, near maximum SNR rather than near zero. ``cor`` then also
          carries the step from that aperture down to the catalog one, because
          its hi-res sum stays at the catalog aperture: ``totcor_cat`` corrects
          the flux inside the catalog aperture and nothing else.

        Both raw sums are written whatever the rule picks, so the choice is
        auditable and either can be recovered without a rerun.
        """
        cfg = self.config
        if image is not None and image.shape != residual.shape:
            raise ValueError(f"image shape {image.shape} differs from the residual's {residual.shape}")
        id_to_row = {int(i): k for k, i in enumerate(cat["id"])}
        # pre-convolution composites for ap_hi, by id (reference grid, same
        # pixel scale as the fit grid on the upsample path)
        hi_by_id = {}
        if getattr(self, "tmpls", None) is not None:
            hi_by_id = {int(t.id): t for t in self.tmpls.templates}

        # ensure columns exist
        for name in _aperture_column_names(idx):
            if name not in cat.colnames:
                cat[name] = cfg.bad_value
        totcor_cat, ee_psf_hi = self._totcor_cat(cat)

        # radii. r_ee is the band's encircled-energy (or configured) aperture
        # and is constant across the band; r_cat is per source, and defaults to
        # r_ee where the catalog supplies no aperture, which makes the max
        # below a no-op rather than a special case.
        r_ee_pix = self._resolve_image_ap_radius_pix(idx, cfg)
        if psf is None and cfg.phot.aperture_diam is None:
            n = len({int(t.id_parent if getattr(t, "parent_id", None) is not None else t.id)
                     for t in templates})
            logger.warning(
                "image %d: no PSF for this band, so the aperture of %d of %d sources (%.1f%%) is a "
                "circle of radius %.1f fit pixels, or the catalog aperture where that is larger, and "
                "not the one of aperture_ee=%s. To fix, load or build the PSF maps and redo only "
                "the photometry: mophongo run <config> psfs phot",
                idx, n, len(cat), 100.0 * n / max(len(cat), 1), r_ee_pix, cfg.phot.aperture_ee,
            )
        # On the downsample path the fit grid is the band's own, k times coarser than
        # the reference grid of the segmap, the hi-res templates and r_cat.
        k = self.fit_bin_factors[-1] if cfg.multi_resolution_method == "downsample" else 1
        segmap = self.segmap
        if k > 1 and segmap is not None:
            segmap = segmap[k // 2 :: k, k // 2 :: k]
        r_cat_by_id = self._resolve_catalog_ap_radius_pix(cat, cfg, r_default=r_ee_pix * k)
        pscale_img = self._pixel_scale_arcsec(
            self.wcs[idx] if self.wcs is not None else None
        ) or np.nan
        cat_maps = self._catalog_aperture_maps() if cfg.phot.aperture_neighbor_scaling else None
        scalings: list[float] = []
        cols = {name: cat[name] for name in _aperture_column_names(idx)}
        # residual+model patch measurement (raw)
        for tmpl, fl in zip(templates, fluxes):
            pid = tmpl.id_parent if getattr(tmpl, "parent_id", None) is not None else tmpl.id
            row = id_to_row.get(int(pid))
            if row is None:
                continue

            # Aperture at the *fitted* position: the astrometric passes moved
            # both the source and its resampled template off the catalog
            # position (median ~1.3 fit-pix), and an off-centre aperture
            # loses EE. subphot does the same for its raw flux (xaper = xc-p).
            sx, sy = (float(v) for v in getattr(tmpl, "shifted", (0.0, 0.0))[:2])
            x0 = tmpl.input_position_cutout[0] - tmpl.slices_cutout[1].start + sx
            y0 = tmpl.input_position_cutout[1] - tmpl.slices_cutout[0].start + sy

            r_cat_ref = r_cat_by_id.get(int(pid))  # reference pixels
            if not (r_cat_ref is not None and np.isfinite(r_cat_ref) and r_cat_ref > 0):
                r_cat_ref = r_ee_pix * k
            r_cat_pix = r_cat_ref / k  # fit pixels
            # The rule: the larger of the two. Below the catalog's aperture
            # floor the EE aperture takes over; above it the band is measured
            # in the catalog's own aperture, which is what leaves cor as a
            # pure PSF correction at a shared radius.
            r_img_pix = max(float(r_cat_pix), float(r_ee_pix))

            # --- raw aperture flux on (model + residual) in the *current image* ---
            # A stamp is much larger than the aperture: everything below reads
            # the pixels in the aperture's box only.
            res_stamp = residual[tmpl.slices_original]
            tmpl_stamp = tmpl.data[tmpl.slices_cutout]
            wht_stamp = None if weights is None else weights[tmpl.slices_original]

            def _under(r_pix: float) -> tuple:
                """Raw sum, box, covered fractions, inverse variance, valid pixels, residual."""
                box, frac = _aperture_weights(x0, y0, r_pix, res_stamp.shape)
                res_px, w_px, valid = res_stamp[box], None, None
                if wht_stamp is not None:
                    # A pixel without weight holds no data (load_data sets it to
                    # 0), so the residual there is minus the model. Zero it: the
                    # model then stands in for the missing pixel in the raw sums,
                    # and the residual sums (ap_res, est3) skip it.
                    w_px = np.asarray(wht_stamp[box], dtype=float)
                    valid = np.isfinite(w_px) & (w_px > 0)
                    res_px = np.where(valid, res_px, 0.0)
                raw = _weighted_sum(res_px + fl * tmpl_stamp[box], frac)
                return raw, box, frac, w_px, valid, res_px

            ap_ee, *under = _under(r_ee_pix)
            ap_catap = ap_ee
            if r_cat_pix != r_ee_pix:
                ap_catap, *under_cat = _under(r_cat_pix)
                if r_img_pix == r_cat_pix:
                    under = under_cat
            ap_raw = ap_catap if r_img_pix == r_cat_pix else ap_ee
            box, frac, w_px, valid, res_px = under  # of the measured aperture

            # Omega = disk(R) with *other* sources' segment pixels zeroed, the
            # region Estimator 3 sums the residual over. Neighbours are already
            # subtracted in the model, but their residuals are not this source's
            # to claim, and inside a shared aperture they would be.
            other_px = None  # other sources' segment pixels in the box, if any
            if segmap is not None:
                seg_stamp = segmap[tmpl.slices_original]
                if seg_stamp.shape == res_stamp.shape:
                    seg_px = seg_stamp[box]
                    mine = (seg_px == int(tmpl.id)) | (seg_px == int(pid))
                    other = (seg_px != 0) & ~mine
                    if other.any():
                        other_px = other

            # ap_lo (times the post-conv total): the post-conv total rather
            # than 1.0 accounts for any flux lost at the template boundary
            # during convolution.
            num = float(tmpl.data.sum())
            # same fitted-position convention as ap_raw: the template was
            # resampled onto the shifted source, so the aperture follows it
            den = self._aperture_sum_on_template(tmpl, r_img_pix, offset=(sx, sy))

            ap_model = fl * den  # aperture flux on model only (for info)

            inv_ap_b = num / den if (np.isfinite(num) and np.isfinite(den) and den > 0) else 1.0
            # per-source box EE of the finite PSF support (filter-mean fallback)
            ee = float(getattr(tmpl, "ee_psf_lo", np.nan))
            if not (np.isfinite(ee) and ee > 0.0):
                ee = float(throughput)
            if not (np.isfinite(ee) and ee > 0.0):
                ee = 1.0
            totcor = inv_ap_b / ee
            ap_corr = ap_raw * totcor

            # cor = ap_hi/ap_lo: aperture sum of the unit-normalized pre-conv
            # composite inside the catalog aperture over that of the convolved
            # one inside the measured aperture, on the reference grid
            # (identical grids on the upsample path). The two radii differ only
            # where the encircled-energy aperture won; the hi-res sum must stay
            # at the catalog aperture there, since that is the flux totcor_cat
            # corrects. Taking it at the measured radius counts the hi-res
            # light between the two radii twice.
            #
            # Both templates sum to one over a finite stamp, so the two sums
            # are stamp-relative fractions. The stamps do not hold the same
            # share of a source's light (the hi-res one more than the band's),
            # and the fitted flux is the flux inside the band's stamp: each
            # fraction is multiplied by its stamp's own encircled energy, which
            # makes the ratio a ratio of absolute encircled energies and the
            # corrected flux a share of the source's total.
            cor = np.nan
            t_hi = hi_by_id.get(int(tmpl.id))
            if t_hi is not None:
                num_hi = float(t_hi.data.sum())
                ap_f = self._aperture_sum_on_template(t_hi, r_cat_ref)
                if cat_maps is not None:
                    scalings.append(self._neighbor_area_scaling(
                        t_hi.input_position_original, r_cat_ref, (int(tmpl.id), int(pid)), *cat_maps
                    ))
                    ap_f *= scalings[-1]
                if np.isfinite(ap_f) and ap_f > 0 and num_hi > 0 and den > 0 and num > 0:
                    ee_hi = float(ee_psf_hi.get(int(pid), 1.0))
                    cor = (ap_f / num_hi * ee_hi) / (den / num * ee)

            cols[f"ap_model_{idx}"][row] = ap_model
            cols[f"ap_flux_{idx}"][row] = ap_raw
            cols[f"ap_flux_ee_{idx}"][row] = ap_ee
            cols[f"ap_flux_catap_{idx}"][row] = ap_catap
            cols[f"aper_{idx}"][row] = 2.0 * r_img_pix * pscale_img
            cols[f"aper_ee_{idx}"][row] = 2.0 * r_ee_pix * pscale_img
            cols[f"ee_psf_lo_{idx}"][row] = ee
            cols[f"stampcor_{idx}"][row] = inv_ap_b
            cols[f"totcor_{idx}"][row] = totcor
            cols[f"cor_{idx}"][row] = cor
            cols[f"ap_flux_corr_{idx}"][row] = ap_corr
            tcc = totcor_cat.get(int(pid), np.nan)
            if np.isfinite(cor) and np.isfinite(tcc):
                cols[f"ap_flux_cat_{idx}"][row] = ap_raw * cor * tcc

            # Estimator 3 (flux_estimator_comparison.pdf, Eq. 12):
            #   aper(model - model_nn, R) * cor * totcor_cat + sum_Omega(res)
            # The correction multiplies the *model* term only; the residual is
            # added unscaled. `ap_flux_cat_{idx}` above scales `ap_raw`, which
            # already contains the residual, so the two are different
            # estimators and not two spellings of one.
            ap_res = _weighted_sum(
                res_px if other_px is None else np.where(other_px, 0.0, res_px), frac)
            cols[f"ap_res_{idx}"][row] = ap_res
            if image is not None:
                # the raw aperture flux: the image as fitted, no model removed
                cols[f"ap_flux_obs_{idx}"][row] = _weighted_sum(
                    np.asarray(image[tmpl.slices_original][box], dtype=float), frac
                )
            if np.isfinite(cor) and np.isfinite(tcc):
                cols[f"ap_flux_est3_{idx}"][row] = ap_model * cor * tcc + ap_res

            # --- errors: see the docstring and _aperture_variances ---
            if weights is not None:
                # One set of weights for the four sums, all at the measured
                # radius. A pixel the aperture covers by a fraction m enters
                # the flux sum as m * value, so it enters the variance as
                # m**2 / w: summing m / w instead overstates the noise of
                # every edge pixel.
                v_disk = v_omega = t_disk = t_disk_valid = t_omega = np.nan
                if frac.size:
                    var_px = np.zeros(w_px.shape)
                    var_px[valid] = 1.0 / w_px[valid]
                    v_px = frac**2 * var_px
                    t_px = frac * tmpl_stamp[box]
                    # the residual sums skip pixels without weight (_under),
                    # so the template share the fit took out of them
                    # is summed over the pixels with weight only
                    t_valid_px = np.where(valid, t_px, 0.0)
                    v_disk = v_omega = float(v_px.sum())
                    t_disk = float(t_px.sum())
                    t_disk_valid = t_omega = float(t_valid_px.sum())
                    if other_px is not None:
                        keep = ~other_px
                        v_omega = float(v_px[keep].sum())
                        t_omega = float(t_valid_px[keep].sum())
                err_fit = float(getattr(tmpl, "err", np.nan))
                var_ap, var_res = _aperture_variances(
                    v_disk, v_omega, t_disk, t_omega,
                    err_fit, float(getattr(tmpl, "err_pred", np.nan)),
                    t_disk_valid=t_disk_valid,
                )
                if image is not None and np.isfinite(v_disk):
                    cols[f"ap_err_obs_{idx}"][row] = float(np.sqrt(v_disk))
                if np.isfinite(var_ap):
                    ap_err = float(np.sqrt(var_ap))
                    cols[f"ap_err_{idx}"][row] = ap_err
                    cols[f"ap_err_corr_{idx}"][row] = ap_err * totcor
                    if np.isfinite(cor) and np.isfinite(tcc):
                        corr = abs(cor * tcc)
                        cols[f"ap_err_cat_{idx}"][row] = ap_err * corr
                        cols[f"ap_err_est3_{idx}"][row] = float(
                            np.sqrt((den * corr * err_fit) ** 2 + var_res)
                        )
        if scalings:
            s = np.asarray(scalings)
            logger.info(
                "aperture_neighbor_scaling: cor_%d of %d of %d templates raised for the area under "
                "other segments (largest factor %.3f); %d with no other area left get none",
                idx, int((s > 1).sum()), s.size, float(np.nanmax(s, initial=1.0)), int(np.isnan(s).sum()),
            )

    def _star_rows(self, config: _FitConfig) -> np.ndarray:
        """Mask of the catalog rows whose ``config.star_column`` holds one of ``config.star_values``.

        Raises:
            ValueError: ``fit_stars_as_points`` is on and the catalog has no such column.
        """
        catalog = self.catalog
        if catalog is None or config.star_column not in catalog.colnames:
            if config.fit_stars_as_points:
                raise ValueError(
                    f"fit_stars_as_points needs the catalog column {config.star_column!r} "
                    "(fit.star_column), which the catalog does not have"
                )
            return np.zeros(0 if catalog is None else len(catalog), dtype=bool)
        flag = np.ma.asarray(catalog[config.star_column])
        return np.isin(flag.data, list(config.star_values)) & ~np.ma.getmaskarray(flag)

    def _marked_rows(self, column: str) -> np.ndarray | None:
        """Mask of the catalog rows set in a yes/no column (a masked value is no); None without the column."""
        if self.catalog is None or column not in self.catalog.colnames:
            return None
        return np.asarray(np.ma.filled(np.ma.asarray(self.catalog[column]), False), bool)

    def _point_sources(self, config: _FitConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ids and x, y (detection grid) of the rows that are fitted with the PSF of the detection band.

        These are the stars (:meth:`_star_rows`) with ``config.fit_stars_as_points``, and
        always the rows whose catalog column ``point_source`` is set. A row whose position is
        not on the detection image keeps the template it has.
        """
        catalog = self.catalog
        rows = self._star_rows(config) if config.fit_stars_as_points else np.zeros(len(catalog or ()), bool)
        marked = self._marked_rows("point_source")
        if marked is not None:
            rows = rows | marked
        if not rows.any():
            return np.zeros(0, int), np.zeros(0), np.zeros(0)
        names = config.star_position_columns
        if names is None:
            names = ["x_point", "y_point"] if "x_point" in catalog.colnames else ["x", "y"]
        missing = [c for c in names if c not in catalog.colnames]
        if missing:
            raise ValueError(f"position columns of point sources not in the catalog: {missing}")
        at = catalog[rows]
        x, y, x0, y0 = (np.ma.filled(np.ma.asarray(at[c], float), np.nan) for c in (*names, "x", "y"))
        given = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(given, x, x0), np.where(given, y, y0)
        ny, nx = self.images[0].shape
        inside = (x > -0.5) & (x < nx - 0.5) & (y > -0.5) & (y < ny - 0.5)
        if not inside.all():
            logger.warning("%d point sources are not on the detection image and keep the template they have",
                           int((~inside).sum()))
        return np.asarray(at["id"], int)[inside], x[inside], y[inside]

    def _point_source_psfs(self, x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        """PSF of the detection band at each position: ``psfs[0]``, of its region where it is a map."""
        psf = self.psfs[0] if self.psfs is not None and len(self.psfs) else None
        if psf is None:
            psf = getattr(self, "prm_hi", None)
        if psf is None:
            raise ValueError("point sources need the PSF of the detection band (psfs[0])")
        if not isinstance(psf, PSFRegionMap):
            return [np.asarray(psf)] * len(x)
        if len(psf.psfs) == 1:
            return [np.asarray(psf.psfs[0])] * len(x)
        if self.wcs is None or self.wcs[0] is None:
            raise ValueError("a PSF map with several regions needs the WCS of the detection image for point sources")
        ra, dec = self.wcs[0].all_pix2world(x, y, 0)
        return [np.asarray(psf.get_psf(float(r), float(d))) for r, d in zip(ra, dec)]

    def _set_point_sources(self, cat: Table, config: _FitConfig) -> None:
        """Give the point sources their PSF template and mark their rows in ``cat["point_source"]``."""
        ids, x, y = self._point_sources(config)
        if not len(ids):
            if config.fit_stars_as_points:
                logger.info("no source is fitted as a point source: %s has none of %s",
                            config.star_column, list(config.star_values))
            return
        self.tmpls.set_point_sources(
            ids, list(zip(x, y)), self._point_source_psfs(x, y),
            original_shape=self.images[0].shape, wcs=self.wcs[0] if self.wcs is not None else None,
        )
        cat["point_source"] = np.isin(np.asarray(cat["id"], int), ids)
        logger.info("%d sources are fitted as point sources (column point_source of the fit table)", len(ids))

    def _fit_catalog(self, config: _FitConfig) -> Table:
        """Output-catalog skeleton :meth:`run` fits into: id/x/y + provenance."""
        catalog = self.catalog
        if catalog is None:
            # use astropy to make catalog from image[0] + segmap
            logger.error("no catalog provided; generating one from the segmap")
            raise NotImplementedError("Catalog generation not implemented yet")
        cat = catalog.copy()
        keep_cols = ["id", "x", "y"]
        keep_cols.extend(
            col
            for col in ("is_deblended", "deblend_parent_label", "deblend_nchildren")
            if col in catalog.colnames
        )
        sat_cols = [c for c in catalog.colnames if c.startswith("FLAG_SATURATED_")]
        keep_cols.extend(sat_cols)
        cat = cat[keep_cols]
        # a number is a fixed diameter (_resolve_catalog_ap_radius_pix); only a name is a column
        if isinstance(config.phot.aperture_catalog, str):
            cat[config.phot.aperture_catalog] = catalog[config.phot.aperture_catalog]
        return cat

    def _template_snr(self, cat: Table, rows: int = 1024) -> np.ndarray:
        """Isophotal S/N of each catalog source on the template image.

        The template image summed over the source's segment, over
        ``sqrt(sum(1 / ivar))`` with the detection inverse variance
        (``weights[0]``). Pixels without weight add neither flux nor variance;
        a source whose segment has no such pixel (or no segment) gets NaN.
        Accumulated row block by row block, inside the trial box if there is
        one, so no mosaic-sized temporary is made.

        Raises:
            ValueError: There is no detection inverse variance.
        """
        ivar = self.weights[0] if self.weights is not None and len(self.weights) else None
        if ivar is None:
            raise ValueError(
                "template_min_snr needs the detection inverse variance (weights[0]): "
                "set wht_hi in the run config, or pass weights to Pipeline"
            )
        image, seg = self.images[0], self.segmap
        ids = np.asarray(cat["id"], dtype=np.int64)
        box = getattr(self, "trial_box_hi", None)
        y0, y1, x0, x1 = box if box is not None else (0, seg.shape[0], 0, seg.shape[1])
        nlab = int(ids.max()) + 1 if ids.size else 1
        flux = np.zeros(nlab)
        var = np.zeros(nlab)
        for r in range(y0, y1, rows):
            sl = (slice(r, min(r + rows, y1)), slice(x0, x1))
            s = np.asarray(seg[sl], dtype=np.int64).ravel()
            w = np.asarray(ivar[sl], dtype=np.float64).ravel()
            f = np.asarray(image[sl], dtype=np.float64).ravel()
            ok = (s > 0) & (s < nlab) & (w > 0) & np.isfinite(w) & np.isfinite(f)
            flux += np.bincount(s[ok], weights=f[ok], minlength=nlab)
            var += np.bincount(s[ok], weights=1.0 / w[ok], minlength=nlab)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.where(var[ids] > 0, flux[ids] / np.sqrt(var[ids]), np.nan)
        return snr

    def _prepare_hi_templates(self, cat: Table, config: _FitConfig) -> list[Template]:
        """Build the hi-res templates: extract (or adopt prebuilt), flag, extend.

        Factored out of :meth:`run` so :meth:`load_fit` can regenerate stamps
        through the identical code path.  Sets ``tmpls``,
        ``templates_extracted`` and ``templates_extended`` on the instance and
        returns the template list.
        """
        images = self.images
        segmap = self.segmap
        wcs = self.wcs
        catalog = self.catalog
        psfs = self.psfs if self.psfs is not None else [None] * len(images)

        if self.input_templates is None:
            # One selector over the four build schemes (see EXTEND_MODES):
            # 'wren'/'classic' build their composite inside extract_templates,
            # 'psf'/'psf_model' run as a post-pass below.
            extend_mode = self._resolve_extend_mode(config)
            self.extend_mode = extend_mode
            self.tmpls = Templates()
            scheme_kw = self._extend_scheme_kwargs(extend_mode, config)
            # every mode gets the detection weight, not just the schemes that
            # build with it: it is what says which segments the detection
            # image actually covers (see extract_templates)
            if self.weights is not None and len(self.weights):
                scheme_kw.setdefault("detection_weight", self.weights[0])
            positions = list(zip(cat["x"], cat["y"]))
            ids = [int(i) for i in cat["id"]]
            min_snr = float(config.template_min_snr)
            if min_snr > 0:
                snr = self._template_snr(cat)
                cat["snr_tmpl"] = snr
                keep = snr >= min_snr  # NaN (no segment pixel with weight) is dropped
                logger.info(
                    "template S/N >= %g: fitting %d of %d sources (%d below)",
                    min_snr, int(keep.sum()), len(keep), int((~keep).sum()),
                )
                positions = [p for p, k in zip(positions, keep) if k]
                ids = [i for i, k in zip(ids, keep) if k]
            self.tmpls.extract_templates(
                images[0],
                segmap,
                positions,
                wcs=wcs[0] if wcs is not None else None,
                dilate_segmap=config.template_dilate_segmap,
                ids=ids,
                **scheme_kw,
            )
            if "is_deblended" in cat.colnames:
                is_deblended_by_id = {
                    int(row["id"]): bool(row["is_deblended"])
                    for row in cat
                }
                parent_by_id = {
                    int(row["id"]): int(row["deblend_parent_label"])
                    for row in cat
                } if "deblend_parent_label" in cat.colnames else {}
                nchildren_by_id = {
                    int(row["id"]): int(row["deblend_nchildren"])
                    for row in cat
                } if "deblend_nchildren" in cat.colnames else {}
                for tmpl in self.tmpls.templates:
                    tmpl_id = int(tmpl.id)
                    tmpl.is_deblended = is_deblended_by_id.get(tmpl_id, False)
                    tmpl.deblend_parent_label = parent_by_id.get(tmpl_id)
                    tmpl.deblend_nchildren = nchildren_by_id.get(tmpl_id, 1)
            # FLAG_SATURATED_* (any filter): isolate these templates into
            # their own scenes in :func:`mophongo.scene.generate_scenes`.
            # The flag value is the star's group id (lowest flagged segment
            # id): rows sharing a value are one star and are fit together in
            # one scene. Legacy 0/1 columns degrade to one scene per template.
            sat_cols = [c for c in cat.colnames if c.startswith("FLAG_SATURATED_")]
            if sat_cols:
                sat_by_id: dict[int, int] = {}
                for row in cat:
                    group = max(int(row[c]) for c in sat_cols)
                    if group:
                        sat_by_id[int(row["id"])] = group
                for tmpl in self.tmpls.templates:
                    group = sat_by_id.get(int(tmpl.id), 0)
                    tmpl.is_saturated = group != 0
                    tmpl.sat_group = group
            # Build-stage snapshots for the diagnostics. A snapshot is a full
            # second copy of every stamp -- 6 GB on a MINERVA field -- so take
            # one only where the two stages actually differ. The post-extraction
            # pass is the only thing that rewrites template pixels here, and it
            # runs for two of the five modes; for the rest (including the
            # default 'psf_wings', which builds its composite inside
            # extract_templates) both names alias `tmpls`, which is what they
            # held pixel-for-pixel anyway. Aliased snapshots are read-only by
            # contract: nothing downstream writes into them.
            self.templates_extracted = (
                deepcopy(self.tmpls)
                if extend_mode in ("psf_convolution", "psf_model")
                else self.tmpls
            )
            # Template extension is a shape operation. The extension code
            # normalizes finite PSF stamps to unit-sum shapes and keeps
            # native finite-support sums only as throughput metadata.
            self._apply_extension_pass(self.tmpls, extend_mode, config)
            self.templates_extended = self.tmpls
        else:
            if isinstance(self.input_templates, Templates):
                self.tmpls = deepcopy(self.input_templates)
            else:
                self.tmpls = Templates()
                self.tmpls._templates = [deepcopy(t) for t in self.input_templates]
            if not getattr(self.tmpls, "original_shape", None):
                self.tmpls.original_shape = images[0].shape
            if not getattr(self.tmpls, "wcs", None):
                self.tmpls.wcs = wcs[0] if wcs is not None else None
            # no extraction and no extension pass ran, so both stages are the
            # prebuilt templates themselves (see the snapshot note above)
            self.templates_extracted = self.tmpls
            self.templates_extended = self.tmpls
        self._set_point_sources(cat, config)
        templates = self.tmpls.templates
        for t in templates:
            assert np.all(np.isfinite(t.data)), "Templates contain NaN values"

        if catalog is not None and config.star_column in catalog.colnames:
            star_ids = set(np.asarray(catalog["id"], int)[self._star_rows(config)].tolist())
            for t in templates:
                if int(t.id) in star_ids:
                    t.is_star = True
            # is_star only reaches the astrometry when the run asks for it:
            # unsaturated stars are the best anchors there is (FitConfig
            # .astrom_exclude_stars, default False).
            logger.info(
                "Marked %d templates as stars (%s from astrometry)",
                sum(t.is_star for t in templates),
                "excluded" if config.astrom_exclude_stars else "kept as anchors",
            )

        ndropped = len(cat) - len(templates)
        # @@@ this is because of reliance of x,y in catalog -> use segmap + weight?
        source = "prebuilt" if self.input_templates is not None else "extracted"
        logger.info("%d %s templates, dropped %d", len(templates), source, ndropped)
        logger.info("Pipeline (templates) memory: %.1f GB", memory())
        return templates

    def _subtract_group_sky(
        self, ifilt: int, templates: list[Template], labels: np.ndarray,
        scenes: list[Scene], weight: np.ndarray, normal: tuple,
    ) -> None:
        """Fit one sky level per scene and subtract it from the band's image and normal equations."""
        from .group_sky import fit_group_sky

        # blocks of 8 native pixels, as get_bg_and_ivar uses by default
        upsampled = self.config.multi_resolution_method == "upsample"
        k = self.fit_bin_factors[-1] if upsampled else 1
        sky, db = fit_group_sky(templates, labels, self.images[ifilt], weight, normal, 8 * k)
        if k == 1:
            self.images[ifilt] = self.images[ifilt].copy()  # may be the caller's array
        sky.subtract_from(self.images[ifilt])
        # per native pixel, with the constant that load_data took off before
        level, err = sky.level * k**2 + getattr(self, "sky_start", 0.0), sky.err * k**2
        logger.info(
            "[Scenes] sky fitted with the fluxes, one level per scene (%d): median %.4g, "
            "range %.4g to %.4g, median error %.2g per native pixel; %.0f%% of the sky "
            "blocks left out (light without a template)",
            level.size, np.median(level), level.min(), level.max(), np.nanmedian(err),
            100.0 * sky.left_out,
        )
        for s in scenes:
            i = int(np.searchsorted(sky.ids, s.id))
            s.b = s.b - db[labels == s.id]
            s.sky, s.sky_err = float(level[i]), float(err[i])
        self.group_sky = sky

    def _bin_factor(self, ifilt: int, config: _FitConfig) -> int:
        """Reference pixels per native pixel of band ``ifilt``, on a side.

        The upsample path puts the band on the reference grid once and rebinds
        its WCS, so later calls (a second :meth:`run`, a scene refit) cannot
        read the factor from the WCS; it is remembered instead. The templates
        still need the projection onto the native pixels then.

        Raises:
            ValueError: "downsample" is asked for a band that is no longer on
                its native grid.
        """
        if ifilt in self._upsampled:
            if config.multi_resolution_method != "upsample":
                raise ValueError(
                    f"band {ifilt} is already on the reference grid, so "
                    f"multi_resolution_method={config.multi_resolution_method!r} "
                    "needs a fresh Pipeline"
                )
            return self._upsampled[ifilt]
        return int(bin_factor_from_wcs(self.wcs[0], self.wcs[ifilt])) if self.wcs is not None else 1

    def _convolved_templates(
        self, ifilt: int, config: _FitConfig
    ) -> tuple[list[Template], np.ndarray | None]:
        """Convolve/project the hi templates onto band ``ifilt``'s fitting grid.

        Factored out of :meth:`run` for reuse by :meth:`load_fit`.  Appends
        the band's bin factor to ``fit_bin_factors`` and, on the upsample
        path, replaces ``images[ifilt]``/``wcs[ifilt]`` with their
        reference-grid versions, exactly as :meth:`run` always did.  Returns
        the convolved templates and the (possibly upsampled) weight image.
        """
        with self._phase("convolve templates"):
            images = self.images
            weights = self.weights
            wcs = self.wcs
            kernels = self.kernels if self.kernels is not None else [None] * len(images)

            weights_i = weights[ifilt] if weights is not None else None
            kernel = kernels[ifilt]
            if isinstance(kernel, PSFRegionMap):
                logger.info("using kernel lookup table %s", kernel.name)

            k = self._bin_factor(ifilt, config)
            self.fit_bin_factors.append(k)
            native = ifilt not in self._upsampled

            # Native lo-band pixel scale, recorded before the upsample path
            # rebinds wcs[ifilt] to the reference WCS: PSFSZ/RCIRC of PSF stamps
            # that do not record their own scale use it (_record_psf_ee).
            if not hasattr(self, "native_pscales"):
                self.native_pscales: dict[int, float | None] = {}
            if native:
                self.native_pscales[ifilt] = self._pixel_scale_arcsec(
                    wcs[ifilt] if wcs is not None else None
                )

            if k > 1 and native:
                if config.multi_resolution_method == "upsample":
                    logger.info("upsampling %s by factor %d", self._band_label(ifilt), k)
                    images[ifilt], weights_i = _upsample_boxed(
                        images[ifilt],
                        weights_i,
                        k,
                        self.trial_box_lo,
                    )
                    wcs[ifilt] = wcs[0]
                    # Keep the instance's own weight on the same grid as its own
                    # image. The upsampled weight used to live only in this local,
                    # so afterwards images[ifilt] was on the reference grid while
                    # weights[ifilt] was still native -- and `wcs[ifilt] = wcs[0]`
                    # above erased the evidence, because the next call upsampled
                    # neither. A second pass over the same band
                    # (`_solve_frozen_scene`, or any refit) then indexed a native
                    # weight map with reference-grid slices. Numpy clips
                    # out-of-range slices rather than raising, so that read
                    # silently returned the wrong region: templates in genuinely
                    # covered sky were pruned as uncovered, and the scene residual
                    # was masked over valid pixels.
                    if weights is not None:
                        weights[ifilt] = weights_i
                    self._upsampled[ifilt] = k
                else:
                    logger.info("downsampling templates and kernels by factor %d", k)
                    tmpls_lo = Templates()
                    tmpls_lo.original_shape = images[ifilt].shape
                    tmpls_lo.wcs = wcs[ifilt]
                    tmpls_lo._templates = [
                        t.downsample(k, wcs_lo=wcs[ifilt]) for t in self.tmpls._templates
                    ]

                    if isinstance(kernel, PSFRegionMap):
                        # a copy: the map is the caller's, and is read again by later calls
                        kernel = copy(kernel)
                        kernel.psfs = np.array([downsample_psf(psf, k) for psf in kernel.psfs])
                    else:
                        kernel = downsample_psf(kernel, k)

            if k == 1 or config.multi_resolution_method == "upsample":
                # Shallow container, not a deepcopy: `prune_outside_weight` only
                # drops list entries (and records `wnorm`), and `convolve_templates`
                # with inplace=False copies each stamp as it goes, so nothing here
                # writes into the hi-res pixels. A deepcopy would hold a second
                # full set of stamps -- 6 GB on a MINERVA field -- for the whole
                # convolution.
                tmpls_lo = Templates()
                tmpls_lo.original_shape = self.tmpls.original_shape
                tmpls_lo.segmap = self.tmpls.segmap
                tmpls_lo.wcs = getattr(self.tmpls, "wcs", None)
                tmpls_lo._templates = list(self.tmpls._templates)

            if weights_i is not None:
                # Slicing a too-small weight map with reference-grid slices is not
                # an error in numpy -- it clips and returns the wrong region -- so
                # the pairing has to be checked rather than trusted.
                if weights_i.shape != images[ifilt].shape:
                    raise RuntimeError(
                        f"band {ifilt}: weight map {weights_i.shape} is not on the "
                        f"same grid as the image {images[ifilt].shape}. Slicing it "
                        f"with fit-grid coordinates would silently read the wrong "
                        f"pixels: templates over covered sky would be pruned as "
                        f"uncovered and residuals masked over valid data."
                    )
                tmpls_lo.prune_outside_weight(weights_i)

            templates = tmpls_lo.convolve_templates(
                kernel, inplace=False, psf_lo=getattr(self, "prm_lo", None)
            )
            del tmpls_lo
            if k > 1 and config.multi_resolution_method == "upsample":
                dummy_image = np.zeros(images[ifilt].shape, dtype=np.byte)
                # project in place: a pre-projection stamp is dead the moment its
                # projection exists, and building a second list would hold both
                # full sets at once
                for i, t in enumerate(templates):
                    templates[i] = t.project_to_block_replicated_grid(
                        k, parent_image=dummy_image
                    )
                    del t
            self.templates = templates
            logger.info("Pipeline (convolved) memory: %.1f GB", memory())

            for t in templates:
                assert np.all(np.isfinite(t.data)), "Templates contain NaN values"
            return templates, weights_i

    def run(self, config: FitConfig | None = None) -> tuple[Table, list[np.ndarray]]:
        """Run photometry on the configured images.

        Returns
        -------
        Table
            Catalog containing flux measurements for each image.
        list of ndarray
            Residual images corresponding to each fitted image.
        """
        from . import utils
        import warnings

        # config-driven construction: load data + maps on first run()
        if getattr(self, "run_config", None) is not None:
            if self.images is None:
                self.load_data(kernels=False)
            self._star_rows(config or self.config)  # a missing column stops here, before the maps are built
            if self._fit_kernel is not None and self.kernels[-1] is self._fit_kernel:
                # load_data() or load_fit() came first and read the maps of the finished fit as
                # they are; a new fit reads them again below, with the checks
                self.prm_hi = self.prm_lo = self.prm_kern = self._fit_kernel = self.kernels[-1] = None
            if self.kernels[-1] is None:
                # a new fit: maps that a finished fit left here are checked, not taken as they are
                self._ensure_maps()
                self.psfs[0] = self.prm_hi  # template extension reads psfs[0]
                self.psfs[-1] = self.prm_lo
                self.kernels[-1] = self.prm_kern
            self._release_epsf()

        images = self.images
        segmap = self.segmap
        catalog = self.catalog
        psfs = self.psfs
        weights = self.weights
        kernels = self.kernels
        psf_throughputs = self.psf_throughputs
        if kernels is None:
            kernels = [None] * len(images)
        if psfs is None:
            psfs = [None] * len(images)
        wcs = self.wcs
        if config is None:
            config = self.config
        else:
            self.config = config

        # snapshot the fully-explicit config next to the outputs, so a
        # finished run reopens later with from_config(out_dir)
        if getattr(self, "run_config", None) is not None:
            self.save_config()

        logger.info("Pipeline (start) memory: %.1f GB", memory())
        logger.info("Pipeline config: %s", config)

        # No whole-array finiteness sweep here. The image branch of the old
        # check was inverted (it fired only when the image was None, and then
        # np.isfinite(None) raises), and the weight branch touched all 876 Mpx
        # of the detection ivar to re-check a guard load_data:1649-1664 has
        # already applied -- it zeroes non-finite pixels in image AND weight
        # so they carry no information. Templates are still asserted finite
        # after extraction (_prepare_hi_templates).

        with self._phase("catalog"):
            cat = self._fit_catalog(config)

        with self._phase("extract templates"):
            templates = self._prepare_hi_templates(cat, config)

        # The detection-band inverse variance is read only while templates are
        # built -- the build schemes grade real data against the PSF by SNR --
        # and nothing in the fit touches it again. It is as large as the
        # detection mosaic, so release it here, and record that it went: a
        # second run() on this instance must fail rather than quietly rebuild
        # the templates without their weights.
        if (
            getattr(self, "run_config", None) is not None
            and weights is not None
            and len(weights) > 0
            and weights[0] is not None
        ):
            weights[0] = None
            self._det_weight_released = True
            logger.info(
                "released the detection-band weight map; memory: %.1f GB", memory()
            )

        self.residuals: list[np.ndarray] = []
        self.all_templates: list[Template] = []
        self.all_scenes: list[Scene] = []
        self.astrom_field_tables: dict[int, Table] = {}
        self.fit_bin_factors: list[int] = []
        self.model_images = _ModelImages(self)
        for ifilt in range(1, len(images)):
            scenes = []
            templates, weights_i = self._convolved_templates(ifilt, config)
            # @@@ split scenes here
            if not getattr(config, "run_scene_solver", True):
                raise ValueError(
                    "run_scene_solver=False is no longer supported; the scene solver "
                    "is the only fitting path"
                )
            templates_scene = templates
            normal = None
            if config.fit_sky:
                from .scene_fitter import build_normal

                if weights_i is None:
                    weights_i = np.ones(images[ifilt].shape, dtype=np.float32)
                with self._phase("sky per scene"):
                    normal = build_normal(templates, images[ifilt], weights_i)[:2]
            with self._phase("generate scenes"):
              scenes, labels = generate_scenes(
                templates_scene,
                images[ifilt],
                weights_i,
                coupling_thresh=float(config.scene_coupling_thresh),
                max_size=config.scene_max_size,
                astrom_minimum_snr=float(config.astrom_minimum_snr),
                isolation_thresh=float(config.astrom_isolation_thresh),
                minimum_bright=int(config.scene_minimum_anchors),
                max_merge_radius=float(getattr(config, "scene_max_merge_radius", np.inf)),
                exclude_stars=bool(config.astrom_exclude_stars),
                normal=normal,
            )
            if config.fit_sky:
                with self._phase("sky per scene"):
                    self._subtract_group_sky(ifilt, templates, labels, scenes, weights_i, normal)
            # Assume each scene has .ra and .dec attributes (center coordinates)
            # Compute RA/Dec for each scene center using WCS
            if config.generate_scene_catalog:
                self.all_scenes.append(scenes)
                ras, decs = [], []
                for s in scenes:
                    xy_mean = np.mean([t.position_original for t in s.templates], axis=0)
                    if wcs is not None and wcs[0] is not None:
                        ra, dec = wcs[0].wcs_pix2world([xy_mean], 0)[0]
                    else:
                        ra, dec = np.nan, np.nan
                    ras.append(ra)
                    decs.append(dec)

                scene_table = Table(
                    {
                        "id": [s.id for s in scenes],
                        "n_templates": [len(s.templates) for s in scenes],
                        "is_bright": [s.is_bright.sum() for s in scenes],
                        "ra": ras,
                        "dec": decs,
                    }
                )
                scene_table.write(
                    f"scene_catalog_{ifilt}.ecsv", format="ascii.ecsv", overwrite=True
                )
                logger.info("wrote scene catalog scene_catalog_%d.ecsv", ifilt)
                import sys

                sys.exit()

            for s in scenes:
                # per-scene detail at DEBUG; generate_scenes logs the summary
                logger.debug(f"Scene {s.id}: {len(s.templates)} (bright: {s.is_bright.sum()})")

            niter_scene = max(config.fit_astrometry_niter, 1)
            shift_tol = float(getattr(config, "astrom_shift_tol", 0.02))
            # the tolerance is in fit-grid pixels, which on the upsample path
            # is the hi-res grid and not the grid of the band being fitted --
            # report the angle too, so the log is unambiguous
            ps_fit = self._pixel_scale_arcsec(self.wcs[0] if self.wcs is not None else None)
            tol_txt = f"{shift_tol:.3g} pix" + (
                f" = {shift_tol * ps_fit * 1000:.1f} mas" if ps_fit else ""
            )
            # Scenes are independent across passes, not only within one:
            # solve() reads the scene's own templates and read-only slices of
            # the shared image and weights, and writes only to itself and to
            # those templates. So the whole refinement of one scene -- its
            # passes, its convergence test, and the flux-only pass that closes
            # it out -- is a self-contained unit of work, and the loop runs
            # scene-by-scene rather than synchronising every scene at each
            # pass. The results are identical either way; what goes is the
            # barrier, which is what stops a scene from being handed to a
            # worker process (see docs/SCALING_FIXED_MEMORY.md).
            # That unit of work is `_refine_scene_astrometry`, shared with
            # `_solve_frozen_scene` so a refit is refined exactly as the run
            # refined it.
            logger.info(
                "[Scenes] solving %d scene(s), up to %d astrometric pass(es) "
                "each (tol %s)", len(scenes), niter_scene, tol_txt,
            )
            unconverged: list[Scene] = []
            for scn in scenes:
                scn.set_band(images[ifilt], weights_i, config=config)
                if self._refine_scene_astrometry(scn, config) is False:
                    unconverged.append(scn)

            niters = [s.astrom_niter for s in scenes]
            logger.info(
                "[Scenes] %d of %d scene(s) converged (< %s); passes run: "
                "median %d, max %d%s",
                sum(s.astrom_converged is True for s in scenes), len(scenes),
                tol_txt,
                int(np.median(niters)) if niters else 0, max(niters, default=0),
                "; fluxes re-solved on the final templates"
                if config.fit_astrometry_niter > 0 else "",
            )

            # Scenes still moving when the budget ran out were fitted at zero
            # shift (_refine_scene_astrometry). Worth knowing which.
            if unconverged:
                slow = sorted(unconverged, key=lambda s: -(s.astrom_step or 0.0))
                logger.warning(
                    "[Scenes] %d of %d scene(s) did not converge in %d passes "
                    "(tol %s), fitted at zero shift; worst: %s",
                    len(unconverged), len(scenes), niter_scene, tol_txt,
                    ", ".join(f"scene {s.id} ({s.astrom_step:.3f} pix)" for s in slow[:5]),
                )

            # Post-run field check (FitConfig.astrom_field_check): scenes whose
            # shift went wild are re-solved at the shift field of their trusted
            # neighbors. Needs the pre-shift pixels released just below.
            if (
                config.astrom_field_check
                and config.fit_astrometry_joint
                and config.fit_astrometry_niter > 0
            ):
                with self._phase("astrometric field check"):
                    self._astrom_field_check(scenes, config, ifilt)

            with self._phase("field flux solve"):
                self._solve_field_fluxes(ifilt, scenes, templates, weights_i, config)

            # Every shifted template holds its pre-shift pixels so that each
            # pass resamples the original instead of compounding the cubic
            # smoothing (Templates.apply_template_shifts). That is a second
            # full set of stamps -- 6 GB on a MINERVA field -- and the shifts
            # are settled here, with the residual about to allocate another
            # full-field array. Release them; apply_template_shifts refuses to
            # shift a released template rather than resample resampled data.
            released = sum(
                t.__dict__.pop("_data_unshifted", None) is not None for t in templates
            )
            if released:
                logger.info(
                    "released the pre-shift pixels of %d template(s); memory: %.1f GB",
                    released, memory(),
                )

            # build model in res first, then subtract from image. File-backed
            # when the run has an output path (see _allocate_residual);
            # np.zeros, not np.zeros_like, for the in-memory case: zeros_like
            # memsets every page, which on a trial run materialises the whole
            # reference grid.
            with self._phase("residual"):
              res = self._allocate_residual(images[ifilt], ifilt)
              for s in scenes:
                sl = _slices_from_bbox(s.bbox)
                res[sl] += s.model_image()  # adds models in place
              # then subtract from image to get residual, in place:
              # `images - res` would hold a third full-field array while the
              # model is still alive. A trial run writes its own part of the frame
              # only: elsewhere both are zero, and the file stays sparse there
              upsampled = config.multi_resolution_method == "upsample"
              sl = _box_slice(self._residual_box(
                  scenes, self.fit_bin_factors[-1] if upsampled else 1))
              np.subtract(images[ifilt][sl], res[sl], out=res[sl])

            fluxes = [t.flux for t in templates]
            errs = [t.err for t in templates]
            with self._phase("catalog update"):
                err_pred = Templates.predicted_errors(
                    templates,
                    # no weight map for this band: unit weights, as Scene.set_band
                    # assumed for the solve
                    weights_i if weights_i is not None
                    else np.ones(images[ifilt].shape, dtype=np.float32),
                )

            throughput = _filter_psf_throughput(
                psfs[ifilt] if psfs is not None else None,
                None if psf_throughputs is None else psf_throughputs[ifilt],
            )
            _record_psf_ee(
                cat,
                psfs[ifilt] if psfs is not None else None,
                getattr(self, "native_pscales", {}).get(ifilt)
                or self._pixel_scale_arcsec(
                    self.wcs[ifilt] if self.wcs is not None else None
                ),
                ifilt,
                throughput,
            )
            _record_ee_anchor(cat, psfs[0] if psfs is not None else None, 0)


            # `aper_<i>` is written per source by _add_aperture_photometry,
            # which is where the max(catalog, encircled-energy) rule is applied
            # and so the only place the realized radius is known. A band-wide
            # scalar used to be written here; it would now overwrite the
            # per-source values with the encircled-energy radius alone.

            # Scene membership, taken off the scene objects themselves rather
            # than generate_scenes' labels: the scenes hold the very template
            # instances that were fitted, so identity is exact.
            scene_of_template = {
                id(t): s.id for s in scenes for t in getattr(s, "templates", [])
            }
            template_scene_ids = [scene_of_template.get(id(t), -1) for t in templates]
            # Convergence is a property of the scene, and every source fitted
            # in it shares the verdict: its shift came out of the same passes.
            # 2: the field check replaced the scene's shift by the field.
            scene_astrom_flags = {s.id: _scene_flag_astrom(s) for s in scenes}
            with self._phase("catalog update"):
                self._update_catalog_with_fluxes(
                    cat,
                    templates,
                    fluxes,
                    errs,
                    err_pred,
                    throughput,
                    ifilt,
                    scene_ids=template_scene_ids,
                    scene_flags=scene_astrom_flags,
                )
            with self._phase("aperture photometry"):
              self._add_aperture_photometry(
                cat,
                templates,
                fluxes,
                res,
                psfs[ifilt] if psfs is not None else None,
                ifilt,
                throughput=throughput,
                weights=weights_i,
                image=images[ifilt],
            )

            # Last read of the band's inverse variance in run(): the aperture
            # errors above. The scenes keep it for write_outputs, whose scene
            # tables need it for chi2_dof (NaN without it) with or without
            # scene figures; write_outputs releases it after the figures and
            # before the stamps.

            self.residuals.append(res)
            #            self.fit.append(fitter)
            self.all_templates.append(templates)
            self.all_scenes.append(scenes)
        #            self.infos.append(info)

        logger.info("Pipeline (end) memory: %.1f GB",
                    psutil.Process(os.getpid()).memory_info().rss / 1e9)
        # the CLI (and run_all) report once for the whole invocation; only
        # report here when run() was called directly, or it would print twice
        if not getattr(self, "_defer_timings", False):
            self.report_timings()
        self.table = cat

        return self.table, self.residuals  # , self.all_templates, self.all_scenes

    @staticmethod
    def _template_for_source(templates: Sequence[Template], source_id: int) -> Template:
        """Return the template with ``id == source_id``."""
        for tmpl in templates:
            if int(tmpl.id) == int(source_id):
                return tmpl
        raise KeyError(f"source id {source_id} not found in templates")

    @staticmethod
    def _stamp_slices_for_template(
        tmpl: Template,
        image_shape: tuple[int, int],
        half_size: int | None = None,
    ) -> tuple[slice, slice]:
        """Return parent-image slices for a source diagnostic stamp."""
        if half_size is None:
            ysl, xsl = tmpl.slices_original
            return ysl, xsl

        cx, cy = tmpl.input_position_original
        x0 = max(0, int(round(cx)) - int(half_size))
        x1 = min(image_shape[1], int(round(cx)) + int(half_size) + 1)
        y0 = max(0, int(round(cy)) - int(half_size))
        y1 = min(image_shape[0], int(round(cy)) + int(half_size) + 1)
        return slice(y0, y1), slice(x0, x1)

    @staticmethod
    def _template_on_stamp(tmpl: Template, stamp_slices: tuple[slice, slice]) -> np.ndarray:
        """Place a template on a local parent-image stamp."""
        ysl, xsl = stamp_slices
        stamp = np.zeros((ysl.stop - ysl.start, xsl.stop - xsl.start), dtype=float)
        tx0, ty0 = map(int, tmpl._origin_original_true)
        tx1 = tx0 + tmpl.data.shape[1]
        ty1 = ty0 + tmpl.data.shape[0]

        x0 = max(xsl.start, tx0)
        x1 = min(xsl.stop, tx1)
        y0 = max(ysl.start, ty0)
        y1 = min(ysl.stop, ty1)
        if x1 <= x0 or y1 <= y0:
            return stamp

        stamp[y0 - ysl.start : y1 - ysl.start, x0 - xsl.start : x1 - xsl.start] = tmpl.data[
            y0 - ty0 : y1 - ty0,
            x0 - tx0 : x1 - tx0,
        ]
        return stamp

    @staticmethod
    def _diagnostic_display_scale(arrays: Sequence[np.ndarray]) -> tuple[float, float]:
        """Return a shared median/MAD display scale for comparable panels."""
        values = []
        for data in arrays:
            arr = np.asarray(data, dtype=float)
            finite = np.isfinite(arr)
            if np.any(finite):
                values.append(arr[finite])
        if not values:
            return 0.0, 1.0

        merged = np.concatenate(values)
        center = float(np.nanmedian(merged))
        scale = float(mad_std(merged, ignore_nan=True))
        if not np.isfinite(scale) or scale <= 0.0:
            nonzero = merged[merged != 0.0]
            if nonzero.size:
                scale = float(mad_std(nonzero, ignore_nan=True))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = float(np.nanpercentile(np.abs(merged - center), 95.0))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        return center, scale

    @staticmethod
    def _imshow_scaled(
        ax,
        data: np.ndarray,
        *,
        cmap: str = "gray_r",
        symmetric: bool = False,
        center: float | None = None,
        scale: float | None = None,
    ) -> None:
        """Show a diagnostic stamp with inverted grayscale MAD scaling."""
        arr = np.asarray(data, dtype=float)
        finite = np.isfinite(arr)
        if not np.any(finite):
            ax.imshow(arr, cmap=cmap, origin="lower")
            return
        if center is None or scale is None:
            auto_center, auto_scale = Pipeline._diagnostic_display_scale([arr])
            if center is None:
                center = auto_center
            if scale is None:
                scale = auto_scale
        ax.imshow(arr - center, cmap=cmap, origin="lower", vmin=-5.0 * scale, vmax=5.0 * scale)

    def _segmap_on_stamp(self, stamp_slices: tuple[slice, slice]) -> np.ndarray:
        """Return the segmentation map on the same parent-image stamp grid."""
        ysl, xsl = stamp_slices
        return np.asarray(self.segmap)[ysl, xsl]

    @staticmethod
    def _snapshot_template(tmpl: Template) -> Template:
        """Return a template metadata copy with detached pixel data."""
        snap = deepcopy(tmpl)
        snap.data = np.array(tmpl.data, copy=True)
        return snap

    def _source_position(self, source_id: int) -> tuple[float, float]:
        """Return the catalog position for ``source_id``."""
        if not hasattr(self, "table"):
            raise RuntimeError("run the pipeline before source diagnostics")
        ids = np.asarray(self.table["id"], dtype=int)
        idx = np.flatnonzero(ids == int(source_id))
        if idx.size == 0:
            raise KeyError(f"source id {source_id} not found in fitted catalog")
        row = int(idx[0])
        return float(self.table["x"][row]), float(self.table["y"][row])

    def _psf_for_template_extension(self):
        """Return the detection-band PSF used to build/extend templates.

        Strictly ``psfs[0]``: templates live on the ``images[0]`` grid, so
        anything else is the wrong band on the wrong pixel scale. There is
        deliberately no fallback to another index -- substituting the low-res
        PSF produces plausible-looking templates with silently wrong wings and
        radii (reaches derived in lo-res pixels applied as hi-res ones).
        """
        if getattr(self, "run_config", None) is not None and (
            self.psfs is None or len(self.psfs) == 0 or self.psfs[0] is None
        ):
            # config-driven run: the detection map is cached, but only
            # build_psfs() loads it.
            if self.prm_hi is None:
                self.build_psfs()
            if self.psfs is not None and len(self.psfs) > 0:
                self.psfs[0] = self.prm_hi

        psf_hi = self.psfs[0] if self.psfs is not None and len(self.psfs) > 0 else None
        if psf_hi is None:
            raise ValueError(
                f"extend_mode={getattr(self, 'extend_mode', self.extend_mode_override)!r} "
                "requires the detection-band PSF in psfs[0] (the images[0] grid). "
                "No other index is substituted: a lower-resolution PSF would "
                "silently produce wrong template wings and wrong extension radii."
            )
        return psf_hi

    def _rebuild_source_stage_templates(
        self,
        source_id: int,
        *,
        ifilt: int,
    ) -> tuple[Template, Template, Template]:
        """Rebuild one source through extraction, extension, and convolution.

        This intentionally does not read intermediate templates saved during
        ``run``.  Template data are copied immediately after each operation so
        later in-place mutations cannot change the diagnostic panels.
        """
        pos = self._source_position(source_id)
        extend_mode = self._resolve_extend_mode(self.config)
        rebuilt = Templates()
        rebuilt.extract_templates(
            self.images[0],
            self.segmap,
            [pos],
            wcs=self.wcs[0] if self.wcs is not None else None,
            dilate_segmap=int(self.config.template_dilate_segmap),
            **self._extend_scheme_kwargs(extend_mode, self.config),
        )
        ids, x, y = self._point_sources(self.config)
        i = np.flatnonzero(ids == int(source_id))
        if len(i):
            rebuilt.set_point_sources(
                ids[i], list(zip(x[i], y[i])), self._point_source_psfs(x[i], y[i]),
                original_shape=self.images[0].shape, wcs=self.wcs[0] if self.wcs is not None else None,
            )
        if not rebuilt.templates:
            raise KeyError(f"could not re-extract source id {source_id} for diagnostics")

        tmpl = rebuilt.templates[0]
        if self.catalog is not None:
            matches = np.where(np.asarray(self.catalog["id"], dtype=int) == int(source_id))[0]
            if matches.size:
                row = self.catalog[int(matches[0])]
                if "is_deblended" in self.catalog.colnames:
                    tmpl.is_deblended = bool(row["is_deblended"])
                if "deblend_parent_label" in self.catalog.colnames:
                    tmpl.deblend_parent_label = int(row["deblend_parent_label"])
                if "deblend_nchildren" in self.catalog.colnames:
                    tmpl.deblend_nchildren = int(row["deblend_nchildren"])
                sat_cols = [c for c in self.catalog.colnames if c.startswith("FLAG_SATURATED_")]
                if sat_cols:
                    group = max(int(row[c]) for c in sat_cols)
                    tmpl.is_saturated = group != 0
                    tmpl.sat_group = group
        before = self._snapshot_template(tmpl)

        work = Templates()
        work.original_shape = rebuilt.original_shape
        work.wcs = getattr(rebuilt, "wcs", self.wcs[0] if self.wcs is not None else None)
        work.segmap = rebuilt.segmap
        work._templates = [tmpl]
        # 'wren'/'classic' already built their composite in extract_templates
        # above, so only the post-pass modes do anything here.
        if not len(i):  # a point source has its PSF already
            self._apply_extension_pass(work, extend_mode, self.config)
        tmpl_ext = work.templates[0]
        after = self._snapshot_template(tmpl_ext)

        kernels = self.kernels if self.kernels is not None else [None] * len(self.images)
        kernel = kernels[ifilt]
        work_conv = Templates()
        work_conv.original_shape = getattr(work, "original_shape", self.images[0].shape)
        work_conv.wcs = getattr(work, "wcs", self.wcs[0] if self.wcs is not None else None)
        work_conv._templates = [tmpl_ext]
        conv = work_conv.convolve_templates(kernel, inplace=False)[0]

        k = 1
        if hasattr(self, "fit_bin_factors") and len(self.fit_bin_factors) >= ifilt:
            k = int(self.fit_bin_factors[ifilt - 1])
        if k > 1 and self.config.multi_resolution_method == "upsample":
            dummy_image = np.zeros(self.images[ifilt].shape, dtype=np.byte)
            conv = conv.project_to_block_replicated_grid(k, parent_image=dummy_image)
        final = self._snapshot_template(conv)
        return before, after, final

    def diagnose_sources(
        self,
        source_ids: Sequence[int],
        *,
        ifilt: int = 1,
        half_size: int | None = None,
        save: str | os.PathLike | None = None,
    ):
        """Plot template-construction and fit-residual stages for source IDs.

        The columns are:

        1. high-resolution image stamp on the extracted-template footprint
        2. segmentation map over the same extracted-template footprint
        3. actual extracted template before extension, placed on that same stamp
        4. template after extension, placed on that same stamp
        5. template after matching-kernel convolution/projection
        6. low-resolution image stamp at the same fitting-grid location
        7. final best-fit model image at the same location, including neighbors
        8. final residual image

        Columns 3 and 4 share one display scale so the effect of the
        extension step is directly visible.  The segmentation panel shows the
        target source in gray and each neighbor in a distinct color, with
        label ids printed at the segment centroids.  Requires a completed
        :meth:`run` (or :meth:`load_fit`); the three template panels are
        re-derived for that one source through the primary extraction/
        extension/convolution path, so later in-place mutations cannot alter
        them — stored snapshots are the fallback for runs given externally
        supplied templates.

        Args:
            source_ids: Source ids, one figure row per id. Must not be empty.
            ifilt: Fitted image index (1-based, as elsewhere).
            half_size: Window half-size in pixels; None uses the extracted
                template's footprint.
            save: Optional path to save the figure to.

        Returns:
            Tuple of the created figure and its (nsrc, 8) axes array.
        """
        import matplotlib.pyplot as plt

        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("ifilt must be between 1 and len(images)-1")
        if len(getattr(self, "residuals", [])) < ifilt:
            raise RuntimeError("run() or load_fit() before calling diagnose_sources")

        # in a resumed session (load_fit) there are no in-memory fit templates;
        # every source is rebuilt through the primary per-source path instead
        all_templates = getattr(self, "all_templates", None) or []
        final_templates = all_templates[ifilt - 1] if len(all_templates) >= ifilt else []
        residual = self.residuals[ifilt - 1]
        model = (
            self.model_images[ifilt - 1]
            if len(self.model_images) >= ifilt
            else self.images[ifilt] - residual
        )

        source_ids = [int(sid) for sid in source_ids]
        nsrc = len(source_ids)
        if nsrc == 0:
            raise ValueError("source_ids must not be empty")

        fig, axes = plt.subplots(nsrc, 8, figsize=(24, 3.2 * nsrc), squeeze=False)
        titles = [
            "hires image (ref grid)",
            "segmap",
            "extracted template (ref grid)",
            "after extension (ref grid)",
            "after conv/proj (fit grid)",
            "low-res image (fit grid)",
            "best-fit model (fit grid)",
            "residual (fit grid)",
        ]
        for ax, title in zip(axes[0], titles):
            ax.set_title(title)

        for row, source_id in enumerate(source_ids):
            try:
                before, after, final = self._rebuild_source_stage_templates(source_id, ifilt=ifilt)
            except Exception as exc:
                # a config-driven run released the detection weight the build
                # schemes need, so show the templates the run kept instead
                if self.input_templates is None and not getattr(self, "_det_weight_released", False):
                    raise
                logger.info("source %d: showing the run's stored templates (%s)", source_id, exc)
                before = self._snapshot_template(
                    self._template_for_source(self.templates_extracted.templates, source_id)
                )
                after = self._snapshot_template(
                    self._template_for_source(self.templates_extended.templates, source_id)
                )
                final = self._snapshot_template(self._template_for_source(final_templates, source_id))
            stamp_slices = self._stamp_slices_for_template(before, self.images[0].shape, half_size)
            ysl, xsl = stamp_slices

            image_stamp = self.images[0][ysl, xsl]
            before_stamp = self._template_on_stamp(before, stamp_slices)
            after_stamp = self._template_on_stamp(after, stamp_slices)
            final_stamp = self._template_on_stamp(final, stamp_slices)
            lowres_stamp = self.images[ifilt][ysl, xsl]
            model_stamp = model[ysl, xsl]
            residual_stamp = residual[ysl, xsl]
            template_center, template_scale = self._diagnostic_display_scale(
                [before_stamp, after_stamp]
            )
            panel_specs = [
                (0, image_stamp, None, None),
                (2, before_stamp, template_center, template_scale),
                (3, after_stamp, template_center, template_scale),
                (4, final_stamp, None, None),
                (5, lowres_stamp, None, None),
                (6, model_stamp, None, None),
                (7, residual_stamp, None, None),
            ]
            for col, data, center, scale in panel_specs:
                self._imshow_scaled(axes[row, col], data, cmap="gray_r", center=center, scale=scale)
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])

            seg = self._segmap_on_stamp(stamp_slices)
            seg_rgba = np.zeros((*seg.shape, 4), dtype=float)
            seg_rgba[..., 3] = 1.0
            seg_rgba[seg == source_id] = (0.75, 0.75, 0.75, 1.0)
            neighbor_ids = [sid for sid in np.unique(seg[seg > 0]) if int(sid) != int(source_id)]
            neighbor_palette = np.array(
                [
                    (0.10, 0.85, 0.12, 1.0),
                    (0.95, 0.05, 0.05, 1.0),
                    (0.10, 0.20, 0.95, 1.0),
                    (0.95, 0.10, 0.85, 1.0),
                    (0.00, 0.80, 0.95, 1.0),
                    (1.00, 0.60, 0.05, 1.0),
                    (0.65, 0.15, 0.95, 1.0),
                    (0.90, 0.95, 0.05, 1.0),
                    (0.00, 0.65, 0.20, 1.0),
                    (0.95, 0.35, 0.35, 1.0),
                ],
                dtype=float,
            )
            for color_idx, neighbor_id in enumerate(neighbor_ids):
                seg_rgba[seg == neighbor_id] = neighbor_palette[color_idx % len(neighbor_palette)]
            axes[row, 1].imshow(seg_rgba, origin="lower", interpolation="nearest")
            axes[row, 1].set_xticks([])
            axes[row, 1].set_yticks([])
            for label_id in np.unique(seg[seg > 0]):
                yy, xx = np.nonzero(seg == label_id)
                if not yy.size:
                    continue
                is_target = int(label_id) == int(source_id)
                axes[row, 1].text(
                    float(np.mean(xx)),
                    float(np.mean(yy)),
                    str(int(label_id)),
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=8 if is_target else 6,
                    fontweight="bold" if is_target else "normal",
                )
            axes[row, 0].set_ylabel(f"id {source_id}")

        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=180, bbox_inches="tight")
        return fig, axes

    def diagnose_bright_sources(
        self,
        *,
        n: int = 5,
        ifilt: int = 1,
        flux_column: str | None = None,
        half_size: int | None = None,
        save: str | os.PathLike | None = None,
    ):
        """Diagnose the ``n`` brightest fitted sources in one image."""
        if not hasattr(self, "table"):
            raise RuntimeError("run the pipeline before calling diagnose_bright_sources")
        if flux_column is None:
            flux_column = f"flux_{ifilt}"
        if flux_column not in self.table.colnames:
            raise KeyError(f"{flux_column!r} not found in fitted catalog")
        flux = np.asarray(self.table[flux_column], dtype=float)
        # unfitted rows hold NaN, which argsort puts last and the reversal first
        good = np.flatnonzero(np.isfinite(flux))
        order = good[np.argsort(flux[good])[::-1]]
        source_ids = [int(self.table["id"][idx]) for idx in order[: int(n)]]
        return self.diagnose_sources(source_ids, ifilt=ifilt, half_size=half_size, save=save)

    def diagnose_source(
        self,
        source_id: int,
        *,
        ifilt: int = 1,
        half_size: int | None = None,
        save: str | os.PathLike | None = None,
    ):
        """Plot the template and residual construction stages for one source."""
        return self.diagnose_sources(
            [int(source_id)],
            ifilt=ifilt,
            half_size=half_size,
            save=save,
        )

    def source_products(
        self,
        source_id: int,
        *,
        ifilt: int = 1,
        half_size: int | None = None,
    ) -> dict:
        """Collect everything the fit produced for one source.

        Works on the in-memory state after :meth:`run` or :meth:`load_fit` —
        nothing is re-extracted or re-convolved.  The stamps and cutouts share
        the source-centered window, so they overlay directly.

        Args:
            source_id: Catalog id.
            ifilt: Fitted image index (1-based, as elsewhere).
            half_size: Window half-size in pixels of each grid; None uses the
                template footprint.

        Returns:
            Dict with the template stamps (``tmpl_hi``, ``tmpl_lo``), matching
            cutouts (``img_hi``, ``segmap``, ``img_lo``, ``model``,
            ``residual``), the band PSFs at the source position (``psf_hi``,
            ``psf_lo``), fitted scalars (``flux``, ``err``, ``err_pred``,
            ``ee_psf_lo``, ``flag``, ``shift``, ``position``), the fit-table
            ``row``, and the window slices (``slices_hi``, ``slices_lo``).
            Hi-grid entries are None when the source has no hi-res template.
        """
        if not getattr(self, "all_templates", None):
            raise RuntimeError("run() or load_fit() first")
        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("ifilt must be between 1 and len(images)-1")
        t_lo = next(
            (t for t in self.all_templates[ifilt - 1] if int(t.id) == int(source_id)),
            None,
        )
        if t_lo is None:
            raise KeyError(f"source id {source_id} not found in fitted templates")
        t_hi = next(
            (t for t in self.tmpls.templates if int(t.id) == int(source_id)), None
        )

        out: dict[str, Any] = {"id": int(source_id), "ifilt": int(ifilt)}
        sl_lo = self._stamp_slices_for_template(t_lo, self.images[ifilt].shape, half_size)
        out["slices_lo"] = sl_lo
        out["tmpl_lo"] = self._template_on_stamp(t_lo, sl_lo)
        out["img_lo"] = np.asarray(self.images[ifilt][sl_lo])
        out["model"] = (
            np.asarray(self.model_images[ifilt - 1][sl_lo])
            if len(self.model_images) >= ifilt
            else None
        )
        out["residual"] = (
            np.asarray(self.residuals[ifilt - 1][sl_lo])
            if len(self.residuals) >= ifilt
            else None
        )
        if t_hi is not None:
            sl_hi = self._stamp_slices_for_template(t_hi, self.images[0].shape, half_size)
            out["slices_hi"] = sl_hi
            out["tmpl_hi"] = self._template_on_stamp(t_hi, sl_hi)
            out["img_hi"] = np.asarray(self.images[0][sl_hi])
            out["segmap"] = self._segmap_on_stamp(sl_hi)
        else:
            out["slices_hi"] = out["tmpl_hi"] = out["img_hi"] = out["segmap"] = None

        psf_hi, psf_lo = self._band_psfs(ifilt)
        src = t_hi if t_hi is not None else t_lo
        x, y = (float(v) for v in src.input_position_original)
        ra = dec = None
        if self.wcs is not None and self.wcs[0] is not None and t_hi is not None:
            ra, dec = (float(v) for v in self.wcs[0].wcs_pix2world(x, y, 0))

        def stamp(p: np.ndarray | PSFRegionMap | None) -> np.ndarray | None:
            if p is None:
                return None
            if isinstance(p, PSFRegionMap):
                return p.get_psf(ra, dec)
            return np.asarray(p)

        out["psf_hi"] = stamp(psf_hi)
        out["psf_lo"] = stamp(psf_lo)

        out["position"] = (x, y)
        out["flux"] = float(t_lo.flux)
        out["err"] = float(t_lo.err)
        out["err_pred"] = float(t_lo.err_pred)
        out["ee_psf_lo"] = float(t_lo.ee_psf_lo)
        out["flag"] = int(t_lo.flag)
        out["shift"] = tuple(float(v) for v in np.asarray(t_lo.shifted))
        out["row"] = None
        table = getattr(self, "table", None)
        if table is not None:
            match = np.flatnonzero(np.asarray(table["id"], dtype=int) == int(source_id))
            if match.size:
                out["row"] = table[int(match[0])]
        return out

    def show_sources(
        self,
        source_ids: int | Sequence[int],
        *,
        ifilt: int = 1,
        half_size: int | None = None,
        save: str | os.PathLike | None = None,
    ):
        """Quicklook of the fitted products and stamps, one row per source.

        Columns: hi-res image, hi-res template, convolved template, low-res
        image, best-fit model, residual, and the two PSF stamps at the source
        position.  Image, model, and residual share one display scale so the
        subtraction is judged by eye.  Works after :meth:`run` or
        :meth:`load_fit`.

        Args:
            source_ids: One id or a sequence of ids.
            ifilt: Fitted image index (1-based, as elsewhere).
            half_size: Window half-size in pixels; None uses each template's
                footprint.
            save: Optional path to save the figure to.

        Returns:
            Tuple of the created figure and its (nsrc, 8) axes array.
        """
        import matplotlib.pyplot as plt

        ids = [int(s) for s in np.atleast_1d(source_ids)]
        if not ids:
            raise ValueError("source_ids must not be empty")

        fig, axes = plt.subplots(
            len(ids), 8, figsize=(20, 2.6 * len(ids)), squeeze=False
        )
        titles = [
            "hi image", "tmpl_hi", "tmpl_lo", "lo image",
            "model", "residual", "psf_hi", "psf_lo",
        ]
        for ax, title in zip(axes[0], titles):
            ax.set_title(title)

        for row, sid in enumerate(ids):
            p = self.source_products(sid, ifilt=ifilt, half_size=half_size)
            shared = self._diagnostic_display_scale(
                [a for a in (p["img_lo"], p["model"], p["residual"]) if a is not None]
            )
            panels = [
                (p["img_hi"], None),
                (p["tmpl_hi"], None),
                (p["tmpl_lo"], None),
                (p["img_lo"], shared),
                (p["model"], shared),
                (p["residual"], shared),
                (p["psf_hi"], None),
                (p["psf_lo"], None),
            ]
            for col, (data, scale) in enumerate(panels):
                ax = axes[row, col]
                if data is None:
                    ax.set_axis_off()
                    continue
                if scale is None:
                    self._imshow_scaled(ax, data)
                else:
                    self._imshow_scaled(ax, data, center=scale[0], scale=scale[1])
                ax.set_xticks([])
                ax.set_yticks([])
            axes[row, 0].set_ylabel(
                f"id {sid}\nflux {p['flux']:.4g} ± {p['err']:.2g}", fontsize=8
            )

        fig.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=150, bbox_inches="tight")
        return fig, axes

    def diagnose_subphot(
        self,
        source_id: int,
        *,
        ifilt: int = 1,
        size: int | None = None,
        rlim: float | None = None,
        nsig: float = 3.0,
        sys_err: float = 0.02,
        photbin: int = 1,
        raper: float | None = None,
        annotate: bool = True,
        save: str | os.PathLike | None = None,
    ) -> np.ndarray:
        """IDL subphot-style 6-panel diagnostic (img/tmpl/seg/model/res/clean).

        Pixel-for-pixel port of the legacy ``subphot.pro`` ``mkdiag``/``fptv``
        diagnostic so outputs compare 1-1 against IDL PNGs of the same source:
        same panel layout (2x3 at 2x nearest-neighbour zoom), byte scalings,
        background/rms estimator (aperture-scale block sums, 2-sigma clipped,
        ``prms = rms/na``), circular ``rlim`` fit mask on res/clean, and the
        distance-sorted 5-level grayscale segmap colouring. Works in-session
        after :meth:`run` and in a fresh session after :meth:`load_fit`
        (the source's template is rebuilt and the saved fitted flux/shift
        applied from the template table).

        Panels: ``img`` = low-res stamp at ``+-nsig*prms``; ``tmpl`` = hi-res
        template at ``median +- 8*robust_sigma``; ``seg`` = colour-cycled
        segmap minus ``0.1*mask``; ``model`` = full model at ``+-nsig*prms``;
        ``res`` = masked ``(img-model)/err`` at ``+-nsig``; ``clean`` = masked
        image minus neighbour models at ``+-nsig*prms``.

        Args:
            source_id: Catalog id of the source to centre on.
            ifilt: Fitted image index (fit grid must equal the reference grid).
            size: Stamp side in fit-grid pixels (IDL ``tsz``); default the
                source's template-footprint size, made odd. Pass the IDL tile
                size for exact comparisons.
            rlim: Fit-mask radius in pixels; default ``(size-1)/2``.
            nsig: Display stretch in sigma. Default 3 matches the survey-era
                ``subphot_nsigma=3`` runs (the IDL code default was 5).
            sys_err: Systematic error fraction in ``err = sqrt(prms^2 +
                (sys_err*model)^2)`` (IDL default 0.02).
            photbin: Optional SNR-preserving display binning of the
                photometry-based panels (IDL ``photbin``).
            raper: Aperture radius in pixels for the rms block size ``na``;
                default from the fit configuration.
            annotate: Draw the overlays the IDL diagnostic does not have: on
                every panel, one-sided open crosshairs (left and top arms) on
                the catalog position and a half-opaque dashed circle of the
                aperture the photometry used (``aper_<ifilt>``, centered on
                the fitted position; ``raper`` when the column is absent); on
                the ``seg`` panel, the ids of the source and its nearest
                neighbors. ``False`` gives the pixel-for-pixel legacy render.
            save: Optional PNG output path.

        Returns:
            The rendered RGB image as a ``(4*size, 6*size, 3)`` uint8 array.
        """
        from astropy.stats import sigma_clipped_stats
        from PIL import Image, ImageDraw, ImageFont

        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("ifilt must be between 1 and len(images)-1")
        have_run = bool(getattr(self, "all_templates", None))
        if not have_run and len(getattr(self, "model_images", [])) < ifilt:
            raise RuntimeError("run() or load_fit() before calling diagnose_subphot")
        if self.images[ifilt].shape != self.images[0].shape:
            raise NotImplementedError(
                "diagnose_subphot requires the fit grid to match the reference grid"
            )

        if have_run:
            templates = self.all_templates[ifilt - 1]
            own = [
                t
                for t in templates
                if int(t.id_parent if getattr(t, "parent_id", None) is not None else t.id)
                == int(source_id)
            ]
            if not own:
                raise KeyError(f"source id {source_id} not found in fitted templates")
            shift_xy = tuple(float(v) for v in own[0].shifted[:2])
        else:
            # resumed session: rebuild this source's convolved template and
            # apply the saved fitted shift/flux from the template table
            templates = None
            _, _, final = self._rebuild_source_stage_templates(source_id, ifilt=ifilt)
            flux = None
            shift_xy = (0.0, 0.0)
            ttab = getattr(self, "template_table", None)
            if ttab is not None:
                rows = ttab[np.asarray(ttab["id_parent"], dtype=int) == int(source_id)]
                if len(rows):
                    # the table holds the in-session template's `shifted`, so
                    # the overlay lands where the in-session render puts it
                    shift_xy = (float(rows["dx"][0]), float(rows["dy"][0]))
                    final.to_shift[:] = [float(rows["dx"][0]), float(rows["dy"][0])]
                    Templates.apply_template_shifts([final])
                    flux = float(np.sum(rows["flux"]))
            if flux is None:
                idx = np.flatnonzero(np.asarray(self.table["id"], dtype=int) == int(source_id))
                flux = float(self.table[f"flux_{ifilt}"][int(idx[0])])
            final.flux = flux
            own = [final]

        if size is None:
            size = max(own[0].data.shape)
            size += (size + 1) % 2
        size = int(size)
        if rlim is None:
            rlim = (size - 1) / 2.0

        xc_full, yc_full = self._source_position(source_id)
        ny, nx = self.images[0].shape
        x1 = int(np.clip(round(xc_full - (size - 1) / 2.0), 0, nx - size))
        y1 = int(np.clip(round(yc_full - (size - 1) / 2.0), 0, ny - size))
        sl = (slice(y1, y1 + size), slice(x1, x1 + size))

        tphot = np.asarray(self.images[ifilt][sl], dtype=float).copy()
        ttmpl = np.asarray(self.images[0][sl], dtype=float)
        tseg = np.asarray(self.segmap[sl])
        res = np.asarray(self.residuals[ifilt - 1][sl], dtype=float).copy()
        model = np.asarray(self.model_images[ifilt - 1][sl], dtype=float)
        zero0 = tphot == 0.0

        w_full = self.weights[ifilt] if self.weights is not None else None
        if w_full is None:
            wht = np.ones_like(tphot)
        elif w_full.shape == self.images[ifilt].shape:
            wht = np.asarray(w_full[sl], dtype=float)
        else:
            k = self.images[ifilt].shape[0] // w_full.shape[0]
            wht = (
                np.repeat(np.repeat(np.asarray(w_full, dtype=float), k, 0), k, 1)[sl]
                * k**2
            )

        own_img = np.zeros_like(tphot)
        for t in own:
            own_img += float(t.flux) * self._template_on_stamp(t, sl)
        nn_img = model - own_img

        # background + per-pixel rms on aperture scales (IDL tile_stat on rbin)
        if raper is None:
            raper = self._resolve_image_ap_radius_pix(ifilt, self.config)
        na = max(int(raper * np.sqrt(np.pi) / np.sqrt(2.0)), 1)
        pos = wht > 0
        rms_glob = 1.0 / np.sqrt(np.median(wht[pos])) if np.any(pos) else float(mad_std(res))
        bgmask = (model / 15.0 < rms_glob) & (ttmpl != 0) & pos
        dif = np.where(bgmask, res, np.nan)
        nb = size // na
        bsum = dif[: nb * na, : nb * na].reshape(nb, na, nb, na).sum(axis=(1, 3))
        bsum = bsum[np.isfinite(bsum)]
        if bsum.size >= 5:
            _, bgmed1, bgrms1 = sigma_clipped_stats(
                bsum, sigma=2.0, maxiters=5, stdfunc="mad_std"
            )
            prms = float(bgrms1) / na
            tphot -= float(bgmed1) / na**2
            res = res - float(bgmed1) / na**2
        else:
            prms = rms_glob
        if not np.isfinite(prms) or prms <= 0.0:
            prms = rms_glob if rms_glob > 0 else 1.0
        scl = nsig * prms
        err_img = np.sqrt(prms**2 + (sys_err * model) ** 2)

        yy, xx = np.mgrid[0:size, 0:size]
        d = np.hypot(xx - (xc_full - x1), yy - (yc_full - y1))
        mask = ((d >= rlim) | zero0).astype(float)

        # segmap colouring: cycle 5 gray levels through fitted ids by distance
        if templates is not None:
            src = [(int(t.id), *t.position_original) for t in templates]
        else:
            tt = getattr(self, "template_table", None)
            tab = tt if tt is not None else self.table
            src = list(
                zip(
                    np.asarray(tab["id"], dtype=int),
                    np.asarray(tab["x"], dtype=float),
                    np.asarray(tab["y"], dtype=float),
                )
            )
        in_stamp = [
            s for s in src if x1 <= s[1] < x1 + size and y1 <= s[2] < y1 + size
        ]
        order = sorted(
            in_stamp,
            key=lambda s: (s[1] - xc_full) ** 2 + (s[2] - yc_full) ** 2,
        )
        lv = [0.2, 0.8, 0.4, 0.6, 1.0]
        tvseg = tseg.astype(float)
        for i, (sid, _, _) in enumerate(order):
            tvseg[tseg == sid] = lv[i % 5]

        panels = [
            _fptv_panel(tphot, mm=(-scl, scl), bin=photbin),
            _fptv_panel(ttmpl, fac=8.0),
            _fptv_panel(tvseg - 0.1 * mask, mm=(-0.2, 1.0)),
            _fptv_panel(model, mm=(-scl, scl), bin=photbin),
            _fptv_panel(res / err_img * (1.0 - mask), mm=(-nsig, nsig), bin=photbin),
            _fptv_panel((tphot - nn_img) * (1.0 - mask), mm=(-scl, scl), bin=photbin),
        ]

        t2 = 2 * size
        canvas = np.zeros((2 * t2, 3 * t2), dtype=np.uint8)
        for i, p in enumerate(panels):
            r, c = divmod(i, 3)
            canvas[r * t2 : (r + 1) * t2, c * t2 : (c + 1) * t2] = p[::-1]

        rgb = Image.fromarray(canvas).convert("RGB")
        draw = ImageDraw.Draw(rgb)
        try:
            import matplotlib

            font = ImageFont.truetype(
                str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"),
                18,
            )
        except Exception:
            font = ImageFont.load_default()
        labels = [["img", "tmpl", "seg"], ["model", "res", "clean"]]
        for r, row in enumerate(labels):
            for c, lab in enumerate(row):
                xy = (c * t2 + 5, r * t2 + 20)
                try:
                    draw.text(xy, lab, fill=(255, 255, 255), font=font, anchor="ls")
                except (TypeError, ValueError):
                    draw.text((xy[0], xy[1] - 12), lab, fill=(255, 255, 255), font=font)

        if annotate:
            r_ap = self._subphot_aperture_radius_pix(source_id, ifilt, float(raper))
            neighbors = [(sid, x - x1, y - y1) for sid, x, y in order[:6]]
            rgb = _subphot_overlays(
                rgb, size=size, os=2,
                src_xy=(xc_full - x1, yc_full - y1),
                ap_xy=(xc_full - x1 + shift_xy[0], yc_full - y1 + shift_xy[1]),
                r_ap=r_ap, source_id=int(source_id), neighbors=neighbors,
            )

        if save is not None:
            rgb.save(save)
        return np.asarray(rgb)

    def _subphot_aperture_radius_pix(self, source_id: int, ifilt: int, r_default: float) -> float:
        """Radius in fit-grid pixels of the aperture the photometry used for ``source_id``.

        Read from the ``aper_<ifilt>`` column (diameter in arcsec, the larger of
        the catalog and encircled-energy apertures); ``r_default`` when the
        column, the value or the pixel scale is missing.
        """
        col = f"aper_{ifilt}"
        table = getattr(self, "table", None)
        if table is None or col not in table.colnames:
            return r_default
        ids = np.asarray(table["id"], dtype=int)
        idx = np.flatnonzero(ids == int(source_id))
        pscale = self._pixel_scale_arcsec(self.wcs[ifilt] if self.wcs is not None else None)
        if idx.size == 0 or not pscale or not np.isfinite(pscale) or pscale <= 0:
            return r_default
        diam = float(table[col][int(idx[0])])
        if not np.isfinite(diam) or diam <= 0:
            return r_default
        return 0.5 * diam / float(pscale)

    def plot_result(
        self,
        ifilt: int = 1,
        scene_id: int | None = None,
        source_id: int | None = None,
        display_sig: float = 3.0,
    ) -> tuple["matplotlib.figure.Figure", np.ndarray]:
        """Plot the fitted image, model, residual, and color composite.

        The high-resolution template image (``images[0]``) is shown with scene
        overlays alongside the segmentation map, the selected low-resolution
        image, its model, and the residual. A Lupton RGB image combining the
        template and low-resolution images is also displayed.

        Args:
            ifilt: Index of the low-resolution image to display. Defaults to ``1``.
            scene_id: Optional scene identifier to zoom into. Defaults to ``None``.
            source_id: Optional source identifier to zoom into. Defaults to
                ``None``. Ignored if ``scene_id`` is provided.

        Returns:
            Tuple containing the created figure and the array of axes.
        """


        import matplotlib.pyplot as plt
        import numpy as np
        from copy import deepcopy
        from astropy.visualization import make_lupton_rgb
        from photutils.segmentation import SegmentationImage
        from astropy.table import Table

        if ifilt <= 0 or ifilt >= len(self.images):
            raise ValueError("idx must be between 1 and len(images)-1")

        all_scenes = getattr(self, "all_scenes", None)
        scene_list = all_scenes[ifilt - 1] if all_scenes else None
        if not scene_list:
            raise RuntimeError(
                "plot_result needs the scenes of a completed run(); load_fit does "
                "not restore them (see its docstring)"
            )
        nscenes = len(scene_list)

        segmap = self.segmap
        segm = SegmentationImage(as_label_array(segmap))
        segmap_cmap = segm.cmap
        scene_cmap = deepcopy(segmap_cmap)
        scene_cmap.colors[0] = (1.0, 1.0, 1.0, 0.0)

        # Scene id per segment, painted onto the segmentation grid. Built
        # unconditionally: the old guard tested `hasattr(self, "scenes")`, which
        # has been permanently true since `scenes` became a property, so the map
        # was never built and the lookup below raised NameError.
        logger.info("Building scene map for diagnostics")
        scene_map = np.zeros_like(segmap, dtype=int)
        # One label -> index map for the whole loop. segm.get_index validates
        # each label with np.setdiff1d against the full label list, i.e. one
        # sort of every label in the field per template.
        label_index = {int(lab): i for i, lab in enumerate(segm.labels)}
        for scene in scene_list:
            for tmpl in scene.templates:
                iseg = label_index.get(int(tmpl.id))
                if iseg is None:
                    continue  # template with no surviving segment
                sl = segm.segments[iseg].slices
                scene_map[sl][segm.data[sl] == tmpl.id] = scene.id

        logger.info(f"Plotting image {ifilt} with {nscenes} scenes")

        mask: np.ndarray | None = None
        if scene_id is not None:
            mask = scene_map == scene_id
        elif source_id is not None:
            mask = segmap == source_id

        buf = 10
        if mask is not None and np.any(mask):
            ys, xs = np.where(mask)
            y0, y1 = max(ys.min() - buf, 0), min(ys.max() + buf, segmap.shape[0]) + 1
            x0, x1 = max(xs.min() - buf, 0), min(xs.max() + buf, segmap.shape[1]) + 1
        else:
            y0, x0 = 0, 0
            y1, x1 = segmap.shape

        sl_hi = (slice(y0, y1), slice(x0, x1))
        # A pipeline built straight from arrays has no WCS; fall back to the
        # shape ratio, which is the same integer factor for block-aligned grids.
        wcs_list = getattr(self, "wcs", None)
        if wcs_list is not None and wcs_list[0] is not None and wcs_list[ifilt] is not None:
            kbin = bin_factor_from_wcs(wcs_list[0], wcs_list[ifilt])
        else:
            kbin = max(1, int(round(self.images[0].shape[0] / self.images[ifilt].shape[0])))
        y0_lo, y1_lo, x0_lo, x1_lo = np.round(bin_remap([y0, y1, x0, x1], kbin)).astype(int)
        sl_lo = (slice(y0_lo, y1_lo), slice(x0_lo, x1_lo))

        img_hi = self.images[0]
        img_lo = self.images[ifilt]

        img_cut = img_lo[sl_lo]
        # run() and load_fit both populate model_images; the old fitter
        # object this used to reach through never existed on Pipeline.
        model_cut = self.model_images[ifilt - 1][sl_lo]

        tmpl_cut = img_hi[sl_hi]
        seg_cut = segmap[sl_hi]
        scenes_cut = scene_map[sl_hi]
        # @@@ for now assume upsampled residual image
        res_cut = self.residuals[ifilt - 1][sl_hi]

        # RGB composite using template as blue and low-res as red
        tmpl_cut_lo = block_reduce(tmpl_cut, kbin, func=np.mean)
        b = tmpl_cut_lo / np.nanstd(tmpl_cut_lo) if np.nanstd(tmpl_cut_lo) != 0 else tmpl_cut_lo
        r = img_cut / np.nanstd(img_cut) if np.nanstd(img_cut) != 0 else img_cut
        g = (r + b) / 2.0
        col_cut = make_lupton_rgb(r, g, b, stretch=display_sig / 1.5)

        # aspect is w/h
        aspect = img_cut.shape[1] / img_cut.shape[0]

        fig, ax = plt.subplots(3, 2, figsize=(10, 13 / aspect))
        ax = ax.flatten()
        images = [
            tmpl_cut,
            seg_cut,
            img_cut,
            model_cut,
            res_cut,
            col_cut,
        ]
        titles = [
            f"template + scenes",
            "segmap",
            f"image{ifilt}",
            f"model image{ifilt}",
            "residual",
            "color",
        ]

        for i, (im, title) in enumerate(zip(images, titles)):
            if title == "segmap":
                ax[i].imshow(im, origin="lower", cmap=segmap_cmap, interpolation="nearest")
                # if plotting a scene, overplot template id as text
                if scene_id is not None or source_id is not None:
                    for scene in scene_list:
                        if scene.id != scene_id:
                            continue
                        for tmpl in scene.templates:
                            x, y = tmpl.position_original - np.array([x0, y0])
                            ax[i].text(
                                x,
                                y,
                                str(tmpl.id),
                                color="white",
                                fontsize=6,
                                ha="center",
                                va="center",
                            )
            elif title == "color":
                ax[i].imshow(im, origin="lower", interpolation="nearest")
            else:
                ivalid = img_cut != 0
                v = (
                    display_sig * np.nanstd(img_cut[ivalid])
                    if np.any(np.isfinite(img_cut[ivalid]))
                    else 1.0
                )
                ax[i].imshow(im, origin="lower", cmap="gray", vmin=-v, vmax=v)
                if i == 0:
                    # set background of segmap to transparent
                    ax[i].imshow(
                        scenes_cut,
                        origin="lower",
                        cmap=scene_cmap,
                        alpha=0.5,
                        interpolation="nearest",
                    )
            ax[i].set_title(title)

        plt.tight_layout()
        return fig, ax


def run(
    images: Sequence[np.ndarray],
    segmap: np.ndarray,
    *,
    catalog: Table | None = None,
    psfs: Sequence[np.ndarray] | None = None,
    weights: Sequence[np.ndarray] | None = None,
    wht_images: Sequence[np.ndarray] | None = None,
    kernels: Sequence[np.ndarray | PSFRegionMap] | None = None,
    psf_throughputs: Sequence[float] | None = None,
    wcs: Sequence[WCS] | None = None,
    window: Window | None = None,
    extend_mode: str | None = None,
    extend_templates: str | None = None,
    templates: Templates | Sequence[Template] | None = None,
    config: FitConfig | None = None,
) -> tuple[Table, list[np.ndarray], Pipeline]:
    """Backward compatible wrapper for :class:`Pipeline`"""

    pipeline = Pipeline(
        images,
        segmap,
        catalog=catalog,
        psfs=psfs,
        weights=weights,
        wht_images=wht_images,
        kernels=kernels,
        psf_throughputs=psf_throughputs,
        wcs=wcs,
        window=window,
        extend_mode=extend_mode,
        extend_templates=extend_templates,
        templates=templates,
        config=config,
    )
    table, residuals = pipeline.run()
    return table, residuals, pipeline


STEPS = {
    "psfs": "build_psfs",
    "kernels": "build_kernels",
    # field-level preparation, shared by every band: 'prep' is psfs + repair in
    # one job; 'repair' is the second half alone, for clusters whose compute
    # nodes cannot reach MAST and must build the grids elsewhere first
    "prep": "prep",
    "repair": "build_repair_cache",
    "load": "load_data",
    "loadfit": "load_fit",
    "info": "info",
    "fit": "run",
    "outputs": "write_outputs",
    # after a finished fit: redo the aperture photometry alone, from the saved
    # fit products, and rewrite the fit table
    "phot": "rerun_photometry",
    "all": "run_all",
}


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: python -m mophongo.pipeline config.json [steps]."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Config-driven mophongo photometry run (see pipeline.RunConfig)"
    )
    ap.add_argument("config", help="JSON run config (see mophongo.pipeline.RunConfig)")
    # No `choices=` here: with nargs="*" argparse checks the collected list
    # against choices as a single value, so a bare invocation dies with
    # "invalid choice: []". Validate the steps by hand instead.
    ap.add_argument(
        "steps",
        nargs="*",
        metavar="step",
        help=f"steps to run, any of {', '.join(STEPS)} (default: all)",
    )
    args = ap.parse_args(argv)
    steps = args.steps or ["all"]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        ap.error(
            f"invalid step: {', '.join(unknown)} (choose from {', '.join(STEPS)})"
        )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pipe = Pipeline.from_config(args.config)
    # Every invocation logs to <out_dir>/<name>.log, not just `all`. Naming
    # steps explicitly used to bypass log_run entirely, so a run whose console
    # output was not redirected left no record next to its own products --
    # exactly the runs worth having a record of. log_run is reentrant, so the
    # `all` step's own block nests harmlessly.
    with pipe.log_run() as log_path:
        logger.info("logging this run to %s", log_path)
        started = time.perf_counter()
        for step in steps:
            with pipe._phase(f"step: {step}"):
                getattr(pipe, STEPS[step])()
        pipe.report_timings(time.perf_counter() - started)


if __name__ == "__main__":
    main()
