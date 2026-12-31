from __future__ import annotations

from typing import Any, Iterable, Iterator, List, Sequence, Tuple
from copy import deepcopy
from functools import lru_cache

import logging
import numpy as np
from scipy.ndimage import shift as ndimage_shift
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.segmentation import SegmentationImage
from scipy.ndimage import spline_filter1d
from tqdm import tqdm
from astropy.nddata import block_reduce
from scipy.fft import irfft2, next_fast_len, rfft2

from .utils import as_label_array, bin_remap, fftconvolve
from .psf_map import PSFRegionMap

# Alternative template build schemes (wren fork, IDL classic). Imported as a
# module so the whole feature is one import and one dispatch block, and can be
# adapted or dropped without touching the rest of this file.
from . import template_schemes as schemes

logger = logging.getLogger(__name__)

#: Template build schemes selectable with ``extend_mode``.
#:
#: ``default``    segment-masked detection data (current mophongo).
#: ``none``       segment-masked detection data only, unit sum.
#: ``psf_wings``  :func:`mophongo.template_schemes.composite_psf_wings`:
#:                least-squares PSF wings outside the segment, smooth faint
#:                limit, normalised before neighbour-owned pixels are zeroed.
#: ``psf``        ``none`` + :meth:`Templates.extend_with_psf` post-pass.
#: ``psf_model``  ``none`` + :meth:`Templates.extend_with_psf_model` post-pass.
#: ``wren``       :func:`mophongo.template_schemes.composite_wren`.
#: ``classic``    :func:`mophongo.template_schemes.composite_classic` (IDL).
#:
#: ``psf_convolution``/``psf_model`` reshape the cutout, so they run after
#: extraction; the build-time modes replace the masked data before the
#: unit-sum normalisation.
EXTEND_MODES = ("none", "psf_wings", "psf_convolution", "psf_model", "wren", "classic")
BUILD_TIME_MODES = ("psf_wings", "wren", "classic")
#: Build-time modes whose composite is already normalised. ``psf_wings``
#: normalises over the whole stamp and *then* zeroes neighbour-owned pixels, so
#: its template sums to less than one; renormalising would change the fitted
#: fluxes of blended sources (they now count the wing light on a neighbour's
#: segment twice, see :func:`~mophongo.template_schemes.composite_psf_wings`).
#: ``PsfWingsParams.norm_after_zeroing`` is the option that does so.
PRENORMALISED_MODES = ("psf_wings",)
#: Accepted spellings that resolve onto :data:`EXTEND_MODES`. ``psf`` is the
#: pre-rename spelling of ``psf_convolution`` (wings = template convolved with
#: the detection PSF, easily confused with the scaled-PSF ``psf_wings``).
EXTEND_MODE_ALIASES = {"default": "psf_wings", "psf": "psf_convolution"}

try:
    from astropy.wcs import WCS, Sip
except Exception:  # if astropy not available / SIP missing
    WCS = None
    Sip = None

__all__ = ["AlignedCutout", "Template", "Templates", "scale_wcs_pixel"]

# ───────────────────────── helpers ─────────────────────────


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def _aligned_bounds_1d(pos: float, size_min: int, align: int) -> tuple[int, int]:
    """
    Return [imin, imax) bounds with:
      • lower bound divisible by `align` (align≥1)
      • length >= size_min
      • length is a multiple of `align`
      • center close to `pos`
    """
    size_min = int(size_min)
    align = int(max(1, align))

    if align == 1:
        imin = int(np.ceil(pos - size_min / 2.0))
        imax = imin + size_min
        return imin, imax

    size_min = max(size_min, align)

    imin0 = int(np.ceil(pos - size_min / 2.0))
    dx_min = imin0 % align
    imin = imin0 - dx_min

    imax_f = pos + max((pos - imin), size_min / 2.0)
    #    print(pos, size_min)
    dx_max = (-imax_f) % align
    imax = int(np.rint(imax_f + dx_max))

    L = imax - imin
    if L <= 0 or (L % align) != 0:
        imax = imin + ((L + align - 1) // align) * align
    return int(imin), int(imax)


def _bbox_from_slices(sl):
    return ((sl[0].start, sl[0].stop - 1), (sl[1].start, sl[1].stop - 1))


def _slices_from_bbox(bbox):
    return (slice(bbox[0], bbox[1] + 1), slice(bbox[2], bbox[3] + 1))


def _block_reduce(arr: np.ndarray, fact: int, func=np.sum) -> np.ndarray:
    """
    Fast 2-D block reduction by integer `fact` (flux-conserving with func=np.sum).
    """
    a = np.asarray(arr, dtype=np.float32, order="C")
    H, W = a.shape
    H2, W2 = (H // fact) * fact, (W // fact) * fact
    if H2 != H or W2 != W:
        a = a[:H2, :W2]
    a = a.reshape(H2 // fact, fact, W2 // fact, fact)
    return func(a, axis=(1, 3), dtype=np.float32)


def _block_replicate(arr: np.ndarray, fact: int, conserve_sum: bool = True) -> np.ndarray:
    """
    Fast 2-D nearest upsampling by integer `fact`. If `conserve_sum` True,
    each pixel is divided by fact**2 (so flux is preserved).
    """
    a = np.asarray(arr, dtype=np.float32, order="C")
    tile = np.ones((fact, fact), dtype=np.float32)
    if conserve_sum:
        tile /= fact * fact
    return np.kron(a, tile)


def _project_blocks(arr: np.ndarray, fact: int) -> np.ndarray:
    """Mean over ``fact x fact`` blocks, on the input grid (shape divisible by ``fact``)."""
    h, w = arr.shape
    native = arr.reshape(h // fact, fact, w // fact, fact).sum(axis=(1, 3))
    return np.repeat(np.repeat(native, fact, axis=0), fact, axis=1) / float(fact * fact)


@lru_cache(maxsize=64)
def _spline_coefficients(n: int) -> np.ndarray:
    """Matrix that turns ``n`` samples into cubic B-spline coefficients."""
    return spline_filter1d(np.eye(n), 3, axis=0, mode="mirror")


@lru_cache(maxsize=128)
def _shift_operator(n: int, shift: float) -> np.ndarray:
    """Matrix that shifts ``n`` samples by ``shift``.

    The rows are those of ``scipy.ndimage.shift`` (cubic, ``mode="constant"``) along one
    axis: zero where the source lies outside the samples.
    """
    at = np.arange(n) - shift
    low = np.floor(at)
    f = at - low
    g = 1.0 - f
    spline = _spline_coefficients(n)
    out = np.zeros((n, n))
    for j, w in enumerate((g**3, 3 * f**3 - 6 * f**2 + 4, 3 * g**3 - 6 * g**2 + 4, f**3), start=-1):
        row = np.abs(low + j)
        row = np.where(row > n - 1, 2 * (n - 1) - row, row)  # the coefficients mirror at the edges
        w = np.where((at >= 0) & (at <= n - 1), w / 6.0, 0.0)
        out += w[:, None] * spline[np.clip(row, 0, n - 1).astype(int)]
    return out


def _shift_stamp(arr: np.ndarray, shift_xy: Sequence[float]) -> np.ndarray:
    """Cubic-spline shift by ``(dx, dy)`` pixels, zero outside the stamp.

    The same as ``scipy.ndimage.shift(arr, (dy, dx), order=3, mode="constant")``, as one
    matrix per axis. The templates of a scene share the shift and a few stamp sizes, so
    each matrix serves many stamps: about 15 times faster on stamps of 100 pixels.
    """
    dx, dy = map(float, shift_xy)
    ny, nx = arr.shape
    out = _shift_operator(ny, dy) @ arr.astype(float) @ _shift_operator(nx, dx).T
    return out.astype(arr.dtype)


def _is_identity_kernel(kernel: np.ndarray | None) -> bool:
    """Return True for a centered delta-function convolution kernel."""
    if kernel is None:
        return True
    arr = np.asarray(kernel)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        return False
    expected = np.zeros_like(arr, dtype=float)
    expected[arr.shape[0] // 2, arr.shape[1] // 2] = 1.0
    return bool(np.allclose(arr, expected, rtol=0.0, atol=1e-12))


def _copy_template_overlap(src: "Template", dst: "Template") -> None:
    """Copy ``src.data`` into ``dst.data`` using true parent-image bounds."""
    sx0, sy0 = map(int, src._origin_original_true)
    dx0, dy0 = map(int, dst._origin_original_true)
    sx1 = sx0 + src.data.shape[1]
    sy1 = sy0 + src.data.shape[0]
    dx1 = dx0 + dst.data.shape[1]
    dy1 = dy0 + dst.data.shape[0]

    x0 = max(sx0, dx0)
    y0 = max(sy0, dy0)
    x1 = min(sx1, dx1)
    y1 = min(sy1, dy1)
    if x1 <= x0 or y1 <= y0:
        return

    dst.data[y0 - dy0 : y1 - dy0, x0 - dx0 : x1 - dx0] = src.data[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0]


def scale_wcs_pixel(
    wcs: WCS | None, pixel_scale_factor: float, new_shape: tuple[int, int] | None = None
) -> WCS | None:
    """
    Scale a WCS by a pixel-size factor (>=0), **preserving sky coordinates**.
      pixel_scale_factor > 1  → pixels get larger (downsampling)
      pixel_scale_factor < 1  → pixels get smaller (upsampling)

    cd/cdelt ← cd/cdelt * pixel_scale_factor
    crpix   ← (crpix - 0.5)/pixel_scale_factor + 0.5
    """
    if wcs is None:
        return None
    w2 = deepcopy(wcs)

    f = float(pixel_scale_factor)
    if hasattr(w2.wcs, "cd") and w2.wcs.cd is not None and w2.wcs.cd.size:
        w2.wcs.cd = w2.wcs.cd * f
    else:
        w2.wcs.cdelt = w2.wcs.cdelt * f

    old_crpix = w2.wcs.crpix.copy()
    w2.wcs.crpix = (old_crpix - 0.5) / f + 0.5

    if new_shape is not None:
        try:
            # new_shape is a numpy (ny, nx); pixel_shape would be (nx, ny)
            w2.array_shape = (int(new_shape[0]), int(new_shape[1]))
        except Exception:
            pass

    if getattr(wcs, "sip", None) is not None and Sip is not None:
        # SIP polynomials evaluated relative to their CRPIX (in pixel units):
        # shift SIP CRPIX the same way as WCS CRPIX, and rescale the
        # coefficient of u**p v**q by f**(p + q - 1), since both the offsets
        # it multiplies and the correction it returns are in pixels
        off = old_crpix - w2.wcs.crpix

        def _scaled(c: np.ndarray | None) -> np.ndarray | None:
            if c is None:
                return None
            p, q = np.indices(c.shape)
            return c * f ** (p + q - 1.0)

        w2.sip = Sip(
            _scaled(wcs.sip.a), _scaled(wcs.sip.b), _scaled(wcs.sip.ap), _scaled(wcs.sip.bp),
            wcs.sip.crpix - off,
        )

    w2.wcs.set()
    return w2


# ──────────────────────── main class ─────────────────────────


class AlignedCutout:
    """
    Minimal 2-D cutout that:
      • uses *partial* mode only (zero outside the image)
      • `size` is a **minimum**; actual data may be enlarged by `align`
      • lower-left bound is aligned to a multiple of `align` (per axis)
      • shape is a multiple of `align`
      • stores an adjusted WCS (incl. SIP if present)

    Parameters
    ----------
    data : 2D ndarray
    position : (x, y) float — pixel-center coords
    size : (ny, nx) int or scalar
    align : int >= 1
    copy : bool
    fill_value : float
    wcs : astropy.wcs.WCS (optional)
    """

    def __init__(
        self,
        data: np.ndarray,
        position: tuple[float, float],
        size: tuple[int, int] | int,
        *,
        align: int = 1,
        copy: bool = False,
        fill_value: float | int = 0.0,
        wcs: WCS | None = None,
    ):
        arr = np.asarray(data)
        self.align = int(max(1, align))
        self.shape_input = arr.shape  # (ny, nx)

        x, y = float(position[0]), float(position[1])
        if np.isscalar(size):
            ny = nx = int(size)
        else:
            ny, nx = int(size[0]), int(size[1])

        # aligned bounds in ORIGINAL coords
        x0, x1 = _aligned_bounds_1d(x, nx, self.align)
        y0, y1 = _aligned_bounds_1d(y, ny, self.align)
        h = y1 - y0
        w = x1 - x0

        # overlap with source image
        Y0 = max(0, y0)
        X0 = max(0, x0)
        Y1 = min(arr.shape[0], y1)
        X1 = min(arr.shape[1], x1)

        dy = Y0 - y0
        dx = X0 - x0
        yslice_dst = slice(dy, dy + (Y1 - Y0))
        xslice_dst = slice(dx, dx + (X1 - X0))
        yslice_src = slice(Y0, Y1)
        xslice_src = slice(X0, X1)

        fully_inside = (y0 >= 0) and (x0 >= 0) and (y1 <= arr.shape[0]) and (x1 <= arr.shape[1])

        if not fully_inside or copy:
            out = np.zeros((h, w), dtype=arr.dtype)
            if fill_value != 0:
                out[...] = out.dtype.type(fill_value)
            if (Y1 > Y0) and (X1 > X0):
                out[yslice_dst, xslice_dst] = arr[yslice_src, xslice_src]
            self.data = out
        else:
            self.data = arr[y0:y1, x0:x1]

        self.shape = self.data.shape
        self.input_position_original = (x, y)
        self.input_position_cutout = (x - x0, y - y0)

        self.slices_original = (yslice_src, xslice_src)
        self.slices_cutout = (yslice_dst, xslice_dst)

        self.bbox_original = _bbox_from_slices(self.slices_original)
        self.bbox_cutout = _bbox_from_slices(self.slices_cutout)

        self.origin_original = (self.slices_original[1].start, self.slices_original[0].start)  # (x, y)
        self.origin_cutout = (self.slices_cutout[1].start, self.slices_cutout[0].start)  # (x, y)

        # “true” cutout origin relative to original, including any fill padding
        self._origin_original_true = (
            self.origin_original[0] - self.slices_cutout[1].start,
            self.origin_original[1] - self.slices_cutout[0].start,
        )

        self.position_original = (_round_half_up(x), _round_half_up(y))
        self.position_cutout = (
            _round_half_up(self.input_position_cutout[0]),
            _round_half_up(self.input_position_cutout[1]),
        )

        so, sc = self.slices_original, self.slices_cutout
        self.center_original = (0.5 * (so[1].start + so[1].stop - 1), 0.5 * (so[0].start + so[0].stop - 1))
        self.center_cutout = (0.5 * (sc[1].start + sc[1].stop - 1), 0.5 * (sc[0].start + sc[0].stop - 1))

        # WCS adjusted to the cutout (shift CRPIX, keep SIP consistent)
        if wcs is not None:
            off_xy = np.array(self._origin_original_true, dtype=float)  # (x, y)
            w2 = deepcopy(wcs)
            if getattr(w2, "wcs", None) is not None and getattr(w2.wcs, "crpix", None) is not None:
                w2.wcs.crpix -= off_xy
            try:
                w2.array_shape = self.data.shape
            except Exception:
                pass
            if getattr(wcs, "sip", None) is not None and Sip is not None:
                w2.sip = Sip(wcs.sip.a, wcs.sip.b, wcs.sip.ap, wcs.sip.bp, wcs.sip.crpix - off_xy)
            w2.wcs.set()
            self.wcs = w2
        else:
            self.wcs = None

    # ───────────── array-only helpers (no geometry changes) ─────────────

    def as_block_reduced(self, factor: int, func=np.sum) -> np.ndarray:
        """Return block-reduced self.data by `factor` (trims edges as needed)."""
        if factor < 1 or int(factor) != factor:
            raise ValueError("factor must be a positive integer")
        return _block_reduce(self.data, int(factor), func=func)

    def as_block_replicated(self, factor: int, conserve_sum: bool = True) -> np.ndarray:
        """Return block-replicated self.data by `factor` (nearest upsample)."""
        if factor < 1 or int(factor) != factor:
            raise ValueError("factor must be a positive integer")
        if factor == 1:
            return np.asarray(self.data, dtype=np.float32, order="C")
        return _block_replicate(self.data, int(factor), conserve_sum=conserve_sum)

    # ───────────── geometry-aware resampling (returns new cutouts) ────────────

    def downsample(self, factor: int) -> "AlignedCutout":
        """
        Return a new cutout binned by integer `factor`:
          • flux-conserving (sum)
          • correct position & WCS updates
          • exact only if origin and shape are divisible by `factor`
        """
        f = int(factor)
        if f < 1:
            raise ValueError("factor must be >= 1")
        if f == 1:
            return deepcopy(self)

        H, W = self.shape
        x0, y0 = self.origin_original

        if (x0 % f) or (y0 % f) or (H % f) or (W % f):
            raise ValueError(
                "Downsample requires origin and size divisible by factor "
                f"(origin=({x0},{y0}), shape=({H},{W}), factor={f})."
            )

        data_lo = _block_reduce(self.data, f, func=np.sum)  # float32

        pos_lo = bin_remap(self.input_position_original, f)  # (x, y)
        shape_input_lo = (self.shape_input[0] // f, self.shape_input[1] // f)
        wcs_lo = scale_wcs_pixel(self.wcs, pixel_scale_factor=f, new_shape=shape_input_lo)

        # alignment propagates: new origin = old_origin / f
        align_lo = max(1, self.align // f)

        # build a new cutout on a dummy parent (zeros), then insert data
        dummy = np.zeros(shape_input_lo, dtype=np.float32)
        out = AlignedCutout(dummy, tuple(pos_lo), data_lo.shape, align=align_lo, copy=True, wcs=wcs_lo)
        out.data[...] = data_lo
        return out


class Template(Cutout2D):
    """Cutout-based template storing slice bookkeeping."""

    FLAG_VALID = 0x01  # 0001: Template is valid
    FLAG_CONVOLVED = 0x02  # 0010: Template has been convolved
    FLAG_SUM_ZERO = 0x04  # 0100: Template sum is zero
    FLAG_HAS_NAN = 0x08  # 1000: Template contains NaN values
    #: No support on the weight map of the band being fitted: the template's
    #: weighted L2 norm is below a relative floor, so the band cannot measure
    #: this source at all. Set by :meth:`Templates.prune_outside_weight`, which
    #: then drops the template from that band's fit -- so it appears on the
    #: hi-res template, never on a row of that band's outputs. Per band, unlike
    #: :data:`FLAG_NO_COVERAGE`, which is a property of the detection image and
    #: is therefore the same for every band.
    FLAG_OUTSIDE_WEIGHT = 0x10
    FLAG_SHIFTED = 0x20  # 10 0000: Template has been shifted
    FLAG_DEBLENDED = 0x40  # catalog ``is_deblended`` provenance flag
    FLAG_SATURATED = 0x80  # catalog ``FLAG_SATURATED_<FILTER>`` provenance
    FLAG_PSF_EXTENDED = 0x100  # build scheme blended PSF wings into the template
    FLAG_EXTEND_FAILED = 0x200  # extension attempted but the PSF was unusable
    #: Part of this template's segment falls where the detection band has no
    #: exposure. Set by :meth:`Templates.extract_templates` when a weight map
    #: is given; a source whose *position* is uncovered gets no template at
    #: all, so this marks the partial case -- the flux is measured over the
    #: covered pixels only and is a lower limit on the segment's light.
    FLAG_NO_COVERAGE = 0x400

    #: Size of a native pixel in template pixels when ``data`` is block-replicated
    #: (:meth:`project_to_block_replicated_grid`), else 1.
    _block_factor: int = 1

    def __init__(
        self,
        data: np.ndarray,
        position: tuple[float, float],
        size: tuple[int, int],
        label: int | None = None,
        copy: bool = True,
        wcs: WCS | None = None,
        **kwargs,
    ) -> None:
        # wcs is not passed on: Cutout2D would copy it for every template (see `wcs`)
        super().__init__(data, position, size, mode="partial", fill_value=0.0, copy=copy, **kwargs)
        # do not allow writing into a view
        #        if not copy:
        #            self.data.flags.writeable = False

        # basic metadata
        # Store the original data reference
        #        self.base_data = data.copy()

        self.is_dirty = False  # flag to track if data needs to be updated
        # @@@ bug in Cutout2D: shape_input is not set correctly
        self.shape_input = data.shape
        self.shape_original = data.shape
        self.wcs_original = wcs

        # logical
        self.id = label
        self.id_parent = label  # @@@ this is redundant -> remove
        self.id_scene = 1
        self.deblend_parent_label: int | None = None
        self.deblend_nchildren: int = 1
        self.name = "main"  # component name
        # Diagnostic flags (bitwise)

        self.flag = 0  # bitwise flag for diagnostics
        # Saturated-star group id from the catalog FLAG_SATURATED_* column
        # (the lowest flagged segment id of the star; 0 = not saturated).
        # Templates sharing a group id are fit together in one scene.
        self.sat_group: int = 0
        self.flag |= Template.FLAG_VALID
        self.is_star: bool = False  # set by pipeline from catalog flag_star

        # encircled energy of the low-res PSF stamp at this position, set by
        # convolve_templates.  NaN until then, so an unset value fails loudly
        # rather than silently applying no correction.
        self.ee_psf_lo: float = np.nan
        # sum(data) recorded AFTER the final unit-sum renormalization, so it is
        # 1.0 for any nonzero template and 0.0 for a zero-sum one (NaN when
        # neither extraction nor wing extension ran).  Wing flux withheld from
        # neighbouring segments is reported by extension_blocked_sum instead.
        # Not applied to the fluxes; flux * ee_tmpl has the right sum for a blend
        # of point sources (docs/templates.md, "Normalization order").
        self.ee_tmpl: float = np.nan

        # flux
        self.flux = 0.0
        self.err = 0.0
        self.err_pred = 0.0  # predicted error from weight map and profile
        self.at_bound = False  # flux held at the lower bound of the solve
        self.wnorm = 0.0  # weighted norm of the template d * w * d

        # build/extension provenance
        # Sum of the template before the unit-sum normalisation, so the
        # detection-band flux a template implies stays reconstructable
        # (``template_norm * data == composite``).
        self.template_norm: float = 0.0
        self.extension_mode: str = "none"
        # Per-source bookkeeping from an alternative build scheme
        # (:mod:`mophongo.template_schemes`); empty for ``extend_mode='default'``.
        self.extend_info: dict[str, float] = {}

        # astrometry
        # record shift from original position here
        # this is the intended shift from base_data to data
        self.to_shift = np.array([0.0, 0.0], dtype=float)  # impending shift
        self.shifted = np.array([0.0, 0.0], dtype=float)  # accumulated shift
        # Weight this template carried as an astrometric anchor in the last
        # solve, from `FitConfig.astrom_robust`; 1.0 when the robust pass is
        # off, did not run, or found nothing to downweight, and 0.0 for a
        # rejected anchor. Diagnostic only -- the fit reads it from the
        # weights array, not from here.
        self.astrom_weight: float = 1.0

    def __deepcopy__(self, memo: dict) -> "Template":
        """Deep copy that shares the parent-image WCS instead of duplicating it.

        ``wcs_original`` is the WCS of the mosaic the cutout was taken from:
        one object for the entire template set, and read-only everywhere it is
        used (sky lookups, and as the parent WCS handed to a reprojection). The
        default deepcopy gives every copied template its own, which costs about
        10 kB per template next to a 40 kB stamp -- 1.3 GB for one copied set
        on a MINERVA field.
        """
        if self.wcs_original is not None:
            memo.setdefault(id(self.wcs_original), self.wcs_original)
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            setattr(new, key, deepcopy(value, memo))
        return new

    @property
    def wcs(self) -> WCS | None:
        """WCS of the cutout, made from ``wcs_original`` when it is read.

        The fit reads the parent's WCS only; a stored copy costs 9 kB per template.
        """
        parent = self.__dict__.get("wcs_original")
        if self._wcs is not None or parent is None:
            return self._wcs
        out = deepcopy(parent)
        out.wcs.crpix -= self._origin_original_true
        out.array_shape = self.shape
        if parent.sip is not None:
            crpix = parent.sip.crpix - self._origin_original_true
            out.sip = Sip(parent.sip.a, parent.sip.b, parent.sip.ap, parent.sip.bp, crpix)
        return out

    @wcs.setter
    def wcs(self, value: WCS | None) -> None:
        self._wcs = value

    @property
    def is_deblended(self) -> bool:
        """Whether this template comes from a deblended catalog child."""
        return bool(self.flag & Template.FLAG_DEBLENDED)

    @is_deblended.setter
    def is_deblended(self, value: bool) -> None:
        if value:
            self.flag |= Template.FLAG_DEBLENDED
        else:
            self.flag &= ~Template.FLAG_DEBLENDED

    @property
    def is_saturated(self) -> bool:
        """Whether this template represents a saturated/repaired source.

        Set from a catalog ``FLAG_SATURATED_<FILTER>`` column. The scene
        builder forces saturated templates into their own scene so the
        large PSF wings do not contaminate neighbouring flux solutions.
        """
        return bool(self.flag & Template.FLAG_SATURATED)

    @is_saturated.setter
    def is_saturated(self, value: bool) -> None:
        if value:
            self.flag |= Template.FLAG_SATURATED
        else:
            self.flag &= ~Template.FLAG_SATURATED

    @property
    def bbox(self) -> tuple[int, int, int, int]:  # pragma: no cover - simple alias
        (ymin, ymax), (xmin, xmax) = self.bbox_original
        return int(ymin), int(ymax), int(xmin), int(xmax)

    #: Every non-geometry metadata attribute a Template carries. Resampling
    #: and reshaping operations must copy ALL of them: a hand-picked subset
    #: rots as attributes are added (ee_psf_lo was silently dropped by
    #: project_to_block_replicated_grid for months — the 2026-08-10 audit's
    #: headline bug). Geometry (slices/positions/wcs) is deliberately absent:
    #: the reshaping operation itself defines it.
    _META_ATTRS = (
        "id", "id_parent", "id_scene", "name", "flag",
        "deblend_parent_label", "deblend_nchildren", "is_star", "sat_group",
        "ee_psf_lo", "ee_tmpl", "template_norm",
        "flux", "err", "err_pred", "at_bound", "wnorm",
        "extension_mode", "extension_skip_reason", "extension_psf_sum",
        "extension_psf_throughput", "extension_core_sum",
        "extension_pre_norm_sum", "extension_filled_sum",
        "extension_filled_fraction", "extension_blocked_sum",
        "extension_sigma_pix", "extension_score",
    )

    def copy_meta_to(self, other: "Template") -> "Template":
        """Copy all metadata in :data:`_META_ATTRS` (plus shift vectors) onto
        ``other``, skipping attributes this template does not carry."""
        for attr in self._META_ATTRS:
            if hasattr(self, attr):
                setattr(other, attr, getattr(self, attr))
        other.to_shift = np.array(self.to_shift, dtype=float, copy=True)
        other.shifted = np.array(self.shifted, dtype=float, copy=True)
        return other

    @classmethod
    def from_stamp(
        cls,
        data: np.ndarray,
        origin: tuple[int, int],
        input_position_original: tuple[float, float],
        shape_original: tuple[int, int],
        *,
        wcs: WCS | None = None,
        label: int | None = None,
        parent_image: np.ndarray | None = None,
    ) -> "Template":
        """Rebuild a template from stored stamp pixels and geometry.

        Inverse of the stamp serialization in ``pipeline.write_stamps``:
        ``origin`` is the original-grid pixel (x, y) of ``data[0, 0]``
        (``_origin_original_true``, may be negative for padded cutouts) and
        ``shape_original`` the full image shape the cutout belongs to, which
        sets the clipped ``slices_original``/``slices_cutout`` pair.

        Args:
            data: Stamp pixels, shape ``(ny, nx)``.
            origin: Original-grid pixel (x, y) of ``data[0, 0]``.
            input_position_original: Source position (x, y) on the original grid.
            shape_original: Shape of the full parent image.
            wcs: WCS of the full parent image.
            label: Source id.
            parent_image: Optional zero array of ``shape_original`` reused
                across calls to avoid per-source allocations.

        Returns:
            Template with the same geometry the stamp was written from.
        """
        ny, nx = data.shape
        x0, y0 = (int(v) for v in origin)
        if parent_image is None:
            parent_image = np.zeros(shape_original, dtype=data.dtype)
        # position chosen so the aligned bounds land exactly on origin:
        # ceil((x0 + nx/2) - nx/2) == x0
        tmpl = cls(
            parent_image,
            position=(x0 + nx / 2.0, y0 + ny / 2.0),
            size=(ny, nx),
            wcs=wcs,
            label=label,
            copy=False,
        )
        tmpl.data = np.array(data, copy=True)
        x, y = (float(v) for v in input_position_original)
        tmpl.input_position_original = (x, y)
        tmpl.position_original = (_round_half_up(x), _round_half_up(y))
        tmpl.input_position_cutout = (x - x0, y - y0)
        tmpl.position_cutout = (
            _round_half_up(tmpl.input_position_cutout[0]),
            _round_half_up(tmpl.input_position_cutout[1]),
        )
        return tmpl

    def pad(
        self,
        padding: Tuple[int, int],
        original_shape: Tuple[int, int],
        *,
        image: np.ndarray | None = None,
        inplace=False,
    ) -> "Template":
        """Create a new Template with padding, maintaining correct original coordinates."""

        # force padding to be even, otherwise unpredictable behavior for cutout
        ony, onx = padding[0] // 2, padding[1] // 2
        ny, nx = self.data.shape

        # Create new Template directly from the original array reference
        # This ensures all coordinates remain consistent with the true original
        if image is None:
            image = np.zeros(self.shape_input, dtype=self.data.dtype)

        new_template = Template(
            data=image,
            position=self.input_position_original,
            size=(ny + ony * 2, nx + onx * 2),
            wcs=self.wcs_original,
            label=self.id,
        )

        # Now place the old data in our padded version
        new_template.data[...] = 0
        _copy_template_overlap(self, new_template)
        # padding changes the geometry only; keep flux, EE, flags, groups
        self.copy_meta_to(new_template)

        # if inplace is True, update the current instance
        if inplace:
            # overwrite the current attributes with the new one
            self.__dict__.update(new_template.__dict__)
            return self

        return new_template

    def gradients(self) -> tuple[np.ndarray, np.ndarray]:
        """Derivatives ``(d/dx, d/dy)`` of ``data`` for a move of the source.

        For a template on native-pixel blocks these are the block means of the
        gradient of the shifted stamp from before the projection. The gradient
        of the block-replicated pixels themselves is zero inside a block and
        steep at its edges: its square sum is about ``factor / 2`` too high.
        """
        f = self._block_factor
        if f == 1:
            gy, gx = np.gradient(self.data.astype(float))
            return gx, gy
        if "_data_unshifted" not in self.__dict__:
            raise RuntimeError(
                f"the pre-shift pixels of template {self.id} were released; "
                "rebuild the template before fitting a shift"
            )
        stamp = self._data_unshifted
        if np.any(self.shifted):
            stamp = _shift_stamp(stamp, self.shifted)
        gy, gx = np.gradient(stamp.astype(float))
        return _project_blocks(gx, f), _project_blocks(gy, f)

    # ------------------------------------------------------------------
    # centred, even-padding convolution
    # ------------------------------------------------------------------
    def convolve_cutout(
        self, kernel: np.ndarray, *, parent_image: np.ndarray | None = None, preserve_dtype: bool = True
    ) -> "Template":
        """
        Convolve *this* template with a centred ``kernel`` **and return a new
        `Template` that already has the correct, larger geometry**.

        The routine guarantees that the padding applied to the original
        cut-out is **even** – i.e. an integer number of pixels *on both
        sides* – which avoids the odd-size artefacts you saw earlier.

        Parameters
        ----------
        kernel
            2-D, centred convolution kernel.
        parent_image
            Reference to the *full* parent image.  If ``None`` a tiny dummy
            array of zeros (same dtype) is created just to satisfy Cutout2D.
            It is **never** copied, so the memory cost is negligible.
        preserve_dtype
            Cast the result back to ``self.data.dtype`` (default) instead of
            keeping the float64 that `fftconvolve` returns.

        Returns
        -------
        Template
            A *new* template whose ``data`` attribute contains the full
            convolution result and whose spatial metadata (WCS, slices, …)
            is already consistent with the enlarged size.
        """
        # 1. --- full convolution -------------------------------------------------
        full = fftconvolve(self.data, kernel, mode="full")
        if preserve_dtype:
            full = full.astype(self.data.dtype, copy=False)

        ny, nx = full.shape

        if parent_image is None:
            # a 1-byte dummy is enough – Cutout2D only keeps a *view*
            parent_image = np.zeros(self.shape_input, dtype=self.data.dtype)

        # 2. make *sure* the new cut-out is large enough -----------------------
        #     If ny or nx is odd, add 1 so it becomes even (keeps later padding
        #     code happy) *and* ≥ full.shape.
        ny_even = ny if ny % 2 == 0 else ny + 1
        nx_even = nx if nx % 2 == 0 else nx + 1

        origin_x = int(self._origin_original_true[0]) - int(kernel.shape[1] // 2)
        origin_y = int(self._origin_original_true[1]) - int(kernel.shape[0] // 2)
        center_x = origin_x + 0.5 * (nx_even - 1)
        center_y = origin_y + 0.5 * (ny_even - 1)

        # # --------- 3. build a fresh Cutout2D --------------------------------
        new_cut = Template(
            parent_image,  # original full image reference
            position=(center_x, center_y),  # note (x, y)
            size=(ny_even, nx_even),  # (ny, nx)
            # the parent WCS, not self.wcs: self.wcs is this cutout's WCS
            # (parent CRPIX shifted by the stamp origin), so feeding it back
            # in as a parent shifts the new template's world coordinates by
            # that origin again -- hundreds of arcsec, and the PSF region
            # lookup in convolve_templates reads exactly this WCS
            wcs=self.wcs_original,
            label=self.id,
            copy=False,  # do not copy the data, we are replacing later
        )

        # copy the convolution result into the enlarged cut-out
        # account for the extra pixel
        # 4.  centre `full` inside the (possibly larger) even array -------------
        true_origin_x, true_origin_y = map(int, new_cut._origin_original_true)
        x0 = origin_x - true_origin_x
        y0 = origin_y - true_origin_y
        data = np.zeros(new_cut.data.shape, dtype=self.data.dtype)
        data[y0 : y0 + ny, x0 : x0 + nx] = full
        new_cut.data = data
        new_cut.input_position_original = self.input_position_original
        new_cut.position_original = self.position_original
        new_cut.input_position_cutout = (
            float(self.input_position_original[0]) - true_origin_x,
            float(self.input_position_original[1]) - true_origin_y,
        )
        new_cut.position_cutout = (
            _round_half_up(new_cut.input_position_cutout[0]),
            _round_half_up(new_cut.input_position_cutout[1]),
        )
        #        new_cut.base_data = data  # also store it in base data
        self.copy_meta_to(new_cut)
        new_cut.flag = self.flag | Template.FLAG_CONVOLVED

        return new_cut



    # verified for k=2,4 for sizes 4-16
    def downsample(self, k: int, image: np.ndarray | None = None, wcs_lo: WCS | None = None) -> "Template":
        """
        Flux-conserving k× downsample aligned to the global hi-res grid.
        Handles negative origins, preserves center-of-pixel convention.
        """
        from copy import deepcopy

        if k == 1:
            return deepcopy(self)

        H, W = self.data.shape

        # Global lower-left of this cutout (integer pixel indices, can be negative)
        # Cutout2D uses (x, y); ensure we keep that order consistent
        x0_hi, y0_hi = map(int, self._origin_original_true)

        # Phase to reach the next k-aligned boundary *inside* this cutout
        dx = (-x0_hi) % k
        dy = (-y0_hi) % k

        # Low-res size from the remaining pixels after phase adjustment
        hlo = H // k
        wlo = W // k
        if hlo <= 0 or wlo <= 0:
            raise ValueError("Cutout too small to downsample with current k/phase.")

        # A non-zero phase shortens the k-aligned block, so the trailing low-res
        # row/column stays zero and that flux is dropped.  Exact only when the
        # origin is k-aligned (see AlignedCutout.downsample, which refuses).
        if (H - dy) // k < hlo or (W - dx) // k < wlo:
            logger.warning(
                "template %s: origin (%d, %d) is not aligned to k=%d; trailing "
                "row/column of the downsampled cutout is zero-filled and its flux "
                "is lost. Use multi_resolution_method='upsample' for exact "
                "block alignment.",
                self.id,
                x0_hi,
                y0_hi,
                k,
            )

        # Hi-res block aligned to k×k boundaries
        hi_aligned = self.data[dy : dy + hlo * k, dx : dx + wlo * k]
        # Flux-conserving reduction
        lo_block = block_reduce(hi_aligned, k, func=np.sum)

        # print(hlo, wlo, k, lo_block.shape, hi_aligned.shape)

        # Map the *center* correctly
        x_lo, y_lo = bin_remap(self.input_position_original, k)
        shape_input = np.array(self.shape_input) // k

        if image is None:
            # the stamp's own width: np.zeros defaults to float64, and this
            # parent buffer sets the dtype of every downsampled stamp built
            # on it. block_reduce preserves float32, so this was the only
            # reason the downsample path produced float64 stamps.
            image = np.zeros(shape_input, dtype=self.data.dtype)
        # Build the low-res Template on the block that was summed: its origin
        # is the low-res pixel of the first k-aligned hi-res pixel. Deriving
        # the bounds from the remapped center put the stamp one low-res pixel
        # low for odd hi-res origins.
        ly, lx = lo_block.shape
        data_lo = np.zeros((hlo, wlo), dtype=self.data.dtype)
        data_lo[:ly, :lx] = lo_block
        low = Template.from_stamp(
            data_lo,
            ((x0_hi + dx) // k, (y0_hi + dy) // k),
            (x_lo, y_lo),
            tuple(shape_input),
            wcs=wcs_lo,
            label=self.id,
            parent_image=image,
        )
        # print(wlo, hlo, low.shape)
        # print(dx, dy, ly, lx)

        # all metadata (flags, EE corrections, fit state) must survive
        # resampling; see _META_ATTRS
        self.copy_meta_to(low)
        return low

    def project_to_block_replicated_grid(
        self, factor: int, *, parent_image: np.ndarray | None = None, preserve_dtype: bool = True
    ) -> "Template":
        """Project this template onto a globally aligned block-replicated grid.

        The upsampled low-resolution fitting path represents each native image
        pixel as a constant ``factor x factor`` block.  A convolved template
        fitted on that grid must live in the same pixel basis; otherwise the
        residual depends on the source phase inside the native pixel.  This
        method integrates the template over global native-pixel blocks and
        then replicates those block sums back to the high-resolution grid.

        The result keeps the pixels from before the projection, because
        :meth:`Templates.apply_template_shifts` must move those and project
        again: block-replicated pixels cannot be moved by part of a block.
        """
        f = int(factor)
        if f < 1:
            raise ValueError("factor must be >= 1")
        if f == 1:
            return deepcopy(self)

        x0, y0 = map(int, self._origin_original_true)
        h, w = self.data.shape
        x1 = x0 + w
        y1 = y0 + h
        ax0 = (x0 // f) * f
        ay0 = (y0 // f) * f
        ax1 = ((x1 + f - 1) // f) * f
        ay1 = ((y1 + f - 1) // f) * f
        aw = ax1 - ax0
        ah = ay1 - ay0

        # stay at the stamp's width: this pads, block-reduces and repeats,
        # then casts straight back to self.data.dtype below -- a float64
        # round trip for each of 138,610 templates on the upsample path
        padded = np.zeros((ah, aw), dtype=self.data.dtype)
        py = y0 - ay0
        px = x0 - ax0
        padded[py : py + h, px : px + w] = self.data

        projected = _project_blocks(padded, f)
        if preserve_dtype:
            projected = projected.astype(self.data.dtype, copy=False)

        if parent_image is None:
            parent_image = np.zeros(self.shape_input, dtype=self.data.dtype)

        center_x = ax0 + 0.5 * (aw - 1)
        center_y = ay0 + 0.5 * (ah - 1)
        out = Template(
            parent_image,
            position=(center_x, center_y),
            size=(ah, aw),
            wcs=self.wcs_original,  # the parent WCS, not this cutout's
            label=self.id,
            copy=False,
        )
        out.data = projected
        out._data_unshifted = padded
        out._block_factor = f
        out.input_position_original = self.input_position_original
        out.position_original = self.position_original
        true_origin_x, true_origin_y = map(int, out._origin_original_true)
        out.input_position_cutout = (
            float(self.input_position_original[0]) - true_origin_x,
            float(self.input_position_original[1]) - true_origin_y,
        )
        out.position_cutout = (
            _round_half_up(out.input_position_cutout[0]),
            _round_half_up(out.input_position_cutout[1]),
        )
        # all metadata (flags, EE corrections, fit state) must survive
        # projection; dropping ee_psf_lo here silently reverted every source
        # to the filter-mean EE fallback (2026-08-10 audit)
        self.copy_meta_to(out)
        return out


class Templates:
    """Container for source templates."""

    min_size = 8  # minimum size of a template in pixels

    def __init__(self) -> None:
        self._templates: List[Template] = []
        # dilated segmentation map recorded by extract_templates; used by
        # extend_with_psf to restrict wing filling to background pixels and by
        # the 'wren' build scheme to build its ownership map
        self.segmap: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._templates)

    def __getitem__(self, idx: int) -> Template:
        return self._templates[idx]

    def __iter__(self) -> Iterator[Template]:
        return iter(self._templates)

    def add_component(
        self, parent: Template, data: np.ndarray, component: str, **kwargs: Any
    ) -> Template | None:
        """Clone ``parent`` and append a new component template.

        Parameters
        ----------
        parent
            The template providing spatial metadata.
        data
            Pixel data for the new component. Must match the shape of
            ``parent.data``.
        component
            Informational tag describing the component type.
        **kwargs
            Additional attributes to set on the cloned template.

        Returns
        -------
        Template | None
            The newly created template or ``None`` if the component was
            discarded due to high similarity with ``parent``.
        """

        arr_parent = parent.data[parent.slices_cutout]
        arr_new = data[parent.slices_cutout]
        norm_p = np.linalg.norm(arr_parent.ravel())
        norm_n = np.linalg.norm(arr_new.ravel())
        if norm_p > 0 and norm_n > 0:
            corr = float(np.dot(arr_parent.ravel(), arr_new.ravel()) / (norm_p * norm_n))
            if corr > 0.999:
                logger.info(
                    "Skipping component %s for source %s due to high similarity (%.3f)",
                    component,
                    parent.id,
                    corr,
                )
                return None

        tmpl = deepcopy(parent)
        tmpl.data = data
        tmpl.component = component
        tmpl.id_parent = parent.id_parent or parent.id
        for key, val in kwargs.items():
            setattr(tmpl, key, val)

        self._templates.append(tmpl)
        return tmpl

    @classmethod
    def from_image(
        cls,
        hires_image: np.ndarray,
        segmap: np.ndarray,
        positions: Iterable[Tuple[float, float]],
        kernel: np.ndarray | None = None,
        extension: np.ndarray | str | None = None,  # 'psf', 'wings', 'both', None
        wcs: WCS | None = None,
    ) -> "Templates":
        """Extract templates and optionally convolve them in one call.

        Convenience constructor: runs :meth:`extract_templates` with
        ``extend_mode='none'`` and, when ``kernel`` is given, applies
        :meth:`convolve_templates` with ``inplace=True``, so the stored
        templates are the convolved ones.

        Parameters
        ----------
        hires_image
            High-resolution detection image.
        segmap
            Segmentation map on the same grid; each pixel belongs to at most
            one source label.
        positions
            Source positions as ``(x, y)`` pixel coordinates.
        kernel
            PSF-matching kernel at the template resolution. ``None`` skips
            the convolution step.
        extension
            Accepted but currently unused. To build extended templates, call
            :meth:`extract_templates` with an ``extend_mode``, or apply
            :meth:`extend_with_psf` / :meth:`extend_with_psf_model` after
            extraction.
        wcs
            WCS of the high-resolution image.
        """
        obj = cls()
        obj.wcs = wcs

        # Step 1: Extract raw cutouts
        obj.extract_templates(hires_image, segmap, positions, wcs=wcs)

        # if type(extension) == np.ndarray:
        # Extend templates with PSF wings
        # obj.extend_with_psf(extension, inplace=True)

        # Step 2: Convolve with kernel (includes padding)
        if kernel is not None:
            obj.convolve_templates(kernel, inplace=True)

        return obj

    @classmethod
    def from_cutout_models(
        cls,
        cutouts: Iterable[np.ndarray],
        positions: Iterable[Tuple[float, float]],
        ids: Iterable[int],
        *,
        original_shape: tuple[int, int],
        wcs: WCS | None = None,
        normalize: bool = False,
    ) -> "Templates":
        """Build templates from precomputed source-model cutouts.

        This bypasses segmentation/template extraction while preserving the
        normal :class:`Template` geometry used by the fitter. Cutouts are
        interpreted as per-unit-flux models unless ``normalize`` is requested.
        """
        obj = cls()
        obj.original_shape = tuple(original_shape)
        obj.wcs = wcs
        parent = np.zeros(obj.original_shape, dtype=np.float32)
        templates: list[Template] = []
        for cutout, pos, obj_id in zip(cutouts, positions, ids):
            arr = np.asarray(cutout, dtype=np.float32)
            tmpl = Template(parent, pos, arr.shape, wcs=wcs, label=int(obj_id), copy=True)
            tmpl.data = np.zeros_like(tmpl.data, dtype=np.float32)
            if tmpl.data.shape != arr.shape:
                raise ValueError(
                    f"cutout shape {arr.shape} does not match template shape {tmpl.data.shape}"
                )
            tmpl.data[:] = arr
            if normalize:
                total = float(tmpl.data.sum())
                if total != 0.0:
                    tmpl.data /= total
                else:
                    tmpl.flag |= Template.FLAG_SUM_ZERO
            elif float(np.sum(np.abs(tmpl.data))) == 0.0:
                tmpl.flag |= Template.FLAG_SUM_ZERO
            templates.append(tmpl)
        obj._templates = templates
        return obj

    # ------------------------------------------------------------
    # static helpers
    # ------------------------------------------------------------
    @staticmethod
    def apply_template_shifts(templates: Sequence[Template], min_step: float = 1e-2) -> None:
        """Apply stored ``shift`` values to templates in-place.

        Parameters
        ----------
        templates:
            Sequence of :class:`~mophongo.templates.Template` objects whose
            ``shift`` attribute encodes the ``(dx, dy)`` offset to apply.
        min_step:
            Skip a template whose offset is below this on both axes, in pixels.
        Sign convention:
        Let (dx, dy) be the image→template correction predicted by astrometry,
        i.e. “shift the image by (dx,dy) to match the template.”
        When applied to template, we must shift the template by (-dx,-dy).
        And scipy.ndimage.shift takes shifts in (axis0, axis1) = (y, x) order.
        """
        for tmpl in templates:
            #            if not tmpl.is_dirty:  # skip if shift was already applied
            #                continue

            dx, dy = map(float, tmpl.to_shift)
            if abs(dx) < min_step and abs(dy) < min_step:
                continue

            # Interpolate from the ORIGINAL template data with the accumulated
            # total shift. Re-shifting already-shifted data applies the cubic
            # spline smoothing once per iteration; scenes that need several
            # astrometric passes then fit progressively blurred templates,
            # which biases the linearized shift estimator and stalls
            # convergence short of the true offset. For a template on native-pixel
            # blocks the original is the stamp from before the projection: the
            # source moves under the native pixels, so shift first, then project.
            base = getattr(tmpl, "_data_unshifted", None)
            if base is None:
                if tmpl.flag & Template.FLAG_SHIFTED or tmpl._block_factor > 1:
                    # the pre-shift pixels were released after the solve (see
                    # Pipeline.run); shifting from tmpl.data would resample
                    # already-resampled data, the exact failure this cache
                    # exists to prevent
                    raise RuntimeError(
                        f"the pre-shift pixels of template {tmpl.id} were "
                        "released; rebuild the template before shifting it"
                    )
                # no copy: tmpl.data is rebound to the shifted array below, so
                # this reference is what keeps the original alive
                base = tmpl.data
                tmpl._data_unshifted = base
            total_dx = float(tmpl.shifted[0]) + dx
            total_dy = float(tmpl.shifted[1]) + dy
            # sign convention: the template is resampled by +(dx, dy), moving
            # its light in the same direction as the measured offset
            tmpl.data = _shift_stamp(tmpl._data_unshifted, (total_dx, total_dy))
            if tmpl._block_factor > 1:
                tmpl.data = _project_blocks(tmpl.data, tmpl._block_factor)
            tmpl.shifted[:] = [total_dx, total_dy]
            tmpl.to_shift[:] = 0.0
            tmpl.flag |= Template.FLAG_SHIFTED  # mark as shifted


    @staticmethod
    def quick_flux(templates: List[Template], image: np.ndarray) -> np.ndarray:
        """Return quick flux estimates based on template data and image."""
        flux = np.zeros(len(templates), dtype=float)
        for i, tmpl in enumerate(templates):
            tt = tmpl.data[tmpl.slices_cutout]
            img = image[tmpl.slices_original]
            ttsqs = np.sum(tt**2)
            flux[i] = np.sum(img * tt) / ttsqs if ttsqs > 0 else 0.0
            tmpl.flux = flux[i]  # Store quick flux in the template for later use
        return flux

    @staticmethod
    def _psf_for_template(tmpl: Template, psf: np.ndarray | PSFRegionMap) -> np.ndarray:
        """Return the PSF array appropriate for ``tmpl``."""
        if isinstance(psf, PSFRegionMap):
            x, y = tmpl.input_position_original
            w_lookup = tmpl.wcs_original if tmpl.wcs_original is not None else None
            if w_lookup is not None:
                ra, dec = w_lookup.wcs_pix2world(x, y, 0)
            elif tmpl.wcs is not None:
                ra, dec = tmpl.wcs.wcs_pix2world(*tmpl.input_position_cutout, 0)
            else:
                ra, dec = x, y
            arr = psf.get_psf(ra, dec)
            if arr is None:
                raise ValueError(f"No PSF found at position ({ra}, {dec})")
        else:
            arr = psf
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or not np.any(np.isfinite(arr)):
            raise ValueError("PSF must be a finite 2-D array")
        return arr

    @staticmethod
    def _psf_shape_for_template(tmpl: Template, psf: np.ndarray | PSFRegionMap) -> tuple[np.ndarray, float]:
        """Return a unit-sum PSF shape and its native finite-stamp throughput.

        The fitting pipeline uses PSFs as morphology bases because extracted
        templates are normalized to unit sum. Keep the native finite-stamp sum
        only as throughput metadata; do not let it change the template shape.
        """
        arr = Templates._psf_for_template(tmpl, psf)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        total = float(arr.sum())
        if total <= 0.0 or not np.isfinite(total):
            raise ValueError("PSF has zero or non-finite finite-stamp throughput")
        return arr / total, total

    @staticmethod
    def _local_centroid(arr: np.ndarray, radius: int = 5) -> tuple[float, float]:
        """Centroid a compact PSF core, returning ``(x, y)`` pixel coordinates."""
        from photutils.centroids import centroid_com

        py, px = np.unravel_index(np.nanargmax(arr), arr.shape)
        y0, y1 = max(0, py - radius), min(arr.shape[0], py + radius + 1)
        x0, x1 = max(0, px - radius), min(arr.shape[1], px + radius + 1)
        cx_sub, cy_sub = centroid_com(arr[y0:y1, x0:x1])
        if np.isfinite(cx_sub) and np.isfinite(cy_sub):
            return float(x0 + cx_sub), float(y0 + cy_sub)
        return float(px), float(py)

    @staticmethod
    def _sample_psf_on_template(tmpl: Template, psf: np.ndarray) -> np.ndarray:
        """Sample ``psf`` onto ``tmpl`` without changing the template geometry."""
        from scipy.ndimage import map_coordinates

        psf = np.asarray(psf, dtype=float)
        finite = np.isfinite(psf)
        if not np.all(finite):
            psf = np.where(finite, psf, 0.0)
        cx, cy = Templates._local_centroid(psf)
        yy, xx = np.indices(tmpl.data.shape, dtype=float)
        coords = np.array(
            [cy + yy - float(tmpl.input_position_cutout[1]), cx + xx - float(tmpl.input_position_cutout[0])]
        )
        stamp = map_coordinates(psf, coords, order=3, mode="constant", cval=0.0)
        stamp = np.where(np.isfinite(stamp), stamp, 0.0)
        stamp[stamp < 0] = 0.0
        total = float(stamp.sum())
        if total > 0:
            stamp /= total
        return stamp

    @staticmethod
    def _resize_template(tmpl: Template, shape: tuple[int, int]) -> Template:
        """Return ``tmpl`` on a larger same-centre cutout, preserving metadata."""
        ny, nx = int(shape[0]), int(shape[1])
        if ny < tmpl.data.shape[0] or nx < tmpl.data.shape[1]:
            raise ValueError("resized template shape must contain the input template")
        if ny == tmpl.data.shape[0] and nx == tmpl.data.shape[1]:
            return deepcopy(tmpl)

        parent_image = np.zeros(tmpl.shape_input, dtype=tmpl.data.dtype)
        out = Template(
            parent_image,
            tmpl.input_position_original,
            (ny, nx),
            wcs=tmpl.wcs_original,
            label=tmpl.id,
            copy=False,
        )
        out.data = np.zeros(out.data.shape, dtype=tmpl.data.dtype)
        _copy_template_overlap(tmpl, out)
        out.input_position_original = tmpl.input_position_original
        out.position_original = tmpl.position_original
        # all metadata (sat_group, is_star, EE, extension fields, fit state);
        # see _META_ATTRS
        tmpl.copy_meta_to(out)
        return out

    def extend_with_psf_model(
        self,
        psf: np.ndarray | PSFRegionMap,
        *,
        gaussian_sigmas: Sequence[float] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        target_shape: tuple[int, int] | None = None,
        mode: str = "wings",
        skip_deblended: bool = False,
        inplace: bool = False,
    ) -> list[Template]:
        """Complete missing template support outside the segment footprint.

        The extracted template pixels are treated as the authoritative source
        morphology inside the segmentation footprint.  Outside that footprint,
        this method adds the best-fitting PSF-convolved circular Gaussian wing
        model, scaled only from the segment pixels.  ``mode='model'`` replaces
        the full template by the best-fitting model; ``mode='wings'`` keeps the
        extracted segment pixels and fills only the missing support.
        """
        if mode not in {"wings", "model"}:
            raise ValueError("mode must be 'wings' or 'model'")
        if not self._templates:
            raise ValueError("No templates to extend. Run extract_templates first.")

        sigma_grid = tuple(float(s) for s in gaussian_sigmas)
        if not sigma_grid:
            raise ValueError("gaussian_sigmas must contain at least one value")
        if any(s < 0 for s in sigma_grid):
            raise ValueError("gaussian_sigmas must be non-negative")

        from scipy.ndimage import gaussian_filter

        completed: list[Template] = []
        for tmpl in tqdm(self._templates, desc="Extending templates"):
            if skip_deblended and tmpl.is_deblended:
                skipped = deepcopy(tmpl)
                skipped.extension_mode = "none"
                skipped.extension_skip_reason = "is_deblended"
                completed.append(skipped)
                continue

            psf_arr, psf_throughput = Templates._psf_shape_for_template(tmpl, psf)
            ny = max(tmpl.data.shape[0], psf_arr.shape[0])
            nx = max(tmpl.data.shape[1], psf_arr.shape[1])
            if target_shape is not None:
                ny = max(ny, int(target_shape[0]))
                nx = max(nx, int(target_shape[1]))
            if ny % 2:
                ny += 1
            if nx % 2:
                nx += 1
            expanded = Templates._resize_template(tmpl, (ny, nx))
            segment_mask = expanded.data != 0
            if not np.any(segment_mask):
                expanded.flag |= Template.FLAG_SUM_ZERO
                completed.append(expanded)
                continue

            data_seg = np.asarray(expanded.data[segment_mask], dtype=float)
            best_model = None
            best_scale = 0.0
            best_sigma = np.nan
            best_score = np.inf
            for sigma in sigma_grid:
                model_psf = psf_arr
                if sigma > 0:
                    model_psf = gaussian_filter(
                        psf_arr, sigma=sigma, mode="constant", cval=0.0, truncate=6.0
                    )
                model = Templates._sample_psf_on_template(expanded, model_psf)
                model_seg = model[segment_mask]
                denom = float(np.dot(model_seg, model_seg))
                if denom <= 0:
                    continue
                scale = float(np.dot(data_seg, model_seg) / denom)
                if scale < 0:
                    scale = 0.0
                resid = data_seg - scale * model_seg
                score = float(np.dot(resid, resid))
                if score < best_score:
                    best_score = score
                    best_scale = scale
                    best_sigma = sigma
                    best_model = model

            if best_model is None:
                completed.append(expanded)
                continue

            if mode == "model":
                data = best_scale * best_model
            else:
                data = np.asarray(expanded.data, dtype=float).copy()
                data[~segment_mask] = best_scale * best_model[~segment_mask]

            total = float(data.sum())
            if total != 0.0 and np.isfinite(total):
                data = data / total
            else:
                expanded.flag |= Template.FLAG_SUM_ZERO
            expanded.data = data.astype(tmpl.data.dtype, copy=False)
            expanded.template_norm = total
            expanded.extension_mode = mode
            expanded.extension_skip_reason = ""
            expanded.extension_sigma_pix = float(best_sigma)
            expanded.extension_score = float(best_score)
            expanded.extension_segment_fraction = float(np.sum(best_model[segment_mask]))
            expanded.extension_psf_throughput = float(psf_throughput)
            completed.append(expanded)

        if inplace:
            self._templates = completed
            return self._templates
        return completed

    def extend_with_psf(
        self,
        psf: np.ndarray | PSFRegionMap,
        *,
        skip_deblended: bool = False,
        background_only: bool = True,
        inplace: bool = False,
    ) -> list[Template]:
        """Fill zero-valued template pixels with the local high-resolution PSF response.

        This is the ``extend_mode='psf_convolution'`` scheme: the wings inserted here are
        the template *convolved* with the detection PSF, not a scaled PSF
        model (contrast :func:`mophongo.template_schemes.composite_classic`,
        which pastes a least-squares-scaled PSF, and ``composite_wren``, which
        blends towards a core-anchored one).

        This method operates on already-extracted templates.  The template data
        are assumed to encode the segmentation ownership implicitly: nonzero
        pixels are trusted measured source pixels, and zero pixels are treated
        as outside the segment footprint.  The method convolves that sparse
        template with the local high-resolution PSF, fills only the zero-valued
        pixels with the convolved values, and normalizes the completed stamp to
        unit sum.

        With ``background_only=True`` (default) the fill is further restricted
        to background pixels of the segmentation map stored by
        :meth:`extract_templates`: pixels owned by a *different* segment keep
        their zero value, so blended neighbours model their own light there
        instead of receiving this source's extrapolated wings.  Pixels outside
        the original image footprint count as background.  If no segmap was
        recorded (e.g. prebuilt templates), all zero pixels are filled.

        PSFs are normalized to unit-sum shapes for this morphology operation.
        The native finite-stamp sum is stored as throughput metadata only; it
        must not change the relative amount of wing light inserted into a
        unit-normalized fitting template.

        Note that ``template_norm`` means something different here than at
        extraction: the input template is already unit-sum, so the recorded
        pre-normalisation sum is the multiplicative wing boost (IDL's
        ``added_flux``), not the detection-band flux in the segment.
        """
        if not self._templates:
            raise ValueError("No templates to extend. Run extract_templates first.")

        completed: list[Template] = []
        for tmpl in tqdm(self._templates, desc="Completing PSF wings"):
            if skip_deblended and tmpl.is_deblended:
                skipped = deepcopy(tmpl)
                skipped.extension_mode = "none"
                skipped.extension_skip_reason = "is_deblended"
                completed.append(skipped)
                continue

            psf_arr, psf_throughput = Templates._psf_shape_for_template(tmpl, psf)

            parent_image = np.zeros(tmpl.shape_input, dtype=tmpl.data.dtype)
            smeared = tmpl.convolve_cutout(
                psf_arr,
                parent_image=parent_image,
                preserve_dtype=False,
            )

            core = deepcopy(smeared)
            core.data = np.zeros_like(smeared.data, dtype=float)
            _copy_template_overlap(tmpl, core)

            core_data = np.asarray(core.data, dtype=float)
            wing_data = np.asarray(smeared.data, dtype=float)
            outside_segment = core_data == 0.0

            fill = outside_segment
            if background_only and self.segmap is not None and tmpl.id is not None:
                seg = self.segmap[smeared.slices_original]
                allowed = np.ones_like(core_data, dtype=bool)
                allowed[smeared.slices_cutout] = (seg == 0) | (seg == int(tmpl.id))
                fill = outside_segment & allowed

            data = core_data.copy()
            data[fill] = wing_data[fill]

            total = float(data.sum())
            if total != 0.0 and np.isfinite(total):
                data = data / total
            else:
                smeared.flag |= Template.FLAG_SUM_ZERO

            smeared.data = data.astype(tmpl.data.dtype, copy=False)
            smeared.ee_tmpl = float(np.nansum(smeared.data))
            smeared.template_norm = total
            smeared.flag = tmpl.flag
            if total == 0.0 or not np.isfinite(total):
                smeared.flag |= Template.FLAG_SUM_ZERO
            smeared.id_parent = tmpl.id_parent
            smeared.id_scene = tmpl.id_scene
            smeared.deblend_parent_label = tmpl.deblend_parent_label
            smeared.deblend_nchildren = tmpl.deblend_nchildren
            smeared.name = tmpl.name
            smeared.flux = tmpl.flux
            smeared.err = tmpl.err
            smeared.err_pred = tmpl.err_pred
            smeared.wnorm = tmpl.wnorm
            smeared.to_shift = tmpl.to_shift.copy()
            smeared.shifted = tmpl.shifted.copy()
            smeared.extension_mode = "psf_convolution"
            smeared.extension_skip_reason = ""
            smeared.extension_psf_sum = float(np.sum(psf_arr))
            smeared.extension_psf_throughput = float(psf_throughput)
            smeared.extension_core_sum = float(core_data.sum())
            smeared.extension_pre_norm_sum = total
            smeared.extension_filled_sum = float(wing_data[fill].sum())
            smeared.extension_filled_fraction = (
                float(wing_data[fill].sum() / total)
                if total != 0.0 and np.isfinite(total)
                else np.nan
            )
            smeared.extension_blocked_sum = float(wing_data[outside_segment & ~fill].sum())
            smeared.extension_sigma_pix = np.nan
            smeared.extension_score = np.nan

            completed.append(smeared)

        if inplace:
            self._templates = completed
            return self._templates
        return completed

    @staticmethod
    def predicted_errors(templates: List[Template], weights: np.ndarray) -> np.ndarray:
        """Return per-source uncertainties ignoring template covariance.

        Stores the prediction on ``tmpl.err_pred`` only.  ``tmpl.err`` is the
        solver error and must never be overwritten by a prediction; callers
        that want predicted values as pre-fit seeds use the returned array.
        """
        pred = np.empty(len(templates), dtype=float)
        for i, tmpl in enumerate(templates):
            w = weights[tmpl.slices_original]
            inverse_epred = np.sqrt(np.sum(w * tmpl.data[tmpl.slices_cutout] ** 2))
            if inverse_epred > 0:
                pred[i] = 1.0 / inverse_epred
            else:  # @@@ need to debug why this happens should never have zero weight
                logger.debug(
                    f"error for template {i}: {inverse_epred} FLAG_SUM_ZERO {tmpl.flag & Template.FLAG_SUM_ZERO}"
                )
                tmpl.flag |= Template.FLAG_SUM_ZERO
                # np.empty left this slot uninitialized; zero weight means
                # the template carries no information, so the error is infinite
                pred[i] = np.inf

            tmpl.err_pred = pred[i]
        return pred

    def prune_outside_weight(self, weight: np.ndarray, rtol: float = 0.0) -> List[Template]:
        """Remove templates with no overlap with the provided ``weight`` map.

        A template is discarded if all pixels belonging to its segmentation
        footprint fall on non-positive weight values. The check is performed in
        the original image coordinates using ``tmpl.slices_original``.

        The test is per-template: the fraction of a template's own squared flux
        that lands on positive weight, against ``rtol``. It used to be
        ``wnorm > rtol * median(wnorm)`` over the set being pruned, which made
        the verdict depend on the *company a template keeps*. Pruning a
        260-source scene of a COSMOS F770W run on its own dropped 76 templates
        the full-field run had kept: the scene's members are brighter than the
        field median, so the threshold rose with them and took the faint edge
        members with it. Anything that re-solves a subset --
        :meth:`~mophongo.pipeline.Pipeline.refit_scene` above all, whose whole
        premise is that a subset extracts identically -- was silently working
        on a different source set.

        Parameters
        ----------
        weight : np.ndarray
            Weight map aligned with ``self.original_shape``.
        rtol : float
            Minimum fraction of a template's squared flux that must fall on
            positive weight for it to be kept. ``0.0``, the default, is the
            documented rule exactly: a single usable pixel is enough, and only
            a template with none at all is dropped. The sum is identically zero
            in that case, so no tolerance is needed.

            Raising it is a real cut, not a numerical guard, and it bites
            hardest where sources are most marginal. A COSMOS F770W scene on
            the mosaic edge lost 56 of 236 templates at ``1e-3``: those members
            genuinely have under a thousandth of themselves on usable pixels,
            and the fit gives them enormous errors, but they are the run's
            sources and dropping them silently changes what a refit is
            comparing. The old default of ``1e-8`` meant something else
            entirely -- a fraction of the *set's median* weighted norm -- and
            is not comparable to either.

        Returns
        -------
        list[Template]
            Remaining templates after pruning.
        """
        for tmpl in self._templates:
            sl = tmpl.slices_original
            data = tmpl.data[tmpl.slices_cutout]
            w = weight[sl]
            tmpl.wnorm = float(np.sum(data * w * data))
            # Self-normalized coverage: what fraction of this template sits on
            # usable pixels. Dimensionless, and a property of the template and
            # the weight map alone.
            total = float(np.sum(data * data))
            tmpl.wcover = (
                float(np.sum(data * data * (w > 0))) / total if total > 0 else 0.0
            )

        atol = float(rtol)
        keep, dropped = [], []
        for tmpl in self._templates:
            if tmpl.wcover > atol:
                # the bit may be left from an earlier band that did not cover it
                tmpl.flag &= ~Template.FLAG_OUTSIDE_WEIGHT
                keep.append(tmpl)
            else:
                # Flag before dropping. The template objects are shared with
                # the hi-res set (``_convolved_templates`` copies the list, not
                # its entries), so the bit stays visible there after this list
                # loses them -- which is the only trace a pruned source leaves,
                # since it has no row in the outputs of this band.
                tmpl.flag |= Template.FLAG_OUTSIDE_WEIGHT
                dropped.append(tmpl)

        if dropped:
            logger.info(
                "pruned %d template(s) with no support on this band's weight "
                "map (under %.3g of their own flux on positive weight); "
                "flagged FLAG_OUTSIDE_WEIGHT",
                len(dropped), atol,
            )
            logger.debug(
                "  pruned ids: %s",
                ", ".join(str(int(t.id)) for t in dropped[:50])
                + (" ..." if len(dropped) > 50 else ""),
            )
        self._templates = keep
        return self._templates

    @property
    def templates(self) -> List[Template]:
        """Return the list of templates."""
        return self._templates

    def extract_templates(
        self,
        hires_image: np.ndarray,
        segmap: np.ndarray,
        positions: Iterable[Tuple[float, float]],
        wcs: WCS | None = None,
        dilate_segmap: int = 0,
        *,
        extend_mode: str = "none",
        detection_psf: np.ndarray | PSFRegionMap | None = None,
        detection_weight: np.ndarray | None = None,
        wren: schemes.WrenParams | None = None,
        classic: schemes.ClassicParams | None = None,
        psf_wings: schemes.PsfWingsParams | None = None,
        ids: Iterable[int] | None = None,
    ) -> list[Template]:
        """Extract cutout templates around segmentation regions.

        For each source the cutout size is the segment bounding box made
        symmetric about the source position, with a floor of ``min_size``;
        the build-time schemes raise that floor so the stamp holds the
        support they build over. Positions that are non-finite, out of
        bounds, or fall on segmentation background are skipped silently.
        Each stamp is normalised to unit sum with the pre-normalisation
        total kept as ``template_norm`` (a zero-sum stamp gets
        ``FLAG_SUM_ZERO`` instead), except for the schemes listed in
        :data:`PRENORMALISED_MODES`, which normalise internally and whose
        stamps are left alone.

        Parameters
        ----------
        hires_image
            High-resolution detection image.
        segmap
            Segmentation map on the same grid; each pixel belongs to at most
            one source label.
        positions
            Source positions as ``(x, y)`` pixel coordinates.
        wcs
            Image WCS. The ``'wren'`` scheme uses it to convert its halo
            annulus width from arcsec to pixels.
        dilate_segmap
            Disk radius (in pixels) used to dilate each segment *into
            background only* before cutting. Off by default, matching
            :attr:`~mophongo.fit.FitConfig.template_dilate_segmap`: a dilated
            ring is mostly sky noise, its contested-background tie-break is
            catalog-id ordered rather than geometric, and recovering the PSF
            wings is the job of template extension. Neither reference scheme
            dilates.
        extend_mode
            Template build scheme, one of :data:`EXTEND_MODES` plus the
            alias ``'default'`` for ``'psf_wings'``; any other value raises
            ``ValueError``. ``'none'`` and the post-pass modes
            ``'psf'``/``'psf_model'`` (which only differ after extraction)
            mask the data with the segment. The :data:`BUILD_TIME_MODES`
            (``'psf_wings'``, ``'classic'``, ``'wren'``) instead build a
            composite that replaces the masked data *before* the unit-sum
            normalisation, so ``template_norm`` covers the extended shape.
            See :mod:`mophongo.template_schemes`.
        detection_psf
            High-resolution PSF on the detection grid (array or
            :class:`~mophongo.psf_map.PSFRegionMap`), required by every
            build-time scheme. A region map is looked up per source at the
            template's sky position; the derived template-size floor comes
            from the map's *widest* member
            (:func:`~mophongo.template_schemes.representative_psf`).
        detection_weight
            Detection-band inverse variance. Every build-time scheme grades
            data against the PSF by SNR: with a weight map the formal
            per-pixel noise ``sqrt(sum 1/ivar)`` is used, without one a
            scalar noise measured once per extraction (or the scheme's own
            ``rms``/``bg_rms`` override) stands in.
        wren, classic, psf_wings
            Per-scheme parameters; defaults are used when omitted, and
            parameters of schemes that are not selected are ignored.
        ids
            Catalog id of each position, in the same order. A template takes
            the segment label under its position as its id, so a position
            that rounds onto another source's segment would give that source
            a second template. With ``ids`` such a position is skipped, and
            a warning gives their number and the first 20; without it every
            labelled position is used.

        Returns
        -------
        list of Template
            The extracted templates, also stored on the container.
        """

        mode = str(extend_mode or "none").lower()
        mode = EXTEND_MODE_ALIASES.get(mode, mode)
        if mode not in EXTEND_MODES:
            raise ValueError(f"extend_mode must be one of {EXTEND_MODES}, got {extend_mode!r}")
        build_mode = mode if mode in BUILD_TIME_MODES else "none"

        self.original_shape = hires_image.shape
        segm = SegmentationImage(as_label_array(segmap))
        if dilate_segmap > 0:
            from .catalog import safe_dilate_segmentation
            from skimage.morphology import disk as _disk

            segm = SegmentationImage(safe_dilate_segmentation(segm, _disk(int(dilate_segmap))))
        self.segmap = np.asarray(segm.data)
        templates: list[Template] = []
        ny, nx = hires_image.shape

        # ------------------------------------------------------------------
        # alternative build schemes: resolve reaches, cutout floor and any
        # shared state (ownership map, noise scalars) once per extraction.
        # ------------------------------------------------------------------
        min_size = int(self.min_size)
        psf_rep = None
        owner_map = None
        bg_rms: float | None = None
        tmpl_rms = 0.0
        r_fill = 0.0
        ee_reach = 0.0
        annulus_pix = 4.0
        if build_mode != "none":
            if detection_psf is None:
                raise ValueError(f"extend_mode={mode!r} requires a detection_psf")
            wren = wren or schemes.WrenParams()
            classic = classic or schemes.ClassicParams()
            psf_wings = psf_wings or schemes.PsfWingsParams()
            psf_rep = schemes.representative_psf(detection_psf, wren.ee_fraction)

        if build_mode == "wren":
            r_fill = float(wren.max_radius_pix)
            if r_fill <= 0:
                r_fill = schemes.wren_fill_radius(
                    psf_rep,
                    ee_fraction=wren.ee_fraction,
                    aperture_radius_pix=wren.aperture_radius_pix,
                )
            ee_reach = (
                float(wren.psf_ee_radius_pix)
                if wren.psf_ee_radius_pix is not None
                else schemes.psf_ee_radius_pix(psf_rep, wren.ee_fraction)
            )
            # Pre-size cutouts to hold the fill radius so slice bookkeeping is
            # correct from birth (wren's ``min_size`` floor).
            floor = 2 * int(np.ceil(r_fill)) + 1
            min_size = max(min_size, floor + floor % 2)
            if wcs is not None:
                pscale = float(proj_plane_pixel_scales(wcs)[0]) * 3600.0
                if pscale > 0:
                    annulus_pix = float(wren.blend_annulus) / pscale
        elif build_mode in ("classic", "psf_wings"):
            # Both paste the PSF over the whole stamp; the resampled PSF is
            # identically zero beyond its own stamp, so the stamp footprint is
            # the true support of the composite.
            floor = int(max(psf_rep.shape))
            min_size = max(min_size, floor + floor % 2)
            # IDL had no inverse-variance map, so its low-SNR test used one
            # scalar per tile. With calibrated weights the per-source formal
            # noise is used instead and no scalar is needed.
            onset = classic.tmpl_snrlo if build_mode == "classic" else psf_wings.snrlo_psf
            explicit = classic.rms if build_mode == "classic" else psf_wings.rms
            if detection_weight is None and onset > 0:
                tmpl_rms = (
                    float(explicit)
                    if explicit is not None
                    else schemes.detection_rms(hires_image)
                )
                if not tmpl_rms > 0:
                    raise ValueError(
                        f"extend_mode={mode!r}: detection rms is {tmpl_rms!r}, so the "
                        f"faint-source SNR (onset {onset}) cannot be evaluated. Pass "
                        "detection_weight, set the scheme's rms, or set the onset to 0."
                    )
                logger.info(
                    "extend_mode=%r: no detection weights, using scalar detection "
                    "rms %.4g", mode, tmpl_rms
                )

        # Resolve every position to its segment and cutout size up front: the
        # ownership ROI and the extraction loop must size cutouts identically.
        # `segm.labels` is sorted, so searchsorted is the whole lookup.
        # `segm.get_index` would also validate the label, and it does that with
        # np.setdiff1d against the full label list -- a sort of every label in
        # the field, per source, which is 138k sorts of 346k labels on a MINERVA
        # run. The label here comes straight out of segm.data and is nonzero, so
        # it is a label of this image by construction.
        seg_labels = segm.labels
        seg_bbox = segm.bbox
        sized: list[tuple[Tuple[float, float], int, int, int]] = []
        det_w = np.asarray(detection_weight) if detection_weight is not None else None
        if det_w is not None and not np.any(det_w > 0):
            # A map that is zero everywhere carries no coverage information;
            # reading it as "nothing is covered" would return no templates at
            # all, which is never what a caller means by passing a placeholder.
            logger.warning(
                "detection_weight is zero everywhere; ignoring it for the "
                "coverage test (every source kept)"
            )
            det_w = None
        n_uncovered = 0
        positions = list(positions)
        row_ids = None if ids is None else [int(i) for i in ids]
        if row_ids is not None and len(row_ids) != len(positions):
            raise ValueError(f"ids has {len(row_ids)} entries for {len(positions)} positions")
        on_other: list[tuple[int, int]] = []  # (row id, label under its position)
        for k, pos in enumerate(positions):
            # silently skip invalid positions
            if not np.isfinite(pos).all():
                continue
            x, y = int(round(pos[0])), int(round(pos[1]))
            if y < 0 or y >= ny or x < 0 or x >= nx:
                continue
            label = segm.data[y, x]
            if label == 0:
                continue
            if row_ids is not None and int(label) != row_ids[k]:
                on_other.append((row_ids[k], int(label)))
                continue
            # A combined detection catalog and segmap can reach past the
            # detection image's own coverage -- another band saw the source,
            # this one did not. The segment is there, the data are not, and a
            # template built from blank pixels is noise given a shape: it
            # fits nothing, absorbs its neighbours' flux, and if it lands
            # above the anchor cuts it drags the scene's astrometry with it.
            # Zero weight is the honest test for that; the pixels themselves
            # are usually zero too, but so is a genuinely empty sky pixel.
            if det_w is not None and not (det_w[y, x] > 0):
                n_uncovered += 1
                continue

            bbox = seg_bbox[int(np.searchsorted(seg_labels, label))]

            # Make bbox symmetric around the center to ensure proper centering
            # enfore minimum size. Both extents count the center pixel (iymax is
            # exclusive): Cutout2D starts at ceil(pos - size / 2), one pixel
            # higher when the position is above the pixel center.
            height = max(y - bbox.iymin + 1, bbox.iymax - y, min_size // 2) * 2
            width = max(x - bbox.ixmin + 1, bbox.ixmax - x, min_size // 2) * 2
            sized.append((pos, int(label), height, width))

        if n_uncovered:
            logger.info(
                "skipped %d source(s) with no detection-band coverage "
                "(weight <= 0 at the source position)", n_uncovered,
            )
        if on_other:
            logger.warning(
                "%d catalog position(s) lie on another source's segment and get "
                "no template (id on label): %s%s", len(on_other),
                ", ".join(f"{i} on {lab}" for i, lab in on_other[:20]),
                ", ..." if len(on_other) > 20 else "",
            )

        if build_mode == "wren":
            roi_step = 8
            owner_map = schemes.build_ownership(
                self.segmap,
                r_fill,
                roi=schemes.cutout_roi(
                    [(p[0], p[1], h, w) for p, _lab, h, w in sized], (ny, nx), step=roi_step
                ),
                roi_step=roi_step,
            )
            if detection_weight is None:
                # Every wren weight comes from an SNR, so without a usable
                # noise scalar w_core and every w_k collapse to 0 and every
                # template becomes a bare point source. Fail loudly instead.
                bg_rms = (
                    float(wren.bg_rms)
                    if wren.bg_rms is not None
                    else schemes.sky_sigma(hires_image, self.segmap)
                )
                if not (bg_rms and bg_rms > 0):
                    raise ValueError(
                        "extend_mode='wren' needs a noise estimate: no detection_weight "
                        "was given and the sky sigma of the detection image is "
                        f"{bg_rms!r}. Pass detection_weight, or set WrenParams.bg_rms."
                    )
                logger.info("extend_mode='wren': sky rms fallback %.4g", bg_rms)

        n_partial = 0
        for pos, label, height, width in tqdm(sized, desc="Extracting templates"):
            # Create template cutout
            cut = Template(hires_image, pos, (height, width), wcs=wcs, label=label)
            # a FITS image is big-endian; every pixel sum of the fit converts such stamps again
            cut.data = cut.data.astype(cut.data.dtype.newbyteorder("="), copy=False)
            sl_o, sl_c = cut.slices_original, cut.slices_cutout
            seg_stamp = self.segmap[sl_o]

            # A source can sit inside the detection footprint while part of its
            # segment reaches outside it -- the edge of a combined catalog's
            # coverage. The template is still usable: the uncovered pixels are
            # blank and drop out of the unit-sum normalisation. But the flux is
            # then measured over the covered part only, so it is a lower limit
            # on the segment's light, and that is worth carrying rather than
            # inferring later from a mosaic nobody kept.
            if det_w is not None:
                seg_here = seg_stamp == label
                if np.any(seg_here & ~(np.asarray(det_w[sl_o]) > 0)):
                    cut.flag |= Template.FLAG_NO_COVERAGE
                    n_partial += 1

            if build_mode == "none":
                # zero out all non segment pixels
                cut.data[sl_c] *= (seg_stamp == label).astype(cut.data.dtype)
            else:
                # --- alternative build scheme ------------------------------
                stamp = np.asarray(hires_image[sl_o], dtype=float)
                xs = float(cut.input_position_cutout[0]) - sl_c[1].start
                ys = float(cut.input_position_cutout[1]) - sl_c[0].start
                ivar_stamp = (
                    np.asarray(detection_weight[sl_o], dtype=float)
                    if detection_weight is not None
                    else None
                )
                try:
                    psf_arr = Templates._psf_for_template(cut, detection_psf)
                except ValueError:
                    psf_arr = None

                if build_mode in ("classic", "psf_wings"):
                    if psf_arr is None:
                        raise ValueError(
                            f"extend_mode={mode!r}: no detection PSF for source {label}"
                        )
                    # IDL: interpolate(..., cubic=-0.5) -> cubic resampling.
                    psf_stamp = schemes.sample_psf_on_stamp(
                        psf_arr, seg_stamp.shape, (xs, ys), order=3
                    )
                    if build_mode == "classic":
                        comp, info = schemes.composite_classic(
                            stamp, seg_stamp, label, psf_stamp,
                            params=classic, tmpl_rms=tmpl_rms, ivar=ivar_stamp,
                        )
                    else:
                        comp, info = schemes.composite_psf_wings(
                            stamp, seg_stamp, label, psf_stamp,
                            params=psf_wings, tmpl_rms=tmpl_rms, ivar=ivar_stamp,
                        )
                else:
                    # wren: bilinear resampling, unit-sum before interpolation.
                    psf_stamp = (
                        schemes.sample_psf_on_stamp(psf_arr, seg_stamp.shape, (xs, ys), order=1)
                        if psf_arr is not None
                        else None
                    )
                    comp, info = schemes.composite_wren(
                        stamp, seg_stamp, owner_map[sl_o] == label, label,
                        psf_stamp, ivar_stamp, (xs, ys),
                        params=wren,
                        max_radius_pix=r_fill,
                        ee_reach_pix=ee_reach,
                        annulus_pix=annulus_pix,
                        bg_rms=bg_rms,
                    )

                cut.data[sl_c] = comp.astype(cut.data.dtype)
                cut.extend_info = info
                cut.extension_mode = build_mode
                if info.get("psf_extended"):
                    cut.flag |= Template.FLAG_PSF_EXTENDED
                if info.get("extend_failed"):
                    cut.flag |= Template.FLAG_EXTEND_FAILED
                if build_mode == "wren":
                    # wren clips before recording template_norm, so the stored
                    # norm is sum(max(H, 0)) over the full support.
                    np.clip(cut.data, 0.0, None, out=cut.data)

            # sum data should never be zero. There should
            # there should also never be NaNs.
            # Normalize the template so its sum is 1 (if nonzero), keeping the
            # pre-normalisation sum so the implied detection flux stays known.
            # PRENORMALISED_MODES normalise inside the scheme and then drop
            # neighbour-owned pixels: renormalising here would change the
            # fitted fluxes of blended sources.
            if mode in PRENORMALISED_MODES:
                cut.template_norm = float(cut.extend_info.get("template_norm", 0.0))
                if not cut.data.any():
                    cut.flag |= Template.FLAG_SUM_ZERO
            else:
                total = cut.data.sum()
                if not np.isfinite(total):
                    # a NaN/inf pixel would make the whole stamp non-finite
                    # after the division: zero those pixels and say so
                    cut.flag |= Template.FLAG_HAS_NAN
                    cut.data[~np.isfinite(cut.data)] = 0.0
                    total = cut.data.sum()
                cut.template_norm = float(total)
                if total != 0:
                    cut.data /= total
                else:
                    cut.flag |= Template.FLAG_SUM_ZERO
            cut.ee_tmpl = float(cut.data.sum())

            templates.append(cut)

        if n_partial:
            logger.info(
                "%d template(s) flagged FLAG_NO_COVERAGE: part of the segment "
                "falls outside the detection band's exposure, so the flux "
                "covers only the exposed pixels", n_partial,
            )
        self._templates = templates
        return templates

    def set_point_sources(
        self,
        ids: Iterable[int],
        positions: Iterable[Tuple[float, float]],
        psf: np.ndarray | list[np.ndarray],
        *,
        original_shape: tuple[int, int],
        wcs: WCS | None = None,
    ) -> None:
        """The template of each id becomes ``psf`` centered at its (x, y); an id without one gets one.

        For stars. A point source needs neither a segment nor a stamp of the detection
        image, which holds nothing of a star that was taken off, and holds a moving star
        where it was at another epoch. The stamps are added at the end of the list; one that
        replaces a template keeps its deblending and saturation marks.

        Args:
            ids: Catalog ids.
            positions: (x, y) of each on the detection grid, at the epoch of the fitted band.
            psf: PSF of the detection band on that grid, one for all or one per id; normalized
                to unit sum here.
            original_shape: Shape of the detection image.
            wcs: Its WCS.
        """
        ids = [int(i) for i in ids]
        psfs = psf if isinstance(psf, list) else [psf] * len(ids)
        parent = np.zeros(original_shape, np.float32)
        before = {int(t.id): t for t in self._templates}
        made: dict[int, Template] = {}
        for obj_id, (x, y), stamp in zip(ids, positions, psfs, strict=True):
            ny, nx = stamp.shape
            tmpl = Template(parent, (float(x), float(y)), stamp.shape, wcs=wcs, label=obj_id, copy=True)
            x0, y0 = tmpl._origin_original_true
            moved = ndimage_shift(
                np.asarray(stamp, np.float32), (y - y0 - (ny - 1) / 2, x - x0 - (nx - 1) / 2), order=3, mode="constant"
            )
            tmpl.data = (moved / moved.sum()).astype(np.float32)
            tmpl.is_star = True
            if (old := before.get(obj_id)) is not None:
                for name in ("is_deblended", "deblend_parent_label", "deblend_nchildren", "is_saturated", "sat_group"):
                    setattr(tmpl, name, getattr(old, name))
            made[obj_id] = tmpl
        self._templates = [t for t in self._templates if int(t.id) not in made] + list(made.values())

    def convolve_templates(
        self,
        kernel: np.ndarray | PSFRegionMap | None,
        inplace: bool = False,
        psf_lo: PSFRegionMap | None = None,
    ) -> list[Template]:
        """Convolve all templates with ``kernel``.

        Parameters
        ----------
        kernel : np.ndarray or PSFRegionMap or None
            Convolution kernel matching the template resolution, or a spatial
            kernel map looked up at each source's sky position. Identity
            (delta-function) kernels skip the convolution and leave the
            template pixels unchanged; ``None`` behaves like an identity
            kernel for every template.
        inplace : bool, optional
            If ``True``, templates are modified in place and the internal list
            is returned. Otherwise a new list of convolved templates is
            produced.
        psf_lo : PSFRegionMap, optional
            Low-resolution PSF map for the band being convolved to. When given,
            each output template records ``ee_psf_lo``, the encircled energy of
            that band's PSF stamp at the source position, which is the factor
            that converts the fitted amplitude to a total flux.

        Returns
        -------
        list of Template
            Convolved templates.
        """

        if not self._templates:
            raise ValueError(
                "No templates to convolve: the template list is empty. Either "
                "extract_templates was not run, or no source got a template: an "
                "empty catalog (or none inside the footprint or trial box), every "
                "position on segmentation background, or no positive weight under "
                "any source in this band."
            )

        tmpls = self._templates

        # the kernel region and the encircled energy at each source
        keys, ee_psf = [0] * len(tmpls), [np.nan] * len(tmpls)
        if isinstance(kernel, PSFRegionMap) or psf_lo is not None:
            for i, tmpl in enumerate(tmpls):
                x, y = tmpl.position_original
                w_lookup = tmpl.wcs_original if tmpl.wcs_original is not None else tmpl.wcs
                ra, dec = w_lookup.wcs_pix2world(x, y, 0) if w_lookup is not None else (x, y)
                if isinstance(kernel, PSFRegionMap):
                    keys[i] = kernel.stamp_index(ra, dec)
                if psf_lo is not None:
                    ee_psf[i] = psf_lo.get_ee_box(ra, dec)

        # Region by region, so that a kernel is tested and transformed once for
        # all its templates and only one region's transforms are held.
        out: list[Template] = list(tmpls)
        kern, key, spectra = None, None, {}
        for i in tqdm(sorted(range(len(tmpls)), key=keys.__getitem__), desc="Convolving templates"):
            tmpl = tmpls[i]
            if keys[i] != key:
                key, spectra = keys[i], {}
                kern = kernel.psfs[key] if isinstance(kernel, PSFRegionMap) else kernel
                identity = _is_identity_kernel(kern)
            out[i] = new_tmpl = tmpl if inplace else deepcopy(tmpl)
            new_tmpl.ee_psf_lo = ee_psf[i]
            if identity:
                continue

            # Convolve on the stamp footprint (shared mode="same" convention):
            # the expansion to full support and the truncation back happen
            # inside the convolution. Everything beyond the original stamp is
            # a truncated-PSF x truncated-kernel outer product — extrapolation,
            # not model (0.08% of the flux for a point source) — so keeping
            # the stamp keeps totals meaning "flux within the stamp box",
            # corrected onward by the finite-support EE (``ee_psf_lo``), the
            # same convention as the PSF throughput.
            # Convolve at the stamp's own width. The upcast to float64 was
            # pointless in both directions -- the result is cast straight back
            # below -- and scipy promotes to the wider operand, so BOTH sides
            # have to be narrowed or the promotion stays: the kernel cube is
            # stored float64. Matching here rather than narrowing the stored
            # cube leaves the band PSF maps' stamp sums (throughput metadata)
            # untouched. Halves the FFT workspace of all 138,610 convolutions.
            kern_w = np.asarray(kern, dtype=tmpl.data.dtype)
            new_tmpl.data = _convolve2d(tmpl.data, kern_w, spectra).astype(tmpl.data.dtype)
            new_tmpl.flag = tmpl.flag | Template.FLAG_CONVOLVED

        return out if not inplace else self._templates


def _convolve2d(
    image: np.ndarray, kernel: np.ndarray, spectra: dict[tuple[int, int], np.ndarray] | None = None
) -> np.ndarray:
    """Convolve and return an image-sized result using the shared convention.

    ``spectra`` holds the transforms of this ``kernel`` by transform shape: it is
    filled and read here, for calls that share one kernel and dtype. The result
    is a view into the full convolution, equal to that of the call without it.
    """
    if spectra is None:
        return fftconvolve(image, kernel, mode="same")
    shape = tuple(next_fast_len(n + m - 1, True) for n, m in zip(image.shape, kernel.shape))
    if shape not in spectra:
        spectra[shape] = rfft2(kernel, shape)
    full = irfft2(rfft2(image, shape) * spectra[shape], shape)
    y0, x0 = kernel.shape[0] // 2, kernel.shape[1] // 2
    return full[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]]
