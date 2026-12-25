"""Regression tests for the ``templates`` findings of the 2026-12-06 pre-release review."""

from __future__ import annotations

import builtins
import dis
import types
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS, Sip

from mophongo import templates
from mophongo.templates import AlignedCutout, Template, Templates, scale_wcs_pixel
from mophongo.utils import bin_remap


def _tan_wcs(shape: tuple[int, int] = (40, 50), pscale_arcsec: float = 0.04) -> WCS:
    """TAN WCS with a CD matrix, array shape (ny, nx)."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [34.0, -5.0]
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    s = pscale_arcsec / 3600.0
    w.wcs.cd = np.array([[-s, 0.0], [0.0, s]])
    w.array_shape = shape
    return w


def _blob(shape: tuple[int, int], xc: float, yc: float, sigma: float) -> np.ndarray:
    yy, xx = np.indices(shape)
    return np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma**2))


def _centroid(img: np.ndarray) -> tuple[float, float]:
    yy, xx = np.indices(img.shape)
    tot = img.sum()
    return float((img * xx).sum() / tot), float((img * yy).sum() / tot)


# ---------------------------------------------------------------------------
# F039: cutout WCS shape and SIP rescaling
# ---------------------------------------------------------------------------


def test_aligned_cutout_wcs_shape_follows_the_data() -> None:
    """F039: a rectangular cutout's WCS reports the (ny, nx) of its data, not transposed."""
    image = np.zeros((40, 50), dtype=np.float32)
    cut = AlignedCutout(image, (25.0, 20.0), (7, 11), wcs=_tan_wcs())
    assert cut.data.shape == (7, 11)
    assert tuple(cut.wcs.array_shape) == (7, 11)
    assert tuple(cut.wcs.pixel_shape) == (11, 7)


def test_scale_wcs_pixel_new_shape_is_array_order() -> None:
    """F039: scale_wcs_pixel takes new_shape as (ny, nx), like every numpy shape."""
    w2 = scale_wcs_pixel(_tan_wcs(), 2.0, new_shape=(20, 30))
    assert tuple(w2.array_shape) == (20, 30)


@pytest.mark.parametrize("factor", [2.0, 0.5])
def test_scale_wcs_pixel_keeps_sip_distortion_on_the_sky(factor: float) -> None:
    """F039: rescaling a SIP WCS keeps every pixel at the same sky position.

    New 0-based pixel x' covers old pixels around x = (x' + 0.5) * f - 0.5.
    The SIP coefficients of order p + q must be scaled by f**(p + q - 1).
    """
    w = _tan_wcs(shape=(200, 200))
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    a = np.zeros((4, 4))
    b = np.zeros((4, 4))
    a[2, 0], a[1, 1], a[0, 2], a[3, 0] = 2e-5, -1e-5, 3e-5, 1e-7
    b[2, 0], b[1, 1], b[0, 2], b[0, 3] = -1e-5, 2e-5, 1e-5, -2e-7
    w.sip = Sip(a, b, None, None, w.wcs.crpix)
    w.wcs.set()

    w2 = scale_wcs_pixel(w, factor)
    xn = np.array([0.0, 10.0, 37.0, 49.0])
    yn = np.array([0.0, 45.0, 3.0, 49.0])
    xo = (xn + 0.5) * factor - 0.5
    yo = (yn + 0.5) * factor - 0.5
    ra_new, dec_new = w2.all_pix2world(xn, yn, 0)
    ra_old, dec_old = w.all_pix2world(xo, yo, 0)
    tol = 1e-4 * 0.04 / 3600.0  # 1e-4 of an input pixel
    np.testing.assert_allclose(ra_new, ra_old, rtol=0, atol=tol)
    np.testing.assert_allclose(dec_new, dec_old, rtol=0, atol=tol)


# ---------------------------------------------------------------------------
# F155: Template.downsample
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("frac", [0.0, 0.5])
@pytest.mark.parametrize("x0, y0", [(80, 30), (81, 30), (81, 31)])
def test_template_downsample_keeps_the_stamp_on_the_source(x0: int, y0: int, frac: float) -> None:
    """F155: the low-res stamp is placed at the block that was summed.

    For an odd hi-res origin and a source on the stamp center the low-res
    stamp used to be built one low-res pixel low, so the template's
    centroid moved by one low-res pixel.
    """
    k = 2
    xc = yc = 11.5 + frac  # stamp center of a 24 x 24 stamp, plus a phase
    data = _blob((24, 24), xc, yc, 2.0).astype(np.float32)
    tmpl = Template.from_stamp(data, (x0, y0), (x0 + xc, y0 + yc), (200, 200), label=1)
    low = tmpl.downsample(k)

    cx_hi, cy_hi = _centroid(tmpl.data)
    want = bin_remap((x0 + cx_hi, y0 + cy_hi), k)
    ox, oy = low._origin_original_true
    cx_lo, cy_lo = _centroid(low.data)
    assert abs(ox + cx_lo - want[0]) < 0.05
    assert abs(oy + cy_lo - want[1]) < 0.05
    np.testing.assert_allclose(low.input_position_original, bin_remap((x0 + xc, y0 + yc), k))


# ---------------------------------------------------------------------------
# F048: Templates._resize_template
# ---------------------------------------------------------------------------


def _template_with_meta() -> Template:
    data = _blob((10, 10), 4.5, 4.5, 1.5).astype(np.float32)
    tmpl = Template.from_stamp(data, (40, 50), (44.5, 54.5), (120, 120), label=3)
    tmpl.is_star = True
    tmpl.sat_group = 7
    tmpl.ee_psf_lo = 0.91
    tmpl.ee_tmpl = 1.0
    tmpl.template_norm = 25.0
    tmpl.extension_mode = "psf_wings"
    tmpl.flux = 12.3
    tmpl.err = 0.4
    return tmpl


def test_resize_template_keeps_all_metadata() -> None:
    """F048: _resize_template carries every _META_ATTRS field, not a hand-picked subset."""
    tmpl = _template_with_meta()
    out = Templates._resize_template(tmpl, (16, 16))
    assert out.data.shape == (16, 16)
    assert out.data.sum() == pytest.approx(tmpl.data.sum())
    carried = [a for a in Template._META_ATTRS if hasattr(tmpl, a)]
    assert {"is_star", "sat_group", "ee_psf_lo", "template_norm", "extension_mode"} <= set(carried)
    for attr in carried:
        assert getattr(out, attr) == getattr(tmpl, attr), attr
    assert out.input_position_original == tmpl.input_position_original
    np.testing.assert_array_equal(out.to_shift, tmpl.to_shift)
    assert out.to_shift is not tmpl.to_shift


# ---------------------------------------------------------------------------
# F119: Template.pad
# ---------------------------------------------------------------------------


def test_template_pad_keeps_metadata() -> None:
    """F119: pad returns a larger stamp with the template's metadata intact."""
    tmpl = _template_with_meta()
    out = tmpl.pad((6, 6), tmpl.shape_input)
    assert out.data.shape == (16, 16)
    assert out.data.sum() == pytest.approx(tmpl.data.sum())
    for attr in ("flux", "err", "ee_psf_lo", "sat_group", "is_star", "template_norm"):
        assert getattr(out, attr) == getattr(tmpl, attr), attr


def test_template_pad_inplace_returns_self() -> None:
    """F119: pad(inplace=True) pads this template, keeps its metadata, and returns it."""
    tmpl = _template_with_meta()
    total = float(tmpl.data.sum())
    out = tmpl.pad((6, 6), tmpl.shape_input, inplace=True)
    assert out is tmpl
    assert tmpl.data.shape == (16, 16)
    assert float(tmpl.data.sum()) == pytest.approx(total)
    assert tmpl.flux == 12.3 and tmpl.sat_group == 7 and tmpl.ee_psf_lo == 0.91


# ---------------------------------------------------------------------------
# F004 and F156: unit-sum normalization of a stamp with non-finite pixels
# ---------------------------------------------------------------------------


def test_extract_templates_zeroes_nan_pixels_and_flags_the_template() -> None:
    """F004, F156: a NaN detection pixel in a segment gives a finite, flagged template.

    Before, the stamp sum was NaN, the whole template became NaN with only
    FLAG_VALID set, and a pipeline run stopped on a bare assert.
    """
    image = 10.0 * _blob((60, 60), 20.0, 20.0, 2.0) + 10.0 * _blob((60, 60), 42.0, 40.0, 2.0)
    segmap = np.zeros((60, 60), dtype=np.int32)
    segmap[14:27, 14:27] = 1
    segmap[35:46, 37:48] = 2
    image[22, 18] = np.nan  # inside segment 1, not at its center

    tmpls = Templates()
    tmpls.extract_templates(image, segmap, [(20.0, 20.0), (42.0, 40.0)], extend_mode="none")
    t1, t2 = tmpls.templates
    assert np.isfinite(t1.data).all()
    assert t1.flag & Template.FLAG_HAS_NAN
    assert t1.data.sum() == pytest.approx(1.0)
    assert np.isfinite(t1.template_norm)
    # the clean template is untouched
    assert not t2.flag & Template.FLAG_HAS_NAN
    assert t2.data.sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# F035: convolve_templates on an empty list
# ---------------------------------------------------------------------------


def test_convolve_templates_on_an_empty_list_names_the_likely_causes() -> None:
    """F035: an empty template list says why it may be empty, not only "run extract_templates"."""
    tmpls = Templates()
    tmpls._templates = []
    with pytest.raises(ValueError) as exc:
        tmpls.convolve_templates(np.ones((3, 3)) / 9.0)
    msg = str(exc.value)
    assert "catalog" in msg and "weight" in msg and "segmentation" in msg


# ---------------------------------------------------------------------------
# F097: the cutout holds the whole segment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fx", [-0.5, -0.3, 0.0, 0.3, 0.5])
@pytest.mark.parametrize("fy", [-0.5, -0.3, 0.0, 0.3, 0.5])
def test_template_cutout_holds_the_whole_segment(fx: float, fy: float) -> None:
    """Every segment pixel is in the template at any sub-pixel position and off-center segment.

    A position above the pixel center dropped the lowest row and column of a segment that
    reaches farther down (left) than up (right).
    """
    for dy, dx in ((0, 0), (-9, 0), (0, -9), (9, 9)):
        segmap = np.zeros((80, 80), np.int32)
        segmap[25 + min(dy, 0) : 56 + max(dy, 0), 25 + min(dx, 0) : 56 + max(dx, 0)] = 1
        tmpls = Templates()
        tmpls.extract_templates(np.ones((80, 80)), segmap, [(40.0 + fx, 40.0 + fy)])
        assert np.count_nonzero(tmpls.templates[0].data) == np.count_nonzero(segmap), (dy, dx)


# ---------------------------------------------------------------------------
# F008: names that no function can resolve
# ---------------------------------------------------------------------------


def test_every_global_name_used_in_templates_exists() -> None:
    """No function of the module reads a name that is neither defined nor imported there.

    AlignedCutout.upsample called expand_remap, which was not imported, so it raised NameError
    for every factor above one.
    """

    def global_reads(code: types.CodeType) -> Iterator[tuple[str, str]]:
        for ins in dis.get_instructions(code):
            if ins.opname == "LOAD_GLOBAL":
                yield code.co_name, ins.argval
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                yield from global_reads(const)

    path = Path(templates.__file__)
    code = compile(path.read_text(), str(path), "exec")
    known = set(vars(templates)) | set(dir(builtins))
    assert not {(fn, name) for fn, name in global_reads(code) if name not in known}
