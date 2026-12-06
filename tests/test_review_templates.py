"""Regression tests for the ``templates`` findings of the 2026-12-06 pre-release review."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS, Sip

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
