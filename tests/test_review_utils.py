"""Regression tests for the ``utils`` findings of the 2026-12-06 pre-release review."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import scipy.ndimage
from astropy.io import fits
from astropy.nddata import block_reduce
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from photutils.centroids import centroid_quadratic

import mophongo
from mophongo import utils


def _moment_sigma(img: np.ndarray) -> tuple[float, float, float]:
    """Return (x centroid, y centroid, rms radius per axis) of a 2-D image."""
    yy, xx = np.indices(img.shape)
    tot = img.sum()
    xc = (img * xx).sum() / tot
    yc = (img * yy).sum() / tot
    r2 = (img * ((xx - xc) ** 2 + (yy - yc) ** 2)).sum() / tot
    return float(xc), float(yc), float(np.sqrt(r2 / 2.0))


def _centered_gauss(size: int, sigma: float) -> np.ndarray:
    """Unit-sum Gaussian centered on pixel ``size // 2`` (the package convention)."""
    yy, xx = np.mgrid[:size, :size] - size // 2
    g = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return g / g.sum()


def _subprocess_env() -> dict[str, str]:
    """Environment that imports the mophongo tree under test in a child process."""
    env = dict(os.environ)
    src = str(Path(mophongo.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env


# ---------------------------------------------------------------------------
# F191: downsample_psf
# ---------------------------------------------------------------------------


def test_downsample_psf_half_pixel_shift_does_not_broaden_psf() -> None:
    """F191: the half-pixel shift before binning interpolates instead of smoothing.

    The odd-stamp, even-k branch shifts the PSF by (k - 1) / 2 pixels and then
    block-sums it. The result must match block-summing a PSF that was built at
    the shifted center, to well within one percent in width.
    """
    n, k, fwhm = 51, 2, 3.0
    c = (n - 1) / 2
    psf = utils.gaussian(n, fwhm=fwhm, x0=c, y0=c)
    out = utils.downsample_psf(psf, k)

    shifted = utils.gaussian(n, fwhm=fwhm, x0=c + 0.5, y0=c + 0.5)
    ref = block_reduce(shifted, k, func=np.sum)

    xo, yo, so = _moment_sigma(out)
    xr, yr, sr = _moment_sigma(ref)
    assert abs(xo - xr) < 0.01 and abs(yo - yr) < 0.01
    assert so == pytest.approx(sr, rel=0.01)
