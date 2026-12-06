"""Regression tests for the catalog.py findings of the 2026-12-06 pre-release review.

Each test names the review finding it covers. All inputs are small synthetic
arrays; nothing here touches the network or the release data.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import mophongo
import mophongo.catalog as mcat
from mophongo.catalog import Catalog


def _gauss_image(
    shape: tuple[int, int],
    sources: list[tuple[float, float, float]],
    sigma: float = 1.5,
    noise: float = 1e-3,
    seed: int = 0,
) -> np.ndarray:
    """Noise plus unit-normalized circular Gaussians given as (x, y, flux)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = rng.normal(0.0, noise, shape)
    for x0, y0, flux in sources:
        r2 = (xx - x0) ** 2 + (yy - y0) ** 2
        img += flux * np.exp(-0.5 * r2 / sigma**2) / (2 * np.pi * sigma**2)
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# F041 calibrate_ivar_with_bg_median
# ---------------------------------------------------------------------------


def test_calibrate_ivar_with_bg_median_returns_finite_maps() -> None:
    """F041: the function read ``bgmask`` before assigning it (UnboundLocalError)."""
    rng = np.random.default_rng(0)
    sci = rng.normal(0.0, 1.0, (256, 256)).astype(np.float32) + 0.5
    yy, xx = np.mgrid[:256, :256]
    sci += 50 * np.exp(-0.5 * ((xx - 128) ** 2 + (yy - 100) ** 2) / 3.0**2)
    wht = np.ones_like(sci)

    ivar, bg = mcat.calibrate_ivar_with_bg_median(sci, wht)

    assert ivar.shape == sci.shape and bg.shape == sci.shape
    assert np.all(np.isfinite(ivar)) and np.all(np.isfinite(bg))


# ---------------------------------------------------------------------------
# F011 find_saturated_stars
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nbin", [2, 4, 8])
def test_find_saturated_stars_returns_full_resolution_center(nbin: int) -> None:
    """F011: centroids were read with ``.value`` (AttributeError) and mapped
    back to full resolution with ``(x + (k-1)/2) * k``, off by ``(k-1)**2/2``.
    """
    x0, y0 = 203.5, 147.5  # a binned-pixel center or edge for nbin 2, 4, 8
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:384, :384]
    r2 = (xx - x0) ** 2 + (yy - y0) ** 2
    sci = (5000.0 * np.exp(-0.5 * r2 / 12.0**2) + rng.normal(0, 1, r2.shape)).astype(np.float32)
    wht = np.ones_like(sci)
    wht[r2 < 14.0**2] = 0.0  # saturated core

    tab = mcat.find_saturated_stars(sci, wht, nbin=nbin)

    sat = tab[np.asarray(tab["sat_flag"], dtype=bool)]
    assert len(sat) == 1
    assert abs(float(sat["x"][0]) - x0) < 0.25
    assert abs(float(sat["y"][0]) - y0) < 0.25
