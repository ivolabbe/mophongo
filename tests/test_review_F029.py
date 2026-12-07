"""Review finding F029: pixels without weight inside the measurement aperture.

``load_data`` sets uncovered science pixels to 0 with weight 0, so the residual
(image minus model) holds minus the model there. Summed in the aperture, that
biased ``ap_flux_<i>`` and ``ap_flux_est3_<i>`` low for any source whose
aperture reaches a coverage edge or hole, while the fitted ``flux_<i>`` was
right. The aperture pass now zeroes the residual where the weight is zero or
not finite, so the model stands in for the missing pixels, and the error terms
count the template share the fit removed over the pixels with weight only.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS
from scipy.signal import fftconvolve

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.pipeline import _aperture_variances
from mophongo.psf import PSF
from mophongo.templates import Templates

PSCALE = 0.1  # arcsec / pixel
SIGMA = 0.5  # per-pixel noise of the fitted band
FLUX = 100.0


def _wcs(shape: tuple[int, int]) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.cdelt = [-PSCALE / 3600.0, PSCALE / 3600.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _gaussian_kernel(size: int, fwhm: float) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size] - size // 2
    g = np.exp(-(xx**2 + yy**2) / (2 * (fwhm / 2.3548) ** 2))
    return g / g.sum()


def _run(
    centers: list[tuple[float, float]],
    shape: tuple[int, int],
    hole: np.ndarray,
    sigma: float,
) -> Table:
    """Fit identical isolated point sources; ``hole`` is zero science and weight.

    Band 0 is sharp (FWHM 2 px) and noise-free; band 1 is band 0 convolved to
    FWHM 4 px plus white noise of ``sigma`` (0 for a noise-free run).
    """
    s_hi = 2.0 / 2.3548
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    hi = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    for k, (px, py) in enumerate(centers, start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        hi += FLUX * np.exp(-r2 / (2 * s_hi**2)) / (2 * np.pi * s_hi**2)
        segmap[r2 < 5**2] = k
    kernel = _gaussian_kernel(31, np.sqrt(4.0**2 - 2.0**2))
    lo = fftconvolve(hi, kernel, mode="same")
    if sigma > 0:
        lo = lo + sigma * np.random.default_rng(3).standard_normal(shape)
    wht = np.full(shape, 1.0 / sigma**2 if sigma > 0 else 1.0)
    lo[hole] = 0.0  # what load_data writes for an uncovered pixel
    wht[hole] = 0.0

    n = len(centers)
    catalog = Table(
        {
            "id": np.arange(1, n + 1),
            "x": [float(c[0]) for c in centers],
            "y": [float(c[1]) for c in centers],
            "kron_flux": np.full(n, 150.0),
            "aper_flux": np.full(n, 100.0),
            "kron_radius": np.full(n, 0.4),
        }
    )
    tmpls = Templates.from_image(hi, segmap, list(zip(catalog["x"], catalog["y"])))
    table, _res, _pipe = pipeline.run(
        [hi, lo],
        segmap,
        catalog=catalog,
        weights=[np.ones(shape), wht],
        kernels=[None, kernel],
        templates=tmpls,
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[PSF.gaussian(41, fwhm=2.0).array, PSF.gaussian(41, fwhm=4.0).array],
        config=FitConfig(
            fit_method="lls",
            reg_flux=0.0,
            fit_astrometry_niter=0,
            fit_astrometry_joint=False,
            astrom_minimum_snr=0.0,
            phot={
                "aperture_ee": 0.70,
                "units": "arcsec",
                "kron_flux_col": "kron_flux",
                "aper_flux_col": "aper_flux",
                "kron_radius_col": "kron_radius",
            },
        ),
    )
    return table


@pytest.mark.parametrize("dx", [1, 0])
def test_zero_weight_pixels_in_the_aperture_do_not_bias_the_aperture_fluxes(dx: int) -> None:
    """Noise-free: a partly uncovered source measures what a covered one does.

    Source 2 has the pixels from ``dx`` right of its center on zero weight and
    zero science: 39% (dx = 1) and 61% (dx = 0) of its 2.83 px aperture.
    """
    shape = (96, 192)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    hole = (xx >= 144 + dx) & (xx < 170) & (np.abs(yy - 48) < 20)
    table = _run([(48.0, 48.0), (144.0, 48.0)], shape, hole, sigma=0.0)

    covered, partial = table[0], table[1]
    # the fit ignores the hole; the aperture sums must as well
    assert partial["flux_1"] == pytest.approx(covered["flux_1"], rel=1e-3)
    for col in ("ap_flux_1", "ap_flux_ee_1", "ap_flux_corr_1", "ap_flux_cat_1", "ap_flux_est3_1"):
        assert partial[col] == pytest.approx(covered[col], rel=0.01), col
    assert abs(float(partial["ap_res_1"])) < 0.01 * float(covered["ap_flux_est3_1"])


def test_aperture_errors_match_the_scatter_of_partly_uncovered_sources() -> None:
    """256 noise draws of one source with 39% of its aperture uncovered.

    The residual sums now skip the hole, so their variance is that of the
    pixels with weight less the template share the fit took out of those
    pixels; the model, which fills the hole, adds its amplitude error there.
    """
    n_side, step = 16, 36
    shape = (n_side * step, n_side * step)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    centers = [
        (step // 2 + i * step, step // 2 + j * step) for j in range(n_side) for i in range(n_side)
    ]
    hole = np.zeros(shape, dtype=bool)
    for px, py in centers:
        hole |= (xx >= px + 1) & (xx < px + step // 2 - 2) & (np.abs(yy - py) < step // 2 - 2)
    table = _run(centers, shape, hole, sigma=SIGMA)

    for flux, err in (("ap_flux_1", "ap_err_1"), ("ap_flux_est3_1", "ap_err_est3_1")):
        assert np.all(np.isfinite(table[err])), err
        # 256 draws fix a standard deviation to 4.4%
        ratio = float(np.std(table[flux]) / np.median(table[err]))
        assert ratio == pytest.approx(1.0, abs=0.1), f"{flux}: scatter/error = {ratio:.3f}"

    # the residual term alone, which the model term outweighs inside est3
    alpha = np.asarray(
        table["ap_model_1"] / table["flux_1"] * table["cor_1"] * table["totcor_cat"]
    )
    var_res = np.asarray(table["ap_err_est3_1"]) ** 2 - (alpha * table["err_1"]) ** 2
    assert np.median(var_res) > 0
    assert np.std(table["ap_res_1"]) == pytest.approx(np.sqrt(np.median(var_res)), rel=0.12)


def test_uncovered_pixels_add_the_model_error_and_keep_the_covered_result() -> None:
    """``t_disk_valid`` < ``t_disk``: the model's error on the missing pixels."""
    var_ap, var_res = _aperture_variances(6.0, 6.0, 0.7, 0.5, err=3.0, err_pred=3.0, t_disk_valid=0.5)
    assert var_ap == pytest.approx(6.0 + (0.7**2 - 0.5**2) * 3.0**2)
    assert var_res == pytest.approx(6.0 - (0.5 * 3.0) ** 2)
    # a covered disk gives the same numbers as before the argument existed
    assert _aperture_variances(6.0, 5.0, 0.7, 0.6, 5.0, 3.0, t_disk_valid=0.7) == (
        _aperture_variances(6.0, 5.0, 0.7, 0.6, 5.0, 3.0)
    )
