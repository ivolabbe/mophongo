from pathlib import Path
import sys
from collections import OrderedDict

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve as scipy_fftconvolve
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mophongo.psf import (
    DrizzlePSF,
    EffectivePSF,
    PSF,
    _growth_curve_ratio_for_plot,
    _growth_curve_ratio_plot_samples,
    _kernel_regularization,
    pad_to_shape,
    stamp_encircled_energy,
)
from mophongo.templates import _convolve2d
from mophongo.utils import (
    convolve2d as utils_convolve2d,
    fit_kernel_fourier,
    fftconvolve,
    gaussian,
    matching_kernel as utils_matching_kernel,
    resize_flux_conserving_inter_cubic,
)
from utils import make_simple_data


class _FakeEffectivePSF:
    """Minimal finite-integral ePSF provider for DrizzlePSF tests."""

    filter_pattern = "TEST"

    def __init__(self):
        self.epsf = OrderedDict({"TEST": np.ones((81, 81, 1), dtype=np.float32)})
        self.extended_epsf = {}
        self.last_eval_sum = np.nan

    def get_at_position(self, x, y, filter, rot90=0):
        return self.epsf[filter][:, :, 0]

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None):
        sigma = 2.3
        psf = 0.95 * np.exp(-0.5 * ((dx / sigma) ** 2 + (dy / sigma) ** 2))
        self.last_eval_sum = float(np.sum(psf, dtype=np.float64))
        return psf.astype(np.float32)


def _make_test_wcs(size: int = 128, pscale: float = 0.04) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [size / 2.0 + 0.5, size / 2.0 + 0.5]
    wcs.wcs.crval = [34.5, -5.2]
    wcs.wcs.cdelt = [-pscale / 3600.0, pscale / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.pixel_shape = (size, size)
    wcs.pscale = pscale
    return wcs


def _make_synthetic_dpsf(
    tmp_path,
    *,
    driz_pscale: float = 0.04,
    input_pscale: float | None = None,
) -> tuple[DrizzlePSF, _FakeEffectivePSF]:
    driz_wcs = _make_test_wcs(pscale=driz_pscale)
    flt_wcs = _make_test_wcs(pscale=input_pscale or driz_pscale)
    flt_wcs.expweight = 1.0
    header = driz_wcs.to_header()
    header["KERNEL"], header["PIXFRAC"] = "square", 0.75
    path = tmp_path / "synthetic_driz.fits"
    fits.writeto(path, np.zeros((128, 128), dtype=np.float32), header, overwrite=True)

    key = ("synthetic_flt.fits", 1)
    info = (
        [key],
        {key: flt_wcs},
        {key: Polygon(flt_wcs.calc_footprint())},
        {key: fits.Header()},
    )
    epsf = _FakeEffectivePSF()
    return DrizzlePSF(driz_image=str(path), info=info, epsf_obj=epsf), epsf


def test_psf_matching_kernel_properties():
    _, _, _, psfs, _, _ = make_simple_data()
    psf_hi = PSF.from_array(psfs[0])
    psf_lo = PSF.from_array(psfs[1])
    kernel = psf_hi.matching_kernel(psf_lo)

    assert kernel.shape == psf_lo.array.shape
    conv = _convolve2d(pad_to_shape(psf_hi.array, kernel.shape), kernel)
    np.testing.assert_allclose(conv, psf_lo.array, rtol=0, atol=3e-3)


def test_fftconvolve_preserves_even_kernel_alignment():
    image = np.zeros((8, 8))
    image[4, 4] = 1.0
    kernel = np.zeros((4, 4))
    kernel[2, 2] = 1.0

    centered = fftconvolve(image, kernel, mode="same")
    scipy_same = scipy_fftconvolve(image, kernel, mode="same")

    assert np.unravel_index(np.argmax(centered), centered.shape) == (4, 4)
    assert np.unravel_index(np.argmax(scipy_same), scipy_same.shape) == (5, 5)


def test_fftconvolve_full_matches_scipy_full():
    image = np.arange(25, dtype=float).reshape(5, 5)
    kernel = np.array([[0.0, 2.0], [1.0, -0.5]])

    np.testing.assert_allclose(
        fftconvolve(image, kernel, mode="full"),
        scipy_fftconvolve(image, kernel, mode="full"),
        rtol=0,
        atol=1e-12,
    )


def test_convolve2d_uses_true_centered_convolution_for_asymmetric_kernel():
    image = np.zeros((9, 9))
    image[4, 4] = 1.0
    kernel = np.zeros((3, 3))
    kernel[0, 2] = 1.0

    conv = _convolve2d(image, kernel)
    expected = fftconvolve(image, kernel, mode="same")
    correlation_like = fftconvolve(image, kernel[::-1, ::-1], mode="same")

    np.testing.assert_allclose(conv, expected, rtol=0, atol=1e-12)
    assert np.unravel_index(np.argmax(conv), conv.shape) != np.unravel_index(
        np.argmax(correlation_like), correlation_like.shape
    )


def test_convolve2d_preserves_even_kernel_alignment():
    image = np.zeros((8, 8))
    image[4, 4] = 1.0
    kernel = np.zeros((4, 4))
    kernel[2, 2] = 1.0

    conv = _convolve2d(image, kernel)

    assert np.unravel_index(np.argmax(conv), conv.shape) == (4, 4)


def test_utils_convolve2d_uses_shared_convolution_for_asymmetric_kernel():
    image = np.zeros((9, 9))
    image[4, 4] = 1.0
    kernel = np.zeros((3, 3))
    kernel[0, 2] = 1.0

    conv = utils_convolve2d(image, kernel)
    expected = fftconvolve(image, kernel, mode="same")
    correlation_like = fftconvolve(image, kernel[::-1, ::-1], mode="same")

    assert conv.shape == image.shape
    np.testing.assert_allclose(conv, expected, rtol=0, atol=1e-12)
    assert np.unravel_index(np.argmax(conv), conv.shape) != np.unravel_index(
        np.argmax(correlation_like), correlation_like.shape
    )


def test_utils_convolve2d_uses_shared_convolution_for_even_kernel():
    image = np.zeros((8, 8))
    image[4, 4] = 1.0
    kernel = np.zeros((4, 4))
    kernel[2, 2] = 1.0

    conv = utils_convolve2d(image, kernel)
    expected = fftconvolve(image, kernel, mode="same")

    assert conv.shape == image.shape
    np.testing.assert_allclose(conv, expected, rtol=0, atol=1e-12)
    assert np.unravel_index(np.argmax(conv), conv.shape) == (4, 4)


def test_opencv_cubic_resize_conserves_flux_and_nested_centroid():
    psf_lo = gaussian((64, 64), fwhm=5.5, x0=29.37, y0=33.61, flux=1.7)
    psf_hi = resize_flux_conserving_inter_cubic(psf_lo, 2.0)

    yy_lo, xx_lo = np.indices(psf_lo.shape, dtype=float)
    yy_hi, xx_hi = np.indices(psf_hi.shape, dtype=float)
    flux_lo = psf_lo.sum(dtype=np.float64)
    flux_hi = psf_hi.sum(dtype=np.float64)
    y_lo = float((psf_lo * yy_lo).sum() / flux_lo)
    x_lo = float((psf_lo * xx_lo).sum() / flux_lo)
    y_hi = float((psf_hi * yy_hi).sum() / flux_hi)
    x_hi = float((psf_hi * xx_hi).sum() / flux_hi)

    np.testing.assert_allclose(flux_hi, flux_lo, rtol=0, atol=5e-7)
    np.testing.assert_allclose([y_hi, x_hi], [2.0 * y_lo + 0.5, 2.0 * x_lo + 0.5], atol=2e-5)


def test_matching_kernel_preserves_input_flux_ratio_without_normalizing():
    source = gaussian((65, 65), fwhm=4.5, flux=2.0)
    target = source * 2.5
    kernel = utils_matching_kernel(source, target, recenter=False)

    np.testing.assert_allclose(kernel.sum(), target.sum() / source.sum(), rtol=0, atol=5e-10)


def test_growth_curve_ratio_plot_samples_start_above_point_seven_pixel():
    radii = np.array([0.0, 0.5, 0.7, 1.0, 1.5, 2.0])
    numerator = np.array([1.0, 2.0, 3.0, 4.0, 8.0, 16.0])
    denominator = np.array([1.0, 0.0, 1.5, 2.0, 4.0, 8.0])

    plot_radii, ratio = _growth_curve_ratio_for_plot(radii, numerator, denominator)

    np.testing.assert_allclose(plot_radii, [1.0, 1.5, 2.0])
    np.testing.assert_allclose(ratio, [2.0, 2.0, 2.0])


def test_growth_curve_ratio_plot_samples_dense_near_point_seven_pixel():
    source = PSF.gaussian(101, 2.0, 2.0).array
    target = PSF.gaussian(101, 3.0, 3.0).array

    plot_radii, ratio = _growth_curve_ratio_plot_samples(source, target, 50.0)

    assert plot_radii[0] > 0.7
    assert plot_radii[0] < 0.75
    assert np.count_nonzero(plot_radii < 1.0) > 3
    assert np.all(np.isfinite(ratio))


def test_unit_template_kernel_maps_to_native_target_flux():
    source_native = np.zeros((65, 65), dtype=float)
    source_native[32, 32] = 0.95
    target_native = np.zeros_like(source_native)
    target_native[32, 32] = 0.80
    source_unit = source_native / source_native.sum()
    flux_true = 2.0
    image = flux_true * target_native

    class UnitWindow:
        def __call__(self, shape):
            return np.ones(shape, dtype=float)

    native_kernel = utils_matching_kernel(
        source_native,
        target_native,
        window=UnitWindow(),
        recenter=False,
    )
    unit_source_kernel = utils_matching_kernel(
        source_unit,
        target_native,
        window=UnitWindow(),
        recenter=False,
    )

    native_kernel_template = fftconvolve(source_unit, native_kernel, mode="same")
    unit_kernel_template = fftconvolve(source_unit, unit_source_kernel, mode="same")

    def fit_flux(template):
        return float(np.sum(template * image) / np.sum(template * template))

    np.testing.assert_allclose(
        fit_flux(native_kernel_template),
        flux_true * source_native.sum(),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(fit_flux(unit_kernel_template), flux_true, rtol=0, atol=1e-12)
    np.testing.assert_allclose(unit_source_kernel.sum(), target_native.sum(), rtol=0, atol=1e-12)


def test_psf_from_array_preserves_native_sum():
    arr = gaussian((21, 21), fwhm=3.0, flux=2.5)
    psf = PSF.from_array(arr)

    np.testing.assert_allclose(psf.array.sum(), arr.sum(), rtol=0, atol=1e-12)


def test_drizzlepsf_full_stamp_conserves_finite_epsf_flux(tmp_path):
    dpsf, epsf = _make_synthetic_dpsf(tmp_path, driz_pscale=0.04, input_pscale=0.08)
    ra, dec = dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0)

    cube = dpsf.get_psf_radec(
        [(float(ra), float(dec))],
        filter="TEST",
        size=61,
        parity="any",
    )

    assert cube.shape == (1, 61, 61)
    np.testing.assert_allclose(
        np.sum(cube[0], dtype=np.float64),
        epsf.last_eval_sum,
        rtol=0,
        atol=2e-6,
    )


def test_effectivepsf_jwst_eval_uses_stpsf_plane_center():
    epsf = EffectivePSF()
    epsf.eval_psf_type = "NRC"
    epsf.eval_psf_oversample = 4
    yy, xx = np.indices((260, 260), dtype=float)
    psf_xy = np.exp(-0.5 * (((yy - 129.5) / 4.0) ** 2 + ((xx - 129.5) / 4.0) ** 2))

    value = epsf.eval_ePSF(psf_xy, np.array([[0.0]]), np.array([[0.0]]))[0, 0]
    expected = map_coordinates(psf_xy, np.array([[129.5], [129.5]]), order=3)[0]

    np.testing.assert_allclose(value, expected, rtol=0, atol=2e-6)


def test_drizzlepsf_partial_stamp_matches_full_stamp_crop(tmp_path):
    dpsf, _epsf = _make_synthetic_dpsf(tmp_path, driz_pscale=0.04, input_pscale=0.08)
    ra, dec = dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0)

    full = dpsf.get_psf_radec([(float(ra), float(dec))], filter="TEST", size=61, parity="any")[0]
    central = dpsf.get_psf_radec([(float(ra), float(dec))], filter="TEST", size=9, parity="any")[0]
    y0 = (full.shape[0] - central.shape[0]) // 2
    x0 = (full.shape[1] - central.shape[1]) // 2

    np.testing.assert_allclose(
        central,
        full[y0:y0 + central.shape[0], x0:x0 + central.shape[1]],
        rtol=0,
        atol=0,
    )


def test_drizzlepsf_grid_image_drizzles_onto_the_nesting_grid(tmp_path):
    """With ``grid_image`` the stamps go onto the detection grid that the mosaic nests in.

    The mosaic still gives the drizzle parameters and the footprint. Drizzling onto the
    finer grid loses nothing: the 2x2 block sums of the 0.04" stamp are the 0.08" stamp.
    """
    import pytest

    lo_wcs, hi_wcs = _make_test_wcs(size=64, pscale=0.08), _make_test_wcs(size=128, pscale=0.04)
    lo_hdr = lo_wcs.to_header()
    lo_hdr["KERNEL"], lo_hdr["PIXFRAC"] = "square", 1.0
    fits.writeto(tmp_path / "lo.fits", np.zeros((64, 64), np.float32), lo_hdr)
    fits.writeto(tmp_path / "hi.fits", np.zeros((128, 128), np.float32), hi_wcs.to_header())
    flt_wcs = _make_test_wcs(size=48, pscale=0.11)
    flt_wcs.expweight = 1.0
    key = ("synthetic_flt.fits", 1)

    def make(**kw):
        info = ([key], {key: flt_wcs}, {key: Polygon(flt_wcs.calc_footprint())}, {key: fits.Header()})
        return DrizzlePSF(driz_image=str(tmp_path / "lo.fits"), info=info,
                          epsf_obj=_FakeEffectivePSF(), **kw)

    on_lo, on_hi = make(), make(grid_image=str(tmp_path / "hi.fits"))
    assert on_lo.driz_pscale == pytest.approx(0.08)
    assert on_hi.driz_pscale == pytest.approx(0.04)
    assert on_hi.driz_footprint.equals(on_lo.driz_footprint)

    ra, dec = (float(v) for v in lo_wcs.pixel_to_world_values(31.3, 31.3))
    stamp_lo = on_lo.get_psf_radec([(ra, dec)], filter="TEST", size=16)[0]
    stamp_hi = on_hi.get_psf_radec([(ra, dec)], filter="TEST", size=32)[0]
    np.testing.assert_allclose(stamp_hi.reshape(16, 2, 16, 2).sum(axis=(1, 3)), stamp_lo,
                               rtol=0, atol=1e-6 * stamp_lo.max())


def test_drizzlepsf_grid_image_reaches_the_whole_nesting_grid(tmp_path):
    """get_psf_radec cuts the stamp grid from the ``grid_image`` pixels, not the mosaic's.

    The detection grid has twice the pixels of the mosaic along each axis. A position in
    the far corner sits at detection-grid pixels beyond the mosaic array; cutting there
    from the mosaic array raised NoOverlapError (A2744 F560W trial, 2026-12-14).
    """
    lo_wcs, hi_wcs = _make_test_wcs(size=64, pscale=0.08), _make_test_wcs(size=128, pscale=0.04)
    lo_hdr = lo_wcs.to_header()
    lo_hdr["KERNEL"], lo_hdr["PIXFRAC"] = "square", 1.0
    fits.writeto(tmp_path / "lo.fits", np.zeros((64, 64), np.float32), lo_hdr)
    fits.writeto(tmp_path / "hi.fits", np.zeros((128, 128), np.float32), hi_wcs.to_header())
    flt_wcs = _make_test_wcs(size=48, pscale=0.11)
    flt_wcs.expweight = 1.0
    key = ("synthetic_flt.fits", 1)

    def make(**kw):
        info = ([key], {key: flt_wcs}, {key: Polygon(flt_wcs.calc_footprint())}, {key: fits.Header()})
        return DrizzlePSF(driz_image=str(tmp_path / "lo.fits"), info=info,
                          epsf_obj=_FakeEffectivePSF(), **kw)

    on_lo, on_hi = make(), make(grid_image=str(tmp_path / "hi.fits"))
    ra, dec = (float(v) for v in lo_wcs.pixel_to_world_values(50.3, 50.3))
    x_hi, y_hi = on_hi.driz_wcs.world_to_pixel_values(ra, dec)
    assert min(x_hi, y_hi) > 64 + 16  # no overlap with a 64 x 64 array for a 32-pixel stamp
    stamp_lo = on_lo.get_psf_radec([(ra, dec)], filter="TEST", size=16)[0]
    stamp_hi = on_hi.get_psf_radec([(ra, dec)], filter="TEST", size=32)[0]
    np.testing.assert_allclose(stamp_hi.reshape(16, 2, 16, 2).sum(axis=(1, 3)), stamp_lo,
                               rtol=0, atol=1e-6 * stamp_lo.max())


def test_basis_kernel_fit_preserves_native_flux_ratio_without_normalizing():
    source = np.zeros((9, 9), dtype=float)
    source[4, 4] = 2.0
    target = np.zeros_like(source)
    target[4, 4] = 5.0
    basis = np.zeros((9, 9, 1), dtype=float)
    basis[4, 4, 0] = 1.0

    kernel, coeffs = fit_kernel_fourier(source, target, basis)

    np.testing.assert_allclose(coeffs[0], 2.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(kernel.sum(), target.sum() / source.sum(), rtol=0, atol=1e-12)


def test_kernel_regularization_defaults_to_cancellation_only():
    kernel = np.array(
        [
            [0.0, -0.25, 0.0],
            [-0.25, 2.0, -0.25],
            [0.0, -0.25, 0.0],
        ],
        dtype=float,
    )
    regularization, high_frequency, cancellation = _kernel_regularization(kernel)

    assert high_frequency > 0
    assert cancellation > 0
    np.testing.assert_allclose(regularization, cancellation**2)


def test_regularized_matching_kernel_writes_method_diagnostic(tmp_path):
    source = PSF.gaussian(31, 1.5, 1.5).array
    target = PSF.gaussian(31, 2.5, 2.5).array

    result = PSF.from_array(source).optimize_matching_kernel_regularization(
        PSF.from_array(target),
        method="wiener",
        reg_grid=np.array([1e-4, 1e-3]),
        l2_weight=1.0,
        diagnostic_path=tmp_path,
        source_label="F444W",
        target_label="F770W (target)",
        diagnostic_note="unit-test PSF pair",
    )

    assert result.method == "wiener"
    diagnostic = tmp_path / "diagnostic_wiener.png"
    assert diagnostic.exists()
    assert diagnostic.stat().st_size > 0


def test_regularized_matching_kernel_default_lambda_range():
    source = PSF.gaussian(21, 1.3, 1.3).array
    target = PSF.gaussian(21, 2.1, 2.1).array

    result = PSF.from_array(source).optimize_matching_kernel_regularization(
        PSF.from_array(target),
        method="wiener",
        l2_weight=1.0,
    )

    np.testing.assert_allclose(result.reg_grid[0], 1e-6)
    np.testing.assert_allclose(result.reg_grid[-1], 1e-1)


# ----------------------------------------------------------------------
# realized encircled energy of drizzled stamps
# ----------------------------------------------------------------------


def test_stamp_encircled_energy_delta_stamp():
    """A central delta encloses everything, inside the circle and the box."""
    stamp = np.zeros((20, 20))
    stamp[10, 10] = 0.9

    ee = stamp_encircled_energy(stamp, 0.08)

    np.testing.assert_allclose(ee["ee_box"], 0.9)
    np.testing.assert_allclose(ee["ee_circ"], 0.9)
    np.testing.assert_allclose(ee["r_circ"], 0.5 * 20 * 0.08)


def test_stamp_encircled_energy_box_exceeds_circle():
    """The square stamp circumscribes the circle, so it holds the corners too."""
    stamp = PSF.gaussian(41, 20.0).array

    ee = stamp_encircled_energy(stamp, 0.04)

    assert ee["ee_box"] > ee["ee_circ"]
    np.testing.assert_allclose(ee["ee_box"], stamp.sum(), rtol=1e-12)


def test_stamp_encircled_energy_half_light_radius():
    """r_ee reproduces the Gaussian half-light radius, 1.1774 sigma = fwhm / 2.

    Tolerance covers the shell-quantization bias: r_ee is the radius of the
    first sorted pixel whose cumulative sum reaches the fraction, so it lands
    just outside the true radius.
    """
    fwhm, pscale = 8.0, 0.04
    stamp = PSF.gaussian(81, fwhm).array

    ee = stamp_encircled_energy(stamp, pscale, ee_fraction=0.5)

    np.testing.assert_allclose(ee["r_ee"], 0.5 * fwhm * pscale, rtol=0.05)


def test_stamp_encircled_energy_unreachable_fraction_is_nan():
    stamp = PSF.gaussian(41, 6.0).array * 0.5

    ee = stamp_encircled_energy(stamp, 0.04, ee_fraction=0.95)

    assert np.isnan(ee["r_ee"])


def test_stamp_encircled_energy_cube_averages_and_ignores_nans():
    """Cubes reduce to mean per-stamp scalars; non-finite pixels count as zero."""
    stamp = PSF.gaussian(31, 5.0).array
    cube = np.stack([stamp, 0.5 * stamp])
    cube[1, 0, 0] = np.nan

    ee = stamp_encircled_energy(cube, 0.04)
    single = stamp_encircled_energy(stamp, 0.04)

    np.testing.assert_allclose(ee["ee_box"], 0.75 * single["ee_box"], rtol=1e-4)
    np.testing.assert_allclose(ee["ee_circ"], 0.75 * single["ee_circ"], rtol=1e-4)


def test_stamp_encircled_energy_rejects_bad_input():
    import pytest

    with pytest.raises(ValueError):
        stamp_encircled_energy(np.zeros(5), 0.08)
    with pytest.raises(ValueError):
        stamp_encircled_energy(np.zeros((5, 5)), 0.0)


def test_record_realized_ee_sets_delivered_metadata():
    """get_psf_radec's bookkeeping reports the cube, not the request."""
    dpsf = object.__new__(DrizzlePSF)
    dpsf.driz_pscale = 0.08
    cube = np.stack([PSF.gaussian(20, 10.0).array * 0.9] * 3)

    dpsf._record_realized_ee(cube, 0.95)

    np.testing.assert_allclose(dpsf.psf_size, 20 * 0.08)
    np.testing.assert_allclose(dpsf.ee_box, cube[0].sum(), rtol=1e-6)
    assert dpsf.ee_circ < dpsf.ee_box
    assert dpsf.ee_fraction_request == 0.95
    # 0.95 is unreachable inside a 0.9-sum stamp: recorded as unmet, not invented
    assert np.isnan(dpsf.r_ee)


def test_record_realized_ee_leaves_metadata_unset_for_ragged_cube():
    dpsf = object.__new__(DrizzlePSF)
    dpsf.driz_pscale = 0.08
    dpsf.psf_size = dpsf.ee_box = dpsf.ee_circ = None

    dpsf._record_realized_ee(np.zeros((0,)), None)

    assert dpsf.psf_size is None
    assert dpsf.ee_box is None
    assert dpsf.ee_fraction_request is None


def test_miri_exposure_enters_the_psf_only_where_the_mosaic_has_its_data(tmp_path):
    """A MIRI image gives no sky data through its 4QPM coronagraphs (x < 366, y < 754).

    Two exposures cover one position: A sees it with its imager; B through a 4QPM, in the
    Lyot field, or with its imager. The PSF there must hold B only in the last two cases.
    """
    from astropy.table import Table

    scale = 0.11 / 3600

    def row(name, x, y, shape=(1032, 1024)):
        # the test position (34.5, -5.2) falls on 0-based pixel (x, y)
        return dict(file=name, ext=1, exptime=100.0, crpix1=x + 1.0, crpix2=y + 1.0, crval1=34.5,
                    crval2=-5.2, cd1_1=-scale, cd1_2=0.0, cd2_1=0.0, cd2_2=scale,
                    ctype1="RA---TAN", ctype2="DEC--TAN", naxis=2, naxis1=shape[0], naxis2=shape[1])

    grid = _make_test_wcs()
    fits.writeto(tmp_path / "drz.fits", np.zeros((128, 128), np.float32), grid.to_header())

    class Recorder(_FakeEffectivePSF):
        def get_at_position(self, x, y, filter, rot90=0):
            self.seen.append((round(x), round(y)))
            return super().get_at_position(x, y, filter)

    def frames_in_psf(*rows):
        Table(rows).write(tmp_path / "wcs.csv", overwrite=True)
        epsf = Recorder()
        epsf.seen = []
        dpsf = DrizzlePSF(driz_image=str(tmp_path / "drz.fits"), csv_file=str(tmp_path / "wcs.csv"),
                          epsf_obj=epsf)
        assert dpsf.get_psf(34.5, -5.2, filter="TEST", wcs_slice=grid, npix=10).sum() > 0
        return epsf.seen

    imager = row("jw1_mirimage_cal.fits", 700, 500)
    assert frames_in_psf(imager, row("jw2_mirimage_cal.fits", 150, 300)) == [(700, 500)]
    assert frames_in_psf(imager, row("jw2_mirimage_cal.fits", 320, 900)) == [(700, 500)]
    assert frames_in_psf(imager, row("jw2_mirimage_cal.fits", 150, 900)) == [(700, 500), (150, 900)]
    assert frames_in_psf(imager, row("jw2_mirimage_cal.fits", 400, 300)) == [(700, 500), (400, 300)]
    # a MIRI subarray and every other detector have data on the whole array
    assert len(frames_in_psf(imager, row("jw2_mirimage_cal.fits", 150, 300, (512, 512)))) == 2
    assert len(frames_in_psf(imager, row("jw2_nrcalong_cal.fits", 150, 300, (2048, 2048)))) == 2


def test_the_psf_of_a_region_is_taken_inside_it():
    """The centroid of a concave or two-part region lies in another region, where other exposures overlap."""
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Point, box

    from mophongo.pipeline import Pipeline
    from mophongo.psf_map import PSFRegionMap

    ell = Polygon([(0, 0), (40, 0), (40, 4), (4, 4), (4, 40), (0, 40)])
    pair = MultiPolygon([box(100, 0, 110, 10), box(130, 0, 140, 10)])
    square = box(100, 100, 110, 110)
    assert not ell.contains(ell.centroid) and not pair.contains(pair.centroid)
    prm = PSFRegionMap(regions=gpd.GeoDataFrame({"psf_key": [0, 1, 2]}, geometry=[ell, pair, square]))
    points = [Point(p) for p in Pipeline._centroids(prm)]
    assert ell.contains(points[0]) and pair.contains(points[1])
    assert points[2].equals(square.centroid)                   # unchanged where the centroid is inside
