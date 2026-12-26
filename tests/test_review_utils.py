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

    At this size the function shifts the PSF by +(k - 1) / 2 pixels and then
    block-sums it. The result must match block-summing a PSF that was built at
    the shifted center, to well within one percent in width.
    """
    n, k, fwhm = 53, 2, 3.0
    c = (n - 1) / 2
    psf = utils.gaussian(n, fwhm=fwhm, x0=c, y0=c)
    out = utils.downsample_psf(psf, k)

    shifted = utils.gaussian(n, fwhm=fwhm, x0=c + 0.5, y0=c + 0.5)
    ref = block_reduce(shifted, k, func=np.sum)

    xo, yo, so = _moment_sigma(out)
    xr, yr, sr = _moment_sigma(ref)
    assert abs(xo - xr) < 0.01 and abs(yo - yr) < 0.01
    assert so == pytest.approx(sr, rel=0.01)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_downsample_psf_keeps_the_kernel_centered(k: int) -> None:
    """A kernel centered on n // 2 stays centered on M // 2 for every size, also a non-square one."""
    for n in range(99, 105):
        ny, nx = n, n + 1
        kernel = utils.gaussian((ny, nx), fwhm=6.0 * k, x0=nx // 2, y0=ny // 2)
        out = utils.downsample_psf(kernel, k)
        xo, yo, _ = _moment_sigma(out)
        assert (xo, yo) == pytest.approx((out.shape[1] // 2, out.shape[0] // 2), abs=0.02), (n, k)


# ---------------------------------------------------------------------------
# F009: rebin_wcs and retile_blocked
# ---------------------------------------------------------------------------


def _tan_wcs(use_cd: bool, shape: tuple[int, int] = (64, 96)) -> WCS:
    """Small TAN WCS at 0.04 arcsec per pixel with array shape (ny, nx)."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [34.0, -5.0]
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    s = 0.04 / 3600.0
    if use_cd:
        w.wcs.cd = np.array([[-s, 0.0], [0.0, s]])
    else:
        w.wcs.cdelt = [-s, s]
    w.array_shape = shape
    return w


@pytest.mark.parametrize("use_cd", [True, False])
def test_rebin_wcs_bins_pixels_on_the_same_sky(use_cd: bool) -> None:
    """F009: rebin_wcs(wcs, 2) gives a 2x coarser WCS on the same sky (no NameError)."""
    w = _tan_wcs(use_cd)
    w2 = utils.rebin_wcs(w, 2)
    np.testing.assert_allclose(
        proj_plane_pixel_scales(w2), 2 * proj_plane_pixel_scales(w), rtol=1e-9
    )
    # new pixel (0, 0) is the center of the first 2 x 2 block of the old grid
    np.testing.assert_allclose(
        w2.pixel_to_world_values(0.0, 0.0), w.pixel_to_world_values(0.5, 0.5), atol=1e-9
    )
    assert tuple(w2.array_shape) == (32, 48)


def test_retile_blocked_returns_block_contiguous_copy() -> None:
    """F009: retile_blocked runs (no NameError) and returns the blocks in order."""
    B = 4
    arr = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)
    blocked, hh, ww, seconds, nbytes = utils.retile_blocked(arr, B)
    assert (hh, ww) == (8, 12)
    assert seconds >= 0.0 and nbytes == 2 * arr.nbytes
    tiles = np.asarray(blocked).reshape(8 // B, 12 // B, B, B)
    for i in range(8 // B):
        for j in range(12 // B):
            np.testing.assert_array_equal(tiles[i, j], arr[i * B : (i + 1) * B, j * B : (j + 1) * B])


# ---------------------------------------------------------------------------
# F189: CircularApertureProfile
# ---------------------------------------------------------------------------


def test_circular_aperture_profile_accepts_pixel_scale_without_norm_radius() -> None:
    """F189: pixel_scale given and norm_radius left at None no longer raises TypeError."""
    img = utils.gaussian(41, fwhm=4.0)
    prof = utils.CircularApertureProfile(img, pixel_scale=0.04)
    assert prof.norm_radius is None
    # control: an arcsec norm_radius is still converted to pixels
    prof2 = utils.CircularApertureProfile(img, pixel_scale=0.04, norm_radius=0.2)
    assert prof2.norm_radius == pytest.approx(5.0)


def test_circular_aperture_profile_plot_other_without_names() -> None:
    """F189: plot_other works for profiles built without a name."""
    img = utils.gaussian(41, fwhm=4.0)
    a = utils.CircularApertureProfile(img, norm_radius=5.0)
    b = utils.CircularApertureProfile(img, norm_radius=5.0)
    ax = a.plot_other(b)
    assert len(ax) == 3
    matplotlib.pyplot.close("all")


# ---------------------------------------------------------------------------
# F188: compare_psf_to_star(register_psf=True)
# ---------------------------------------------------------------------------


def test_compare_psf_to_star_registers_psf_onto_star(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F188: register_psf=True completes and moves the PSF onto the star.

    The PSF must move by the measured centroid offset (star minus PSF), in x
    for a star offset in x. The code measures both centroids with
    centroid_quadratic in a box at the stamp center, so the offset it applies
    is that estimate (1.13 px here for a 1.0 px offset), not the true one.
    """
    n = 61
    c = (n - 1) / 2
    psf = utils.gaussian(n, fwhm=4.0, x0=c, y0=c)
    star = 100.0 * utils.gaussian(n, fwhm=4.2, x0=c + 1.0, y0=c)  # star +1 px in x

    captured: dict[str, np.ndarray] = {}
    orig_shift = scipy.ndimage.shift

    def spy(arr: np.ndarray, s: object, *args: object, **kwargs: object) -> np.ndarray:
        res = orig_shift(arr, s, *args, **kwargs)
        captured["out"] = res
        return res

    monkeypatch.setattr(scipy.ndimage, "shift", spy)
    utils.compare_psf_to_star(
        star, psf, pixel_scale=0.04, Rnorm=0.5, clean=False,
        register_psf=True, to_file=str(tmp_path / "cmp.png"),
    )
    matplotlib.pyplot.close("all")

    offset = centroid_quadratic(star, xpeak=n // 2, ypeak=n // 2) - centroid_quadratic(
        psf, xpeak=n // 2, ypeak=n // 2
    )
    assert offset[0] > 0.9 and abs(offset[1]) < 0.01
    xr, yr, _ = _moment_sigma(captured["out"])
    np.testing.assert_allclose([xr, yr], [c + offset[0], c + offset[1]], atol=0.02)


# ---------------------------------------------------------------------------
# F186: no logging.basicConfig at import
# ---------------------------------------------------------------------------


def test_import_mophongo_leaves_root_logger_unconfigured() -> None:
    """F186: importing mophongo adds no handler to the root logger."""
    code = (
        "import logging, mophongo, mophongo.utils, mophongo.pipeline, mophongo.cli\n"
        "root = logging.getLogger()\n"
        "print(len(root.handlers), root.level)\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env=_subprocess_env(), check=True,
    )
    n_handlers, level = res.stdout.split()[-2:]
    assert int(n_handlers) == 0
    assert int(level) == logging.WARNING


@pytest.mark.parametrize("verbose", [False, True])
def test_cli_verbose_flag_sets_log_level(tmp_path: Path, verbose: bool) -> None:
    """F186: ``mophongo -v`` enables DEBUG records; without it INFO records still print."""
    out = tmp_path / "default.json"
    argv = (["-v"] if verbose else []) + ["config", str(out)]
    code = (
        "import logging\n"
        "from mophongo.cli import main\n"
        f"main({argv!r})\n"
        "logging.getLogger('mophongo.cli').info('info-record')\n"
        "logging.getLogger('mophongo.cli').debug('debug-record')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env=_subprocess_env(), check=True, cwd=tmp_path,
    )
    assert out.exists()
    assert "info-record" in res.stderr
    assert ("debug-record" in res.stderr) is verbose


# ---------------------------------------------------------------------------
# F010: write_wcs_csv
# ---------------------------------------------------------------------------


def _write_frame(path: Path, crval1: float) -> None:
    """Write a small stage-2-like frame with a SCI extension carrying a WCS."""
    hdr = fits.Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    hdr["CRPIX1"], hdr["CRPIX2"] = 4.5, 4.5
    hdr["CRVAL1"], hdr["CRVAL2"] = crval1, -5.0
    hdr["CD1_1"], hdr["CD1_2"], hdr["CD2_1"], hdr["CD2_2"] = -1e-5, 0.0, 0.0, 1e-5
    hdr["XPOSURE"] = 100.0
    sci = fits.ImageHDU(np.zeros((8, 8), dtype=np.float32), header=hdr, name="SCI")
    fits.HDUList([fits.PrimaryHDU(), sci]).writeto(path)


def test_write_wcs_csv_writes_one_row_per_frame(tmp_path: Path) -> None:
    """F010: write_wcs_csv reads every frame header instead of skipping the loop."""
    for i in range(3):
        _write_frame(tmp_path / f"jw0123400100{i}_02101_00001_mirimage_cal.fits", 34.4 + 0.001 * i)
    out_csv = tmp_path / "frames_wcs.csv"
    path, nrows = utils.write_wcs_csv(str(tmp_path / "*_cal.fits"), out_csv=str(out_csv))
    assert Path(path) == out_csv
    assert nrows == 3
    lines = out_csv.read_text().splitlines()
    assert len(lines) == 4
    header = lines[0].split(",")
    crval1 = [float(ln.split(",")[header.index("crval1")]) for ln in lines[1:]]
    np.testing.assert_allclose(crval1, [34.4, 34.401, 34.402])


def test_write_wcs_csv_raises_and_keeps_existing_csv_when_no_header_is_read(
    tmp_path: Path,
) -> None:
    """F010: if no frame can be read, raise instead of writing a header-only table."""
    for i in range(2):
        (tmp_path / f"bad{i}_cal.fits").write_text("not a fits file")
    out_csv = tmp_path / "frames_wcs.csv"
    out_csv.write_text("existing table\n")
    with pytest.raises(RuntimeError):
        utils.write_wcs_csv(str(tmp_path / "bad*_cal.fits"), out_csv=str(out_csv))
    assert out_csv.read_text() == "existing table\n"


# ---------------------------------------------------------------------------
# F187: reconstruct_wcs
# ---------------------------------------------------------------------------


def _mosaic_and_filelist(tmp_path: Path, n: int) -> tuple[Path, Path]:
    mosaic = tmp_path / "field-f770w_drz_sci.fits"
    fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32)).writeto(mosaic)
    filelist = tmp_path / "frames.txt"
    filelist.write_text(
        "\n".join(f"jw0123400100{i}_02101_00001_mirimage_rate.fits" for i in range(n)) + "\n"
    )
    return mosaic, filelist


def test_reconstruct_wcs_writes_no_table_when_every_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F187: no header-only _wcs.csv is left behind when no frame header can be fetched.

    DrizzlePSF.read_wcs_csv reconstructs only a missing table, so an empty one
    written by a node without network access would be reused by every later run.
    """
    mosaic, filelist = _mosaic_and_filelist(tmp_path, 3)

    def refuse(orig_name: str, source: str = "s3") -> dict:
        raise OSError("no network")

    monkeypatch.setattr(utils, "reconstruct_row", refuse)
    out_csv = tmp_path / "field-f770w_wcs.csv"
    with pytest.raises(RuntimeError, match="3"):
        utils.reconstruct_wcs(mosaic, out_csv=out_csv, filelist=filelist, workers=2)
    assert not out_csv.exists()


def test_reconstruct_wcs_partial_fetch_still_writes_fetched_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F187 control: a partial fetch keeps its current behavior (rows written, no raise)."""
    mosaic, filelist = _mosaic_and_filelist(tmp_path, 3)

    def some(orig_name: str, source: str = "s3") -> dict:
        if orig_name.startswith("jw01234001000"):
            raise OSError("refused")
        return {"file": orig_name, "ext": 1}

    monkeypatch.setattr(utils, "reconstruct_row", some)
    out_csv = tmp_path / "field-f770w_wcs.csv"
    df = utils.reconstruct_wcs(mosaic, out_csv=out_csv, filelist=filelist, workers=2)
    assert len(df) == 2
    assert out_csv.exists()


# ---------------------------------------------------------------------------
# F016 and F190: lw_detection_coadd
# ---------------------------------------------------------------------------


def _coadd_bands(
    psf_size: int, truth: np.ndarray, sigmas: tuple[float, ...] = (1.2, 1.8, 2.5)
) -> tuple[list[dict], np.ndarray]:
    """Noise-free bands of ``truth`` seen through centered Gaussian PSFs."""
    bands = []
    for i, s in enumerate(sigmas):
        psf = _centered_gauss(psf_size, s)
        sci = utils.fftconvolve(truth, psf, mode="same")
        bands.append({"sci": sci, "wht": np.ones_like(sci), "psf": psf, "name": f"b{i}"})
    return bands, bands[-1]["psf"]


@pytest.mark.parametrize("psf_size", [20, 21])
def test_lw_detection_coadd_keeps_source_position_for_even_and_odd_psfs(
    psf_size: int,
) -> None:
    """F016: matched bands are convolved with the centered-kernel convention.

    With even-sized PSF stamps SciPy's mode="same" moved every matched band by
    one pixel, so the coadd of a point source at (48, 48) peaked near (49, 49).
    """
    truth = np.zeros((96, 96))
    truth[48, 48] = 100.0
    bands, target_psf = _coadd_bands(psf_size, truth)
    out = utils.lw_detection_coadd(
        bands, target_psf=target_psf, target_index=2, method="wiener",
        reg_grid=np.logspace(-5, -2, 8),
    )
    stamp = out["sci"][38:59, 38:59]
    xc, yc, _ = _moment_sigma(np.clip(stamp, 0.0, None))
    assert abs(xc + 38 - 48) < 0.05 and abs(yc + 38 - 48) < 0.05


def test_lw_detection_coadd_ignores_nan_pixels() -> None:
    """F190: a NaN input pixel is treated as zero weight instead of poisoning the coadd."""
    truth = np.zeros((64, 64))
    truth[32, 32] = 100.0
    bands, target_psf = _coadd_bands(21, truth, sigmas=(1.5, 2.5))
    kw = dict(target_psf=target_psf, target_index=1, method="wiener",
              reg_grid=np.logspace(-5, -2, 8))

    with_nan = [dict(b) for b in bands]
    with_nan[0]["sci"] = bands[0]["sci"].copy()
    with_nan[0]["sci"][10, 50] = np.nan
    out_nan = utils.lw_detection_coadd(with_nan, **kw)

    masked = [dict(b) for b in bands]
    masked[0]["sci"] = bands[0]["sci"].copy()
    masked[0]["sci"][10, 50] = 0.0
    masked[0]["wht"] = bands[0]["wht"].copy()
    masked[0]["wht"][10, 50] = 0.0
    out_masked = utils.lw_detection_coadd(masked, **kw)

    assert np.isfinite(out_nan["sci"]).all()
    assert np.isfinite(out_nan["wht"]).all()
    np.testing.assert_array_equal(out_nan["sci"], out_masked["sci"])
    np.testing.assert_array_equal(out_nan["wht"], out_masked["wht"])
