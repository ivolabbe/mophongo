"""Regression tests for the repair.py and saturate.py findings of the 2026-12-06 review.

Each test names the review finding it covers. The mosaics are small synthetic
files under tmp_path with a fake ePSF (as in test_repair.py), so no PSF grids,
exposure listings or network access are needed.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from shapely.geometry import Polygon

from mophongo import repair as repair_mod
from mophongo.psf import DrizzlePSF
from mophongo.saturate import repair_saturated_holes

SIZE = 128
SIGMA = 2.3  # native pixels
NOISE = 0.01


class _FakeEffectivePSF:
    """Unit-integral Gaussian ePSF provider (same as test_repair.py)."""

    filter_pattern = "TEST"

    def __init__(self) -> None:
        self.epsf = OrderedDict({"TEST": np.ones((81, 81, 1), dtype=np.float32)})
        self.extended_epsf: dict = {}

    def get_at_position(self, x: float, y: float, filter: str, rot90: int = 0) -> np.ndarray:
        return self.epsf[filter][:, :, 0]

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None) -> np.ndarray:
        norm = 1.0 / (2.0 * np.pi * SIGMA**2)
        return (norm * np.exp(-0.5 * ((dx / SIGMA) ** 2 + (dy / SIGMA) ** 2))).astype(np.float32)


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [SIZE / 2 + 0.5, SIZE / 2 + 0.5]
    w.wcs.crval = [34.5, -5.2]
    w.wcs.cdelt = [-0.04 / 3600.0, 0.04 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _star_images() -> tuple[np.ndarray, np.ndarray]:
    """A bright Gaussian star at the center with a zero-weight core."""
    yy, xx = np.indices((SIZE, SIZE))
    r = np.hypot(yy - SIZE // 2, xx - SIZE // 2)
    rng = np.random.default_rng(1)
    sci = 50.0 * np.exp(-0.5 * (r / SIGMA) ** 2) / (2 * np.pi * SIGMA**2)
    sci = (sci + rng.normal(0.0, NOISE, sci.shape)).astype(np.float32)
    wht = np.full(sci.shape, 1.0 / NOISE**2, dtype=np.float32)
    sci[r <= 3.0] = 0.0
    wht[r <= 3.0] = 0.0
    return sci, wht


def _write_pair(sci_path: Path, wht_path: Path) -> DrizzlePSF:
    """Write the star mosaic and its weight map; return a matching DrizzlePSF."""
    sci, wht = _star_images()
    hdr = _wcs().to_header()
    hdr["KERNEL"], hdr["PIXFRAC"] = "square", 0.75
    sci_path.parent.mkdir(parents=True, exist_ok=True)
    wht_path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(sci_path, sci, hdr, overwrite=True)
    fits.writeto(wht_path, wht, hdr, overwrite=True)
    flt = _wcs()
    flt.pixel_shape = (SIZE, SIZE)
    flt.expweight = 1.0
    key = ("synthetic_flt.fits", 1)
    info = ([key], {key: flt}, {key: Polygon(flt.calc_footprint())}, {key: fits.Header()})
    return DrizzlePSF(driz_image=str(sci_path), info=info, epsf_obj=_FakeEffectivePSF())


def _flag_inputs(cat_path: Path, seg_path: Path, seg_header: fits.Header | None = None,
                 seg_in_extension: bool = False) -> tuple[Table, np.ndarray, np.ndarray]:
    """A catalog and segmap (two wing labels around one star), plus fit table,
    science image and PSF stamp for flag_catalog.
    """
    yy, xx = np.indices((64, 64))
    r = np.hypot(yy - 32, xx - 32)
    seg = np.zeros((64, 64), dtype=np.int32)
    seg[(r > 3) & (r <= 10) & (xx >= 32)] = 1
    seg[(r > 3) & (r <= 10) & (xx < 32)] = 2
    sci = 100.0 * np.exp(-0.5 * (r / 2.0) ** 2) / (2 * np.pi * 4.0)
    sy, sx = np.indices((31, 31))
    stamp = np.exp(-0.5 * (np.hypot(sy - 15, sx - 15) / 2.0) ** 2)
    stamp /= stamp.sum()
    cat_path.parent.mkdir(parents=True, exist_ok=True)
    seg_path.parent.mkdir(parents=True, exist_ok=True)
    Table({"id": [1, 2], "x": [37.0, 27.0], "y": [32.0, 32.0]}).write(cat_path, overwrite=True)
    if seg_in_extension:
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(seg, header=seg_header)]).writeto(seg_path)
    else:
        fits.writeto(seg_path, seg, seg_header)
    fit = Table({"id": [1], "xc": [32.0], "yc": [32.0], "amplitude": [100.0], "ok": [True]})
    return fit, sci, stamp


# ---------------------------------------------------------------------------
# F182 multi-extension and extension-only inputs in repair.py
# ---------------------------------------------------------------------------


def test_repair_image_rejects_one_file_for_sci_and_wht(tmp_path: Path) -> None:
    """F182: the same file for science and weight used the science image as
    the weight map without an error.
    """
    path = tmp_path / "mosaic.fits"
    dpsf = _write_pair(path, tmp_path / "unused_wht.fits")
    with pytest.raises(ValueError, match="same file"):
        repair_mod.repair_image(
            path, path, dpsf=dpsf, psf_pattern="TEST", fwhm_pix=5.4, min_buffer_snr=5.0
        )


def test_repair_star_rejects_one_file_for_sci_and_wht(tmp_path: Path) -> None:
    """F182: repair_star read the science file again as its weight map."""
    path = tmp_path / "mosaic.fits"
    dpsf = _write_pair(path, tmp_path / "unused_wht.fits")
    with pytest.raises(ValueError, match="same file"):
        repair_mod.repair_star(
            path, str(path), x=SIZE // 2, y=SIZE // 2, dpsf=dpsf, psf_pattern="TEST",
            fwhm_pix=5.4, cutout=64, min_buffer_snr=5.0,
        )


def test_flag_catalog_keeps_the_header_of_a_segmap_in_an_extension(tmp_path: Path) -> None:
    """F182: the segmap pixels came from extension 1 and the header written back
    from the empty primary HDU, so the output lost its WCS.
    """
    cat_path, seg_path = tmp_path / "cat.fits", tmp_path / "seg.fits"
    fit, sci, stamp = _flag_inputs(cat_path, seg_path, _wcs().to_header(), seg_in_extension=True)

    out = repair_mod.flag_catalog(
        cat_path, seg_path, fit, sci=sci, psf_stamp=stamp, out_dir=tmp_path / "out",
        diagnostic=False, sky_noise=0.01,
    )

    hdr = fits.getheader(out["segmap_out"])
    assert hdr.get("CRVAL1") == pytest.approx(34.5)
    assert WCS(hdr).has_celestial


# ---------------------------------------------------------------------------
# F024 output names that collide
# ---------------------------------------------------------------------------


def test_repair_image_refuses_colliding_output_names(tmp_path: Path) -> None:
    """F024: sci/uds.fits and wht/uds.fits both became uds_repaired.fits, and the
    weight map overwrote the repaired science image.
    """
    sci_path, wht_path = tmp_path / "sci" / "uds.fits", tmp_path / "wht" / "uds.fits"
    dpsf = _write_pair(sci_path, wht_path)
    with pytest.raises(ValueError, match="collide"):
        repair_mod.repair_image(
            sci_path, wht_path, dpsf=dpsf, psf_pattern="TEST", fwhm_pix=5.4,
            out_dir=tmp_path / "out", min_buffer_snr=5.0,
        )


def test_flag_catalog_refuses_colliding_output_names(tmp_path: Path) -> None:
    """F024: cat/uds.fits and seg/uds.fits both became uds_flagged.fits, and the
    segmentation image overwrote the flagged catalog.
    """
    cat_path, seg_path = tmp_path / "cat" / "uds.fits", tmp_path / "seg" / "uds.fits"
    fit, sci, stamp = _flag_inputs(cat_path, seg_path)
    with pytest.raises(ValueError, match="collide"):
        repair_mod.flag_catalog(
            cat_path, seg_path, fit, sci=sci, psf_stamp=stamp, out_dir=tmp_path / "out",
            diagnostic=False, sky_noise=0.01,
        )


# ---------------------------------------------------------------------------
# F117 repair_star input reading and cutout size
# ---------------------------------------------------------------------------


def test_repair_star_reports_a_file_without_image_data(tmp_path: Path) -> None:
    """F117: a file without a data HDU left sci_arr unbound (UnboundLocalError)."""
    empty = tmp_path / "empty.fits"
    fits.PrimaryHDU().writeto(empty)
    dpsf = _write_pair(tmp_path / "sci.fits", tmp_path / "wht.fits")
    with pytest.raises(ValueError, match="No image data"):
        repair_mod.repair_star(
            empty, tmp_path / "wht.fits", x=10, y=10, dpsf=dpsf, psf_pattern="TEST",
        )


def test_repair_star_returns_an_odd_cutout_of_the_requested_size(tmp_path: Path) -> None:
    """F117: half = cutout // 2 on both sides gave 100 x 100 for cutout=101."""
    sci_path, wht_path = tmp_path / "sci.fits", tmp_path / "wht.fits"
    dpsf = _write_pair(sci_path, wht_path)

    out = repair_mod.repair_star(
        sci_path, wht_path, x=SIZE // 2, y=SIZE // 2, dpsf=dpsf, psf_pattern="TEST",
        fwhm_pix=5.4, cutout=101, min_buffer_snr=5.0,
    )

    sly, slx = out["slices"]
    assert out["sci"].shape == (101, 101)
    assert (sly.stop - sly.start, slx.stop - slx.start) == (101, 101)


# ---------------------------------------------------------------------------
# F112 CLI: --catalog with --mode subtract
# ---------------------------------------------------------------------------


def test_cli_refuses_catalog_flagging_in_subtract_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F112: the flag compares the star model with the repaired image; on the
    subtracted image a real neighbor has zero flux and was flagged.
    """

    def _no_repair(*args, **kwargs):
        raise AssertionError("repair_image ran; the CLI accepted --catalog with subtract")

    monkeypatch.setattr(repair_mod, "repair_image", _no_repair)
    argv = [
        str(tmp_path / "sci.fits"), str(tmp_path / "wht.fits"), "--mode", "subtract",
        "--catalog", str(tmp_path / "cat.fits"), "--segmap", str(tmp_path / "seg.fits"),
    ]
    with pytest.raises(SystemExit) as exc:
        repair_mod.main(argv)
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# F064 repair_saturated_holes mode check
# ---------------------------------------------------------------------------


def test_repair_saturated_holes_rejects_an_unknown_mode() -> None:
    """F064: any mode string other than 'subtract' silently ran the repair branch."""
    sci = np.zeros((32, 32), dtype=np.float32)
    wht = np.ones_like(sci)
    with pytest.raises(ValueError, match="mode"):
        repair_saturated_holes(sci, wht, dpsf=None, wcs=_wcs(), mode="subtrac")
