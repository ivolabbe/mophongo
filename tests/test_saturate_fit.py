"""Regression tests for the star fit of :func:`mophongo.saturate.repair_saturated_holes`.

Findings of the reviews of 2026-12-06 (F###) and 2026-12-25 (UTIL-##). Every star is
drizzled with the PSF that the fit uses, so its true flux is known. The ePSF is a fake
Gaussian: no PSF grids, exposure listings or network access.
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

from mophongo.psf import DrizzlePSF
from mophongo.repair import repair_in_memory
from mophongo.saturate import repair_saturated_holes
from mophongo.utils import get_wcs_pscale

SIZE = 160
C = SIZE // 2
NOISE = 0.01
STAR = 5000.0


class _FakeEPSF:
    """Unit-integral Gaussian ePSF (sigma in pixels) on a grid of 100 native pixels."""

    filter_pattern = "TEST"

    def __init__(self, sigma: float = 2.0) -> None:
        self.epsf = OrderedDict({"TEST": np.ones((401, 401, 1), dtype=np.float32)})
        self.extended_epsf: dict = {}
        self.sigma = sigma

    def get_at_position(self, x: float, y: float, filter: str, rot90: int = 0) -> np.ndarray:
        return self.epsf[filter][:, :, 0]

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None) -> np.ndarray:
        g = np.exp(-0.5 * (dx**2 + dy**2) / self.sigma**2)
        return (g / (2.0 * np.pi * self.sigma**2)).astype(np.float32)


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [SIZE / 2 + 0.5, SIZE / 2 + 0.5]
    w.wcs.crval = [34.5, -5.2]
    w.wcs.cdelt = [-0.04 / 3600.0, 0.04 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.pixel_shape = (SIZE, SIZE)
    w.pscale = get_wcs_pscale(w)
    return w


def _header() -> fits.Header:
    """Header of the mosaic, with the drizzle cards that the PSF drizzle reads."""
    hdr = _wcs().to_header()
    hdr["KERNEL"], hdr["PIXFRAC"] = "square", 0.75
    return hdr


def _dpsf(tmp_path: Path, epsf: _FakeEPSF) -> DrizzlePSF:
    """One exposure on the pixel grid of the mosaic."""
    path = tmp_path / "mosaic.fits"
    fits.writeto(path, np.zeros((SIZE, SIZE), np.float32), _header(), overwrite=True)
    flt = _wcs()
    flt.expweight = 1.0
    key = ("synthetic_flt.fits", 1)
    info = ([key], {key: flt}, {key: Polygon(flt.calc_footprint())}, {key: fits.Header()})
    return DrizzlePSF(driz_image=str(path), info=info, epsf_obj=epsf)


def _psf_at(dpsf: DrizzlePSF, x: float, y: float) -> np.ndarray:
    ra, dec = (float(v) for v in _wcs().pixel_to_world_values(x, y))
    return np.asarray(dpsf.get_psf(ra=ra, dec=dec, filter="TEST", wcs_slice=_wcs()), dtype=float)


def _images(truth: np.ndarray, hole: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Truth plus noise, without data in the hole."""
    sci = (truth + np.random.default_rng(3).normal(0.0, NOISE, truth.shape)).astype(np.float32)
    wht = np.full(truth.shape, NOISE**-2, dtype=np.float32)
    sci[hole] = wht[hole] = 0.0
    return sci, wht


def _radius(x: float = C, y: float = C) -> np.ndarray:
    yy, xx = np.indices((SIZE, SIZE))
    return np.hypot(yy - y, xx - x)


def _repair(sci: np.ndarray, wht: np.ndarray, dpsf: DrizzlePSF, **kw) -> dict:
    kw = {"fwhm_pix": 4.7, "min_buffer_snr": 50.0, **kw}
    return repair_saturated_holes(sci, wht, dpsf=dpsf, wcs=_wcs(), psf_filter="TEST", **kw)


def test_a_nan_pixel_does_not_switch_the_repair_off(tmp_path: Path) -> None:
    """UTIL-05 = F064: one NaN at positive weight gave sky = NaN, and every star was
    rejected as 'not saturation'.
    """
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    truth = STAR * _psf_at(dpsf, C, C)
    hole = _radius() <= 3
    sci, wht = _images(truth, hole)
    sci[5, 7] = np.nan

    res = _repair(sci, wht, dpsf)

    assert np.isfinite(res["sky"])
    assert res["fits"]["ok"].tolist() == [True]
    assert res["sci"][hole].sum() == pytest.approx(truth[hole].sum(), rel=0.01)


def test_a_failed_final_drizzle_is_a_failed_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F113: when the PSF drizzle at the converged center failed, the core was filled from
    the PSF of the previous position and the row said 'ok'.
    """
    from mophongo import saturate

    dpsf = _dpsf(tmp_path, _FakeEPSF())
    hole = _radius() <= 3
    sci, wht = _images(STAR * _psf_at(dpsf, C + 0.8, C), hole)
    drizzle, calls = saturate._drizzle_psf_on_cut, []

    def _fail_after_the_loop(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # one shift iteration, then the final drizzle
            raise OSError("no PSF")
        return drizzle(*args, **kwargs)

    monkeypatch.setattr(saturate, "_drizzle_psf_on_cut", _fail_after_the_loop)
    res = _repair(sci, wht, dpsf, max_shift_iter=1)

    assert res["fits"]["ok"].tolist() == [False]
    assert res["fits"]["status"].tolist() == ["final PSF drizzle failed"]
    assert (res["sci"][hole] == 0).all() and (res["wht"][hole] == 0).all()


def test_a_dead_pixel_on_a_galaxy_is_not_a_saturated_star(tmp_path: Path) -> None:
    """UTIL-02: the fit walked from the dead pixel to the nucleus and the galaxy was repaired."""
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    halo = np.exp(-0.5 * _radius() ** 2 / 5.0**2)
    galaxy = STAR * _psf_at(dpsf, C, C) + 2 * STAR * halo / halo.sum()
    dead = np.zeros((SIZE, SIZE), bool)
    dead[C + 1, C + 2] = True
    sci, wht = _images(galaxy, dead)

    res = _repair(sci, wht, dpsf)

    assert res["fits"]["ok"].tolist() == [False]
    assert "off the hole" in res["fits"]["status"][0]
    np.testing.assert_array_equal(res["sci"], sci)
    np.testing.assert_array_equal(res["wht"], wht)


def test_a_star_with_its_hole_off_center_is_repaired(tmp_path: Path) -> None:
    """The onset of saturation: a small hole beside the center of a clean star stays a repair."""
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    truth = STAR * _psf_at(dpsf, C, C)
    hole = np.zeros((SIZE, SIZE), bool)
    hole[C + 1, C + 2] = True

    sci, wht = _images(truth, hole)
    res = _repair(sci, wht, dpsf)

    assert res["fits"]["ok"].tolist() == [True]
    assert res["sci"][C + 1, C + 2] == pytest.approx(truth[C + 1, C + 2], rel=0.01)


def test_the_bad_fit_guard_judges_the_pedestal_model(tmp_path: Path) -> None:
    """F022: the residual came from the fit without the pedestal, so a star on a smooth host
    was rejected although the pedestal model describes the data.
    """
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    star = STAR * _psf_at(dpsf, C, C)
    hole = _radius() <= 5
    sci, wht = _images(star + 10.0, hole)  # A * PSF alone leaves 3 times its own flux

    res = _repair(sci, wht, dpsf)

    assert res["fits"]["ok"].tolist() == [True]
    assert res["fits"]["fit_mode"].tolist() == ["donut+pedestal"]
    assert res["fits"]["amplitude"][0] == pytest.approx(STAR, rel=0.02)


def test_all_fragments_of_a_hole_are_filled(tmp_path: Path) -> None:
    """F180: a core split by valid pixels is one hole id, but only the fragment at its
    centroid was filled; the rest stayed without data in a star reported as 'ok'.
    """
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    truth = STAR * _psf_at(dpsf, C, C)
    hole = _radius() <= 4
    hole[C + 1] = False  # a row with data splits the core
    sci, wht = _images(truth, hole)

    res = _repair(sci, wht, dpsf)

    assert res["fits"]["ok"].tolist() == [True]
    assert (res["wht"][hole] > 0).all()
    np.testing.assert_allclose(res["sci"][hole], truth[hole], rtol=0.01)


def test_the_edge_of_the_field_is_not_a_fragment(tmp_path: Path) -> None:
    """F180: zero weight outside the field that reaches into the box of a hole stays empty."""
    dpsf = _dpsf(tmp_path, _FakeEPSF())
    truth = STAR * _psf_at(dpsf, C, C)
    yy, xx = np.indices((SIZE, SIZE))
    hole = _radius() <= 5
    outside = yy + xx < 2 * C - 8  # a diagonal field edge through a corner of the box
    assert outside[C - 5, C - 5] and not (outside & hole).any()
    sci, wht = _images(truth, hole | outside)

    res = _repair(sci, wht, dpsf)

    row = res["fits"][np.argmin(np.hypot(res["fits"]["xc"] - C, res["fits"]["yc"] - C))]
    assert row["ok"] and (res["wht"][hole] > 0).all()
    ring = _radius() <= 5 + 2 * np.sqrt(2)  # the dilated hole may reach over the edge
    assert (res["wht"][outside & ~ring] == 0).all()


class _WingedEPSF(_FakeEPSF):
    """Gaussian core plus broad wings; optionally on a small grid with the loader's edge taper."""

    def __init__(self, native_size: int | None = None) -> None:
        super().__init__()
        self.half = None if native_size is None else native_size / 2.0
        if native_size is not None:
            n = 4 * native_size + 1
            self.epsf = OrderedDict({"TEST": np.ones((n, n, 1), dtype=np.float32)})

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None) -> np.ndarray:
        wing = (1.0 + (dx**2 + dy**2) / 36.0) ** -1.5 / (2.0 * np.pi * 36.0)
        psf = 0.5 * super().eval_ePSF(psf_xy, dx, dy) + 0.5 * wing
        if self.half is not None:
            edge = (self.half - np.maximum(np.abs(dx), np.abs(dy))) / 4.0
            psf = psf * 0.5 * (1.0 - np.cos(np.pi * np.clip(edge, 0.0, 1.0)))
        return psf.astype(np.float32)


@pytest.mark.parametrize("r_hole", [16, 25])
def test_a_large_hole_is_fitted_inside_the_psf_grid_only(tmp_path: Path, r_hole: int) -> None:
    """UTIL-03 = F181: the ring reached the tapered edge of the PSF grid and beyond, where a
    pedestal took up the wings of the star, and the amplitude was far too low.
    """
    star = 1e8
    truth = star * _psf_at(_dpsf(tmp_path, _WingedEPSF()), C, C)
    sci, wht = _images(truth, _radius() <= r_hole)
    dpsf = _dpsf(tmp_path, _WingedEPSF(native_size=64))  # untapered to 28 px

    row = _repair(sci, wht, dpsf, min_buffer_snr=1.0)["fits"][0]

    assert row["ok"] and row["fit_mode"] == "donut"
    assert row["amplitude"] == pytest.approx(star, rel=0.01)
    assert row["r_out"] < 28.2


def test_a_hole_larger_than_the_psf_grid_is_left_alone(tmp_path: Path) -> None:
    """UTIL-03 = F181: the module says such a source is skipped; it was repaired."""
    truth = 1e8 * _psf_at(_dpsf(tmp_path, _WingedEPSF()), C, C)
    sci, wht = _images(truth, _radius() <= 30)
    dpsf = _dpsf(tmp_path, _WingedEPSF(native_size=64))

    res = _repair(sci, wht, dpsf, min_buffer_snr=1.0)

    assert res["fits"]["status"].tolist() == ["hole exceeds PSF grid"]
    np.testing.assert_array_equal(res["sci"], sci)


class _LongEPSF(_FakeEPSF):
    """Gaussian ePSF, long along the x axis of the detector."""

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None) -> np.ndarray:
        g = np.exp(-0.5 * (dx**2 / 36.0 + dy**2 / 2.25)) / (2.0 * np.pi * 9.0)
        return g.astype(np.float32)


def test_the_flag_model_has_the_psf_at_the_star(tmp_path: Path) -> None:
    """F021: the model that flags segments was the PSF at the mosaic center for every star,
    with spikes at the wrong angle for a star in a visit with another position angle.
    """
    path = tmp_path / "mosaic.fits"
    fits.writeto(path, np.zeros((SIZE, SIZE), np.float32), _header())
    info: tuple = ([], {}, {}, {})
    for name, angle, x0, x1 in (("center", 0.0, 70, SIZE), ("star", 90.0, 0, 70)):
        key = (f"{name}_flt.fits", 1)
        flt = _wcs()
        flt.expweight = 1.0
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        flt.wcs.pc = [[c, -s], [s, c]]
        corners = [(x0, 0), (x1, 0), (x1, SIZE), (x0, SIZE)]
        info[0].append(key)
        info[1][key], info[3][key] = flt, fits.Header()
        info[2][key] = Polygon(_wcs().pixel_to_world_values(corners))
    dpsf = DrizzlePSF(driz_image=str(path), info=info, epsf_obj=_LongEPSF())
    xs, ys = 40, 80
    truth = 5e4 * _psf_at(dpsf, xs, ys)
    r = _radius(xs, ys)
    sci, wht = _images(truth, r <= 3)
    yy, xx = np.indices(sci.shape)
    seg = np.zeros(sci.shape, np.int32)
    ring = (r > 7) & (r <= 14)
    seg[ring & (np.abs(yy - ys) > 2 * np.abs(xx - xs))] = 1  # along the star's long axis
    seg[ring & (np.abs(xx - xs) > 2 * np.abs(yy - ys))] = 2  # across it: no light of the star
    assert truth[seg == 1].sum() > 100 * truth[seg == 2].sum()

    res = repair_in_memory(
        sci, wht, dpsf=dpsf, wcs=_wcs(), psf_pattern="TEST", fwhm_pix=4.7, plots=False,
        catalog=Table({"id": [1, 2]}), segmap=seg, min_buffer_snr=50.0,
    )

    assert res["fits"]["ok"].tolist() == [True]
    assert res["catalog"]["FLAG_SATURATED_TMPL"].tolist() == [1, 0]
