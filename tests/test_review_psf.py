"""Regression tests for the psf.py findings of the 2026-12-06 pre-release review."""

from __future__ import annotations

import logging
from collections import OrderedDict

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from shapely.geometry import Polygon

from mophongo import psf as psf_module
from mophongo.pipeline import Pipeline, RunConfig
from mophongo.psf import (
    PSF,
    DrizzlePSF,
    EffectivePSF,
    _taper_stdpsf_cube,
    psf_matching_kernel_basis,
    stamp_encircled_energy,
)
from mophongo.utils import gaussian, get_wcs_pscale


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


class _GaussianEPSF:
    """Fake ePSF provider: a Gaussian of ``sigma`` detector pixels, or zeros."""

    filter_pattern = "TEST"

    def __init__(self, sigma: float = 2.0, zero: bool = False) -> None:
        self.sigma = sigma
        self.zero = zero
        self.epsf = OrderedDict({"TEST": np.ones((81, 81, 1), dtype=np.float32)})
        self.extended_epsf: dict = {}

    def get_at_position(self, x, y, filter, rot90=0):
        return self.epsf[filter][:, :, 0]

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None):
        if self.zero:
            return np.zeros_like(dx, dtype=np.float32)
        s = self.sigma
        out = np.exp(-0.5 * ((dx / s) ** 2 + (dy / s) ** 2)) / (2 * np.pi * s * s)
        return out.astype(np.float32)


def _make_wcs(size: int, pscale: float) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [size / 2.0 + 0.5, size / 2.0 + 0.5]
    wcs.wcs.crval = [34.5, -5.2]
    wcs.wcs.cdelt = [-pscale / 3600.0, pscale / 3600.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.pixel_shape = (size, size)
    wcs.pscale = pscale
    return wcs


def _make_dpsf(
    tmp_path,
    epsf_obj,
    *,
    size: int = 128,
    driz_pscale: float = 0.04,
    input_pscale: float = 0.08,
) -> DrizzlePSF:
    """A DrizzlePSF on a synthetic mosaic with one synthetic exposure."""
    driz_wcs = _make_wcs(size, driz_pscale)
    flt_wcs = _make_wcs(size, input_pscale)
    flt_wcs.expweight = 1.0
    path = tmp_path / "synthetic_driz.fits"
    header = driz_wcs.to_header()
    header["KERNEL"], header["PIXFRAC"] = "square", 0.75
    fits.writeto(path, np.zeros((size, size), dtype=np.float32), header, overwrite=True)
    key = ("synthetic_flt.fits", 1)
    info = ([key], {key: flt_wcs}, {key: Polygon(flt_wcs.calc_footprint())},
            {key: fits.Header()})
    return DrizzlePSF(driz_image=str(path), info=info, epsf_obj=epsf_obj)


def _gaussian_grid(n: int, sigma: float, total: float, *, x0: float | None = None,
                   y0: float | None = None) -> np.ndarray:
    """``(n, n)`` Gaussian with the given sum, centered on the grid by default."""
    c = (n - 1) / 2.0
    yy, xx = np.indices((n, n), dtype=float)
    x0 = c if x0 is None else x0
    y0 = c if y0 is None else y0
    g = np.exp(-0.5 * (((xx - x0) / sigma) ** 2 + ((yy - y0) / sigma) ** 2))
    return g * (total / g.sum())


# ----------------------------------------------------------------------
# F166: diagnostic writers keep the matplotlib backend
# ----------------------------------------------------------------------


def test_diagnostic_writers_keep_matplotlib_backend(tmp_path):
    """F166: writing a kernel diagnostic must not switch the session backend to Agg."""
    import matplotlib

    before = matplotlib.get_backend()
    matplotlib.use("pdf")
    try:
        source = PSF.from_array(PSF.gaussian(31, 1.5, 1.5).array)
        target = PSF.from_array(PSF.gaussian(31, 2.5, 2.5).array)

        source.optimize_matching_kernel_regularization(
            target, method="wiener", reg_grid=np.array([1e-4, 1e-3]),
            l2_weight=1.0, diagnostic_path=tmp_path,
        )
        assert (tmp_path / "diagnostic_wiener.png").stat().st_size > 0
        assert matplotlib.get_backend() == "pdf"

        source.auto_matching_kernel_window(
            target, alpha_grid=np.array([0.3]), beta_grid=np.array([0.5]),
            diagnostic_path=tmp_path / "window.png",
        )
        assert (tmp_path / "window.png").stat().st_size > 0
        assert matplotlib.get_backend() == "pdf"
    finally:
        matplotlib.use(before)


# ----------------------------------------------------------------------
# F158: PSF.from_data recentering at large pixel coordinates
# ----------------------------------------------------------------------


def _star_strip(nx: int, x0: float, ny: int = 21) -> np.ndarray:
    img = np.zeros((ny, nx), np.float32)
    xi = int(x0) - 10
    img[:, xi:xi + 21] = gaussian((ny, 21), 4.0, 4.0, x0=10.3, y0=10.2)
    return img


def test_from_data_recenters_star_at_large_x():
    """F158: recentering works at x = 11000 and gives the same stamp as at x = 300."""
    stamps = {}
    for nx, x0 in ((512, 300.3), (12000, 11000.3)):
        img = _star_strip(nx, x0)
        stamps[nx] = PSF.from_data(img, position=(int(x0) + 1.0, 10.0),
                                   search_boxsize=7, fit_boxsize=5, size=15)

    np.testing.assert_allclose(stamps[12000].pos, stamps[512].pos, atol=1e-3)
    np.testing.assert_allclose(stamps[12000].array, stamps[512].array, atol=1e-6)


# ----------------------------------------------------------------------
# F055: basis-kernel recentering moves the kernel along the right axes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n", [21, 20])
def test_basis_kernel_recenter_moves_x_offset_to_grid_center(monkeypatch, n):
    """F055: a kernel off center in x only is moved to (n // 2, n // 2), not along y."""
    from photutils.centroids import centroid_com

    c = n // 2
    raw = _gaussian_grid(n, 1.5, 1.0, x0=c + 0.4, y0=float(c))
    monkeypatch.setattr(psf_module, "fit_kernel_fourier", lambda *a, **k: (raw.copy(), None))

    basis = np.zeros((n, n, 1))
    psf_a = PSF.from_array(_gaussian_grid(n, 1.0, 1.0))
    out_method = psf_a.matching_kernel_basis(_gaussian_grid(n, 1.0, 1.0), basis, recenter=True)
    out_func = psf_matching_kernel_basis(_gaussian_grid(n, 1.0, 1.0),
                                         _gaussian_grid(n, 1.0, 1.0), basis, recenter=True)

    for out in (out_method, out_func):
        xc, yc = centroid_com(out)
        # y must not move; x lands on the center to the quadratic-fit accuracy
        assert abs(yc - c) < 0.01, (xc, yc)
        assert abs(xc - c) < 0.1, (xc, yc)


# ----------------------------------------------------------------------
# F163: edge taper of a grid header without OVERSAMP
# ----------------------------------------------------------------------


def test_edge_taper_without_oversamp_uses_documented_os4_default():
    """F163: a header without OVERSAMP is tapered as OS4, like the loader evaluates it."""
    cube = np.ones((64, 64, 1), dtype=np.float32)
    no_kw = _taper_stdpsf_cube(cube, fits.Header(), 4.0)
    os4 = _taper_stdpsf_cube(cube, fits.Header({"OVERSAMP": 4}), 4.0)

    np.testing.assert_array_equal(no_kw, os4)
    # 4 detector pixels at OS4 = 16 oversampled pixels of taper from the edge
    assert no_kw[15, 32, 0] < 1.0
    assert no_kw[16, 32, 0] == 1.0


# ----------------------------------------------------------------------
# F164: grid named without MIRI or NRC
# ----------------------------------------------------------------------


def _write_grid(path, n: int = 161) -> None:
    """One-plane OS4 STDPSF-like grid, slightly elliptical, absolute sum 16."""
    yy, xx = np.indices((n, n), dtype=float)
    c = (n - 1) / 2.0
    g = np.exp(-0.5 * (((xx - c) / 6.0) ** 2 + ((yy - c) / 8.0) ** 2))
    g *= 16.0 / g.sum()
    hdr = fits.Header({"OVERSAMP": 4, "NXPSFS": 1, "NYPSFS": 1,
                       "IPSFX01": 512, "JPSFY01": 512})
    fits.writeto(path, g[None].astype(np.float32), hdr, overwrite=True)


def test_effectivepsf_evaluates_neutrally_named_grid_like_jwst(tmp_path):
    """F164: a loaded grid whose name has neither MIRI nor NRC gives the same stamp."""
    stamps = {}
    for name in ("STDPSF_MIRI_F770W_GRID1_OS4", "A2744_F770W_GRID1_OS4"):
        d = tmp_path / name
        d.mkdir()
        _write_grid(d / f"{name}.fits")
        ep = EffectivePSF()
        ep.load_jwst_stdpsf(local_dir=str(d), filter_pattern=name, edge_taper_pixels=None)
        psf_xy = ep.get_at_position(512.0, 512.0, name)
        pix = np.arange(-15, 16, dtype=float)
        yp, xp = np.meshgrid(pix + 0.25, pix - 0.3, indexing="ij")
        stamps[name] = ep.eval_ePSF(psf_xy, xp, yp)

    named, neutral = stamps.values()
    assert neutral.sum() == pytest.approx(1.0, abs=1e-2)
    np.testing.assert_array_equal(neutral, named)


# ----------------------------------------------------------------------
# F056: per-stamp r_ee stays aligned with the cube
# ----------------------------------------------------------------------


def test_stamp_encircled_energy_per_stamp_r_ee_aligned_with_cube():
    """F056: stamps that miss ee_fraction get NaN in r_ee, in cube order."""
    n = 15
    reach = np.zeros((n, n))
    reach[n // 2, n // 2] = 1.0
    short = np.zeros((n, n))
    short[n // 2, n // 2] = 0.5
    short[0, 0] = 0.5  # corner: outside the inscribed circle
    cube = np.stack([short, reach, short, reach])

    per = stamp_encircled_energy(cube, 0.04, ee_fraction=0.6, per_stamp=True)
    assert per["r_ee"].shape == (4,)
    assert np.isnan(per["r_ee"][0]) and np.isnan(per["r_ee"][2])
    assert np.all(np.isfinite(per["r_ee"][[1, 3]]))

    # the scalar mean over the stamps that reach the fraction is unchanged
    scalar = stamp_encircled_energy(cube, 0.04, ee_fraction=0.6)
    assert scalar["r_ee"] == pytest.approx(float(np.nanmean(per["r_ee"])))


def test_stamp_encircled_energy_warns_with_the_count_of_stamps_that_miss(caplog):
    """F056: stamps that miss ee_fraction are counted in a warning, not dropped silently."""
    n = 15
    reach = np.zeros((n, n))
    reach[n // 2, n // 2] = 1.0
    short = np.zeros((n, n))
    short[n // 2, n // 2] = 0.5
    short[0, 0] = 0.5  # corner: outside the inscribed circle
    cube = np.stack([short, reach, short, reach])

    for per_stamp in (True, False):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="psfquilt.psf"):
            stamp_encircled_energy(cube, 0.04, ee_fraction=0.6, per_stamp=per_stamp)
        msgs = [r.getMessage() for r in caplog.records if r.name == "psfquilt.psf"]
        assert any("by 2 of 4 stamps" in m for m in msgs), msgs

    # every stamp reaches 0.4: no warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="psfquilt.psf"):
        stamp_encircled_energy(cube, 0.04, ee_fraction=0.4)
    assert not [r for r in caplog.records if r.name == "psfquilt.psf"]


# ----------------------------------------------------------------------
# F165: get_psf_radec does not read the mosaic
# ----------------------------------------------------------------------


def test_get_psf_radec_does_not_read_the_mosaic(tmp_path, monkeypatch):
    """F165: stamps need the WCS of the mosaic only; they equal those cut from its pixels."""
    dpsf = _make_dpsf(tmp_path, _GaussianEPSF())
    positions = [tuple(float(v) for v in dpsf.driz_wcs.pixel_to_world_values(x, y))
                 for x, y in ((40.2, 41.7), (64.0, 64.0), (80.6, 50.1), (50.3, 90.8))]
    expected = np.asarray([
        dpsf.get_psf(ra, dec, filter="TEST",
                     wcs_slice=dpsf.get_driz_cutout(ra, dec, size=20).wcs)
        for ra, dec in positions
    ])

    calls = []
    real_getdata = fits.getdata

    def counting_getdata(*args, **kwargs):
        calls.append(args[0] if args else None)
        return real_getdata(*args, **kwargs)

    monkeypatch.setattr(psf_module.fits, "getdata", counting_getdata)
    cube = dpsf.get_psf_radec(positions, filter="TEST", size=20, parity="any")

    assert not calls
    np.testing.assert_array_equal(cube, expected)


# ----------------------------------------------------------------------
# F159: get_psf with an ordinary astropy WCS
# ----------------------------------------------------------------------


def test_get_psf_accepts_plain_sliced_wcs(tmp_path):
    """F159: a WCS without the drizzlepac ``pscale`` attribute gives the same stamp."""
    dpsf = _make_dpsf(tmp_path, _GaussianEPSF())
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(60.2, 61.7))

    ref_wcs = WCS(dpsf.driz_header)[40:80, 40:80]
    get_wcs_pscale(ref_wcs)
    ref = dpsf.get_psf(ra, dec, filter="TEST", wcs_slice=ref_wcs)

    plain = WCS(dpsf.driz_header)[40:80, 40:80]
    assert not hasattr(plain, "pscale")
    got = dpsf.get_psf(ra, dec, filter="TEST", wcs_slice=plain)

    assert got.shape == (40, 40)
    np.testing.assert_array_equal(got, ref)


# ----------------------------------------------------------------------
# F160: an integer psf.size is arcseconds
# ----------------------------------------------------------------------


def test_integer_psf_size_in_config_is_arcseconds(tmp_path):
    """F160: ``"size": 4`` in a JSON config reaches get_psf_radec as 4.0 arcsec."""
    import json

    required = {k: f"{k}.fits" for k in ("name", "out_dir", "sci_hi", "segmap", "catalog",
                                         "sci_lo", "wht_lo", "csv_hi", "csv_lo")}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**required, "psf": {"size": 4}}))
    cfg = RunConfig.from_json(path)
    assert cfg.psf.size == 4

    pipe = object.__new__(Pipeline)
    pipe.run_config = cfg
    kw = pipe._size_kw()
    assert isinstance(kw["size"], float) and kw["size"] == 4.0

    # get_psf_radec reads a float as arcsec: 4" at 40 mas is a 100-pixel stamp
    dpsf = _make_dpsf(tmp_path, _GaussianEPSF())
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0))
    cube = dpsf.get_psf_radec([(ra, dec)], filter="TEST", **kw)
    assert cube.shape[-1] == 100


# ----------------------------------------------------------------------
# F162: stamp sizing reads the grid's real oversampling
# ----------------------------------------------------------------------


def _os_epsf(grids: dict[str, tuple[np.ndarray, int]]) -> EffectivePSF:
    ep = EffectivePSF()
    ep.filter_pattern = next(iter(grids))
    for key, (plane, os_) in grids.items():
        ep.epsf[key] = plane[:, :, None].astype(np.float32)
        ep.epsf_meta[key] = {"nxps": 1, "nyps": 1, "xk": [1], "yk": [1],
                             "oversample": os_}
    return ep


def test_native_stamp_size_uses_grid_oversampling(tmp_path):
    """F162: an OS2 grid of 82 pixels spans 41 detector pixels, i.e. 82 mosaic pixels."""
    ep = _os_epsf({"STDPSF_MIRI_TEST_OS2": (_gaussian_grid(82, 3.0, 4.0), 2)})
    dpsf = _make_dpsf(tmp_path, ep, driz_pscale=0.04, input_pscale=0.08)
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0))

    cutout = dpsf.get_driz_cutout(ra, dec, size=None)
    assert cutout.data.shape == (82, 82)


def test_ee_fraction_size_uses_grid_oversampling(tmp_path):
    """F162: the same Gaussian at OS2 and OS4 gives the same EE diameter, without error."""
    sigma_det = 1.5
    ep = _os_epsf({
        "STDPSF_MIRI_TEST_OS2": (_gaussian_grid(82, 2 * sigma_det, 2**2), 2),
        "STDPSF_MIRI_TEST_OS4": (_gaussian_grid(164, 4 * sigma_det, 4**2), 4),
    })
    dpsf = _make_dpsf(tmp_path, ep, driz_pscale=0.04, input_pscale=0.08)

    d_os2 = dpsf._ee_fraction_to_arcsec(0.5, filter="OS2")
    d_os4 = dpsf._ee_fraction_to_arcsec(0.5, filter="OS4")
    assert d_os2 == d_os4 == pytest.approx(0.32)


# ----------------------------------------------------------------------
# F051: DrizzlePSF.register on a failed centroid or zero iterations
# ----------------------------------------------------------------------


def test_register_failed_centroid_returns_unshifted_position(tmp_path):
    """F051: an all-zero model stamp returns the input position, not UnboundLocalError."""
    dpsf = _make_dpsf(tmp_path, _GaussianEPSF(zero=True))
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0))

    (ra_out, dec_out), _data, model = dpsf.register(ra, dec, "TEST", size=15)

    assert model.shape == (15, 15)
    assert ra_out == pytest.approx(ra, abs=1e-9)
    assert dec_out == pytest.approx(dec, abs=1e-9)


def test_register_rejects_zero_iterations(tmp_path):
    """F051: max_iterations < 1 raises ValueError instead of UnboundLocalError."""
    dpsf = _make_dpsf(tmp_path, _GaussianEPSF())
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(64.0, 64.0))

    with pytest.raises(ValueError, match="max_iterations"):
        dpsf.register(ra, dec, "TEST", size=15, max_iterations=0)
