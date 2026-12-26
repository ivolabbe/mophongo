"""Regression tests for the verification-harness and mock findings of the
2026-12-06 pre-release review (src/mophongo/verification.py and
src/mophongo/mock_mosaic.py).

Everything here runs on small synthetic inputs: tiny stand-in STDPSF grid
files, 256 x 256 MIRI mosaics, stand-in DrizzlePSF objects with Gaussian
PSFs, and a 256 x 256 / 128 x 128 nested image pair for the scenario runner.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from photutils.aperture import CircularAperture
from shapely.geometry import Polygon, box

from mophongo import mock_mosaic as mm
from mophongo import verification as ver
from mophongo.fit import FitConfig
from mophongo.psf_map import PSFRegionMap
from mophongo.utils import matching_kernel

REPO = Path(__file__).resolve().parents[1]
RA0, DEC0 = 34.5, -5.2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _gauss(n: int, sigma: float, x0: float | None = None, y0: float | None = None) -> np.ndarray:
    """Unit-sum circular Gaussian on an n x n grid (default center: stamp center)."""
    yy, xx = np.mgrid[:n, :n]
    x0 = (n - 1) / 2.0 if x0 is None else x0
    y0 = (n - 1) / 2.0 if y0 is None else y0
    g = np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / sigma**2)
    return g / g.sum()


def _write_grid(path: Path) -> None:
    """Write a minimal one-PSF STDPSF grid file that the loader accepts."""
    hdr = fits.Header()
    hdr["NXPSFS"] = 1
    hdr["NYPSFS"] = 1
    hdr["OVERSAMP"] = 4
    fits.writeto(path, _gauss(41, 4.0)[None].astype(np.float32), hdr, overwrite=True)


def _miri_mock(out: Path, frames: dict[str, list], **kwargs) -> mm.MockMosaic:
    """A 256 x 256 MIRI-only mock at 80 mas (no ePSF grids needed to write it)."""
    return mm.MockMosaic(
        out_dir=out,
        center_radec=(RA0, DEC0),
        miri_frames=frames,
        mosaic_pscale="miri",
        mosaic_npix=(256, 256),
        mosaic_crpix=(128.5, 128.5),
        **kwargs,
    )


def _fake_psf_at_source(sizes: dict[str, int], sigma: float = 1.5):
    """Stand-in for ``MockMosaic.get_filter_psf_radec``.

    Returns unit-sum Gaussians centered on the source position inside the
    stamp, as the real drizzled stamps are: the stamp's lower-left mosaic
    index is ``ceil(pos - size / 2)``.
    """

    def fake(self, filter_name, dpsf, positions, *, filter_pattern=None, size=None, verbose=False):
        n = sizes[filter_name]
        wcs = self._paths[filter_name]["wcs"]
        ra, dec = np.asarray(positions, dtype=float).T
        x, y = wcs.wcs_world2pix(ra, dec, 0)
        x0 = x - np.ceil(x - n / 2.0)
        y0 = y - np.ceil(y - n / 2.0)
        return np.stack([_gauss(n, sigma, xi, yi) for xi, yi in zip(x0, y0)])

    return fake


def _inject(mock: mm.MockMosaic, paths: dict, xy: np.ndarray, **kwargs) -> Table:
    """Inject sources at F770W mosaic pixel positions ``xy``."""
    from mophongo.psf import DrizzlePSF

    dpsfs = {f: DrizzlePSF(driz_image=str(p["fits"]), csv_file=str(p["csv"])) for f, p in paths.items()}
    ra, dec = paths["f770w"]["wcs"].wcs_pix2world(xy[:, 0], xy[:, 1], 0)
    return mock.inject_point_sources(
        paths, dpsfs, n=len(xy), positions_radec=(np.asarray(ra), np.asarray(dec)), seed=1, **kwargs
    )


# ---------------------------------------------------------------------------
# F196: default ePSF patterns
# ---------------------------------------------------------------------------


def test_default_stpsf_patterns_load_grids_in_the_current_naming(tmp_path):
    """F196: the default patterns of MockMosaic and of the verification
    harness must match grids written in the current ``..._GRID1_OS4`` order."""
    psf_dir = tmp_path / "psf"
    psf_dir.mkdir()
    for name in (
        "STDPSF_MIRI_F770W_FOV8_GRID1_OS4",
        "STDPSF_NRCA5_F444W_FOV4_GRID1_OS4",
        "STDPSF_NRCB5_F444W_FOV4_GRID1_OS4",
    ):
        _write_grid(psf_dir / f"{name}.fits")
    mock = mm.MockMosaic(
        out_dir=tmp_path / "mock",
        center_radec=(RA0, DEC0),
        nircam_lw_frames={"f444w": [mm.Pointing(RA0, DEC0, 0.0)]},
        miri_frames={"f770w": [mm.Pointing(RA0, DEC0, 0.0)]},
        mosaic_pscale="miri",
        mosaic_npix=(128, 128),
        mosaic_crpix=(64.5, 64.5),
    )
    paths = mock.write()

    dpsfs = mock.load_drizzle_psfs(paths, psf_dir=psf_dir)
    loaded = {f: sorted(d.epsf_obj.epsf) for f, d in dpsfs.items()}
    assert loaded["f770w"] == ["STDPSF_MIRI_F770W_FOV8_GRID1_OS4"], loaded
    assert loaded["f444w"] == [
        "STDPSF_NRCA5_F444W_FOV4_GRID1_OS4",
        "STDPSF_NRCB5_F444W_FOV4_GRID1_OS4",
    ], loaded

    harness = {"f444w": ver.DEFAULT_F444W_PATTERN, "f770w": ver.DEFAULT_F770W_PATTERN}
    dpsfs = mock.load_drizzle_psfs(paths, psf_dir=psf_dir, stpsf_patterns=harness)
    assert all(d.epsf_obj.epsf for d in dpsfs.values()), {f: list(d.epsf_obj.epsf) for f, d in dpsfs.items()}


def test_load_drizzle_psfs_fails_early_when_no_grid_matches(tmp_path):
    """F196: a pattern that matches no file stops at load time with a clear
    error, not later with a KeyError inside source injection."""
    psf_dir = tmp_path / "psf"
    psf_dir.mkdir()
    _write_grid(psf_dir / "STDPSF_MIRI_F770W_OS4_GRID1.fits")  # legacy token order
    mock = _miri_mock(tmp_path / "mock", {"f770w": [mm.Pointing(RA0, DEC0, 0.0)]})
    paths = mock.write()
    with pytest.raises(FileNotFoundError, match="F770W"):
        mock.load_drizzle_psfs(paths, psf_dir=psf_dir)


# ---------------------------------------------------------------------------
# F015, F198: build_wiener_psf_maps on stand-in DrizzlePSF objects
# ---------------------------------------------------------------------------

_S = 60.0 / 3600.0  # 60 arcsec squares


class _FakeDPSF:
    """Stand-in DrizzlePSF: footprints plus a PSF whose width depends on position."""

    def __init__(self, footprint: dict, sigma_of) -> None:
        self.footprint = footprint
        self.driz_footprint = box(RA0 - 2 * _S, DEC0 - 2 * _S, RA0 + 2 * _S, DEC0 + 2 * _S)
        self.driz_header = {}
        self.epsf_obj = SimpleNamespace(load_jwst_stdpsf=lambda **kw: None)
        self._sigma_of = sigma_of

    def get_driz_cutout(self, ra, dec, size=None, recenter=False):
        return SimpleNamespace(wcs=None)

    def get_psf(self, ra, dec, **kw):
        return _gauss(41, self._sigma_of(ra, dec))


def _rms_width(p: np.ndarray) -> float:
    yy, xx = np.mgrid[: p.shape[0], : p.shape[1]]
    return float(np.sqrt((p * (xx - p.shape[1] // 2) ** 2).sum() / p.sum()))


@pytest.fixture(scope="module")
def crossed_psf_maps(tmp_path_factory):
    """Two source detectors side by side (A: sigma 1.5, B: sigma 2.5) and two
    target pointings stacked in Dec (south: sigma 3.0, north: sigma 4.0), each
    spanning both detectors, so the overlay has four regions."""
    out = tmp_path_factory.mktemp("wiener")
    src = _FakeDPSF(
        {"A": box(RA0 - _S, DEC0 - _S, RA0, DEC0 + _S), "B": box(RA0, DEC0 - _S, RA0 + _S, DEC0 + _S)},
        lambda ra, dec: 1.5 if ra < RA0 else 2.5,
    )
    tgt = _FakeDPSF(
        {"T1": box(RA0 - _S, DEC0 - _S, RA0 + _S, DEC0), "T2": box(RA0 - _S, DEC0, RA0 + _S, DEC0 + _S)},
        lambda ra, dec: 3.0 if dec < DEC0 else 4.0,
    )
    mock = SimpleNamespace(
        blur_filter_psf=lambda name, psf, pscale=None: psf,
        _patterns={"f444w": ver.DEFAULT_F444W_PATTERN, "f770w": ver.DEFAULT_F770W_PATTERN},
    )
    paths = {"f444w": {"pscale": 0.04}, "f770w": {"pscale": 0.08}}
    return ver.build_wiener_psf_maps(
        mock, paths, {"f444w": src, "f770w": tgt}, out, psf_dir=out,
        reg_grid=[1e-4, 1e-3], psf_size_arcsec=1.64,
    )


def test_band_psf_maps_hold_the_psf_of_their_own_regions(crossed_psf_maps):
    """F015: source_map and target_map get one PSF plane per own region, and
    get_psf returns the PSF evaluated inside that region."""
    maps = crossed_psf_maps
    assert len(maps.kernel_map.regions) == 4
    for prm in (maps.source_map, maps.target_map):
        assert len(prm.psfs) == len(prm.regions), (prm.name, len(prm.psfs), len(prm.regions))
    for ra, true_sigma in ((RA0 - _S / 2, 1.5), (RA0 + _S / 2, 2.5)):
        for dec in (DEC0 - _S / 2, DEC0 + _S / 2):
            got = _rms_width(maps.source_map.get_psf(ra, dec))
            assert got == pytest.approx(true_sigma, rel=0.02), (ra, dec, got)
    for dec, true_sigma in ((DEC0 - _S / 2, 3.0), (DEC0 + _S / 2, 4.0)):
        got = _rms_width(maps.target_map.get_psf(RA0 + _S / 2, dec))
        assert got == pytest.approx(true_sigma, rel=0.02), (dec, got)


def test_wiener_psf_maps_carry_the_grid_pixel_scale(crossed_psf_maps):
    """F198: all three maps are sampled on the source-band grid and must say
    so, or an encircled-energy aperture falls back to 1.5 x FWHM."""
    maps = crossed_psf_maps
    assert [maps.source_map.pscale, maps.target_map.pscale, maps.kernel_map.pscale] == [0.04, 0.04, 0.04]


@pytest.mark.parametrize("loaded_by_the_mock", [True, False])
def test_wiener_psf_maps_use_the_patterns_the_mock_painted_with(tmp_path, loaded_by_the_mock):
    """SIM-06: another target filter must not get the F770W PSF. A mock whose
    ePSF grids the caller loaded has no record of them, only its own naming."""
    seen: dict[str, set] = {"f444w": set(), "f1280w": set()}
    foot = {"A": box(RA0 - _S, DEC0 - _S, RA0 + _S, DEC0 + _S)}

    def fake(filt: str, sigma: float) -> _FakeDPSF:
        dpsf = _FakeDPSF(foot, lambda ra, dec: sigma)
        dpsf.epsf_obj = SimpleNamespace(
            load_jwst_stdpsf=lambda filter_pattern=None, **kw: seen[filt].add(filter_pattern))
        dpsf.get_psf = lambda ra, dec, filter=None, **kw: (seen[filt].add(filter), _gauss(41, sigma))[1]
        return dpsf

    patterns = {"f444w": "NRC_F444W_mine", "f1280w": "MIRI_F1280W_mine"}
    mock = SimpleNamespace(
        blur_filter_psf=lambda name, psf, pscale=None: psf,
        _patterns=patterns if loaded_by_the_mock else {}, _stpsf_pattern_for=patterns.get,
    )
    ver.build_wiener_psf_maps(
        mock, {"f444w": {"pscale": 0.04}, "f1280w": {"pscale": 0.08}},
        {"f444w": fake("f444w", 1.5), "f1280w": fake("f1280w", 3.0)}, tmp_path, psf_dir=tmp_path,
        target_filter="f1280w", reg_grid=[1e-4], psf_size_arcsec=1.64,
    )
    assert seen == {filt: {pattern} for filt, pattern in patterns.items()}


# ---------------------------------------------------------------------------
# F195, F197: run_pipeline_extension_scenario
# ---------------------------------------------------------------------------


def test_scenario_rejects_a_bad_fit_override_before_detection(monkeypatch, tmp_path):
    """F195: a FitConfig keyword that does not exist (the old top-level
    ``aperture_diam``) fails at once, not after the detection step."""

    def detection_ran(*args, **kwargs):
        raise RuntimeError("detection ran before the fit configuration was checked")

    monkeypatch.setattr(ver, "remap_detection_to_truth", detection_ran)
    paths = {f: {"fits": tmp_path / f"mock_{f}_sci.fits", "pscale": 0.04} for f in ("f444w", "f770w")}
    with pytest.raises(TypeError, match="aperture_diam"):
        ver.run_pipeline_extension_scenario(
            "psf_wings", out_dir=tmp_path, paths=paths, noise_info={}, truth=Table(),
            psf_maps=None, fit_overrides={"aperture_diam": 0.7},
        )


def test_simulation_docs_pass_a_valid_fit_override():
    """F195: the ``fit_overrides`` example in docs/simulation.md builds a
    FitConfig when merged over the scenario defaults."""
    text = (REPO / "docs" / "simulation.md").read_text()
    examples = re.findall(r"fit_overrides=(\{.*\}),", text)
    assert examples, "no fit_overrides example found in docs/simulation.md"
    for literal in examples:
        overrides = ast.literal_eval(literal)
        FitConfig(**{"phot": {"aperture_diam": 0.5}, **overrides})


def _scenario_pair(
    out: Path, *, uncovered_cols: int = 0, sig_lo: float = 0.05
) -> tuple[dict, Table, ver.WienerPSFMaps]:
    """Nested 256 x 256 (40 mas) / 128 x 128 (80 mas) pair with Gaussian PSFs.

    ``uncovered_cols`` low-resolution columns on the left get zero data and
    zero weight, as outside a MIRI footprint; the sources are placed to the
    right of them. ``sig_lo`` is the low-resolution pixel noise.
    """
    rng = np.random.default_rng(3)
    nh, nl = 256, 128

    def make_wcs(n: int, pscale: float, crpix: float) -> WCS:
        w = WCS(naxis=2)
        w.wcs.crval = [RA0, DEC0]
        w.wcs.crpix = [crpix, crpix]
        w.wcs.cd = np.array([[-pscale / 3600, 0], [0, pscale / 3600]])
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.pixel_shape = (n, n)
        return w

    w_hi, w_lo = make_wcs(nh, 0.04, 128.5), make_wcs(nl, 0.08, 64.5)
    p_hi, p_lo40 = 4.0 / 2.355, 7.0 / 2.355
    nsrc = 14
    x = rng.uniform(max(40, 2 * uncovered_cols + 24), 216, nsrc)
    y = rng.uniform(40, 216, nsrc)
    size = rng.uniform(0.0, 1.5, nsrc)
    flux = 10 ** rng.uniform(2.0, 3.5, nsrc)
    sig_hi = 0.02
    img_hi = np.zeros((nh, nh))
    img_lo = np.zeros((nl, nl))
    for xi, yi, si, fi in zip(x, y, size, flux):
        img_hi += fi * _gauss(nh, np.hypot(si, p_hi), xi, yi)
        img_lo += fi * _gauss(nl, np.hypot(si, p_lo40) / 2, (xi - 0.5) / 2, (yi - 0.5) / 2)
    img_hi += rng.normal(0, sig_hi, img_hi.shape)
    img_lo += rng.normal(0, sig_lo, img_lo.shape)
    wht_lo = np.full(img_lo.shape, 1 / sig_lo**2)
    img_lo[:, :uncovered_cols] = 0.0
    wht_lo[:, :uncovered_cols] = 0.0

    paths = {}
    for filt, img, wht, w, ps in (
        ("f444w", img_hi, np.full(img_hi.shape, 1 / sig_hi**2), w_hi, 0.04),
        ("f770w", img_lo, wht_lo, w_lo, 0.08),
    ):
        sci = out / f"mock_{filt}_sci.fits"
        fits.writeto(sci, img.astype(np.float32), w.to_header(), overwrite=True)
        fits.writeto(out / f"mock_{filt}_wht.fits", wht.astype(np.float32), w.to_header(), overwrite=True)
        paths[filt] = {"fits": sci, "pscale": ps}

    truth = Table()
    truth["id"] = np.arange(1, nsrc + 1)
    truth["x_f444w"] = x
    truth["y_f444w"] = y
    truth["x_f770w"] = (x - 0.5) / 2
    truth["y_f770w"] = (y - 0.5) / 2
    truth["flux_f444w"] = flux
    truth["flux_f770w"] = flux
    truth["snr_f770w"] = flux / (sig_lo * np.sqrt(4 * np.pi) * (p_lo40 / 2))
    truth["source_sigma_pix"] = size
    truth["is_point_source"] = size < 0.1
    d32 = 0.32 / 0.04  # flux inside the 0.32" aperture of a circular Gaussian
    truth["flux_aper_D032_f444w"] = flux * (1 - np.exp(-0.5 * (d32 / 2 / np.hypot(size, p_hi)) ** 2))
    truth["valid_f444w"] = True
    truth["valid_f770w"] = True

    corners = w_hi.wcs_pix2world([[-0.5, -0.5], [nh - 0.5, -0.5], [nh - 0.5, nh - 0.5], [-0.5, nh - 0.5]], 0)
    poly = Polygon(corners)
    src = _gauss(41, p_hi)
    tgt = _gauss(41, p_lo40)
    kern = matching_kernel(src, tgt, method="wiener", reg=1e-4, recenter=False)
    maps = []
    for cube, name in ((src, "F444W"), (tgt, "F770W"), (kern, "kernel")):
        m = PSFRegionMap.from_footprints({"a": poly}, name=name)
        m.psfs = np.asarray([cube])
        maps.append(m)
    psf_maps = ver.WienerPSFMaps(maps[0], maps[1], maps[2], 1e-4, np.array([1.0]), np.array([1.0]))
    return paths, truth, psf_maps


def test_resid_std_over_noise_ignores_pixels_without_coverage(tmp_path):
    """F197: half of the low-resolution image has no coverage; the summary
    statistic must still read about 1 for a noise-limited fit, not
    sqrt(0.5) = 0.71."""
    paths, truth, psf_maps = _scenario_pair(tmp_path, uncovered_cols=64, sig_lo=2.0)
    res = ver.run_pipeline_extension_scenario(
        "psf_wings", out_dir=tmp_path, paths=paths, noise_info={}, truth=truth, psf_maps=psf_maps,
        source_diagnostic_count=0, full_diagnostic_highres_size=None, scene_diagnostic_count=0,
    )
    ivar = fits.getdata(paths["f770w"]["fits"].with_name("mock_f770w_wht.fits"))
    covered = ivar > 0
    direct = float(np.nanstd(res.residual_native[covered] * np.sqrt(ivar[covered])))
    assert 0.95 < direct < 1.05  # the fit is noise-limited on the covered pixels
    assert res.summary["resid_std_over_noise"] == pytest.approx(direct, rel=1e-6)


def test_scenario_judges_each_band_by_its_own_true_flux(tmp_path):
    """SIM-03: with F444W painted at 0.05 of the F770W flux, the F444W self-fit
    must be compared with the F444W truth."""
    paths, truth, psf_maps = _scenario_pair(tmp_path)
    ratio = 0.05
    for name, scale in (("sci", ratio), ("wht", ratio**-2)):  # same S/N, 20 x fainter
        path = paths["f444w"]["fits"].with_name(f"mock_f444w_{name}.fits")
        data, hdr = fits.getdata(path, header=True)
        fits.writeto(path, data * scale, hdr, overwrite=True)
    truth["flux_f444w"] = ratio * truth["flux_f770w"]
    res = ver.run_pipeline_extension_scenario(
        "psf_wings", out_dir=tmp_path, paths=paths, noise_info={}, truth=truth, psf_maps=psf_maps,
        source_diagnostic_count=0, full_diagnostic_highres_size=None, scene_diagnostic_count=0,
    )
    assert res.summary["med_hi"] == pytest.approx(1.0, abs=0.02)
    assert res.summary["med_lo"] == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(res.source_table["flux_true_1"], ratio * res.source_table["flux_true"])


def test_scenario_reports_the_published_estimator(tmp_path):
    """SIM-04: the MINERVA and UNCOVER catalogs publish ap_flux_est3; the
    scenario must compute it and judge it against the truth."""
    paths, truth, psf_maps = _scenario_pair(tmp_path)
    res = ver.run_pipeline_extension_scenario(
        "psf_wings", out_dir=tmp_path, paths=paths, noise_info={}, truth=truth, psf_maps=psf_maps,
        source_diagnostic_count=0, full_diagnostic_highres_size=None, scene_diagnostic_count=0,
        fit_overrides={"phot": {"aperture_diam": 0.7}},
    )
    assert np.isfinite(res.table["ap_flux_est3_2"]).all()
    assert np.isfinite(res.source_table["pull_2_est3"]).all()
    assert res.summary["med_lo_est3"] == pytest.approx(1.0, abs=0.02)


# ---------------------------------------------------------------------------
# F067: diagnostic figure
# ---------------------------------------------------------------------------


def test_diagnostic_image_has_no_placeholder_covariance_panel(monkeypatch, tmp_path):
    """F067: the last panel must not show a made-up 0.1 x identity labelled
    'Covariance Matrix'; an empty segmap must not crash the figure."""
    import matplotlib.pyplot as plt

    figures = []
    monkeypatch.setattr(plt, "close", lambda fig=None: figures.append(fig))
    img = np.random.default_rng(0).normal(size=(32, 32))
    for segmap in (np.zeros((32, 32), dtype=int), np.pad(np.ones((4, 4), dtype=int), 14)):
        ver.save_diagnostic_image(
            tmp_path / "diag.png", img, img, img, img, img, segmap=segmap, dpi=40
        )
    for fig in figures:
        ax_cov = fig.axes[7]
        assert not ax_cov.images
        assert "Covariance" not in ax_cov.get_title()
        assert all("Covariance" not in a.get_title() for a in fig.axes)


# ---------------------------------------------------------------------------
# F026, F025, F027, F200, F060: MockMosaic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, family",
    [
        ("f150w", "nircam_sw"),
        ("f182m", "nircam_sw"),
        ("f444w", "nircam_lw"),
        ("f410m", "nircam_lw"),
        ("f470n", "nircam_lw"),
        ("f322w2", "nircam_lw"),
        ("f300m", "nircam_lw"),
        ("f770w", "miri"),
        ("f1280w", "miri"),
    ],
)
def test_family_of_parses_medium_narrow_and_w2_filters(name, family):
    """F026: NIRCam medium, narrow and W2 filters are NIRCam, not MIRI."""
    assert mm._family_of(name) == family


def test_seeded_noise_differs_between_filters(tmp_path):
    """F025: with a fixed noise_seed, two bands on the same grid must not get
    the same standardized noise image."""
    p = mm.Pointing(RA0, DEC0, 0.0)
    mock = _miri_mock(tmp_path, {"f770w": [p], "f1280w": [p]}, noise_seed=0)
    paths = mock.write()
    info = mock.inject_noise_all(paths)
    z = {}
    for f in ("f770w", "f1280w"):
        sigma = info[f]["sigma_pix"]
        cov = sigma > 0
        z[f] = fits.getdata(paths[f]["fits"])[cov] / sigma[cov]
    assert abs(np.corrcoef(z["f770w"], z["f1280w"])[0, 1]) < 0.05
    # the same seed still reproduces the same realization
    again = _miri_mock(tmp_path / "again", {"f770w": [p], "f1280w": [p]}, noise_seed=0)
    paths2 = again.write()
    again.inject_noise_all(paths2)
    np.testing.assert_array_equal(fits.getdata(paths["f770w"]["fits"]), fits.getdata(paths2["f770w"]["fits"]))


def test_edge_skipped_source_is_invalid_in_that_filter(monkeypatch, tmp_path):
    """F027: a source whose larger stamp crosses the mosaic edge in a
    non-reference filter is not painted there, so its truth row must say
    valid=False and flux=NaN for that filter."""
    p = mm.Pointing(RA0, DEC0, 0.0)
    mock = _miri_mock(tmp_path, {"f770w": [p, p, p, p], "f1280w": [p, p, p, p]}, noise_seed=42)
    paths = mock.write()
    mock.inject_noise_all(paths)
    monkeypatch.setattr(mm.MockMosaic, "get_filter_psf_radec", _fake_psf_at_source({"f770w": 26, "f1280w": 80}))
    truth = _inject(mock, paths, np.array([[128.0, 128.0], [20.0, 128.0]]), ref_filter="f770w")
    assert list(truth["valid_f770w"]) == [True, True]
    assert list(truth["valid_f1280w"]) == [True, False]
    assert np.isfinite(truth["flux_f1280w"][0]) and np.isnan(truth["flux_f1280w"][1])
    painted = fits.getdata(paths["f1280w"]["truth_fits"])
    assert painted[118:139, 10:31].sum() == 0.0


def test_flux_ratio_scales_the_painted_flux_and_truth_of_a_filter(monkeypatch, tmp_path):
    """F200: ``flux_ratio`` paints a filter at a fixed fraction of the
    reference-filter flux and records that flux in the truth table; the
    default leaves every filter at the reference flux."""
    p = mm.Pointing(RA0, DEC0, 0.0)
    mock = _miri_mock(tmp_path, {"f770w": [p, p], "f1280w": [p, p]}, noise_seed=42)
    paths = mock.write()
    mock.inject_noise_all(paths)
    monkeypatch.setattr(mm.MockMosaic, "get_filter_psf_radec", _fake_psf_at_source({"f770w": 26, "f1280w": 26}))
    xy = np.array([[100.0, 100.0], [160.0, 150.0]])
    truth = _inject(mock, paths, xy, ref_filter="f770w", flux_ratio={"f1280w": 0.05})
    np.testing.assert_allclose(truth["flux_f1280w"], 0.05 * truth["flux_f770w"], rtol=1e-6)
    np.testing.assert_allclose(
        truth["flux_aper_D070_f1280w"], 0.05 * truth["flux_aper_D070_f770w"], rtol=1e-5
    )
    painted = {f: fits.getdata(paths[f]["truth_fits"]).sum() for f in ("f770w", "f1280w")}
    assert painted["f1280w"] == pytest.approx(0.05 * painted["f770w"], rel=1e-5)
    with pytest.raises(ValueError, match="ref_filter"):
        _inject(mock, paths, xy, ref_filter="f770w", flux_ratio={"f770w": 0.5})


def test_aperture_truth_is_centered_on_the_painted_source(monkeypatch, tmp_path):
    """F060: the truth aperture fluxes measure the painted source at its own
    position, matching an exact aperture on the truth image."""
    p = mm.Pointing(RA0, DEC0, 0.0)
    mock = _miri_mock(tmp_path, {"f770w": [p, p]}, noise_seed=42, apertures_arcsec=(0.32, 0.7))
    paths = mock.write()
    mock.inject_noise_all(paths)
    monkeypatch.setattr(mm.MockMosaic, "get_filter_psf_radec", _fake_psf_at_source({"f770w": 26}))
    xy = np.array([[100.0, 100.0], [150.3, 120.7], [80.6, 170.2]])
    truth = _inject(mock, paths, xy, ref_filter="f770w")
    painted = fits.getdata(paths["f770w"]["truth_fits"]).astype(float)
    pscale = paths["f770w"]["pscale"]
    for diam, col in ((0.32, "flux_aper_D032_f770w"), (0.7, "flux_aper_D070_f770w")):
        exact = CircularAperture(xy, r=0.5 * diam / pscale).do_photometry(painted, method="exact")[0]
        np.testing.assert_allclose(np.asarray(truth[col], dtype=float), exact, rtol=5e-3)


def test_sources_on_pixel_centers_are_painted_at_their_position(monkeypatch, tmp_path):
    """SIM-02: the stamp of a source on a pixel center goes to the origin of
    the cutout it was drizzled on. That origin is ``ceil`` of an integer there,
    so a second conversion of the position could put it one pixel away."""

    def fake(self, filter_name, dpsf, positions, *, filter_pattern=None, size=None, verbose=False):
        stamps = []
        for ra, dec in positions:  # what DrizzlePSF.get_psf_radec does, with a Gaussian PSF
            cutout = dpsf.get_driz_cutout(ra, dec, size=12, cutout_data=np.zeros((256, 256), "u1"))
            stamps.append(_gauss(12, 1.0, *cutout.wcs.world_to_pixel_values(ra, dec)))
        return np.stack(stamps)

    p = mm.Pointing(RA0, DEC0, 0.0)
    mock = _miri_mock(tmp_path, {"f770w": [p, p]}, noise_seed=42)
    paths = mock.write()
    mock.inject_noise_all(paths)
    monkeypatch.setattr(mm.MockMosaic, "get_filter_psf_radec", fake)
    xy = np.stack(np.meshgrid(np.arange(40, 216, 14), np.arange(40, 216, 14)), -1).reshape(-1, 2)
    truth = _inject(mock, paths, xy.astype(float), ref_filter="f770w")
    valid = np.asarray(truth["valid_f770w"])
    assert valid.sum() > 100
    painted = fits.getdata(paths["f770w"]["truth_fits"])
    peak_is_on_the_source = [
        np.unravel_index(np.argmax(painted[y - 3:y + 4, x - 3:x + 4]), (7, 7)) == (3, 3)
        for x, y in xy[valid]
    ]
    assert np.mean(peak_is_on_the_source) == 1.0
