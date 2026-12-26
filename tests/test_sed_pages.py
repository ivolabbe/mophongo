"""SED overview and summary pages: class selection, stamps, the DJA call and rendering.

Synthetic data only: no network (the DJA call is replaced) and no eazy-py
(the fits dict is made by hand in the layout of ``extract_fits``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import types
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from mophongo import sed_pages as sp

RA0, DEC0 = 34.40, -5.20


# --------------------------------------------------------------------------- inputs of any survey


def test_requested_ids_join_their_own_class_once() -> None:
    chosen = {"red": [5, 7], "z9": [9]}
    out = sp.add_requested(chosen, [7, 11, 3])
    assert out == {"red": [5, 7], "z9": [9], sp.REQUESTED: [11, 3]}
    assert sp.add_requested(out, [3, 12])[sp.REQUESTED] == [11, 3, 12]
    assert chosen == {"red": [5, 7], "z9": [9]}                 # the input is not changed
    assert sp.class_title(sp.REQUESTED)


@pytest.mark.parametrize("name, survey", [
    ("MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI_mMIRI_v0.1.fits", "MINERVA UDS"),
    ("UNCOVER_v5.5-setC_LW_SUPER_CATALOG_mMIRI_v0.5.fits", "UNCOVER"),
])
def test_survey_name_from_the_catalog_file(name: str, survey: str) -> None:
    assert sp.survey_name(Path("/data") / name) == survey


def test_band_configs_take_the_run_named_after_the_band() -> None:
    names = {Path("uds_f770w.json"): "uds_f770w", Path("uds_f770w_trial.json"): "uds_f770w_trial",
             Path("uds_f1280w.json"): "uds_f1280w", Path("a.json"): "uds_f444w"}
    assert sp.band_configs(names, ("f770w", "f1280w", "f1800w")) == {
        "f770w": Path("uds_f770w.json"), "f1280w": Path("uds_f1280w.json")}
    with pytest.raises(ValueError, match="two run configs"):
        sp.band_configs(names | {Path("cosmos_f770w.json"): "cosmos_f770w"}, ("f770w",))


# --------------------------------------------------------------------------- selection

DEFAULT = dict(use_phot=1, flag_star=0, flux_radius=0.2, use_aper=0.32, z_spec=-99.0,
               f444=100.0, e444=1.0, f770=50.0, e770=5.0, f1500=np.nan, e1500=np.nan, flag770=0, flag1500=0,
               z_new=2.0, z_old=2.0, z160=1.8, quiescent=False)


def _catalog(rows: list[dict]) -> tuple[Table, Table, Table]:
    """Catalog, new zout and release zout (UVJ from rest-frame fluxes) of ``rows`` over DEFAULT."""
    full = [DEFAULT | r for r in rows]
    n = len(full)
    col = {k: np.array([r[k] for r in full]) for k in DEFAULT}
    ids = np.arange(1, n + 1)
    cat = Table({"id": ids, "ra": RA0 + 0.001 * ids, "dec": np.full(n, DEC0),
                 "use_phot": col["use_phot"], "flag_star": col["flag_star"], "flux_radius": col["flux_radius"],
                 "use_aper": col["use_aper"], "z_spec": col["z_spec"],
                 "f_f444w": col["f444"], "e_f444w": col["e444"], "f_f770w": col["f770"], "e_f770w": col["e770"],
                 "f_f1500w": col["f1500"], "e_f1500w": col["e1500"],
                 "miri_flag_f770w": col["flag770"], "miri_flag_f1500w": col["flag1500"]})
    zout = Table({"id": ids, "z_phot": col["z_new"], "z160": col["z_new"] - 0.1, "z840": col["z_new"] + 0.1})
    # U-V 2.0, V-J 1.0 is quiescent; 0.5, 0.5 star forming
    u_v = np.where(col["quiescent"], 2.0, 0.5)
    v_j = np.where(col["quiescent"], 1.0, 0.5)
    release = Table({"id": ids, "z_phot": col["z_old"], "z160": col["z160"], "z840": col["z_old"] + 0.2,
                     "restV": np.ones(n), "restU": 10 ** (-0.4 * u_v), "restJ": 1 / 10 ** (-0.4 * v_j)})
    return cat, zout, release


# id: what it tests
ROWS = [
    dict(flag_star=1, flux_radius=0.1, f444=1000.0, f770=300.0, e770=10.0),             # 1 star, S/N 30
    dict(flag_star=1, flux_radius=0.1, f444=1000.0, f770=300.0, e770=15.0),             # 2 star, S/N 20
    dict(flag_star=1, flux_radius=0.1, f444=1000.0, f770=800.0, e770=10.0),             # 3 flat: not a star
    dict(flag_star=1, flux_radius=0.1, f444=1000.0, f770=300.0, e770=10.0, flag770=1),  # 4 flagged: not a star
    dict(f444=10.0, e444=1.0, f770=100.0, e770=10.0),                                    # 5 red, S/N 10
    dict(f444=10.0, e444=1.0, f770=100.0, e770=5.0),                                     # 6 red, S/N 20
    dict(f444=10.0, e444=1.0, f770=100.0, e770=10.0, flag770=4),                         # 7 red, flagged
    dict(f444=10.0, e444=1.0, f770=100.0, e770=10.0, z_old=0.5),                         # 8 red, but z < 1
    dict(f444=10.0, e444=1.0, f770=100.0, e770=8.0, z_old=0.5, z_spec=1.5),              # 9 red, z_spec 1.5
    dict(f444=1.0, e444=1.0, f770=100.0, e770=9.0),                                      # 10 red, F444W faint
    dict(z_spec=10.0, f444=500.0),                                                       # 11 z9 (spec), highz
    dict(z_old=9.5, z160=8.5, z_new=9.4, f444=300.0),                                    # 12 z9 (phot), highz
    dict(z_old=9.5, z160=7.0, z_new=9.4, f444=280.0),                                    # 13 z16 too low: highz
    dict(z_spec=10.0, f444=500.0, f770=np.nan, e770=np.nan),                             # 14 no MIRI: neither
    dict(z_spec=8.0, f444=200.0),                                                        # 15 highz
    dict(z_old=7.5, z_new=7.6, f444=150.0),                                              # 16 highz
    dict(z_old=7.5, z_new=13.0, f444=140.0),                                             # 17 z_new > 12: no
    dict(z_spec=8.0, f444=130.0, f1500=10.0, e1500=1.0, flag1500=4),                     # 18 flag 4 in F1500W
    dict(z_spec=8.0, f444=120.0, flag_star=1, use_phot=0),                               # 19 an AGN with the star flag
    dict(z_old=1.2, quiescent=True, f444=900.0),                                         # 20 q, bin 0
    dict(z_old=1.3, quiescent=True, f444=800.0),                                         # 21 q, bin 0
    dict(z_old=1.4, quiescent=True, f444=700.0),                                         # 22 q, bin 0
    dict(z_old=1.7, quiescent=True, f444=600.0),                                         # 23 q, bin 1
    dict(z_old=2.5, quiescent=True, f444=500.0),                                         # 24 q, bin 2
    dict(z_old=2.6, quiescent=True, f444=400.0),                                         # 25 q, bin 2
    dict(z_old=2.6, quiescent=True, f444=950.0, use_phot=0),                             # 26 q, use_phot 0
    dict(z_old=5.0, quiescent=True, f444=990.0),                                         # 27 q, outside bins
    dict(),                                                                              # 28 LRD, in MIRI
    dict(f770=np.nan, e770=np.nan),                                                      # 29 LRD, no MIRI
    dict(z_old=15.0, z_new=9.0, f444=160.0),                                             # 30 z_old > 12: no
    dict(z_spec=1.2, z_old=8.0, z_new=8.0, f444=170.0),                                  # 31 z_spec 1.2: no
]


@pytest.fixture
def tables() -> tuple[Table, Table, Table]:
    return _catalog(ROWS)


def test_classes_order_and_membership(tables: tuple[Table, Table, Table]) -> None:
    cat, zout, release = tables
    lrds = Table({"ra": [cat["ra"][27], RA0 + 1.0, cat["ra"][28], cat["ra"][27]],
                  "dec": [DEC0, DEC0, DEC0, DEC0 + 0.1 / 3600]})
    got = sp.select_classes(cat, zout, release, n=None, lrds=lrds)
    assert list(got) == list(sp.CLASSES)
    assert got["stars"] == [1, 2]
    assert got["red"] == [6, 9, 10, 5]                # F770W S/N 20, 12.5, 11.1, 10
    assert got["red_flagged"] == [7]
    assert got["z9"] == [11, 12]
    assert got["lrds"] == [28]                      # once, and not the one without MIRI
    assert got["highz"] == [11, 12, 13, 15, 16, 19]     # 19: star flag and use_phot = 0, but z_spec 8
    assert got["quiescent"] == [20, 21, 22, 23, 24, 25]


def test_classes_first_n(tables: tuple[Table, Table, Table]) -> None:
    cat, zout, release = tables
    got = sp.select_classes(cat, zout, release, n=4)
    assert got["highz"] == [11, 12, 13, 15]
    # the brightest of each bin in turn (20, 23, 24, then 21), listed in bin order
    assert got["quiescent"] == [20, 21, 23, 24]
    assert sp.select_classes(cat, zout, release, n=1)["red"] == [6]


def test_no_lrd_list_gives_an_empty_class(tables: tuple[Table, Table, Table]) -> None:
    assert sp.select_classes(*tables)["lrds"] == []


def test_z_spec_argument_replaces_the_catalog_column(tables: tuple[Table, Table, Table]) -> None:
    cat, zout, release = tables
    z = np.full(len(cat), np.nan)
    z[7] = 1.5                                       # row of id 8: now z >= 1, so red
    assert 8 in sp.select_classes(cat, zout, release, n=None, z_spec=z)["red"]
    assert 9 not in sp.select_classes(cat, zout, release, n=None, z_spec=z)["red"]


def test_uvj_of_a_source_without_rest_frame_fluxes_is_out_of_bounds() -> None:
    """EAZY writes -99 for all three rest-frame fluxes of a source without a fit."""
    zout = Table({"restU": [-99.0, 0.5], "restV": [-99.0, 1.0], "restJ": [-99.0, 1.5]})
    assert list(sp.uvj(zout)) == [-1, 0]


def test_rows_must_match(tables: tuple[Table, Table, Table]) -> None:
    cat, zout, release = tables
    with pytest.raises(ValueError, match="zout_release"):
        sp.select_classes(cat, zout, release[::-1])


def test_panel_text_marks_a_faint_f444w_color_as_a_limit(tables: tuple[Table, Table, Table]) -> None:
    cat, zout, release = tables
    q = sp.quantities(cat, zout, release)
    titles, notes = sp.panel_text("red", cat, [9, 6], q)        # rows of ids 10 and 7
    assert titles == ["10", "7"]
    assert notes[0][2].startswith("F444W - F770W >")
    assert any("no F444W counterpart" in line for line in notes[1])


# --------------------------------------------------------------------------- stamps


def _wcs(scale_arcsec: float, crpix: tuple[float, float]) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [RA0, DEC0]
    w.wcs.crpix = list(crpix)
    s = scale_arcsec / 3600
    w.wcs.cd = [[-s, 0.0], [0.0, s]]
    return w


def test_stamp_is_centered_on_the_position(tmp_path: Path) -> None:
    wcs = _wcs(0.08, (100.5, 100.5))
    image = np.zeros((200, 200), np.float32)
    image[80, 120] = 7.0
    fits.writeto(tmp_path / "mosaic.fits", image, wcs.to_header())
    ra, dec = (float(v) for v in wcs.all_pix2world(120, 80, 0))
    edge_ra, edge_dec = (float(v) for v in wcs.all_pix2world(3, 80, 0))
    sp.cut_stamps(tmp_path / "mosaic.fits", "miri_sci", "f770w", {"1": (ra, dec), "2": (edge_ra, edge_dec)},
                  tmp_path, half=1.2)
    with fits.open(tmp_path / "miri_sci_1_f770w.fits") as hdul:
        data, swcs = hdul[0].data, WCS(hdul[0].header)
    assert data.shape == (31, 31)                                     # 15 pixels each side
    assert data[15, 15] == 7.0 and np.nansum(data) == 7.0
    assert np.allclose(swcs.all_world2pix(ra, dec, 0), (15, 15), atol=1e-6)
    edge = fits.getdata(tmp_path / "miri_sci_2_f770w.fits")
    assert np.isnan(edge[:, :12]).all() and np.isfinite(edge[:, 12:]).all()


def test_extent_puts_the_position_at_the_origin(tmp_path: Path) -> None:
    # a point 0.3 pixel east and 0.4 pixel north of a bright pixel: the cutout centers on the nearest whole
    # pixel, so a symmetric extent would draw the bright pixel at (0, 0) instead of 0.3 pixel west, 0.4 south
    scale = 0.08
    wcs = _wcs(scale, (100.5, 100.5))
    image = np.zeros((200, 200), np.float32)
    image[80, 120] = 7.0
    fits.writeto(tmp_path / "stamp.fits", image, wcs.to_header())
    ra, dec = (float(v) for v in wcs.all_pix2world(119.7, 80.4, 0))
    center = SkyCoord(ra * u.deg, dec * u.deg)
    item = sp.stamp(tmp_path / "stamp.fits", center)
    e = sp.extent(item, center)
    ny, nx = item[0].shape
    iy, ix = np.unravel_index(np.nanargmax(item[0]), item[0].shape)
    east = e[0] + (ix + 0.5) * (e[1] - e[0]) / nx
    north = e[2] + (iy + 0.5) * (e[3] - e[2]) / ny
    assert np.allclose((east, north), (-0.3 * scale, -0.4 * scale), atol=1e-6)


def test_coadd_snr_is_the_snr_of_the_inverse_variance_mean() -> None:
    # (10 +- 1) and (20 +- 2): sum f/e^2 = 15, sum 1/e^2 = 1.25, S/N = 15 / sqrt(1.25); masked fluxes left out
    cat = Table({"f_a": [10.0, -99.0, np.nan], "e_a": [1.0, 1.0, 1.0],
                 "f_b": [20.0, 30.0, np.nan], "e_b": [2.0, 3.0, 1.0]})
    snr = sp.coadd_snr(cat, ("a", "b", "missing"))
    assert snr[0] == pytest.approx(15 / np.sqrt(1.25))
    assert snr[1] == pytest.approx(10.0)
    assert np.isnan(snr[2])


def test_stack_has_the_noise_of_an_inverse_variance_mean() -> None:
    # sigma 1 and 2 on the same grid: weights 1 and 1/4, noise of the mean 1 / sqrt(1.25) = 0.894
    rng = np.random.default_rng(3)
    wcs = _wcs(0.05, (100.5, 100.5))
    a = (rng.normal(scale=1.0, size=(200, 200)) + 5.0, wcs)
    b = (rng.normal(scale=2.0, size=(200, 200)) - 3.0, wcs)
    data, grid = sp.stack([None, a, b])
    assert grid is wcs
    assert sp.noise(data)[1] == pytest.approx(1 / np.sqrt(1.25), rel=0.03)
    assert abs(sp.noise(data)[0]) < 0.02                      # each background median taken out
    assert sp.stack([None, None]) is None


def test_rgb_keeps_faint_sources_below_white_and_bright_ones_unsaturated() -> None:
    # a 5 sigma source stays below white (white at 20 sigma); a 1000 sigma one saturates only its peak
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[:89, :89]
    blob = np.exp(-((xx - 44) ** 2 + (yy - 44) ** 2) / (2 * 4.0 ** 2))
    for peak, at_most in ((5.0, 0.0), (1000.0, 0.01)):
        chans = [rng.normal(size=(89, 89)) + peak * blob for _ in range(3)]
        image = sp.rgb(chans)
        assert image.shape == (89, 89, 3)
        assert (image >= 1).mean() <= at_most
        assert image[44, 44].min() > 0.3


def test_filter_wavelength_and_short_name() -> None:
    assert [sp.micron(b) for b in ("f070w", "f444w", "f1000w")] == [0.70, 4.44, 10.0]
    assert [sp._short(b) for b in ("f070w", "f277w", "f1000w")] == ["70", "277", "1000"]


def test_flam_of_one_microjansky_at_one_micron() -> None:
    expect = (1 * u.uJy).to_value(1e-20 * u.erg / u.s / u.cm**2 / u.AA, equivalencies=u.spectral_density(1 * u.um))
    assert np.isclose(sp.in_unit(1.0, 1.0, "flam"), expect) and np.isclose(expect, 29.9792458)
    assert sp.in_unit(2.0, 3.0, "fnu") == 3.0
    with pytest.raises(ValueError):
        sp.in_unit(1.0, 1.0, "lnu")


def test_binned_stamp_matches_the_stamp_of_the_binned_image(tmp_path: Path) -> None:
    # a residual on a 40 mas grid whose 2 x 2 blocks from its first pixel are the 80 mas pixels
    crpix_hi = (200.5, 150.5)
    hi, lo = _wcs(0.04, crpix_hi), _wcs(0.08, ((crpix_hi[0] + 0.5) / 2, (crpix_hi[1] + 0.5) / 2))
    rng = np.random.default_rng(3)
    fine = rng.normal(size=(300, 400)).astype(np.float32)
    coarse = fine.reshape(150, 2, 200, 2).sum(axis=(1, 3))
    fits.writeto(tmp_path / "resid.fits", fine, hi.to_header())
    fits.writeto(tmp_path / "sci.fits", coarse, lo.to_header())
    ra, dec = (float(v) for v in lo.all_pix2world(97.3, 61.8, 0))
    sp.cut_stamps(tmp_path / "resid.fits", "miri_resid", "f770w", {"1": (ra, dec)}, tmp_path, half=2.0, bin2=True)
    sp.cut_stamps(tmp_path / "sci.fits", "miri_sci", "f770w", {"1": (ra, dec)}, tmp_path, half=2.0)
    with fits.open(tmp_path / "miri_resid_1_f770w.fits") as a, fits.open(tmp_path / "miri_sci_1_f770w.fits") as b:
        assert a[0].data.shape == b[0].data.shape == (51, 51)
        assert np.allclose(a[0].data, b[0].data, atol=1e-4)          # flux kept, pixel for pixel
        wa, wb = WCS(a[0].header), WCS(b[0].header)
    pix = np.array([[0.0, 0.0], [25.0, 25.0], [50.0, 13.0]])
    assert np.allclose(wa.all_pix2world(pix, 0), wb.all_pix2world(pix, 0), atol=1e-9)


# --------------------------------------------------------------------------- DJA call


class _Reply:
    def __init__(self, content: bytes) -> None:
        self.content, self.url = content, "https://example/thumb"

    def raise_for_status(self) -> None:
        pass


def test_fetch_cutout_names_the_filter_and_refuses_html(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import astropy.units as u

    seen = []

    def fake_get(url: str, params: dict, timeout: int) -> _Reply:
        seen.append(params["filters"])
        return _Reply(b"<html>error</html>" if params["filters"] == "f162m-clear" else b"SIMPLE  =  T")

    monkeypatch.setattr(requests, "get", fake_get)
    sp.fetch_cutout(RA0, DEC0, 4 * u.arcsec, "f444w", tmp_path / "a.fits")
    sp.fetch_cutout(RA0, DEC0, 4 * u.arcsec, "f814w", tmp_path / "b.fits")
    with pytest.raises(RuntimeError):
        sp.fetch_cutout(RA0, DEC0, 4 * u.arcsec, "f162m", tmp_path / "c.fits")
    assert seen == ["f444w-clear", "f814w", "f162m-clear"]
    assert (tmp_path / "a.fits").read_bytes().startswith(b"SIMPLE") and not (tmp_path / "c.fits").exists()


# --------------------------------------------------------------------------- pages


BANDS = ["f150w", "f444w", "f770w", "f1500w"]
PIVOT = np.array([1.5, 4.4, 7.7, 15.0])


def _fit(z: float, scale: float, fixed: bool = False) -> dict:
    wave = np.geomspace(0.3, 30, 300)
    zgrid = np.linspace(0, 20, 401)
    fit = {"z": z, "chi2": 12.0, "nband": 3, "wave": wave, "flux": scale * wave ** 0.5,
           "model": scale * PIVOT ** 0.5, "zgrid": zgrid, "pz": np.exp(-0.5 * ((zgrid - z) / 0.1) ** 2),
           "band": BANDS, "pivot": PIVOT, "fnu": scale * PIVOT ** 0.5 * 1.05, "efnu": 0.05 * scale * PIVOT ** 0.5,
           "ok": np.array([True, True, True, False])}
    if fixed:
        fit["fixed"] = {"z": 3.0, "wave": wave, "flux": 0.8 * scale * wave ** 0.5,
                        "model": 0.8 * scale * PIVOT ** 0.5, "chi2": 30.0}
    return fit


def test_a_source_with_z_spec_is_drawn_at_z_spec_only() -> None:
    shown, where = sp.shown_fit(_fit(2.0, 1.0, fixed=True))
    assert where == "at z_spec = 3.000" and shown["chi2"] == 30.0
    assert np.allclose(shown["flux"], 0.8 * shown["wave"] ** 0.5) and np.allclose(shown["model"], 0.8 * PIVOT ** 0.5)
    shown, where = sp.shown_fit(_fit(2.0, 1.0))
    assert where == "z = 2.00" and shown["chi2"] == 12.0


@pytest.fixture
def eazy_fits() -> dict[int, dict]:
    return {i: {"release": _fit(2.0 + 0.1 * i, 1.0, fixed=i == 1), "with MIRI": _fit(2.1 + 0.1 * i, 1.0)}
            for i in range(1, 6)}


def test_overview_page_renders(tmp_path: Path, eazy_fits: dict[int, dict]) -> None:
    ids = [1, 2, 3, 4, 5]
    left_out = {i: (np.array([np.nan, np.nan, np.nan, 3.0]), np.array([np.nan, np.nan, np.nan, 0.5])) for i in ids}
    for name, kwargs in (("fit", {}), ("stars", {"draw_fit": False}), ("z9", {"overlay": "release"})):
        path = tmp_path / f"sed_{name}.png"
        sp.overview_page(eazy_fits, ids, [str(i) for i in ids], [("z_phot = 2.1", "")] * 5, path, "a test page",
                         left_out, **kwargs)
        assert path.stat().st_size > 10_000
    sp.overview_page(eazy_fits, [], [], [], tmp_path / "none.png", "empty")
    assert not (tmp_path / "none.png").exists()


def test_summary_page_renders(tmp_path: Path, eazy_fits: dict[int, dict]) -> None:
    cat, zout, release = _catalog([dict(), dict(), dict()])
    cat["ra"] = RA0 + np.array([0.0, 0.5, 3.0]) / 3600            # a neighbor at 0.5 arcsec
    wcs = _wcs(0.08, (150.5, 150.5))
    image = np.random.default_rng(1).normal(scale=0.1, size=(300, 300)).astype(np.float32)
    image[149:152, 149:152] += 5.0
    seg = np.zeros((300, 300), np.int32)
    seg[145:156, 145:156] = 1
    for name, data in (("sci", image), ("resid", 0.1 * image), ("seg", seg), ("nircam", image)):
        fits.writeto(tmp_path / f"{name}.fits", data, wcs.to_header())
    pos = {"1": (RA0, DEC0)}
    stamps = tmp_path / "cutouts"
    sp.cut_stamps(tmp_path / "sci.fits", "miri_sci", "f770w", pos, stamps)
    sp.cut_stamps(tmp_path / "resid.fits", "miri_resid", "f770w", pos, stamps)
    sp.cut_stamps(tmp_path / "seg.fits", "seg", "lw", pos, stamps)
    sp.cut_stamps(tmp_path / "nircam.fits", "dja", "f444w", pos, stamps)
    setup = sp.PageSetup(survey="TEST", miri_version="v0", eazy_run="v1", mophongo_run="run0", stamps=stamps,
                         hst=("f814w",), nircam=("f150w", "f444w"), miri=("f770w", "f1500w"),
                         catalog="TEST_mMIRI_v0", lines=(("line", 1.0),))
    path = tmp_path / "red" / "01_1_summary.png"
    sp.summary_page(1, "red", 1, cat, 0, eazy_fits[1], release, zout, 3.0, setup, path, z_origin="catalog")
    assert path.stat().st_size > 50_000
    assert sp.neighbors(cat, 0) == ["2 at 0.50\" (F444W 23.9)"]


def test_run_diagnostics_render(tmp_path: Path, tables: tuple[Table, Table, Table]) -> None:
    rng = np.random.default_rng(2)
    model = rng.uniform(10, 100, size=(50, 3))
    stats = sp.residual_stats(model * 1.1, np.ones_like(model), model, np.ones_like(model, bool),
                              ["f150w", "f444w", "f770w"], np.ones(50, bool))
    assert list(stats["band"]) == ["f444w", "f770w"]
    assert np.allclose(stats["median"], 1.1)
    lines = sp.residual_page(stats, tmp_path / "residuals.png")
    assert lines[2].startswith("| f444w | 50 | 1.100")
    cat, zout, release = tables
    q = sp.quantities(cat, zout, release)
    lines = sp.photoz_comparison(q, np.asarray(cat["use_phot"]) == 1, tmp_path / "photoz.png")
    assert lines[0] == "## Redshifts" and (tmp_path / "photoz.png").stat().st_size > 10_000


@pytest.fixture
def driver() -> types.ModuleType:
    """``examples/sed_pages.py`` as a module."""
    path = Path(__file__).resolve().parent.parent / "examples" / "sed_pages.py"
    spec = importlib.util.spec_from_file_location("sed_pages_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_photometry_on_the_pages_has_the_zeropoints_of_the_fit(tmp_path: Path, driver: types.ModuleType,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """EAZY fits catalog flux x zeropoint, so a flux that the model matches exactly must sit on the model."""
    import h5py

    n, zp = 6, np.array([0.9, 1.04, 1.0, 1.0])
    model = np.arange(1, n + 1)[:, None] * np.array([100.0, 200.0, 300.0, 400.0])
    ez = types.SimpleNamespace(
        cat=Table({"id": np.arange(1, n + 1)}), param={"PRIOR_ABZP": 23.9}, flux_columns=[f"f_{b}" for b in BANDS],
        zp=zp, ext_redden=np.ones(4), pivot=PIVOT * 1e4, zgrid=np.linspace(0.1, 2, 5), zbest=np.ones(n),
        fnu=model / zp, efnu_orig=np.full((n, 4), 2.0), fmodel=model, ok_data=np.ones((n, 4), bool))
    ez.show_fit = lambda k, **kwargs: {"flux_unit": u.uJy, "templz": PIVOT * 1e4, "templf": model[k],
                                       "model": model[k], "chi2": 1.0}
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["fit/chi2_fit"] = np.ones((n, 5))
    fit = sp.extract_run(ez, tmp_path / "x.h5", [2], {}, tmp_path)[2]
    assert np.allclose(fit["fnu"], fit["model"])
    assert np.allclose(fit["efnu"], 2.0 * zp)                                    # the S/N stays the catalog's

    monkeypatch.setattr(sp, "load_run", lambda h5, workdir: ez)
    driver.cmd_residuals(argparse.Namespace(command="residuals", h5=tmp_path / "x.h5", out=tmp_path),
                         Table({"id": np.arange(1, n + 1), "use_phot": np.ones(n, int)}))
    stats = Table.read(tmp_path / "miri_fit_residuals.csv")
    assert list(stats["band"]) == ["f444w", "f770w", "f1500w"] and np.allclose(stats["median"], 1.0)


def test_overview_with_a_source_requested_by_id(tmp_path: Path, driver: types.ModuleType,
                                                tables: tuple[Table, Table, Table]) -> None:
    """targets.json may hold the class of ids given with --ids, which select_classes does not return."""
    for name, table in zip(("cat", "zout", "rel"), tables):
        table.write(tmp_path / f"{name}.fits")
    (tmp_path / "targets.json").write_text(json.dumps({"red": [6], sp.REQUESTED: [8]}))
    (tmp_path / "eazy_fits.pkl").write_bytes(pickle.dumps(
        {i: {"release": _fit(2.0, 1.0), driver.NEW: _fit(2.1, 1.0)} for i in (6, 8)}))
    args = argparse.Namespace(command="overview", catalog=tmp_path / "cat.fits", zout=tmp_path / "zout.fits",
                              release_zout=tmp_path / "rel.fits", out=tmp_path, lrds=None, survey="test",
                              release_label="release")
    driver.cmd_overview(args, driver.read_table(args.catalog))
    for name in (f"sed_{sp.REQUESTED}.png", "photoz_comparison.png", "diagnostics.md"):
        assert (tmp_path / name).stat().st_size > 0


def test_load_run_reads_a_relative_h5_from_the_callers_directory(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative h5 path belongs to the caller's directory, not to workdir (2026-12-12: alma_eazy/alma_eazy/...)."""
    import sys

    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "x.h5").touch()
    opened: dict[str, Path] = {}
    hdf5 = types.ModuleType("eazy.hdf5")
    hdf5.initialize_from_hdf5 = lambda path, verbose: opened.update(path=Path(path), cwd=Path.cwd())
    hdf5.cat_from_hdf5 = hdf5.param_from_hdf5 = None
    eazy = types.ModuleType("eazy")
    eazy.hdf5 = hdf5
    monkeypatch.setitem(sys.modules, "eazy", eazy)
    monkeypatch.setitem(sys.modules, "eazy.hdf5", hdf5)
    monkeypatch.chdir(tmp_path)
    sp.load_run(Path("run/x.h5"), Path("run"))
    assert opened["path"] == (tmp_path / "run" / "x.h5").resolve()
    assert opened["cwd"] == (tmp_path / "run").resolve()
