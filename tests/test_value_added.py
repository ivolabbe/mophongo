"""Tests for the mMIRI value-added columns (mophongo.value_added)."""
from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from mophongo import value_added as va


def _base() -> Table:
    """A NIRCam catalog with the MINERVA per-band columns (f_, e_, w_, t_)."""
    t = Table({"id": [1, 2, 3, 4, 5], "x": [10.0, 20.0, 30.0, 40.0, 50.0],
               "y": [10.0, 20.0, 30.0, 40.0, 50.0]})
    for band in ("f444w", "f480m"):
        t[f"f_{band}"] = np.array([100.0, 1.0, 100.0, 100.0, np.nan], dtype=np.float32)
        t[f"e_{band}"] = np.array([1.0, 1.0, 1.0, 1.0, np.nan], dtype=np.float32)
        t[f"w_{band}"] = np.ones(5, dtype=np.float32)
        t[f"t_{band}"] = np.ones(5, dtype=np.float32)
    t["tot_cor"] = np.ones(5)
    return t


def _fit_table(tmp_path, ids, flux, err, astrom=None, saturated=None):
    t = Table({"id": ids, "ap_flux_est3_1": flux, "ap_err_est3_1": err,
               "flag_astrom_1": astrom if astrom is not None else np.zeros(len(ids)),
               "FLAG_SATURATED_TMPL": saturated if saturated is not None else np.zeros(len(ids))})
    path = tmp_path / "x_f770w_fit_table.fits"
    hdu = fits.BinTableHDU(t)
    hdu.header["TABVER"] = 3
    hdu.header["EEANC1"] = "crds"
    hdu.header["EESCL1"] = 0.958
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return path


def _weight(tmp_path):
    wht = np.zeros((40, 40), dtype=np.float32)
    wht[:, :20] = 1.0
    wht[:, 20:] = 4.0
    path = tmp_path / "wht.fits"
    fits.PrimaryHDU(wht).writeto(path)
    return path


def test_band_columns_rows_flags_and_weights(tmp_path):
    base = _base()
    # rows by id, in another order; id 3 is not fitted
    fit = _fit_table(tmp_path, ids=[5, 2, 4, 1], flux=[60.0, 60.0, 60.0, 2.0], err=[10.0, 10.0, np.nan, 1.0],
                     astrom=[0, 0, 0, 1], saturated=[0, 1, 0, 0])
    x = (base["x"] + 0.5) / 2 - 0.5
    y = (base["y"] + 0.5) / 2 - 0.5
    wht = _weight(tmp_path)
    b = va.band_columns(base, fit, wht, x, y)
    np.testing.assert_array_equal(np.isfinite(b.flux), [True, True, False, False, True])
    assert b.flux[1] == 60.0 and b.err[1] == 10.0
    # id 2: detected (S/N 6), F444W S/N 1 -> 4; saturated template -> 2
    # id 5: detected, no F444W measurement -> 8; id 1: astrometry -> 1; id 4: no error -> nothing
    np.testing.assert_array_equal(b.flag, [va.FLAG_ASTROMETRY, va.FLAG_SATURATED | va.FLAG_NO_COUNTERPART,
                                           0, 0, va.FLAG_NO_REFERENCE])
    # weights over the 99th percentile (4): 0.25 left of MIRI pixel 20, 1 right of it;
    # x = 30, 40, 50 land on pixels 15, 20, 25, and the 9-pixel box median decides
    np.testing.assert_allclose(b.weight, [0.25, 0.25, 0.25, 1.0, 1.0])
    assert b.meta["EESCL1"] == pytest.approx(0.958)
    old = va.band_columns(base, fit, wht, x, y, unmeasured_as_faint=True)
    assert old.flag[4] == va.FLAG_NO_COUNTERPART


def test_band_columns_weights_from_an_rms_map_match_the_weight_map(tmp_path):
    """An rms map (wht_lo_kind = "rms") gives the w_ of the inverse-variance map it describes."""
    base = _base()
    fit = _fit_table(tmp_path, ids=[1, 2], flux=[60.0, 60.0], err=[10.0, 10.0])
    x = (base["x"] + 0.5) / 2 - 0.5
    y = (base["y"] + 0.5) / 2 - 0.5
    wht_path = _weight(tmp_path)
    ivar = va.band_columns(base, fit, wht_path, x, y)
    rms = 1 / np.sqrt(fits.getdata(wht_path))
    rms_path = tmp_path / "rms.fits"
    fits.PrimaryHDU(np.where(np.isfinite(rms), rms, 0).astype(np.float32)).writeto(rms_path)
    from_rms = va.band_columns(base, fit, rms_path, x, y, wht_kind="rms")
    np.testing.assert_allclose(from_rms.weight, ivar.weight)
    as_weight = va.band_columns(base, fit, rms_path, x, y)          # the old reading: inverted
    assert not np.allclose(as_weight.weight, ivar.weight)
    with pytest.raises(ValueError, match="wht_kind"):
        va.band_columns(base, fit, rms_path, x, y, wht_kind="var")


def test_band_columns_refuses_a_table_without_est3_errors(tmp_path):
    t = Table({"id": [1], "ap_flux_est3_1": [1.0], "flag_astrom_1": [0]})
    path = tmp_path / "old_fit_table.fits"
    t.write(path)
    with pytest.raises(ValueError, match="ap_err_est3_1"):
        va.band_columns(_base(), path, _weight(tmp_path), np.zeros(5), np.zeros(5))


def test_columns_go_after_the_last_nircam_band_and_aperture_columns_are_kept(tmp_path):
    base = _base()
    assert va.after_last_band(base) == "t_f480m"
    base["f_f770w"] = np.ones(5)                 # a _wMIRI catalog's aperture photometry
    base["e_f770w"] = np.ones(5)
    b = va.BandColumns(flux=np.arange(5.0), err=np.ones(5), weight=np.ones(5), flag=np.zeros(5, np.int16))
    with pytest.raises(ValueError, match="rename_aperture_columns"):
        va.add_band_columns(base, {"f770w": b}, "10 nJy")
    assert va.rename_aperture_columns(base, ["f560w", "f770w"]) == ["f_aper_f770w", "e_aper_f770w"]
    out = va.add_band_columns(base, {"f770w": b}, "10 nJy")
    i = out.colnames.index("t_f480m")
    assert out.colnames[i + 1:i + 4] == ["f_f770w", "e_f770w", "w_f770w"]
    assert out.colnames[-1] == "miri_flag_f770w"
    assert out["f_f770w"].dtype == base["f_f444w"].dtype
    assert str(out["f_f770w"].unit) == "10 nJy"
    # UNCOVER: the last NIRCam column is w_f480m
    uncover = Table({"id": [1], "f_f480m": [1.0], "e_f480m": [1.0], "w_f480m": [1.0], "tot_cor": [1.0]})
    assert va.after_last_band(uncover) == "w_f480m"
