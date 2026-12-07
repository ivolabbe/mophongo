"""Regression tests for review finding F030: the mMIRI ``w_<band>`` column from an rms map.

The MINERVA band configs name the release rms map as ``wht_lo`` with
``"wht_lo_kind": "rms"``. ``w_<band>`` must then follow the inverse variance
1/rms**2 the fit used: finite, in [0, 1], larger where the data are deeper. The
release rms maps mark uncovered pixels with inf, which made every value NaN
(masked); a map marking them with 0 inverted the column.
"""
from __future__ import annotations

import importlib
import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from mophongo import value_added as va
from mophongo.pipeline import ivar_from_rms

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"


def _import_from(directory: Path, name: str) -> types.ModuleType:
    """Import ``name`` from ``directory`` without keeping its logging setup."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(directory))
        root.handlers[:] = handlers
        root.setLevel(level)


def _rms_map(uncovered: float) -> np.ndarray:
    """Deep left half (rms 1), shallow right half (rms 3), an uncovered corner."""
    rms = np.ones((120, 200), np.float32)
    rms[:, 100:] = 3.0
    rms[:30, 170:] = uncovered
    return rms


#: deep, shallow and uncovered position on ``_rms_map``
X, Y = np.array([50.0, 140.0, 190.0]), np.array([60.0, 60.0, 10.0])


def _inputs(tmp_path: Path, uncovered: float) -> tuple[Table, Path, Path]:
    rms_path = tmp_path / "rms.fits"
    fits.PrimaryHDU(_rms_map(uncovered)).writeto(rms_path)
    base = Table({"id": [1, 2, 3], "x": X, "y": Y, "f_f444w": [100.0, 100.0, 100.0],
                  "e_f444w": [1.0, 1.0, 1.0]})
    fit_path = tmp_path / "uds_f770w_fit_table.fits"
    Table({"id": [1, 2, 3], "ap_flux_est3_1": [10.0, 10.0, 10.0], "ap_err_est3_1": [1.0, 1.0, 1.0],
           "flag_astrom_1": [0, 0, 0]}).write(fit_path)
    return base, fit_path, rms_path


@pytest.mark.parametrize("uncovered", [np.inf, 0.0], ids=["inf-marked", "zero-marked"])
def test_weight_from_an_rms_map_follows_its_inverse_variance(tmp_path: Path, uncovered: float) -> None:
    """band_columns(wht_kind="rms") gives the w_ of 1/rms**2: deep 1, shallow 1/9, uncovered 0."""
    base, fit_path, rms_path = _inputs(tmp_path, uncovered)
    got = va.band_columns(base, fit_path, rms_path, X, Y, wht_kind="rms").weight
    want = va.relative_weight(ivar_from_rms(_rms_map(uncovered)), X, Y)
    np.testing.assert_allclose(want, [1.0, 1.0 / 9.0, 0.0], rtol=1e-6)
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_weight_kind_is_checked(tmp_path: Path) -> None:
    base, fit_path, rms_path = _inputs(tmp_path, np.inf)
    with pytest.raises(ValueError, match="wht_kind"):
        va.band_columns(base, fit_path, rms_path, X, Y, wht_kind="var")


def test_relative_weight_ignores_non_finite_pixels() -> None:
    """An inf or NaN pixel in a weight map neither sets the normalization nor enters a box."""
    wht = ivar_from_rms(_rms_map(0.0))
    wht[:30, 170:] = np.inf
    wht[100:, :10] = np.nan
    w = va.relative_weight(wht, np.array([50.0, 140.0, 190.0, 12.0]), np.array([60.0, 60.0, 10.0, 115.0]))
    np.testing.assert_allclose(w, [1.0, 1.0 / 9.0, 0.0, 1.0], rtol=1e-6)


def _image(path: Path, data: np.ndarray, scale: float) -> Path:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [34.3, -5.3]
    w.wcs.crpix = [data.shape[1] / 2 + 0.5, data.shape[0] / 2 + 0.5]
    w.wcs.cd = [[-scale / 3600, 0], [0, scale / 3600]]
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data.astype(np.float32), w.to_header()).writeto(path)
    return path


def test_mmiri_builder_reads_the_configs_rms_map_as_rms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """make_mmiri_catalog.main() with a MINERVA config (wht_lo = inf-marked rms map, kind "rms")."""
    mmc = _import_from(EXAMPLES, "make_minerva_configs")
    mm = _import_from(EXAMPLES / "minerva", "make_mmiri_catalog")
    data, cfgdir, tables, out = (tmp_path / d for d in ("data", "configs", "tables", "out"))
    sci_hi = _image(data / "UDS" / "n3.0" / "f444w_sci.fits", np.zeros((240, 400)), 0.04)
    sci_lo = _image(data / "UDS" / "m3.1" / "f770w_sci.fits", np.zeros((120, 200)), 0.08)
    rms_lo = _image(data / "UDS" / "m3.1" / "rms_maps" / "f770w_rms.fits", _rms_map(np.inf), 0.08)
    ids = np.array([1, 2, 3])
    x_hi, y_hi = 2 * X + 0.5, 2 * Y + 0.5            # on the 40 mas grid; the builder bins by 2
    base = Table({"id": ids, "x": x_hi, "y": y_hi, "f_f444w": np.full(3, 100.0, np.float32),
                  "e_f444w": np.ones(3, np.float32), "w_f444w": np.ones(3, np.float32)})
    cat = (data / "UDS" / "n3.0_v1.2" / "ACS+WEBB_chi-mean"
           / "MINERVA-UDS_n3.0_v1.2_ACS+WEBB_Kf444w_SUPER_CATALOG.fits")
    cat.parent.mkdir(parents=True)
    base.write(cat)
    cfgdir.mkdir()
    (cfgdir / "uds_f770w.json").write_text(json.dumps(
        {"name": "uds_f770w", "sci_hi": str(sci_hi), "sci_lo": str(sci_lo), "wht_lo": str(rms_lo),
         "wht_lo_kind": "rms"}))
    (tables / "uds_f770w").mkdir(parents=True)
    Table({"id": ids, "x": x_hi, "y": y_hi, "ap_flux_est3_1": [10.0, 10.0, 10.0],
           "ap_err_est3_1": [1.0, 3.0, 1.0], "flag_astrom_1": np.zeros(3, np.int16)}
          ).write(tables / "uds_f770w" / "uds_f770w_fit_table.fits")
    monkeypatch.setattr(mmc, "DATA", data)
    monkeypatch.setattr(mm, "HERE", cfgdir)
    monkeypatch.setattr(sys, "argv", ["make_mmiri_catalog.py", "uds", "--tables", str(tables),
                                      "--version", "v0.1", "--run", "run4", "--out", str(out)])
    mm.main()
    tab = Table.read(next(out.glob("*_mMIRI_v0.1.fits")))
    w = np.ma.filled(tab["w_f770w"].astype(float), np.nan)
    assert np.all(np.isfinite(w)), f"w_f770w masked: {tab['w_f770w']}"
    np.testing.assert_allclose(w, [1.0, 1.0 / 9.0, 0.0], rtol=1e-6)


def test_relative_weight_is_the_box_mean_like_the_super_catalogs() -> None:
    """F030: w_ follows the SUPER catalog definition, aperpy SRC_MEDWHT / MAX_WHT.

    aperpy stores the mean of the positive weights in the 9 x 9 box (its
    SRC_MEDWHT column holds the mean) over the 99th percentile of the map.
    """
    wht = np.full((60, 60), 4.0)
    wht[25:35, 25:35] = 1.0          # a shallow patch
    wht[30, 30:34] = 100.0           # a few hot pixels in the box
    x, y = np.array([30.0]), np.array([30.0])
    box = wht[26:35, 26:35]
    top = np.percentile(wht[wht > 0], 99)
    w = va.relative_weight(wht, x, y)
    assert w[0] == pytest.approx(box[box > 0].mean() / top)
    assert w[0] != pytest.approx(np.median(box[box > 0]) / top)
