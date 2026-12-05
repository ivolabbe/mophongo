"""``_wcs.csv`` from the HDRTAB of a JWST-pipeline mosaic.

No network: the archive fetch is replaced by a stub that serves SIP terms for
some frames and refuses others, the way MAST refuses a frame that is still in
its exclusive-access period.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from mophongo import utils
from mophongo.psf import DrizzlePSF

PIX = 0.11 / 3600.0  # MIRI imager scale, deg
NAMES = [
    "jw01111001001_02101_00001_mirimage_cal.fits",
    "jw01111001001_02101_00002_mirimage_cal.fits",
    "jw02222001001_02101_00001_mirimage_cal.fits",  # refused by the archive
]
CRVAL = [(3.58, -30.40), (3.59, -30.39), (3.60, -30.38)]
MJD = [60000.2, 60000.4, 60900.0]


def _i2d(path: Path) -> Path:
    """A mosaic with an HDRTAB and nothing else that the reader needs."""
    n = len(NAMES)
    tab = Table({
        "FILENAME": NAMES,
        "DETECTOR": ["MIRIMAGE"] * n, "FILTER": ["F770W"] * n,
        "SUBARRAY": ["FULL"] * n,
        "EFFEXPTM": [500.0, 500.0, 6000.0], "XPOSURE": [500.0, 500.0, 6000.0],
        "TELAPSE": [500.0, 500.0, 6000.0],
        "EXPSTART": [m - 0.01 for m in MJD], "EXPMID": MJD,
        "EXPEND": [m + 0.01 for m in MJD],
        "DATE-BEG": ["2023-02-25T04:00:00"] * n,
        "DATE-END": ["2023-02-25T05:00:00"] * n,
        "WCSAXES": [2] * n, "RADESYS": ["ICRS"] * n,
        "CUNIT1": ["deg"] * n, "CUNIT2": ["deg"] * n,
        "CRPIX1": [693.5] * n, "CRPIX2": [512.5] * n,
        "CRVAL1": [c[0] for c in CRVAL], "CRVAL2": [c[1] for c in CRVAL],
        "CD1_1": [-PIX] * n, "CD1_2": [0.0] * n,
        "CD2_1": [0.0] * n, "CD2_2": [PIX] * n,
        "OBSGEO-X": [1.0e8] * n, "OBSGEO-Y": [2.0e8] * n, "OBSGEO-Z": [3.0e8] * n,
        "SUBSIZE1": [1032] * n, "SUBSIZE2": [1024] * n,
    })
    hdul = fits.HDUList([
        fits.PrimaryHDU(),
        fits.ImageHDU(np.zeros((4, 4), np.float32), name="SCI"),
        fits.table_to_hdu(tab),
    ])
    hdul[2].name = "HDRTAB"
    hdul.writeto(path)
    return path


def _archive(shift_first: float = 0.0):
    """Stub for ``_recon_many``: SIP for the first two frames, none for the third."""
    def fetch(names, workers, source="s3"):
        rows = []
        for i, name in enumerate(names[:2]):
            row = dict.fromkeys(utils.RECON_COLS)
            row.update(
                file=name, ext=1, exptime=500.0, naxis=2, naxis1=1032, naxis2=1024,
                crpix1=693.5, crpix2=512.5, crval1=CRVAL[i][0], crval2=CRVAL[i][1],
                cd1_1=-PIX, cd1_2=0.0, cd2_1=0.0, cd2_2=PIX,
                ctype1="RA---TAN-SIP", ctype2="DEC--TAN-SIP",
                a_order=2, b_order=2, a_2_0=1e-6 * (i + 1), b_0_2=2e-6 * (i + 1),
            )
            row["mjd-avg"] = MJD[i]
            rows.append(row)
        rows[0]["crval1"] += shift_first
        return rows, [(names[2], "HTTP Error 404: Not Found")]
    return fetch


def test_hdrtab_rows_are_linear(tmp_path):
    rows, groups = utils.hdrtab_wcs_rows(_i2d(tmp_path / "mosaic_i2d.fits"))
    assert [r["file"] for r in rows] == NAMES
    assert groups == [("MIRIMAGE", "F770W", "FULL")] * 3
    assert rows[2]["exptime"] == 6000.0 and rows[2]["mjd-avg"] == MJD[2]
    assert rows[0]["ctype1"] == "RA---TAN" and rows[0]["a_order"] is None
    assert (rows[1]["naxis1"], rows[1]["naxis2"]) == (1032, 1024)


def test_refused_frame_borrows_sip_from_nearest_in_time(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_recon_many", _archive())
    out = tmp_path / "mosaic_wcs.csv"
    df = utils.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), out_csv=out
    )
    assert list(df.columns) == list(utils.RECON_COLS) and len(df) == 3
    refused = df.iloc[2]
    # its own pointing, the SIP of frame 2 (MJD 60000.4 is nearer than 60000.2)
    assert (refused["crval1"], refused["crval2"]) == CRVAL[2]
    assert refused["a_2_0"] == pytest.approx(2e-6)
    assert refused["ctype1"] == "RA---TAN-SIP"

    keys, wcs, footprints, _ = DrizzlePSF.read_wcs_csv("unused", csv_file=str(out))
    assert len(keys) == 3 and wcs[keys[2]].sip is not None
    ra, dec = footprints[keys[2]].centroid.coords[0]
    assert abs(ra - CRVAL[2][0]) < 0.01 and abs(dec - CRVAL[2][1]) < 0.01


def test_hdrtab_linear_terms_win_over_a_moved_archive_header(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_recon_many", _archive(shift_first=1e-4))
    df = utils.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), out_csv=tmp_path / "w.csv"
    )
    assert df.iloc[0]["crval1"] == CRVAL[0][0]
    assert df.iloc[0]["a_2_0"] == pytest.approx(1e-6)


def test_no_fetch_writes_linear_wcs(tmp_path):
    df = utils.reconstruct_wcs_from_hdrtab(
        _i2d(tmp_path / "mosaic_i2d.fits"), fetch_sip=False
    )
    assert (tmp_path / "mosaic_wcs.csv").exists()
    assert df["a_order"].isna().all() and set(df["ctype1"]) == {"RA---TAN"}


@pytest.mark.parametrize("name, stem", [
    ("jw01111001001_02101_00001_mirimage_cal.fits", "jw01111001001_02101_00001_mirimage"),
    # base-36 activity id, SMILES intermediate name (UNCOVERed MIRI v0.2/v0.3, PID 6123 F2550W)
    ("jw06123005001_0210h_00002_mirimage_masked_sbkgsub_tweak_a3001_crf.fits", "jw06123005001_0210h_00002_mirimage"),
    ("jw02561001002_06101_00001_nrcalong_cal.fits", "jw02561001002_06101_00001_nrcalong"),
])
def test_canonical_stem_accepts_base36_activity(name, stem):
    assert utils.canonical_stem(name) == stem
