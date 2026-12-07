"""The newest-release scan of ``examples/ozstar/minerva_latest.py`` on a synthetic arc tree."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "ozstar"
ARC = "arc:projects/minerva"

#: A field as arc lays it out, in miniature: two SUPER-catalog versions, a NIRCam
#: mosaic newer than any catalog, an older MIRI reduction, gzipped files, the
#: shipped ``_f770_wcs.csv`` spelling, a notebook checkpoint, and an F1280W
#: mosaic that has a weight map but no rms map.
FILES = [
    "uds/catalogs/n3.0_m3.1_v1.2.1/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_m3.1_v1.2.1_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
    "uds/catalogs/n3.0_m3.2_v1.3.0/ACS+WEBB_chi-mean/MINERVA-UDS_n3.0_m3.2_v1.3.0_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits",
    "uds/catalogs/n3.0_m3.2_v1.3.0/ACS+WEBB_chi-mean/EAzY/MINERVA-UDS_n3.0_m3.2_v1.3.0_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.eazypy.zout.fits",
    "uds/catalogs/n3.0_v1.2/ACS+WEBB_chi-mean/ancillary/MINERVA-UDS_n3.0_v1.2_ACS+WEBB_SEGMAP.fits.gz",
    "uds/catalogs/n3.0_v1.3/ACS+WEBB_chi-mean/ancillary/MINERVA-UDS_n3.0_v1.3_ACS+WEBB_SEGMAP.fits.gz",
    "uds/catalogs/n3.0_v1.3/LW_f277w-f356w-f444w_noise-equal/ancillary/MINERVA-UDS_n3.0_v1.3_LW_SEGMAP.fits.gz",
    "uds/mosaics/nircam/n3.0/bkgsub/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_sci_bkgsub.fits.gz",
    "uds/mosaics/nircam/n3.0/grizli/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_drc_wht.fits.gz",
    "uds/mosaics/nircam/n3.0/grizli/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_wcs.csv",
    "uds/mosaics/nircam/n4.0/bkgsub/uds-grizli-v9.0-minerva-v4.0-40mas-f444w-clear_drc_sci_bkgsub.fits.gz",
    "uds/mosaics/miri/m3.1/uds-sbkgsub-v3.1-80mas-f770w_drz_sci_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f770w_drz_sci_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f770w_drz_sci.fits.gz",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f770w_drz_wht.fits.gz",
    "uds/mosaics/miri/m3.2/rms_maps/uds-sbkgsub-v3.2-80mas-f770w_drz_rms_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/uds-v3.2_f770_wcs.csv",
    "uds/mosaics/miri/m3.2/.ipynb_checkpoints/uds-v3.2_f770_wcs-checkpoint.csv",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f1280w_drz_sci_extrabkg.fits.gz",
    "uds/mosaics/miri/m3.2/uds-sbkgsub-v3.2-80mas-f1280w_drz_wht.fits.gz",
    "uds/mosaics/miri/m3.2/uds-v3.2_f1280_wcs.csv",
]


def tree_lister(files: list[str]):
    """A ``Lister`` over a list of file paths below ``ARC``: name -> is a directory."""
    def lister(node: str) -> dict[str, bool]:
        prefix = node.removeprefix(f"{ARC}/").rstrip("/") + "/"
        out: dict[str, bool] = {}
        for f in files:
            if f.startswith(prefix):
                rest = f[len(prefix):].split("/")
                out[rest[0]] = len(rest) > 1
        if not out:
            raise FileNotFoundError(node)
        return out
    return lister


@pytest.fixture(scope="module")
def ml():
    sys.path.insert(0, str(EXAMPLES))
    try:
        yield importlib.import_module("minerva_latest")
    finally:
        sys.path.remove(str(EXAMPLES))


def test_newest_release_and_its_matching_inputs(ml):
    rel = ml.scan_field("uds", tree_lister(FILES))
    # newest SUPER catalog; segmap from the NIRCam catalog it was built on; F444W from its
    # NIRCam version, not the newer n4.0 (the segmap is on n3.0's grid); newest MIRI
    assert rel["versions"] == {"nircam": "n3.0", "miri": "m3.2", "catalog": "n3.0_m3.2_v1.3.0",
                               "segmap": "n3.0_v1.3"}
    assert rel["inputs"]["catalog"]["name"].endswith("v1.3.0_ACS+WEBB_Kf444w_SUPER_CATALOG_wMIRI.fits")
    assert rel["inputs"]["segmap"]["name"] == "MINERVA-UDS_n3.0_v1.3_ACS+WEBB_SEGMAP.fits"
    assert rel["inputs"]["segmap"]["uri"].endswith("ACS+WEBB_SEGMAP.fits.gz")
    assert "minerva-v3.0" in rel["inputs"]["sci_hi"]["name"]


def test_miri_weight_is_the_rms_map_never_drz_wht(ml):
    rel = ml.scan_field("uds", tree_lister(FILES))
    assert list(rel["bands"]) == ["f770w"]
    f770w = rel["bands"]["f770w"]
    assert f770w["wht_lo_kind"] == "rms"
    assert f770w["wht_lo"]["uri"] == f"{ARC}/uds/mosaics/miri/m3.2/rms_maps/uds-sbkgsub-v3.2-80mas-f770w_drz_rms_extrabkg.fits.gz"
    assert f770w["wht_lo"]["name"] == "uds-sbkgsub-v3.2-80mas-f770w_drz_rms_extrabkg.fits"
    assert f770w["sci_lo"]["name"] == "uds-sbkgsub-v3.2-80mas-f770w_drz_sci_extrabkg.fits"
    assert f770w["csv_lo"]["name"] == "uds-v3.2_f770w_wcs.csv"           # staged under the f770w name
    assert "rms" in rel["skipped"]["f1280w"]                              # no rms map: left out
    lines = ml.stage_lines(rel)
    assert not any("_drz_wht" in line for line in lines[3:])              # only F444W's grizli wht
    assert len(lines) == len({line.split("\t")[1] for line in lines}) == 8


def test_newer_nircam_only_catalog_beats_older_one_with_miri(ml):
    """COSMOS: n3.0_v1.3 (aperpy, July 2026) is newer than n3.0_m3.0_v1.0.1; v1.2.1 still beats v1.2."""
    cosmos = [f.replace("uds/", "cosmos/").replace("MINERVA-UDS", "MINERVA-COSMOS") for f in FILES]
    cosmos += ["cosmos/catalogs/n3.0_v1.4/ACS+WEBB_chi-mean/MINERVA-COSMOS_n3.0_v1.4_ACS+WEBB_Kf444w_SUPER_CATALOG.fits",
               "cosmos/catalogs/n3.0_v1.4/ACS+WEBB_chi-mean/ancillary/MINERVA-COSMOS_n3.0_v1.4_ACS+WEBB_SEGMAP.fits.gz"]
    rel = ml.scan_field("cosmos", tree_lister(cosmos))
    assert rel["versions"]["catalog"] == "n3.0_v1.4" and rel["versions"]["segmap"] == "n3.0_v1.4"
    assert rel["inputs"]["catalog"]["name"] == "MINERVA-COSMOS_n3.0_v1.4_ACS+WEBB_Kf444w_SUPER_CATALOG.fits"
    assert ml.catalog_key("n3.0_m3.1_v1.2.1") > ml.catalog_key("n3.0_v1.2")
    assert ml.catalog_key("n3.0_v1.3") > ml.catalog_key("n3.0_m3.0_v1.0.1")
    assert ml.catalog_key("n3.0_m3.2_v1.3.0") > ml.catalog_key("n3.0_v1.3")


def test_write_and_missing_segmap_catalog(ml, tmp_path):
    ml.write({"uds": ml.scan_field("uds", tree_lister(FILES))}, tmp_path)
    assert (tmp_path / "minerva_latest.json").is_file()
    tsv = (tmp_path / "minerva_latest_uds_stage.tsv").read_text().splitlines()
    assert all(line.startswith(f"{ARC}/uds/") and "\t" in line for line in tsv)
    no_seg = [f for f in FILES if "/n3.0_v1.3/" not in f]
    with pytest.raises(SystemExit, match="segmap"):
        ml.scan_field("uds", tree_lister(no_seg))


def test_release_photoz_is_the_nircam_zpiter_run_when_arc_has_it(ml):
    """The SUPER sfhz_blue_agn ZPiter zout and h5 of the segmap's NIRCam catalog, in either arc layout."""
    eazy = "uds/catalogs/n3.0_v1.3/ACS+WEBB_chi-mean/EAzY"
    stem = "MINERVA-UDS_n3.0_v1.3_ACS+WEBB_Kf444w"
    flat = [  # the n3.0_v1.3 layout: one directory, the run in the file name
        f"{eazy}/SFHZ_BLUE_AGN_SUPER_ZPiter{stem}_SUPER_zpiter_CATALOG_sfhz_blue_agn.zout.fits",
        f"{eazy}/SFHZ_BLUE_AGN_SUPER_ZPiter{stem}_SUPER_zpiter_CATALOG.sfhz_blue_agn.eazypy.h5",
        f"{eazy}/SFHZ_BLUE_AGN_SUPER_ZPiter{stem}_SUPER_zpiter_CATALOG.sfhz_blue_agn.eazypy.zphot.param",
        f"{eazy}/SFHZ_BLUE_AGN_SUPER_noZPiter{stem}_SUPER_CATALOG_sfhz_blue_agn.zout.fits",
        f"{eazy}/SFHZ_BLUE_AGN_SUPER_noZPiter{stem}_SUPER_CATALOG.sfhz_blue_agn.eazypy.h5",
        f"{eazy}/LARSON_SUPER_ZPiter{stem}_SUPER_zpiter_CATALOG.larson.eazypy.h5",
        f"{eazy}/LARSON_SUPER_noZPiter{stem}_SUPER_CATALOG_larson.zout.fits",
    ]
    rel = ml.scan_field("uds", tree_lister(FILES + flat))
    assert rel["eazy"]["zout"]["name"] == f"SFHZ_BLUE_AGN_SUPER_ZPiter{stem}_SUPER_zpiter_CATALOG_sfhz_blue_agn.zout.fits"
    assert rel["eazy"]["h5"]["uri"] == f"{ARC}/{flat[1]}"
    lines = ml.stage_lines(rel)
    assert len(lines) == 10 and sum("EAzY" in line for line in lines) == 2

    nested = [  # the n3.0_v1.2 layout: SFHZ_BLUE_AGN/<catalog>/<ZPiter|noZPiter>/, with aperture catalogs
        f"{eazy}/SFHZ_BLUE_AGN/SUPER/ZPiter/{stem}_SUPER_zpiter_CATALOG_sfhz_blue_agn.zout.fits",
        f"{eazy}/SFHZ_BLUE_AGN/SUPER/ZPiter/{stem}_SUPER_zpiter_CATALOG.sfhz_blue_agn.eazypy.h5",
        f"{eazy}/SFHZ_BLUE_AGN/SUPER/noZPiter/{stem}_SUPER_CATALOG_sfhz_blue_agn.zout.fits",
        f"{eazy}/SFHZ_BLUE_AGN/D020/ZPiter/{stem}_D020_CATALOG.sfhz_blue_agn.ZPiter.eazy.zout.fits",
        f"{eazy}/SFHZ_BLUE_AGN/SUPER/ZPiter/.ipynb_checkpoints/x-checkpoint.h5",
    ]
    rel = ml.scan_field("uds", tree_lister(FILES + nested))
    assert rel["eazy"]["zout"]["uri"] == f"{ARC}/{nested[0]}"
    assert rel["eazy"]["h5"]["uri"] == f"{ARC}/{nested[1]}"


def test_release_photoz_is_optional(ml):
    rel = ml.scan_field("uds", tree_lister(FILES))                        # no EAzY directory at all
    assert rel["eazy"] == {}
    assert len(ml.stage_lines(rel)) == 8
