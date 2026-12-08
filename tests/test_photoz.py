"""EAZY setups: reading a release run's files, adding bands, writing them back.

The fit itself needs eazy-py and its templates and is checked against the
MINERVA release outside the test suite (``examples/minerva/run_eazy.py --subset``).
"""
from pathlib import Path

import numpy as np
import pytest
from astropy.table import MaskedColumn, Table

from mophongo import photoz

SETUPS = Path(__file__).resolve().parent.parent / "examples" / "minerva" / "eazy"

PARAM = """# a release parameter file
TEMPLATES_FILE            templates/sfhz/agn_blue_sfhz_13.param
SYS_ERR                   0.05   # five percent
CATALOG_FILE              /somewhere/else/cat.fits
FILTERS_RES               filters/FILTER.RES.latest
Z_STEP                    0.005
"""
TRANSLATE = "f_f444w  F377\ne_f444w  E377\nf_f150w F365\ne_f150w E365\n"
ZEROPOINT = "F377  1.039426  # f_f444w\nF365  0.935689  # f_f150w\n"


@pytest.fixture
def release(tmp_path: Path) -> Path:
    d = tmp_path / "release"
    d.mkdir()
    (d / "run.zphot.param").write_text(PARAM)
    (d / "run.zphot.translate").write_text(TRANSLATE)
    (d / "run.zphot.zeropoint").write_text(ZEROPOINT)
    return d


def test_read_parses_values_and_drops_comments(release: Path) -> None:
    setup = photoz.EazySetup.from_dir(release)
    assert setup.params["SYS_ERR"] == "0.05"
    assert setup.params["Z_STEP"] == "0.005"
    assert setup.translate == {"f_f444w": "F377", "e_f444w": "E377", "f_f150w": "F365", "e_f150w": "E365"}
    assert setup.zeropoints == {377: 1.039426, 365: 0.935689}
    assert setup.bands() == {"f444w": 377, "f150w": 365}
    assert setup.source == "release"


def test_from_dir_needs_one_param_and_translate(tmp_path: Path) -> None:
    (tmp_path / "a.param").write_text(PARAM)
    with pytest.raises(FileNotFoundError, match="translate"):
        photoz.EazySetup.from_dir(tmp_path)


def test_with_bands_adds_flux_and_error_at_the_given_zeropoint(release: Path) -> None:
    setup = photoz.EazySetup.from_dir(release)
    more = setup.with_bands({"f770w": 396, "f444w": 377}, zeropoint=1.0)
    assert more.translate["f_f770w"] == "F396" and more.translate["e_f770w"] == "E396"
    assert more.zeropoints[396] == 1.0
    assert more.zeropoints[377] == 1.0          # a band already fitted takes the new zeropoint
    assert more.zeropoints[365] == 0.935689     # the others keep theirs
    assert "f_f770w" not in setup.translate     # the original is unchanged


def test_write_keeps_the_release_and_sets_the_run(release: Path, tmp_path: Path) -> None:
    setup = photoz.EazySetup.from_dir(release).with_bands({"f770w": 396})
    out = tmp_path / "run"
    out.mkdir()
    param, translate, zeropoint = setup.write(out, "cat_mMIRI", Path("/data/cat_mMIRI.fits"))
    back = photoz.EazySetup.read(param, translate, zeropoint)
    assert back.params["CATALOG_FILE"] == "/data/cat_mMIRI.fits"
    assert back.params["MAIN_OUTPUT_FILE"] == str(out / "cat_mMIRI.eazypy")
    assert back.params["FILTERS_RES"] == "FILTER.RES.latest"
    for key in ("TEMPLATES_FILE", "SYS_ERR", "Z_STEP"):
        assert back.params[key] == setup.params[key]
    assert back.translate == setup.translate
    assert back.zeropoints == pytest.approx(setup.zeropoints)


def test_mask_flagged_masks_flux_and_error_where_the_bit_is_set() -> None:
    cat = Table({"f_f770w": [1.0, 2.0, 3.0], "e_f770w": [0.1, 0.2, 0.3],
                 "miri_flag_f770w": [0, 4, 5], "f_f1800w": MaskedColumn([1.0, 2.0, 3.0], mask=[1, 0, 0]),
                 "e_f1800w": [0.1, 0.2, 0.3], "miri_flag_f1800w": [0, 1, 0]})
    counts = photoz.mask_flagged(cat, ["f770w", "f1800w"], 4)
    assert counts == {"f770w": 2, "f1800w": 0}
    assert list(cat["f_f770w"].mask) == [False, True, True]
    assert list(cat["e_f770w"].mask) == [False, True, True]
    assert list(cat["f_f1800w"].mask) == [True, False, False]   # an existing mask is kept


def test_uvj_class() -> None:
    u_v = np.array([2.0, 1.0, 1.6, 3.0, np.nan])
    v_j = np.array([1.0, 1.0, 0.5, 1.0, 1.0])
    # quiescent above 0.72 (V-J) + 0.75 (and above 1.4 for V-J < 0.9); out of bounds -1
    assert list(photoz.uvj_class(u_v, v_j)) == [1, 0, 1, -1, -1]


def test_dz_stats() -> None:
    stats = photoz.dz_stats([1.0, 2.0, 3.3, np.nan], [1.0, 2.0, 2.0, 1.0])
    assert stats["n"] == 3
    assert stats["median"] == 0.0
    assert stats["above_0.15"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("directory", sorted(p.name for p in SETUPS.iterdir() if p.is_dir()))
def test_minerva_release_setups(directory: str) -> None:
    """Every vendored MINERVA setup reads, uses the sfhz templates and fits MIRI only in the _wMIRI runs."""
    setup = photoz.EazySetup.from_dir(SETUPS / directory)
    assert setup.params["TEMPLATES_FILE"] == "templates/sfhz/agn_blue_sfhz_13.param"
    assert "CATALOG_FILE" not in setup.params
    miri = {b: n for b, n in setup.bands().items() if b in photoz.MIRI_FILTERS}
    assert {n for n in miri.values()} <= set(photoz.MIRI_FILTERS.values())
    assert all(photoz.MIRI_FILTERS[b] == n for b, n in miri.items())
    if directory.endswith("_wMIRI"):
        assert miri and all(setup.zeropoints.get(n, 1.0) == 1.0 for n in miri.values())
    else:
        assert not miri
        assert setup.zeropoints and setup.zeropoints[205] == 1.0      # F160W anchors the ZPiter run


def test_zeropoint_lines_writes_eazy_format():
    text = photoz.zeropoint_lines([205, 377], [1.0, 1.0394261], ["f_f160w", "f_f444w"])
    assert text == "F205 1.000000  # f_f160w\nF377 1.039426  # f_f444w\n"
