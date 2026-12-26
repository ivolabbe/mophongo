"""EAZY setups: reading a release run's files, adding bands, writing them back.

The fit itself needs eazy-py and its templates and is checked against the
MINERVA release outside the test suite (``examples/minerva/run_eazy.py --subset``).
"""
import sys
import types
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


def test_with_bands_keeps_noisy_negative_fluxes(release: Path) -> None:
    """eazy leaves out fluxes below NOT_OBS_THRESHOLD; -90 drops real MIRI fluxes in 10 nJy."""
    param = release / "run.zphot.param"
    param.write_text(param.read_text() + "NOT_OBS_THRESHOLD   -90.0\n")
    setup = photoz.EazySetup.from_dir(release)
    assert float(setup.with_bands({"f2550w": 403}).params["NOT_OBS_THRESHOLD"]) < -1e6
    assert setup.params["NOT_OBS_THRESHOLD"] == "-90.0"  # the release's own run is reproduced as it was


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


class FakePhotoZ:
    """The parts of ``eazy.photoz.PhotoZ`` that ``photoz.run`` and ``iterate_zeropoints`` use, without fits.

    Three sources, bands F444W and F770W. EAZY has no fit of source 1 and writes -99 for its rest-frame fluxes.
    """

    def __init__(self, **files: object) -> None:
        self.NOBJ, self.idx = 3, np.arange(3)
        self.cat = Table({"id": [1, 2, 3], "ra": [34.0, 34.1, 34.2], "dec": [-5.0, -5.0, -5.0], "use_phot": [1, 1, 1]},
                         masked=True)
        self.zbest = np.array([-1.0, 1.0, 1.0])
        self.flux_columns, self.f_numbers, self.pivot = ["f_f444w", "f_f770w"], [377, 396], [44000.0, 77000.0]
        self.zp = np.ones(2)
        self.fmodel = np.full((3, 2), 100.0)
        self.fnu = np.array([[100.0, 100.0], [100.0, 130.0], [100.0, 5.0]])      # source 2: F770W 30% above the model
        self.efnu_orig = np.ones((3, 2))
        self.efnu = self.efnu_orig.copy()
        self.ok_data = np.ones((3, 2), bool)

    def set_sys_err(self, positive: bool = True) -> None: ...

    def fit_parallel(self, *args: object, **kwargs: object) -> None: ...

    def fit_catalog(self, *args: object, **kwargs: object) -> None: ...

    def iterate_zp_templates(self, *args: object, error_residuals: bool = False, **kwargs: object) -> None:
        if error_residuals:                                     # as eazy: the error touches the model
            self.efnu = np.maximum(self.efnu_orig, np.abs(self.fmodel - self.fnu * self.zp))

    def standard_output(self, **kwargs: object) -> tuple[Table, None]:
        return Table({"id": [1, 2, 3], "z_phot": self.zbest, "restU": [-99.0, 1.0, 10 ** -0.8],
                      "restV": [-99.0, 2.0, 1.0], "restJ": [-99.0, 3.0, 10 ** 0.4]}), None


@pytest.fixture
def fake_eazy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """eazy replaced by :class:`FakePhotoZ`; returns an empty stand-in for an eazy-photoz checkout."""
    eazy, sub, hdf5 = (types.ModuleType(n) for n in ("eazy", "eazy.photoz", "eazy.hdf5"))
    eazy.__version__, sub.PhotoZ, eazy.photoz, eazy.hdf5 = "0", FakePhotoZ, sub, hdf5
    for module in (eazy, sub, hdf5):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in photoz.INPUT_NAMES:
        (inputs / name).touch()
    return inputs


def test_run_gives_a_source_without_a_fit_no_color_and_class_minus_1(release: Path, tmp_path: Path,
                                                                     fake_eazy: Path) -> None:
    """EAZY writes -99 for restU, restV and restJ of a source it could not fit; -99 / -99 is not a color of 0."""
    dest = photoz.run(tmp_path / "cat.fits", photoz.EazySetup.from_dir(release), tmp_path / "out", fake_eazy,
                      write_h5=False)
    zout = Table.read(dest)
    assert list(zout["uvj_class"]) == [-1, 0, 1]
    assert zout["u_v"].mask[0] and zout["v_j"].mask[0]          # NaN in the file
    assert zout["u_v"][1] == pytest.approx(2.5 * np.log10(2)) and zout["v_j"][2] == pytest.approx(1.0)


def test_zeropoint_residual_table_keeps_large_residuals(release: Path, tmp_path: Path, fake_eazy: Path) -> None:
    """The S/N cut of the table is on the catalog errors; eazy raises its own errors to the size of the residual."""
    photoz.iterate_zeropoints(tmp_path / "cat.fits", photoz.EazySetup.from_dir(release), tmp_path / "out", fake_eazy,
                              niter=2, min_bands=0)
    resid = Table.read(tmp_path / "out" / "cat.zpiter.resid.fits")
    assert np.allclose(np.ma.filled(resid["r_f770w"], np.nan), [1.0, 1.3, np.nan], equal_nan=True)   # S/N 100, 130, 5
    assert np.allclose(resid["r_f444w"], 1.0)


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


class EazyMasks:
    """How eazy-py 0.8.6 decides which bands count: the systematic error first, then ``efnu > 0`` and the threshold."""

    def __init__(self, fnu: list, efnu: list, threshold: float) -> None:
        self.fnu, self.efnu_orig = np.array(fnu, float), np.array(efnu, float)
        self.param = {"NOT_OBS_THRESHOLD": threshold, "SYS_ERR": 0.05}
        self.efnu = np.sqrt(self.efnu_orig**2 + (0.05 * np.maximum(self.fnu, 0)) ** 2)
        self.set_ok_data()

    def set_ok_data(self) -> None:
        threshold = self.param["NOT_OBS_THRESHOLD"]
        self.ok_data = (self.efnu > 0) & (self.fnu > threshold) & np.isfinite(self.fnu) & np.isfinite(self.efnu)


def test_leave_out_keeps_noise_and_drops_missing_bands_and_artifacts() -> None:
    #        measured, real negative, -99 of a missing band, NaN, artifact, negative at -8 sigma that the release fitted
    ez = EazyMasks([[50.0, -400.0, -99.0, np.nan, -900.0, -80.0]], [[5.0, 300.0, -99.0, np.nan, 20.0, 10.0]], -1e9)
    assert ez.ok_data[0, 2]  # eazy alone fits the missing band as -99 +- 99
    assert photoz.leave_out(ez) == (2, 1)
    assert list(ez.ok_data[0]) == [True, True, False, False, False, True]


def test_load_h5_gives_missing_bands_as_nan(tmp_path: Path, fake_eazy: Path) -> None:
    """eazy's loader writes -99 for them and would read the lowest threshold from the file."""
    import h5py

    path = tmp_path / "run.eazypy.h5"
    with h5py.File(path, "w") as f:
        f["cat/ok_data"] = np.array([[True, False], [True, True]])
        f["cat/flux_columns"], f["cat/err_columns"] = [b"f_f444w", b"f_f770w"], [b"e_f444w", b"e_f770w"]
    module = sys.modules["eazy.hdf5"]
    module.cat_from_hdf5 = lambda p: (Table({"f_f444w": [1.0, 2.0], "f_f770w": [-99.0, -400.0],
                                             "e_f444w": [1.0, 1.0], "e_f770w": [-99.0, 300.0]}), "translate")
    module.param_from_hdf5 = lambda p: {"NOT_OBS_THRESHOLD": -90.0}
    module.initialize_from_hdf5 = lambda p, verbose: (module.cat_from_hdf5(p)[0], module.param_from_hdf5(p))
    cat, param = photoz.load_h5(path)
    assert np.isnan(cat["f_f770w"][0]) and np.isnan(cat["e_f770w"][0])
    assert cat["f_f770w"][1] == -400.0 and param["NOT_OBS_THRESHOLD"] < -1e6
    assert module.param_from_hdf5(path)["NOT_OBS_THRESHOLD"] == -90.0  # eazy itself is left as it was
