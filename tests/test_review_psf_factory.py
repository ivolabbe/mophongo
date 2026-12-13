"""Regression tests for the psf_factory / jwst_psf / ee_anchor findings of the 2026-12-06 review."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.time import Time
from photutils.psf import GriddedPSFModel, STDPSFGrid

from mophongo import jwst_psf, psf_factory
from mophongo.ee_anchor import band_from_pattern
from mophongo.jwst_psf import fov_agnostic_pattern, make_extended_grid, write_stdpsf
from mophongo.pipeline import _psf_factory_kwargs
from mophongo.psf_factory import PSFFactory, _build_and_save, _modal_mjd

MIRI_RATE = "jw01837001001_02201_00001_mirimage_rate.fits"


class _StubBackend:
    """The JWST backend with the stpsf build replaced by a tiny constant grid."""

    name = "JWST"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        real = jwst_psf.jwst_backend
        self.detect = real.detect
        self.decode_filename = real.decode_filename
        self.filter_from_path = real.filter_from_path
        self.detectors_for_filter = real.detectors_for_filter

    def build(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            data=np.ones((1, 5, 5), dtype="float32"),
            meta={},
            grid_xypos=np.array([[512.0, 512.0]]),
        )


@pytest.fixture
def stub_backend(monkeypatch) -> _StubBackend:
    stub = _StubBackend()
    monkeypatch.setitem(psf_factory.BACKENDS, "JWST", stub)
    return stub


def _write_csv(path: Path, mjds: list[float]) -> Path:
    lines = ["file,mjd-avg"] + [f"{MIRI_RATE},{m}" for m in mjds]
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# F061: the modal date lies inside the observations
# ----------------------------------------------------------------------


def test_modal_mjd_lies_within_the_observations():
    """F061: a single epoch gives its own date, a dense window its median."""
    assert _modal_mjd(np.array([60000.0])) == 60000.0
    assert 60000.2 <= _modal_mjd(np.array([60000.2, 60000.4])) <= 60000.4
    assert _modal_mjd(np.array([59000.0, 60000.0, 60001.0, 60002.0])) == 60001.0


# ----------------------------------------------------------------------
# F174: the parallel build worker
# ----------------------------------------------------------------------


def test_parallel_build_worker_creates_output_directory(tmp_path, stub_backend):
    """F174: the pool worker creates the output directory, as the serial _save does."""
    out = tmp_path / "not" / "yet" / "STDPSF_MIRI_F770W_MJD60000_FOV8_GRID1_OS4.fits"
    job = {"telescope": "JWST", "outpath": str(out), "overwrite": False,
           "build": {"instrument": "MIRI", "filter": "F770W", "detector": "MIRI",
                     "date": 60000.0}}

    assert _build_and_save(job) == str(out)
    assert out.exists()


def test_parallel_from_csv_without_outdir_raises(tmp_path, stub_backend, monkeypatch):
    """F174: a parallel save with no outdir raises instead of writing a file named None."""
    def pool_started(*args, **kwargs):
        raise RuntimeError("the worker pool was started")

    monkeypatch.setattr(psf_factory, "prewarm_opds", pool_started)
    csv = _write_csv(tmp_path / "a2744-f770w_wcs.csv", [60000.0, 60100.0])
    factory = PSFFactory(outdir=None, fov_arcsec=8.0, workers=2)

    with pytest.raises(ValueError, match="outdir"):
        factory.from_csv(csv, save=True)


# ----------------------------------------------------------------------
# F017: the file name carries the oversampling
# ----------------------------------------------------------------------


@pytest.mark.parametrize("token", ["OS1", "OS2", "OS4", "OS8", "DET"])
def test_factory_filename_matches_its_pattern(token):
    """F017: a factory set up from a pattern writes names that the pattern finds."""
    pattern = rf"STDPSF_MIRI_F770W_MJD\d+_GRID9_{token}"
    factory = PSFFactory(fov_arcsec=8.0, **_psf_factory_kwargs(pattern))
    name = factory.filename(detector="MIRI", filt="F770W", mjd=60000.0)
    assert re.search(fov_agnostic_pattern(pattern), name), name


def test_per_call_oversample_reaches_the_file_name(tmp_path, stub_backend):
    """F017: build and from_csv with oversample=2 save ..._OS2.fits, not ..._OS4.fits."""
    factory = PSFFactory(outdir=str(tmp_path / "b"), fov_arcsec=8.0)
    factory.build(telescope="JWST", instrument="MIRI", filter="F770W", detector="MIRI",
                  date=60000.0, oversample=2, save=True)
    assert [p.name for p in (tmp_path / "b").glob("*.fits")] == [
        "STDPSF_MIRI_F770W_MJD60000_FOV8_GRID1_OS2.fits"]

    csv = _write_csv(tmp_path / "a2744-f770w_wcs.csv", [60100.0])
    factory = PSFFactory(outdir=str(tmp_path / "c"), fov_arcsec=8.0)
    factory.from_csv(csv, oversample=2, save=True)
    assert [p.name for p in (tmp_path / "c").glob("*.fits")] == [
        "STDPSF_MIRI_F770W_MJD60100_FOV8_GRID1_OS2.fits"]
    assert stub_backend.calls[-1]["oversample"] == 2


# ----------------------------------------------------------------------
# F173: a per-call field of view reaches the file name
# ----------------------------------------------------------------------


def test_per_call_fov_reaches_the_file_name(tmp_path, stub_backend):
    """F173: build and from_csv with fov_arcsec=30 save ..._FOV30_..., not the factory's FOV8."""
    factory = PSFFactory(outdir=str(tmp_path / "b"), fov_arcsec=8.0)
    factory.build(telescope="JWST", instrument="MIRI", filter="F770W", detector="MIRI",
                  date=60000.0, fov_arcsec=30.0, save=True)
    assert [p.name for p in (tmp_path / "b").glob("*.fits")] == [
        "STDPSF_MIRI_F770W_MJD60000_FOV30_GRID1_OS4.fits"]

    csv = _write_csv(tmp_path / "a2744-f770w_wcs.csv", [60100.0])
    factory = PSFFactory(outdir=str(tmp_path / "c"), fov_arcsec=8.0)
    factory.from_csv(csv, fov_arcsec=30.0, save=True)
    assert [p.name for p in (tmp_path / "c").glob("*.fits")] == [
        "STDPSF_MIRI_F770W_MJD60100_FOV30_GRID1_OS4.fits"]
    assert stub_backend.calls[-1]["fov_arcsec"] == 30.0


# ----------------------------------------------------------------------
# F053: build with an ISO date and save=True
# ----------------------------------------------------------------------


def test_build_with_iso_date_saves_like_mjd(tmp_path, stub_backend):
    """F053: an ISO date string writes the same file as the equivalent MJD and Time."""
    names = {}
    for label, date in (("mjd", float(Time("2024-01-15").mjd)),
                        ("time", Time("2024-01-15")),
                        ("iso", "2024-01-15")):
        out = tmp_path / label
        PSFFactory(outdir=str(out), fov_arcsec=8.0).build(
            telescope="JWST", instrument="MIRI", filter="F770W", detector="MIRI",
            date=date, save=True)
        names[label] = sorted(p.name for p in out.glob("*.fits"))

    assert names["mjd"] == ["STDPSF_MIRI_F770W_MJD60324_FOV8_GRID1_OS4.fits"]
    assert names["time"] == names["mjd"]
    assert names["iso"] == names["mjd"]


# ----------------------------------------------------------------------
# F175: the filter comes from the file name, not a directory
# ----------------------------------------------------------------------


@pytest.mark.parametrize("path, filt", [
    ("/data/run-f1000w-test/x-f770w_wcs.csv", "F770W"),
    ("/data/f444w_runs/cosmos-v3.0_f1280w_wcs.csv", "F1280W"),
    # release-style names parse as before
    ("/a/abell2744clu-uncovered-v0.2-80mas-f770w_wcs.csv", "F770W"),
    ("/a/uds-grizli-v8.0-minerva-v3.0-40mas-f444w-clear_wcs.csv", "F444W"),
    ("/a/egs-m2.1_f560w_wcs.csv", "F560W"),
])
def test_filter_from_path_reads_the_file_name(path, filt):
    """F175: a filter token in a parent directory does not override the file name."""
    assert jwst_psf._filter_from_path(path) == filt


# ----------------------------------------------------------------------
# F020: make_extended_grid on grids that mophongo writes
# ----------------------------------------------------------------------


class _FakeNIRCam:
    """Stand-in for stpsf.NIRCam: records detector and filter, returns a wide halo."""

    calls: list[dict] = []
    pixelscale = 0.0629

    def __init__(self) -> None:
        self.filter = None
        self.detector = None
        self.options: dict = {}

    def psf_grid(self, num_psfs=1, all_detectors=False, oversample=4, fov_arcsec=4.0,
                 verbose=False, **kw):
        n = int(round(fov_arcsec / self.pixelscale)) * int(oversample)
        n += (n + 1) % 2
        yy, xx = np.indices((n, n)) - n // 2
        halo = np.exp(-(xx**2 + yy**2) / (2.0 * 6.0**2))
        _FakeNIRCam.calls.append({"detector": self.detector, "filter": self.filter})
        return SimpleNamespace(data=np.repeat((halo / halo.sum())[None], num_psfs, axis=0))


@pytest.fixture
def fake_nircam(monkeypatch):
    _FakeNIRCam.calls = []
    monkeypatch.setattr(jwst_psf.stpsf, "NIRCam", _FakeNIRCam)
    return _FakeNIRCam


@pytest.fixture
def repo_grid(tmp_path) -> Path:
    """A 2x2 grid written by write_stdpsf under mophongo's own naming."""
    yy, xx = np.indices((41, 41)) - 20
    core = np.exp(-(xx**2 + yy**2) / (2.0 * 3.0**2))
    path = tmp_path / "STDPSF_NRCA5_F444W_FOV1_GRID4_OS4.fits"
    write_stdpsf(path, np.repeat((core / core.sum())[None], 4, axis=0),
                 xgrid=np.array([0, 2047]), ygrid=np.array([0, 2047]),
                 detector="NRCA5", filt="F444W")
    return path


def test_make_extended_grid_reads_detector_from_header(repo_grid, fake_nircam):
    """F020: a path to a mophongo-named grid uses its DETECTOR and FILTER header."""
    out = make_extended_grid(str(repo_grid), 2.0, return_stpsf=False)

    assert isinstance(out, GriddedPSFModel)
    assert (out.meta["detector"], out.meta["filter"]) == ("NRCA5", "F444W")
    assert fake_nircam.calls == [{"detector": "NRCA5", "filter": "F444W"}]


def test_make_extended_grid_keeps_caller_metadata(repo_grid, tmp_path, fake_nircam):
    """F020: an STScI-named grid gets NRCA5 for stpsf, and the caller's meta stays NRCAL."""
    stsci = tmp_path / "stsci" / "STDPSF_NRCAL_F444W.fits"
    stsci.parent.mkdir()
    shutil.copyfile(repo_grid, stsci)
    emp = STDPSFGrid(str(stsci))
    assert emp.meta["detector"] == "NRCAL"

    make_extended_grid(emp, 2.0, return_stpsf=False)

    assert emp.meta["detector"] == "NRCAL"
    assert fake_nircam.calls == [{"detector": "NRCA5", "filter": "F444W"}]


def test_make_extended_grid_without_detector_raises_valueerror(repo_grid, fake_nircam):
    """F020: a grid instance without detector metadata raises a ValueError that says so."""
    emp = STDPSFGrid(str(repo_grid))
    assert "detector" not in emp.meta

    with pytest.raises(ValueError, match="detector"):
        make_extended_grid(emp, 2.0, return_stpsf=False)
    assert fake_nircam.calls == []


# ----------------------------------------------------------------------
# F075: the EE anchor recognizes JWST patterns with any prefix
# ----------------------------------------------------------------------


@pytest.mark.parametrize("pattern, expected", [
    (r"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4", ("NIRCAM", "F444W")),
    (r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4", ("MIRI", "F770W")),
    (r"STDPSF_NRC.._F444W_MJD\d+_FOV30_GRID1_OS4", ("NIRCAM", "F444W")),
    ("UDS_MIRI_F770W_OS4_GRID1", ("MIRI", "F770W")),
    ("COSMOS_NRC.._F444W_OS4_GRID1", ("NIRCAM", "F444W")),
    (r"MIRI_F560W_MJD\d+_GRID9_OS4", ("MIRI", "F560W")),
    ("HST_WFC3IR_F160W_GRID1", None),
])
def test_band_from_pattern_accepts_any_prefix(pattern, expected):
    """F075: a JWST grid pattern without the STDPSF prefix still names its band."""
    assert band_from_pattern(pattern) == expected
