"""The PSF and kernel maps of a finished fit are read, never rebuilt (phot, loadfit, stamps, diag).

The run directory holds maps as the code before 2026-12-13 wrote them: hi-res stamps at 0.04", lo-res stamps at
0.08" without the ``grid`` field, a kernel of the k-fold resize with the old source tag. Only DrizzlePSF is replaced,
by Gaussian stamps on the grid the code asks for.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from shapely.geometry import Polygon

import mophongo.psf as psf_module
from mophongo import utils
from mophongo.pipeline import Pipeline, _provenance, _stamp_provenance, normalize
from mophongo.psf_map import PSFRegionMap

FWHM = {"hi": 0.16, "lo": 0.30}  # arcsec


def _gauss(fwhm: float, pscale: float, size: float = 4.0) -> np.ndarray:
    n = int(round(size / pscale))
    y, x = (np.mgrid[:n, :n] - (n - 1) / 2) * pscale
    g = np.exp(-0.5 * (x * x + y * y) / (fwhm / 2.3548) ** 2)
    return g / g.sum()


def _header(n: int, pscale: float) -> fits.Header:
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval = ["RA---TAN", "DEC--TAN"], [150.0, 2.0]
    w.wcs.crpix, w.wcs.cdelt = [n / 2 + 0.5] * 2, [-pscale / 3600, pscale / 3600]
    return w.to_header()


class _GaussDrizzlePSF:
    """The DrizzlePSF attributes the map steps read."""

    def __init__(self, driz_image: str, csv_file: str | None = None, grid_image: str | None = None,
                 kernel: str | None = None, pixfrac: float | None = None) -> None:
        self.band = "hi" if Path(driz_image).name == "hi.fits" else "lo"
        grid = WCS(fits.getheader(grid_image or driz_image))
        self.driz_pscale = float(proj_plane_pixel_scales(grid)[0] * 3600)
        self.driz_footprint = Polygon(WCS(fits.getheader(driz_image)).calc_footprint())
        self.footprint = {("exp1", 1): self.driz_footprint}
        self.epsf_obj = SimpleNamespace(epsf={})

    def drizzle_params(self) -> tuple[str, float]:
        return "square", 0.75

    def get_psf_radec(self, positions, size: float = 4.0, **kw) -> np.ndarray:
        return np.repeat(_gauss(FWHM[self.band], self.driz_pscale, size)[None], len(positions), 0)


def _band_map(foot: Polygon, stamp: np.ndarray, pscale: float, **prov) -> PSFRegionMap:
    prm = PSFRegionMap.from_footprints({"mosaic": foot})
    prm.psfs, prm.pscale = stamp[None].astype(np.float32), pscale
    _stamp_provenance(prm, psf_size=4.0, blur_fwhm=0.0, **prov)
    return prm


@pytest.fixture()
def old_run(tmp_path, monkeypatch) -> Path:
    """Config of a fit from before 2026-12-13, with its maps and a fit table."""
    monkeypatch.setattr(psf_module, "DrizzlePSF", _GaussDrizzlePSF)
    monkeypatch.setattr(Pipeline, "_load_epsf", lambda self, *a, **k: None)
    hdr_hi, hdr_lo = _header(64, 0.04), _header(32, 0.08)
    fits.writeto(tmp_path / "hi.fits", np.ones((64, 64), np.float32), hdr_hi)
    fits.writeto(tmp_path / "hi_wht.fits", np.ones((64, 64), np.float32), hdr_hi)
    fits.writeto(tmp_path / "seg.fits", np.ones((64, 64), np.int32), hdr_hi)
    fits.writeto(tmp_path / "lo.fits", np.zeros((32, 32), np.float32), hdr_lo)
    fits.writeto(tmp_path / "wht.fits", np.ones((32, 32), np.float32), hdr_lo)
    cat = Table({"id": [1], "x": [32.0], "y": [32.0], "ra": [150.0], "dec": [2.0]})
    cat.write(tmp_path / "cat.fits")
    cfg = {"name": "old", "out_dir": str(tmp_path / "out"), "csv_hi": "hi.csv", "csv_lo": "lo.csv",
           "psf": {"size": 4.0, "blur_fwhm": None, "ee_anchor": "none"}}
    for key, name in (("sci_hi", "hi"), ("wht_hi", "hi_wht"), ("segmap", "seg"), ("catalog", "cat"),
                      ("sci_lo", "lo"), ("wht_lo", "wht")):
        cfg[key] = str(tmp_path / f"{name}.fits")
    path = tmp_path / "old.json"
    path.write_text(json.dumps(cfg))

    pipe = Pipeline.from_config(path)
    foot = Polygon(WCS(fits.getheader(tmp_path / "hi.fits")).calc_footprint())
    hi = _band_map(foot, _gauss(FWHM["hi"], 0.04), 0.04, pattern=pipe.run_config.psf.pattern_hi)
    lo = _band_map(foot, _gauss(FWHM["lo"], 0.08), 0.08, pattern=pipe.run_config.psf.pattern_lo)
    hi.to_file(pipe.f_psf_hi)
    lo.to_file(pipe.f_psf_lo)
    _write_kernel(pipe, hi, lo, 2, "region-map-index")
    cat.write(pipe.f_fit_table)
    return path


def _write_kernel(pipe: Pipeline, hi: PSFRegionMap, lo: PSFRegionMap, ratio: int, source: str) -> None:
    kern = hi.overlay_with(lo)
    k = utils.matching_kernel(np.asarray(hi.psfs[0], float), np.asarray(lo.psfs[0], float),
                              pixel_ratio=ratio, method="wiener", reg=1e-3)
    kern.psfs = normalize(k)[None]
    _stamp_provenance(kern, kernel_method="wiener", kernel_reg=1e-3, kernel_psf_source=source, psf_size=4.0)
    kern.to_file(pipe.f_kernel)


def _damage(pipe: Pipeline) -> None:
    """What reading such a run did until 2026-12-25: a kernel matched to 0.08" stamps read as 0.04", with today's tag."""
    hi, lo = (PSFRegionMap.from_geojson(str(f)) for f in (pipe.f_psf_hi, pipe.f_psf_lo))
    _write_kernel(pipe, hi, lo, 1, "region-map-index, lo-on-detection-grid")


def _files(pipe: Pipeline) -> dict[str, bytes]:
    return {f.name: f.read_bytes() for pat in ("*_psf_*", "*_kernel.*") for f in pipe.out_dir.glob(pat)}


def _point_source_flux(pipe: Pipeline) -> float:
    """Fitted over true flux of a point source, with the kernel the pipeline holds."""
    model = utils.convolve2d(_gauss(FWHM["hi"], 0.04), np.asarray(pipe.prm_kern.psfs[0], float))
    return float((_gauss(FWHM["lo"], 0.04) * model).sum() / (model * model).sum())


@pytest.mark.parametrize("anchor", ["none", "crds"])
def test_reading_a_finished_fit_changes_no_map(old_run, anchor):
    pipe = Pipeline.from_config(old_run)
    pipe.run_config.psf.ee_anchor = anchor
    before = _files(pipe)
    pipe.load_data()

    assert _files(pipe) == before
    assert _provenance(pipe.prm_kern, "kernel_psf_source") == "region-map-index"
    assert _point_source_flux(pipe) == pytest.approx(1.0, abs=0.02)
    assert pipe.kernels[-1] is pipe.prm_kern and pipe.psfs == [pipe.prm_hi, pipe.prm_lo]


@pytest.mark.parametrize("stored", [1.0, 0.04])
def test_old_lo_res_stamps_are_read_at_the_lo_res_scale(old_run, stored):
    """The stored scale can be absent (1.0) or that of the detection grid."""
    pipe = Pipeline.from_config(old_run)
    lo = PSFRegionMap.from_geojson(str(pipe.f_psf_lo))
    lo.pscale = stored
    lo.to_file(pipe.f_psf_lo)
    assert pipe._read_psf_map("lo").pscale == pytest.approx(0.08)
    assert pipe._read_psf_map("hi").pscale == pytest.approx(0.04)


@pytest.mark.parametrize("suffix", [".geojson", ".fits"])
def test_a_missing_map_of_a_finished_fit_is_an_error(old_run, suffix):
    pipe = Pipeline.from_config(old_run)
    pipe.f_kernel.with_suffix(suffix).unlink()
    with pytest.raises(FileNotFoundError, match=f"old_kernel{suffix}.*psfs kernels"):
        pipe.load_data()
    assert not pipe.f_kernel.with_suffix(suffix).exists()


def test_a_kernel_that_does_not_fit_the_stamps_is_an_error(old_run):
    pipe = Pipeline.from_config(old_run)
    _damage(pipe)
    with pytest.raises(ValueError, match="does not fit the PSF maps.*point source gets 0.[34]"):
        pipe.load_data()


@pytest.mark.parametrize("damaged", [False, True])
@pytest.mark.parametrize("step", ["all", "fit"])
def test_a_new_fit_in_an_old_run_directory_gets_a_right_kernel(old_run, step, damaged):
    pipe = Pipeline.from_config(old_run)
    if damaged:
        _damage(pipe)
    if step == "all":
        pipe.build_psfs()
        pipe.build_kernels()
    else:
        pipe._ensure_maps()

    assert pipe.prm_lo.psfs.shape[-1] == 100  # on the 0.04" grid now
    assert _provenance(pipe.prm_lo, "grid") == "detection"
    assert _point_source_flux(pipe) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("kernel", ["old", "window"])
def test_run_after_load_data_checks_the_maps_of_the_old_fit(old_run, monkeypatch, kernel, preload):
    """load_data() reads the maps as they are; run() may not fit with them unchecked."""
    class Stop(Exception):
        """Raised at the first step of run() after the maps."""

    def stop(self, config):
        raise Stop

    monkeypatch.setattr(Pipeline, "_fit_catalog", stop)
    if kernel == "window":  # today's grid, but another matching method than a new fit asks for
        first = Pipeline.from_config(old_run)
        first.build_psfs(overwrite=True)
        first.build_kernels(method="window", overwrite=True)

    pipe = Pipeline.from_config(old_run)
    if preload:
        pipe.load_data()
    with pytest.raises(Stop):
        pipe.run()

    assert _provenance(pipe.prm_kern, "kernel_method") == "wiener"
    assert _provenance(pipe.prm_kern, "kernel_psf_source") == "region-map-index, lo-on-detection-grid"
    assert pipe.kernels[-1] is pipe.prm_kern and pipe.psfs == [pipe.prm_hi, pipe.prm_lo]
    assert _point_source_flux(pipe) == pytest.approx(1.0, abs=0.01)


def test_run_keeps_a_kernel_set_by_hand_after_load_data(old_run, monkeypatch):
    monkeypatch.setattr(Pipeline, "_fit_catalog", lambda self, config: 1 / 0)
    pipe = Pipeline.from_config(old_run).load_data()
    pipe.kernels[-1] = mine = np.ones((3, 3)) / 9
    with pytest.raises(ZeroDivisionError):
        pipe.run()
    assert pipe.kernels[-1] is mine
