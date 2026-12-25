"""Review finding F062: a cached kernel map must not outlive its PSF maps.

The tests drive the real ``Pipeline.build_psfs`` and ``Pipeline.build_kernels``;
only the DrizzlePSF pair is replaced by a stub that returns Gaussian stamps, so
the lo-res PSF width follows ``psf.blur_fwhm`` and the stamp size ``psf.size``
as on real data.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve
from shapely.geometry import box

from mophongo.pipeline import Pipeline, RunConfig, _provenance

PSCALE = 0.04  # arcsec per pixel, both bands (pixel_ratio 1 keeps it small)


def _gauss(n: int, fwhm_pix: float) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    g = np.exp(-0.5 * (x * x + y * y) / (fwhm_pix / 2.3548) ** 2)
    return (g / g.sum()).astype(np.float32)


class _StubDpsf:
    """The few DrizzlePSF attributes build_psfs reads, with Gaussian stamps."""

    def __init__(self, fwhm_arcsec: float) -> None:
        self.driz_pscale = PSCALE
        self.fwhm = fwhm_arcsec
        self.footprint = {"exp1": box(0.0, 0.0, 0.01, 0.01)}
        self.driz_footprint = box(0.0, 0.0, 0.01, 0.01)

    def drizzle_params(self) -> tuple[str, float]:
        return "square", 0.75

    def get_psf_radec(self, positions, size=None, **kw) -> np.ndarray:
        n = int(round(size / self.driz_pscale)) | 1
        return np.asarray([_gauss(n, self.fwhm / self.driz_pscale) for _ in positions])


def _pipe(out: Path, blur: float = 0.2, size: float = 2.0) -> Pipeline:
    """A config-driven Pipeline on ``out`` with the stub DrizzlePSF pair."""
    out.mkdir(parents=True, exist_ok=True)
    obj = Pipeline.__new__(Pipeline)
    obj.run_config = RunConfig(
        name="demo", out_dir=str(out), sci_hi="a.fits", segmap="s.fits",
        catalog="c.fits", sci_lo="lo.fits", wht_lo="w.fits",
        csv_hi="h.csv", csv_lo="l.csv",
        psf={"size": size, "blur_fwhm": blur, "ee_anchor": "none"},
    )
    obj.out_dir = out
    obj.dpsf_hi = _StubDpsf(0.145)
    obj.dpsf_lo = _StubDpsf(0.27)
    obj._epsf_loaded = True
    obj.prm_hi = obj.prm_lo = obj.prm_kern = None
    return obj


def _fwhm(psf: np.ndarray) -> float:
    n = psf.shape[0]
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    p = np.clip(psf, 0, None)
    p = p / p.sum()
    return 2.3548 * float(np.sqrt(0.5 * np.sum(p * (x * x + y * y))))


def _model_fwhm(pipe: Pipeline) -> float:
    """FWHM of the hi-res PSF convolved with the kernel the fit would use."""
    hi = np.asarray(pipe.prm_hi.psfs[0], float)
    kern = np.asarray(pipe.prm_kern.psfs[0], float)
    return _fwhm(fftconvolve(hi, kern, mode="same"))


def _build(pipe: Pipeline) -> Pipeline:
    pipe.build_psfs()
    pipe.build_kernels(method="window")
    return pipe


def test_kernel_is_rebuilt_when_the_psf_maps_are_rebuilt(tmp_path, caplog):
    """A blur change rebuilds the PSF maps; the kernel must follow them."""
    first = _build(_pipe(tmp_path, blur=0.2))
    k1 = np.array(first.prm_kern.psfs[0])

    with caplog.at_level(logging.INFO, logger="mophongo.pipeline"):
        second = _build(_pipe(tmp_path, blur=0.6))

    lo = _fwhm(np.asarray(second.prm_lo.psfs[0]))
    assert not np.allclose(k1, np.asarray(second.prm_kern.psfs[0]), atol=1e-7), (
        "the kernel matched to the blur 0.2 pair was reused for blur 0.6"
    )
    assert abs(_model_fwhm(second) - lo) / lo < 0.05
    assert "disagree on 'blur_fwhm'; rebuilding" in caplog.text
    assert "loaded cached kernel map" not in caplog.text


def test_seeded_kernel_with_another_psf_size_is_rebuilt(tmp_path, caplog):
    """A kernel map copied in from a run at another psf.size is not reused.

    The PSF maps in the directory agree with the config, so build_psfs keeps
    them; only the psf_size stamp of the kernel map tells the two apart.
    """
    other = _build(_pipe(tmp_path / "other", size=2.0))
    here = _build(_pipe(tmp_path / "here", size=3.0))
    for suffix in (".geojson", ".fits"):
        shutil.copy(other.f_kernel.with_suffix(suffix), here.f_kernel.with_suffix(suffix))

    with caplog.at_level(logging.INFO, logger="mophongo.pipeline"):
        rerun = _build(_pipe(tmp_path / "here", size=3.0))
    assert "loaded cached PSF maps" in caplog.text
    assert "is being rebuilt" in caplog.text
    assert float(_provenance(rerun.prm_kern, "psf_size")) == 3.0
    lo = _fwhm(np.asarray(rerun.prm_lo.psfs[0]))
    assert abs(_model_fwhm(rerun) - lo) / lo < 0.05


def test_seeded_kernel_link_is_dropped_and_its_target_kept(tmp_path):
    """seed_cache.sh links the maps; a rebuild must not reuse or overwrite the kernel."""
    src = _build(_pipe(tmp_path / "src", blur=0.2))
    target = {s: src.f_kernel.with_suffix(s).read_bytes() for s in (".geojson", ".fits")}
    dst = _pipe(tmp_path / "dst", blur=0.6)
    for f in (src.f_psf_hi, src.f_psf_lo, src.f_kernel):
        for suffix in (".geojson", ".fits"):
            link = dst.out_dir / f.with_suffix(suffix).name
            link.symlink_to(f.with_suffix(suffix))

    _build(dst)
    assert not dst.f_kernel.is_symlink()
    lo = _fwhm(np.asarray(dst.prm_lo.psfs[0]))
    assert abs(_model_fwhm(dst) - lo) / lo < 0.05
    for s, data in target.items():
        assert src.f_kernel.with_suffix(s).read_bytes() == data


def test_matching_caches_are_reused_unchanged(tmp_path, caplog, monkeypatch):
    """Guard: a rerun with the same settings rebuilds nothing."""
    import mophongo.utils as utils

    first = _build(_pipe(tmp_path))
    before = {s: first.f_kernel.with_suffix(s).read_bytes() for s in (".geojson", ".fits")}

    def _no_kernel(*a, **kw):
        raise AssertionError("matching_kernel called on a run whose caches agree")

    monkeypatch.setattr(utils, "matching_kernel", _no_kernel)
    with caplog.at_level(logging.INFO, logger="mophongo.pipeline"):
        second = _build(_pipe(tmp_path))
    assert "loaded cached PSF maps" in caplog.text
    assert "loaded cached kernel map" in caplog.text
    # stored float32, so compare with the precision of the file
    np.testing.assert_allclose(second.prm_kern.psfs, first.prm_kern.psfs, rtol=1e-6)
    for s, data in before.items():
        assert first.f_kernel.with_suffix(s).read_bytes() == data
