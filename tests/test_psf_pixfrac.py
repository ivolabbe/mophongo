"""The model PSF is drizzled with the pixfrac and kernel of the mosaic, and neither is assumed.

The A2744 MIRI mosaics carry no PIXFRAC and no KERNEL card. Their model PSFs were drizzled with a silent
default of 0.75, while the delivered mosaics say 1.0: point sources 2.3% (F560W) to 0.1% (F2550W) low.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from astropy.io import fits
from shapely.geometry import Polygon

from mophongo.pipeline import Pipeline, _provenance
from mophongo.psf import DrizzlePSF
from mophongo.saturate import repair_saturated_holes
from test_psf import _FakeEffectivePSF, _make_test_wcs


class _NarrowEPSF(_FakeEffectivePSF):
    """A Gaussian ePSF of 0.2" FWHM on 0.11" pixels, about F560W."""

    def eval_ePSF(self, psf_xy, dx, dy, extended_data=None):
        return np.exp(-0.5 * (dx**2 + dy**2) / 0.77**2).astype(np.float32) / (2 * np.pi * 0.77**2)


def _variance(stamp: np.ndarray) -> float:
    """Second moment along x [pixel^2]: a wider drop makes a wider PSF."""
    x = np.arange(stamp.shape[1]) - (stamp.shape[1] - 1) / 2
    prof = stamp.sum(axis=0)
    return float((prof * x**2).sum() / prof.sum())


def _write_mosaics(root, **cards) -> dict:
    """hi.fits (40 mas, 0.75) and lo.fits (80 mas, with ``cards``) under nine dithered 0.11" exposures.

    With one exposure every output pixel is a mean over the same few input pixels, whatever the pixfrac.
    """
    for name, size, pscale, extra in (("hi", 128, 0.04, {"KERNEL": "square", "PIXFRAC": 0.75}),
                                      ("lo", 64, 0.08, cards)):
        hdr = _make_test_wcs(size=size, pscale=pscale).to_header()
        hdr.update(extra)
        fits.writeto(root / f"{name}.fits", np.zeros((size, size), np.float32), hdr, overwrite=True)
    wcs = {}
    for i in range(9):
        flt = _make_test_wcs(size=48, pscale=0.11)
        flt.wcs.crpix += np.array([i % 3, i // 3]) / 3
        flt.expweight = 1.0
        wcs[(f"synthetic{i}_flt.fits", 1)] = flt
    return (list(wcs), wcs, {k: Polygon(w.calc_footprint()) for k, w in wcs.items()},
            {k: fits.Header() for k in wcs})


def _dpsf(root, info, **kw) -> DrizzlePSF:
    return DrizzlePSF(driz_image=str(root / "lo.fits"), info=info, epsf_obj=_NarrowEPSF(),
                      grid_image=str(root / "hi.fits"), **kw)


def _stamp(dpsf: DrizzlePSF) -> np.ndarray:
    ra, dec = (float(v) for v in dpsf.driz_wcs.pixel_to_world_values(63.5, 63.5))
    return dpsf.get_psf_radec([(ra, dec)], filter="TEST", size=24)[0]


@pytest.mark.parametrize("cards, missing", [({}, "KERNEL"), ({"PIXFRAC": 1.0}, "KERNEL"),
                                            ({"KERNEL": "square"}, "PIXFRAC")])
def test_mosaic_without_drizzle_cards_raises(tmp_path, cards, missing):
    """Neither the header nor the caller names a value: stop, and say which setting to use."""
    dpsf = _dpsf(tmp_path, _write_mosaics(tmp_path, **cards))
    with pytest.raises(ValueError, match=rf"no {missing} card.*psf\.pixfrac_lo"):
        _stamp(dpsf)
    # the repair logs and skips a star whose PSF fails, so it must stop before its loop
    sci = np.ones((128, 128), np.float32)
    with pytest.raises(ValueError, match=f"no {missing} card"):
        repair_saturated_holes(sci, sci, wcs=dpsf.driz_wcs, dpsf=dpsf)


def test_given_pixfrac_equals_the_card_and_goes_before_it(tmp_path, caplog):
    info = _write_mosaics(tmp_path, KERNEL="square", PIXFRAC=1.0)
    from_card = _stamp(_dpsf(tmp_path, info))
    with caplog.at_level(logging.WARNING, logger="psfquilt.psf"):
        narrow = _stamp(_dpsf(tmp_path, info, pixfrac=0.75))
    assert "PIXFRAC=0.75 as configured; the mosaic header says 1.0" in caplog.text

    info = _write_mosaics(tmp_path)
    np.testing.assert_array_equal(_stamp(_dpsf(tmp_path, info, kernel="square", pixfrac=1.0)), from_card)
    np.testing.assert_array_equal(_stamp(_dpsf(tmp_path, info, kernel="square", pixfrac=0.75)), narrow)
    assert _variance(narrow) < 0.97 * _variance(from_card)


def _run(root, info, monkeypatch, **psf) -> Pipeline:
    """PSF and kernel maps of a config-driven run, on the synthetic exposure and ePSF."""
    monkeypatch.setattr(DrizzlePSF, "read_wcs_csv", staticmethod(lambda *a, **k: info))
    monkeypatch.setattr(Pipeline, "_load_epsf",
                        lambda self, dpsf, *a, **k: setattr(dpsf, "epsf_obj", _NarrowEPSF()))
    cfg = {"name": "r", "out_dir": str(root / "out"), "sci_hi": str(root / "hi.fits"),
           "sci_lo": str(root / "lo.fits"), "segmap": "s.fits", "catalog": "c.fits", "wht_lo": "w.fits",
           "csv_hi": "hi.csv", "csv_lo": "lo.csv",
           "psf": {"size": 1.6, "blur_fwhm": None, "ee_anchor": "none", "pattern_hi": "TEST",
                   "pattern_lo": "TEST", **psf}}
    (root / "run.json").write_text(json.dumps(cfg))
    pipe = Pipeline.from_config(root / "run.json")
    pipe.build_psfs()
    pipe.build_kernels(method="window")
    return pipe


def test_run_config_sets_records_and_checks_the_pixfrac(tmp_path, monkeypatch, caplog):
    """A cached PSF map made with another pixfrac is rebuilt, and so is the kernel matched to it."""
    info = _write_mosaics(tmp_path)
    with pytest.raises(ValueError, match=r"lo\.fits: no KERNEL card.*psf\.pixfrac_lo"):
        _run(tmp_path, info, monkeypatch)

    given = {"driz_kernel_lo": "square"}
    first = _run(tmp_path, info, monkeypatch, pixfrac_lo=0.75, **given)
    assert [_provenance(first.prm_lo, k) for k in ("pixfrac", "driz_kernel")] == [0.75, "square"]
    assert _provenance(first.prm_hi, "pixfrac") == 0.75          # the card of hi.fits

    with caplog.at_level(logging.INFO, logger="mophongo"):
        again = _run(tmp_path, info, monkeypatch, pixfrac_lo=0.75, **given)
    assert "loaded cached PSF maps" in caplog.text and "loaded cached kernel map" in caplog.text
    np.testing.assert_allclose(again.prm_lo.psfs, first.prm_lo.psfs, rtol=1e-6)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="mophongo"), caplog.at_level(logging.INFO, logger="psfquilt"):
        wide = _run(tmp_path, info, monkeypatch, pixfrac_lo=1.0, **given)
    assert "disagree on 'pixfrac'; rebuilding" in caplog.text
    assert "kernel=square, pixfrac=1" in caplog.text
    assert "loaded cached kernel map" not in caplog.text
    assert _variance(first.prm_lo.psfs[0]) < 0.97 * _variance(wide.prm_lo.psfs[0])
    assert not np.allclose(wide.prm_kern.psfs, first.prm_kern.psfs, atol=1e-6)
