"""Regression tests for the pipeline's diagnostic helpers and the lo-band filter name.

From the pre-release review of 2026-12-06 (findings F082, F134, F141, F142).
Small synthetic fields, no network; every file goes to ``tmp_path``.
"""

from __future__ import annotations

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.table import Table  # noqa: E402

current = os.path.dirname(__file__)
sys.path.insert(0, current)

import mophongo.pipeline as pipeline  # noqa: E402
import mophongo.utils as mutils  # noqa: E402
from mophongo.fit import FitConfig  # noqa: E402
from utils import make_simple_data  # noqa: E402


def _config_pipe(tmp_path, **fit) -> pipeline.Pipeline:
    """A config-driven Pipeline on a 101 x 101 synthetic field (12 sources)."""
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=12, nsrc=12, size=101, ndilate=2, peak_snr=2.0
    )
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    pipe = pipeline.Pipeline(
        [im.copy() for im in images], segmap, catalog=catalog,
        weights=[w.copy() for w in wht], kernels=[None, kernel], psfs=psfs,
        config=FitConfig(fit_astrometry_niter=0, **fit),
    )
    pipe.run_config = pipeline.RunConfig(
        name="t", out_dir=str(tmp_path), sci_hi="hi.fits", segmap="seg.fits",
        catalog="cat.fits", sci_lo="lo.fits", wht_lo="wht.fits",
        csv_hi="hi.csv", csv_lo="lo.csv",
    )
    pipe.out_dir = tmp_path
    return pipe


# --------------------------------------------------------------------------
# F134: refit_scene restores the pipeline's templates and native pixel scale,
# and SceneRefit.leakage measures the coupling to outside sources
# --------------------------------------------------------------------------
def test_refit_scene_restores_templates_and_reports_leakage(tmp_path):
    """F134: after refit_scene the run's templates are back and leakage is finite."""
    # small scenes, so some scene has a neighbour outside it
    split = dict(extend_mode="none", scene_minimum_anchors=0, scene_coupling_thresh=1e-2)
    first = _config_pipe(tmp_path, **split)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first.run()
    stem = tmp_path / "t"
    fits.writeto(f"{stem}_residual.fits", first.residuals[0], overwrite=True)
    first.table.write(f"{stem}_fit_table.fits", overwrite=True)
    first._template_fit_table().write(f"{stem}_templates.fits", overwrite=True)
    first.write_stamps()

    pipe = _config_pipe(tmp_path, **split)
    pipe.load_fit()
    templates_before = list(pipe.templates)
    pscales_before = dict(getattr(pipe, "native_pscales", {}))

    # a scene with a recorded neighbour whose box overlaps it
    table = pipe.template_table
    by_id = {int(t.id): t for t in templates_before}
    scene_id = None
    for sid in np.unique(np.asarray(table["id_scene"], int)):
        ids = {int(i) for i in table["id"][table["id_scene"] == sid]}
        members = [by_id[i] for i in ids if i in by_id]
        if not members:
            continue
        y0 = min(t.bbox[0] for t in members)
        y1 = max(t.bbox[1] for t in members)
        x0 = min(t.bbox[2] for t in members)
        x1 = max(t.bbox[3] for t in members)
        if any(int(t.id) not in ids and not (t.bbox[1] <= y0 or y1 <= t.bbox[0]
                                             or t.bbox[3] <= x0 or x1 <= t.bbox[2])
               for t in templates_before):
            scene_id = int(sid)
            break
    assert scene_id is not None, "the synthetic field has no overlapping scenes"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = pipe.refit_scene(scene_id)

    assert len(pipe.templates) == len(templates_before)
    assert [id(t) for t in pipe.templates] == [id(t) for t in templates_before]
    assert dict(getattr(pipe, "native_pscales", {})) == pscales_before
    assert np.isfinite(res.leakage)


# --------------------------------------------------------------------------
# F141: diagnose_sources works in the session of a config-driven run
# --------------------------------------------------------------------------
def test_diagnose_sources_after_config_run_with_released_weight(tmp_path):
    """F141: with the detection weight released, the run's templates are shown."""
    pipe = _config_pipe(tmp_path)  # default extend_mode: psf_wings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.run()
    assert pipe._det_weight_released
    source_id = int(pipe.table["id"][0])
    fig, axes = pipe.diagnose_sources([source_id])
    assert axes.shape == (1, 8)
    plt.close(fig)


# --------------------------------------------------------------------------
# F142: diagnose_bright_sources picks the brightest fitted sources
# --------------------------------------------------------------------------
def test_diagnose_bright_sources_skips_unfitted_rows(monkeypatch):
    """F142: rows with a NaN flux are not taken as the brightest."""
    pipe = pipeline.Pipeline.__new__(pipeline.Pipeline)
    pipe.table = Table({
        "id": [1, 2, 3, 4, 5, 6],
        "flux_1": [5.0, np.nan, 10.0, np.nan, 1.0, 7.0],
    })
    picked: list[list[int]] = []
    monkeypatch.setattr(pipe, "diagnose_sources",
                        lambda ids, **_kwargs: picked.append(list(ids)))
    pipe.diagnose_bright_sources(n=3)
    assert picked == [[3, 6, 1]]


# --------------------------------------------------------------------------
# F082: the FILTER card of sci_lo is read
# --------------------------------------------------------------------------
def test_filter_lo_reads_the_mosaic_header(tmp_path):
    """F082: an empty filter_lo falls back to the FILTER card, and the blur follows."""
    from mophongo.mock_mosaic import DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC

    sci_lo = tmp_path / "lo.fits"
    header = fits.Header()
    header["FILTER"] = "F770W"
    fits.writeto(sci_lo, np.zeros((4, 4), dtype=np.float32), header)
    pipe = pipeline.Pipeline.__new__(pipeline.Pipeline)
    pipe.run_config = pipeline.RunConfig(
        name="t", out_dir=str(tmp_path), sci_hi="hi.fits", segmap="seg.fits",
        catalog="cat.fits", sci_lo=str(sci_lo), wht_lo="wht.fits",
        csv_hi="hi.csv", csv_lo="lo.csv", filter_lo="",
    )
    assert pipe._filter_lo() == "f770w"
    assert pipe._blur_fwhm() == DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC["f770w"]
