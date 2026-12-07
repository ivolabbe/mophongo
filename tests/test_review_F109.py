"""F109: a photometry pass checks its inputs against the config snapshot of the fit.

`Pipeline.rerun_photometry` restores a fit and measures it again, reading the
segmap, the weight map and the catalog anew from the config it was started
with. `run()` leaves the fit's own config as `<out_dir>/<name>.json`
(`save_config`); the pass compares the two before it reads anything. A
different trial patch, template image, fitted mosaic or segmap changes the
fluxes and stops the pass; a different weight map changes only the aperture
errors and is logged as a warning. The new table records what the pass read.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import mophongo.pipeline as pipeline
import mophongo.utils as mutils
from mophongo.fit import FitConfig
from utils import make_simple_data


@pytest.fixture()
def finished_run(tmp_path):
    """A fitted run with its products and its config snapshot on disk."""
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=12, nsrc=12, size=101, ndilate=2, peak_snr=2.0
    )
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    fit_cfg = pipeline.RunConfig(
        name="t", out_dir=str(tmp_path), sci_hi="/data/hi.fits", segmap="/data/seg.fits",
        catalog="/data/cat.fits", sci_lo="/data/lo.fits", wht_lo="/data/lo_wht.fits",
        csv_hi="/data/hi.csv", csv_lo="/data/lo.csv",
    )

    def fresh(run_cfg: pipeline.RunConfig) -> pipeline.Pipeline:
        pipe = pipeline.Pipeline(
            [im.copy() for im in images],
            segmap,
            catalog=catalog,
            weights=[w.copy() for w in wht],
            kernels=[None, kernel],
            psfs=psfs,
            config=FitConfig(fit_astrometry_niter=0),
        )
        pipe.run_config = run_cfg
        pipe.out_dir = tmp_path
        return pipe

    first = fresh(fit_cfg)
    first.run()  # writes the snapshot <out_dir>/t.json
    assert first.f_config.exists()
    fits.writeto(first.f_residual, first.residuals[0], overwrite=True)
    first.table.write(first.f_fit_table, overwrite=True)
    first.write_stamps()
    return first, fresh, fit_cfg


@pytest.mark.parametrize(
    "change",
    [
        {"trial": {"center": [0.0, 0.0], "radius": 0.05}},
        {"sci_hi": "/data/hi_v2.fits"},
        {"sci_lo": "/data/lo_v2.fits"},
        {"segmap": "/data/seg_v2.fits"},
    ],
    ids=["trial", "sci_hi", "sci_lo", "segmap"],
)
def test_pass_with_inputs_other_than_the_fits_raises(finished_run, change):
    first, fresh, fit_cfg = finished_run
    before = Table.read(first.f_fit_table, hdu=1)

    with pytest.raises(ValueError, match=list(change)[0]):
        fresh(replace(fit_cfg, **change)).rerun_photometry()

    # stopped before anything was written: the fit's table is still the current one
    assert not first.f_fit_table.with_name("t_fit_table.v1.fits").exists()
    after = Table.read(first.f_fit_table, hdu=1)
    np.testing.assert_array_equal(np.asarray(after["ap_flux_1"]), np.asarray(before["ap_flux_1"]))


def test_inputs_moved_to_another_directory_pass(finished_run):
    """ozify.py rewrites every input path to <base>/data; the file names decide."""
    first, fresh, fit_cfg = finished_run
    moved = replace(fit_cfg, **{
        key: f"/fred/data/{getattr(fit_cfg, key).rsplit('/', 1)[-1]}"
        for key in ("sci_hi", "sci_lo", "segmap", "wht_lo", "catalog")
    })

    redone = fresh(moved).rerun_photometry()

    np.testing.assert_allclose(
        redone.table["ap_flux_1"], first.table["ap_flux_1"], rtol=2e-5, atol=1e-6, equal_nan=True
    )


def test_pass_with_another_weight_map_warns_and_records_it(finished_run, caplog):
    first, fresh, fit_cfg = finished_run
    other = replace(fit_cfg, wht_lo="/data/lo_rms.fits", wht_lo_kind="rms")

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(other).rerun_photometry()

    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("wht_lo " in m and "lo_wht.fits" in m and "lo_rms.fits" in m for m in warned), warned
    assert any("wht_lo_kind" in m for m in warned), warned
    header = fits.getheader(redone.f_fit_table, 1)
    assert header["PHOTWHT"] == "lo_rms.fits"
    assert header["PHOTWKND"] == "rms"


def test_table_records_the_inputs_of_the_pass(finished_run, caplog):
    first, fresh, fit_cfg = finished_run

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(fit_cfg).rerun_photometry()

    # the same config as the fit: nothing to warn about
    assert not [r for r in caplog.records if "differ" in r.getMessage() or "wht_lo" in r.getMessage()]
    header = fits.getheader(redone.f_fit_table, 1)
    assert header["PHOTWHT"] == "lo_wht.fits"
    assert header["PHOTWKND"] == "ivar"
    assert header["PHOTCAT"] == "cat.fits"
    assert header["PHOTTRIA"] == "none"


def test_pass_without_a_snapshot_warns(finished_run, caplog):
    first, fresh, fit_cfg = finished_run
    first.f_config.unlink()

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        fresh(fit_cfg).rerun_photometry()

    assert any("not checked" in r.getMessage() for r in caplog.records), caplog.text


def test_snapshot_from_before_wht_lo_kind_reads_as_ivar(finished_run, caplog):
    """run3 snapshots predate wht_lo_kind; those maps were read as inverse variance."""
    first, fresh, fit_cfg = finished_run
    lines = first.f_config.read_text().splitlines()
    header = [ln for ln in lines if ln.startswith("#")]
    snap = json.loads("\n".join(ln for ln in lines if not ln.startswith("#")))
    del snap["wht_lo_kind"]
    first.f_config.write_text("\n".join(header) + "\n" + json.dumps(snap, indent=2) + "\n")

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        fresh(replace(fit_cfg, wht_lo_kind="rms")).rerun_photometry()

    warned = [r.getMessage() for r in caplog.records if "wht_lo_kind" in r.getMessage()]
    assert len(warned) == 1 and "'rms'" in warned[0] and "'ivar'" in warned[0], warned
