"""F109: a photometry pass compares its inputs with the config snapshot of the fit.

`Pipeline.rerun_photometry` restores a fit and measures it again, reading the
images, segmap, weight map and catalog anew from the config it was started
with. `run()` leaves the fit's own config as `<out_dir>/<name>.json`
(`save_config`). Every input that differs gives a warning with the number of
sources affected, the effect and the fix, and is named in the header card
`PHOTDIFF`; the pass goes on (AGENTS.md: photometry problems warn).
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


PSF_FILES = {"file_hi": "/data/psf_hi.fits", "file_lo": "/data/psf_lo.fits"}


def warnings_of(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("photometry pass: ")]


@pytest.mark.parametrize(
    "key, change",
    [
        ("trial", {"trial": {"center": [0.0, 0.0], "radius": 0.05}}),
        ("sci_hi", {"sci_hi": "/data/hi_v2.fits"}),
        ("sci_lo", {"sci_lo": "/data/lo_v2.fits"}),
        ("segmap", {"segmap": "/data/seg_v2.fits"}),
        ("catalog", {"catalog": "/data/cat_v2.fits"}),
        ("wht_lo", {"wht_lo": "/data/lo_rms.fits"}),
        ("wht_lo_kind", {"wht_lo_kind": "rms"}),
        ("psf.file_hi, psf.file_lo", {"psf": PSF_FILES}),
    ],
)
def test_pass_with_inputs_other_than_the_fits_warns_and_records_it(finished_run, caplog, key, change):
    first, fresh, fit_cfg = finished_run

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(replace(fit_cfg, **change)).rerun_photometry()

    warned = warnings_of(caplog)
    assert len(warned) == len(key.split(", ")), warned
    for k, message in zip(key.split(", "), warned):
        assert message.startswith(f"photometry pass: {k} is ")
        assert str(first.f_config) in message and "redo the pass" in message  # the fix
    assert fits.getheader(redone.f_fit_table, 1)["PHOTDIFF"] == key
    # the table of the fit is kept
    assert first.f_fit_table.with_name("t_fit_table.v1.fits").exists()


def test_trial_warning_counts_the_sources_without_a_catalog_row(finished_run, caplog):
    first, fresh, fit_cfg = finished_run
    pipe = fresh(replace(fit_cfg, trial={"center": [0.0, 0.0], "radius": 0.05}))
    pipe.catalog = pipe.catalog[3:]  # as load_data cuts it to the patch
    n = len(first.table)

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        pipe.rerun_photometry()

    assert any(f"3 of {n} sources ({300 / n:.1f}%)" in m for m in warnings_of(caplog)), caplog.text


@pytest.mark.parametrize("change", [{"wht_lo": "/data/lo_rms.fits"}, {"wht_lo_kind": "rms"},
                                    {"catalog": "/data/cat_v2.fits"}], ids=lambda c: next(iter(c)))
@pytest.mark.parametrize("ndrop", [0, 3])
def test_weight_map_and_catalog_warnings_count_the_dropped_sources(finished_run, caplog, change, ndrop):
    """load_data drops sources without weight: a map with another footprint costs them est3."""
    first, fresh, fit_cfg = finished_run
    pipe = fresh(replace(fit_cfg, **change))
    pipe.catalog = pipe.catalog[ndrop:]  # as load_data cuts it to the footprint of wht_lo
    n = len(first.table)

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        pipe.rerun_photometry()

    (message,) = warnings_of(caplog)
    said = (f"3 of {n} sources ({300 / n:.1f}%) are not in the catalog of the pass and get no "
            "ap_flux_cat and ap_flux_est3")
    assert (said in message) == bool(ndrop), message
    assert ("not in the catalog of the pass" in message) == bool(ndrop), message


@pytest.mark.parametrize("explicit", [True, False], ids=["snapshot", "snapshot-before-fit_sky"])
def test_pass_with_another_sky_warns(finished_run, caplog, explicit):
    """A snapshot from before the fit_sky key is of a fit that subtracted the background map."""
    first, fresh, fit_cfg = finished_run  # fitted with fit_sky False
    text = first.f_config.read_text()
    assert '"fit_sky": false' in text
    if explicit:
        first.f_config.write_text(text.replace('"fit_sky": false', '"fit_sky": true'))
    else:
        first.f_config.write_text("\n".join(ln for ln in text.splitlines() if '"fit_sky"' not in ln))

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(fit_cfg).rerun_photometry()

    warned = warnings_of(caplog)
    assert len(warned) == int(explicit) and all("fit_sky is False, the fit used True" in m for m in warned), warned
    assert fits.getheader(redone.f_fit_table, 1)["PHOTDIFF"] == ("fit_sky" if explicit else "none")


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


def test_table_records_the_inputs_of_the_pass(finished_run, caplog):
    first, fresh, fit_cfg = finished_run

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(fit_cfg).rerun_photometry()

    assert warnings_of(caplog) == []  # the same config as the fit
    header = fits.getheader(redone.f_fit_table, 1)
    assert header["PHOTWHT"] == "lo_wht.fits"
    assert header["PHOTWKND"] == "ivar"
    assert header["PHOTCAT"] == "cat.fits"
    assert header["PHOTTRIA"] == "none"
    assert header["PHOTDIFF"] == "none"


def test_pass_without_a_snapshot_warns(finished_run, caplog):
    first, fresh, fit_cfg = finished_run
    first.f_config.unlink()

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(fit_cfg).rerun_photometry()

    assert any("not checked" in r.getMessage() for r in caplog.records), caplog.text
    assert fits.getheader(redone.f_fit_table, 1)["PHOTDIFF"] == "not checked"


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
