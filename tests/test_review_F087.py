"""F087: a photometry pass whose catalog lacks fitted sources warns and goes on.

A fit run without a catalog aperture has no such column in its table, and
`Pipeline.rerun_photometry` copies it from the catalog by id. That catalog is
the one `load_data` builds from the config of the pass, cut by its trial
patch and footprint, so it can lack sources the fit has. The pass used to stop
there with a bare `KeyError`; it now counts and names the missing sources in a
warning, leaves their catalog-side columns unset and measures the rest
(AGENTS.md: photometry problems warn).
"""

from __future__ import annotations

import logging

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
    """A run fitted without a catalog aperture, and a factory for passes over it."""
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=12, nsrc=12, size=101, ndilate=2, peak_snr=2.0
    )
    catalog["use_aper"] = 6.0 + 0.5 * np.arange(len(catalog))  # one value per source
    catalog["totcor"] = 1.5
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    run_cfg = pipeline.RunConfig(
        name="t", out_dir=str(tmp_path), sci_hi="hi.fits", segmap="seg.fits",
        catalog="cat.fits", sci_lo="lo.fits", wht_lo="wht.fits",
        csv_hi="hi.csv", csv_lo="lo.csv",
    )

    def fresh(cat: Table, **phot) -> pipeline.Pipeline:
        pipe = pipeline.Pipeline(
            [im.copy() for im in images],
            segmap,
            catalog=cat,
            weights=[w.copy() for w in wht],
            kernels=[None, kernel],
            psfs=psfs,
            config=FitConfig(fit_astrometry_niter=0, phot=phot),
        )
        pipe.run_config = run_cfg
        pipe.out_dir = tmp_path
        return pipe

    first = fresh(catalog)
    first.run()
    fits.writeto(first.f_residual, first.residuals[0], overwrite=True)
    first.table.write(first.f_fit_table, overwrite=True)
    first.write_stamps()
    assert "use_aper" not in first.table.colnames
    return first, fresh, catalog


PHOT = dict(aperture_catalog="use_aper", totcor_col="totcor", units="pix")


def test_catalog_without_some_fitted_sources_warns_and_measures_the_rest(finished_run, caplog):
    first, fresh, catalog = finished_run
    fitted = np.asarray(first.table["id"], int)
    gone = fitted[:3]
    whole = fresh(catalog, **PHOT).rerun_photometry().table

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        redone = fresh(catalog[~np.isin(catalog["id"], gone)], **PHOT)
        # the fit's own table again, which has no use_aper column
        first.table.write(first.f_fit_table, overwrite=True)
        redone.rerun_photometry()

    warned = [r.getMessage() for r in caplog.records if "not in the catalog of this pass" in r.getMessage()]
    assert len(warned) == 1
    assert f"3 of {len(fitted)} fitted sources ({300 / len(fitted):.1f}%)" in warned[0]
    assert str([int(i) for i in gone]) in warned[0] and "redo the pass" in warned[0]
    got = redone.table
    lost = np.isin(got["id"], gone)
    for col in ("use_aper", "totcor_cat", "ap_flux_est3_1", "ap_flux_cat_1"):
        assert np.isnan(got[col][lost]).all(), col
        np.testing.assert_array_equal(got[col][~lost], whole[col][~lost], err_msg=col)
    assert np.isfinite(got["ap_flux_1"][lost]).all()  # in the encircled-energy aperture
    np.testing.assert_array_equal(got["aper_1"][lost], got["aper_ee_1"][lost])


def test_a_table_that_has_the_aperture_warns_too(finished_run, caplog):
    first, fresh, catalog = finished_run
    fresh(catalog, **PHOT).rerun_photometry()  # leaves use_aper in the current table

    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        fresh(catalog[2:], **PHOT).rerun_photometry()

    assert any("2 of 12 fitted sources" in r.getMessage() for r in caplog.records), caplog.text


def test_aperture_is_copied_by_id_whatever_the_catalog_order(finished_run):
    first, fresh, catalog = finished_run

    redone = fresh(catalog[::-1], aperture_catalog="use_aper", units="pix").rerun_photometry()

    want = {int(i): float(a) for i, a in zip(catalog["id"], catalog["use_aper"])}
    got = redone.table
    np.testing.assert_array_equal(
        np.asarray(got["use_aper"]), [want[int(i)] for i in got["id"]]
    )
