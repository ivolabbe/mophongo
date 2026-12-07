"""F087: a photometry pass whose catalog lacks a fitted source stops with a clear error.

A fit run without a catalog aperture has no such column in its table, and
`Pipeline.rerun_photometry` copies it from the catalog by id. That catalog is
the one `load_data` builds from the config of the pass, cut by its trial
patch and footprint, so it can lack sources the fit has. The pass used to stop
there with a bare `KeyError`; it now raises a `ValueError` that counts and
names the missing ids, before anything is written.
"""

from __future__ import annotations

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


def test_catalog_without_some_fitted_sources_raises_naming_them(finished_run):
    first, fresh, catalog = finished_run
    fitted = [int(i) for i in first.table["id"]]
    gone = fitted[:3]
    short = catalog[~np.isin(np.asarray(catalog["id"]), gone)]

    with pytest.raises(ValueError, match="not in the catalog") as err:
        fresh(short, aperture_catalog="use_aper", units="pix").rerun_photometry()

    assert f"3 of the {len(fitted)} fitted sources" in str(err.value)
    assert str(gone) in str(err.value)
    # stopped before anything was written: the fit's table is still the current one
    assert not first.f_fit_table.with_name("t_fit_table.v1.fits").exists()


def test_aperture_is_copied_by_id_whatever_the_catalog_order(finished_run):
    first, fresh, catalog = finished_run

    redone = fresh(catalog[::-1], aperture_catalog="use_aper", units="pix").rerun_photometry()

    want = {int(i): float(a) for i, a in zip(catalog["id"], catalog["use_aper"])}
    got = redone.table
    np.testing.assert_array_equal(
        np.asarray(got["use_aper"]), [want[int(i)] for i in got["id"]]
    )
