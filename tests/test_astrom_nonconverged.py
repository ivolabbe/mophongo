"""A scene whose astrometric shift does not converge falls back to zero shift.

The last iterate of a scene that is still moving when ``fit_astrometry_niter``
runs out can be far off (Abell 2744 run4, 2026-12-07: 4 to 14 fit pixels, one
at 41). Such a scene keeps ``flag_astrom`` 1, but its templates go back to
their catalog positions before the closing flux-only solve, and everything
reported for it (``Template.shifted``, the template table, the scene catalog)
reads zero shift.
"""

import os
import sys

# tests/ for the mock helpers; the package itself comes from PYTHONPATH, so the
# same file can be run against another source tree
current = os.path.dirname(__file__)
sys.path.insert(0, current)

import numpy as np
import pytest
from astropy.nddata import block_reduce
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift

import mophongo.pipeline as pipeline
import mophongo.utils as mutils
from mophongo.fit import FitConfig
from mophongo.templates import Template
from utils import make_simple_data


def _wcs(block: int = 1) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [60.0 / block + 0.5] * 2
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-1e-5 * block, 1e-5 * block]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _run(niter: int, block: int = 1) -> pipeline.Pipeline:
    """Mock with the fitted band offset by (1.5, -1.2) px, solved with ``niter`` passes.

    ``block`` is the size of the fitted band's pixels in template pixels.
    """
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=7, nsrc=20, size=121 if block == 1 else 120, ndilate=2, peak_snr=30.0
    )
    images = [images[0], nd_shift(images[1], (-1.2, 1.5), order=3)]
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    if block > 1:
        images[1] = block_reduce(images[1], block, func=np.sum)
        wht = [wht[0], block_reduce(wht[1], block, func=np.mean) / block**2]
    pipe = pipeline.Pipeline(
        [im.copy() for im in images], segmap, catalog=catalog,
        weights=[w.copy() for w in wht], kernels=[None, kernel], psfs=psfs,
        wcs=[_wcs(), _wcs(block)],
    )
    # one pass cannot get a 1.9 px offset under the 0.1 px tolerance
    pipe.run(config=FitConfig(fit_astrometry_niter=niter, fit_astrometry_joint=True,
                              astrom_minimum_snr=5.0))
    return pipe


@pytest.mark.parametrize("block", [1, 2])
def test_unconverged_scene_is_fitted_at_zero_shift(tmp_path, block):
    pipe = _run(niter=1, block=block)
    ref = _run(niter=0, block=block)  # flux-only: templates never move

    slow = [s for s in pipe.scenes if s.astrom_converged is False]
    assert slow, "the mock must leave at least one scene unconverged"
    ref_tmpl = {int(t.id): t for t in ref.all_templates[0]}

    for s in slow:
        # it did fit and walk a shift before falling back
        assert s.shifts is not None and len(s.shifts) > 0
        assert s.astrom_step > 0.1
        for t in s.templates:
            np.testing.assert_array_equal(t.shifted, [0.0, 0.0])
            assert not t.flag & Template.FLAG_SHIFTED
            # the very pixels of the never-shifted templates, and their fluxes
            r = ref_tmpl[int(t.id)]
            np.testing.assert_array_equal(t.data, r.data)
            np.testing.assert_allclose(t.flux, r.flux, rtol=1e-9)
            np.testing.assert_allclose(t.err, r.err, rtol=1e-9)
        np.testing.assert_array_equal(s.mean_shift(), [0.0, 0.0])

    # fit table: every member still flagged
    table = pipe.table
    slow_ids = {int(s.id) for s in slow}
    member = np.isin(np.asarray(table["scene_1"], int), list(slow_ids))
    assert member.any()
    assert np.all(np.asarray(table["flag_astrom_1"])[member] == 1)

    # per-template table and scene catalog report what was applied: nothing
    ttab = pipe._template_fit_table()
    in_slow = np.isin(np.asarray(ttab["id_scene"], int), list(slow_ids))
    assert in_slow.any()
    assert np.all(np.asarray(ttab["dx"])[in_slow] == 0.0)
    assert np.all(np.asarray(ttab["dy"])[in_slow] == 0.0)

    cat = pipe.write_scene_catalog(tmp_path / "scenes.csv")
    rows = np.isin(np.asarray(cat["id"], int), list(slow_ids))
    assert np.all(np.asarray(cat["dx"])[rows] == 0.0)
    assert np.all(np.asarray(cat["dy"])[rows] == 0.0)
    assert np.all(np.asarray(cat["flag_astrom"])[rows] == 1)
    back = Table.read(tmp_path / "scenes.csv", format="ascii.csv")
    assert np.all(np.asarray(back["flag_astrom"])[rows] == 1)


def test_converged_scene_keeps_its_shift():
    """The fallback is for scenes that ran out of passes, not for every scene."""
    pipe = _run(niter=8)
    done = [s for s in pipe.scenes if s.astrom_converged is True]
    assert done, "the mock must let at least one scene converge in 8 passes"
    for s in done:
        assert np.hypot(*s.mean_shift()) > 1.0  # it recovered most of the 1.9 px
