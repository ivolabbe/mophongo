"""Scenes cut through blends (FitConfig.scene_max_size): the mark and the cure.

A crowded field of point sources with known fluxes is one scene. With a cap on the scene
size it is cut into several, each solved on an image that still holds the others.
"""

import numpy as np
import pytest
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.psf import PSF
from mophongo.scene import generate_scenes

FWHM, FWHM_HI, NOISE = 6.0, 2.0, 0.11  # px; flux error of an isolated source: 1


def _field(offset=0.0, side=10, spacing=1.3, seed=3):
    """Detection image, low-resolution image (moved by ``offset`` px), segmap, catalog, true fluxes."""
    rng = np.random.default_rng(seed)
    pitch = spacing * FWHM
    g = 20 + pitch * np.arange(side)
    x, y = (v.ravel() + rng.uniform(-0.2, 0.2, side**2) * pitch for v in np.meshgrid(g, g))
    flux = 10 ** rng.uniform(1.0, 2.7, x.size)
    n = int(40 + pitch * (side - 1))
    yy, xx = np.mgrid[:n, :n]
    hi, lo, seg = np.zeros((n, n)), rng.normal(0, NOISE, (n, n)), np.zeros((n, n), np.int32)
    for i, (px, py, f) in enumerate(zip(x, y, flux), start=1):
        for img, fwhm, d in ((hi, FWHM_HI, 0.0), (lo, FWHM, offset)):
            s2 = (fwhm / 2.3548) ** 2
            img += f * np.exp(-((xx - px - d) ** 2 + (yy - py - d) ** 2) / 2 / s2) / (2 * np.pi * s2)
        seg[((xx - px) ** 2 + (yy - py) ** 2 < 6.3) & (seg == 0)] = i
    return hi, lo, seg, Table({"id": np.arange(1, x.size + 1), "x": x, "y": y}), flux


def _run(field, **fit):
    hi, lo, seg, cat, _ = field
    kernel = PSF.gaussian(31, fwhm=float(np.sqrt(FWHM**2 - FWHM_HI**2))).array
    fit = {"fit_astrometry_niter": 0, "scene_max_merge_radius": np.inf, **fit}
    table, _, pipe = pipeline.run(
        [hi, lo.copy()], seg, catalog=cat,
        weights=[np.ones(hi.shape), np.full(hi.shape, NOISE**-2, np.float32)],
        kernels=[None, kernel / kernel.sum()],
        psfs=[PSF.gaussian(31, fwhm=f).array for f in (FWHM_HI, FWHM)],
        config=FitConfig(**fit),
    )
    return table, pipe


@pytest.fixture(scope="module")
def runs():
    field = _field()
    return field[4], {
        "cut": _run(field, scene_max_size=40)[0],
        "overlap": _run(field, scene_max_size=40, scene_cut_overlap=True)[0],
        "joint": _run(field, scene_max_size=None)[0],
    }


def test_scene_leak_marks_the_sources_at_a_cut(runs):
    """The column is the flux offset that the cut causes; without a cut it is zero."""
    _, t = runs
    assert len(np.unique(t["cut"]["scene_1"])) > 1 and len(np.unique(t["joint"]["scene_1"])) == 1
    offset = np.asarray((t["cut"]["flux_1"] - t["joint"]["flux_1"]) / t["joint"]["err_1"])
    leak = np.asarray(t["cut"]["scene_leak_1"])
    assert np.abs(offset).max() > 3  # the cut matters here
    assert np.mean(np.abs(leak[np.abs(offset) > 0.5]) > 0.3) > 0.95  # affected sources are marked
    assert np.all(np.abs(offset[np.abs(leak) < 0.05]) < 0.3)  # and the others are not affected
    assert np.corrcoef(offset, leak)[0, 1] > 0.9
    assert np.all(t["joint"]["scene_leak_1"] == 0)


@pytest.mark.parametrize("limit", [{"scene_max_size": 40}, {"scene_max_merge_radius": 45.0}])
def test_scene_cut_overlap_gives_the_joint_fit(runs, limit):
    """With the option the cut field has the fluxes and errors of the fit without a cut."""
    truth, t = runs
    joint, today, cured = t["joint"], _run(_field(), **limit)[0], _run(_field(), scene_cut_overlap=True, **limit)[0]
    assert len(np.unique(cured["scene_1"])) > 1
    for table, small in ((today, False), (cured, True)):
        offset = np.abs(np.asarray((table["flux_1"] - joint["flux_1"]) / joint["err_1"]))
        assert (offset.max() < 0.2) == small
    np.testing.assert_allclose(cured["err_1"], joint["err_1"], rtol=0.05)
    assert np.std((cured["flux_1"] - truth) / cured["err_1"]) < 1.3


def test_overlap_changes_nothing_without_a_cut(runs):
    """No scene next to another: the option is not used."""
    _, t = runs
    again = _run(_field(), scene_max_size=None, scene_cut_overlap=True)[0]
    for c in ("flux_1", "err_1", "scene_leak_1"):
        np.testing.assert_array_equal(again[c], t["joint"][c])


def test_a_source_at_a_cut_is_no_anchor_with_overlap():
    """Isolated in its own scene, blended in the field: such a source must not set the shift."""
    field = _field(offset=0.3)
    for overlap in (False, True):
        _, pipe = _run(field, scene_max_size=40, fit_astrometry_niter=2, scene_cut_overlap=overlap)
        blended = [
            bool(np.any(s.is_bright & ~s.isolated_in_field)) for s in pipe.all_scenes[0]
        ]
        # is_bright of the closing solve: the anchors as the shift fit chose them
        assert any(blended) != overlap


def test_the_neighbors_of_a_saturated_star_lose_its_light():
    """A saturated star is held in its own scene, which is a cut like the others."""
    from mophongo.scene import measure_scene_leaks, solve_cut_scenes

    hi, lo, _, cat, flux = field = _field()
    _, pipe = _run(field, scene_max_size=None)
    ts = pipe.all_templates[0]
    star = int(np.argmax(flux))
    ts[star].is_saturated = True
    w = np.full(lo.shape, NOISE**-2, np.float32)
    cfg = FitConfig(fit_astrometry_niter=0)
    scenes, _ = generate_scenes(ts, lo, w, coupling_thresh=1e-3, max_size=None)
    for s in scenes:
        s.set_band(lo, w, config=cfg)
        s.solve()
    leak = np.abs(measure_scene_leaks(scenes, ts))
    before = np.array([t.flux for t in ts])
    assert solve_cut_scenes(scenes, ts, lo, w, cfg) == 2
    after = np.array([t.flux for t in ts])
    err = np.array([t.err for t in ts])
    near = np.argmax(np.where(np.arange(len(ts)) == star, 0, leak))
    assert abs(before[near] - flux[near]) / err[near] > 5
    assert abs(after[near] - flux[near]) / err[near] < 4
    for s in scenes:
        np.testing.assert_array_equal(s.solution.flux, [t.flux for t in s.templates])
