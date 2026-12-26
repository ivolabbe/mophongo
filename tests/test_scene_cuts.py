"""The fluxes do not depend on where scenes end.

A crowded field of point sources with known fluxes is one scene. The limits on scene size and
width cut it through blends. Scenes serve the astrometry; the fluxes are solved for the field.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.psf import PSF
from mophongo.scene import generate_scenes
from mophongo.scene_fitter import SceneFitter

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
def joint():
    """The field as one scene: nothing is cut."""
    return _run(_field(), scene_max_size=None)[0]


def _offset(table, joint):
    return np.abs(np.asarray((table["flux_1"] - joint["flux_1"]) / joint["err_1"]))


@pytest.mark.parametrize("limit", [{"scene_max_size": 40}, {"scene_max_size": 12}, {"scene_max_merge_radius": 45.0}])
def test_fluxes_do_not_depend_on_the_scene_limits(joint, limit):
    table = _run(_field(), **limit)[0]
    assert len(np.unique(table["scene_1"])) > 1 and len(np.unique(joint["scene_1"])) == 1
    assert _offset(table, joint).max() < 1e-3
    np.testing.assert_allclose(table["err_1"], joint["err_1"], rtol=1e-3)


def test_the_fluxes_of_a_crowded_field_are_right(joint):
    pull = (np.asarray(joint["flux_1"]) - _field()[4]) / np.asarray(joint["err_1"])
    assert np.std(pull) < 1.3


def test_the_neighbors_of_a_saturated_star_do_not_keep_its_light(joint, monkeypatch):
    """A saturated star has a scene of its own; its neighbors lie in others."""
    star = int(np.argmax(_field()[4]))

    def with_star(templates, *args, **kwargs):
        templates[star].is_saturated = True
        return generate_scenes(templates, *args, **kwargs)

    monkeypatch.setattr(pipeline, "generate_scenes", with_star)
    table = _run(_field(), scene_max_size=None)[0]
    assert np.sum(table["scene_1"] == table["scene_1"][star]) == 1
    assert _offset(table, joint).max() < 1e-3


def test_a_source_at_a_cut_is_no_anchor():
    """Isolated in its own scene, blended in the field: such a source must not set the shift."""
    _, pipe = _run(_field(offset=0.3), scene_max_size=40, fit_astrometry_niter=2)
    scenes = pipe.all_scenes[0]
    assert any(np.any(~s.isolated_in_field) for s in scenes)
    assert not any(np.any(s.is_bright & ~s.isolated_in_field) for s in scenes)


@pytest.mark.parametrize("method", ["floor", "nnls", "clip", "lls"])
def test_field_solve_is_the_scene_solve(method):
    """The same solution as the dense solver of a scene, with the same sources at the bound."""
    rng = np.random.default_rng(2)
    n = 300
    x = np.sort(rng.uniform(0, 500, n))  # sources on a line, 1.7 apart on average, width 1
    A = np.exp(-((x[:, None] - x) ** 2) / 4) * np.outer(*2 * [rng.uniform(1, 30, n)])
    b = A @ np.where(rng.random(n) < 0.3, rng.exponential(20, n), 0.0) + np.linalg.cholesky(A + 1e-8 * np.eye(n)) @ rng.normal(size=n)
    A, config = sp.csr_matrix(np.where(np.abs(A) > 1e-9, A, 0)), FitConfig(fit_method=method, reg_flux=1.0)
    scene, field = SceneFitter.solve(A, b, config=config), SceneFitter.solve_field(A, b, config)
    size = np.sqrt(A.diagonal())
    np.testing.assert_allclose(field.flux * size, scene.flux * size, atol=1e-2)
    np.testing.assert_allclose(field.err, scene.err, rtol=0.02)
    np.testing.assert_array_equal(field.at_bound, scene.info.get("at_bound", np.zeros(n, bool)))
    assert (field.at_bound.sum() > 20) == (method != "lls")
