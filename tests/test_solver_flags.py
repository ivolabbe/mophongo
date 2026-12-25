"""What the fit table says about fluxes that the scene solve could not measure freely."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.scene_fitter import SceneFitter
from mophongo.templates import Templates


def _gauss(size: int, dx: float = 0.0, fwhm: float = 3.0) -> np.ndarray:
    yy, xx = np.indices((size, size)) - size // 2
    g = np.exp(-4 * np.log(2) * ((xx - dx) ** 2 + yy**2) / fwhm**2)
    return (g / g.sum()).astype(np.float32)


def _fit(image: np.ndarray, weight: np.ndarray, positions: list, **cfg) -> Table:
    """Fit Gaussian templates at ``positions`` (ids 1, 2, ...); a last catalog row has no template."""
    ids = list(range(1, len(positions) + 1))
    tmpls = Templates.from_cutout_models(
        [_gauss(11)] * len(ids), positions, ids, original_shape=image.shape, normalize=False
    )
    xy = [*positions, (3.0, 3.0)]
    cat = Table({"id": [*ids, 99], "x": [p[0] for p in xy], "y": [p[1] for p in xy]})
    return pipeline.run(
        [image, image.copy()], np.zeros(image.shape, dtype=np.int32), catalog=cat,
        weights=[np.ones_like(image), weight], kernels=[None, None],
        psf_throughputs=[1.0, 0.95], templates=tmpls,
        config=FitConfig(phot={"aperture_diam": None}, **cfg),
    )[0]


@pytest.mark.parametrize("method, bound", [("floor", -1.5), ("nnls", 0.0), ("clip", 0.0), ("lls", None)])
def test_flag_bound_marks_the_fluxes_held_at_the_bound(method, bound):
    """Source 1 is positive, source 2 lies in a hole of the sky five sigma deep."""
    image = np.zeros((60, 60), dtype=np.float32)
    image[15:26, 15:26] += 100 * _gauss(11)
    image[35:46, 35:46] -= 5 * _gauss(11) / np.sqrt(np.sum(_gauss(11) ** 2))
    t = _fit(image, np.ones_like(image), [(20.0, 20.0), (40.0, 40.0)],
             fit_method=method, fit_astrometry_niter=0)

    held = 0 if bound is None else 1
    assert t["flag_bound_1"].tolist() == [0, held, -1]
    if held:
        np.testing.assert_allclose(t["flux_1"][1] / t["err_pred_1"][1], bound, atol=1e-5)
    np.testing.assert_allclose(t["flux_1"][0], 100, rtol=1e-4)


def test_template_that_lost_its_weight_is_not_a_flux_of_zero():
    """Source 2 has one covered pixel column. The scene shift of 1 px moves its stamp off that column.

    Without weight the ridge alone gave it flux 0 and a finite error, about 1000 times the normal one.
    """
    image = np.zeros((60, 60), dtype=np.float32)
    image[25:36, 15:26] += 1000 * _gauss(11, dx=1.0)
    weight = np.ones_like(image)
    weight[:, 35:] = 0.0                       # the stamp of source 2 starts at x = 34
    t = _fit(image, weight, [(20.0, 30.0), (39.0, 30.0)], scene_minimum_anchors=10)

    np.testing.assert_allclose(t["flux_1"][0], 1000, rtol=0.02)
    assert t["scene_1"][1] == t["scene_1"][0], "fixture: source 2 was fitted, in the scene of source 1"
    assert np.isinf(t["err_pred_1"][1]), "fixture: no weight left"
    for col in ("flux_1", "err_1", "flux_1_total", "err_1_total"):
        assert np.isnan(t[col][1]), f"{col} = {t[col][1]}"


def test_phot_pass_does_not_bring_the_zero_back():
    """The photometry pass rewrites the totals from the stamps, which still hold flux 0."""
    from types import SimpleNamespace

    pipe = object.__new__(pipeline.Pipeline)
    pipe.config, pipe.wcs = FitConfig(), None
    cat = Table({"id": [1, 2]})
    for col in ("flux_1_total", "err_1_total", "err_pred_1_total", "throughput_1"):
        cat[col] = np.nan
    tmpls = [SimpleNamespace(id=1, position_original=(0, 0), flux=9.0, err=1.0, err_pred=1.0),
             SimpleNamespace(id=2, position_original=(0, 0), flux=0.0, err=1000.0, err_pred=np.inf)]

    pipe._refresh_totals(cat, tmpls, SimpleNamespace(get_ee_box=lambda ra, dec: 0.9), 1, 0.9)

    np.testing.assert_allclose(cat["flux_1_total"], [10.0, np.nan])
    np.testing.assert_allclose(cat["err_1_total"], [1 / 0.9, np.nan])


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("method", ["lls", "floor"])
def test_two_identical_templates_without_a_ridge_do_not_stop_the_run(method, joint, caplog):
    M = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    S = np.array([[0.1], [-0.1], [0.2]])
    d = np.array([4.0, 4.0, 3.0])
    blocks = dict(AB=sp.csr_matrix(M.T @ S), BB=sp.csr_matrix(np.eye(1)), bB=S.T @ d) if joint else {}

    with pytest.warns(sp.linalg.MatrixRankWarning):
        sol = SceneFitter.solve(
            sp.csr_matrix(M.T @ M), M.T @ d, config=FitConfig(fit_method=method, reg_flux=0.0), **blocks
        )

    assert np.all(np.isfinite(sol.flux))
    np.testing.assert_allclose(sol.flux[0] + sol.flux[1], 4.0, rtol=0.05)   # the pair shares its light
    assert np.all(np.isnan(sol.err)), "no covariance exists"
    assert "singular" in caplog.text and "no flux errors" in caplog.text


@pytest.mark.parametrize("n", [2, 600])                # dense inverse, sparse factorization
def test_a_non_positive_inverse_diagonal_has_no_error(n, caplog):
    A = sp.lil_matrix(sp.identity(n))
    A[0, 1] = A[1, 0] = 2.0                            # indefinite; it gave errors of 1e-6

    err = SceneFitter._flux_errors(A.tocsr())

    assert np.all(np.isnan(err[:2])) and np.all(err[2:] == 1.0)
    assert "2 of" in caplog.text


@pytest.mark.parametrize("kwargs", [{"gp": {"length_scale": 300}}, {"poly": {"box_size": 5}}])
def test_astrom_kwargs_without_a_poly_order_uses_order_zero(kwargs, caplog):
    given = {k: dict(v) for k, v in kwargs.items()}

    cfg = FitConfig(astrom_kwargs=kwargs)

    assert "no poly order" in caplog.text
    assert kwargs == given, "the caller's dict must not change"
    assert cfg.astrom_kwargs == {**given, "poly": {"order": 0, **given.get("poly", {})}}
    image = np.zeros((60, 60), dtype=np.float32)
    image[15:26, 15:26] += 1000 * _gauss(11)
    t = _fit(image, np.ones_like(image), [(20.0, 20.0)], astrom_kwargs=kwargs)      # KeyError: 'poly'
    np.testing.assert_allclose(t["flux_1"][0], 1000, rtol=1e-3)
