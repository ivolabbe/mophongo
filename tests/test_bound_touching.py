"""Flux bound of sources with touching segments in the field solve."""

import numpy as np
import pytest
import scipy.sparse as sp

from mophongo.fit import FitConfig
from mophongo.scene_fitter import SceneFitter, touching_labels


def test_touching_labels() -> None:
    seg = np.zeros((8, 8), int)
    seg[1:3, 1:3], seg[3:5, 3:5], seg[6, 0] = 1, 2, 3  # 1 and 2 touch at a corner, 3 is alone
    assert touching_labels(seg).tolist() == [1, 2]


@pytest.mark.parametrize("truth", [(10.0, 10.0), (30.0, -10.0)])
def test_touching_pair_stays_positive_and_error_follows(truth: tuple[float, float]) -> None:
    # two sources at nearly one place (sum 20 +- 1, difference unknown) and one alone at -1 sigma
    rho = 0.99
    A = sp.csr_matrix(np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1.0]]))
    mean = np.array([*truth, -1.0])
    b = A @ mean
    free = SceneFitter.solve_field(A, b, FitConfig())
    cut = SceneFitter.solve_field(A, b, FitConfig(floor_sigma_touching=0.0), np.array([True, True, False]))
    assert np.all(cut.flux[:2] >= 0) and np.isclose(cut.flux[2], -1.0)
    assert 0.6 < cut.err[2] < free.err[2]  # its own -1.5 bound cuts the low side
    assert np.isclose(free.err[0], 1 / np.sqrt(1 - rho**2), rtol=1e-3)
    assert abs(cut.flux[:2].sum() - 20) < 1
    # reference: draws from the unbounded Gaussian, those with both fluxes positive
    x = np.random.default_rng(1).multivariate_normal(mean[:2], np.linalg.inv(A.toarray()[:2, :2]), 4_000_000)
    x = x[(x > 0).all(axis=1)]
    low, high = np.percentile(x, [16, 84], axis=0)
    assert np.allclose(cut.err[:2], (high - low) / 2, rtol=0.2)  # sampling noise 7%


def test_draws_take_the_real_noise() -> None:
    """Weights 10 times too pessimistic in sigma: the error under the bound is that of the real noise, in the units of A."""
    rho, s = 0.99, 0.1
    A = sp.csr_matrix(np.array([[1, rho], [rho, 1.0]]))
    mean = np.array([3.0, -1.0])
    cut = SceneFitter.solve_field(A, A @ mean, FitConfig(floor_sigma_touching=0.0), np.array([True, True]), s)
    x = np.random.default_rng(1).multivariate_normal(mean, s**2 * np.linalg.inv(A.toarray()), 4_000_000)
    x = x[(x > 0).all(axis=1)]
    low, high = np.percentile(x, [16, 84], axis=0)
    assert np.allclose(cut.err * s, (high - low) / 2, rtol=0.2)
