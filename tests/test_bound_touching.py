"""Flux bound of sources with touching segments in the field solve."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from astropy.io import fits
from astropy.table import MaskedColumn, Table
from scipy.stats import truncnorm

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.scene_fitter import SceneFitter, bounded_err, touching_labels
from test_image_psf import _gauss, _mock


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


@pytest.mark.parametrize("z", [2.0, -10.0, -39.0, -1000.0])
def test_error_far_below_the_bound_is_not_zero(z: float) -> None:
    """One source alone, its unbounded flux ``z`` errors from the bound: half the 16 to 84% range of the cut Gaussian."""
    err = bounded_err(sp.csr_matrix([[1.0]]), np.array([z]), np.array([max(z, 0.0)]))
    low, high = truncnorm.ppf([0.16, 0.84], -z, np.inf)
    assert np.isclose(err[0], (high - low) / 2, rtol=0.25)  # sampling noise 6%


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


def _fluxes(tmp_path: Path, column: list | None, bound: float | None = 0.0) -> Table:
    """The mock, no two segments touch, with less than no light at sources 5 and 6; the column ``flux_positive`` as given."""
    tmp_path.mkdir()
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    lo, hdr = fits.getdata(tmp_path / "lo.fits").astype(float), fits.getheader(tmp_path / "lo.fits")
    for x, y, f in cat["x", "y", "truth"][4:6]:
        lo -= 1.3 * f * _gauss(240, 12.0, x, y).reshape(40, 6, 40, 6).sum(axis=(1, 3))
    fits.writeto(tmp_path / "lo.fits", lo.astype(np.float32), hdr, overwrite=True)
    if column is not None:
        cat["flux_positive"] = column
        cat.write(tmp_path / "cat.fits", overwrite=True)
    config = json.loads(path.read_text())
    config["fit"] = {**config.get("fit", {}), "floor_sigma_touching": bound}
    path.write_text(json.dumps(config))
    pipe = pipeline.Pipeline.from_config(str(path))
    pipe.run_all()
    return pipe.table


def test_sources_named_in_the_catalog_get_the_bound_of_touching_ones(tmp_path: Path) -> None:
    without = _fluxes(tmp_path / "a", None)
    none_set = _fluxes(tmp_path / "b", [False] * 12)
    named = _fluxes(tmp_path / "c", [i == 5 for i in range(1, 13)])
    np.testing.assert_array_equal(none_set["flux_1"], without["flux_1"])
    np.testing.assert_array_equal(none_set["err_1"], without["err_1"])
    five, six = (int(np.flatnonzero(named["id"] == i)[0]) for i in (5, 6))
    assert without["flux_1"][five] < 0 and without["flux_1"][six] < 0
    assert named["flux_1"][five] == 0 and named["flux_1"][six] < 0
    assert np.isfinite(named["err_1"][five])


def test_a_masked_value_is_a_no() -> None:
    cat = Table({"id": [1, 2, 3], "flux_positive": MaskedColumn([True, True, False], mask=[False, True, False])})
    pipe = pipeline.Pipeline([np.zeros((9, 9))] * 2, np.zeros((9, 9), int), catalog=cat)
    assert pipe._marked_rows("flux_positive").tolist() == [True, False, False]
    assert pipe._marked_rows("point_source") is None


def test_named_sources_without_a_bound_give_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="mophongo"):
        table = _fluxes(tmp_path / "a", [i == 5 for i in range(1, 13)], bound=None)
    assert "flux_positive has no effect" in caplog.text
    assert table["flux_1"][table["id"] == 5][0] < 0
