"""Regression tests for the scene group of the 2026-12-06 pre-release review.

Covers `scene.py`, `scene_fitter.py`, `fit.py` and `astrometry.py`: crash
guards on public helpers, input validation, and tests for solver branches the
suite did not reach. Each test names its review finding in the docstring.
"""

from __future__ import annotations

import inspect
import logging
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from mophongo.templates import Template


def _gauss_template(
    xc: float, yc: float, sigma: float, label: int, shape: tuple[int, int], half: int = 12
) -> Template:
    """Unit-sum Gaussian template on a ``(2 * half + 1)`` square stamp."""
    n = 2 * half + 1
    x0, y0 = int(round(xc)) - half, int(round(yc)) - half
    yy, xx = np.mgrid[y0 : y0 + n, x0 : x0 + n]
    g = np.exp(-0.5 * (((xx - xc) / sigma) ** 2 + ((yy - yc) / sigma) ** 2))
    return Template.from_stamp(
        (g / g.sum()).astype(np.float32), (x0, y0), (xc, yc), shape, label=label
    )


def _paint(
    shape: tuple[int, int], sources: list[tuple[float, float, float]], sigma: float
) -> np.ndarray:
    """Image of unit-sum Gaussians ``(x, y, flux)``, unclipped."""
    yy, xx = np.indices(shape)
    img = np.zeros(shape, dtype=float)
    for x, y, f in sources:
        g = np.exp(-0.5 * (((xx - x) / sigma) ** 2 + ((yy - y) / sigma) ** 2))
        img += f * g / (2 * np.pi * sigma**2)
    return img


def _lines_hit(func, marker: str, call) -> bool:
    """Run ``call()`` and report whether the source line of ``func`` holding
    ``marker`` was executed."""
    src, start = inspect.getsourcelines(func)
    target = start + next(i for i, line in enumerate(src) if marker in line)
    fname = inspect.getsourcefile(func)
    hit: list[int] = []

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != fname:
            return None
        if event == "line" and frame.f_lineno == target:
            hit.append(target)
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        call()
    finally:
        sys.settrace(old)
    return bool(hit)


# ---------------------------------------------------------------------------
# F034: generate_scenes on its own defaults and on an empty template list
# ---------------------------------------------------------------------------


def _two_isolated_sources():
    shape = (120, 120)
    img = _paint(shape, [(30.0, 30.0, 100.0), (80.0, 80.0, 100.0)], 2.0).astype(np.float32)
    wht = np.ones(shape, np.float32)
    tmpls = [_gauss_template(30, 30, 2.0, 1, shape), _gauss_template(80, 80, 2.0, 2, shape)]
    return tmpls, img, wht


def test_generate_scenes_runs_with_default_minimum_bright():
    """F034: the documented call with defaults partitions two isolated sources
    into two scenes instead of raising TypeError from merge_small_scenes."""
    from mophongo.scene import generate_scenes

    tmpls, img, wht = _two_isolated_sources()
    scenes, labels = generate_scenes(tmpls, img, wht)
    _, labels0 = generate_scenes(tmpls, img, wht, minimum_bright=0)
    assert len(scenes) == 2
    np.testing.assert_array_equal(labels, labels0)


def test_generate_scenes_empty_template_list_returns_no_scenes():
    """F034: an empty template list gives no scenes and an empty label array
    instead of a ValueError from labels.max()."""
    from mophongo.scene import generate_scenes

    _, img, wht = _two_isolated_sources()
    scenes, labels = generate_scenes([], img, wht, minimum_bright=1)
    assert scenes == []
    assert labels.shape == (0,)


# ---------------------------------------------------------------------------
# F033: FitConfig validates the astrometry options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs", [{"astrom_model": "bogus"}, {"astrom_centroid": "nonsense"}]
)
def test_fitconfig_rejects_unknown_astrometry_option(kwargs):
    """F033: an unsupported astrom_model or astrom_centroid raises at config
    time instead of being stored and never checked."""
    from mophongo.fit import FitConfig

    with pytest.raises(ValueError, match=next(iter(kwargs))):
        FitConfig(**kwargs)


def test_fitconfig_accepts_documented_astrometry_options():
    """F033: the documented values (any case, as AstroCorrect lowers them)
    are still accepted."""
    from mophongo.fit import FitConfig

    for model in ("poly", "gp", "GP"):
        for centroid in ("centroid", "correlation", "Correlation"):
            cfg = FitConfig(astrom_model=model, astrom_centroid=centroid)
            assert cfg.astrom_model == model and cfg.astrom_centroid == centroid


def test_fitconfig_warns_that_non_joint_run_fits_no_shifts(caplog):
    """F033: fit_astrometry_joint=False with astrometry passes requested logs
    that the scene solve then fits fluxes only; the joint default does not."""
    from mophongo.fit import FitConfig

    with caplog.at_level(logging.WARNING, logger="mophongo.fit"):
        FitConfig()
        FitConfig(fit_astrometry_joint=False, fit_astrometry_niter=0)
    assert not caplog.records
    with caplog.at_level(logging.WARNING, logger="mophongo.fit"):
        FitConfig(fit_astrometry_joint=False)
    assert any("fit_astrometry_joint" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# F049 / F151: a thin chain of coupled sources with a fitted shift field
# ---------------------------------------------------------------------------


def _thin_chain_scene(n: int = 20, spacing: float = 8.0):
    """One scene of ``n`` sources in a row, 11 px tall and ~160 px wide, after
    two joint flux+shift passes (the second rebuilds the scene's tree)."""
    from mophongo.fit import FitConfig
    from mophongo.scene import generate_scenes

    sigma, half, yc = 2.5, 5, 15.0
    xs = 15 + spacing * np.arange(n)
    shape = (31, int(xs.max()) + 16)
    rng = np.random.default_rng(0)
    img = _paint(shape, [(x + 0.3, yc, 100.0) for x in xs], sigma)
    img = (img + rng.normal(0.0, 0.01, shape)).astype(np.float32)
    wht = np.full(shape, 1e4, np.float32)
    seg = np.zeros(shape, np.int32)
    for k, x in enumerate(xs):
        seg[int(yc) - 2 : int(yc) + 3, int(x) - 2 : int(x) + 3] = k + 1
    tmpls = [_gauss_template(x, yc, sigma, k + 1, shape, half=half) for k, x in enumerate(xs)]
    scenes, _ = generate_scenes(tmpls, img, wht, minimum_bright=0)
    assert len(scenes) == 1
    scene = scenes[0]
    cfg = FitConfig(astrom_isolation_thresh=0.0)
    scene.set_band(img, wht, config=cfg)
    scene.solve(config=cfg, apply_shifts=True)
    scene.solve(config=cfg)
    assert scene.shifts is not None and scene.tree is not None
    return scene, img, seg


def test_shift_at_returns_floats_for_scalar_input():
    """F049: a scalar (x, y) gives two Python floats, as the code comment
    promises, and array input still gives arrays of the same length."""
    scene, _, _ = _thin_chain_scene()
    x0, y0 = scene.templates[3].position_original
    dx, dy = scene.shift_at(x0, y0)
    assert type(dx) is float and type(dy) is float
    np.testing.assert_allclose((dx, dy), scene.templates[3].shifted[:2])

    dxa, dya = scene.shift_at(np.array([x0, x0 + 8.0]), np.array([y0, y0]))
    assert dxa.shape == (2,) and dya.shape == (2,)
    assert dxa[0] == dx and dya[0] == dy


def test_scene_plot_draws_shift_arrows_on_a_thin_scene():
    """F151: Scene.plot on a scene ~15 times wider than tall, with a fitted
    shift field, draws its arrows instead of raising ValueError on an empty
    arrow grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.quiver import Quiver

    scene, img, seg = _thin_chain_scene()
    y0, y1, x0, x1 = scene.bbox
    h, w = y1 - y0 + 1, x1 - x0 + 1
    assert max(h // 7, w // 7, 10) // 2 >= h  # the grid start lies past the box
    fig, axes = scene.plot(img, seg)
    try:
        assert any(isinstance(c, Quiver) for c in axes[2].collections)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# F040: SparseFitter.add_flux_priors applies each prior to its own template
# ---------------------------------------------------------------------------


def _three_template_fitter():
    from mophongo.fit import SparseFitter

    shape = (60, 60)
    pos = [(15.0, 30.0), (30.0, 30.0), (45.0, 30.0)]
    tmpls = [_gauss_template(x, y, 2.0, k + 1, shape, half=8) for k, (x, y) in enumerate(pos)]
    img = _paint(shape, [(x, y, 50.0) for x, y in pos], 2.0)
    fitter = SparseFitter(tmpls, img, np.ones(shape))
    return fitter, fitter.ata.diagonal().copy(), np.asarray(fitter.atb, float).copy()


@pytest.mark.parametrize(
    "idx, mu, sigma, diag_inc, atb_inc",
    [
        # one integer index, scalar prior
        (np.array([2]), 1.0, 0.1, [0.0, 0.0, 100.0], [0.0, 0.0, 100.0]),
        # a list is accepted, as the docstring's "integer indices" says
        ([2], 1.0, 0.1, [0.0, 0.0, 100.0], [0.0, 0.0, 100.0]),
        # values pair with indices in the order given
        (np.array([1, 0]), np.array([10.0, 20.0]), np.array([1.0, 0.5]),
         [4.0, 1.0, 0.0], [80.0, 10.0, 0.0]),
        # boolean mask with per-template (length-n) values
        (np.array([True, False, True]), np.array([1.0, 2.0, 3.0]), 1.0,
         [1.0, 0.0, 1.0], [1.0, 0.0, 3.0]),
        # boolean mask with per-selection (length-|sel|) values
        (np.array([True, False, True]), np.array([5.0, 7.0]), np.array([1.0, 0.5]),
         [1.0, 0.0, 4.0], [5.0, 0.0, 28.0]),
    ],
)
def test_add_flux_priors_targets_the_selected_templates(idx, mu, sigma, diag_inc, atb_inc):
    """F040: priors land on the templates named by ``idx``, whether ``idx``
    is integer indices (array or list) or a boolean mask, and ``mu``/``sigma``
    may be scalar, per-selection or per-template."""
    fitter, d0, b0 = _three_template_fitter()
    fitter.add_flux_priors(idx, mu, sigma)
    np.testing.assert_allclose(fitter.ata.diagonal() - d0, diag_inc, atol=1e-9)
    np.testing.assert_allclose(np.asarray(fitter.atb, float) - b0, atb_inc, atol=1e-9)


# ---------------------------------------------------------------------------
# F115: fit_polynomial_field refuses a field its sources cannot constrain
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pos, order",
    [
        # three sources cannot fix the six terms of an order-2 field
        (np.array([[40.0, 40.0], [100.0, 60.0], [70.0, 110.0]]), 2),
        # four sources on a line cannot fix the y gradient of an order-1 field
        (np.array([[20.0, 75.0], [50.0, 75.0], [80.0, 75.0], [110.0, 75.0]]), 1),
    ],
)
def test_fit_polynomial_field_rejects_underdetermined_field(pos, order):
    """F115: an under-determined fit raises a ValueError naming the number of
    terms, instead of LinAlgError ('Singular matrix') or a silently wrong
    field."""
    from mophongo.astrometry import fit_polynomial_field

    n = len(pos)
    with pytest.raises(ValueError, match="terms") as exc:
        fit_polynomial_field(
            pos, np.full(n, -0.3), np.full(n, 0.4), np.ones(n), order=order, shape=(151, 151)
        )
    assert not isinstance(exc.value, np.linalg.LinAlgError)


def test_fit_polynomial_field_determined_fit_recovers_constant_shift():
    """F115: a fit the sources do constrain still returns the field."""
    from mophongo.astrometry import fit_polynomial_field

    pos = np.array([[40.0, 40.0], [100.0, 60.0], [70.0, 110.0]])
    predict = fit_polynomial_field(
        pos, np.full(3, -0.3), np.full(3, 0.4), np.ones(3), order=1, shape=(151, 151)
    )
    dx, dy = predict(np.array([[75.0, 75.0], [10.0, 140.0]]))
    np.testing.assert_allclose(dx, -0.3, atol=1e-12)
    np.testing.assert_allclose(dy, 0.4, atol=1e-12)


# ---------------------------------------------------------------------------
# F054: AstroMap reads its own snr_threshold and handles a missing SNR column
# ---------------------------------------------------------------------------


def _astromap_images():
    """25 Gaussian sources on a grid, and the image shifted by (0.4, -0.3) px."""
    from astropy.table import Table
    from scipy.ndimage import shift as nd_shift

    size = 151
    grid = np.linspace(25.0, 125.0, 5)
    xs, ys = (v.ravel() for v in np.meshgrid(grid, grid))
    img = _paint((size, size), [(x, y, 100.0) for x, y in zip(xs, ys)], 2.0)
    shifted = nd_shift(img, (-0.3, 0.4))
    return img, shifted, Table({"x": xs, "y": ys}), (0.4, -0.3)


def test_astromap_uses_its_snr_threshold():
    """F054: AstroMap(snr_threshold=3) measures sources of SNR 4 instead of
    applying _measure's own 5.0 and returning a zero field."""
    from mophongo.astrometry import AstroMap

    img, shifted, cat, (shx, shy) = _astromap_images()
    cat["snr"] = 4.0
    amap = AstroMap(order=0, snr_threshold=3.0)
    amap.fit(img, shifted, cat)
    assert len(amap.pos) == len(cat)
    dx, dy = amap(np.array([[75.0, 75.0]]))
    assert abs(dx[0] - shx) < 0.05 and abs(dy[0] - shy) < 0.05


def test_astromap_without_snr_column_measures_all_and_leaves_catalog_alone():
    """F054: a catalog with no SNR column is measured with unit weights, and
    the caller's table does not gain an 'snr' column."""
    from mophongo.astrometry import AstroMap

    img, shifted, cat, (shx, shy) = _astromap_images()
    amap = AstroMap(order=0)
    amap.fit(img, shifted, cat)
    assert cat.colnames == ["x", "y"]
    assert len(amap.pos) == len(cat)
    dx, dy = amap(np.array([[75.0, 75.0]]))
    assert abs(dx[0] - shx) < 0.05 and abs(dy[0] - shy) < 0.05


def test_astromap_warns_when_no_source_passes_the_cut(caplog):
    """F054: a cut that no source passes leaves the zero field and says so."""
    from mophongo.astrometry import AstroMap

    img, shifted, cat, _ = _astromap_images()
    cat["snr"] = 10.0
    amap = AstroMap(order=0, snr_threshold=50.0)
    with caplog.at_level(logging.WARNING, logger="mophongo.astrometry"):
        amap.fit(img, shifted, cat)
    assert len(amap.pos) == 0
    assert any("no source" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# F237: solver branches the suite did not reach
# ---------------------------------------------------------------------------


def _blended_comb(seed: int, n: int = 30, npix: int = 120, sigma: float = 3.0):
    """Design matrix of ``n`` Gaussians spaced closer than their width, and
    noisy data from a sparse positive subset: the unconstrained solution rings
    negative, so the active set changes many times."""
    rng = np.random.default_rng(seed)
    x = np.arange(npix)
    centers = np.linspace(10, npix - 10, n)
    M = np.exp(-0.5 * ((x[:, None] - centers[None, :]) / sigma) ** 2)
    truth = np.where(rng.random(n) < 0.3, rng.uniform(1.0, 10.0, n), 0.0)
    d = M @ truth + rng.normal(0.0, 0.3, npix)
    return M, d


def test_fnnls_walk_back_matches_scipy_nnls():
    """F237: on blended combs that send fnnls through its walk back to
    feasibility, the solution matches scipy.optimize.nnls in chi-square and
    lsq_linear in x, and the walk-back line is executed."""
    from scipy.optimize import lsq_linear, nnls

    from mophongo.scene_fitter import SceneFitter

    walked = 0
    for seed in range(20):
        M, d = _blended_comb(seed)
        A, b = M.T @ M, M.T @ d
        out: dict[str, np.ndarray] = {}

        def run() -> None:
            out["x"], out["passive"] = SceneFitter.fnnls(A, b)

        walked += _lines_hit(SceneFitter.fnnls, "bad = np.where(check & (s <= 0))[0]", run)
        x = out["x"]
        assert np.all(x >= 0)
        np.testing.assert_array_equal(out["passive"], x > 0)
        x_ref = nnls(M, d)[0]
        chi2, chi2_ref = np.sum((M @ x - d) ** 2), np.sum((M @ x_ref - d) ** 2)
        assert chi2 <= chi2_ref * (1 + 1e-9)
        x_bvls = lsq_linear(M, d, bounds=(0, np.inf), method="bvls", tol=1e-12).x
        np.testing.assert_allclose(x, x_bvls, atol=1e-6)
    assert walked > 0  # 11 of the 20 combs enter it


def test_flux_errors_sparse_branch_matches_dense_inverse():
    """F237: above dense_threshold a sparse matrix takes the splu branch of
    _flux_errors, which must agree with sqrt(diag(inv(A)))."""
    from mophongo.scene_fitter import SceneFitter

    n = 620
    rng = np.random.default_rng(1)
    off1 = -0.3 * rng.random(n - 1)
    off2 = -0.1 * rng.random(n - 2)
    A = sp.diags([off2, off1, np.ones(n), off1, off2], [-2, -1, 0, 1, 2], format="csr")
    ref = np.sqrt(np.diag(np.linalg.inv(A.toarray())))

    assert _lines_hit(
        SceneFitter._flux_errors, "factor = splu(Acsc)",
        lambda: np.testing.assert_allclose(SceneFitter._flux_errors(A), ref, rtol=1e-10),
    )
    np.testing.assert_allclose(
        SceneFitter._flux_errors(A, dense_threshold=n), ref, rtol=1e-10
    )
