from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import cg, spsolve, splu
from scipy.special import log_ndtr, ndtri_exp
from types import SimpleNamespace

logger = logging.getLogger(__name__)


import numpy as np
import scipy.sparse as sp

# from scipy.sparse.csgraph import connected_components
from .fit import FitConfig as FitConfig

#: :meth:`SceneFitter.solve_field`: accuracy in units of the flux error, largest number of
#: active-set rounds; for the errors, the sources per group and the normalized coupling
#: ``A_ij / sqrt(A_ii A_jj)`` above which a neighbor counts.
FIELD_TOL, FIELD_ROUNDS, FIELD_GROUP, FIELD_COUPLING = 1e-6, 50, 50, 1e-3
#: sweeps of the draws behind the errors of bounded sources, discarded and kept
DRAW_BURN, DRAW_KEEP, DRAW_THIN = 200, 2000, 4


def touching_labels(segmap: np.ndarray) -> np.ndarray:
    """Labels whose segment has a pixel next to (sides or corners) another segment."""
    s = np.asarray(segmap)
    found = []
    for a, c in ((s[1:], s[:-1]), (s[:, 1:], s[:, :-1]), (s[1:, 1:], s[:-1, :-1]), (s[1:, :-1], s[:-1, 1:])):
        hit = (a != c) & (a > 0) & (c > 0)
        found += [np.unique(a[hit]), np.unique(c[hit])]
    return np.unique(np.concatenate(found))


def bounded_err(W: sp.csr_matrix, rhs: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Half the 16 to 84% range of the values the data allow under ``y >= 0``.

    The data give a Gaussian with precision ``W`` and mean ``W^-1 rhs``; the bound cuts it.
    It is sampled one source at a time (Gibbs), sources that do not couple together.

    Args:
        W: normal matrix with unit diagonal (fluxes in units of their error).
        rhs: right-hand side of the shifted system.
        y: fitted solution of the bounded system, the start of the draws.
        seed: random seed.

    Returns:
        Error per source (every ``DRAW_THIN``-th sweep is kept).
    """
    coupled = W.multiply(np.abs(W) > FIELD_COUPLING).tocsr()
    color = np.full(y.size, -1)
    for i in range(y.size):
        used = set(color[coupled.indices[coupled.indptr[i] : coupled.indptr[i + 1]]])
        color[i] = next(c for c in range(y.size) if c not in used)
    groups = [(own, W[own], W.diagonal()[own]) for own in (np.flatnonzero(color == c) for c in range(color.max() + 1))]
    rng = np.random.default_rng(seed)
    draw, kept = y.copy(), []
    for sweep in range(DRAW_BURN + DRAW_KEEP):
        for own, rows, diag in groups:
            sigma = 1.0 / np.sqrt(diag)
            mean = draw[own] + (rhs[own] - rows @ draw) / diag
            z = mean / sigma
            # normal, cut at zero; in logarithms, as ndtr(z) is 0 below z = -38
            step = z - ndtri_exp(np.log1p(-rng.random(own.size)) + log_ndtr(z))
            draw[own] = np.maximum(step * sigma, 0.0)
        if sweep >= DRAW_BURN and sweep % DRAW_THIN == 0:
            kept.append(draw.astype(np.float32))
    low, high = np.percentile(kept, [16, 84], axis=0)
    return (high - low) / 2


def _positive_diagonal_scale(matrix: sp.spmatrix) -> float:
    """Return a finite positive diagonal scale for ridge regularization."""
    diag = np.asarray(matrix.diagonal(), dtype=float)
    positive = diag[np.isfinite(diag) & (diag > 0)]
    if positive.size == 0:
        return 1.0
    return float(np.median(positive))


def _with_flux_ridge(A: sp.spmatrix, config: Optional[FitConfig]) -> sp.csr_matrix:
    """``A`` with the ridge of ``config.reg_flux`` on its diagonal (see :meth:`SceneFitter.solve`)."""
    reg = getattr(config, "reg_flux", None)
    lam = 1e-6 * _positive_diagonal_scale(A) if reg is None else _finite_nonnegative(reg)
    return (A + sp.eye(A.shape[0], format="csr") * lam).tocsr()


def _spsolve(A: sp.spmatrix, b: np.ndarray) -> np.ndarray:
    """``spsolve``; a singular matrix gets its minimum-norm solution, with a warning."""
    x = spsolve(A, b)
    if np.all(np.isfinite(x)) or not (np.all(np.isfinite(b)) and np.all(np.isfinite(A.data))):
        return x
    logger.warning(
        "singular normal matrix (%d parameters), for example two identical templates "
        "without a ridge (reg_flux = 0): taking the minimum-norm solution",
        A.shape[0],
    )
    return np.linalg.lstsq(A.toarray(), b, rcond=None)[0]


def _finite_nonnegative(value: float, default: float = 0.0) -> float:
    """Return a finite non-negative scalar, falling back for invalid input."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(val) or val < 0:
        return default
    return val


def _slice_intersection(
    a: tuple[slice, slice], b: tuple[slice, slice]
) -> tuple[slice, slice] | None:
    y0 = max(a[0].start, b[0].start)
    y1 = min(a[0].stop, b[0].stop)
    x0 = max(a[1].start, b[1].start)
    x1 = min(a[1].stop, b[1].stop)
    if y0 >= y1 or x0 >= x1:
        return None
    return slice(y0, y1), slice(x0, x1)


def build_normal(
    templates: List[Template],
    image: np.ndarray,
    weights: np.ndarray,
) -> tuple[sp.csr_matrix, np.ndarray, "STRtree"]:
    """Stateless clone of SparseFitter.build_normal_tree: returns (ATA, ATb, rtree).

    Templates on native-pixel blocks (``Template._block_factor`` > 1) are constant inside
    a block, and so must be ``image`` and ``weights``: the pipeline replicated their
    pixels. The sums then take one pixel per block.

    Raises:
        ValueError: ``image`` or ``weights`` varies inside a block under a template.
    """
    import shapely

    n = len(templates)
    slices = [t.slices_original for t in templates]
    bounds = np.array([(y.start, y.stop, x.start, x.stop) for y, x in slices], dtype=int).reshape(n, 4)

    k = max((t._block_factor for t in templates), default=1)
    if any(t._block_factor != k for t in templates) or np.any(bounds % k):
        k = 1
    stamps = [t.data[t.slices_cutout][::k, ::k] for t in templates]  # views, no copies
    last = [a[k - 1 :: k, k - 1 :: k] for a in (image, weights)]
    image, weights = image[::k, ::k], weights[::k, ::k]

    # Diagonal and right-hand side. The operands are float32 stamps and weights: without
    # dtype= the sum would accumulate in float32 too, and the solve would inherit that.
    diag, atb = np.zeros(n), np.zeros(n)
    for i, (cut, (y0, y1, x0, x1)) in enumerate(zip(stamps, bounds // k)):
        if k > 1:  # first against last pixel of each block
            for name, a, z in zip(("image", "weights"), (image, weights), last):
                a, z = a[y0:y1, x0:x1], z[y0:y1, x0:x1]
                if (a != z).any() and not np.array_equal(a, z, equal_nan=True):
                    raise ValueError(f"build_normal: {name} varies inside the {k} x {k} pixel blocks of the templates")
        cw = cut * weights[y0:y1, x0:x1]
        diag[i] = (cw * cut).sum(dtype=np.float64)
        atb[i] = (cw * image[y0:y1, x0:x1]).sum(dtype=np.float64)

    # off-diagonals: the pairs of overlapping stamps, and the pixel box they share
    boxes = shapely.box(bounds[:, 2], bounds[:, 0], bounds[:, 3] - 1, bounds[:, 1] - 1)
    tree = shapely.STRtree(boxes)
    i, j = tree.query(boxes)
    i, j = i[i < j], j[i < j]
    is_start = [True, False, True, False]
    shared = np.where(is_start, np.maximum(bounds[i], bounds[j]), np.minimum(bounds[i], bounds[j])) // k
    use = (shared[:, 0] < shared[:, 1]) & (shared[:, 2] < shared[:, 3])
    i, j, shared = i[use], j[use], shared[use]
    origin = (bounds[:, [0, 2]] // k).tolist()
    val = np.zeros(i.size)
    for p, (a, b, (y0, y1, x0, x1)) in enumerate(zip(i, j, map(np.ndarray.tolist, shared))):
        (ya, xa), (yb, xb) = origin[a], origin[b]
        val[p] = (
            stamps[a][y0 - ya : y1 - ya, x0 - xa : x1 - xa]
            * stamps[b][y0 - yb : y1 - yb, x0 - xb : x1 - xb]
            * weights[y0:y1, x0:x1]
        ).sum(dtype=np.float64)

    d = np.arange(n)
    ata = sp.csr_matrix(
        (np.r_[diag, val, val] * k**2, (np.r_[d, i, j], np.r_[d, j, i])), shape=(n, n)
    )
    ata.eliminate_zeros()
    return ata, atb * k**2, tree


@dataclass
class SceneFitter:
    """Stateless solver for scene normal equations.

    The fitter whitens the flux block of the normal matrix, solves the
    system by direct sparse factorization (``scipy.sparse.linalg.spsolve``)
    and returns unwhitened fluxes and their 1σ uncertainties. Optionally,
    an additional shift block can be supplied which is solved jointly with
    the fluxes. All inputs arrive as arguments and results are returned,
    so the same instance serves every scene.
    """

    @staticmethod
    def solve(
        A: sp.spmatrix,
        b: np.ndarray,
        *,
        AB: sp.spmatrix | None = None,
        BB: sp.spmatrix | None = None,
        bB: np.ndarray | None = None,
        config: Optional[FitConfig] = None,
        errors: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Solve ``A x = b`` with optional shift block.

        The flux-block ridge follows ``config.reg_flux``: ``None`` (default)
        applies the adaptive ridge, ``1e-6`` times the median positive
        diagonal of ``A``; ``0.0`` applies none at all; a positive value is
        used as given. When shift blocks are supplied and non-empty, the shift block
        is regularized by ``config.astrom_reg`` times the median positive
        diagonal of ``BB`` and solved jointly; empty shift blocks (a scene
        with no bright member) fall back to flux-only.

        Parameters
        ----------
        A
            Flux normal matrix (unwhitened).
        b
            Right hand side.
        config
            Solver configuration. ``reg_flux`` regularizes the flux block,
            and ``astrom_reg`` regularizes only the shift block.
        AB, BB, bB
            Optional blocks coupling the fluxes to shift parameters.
        errors
            Compute the flux errors. ``sqrt(diag(A^-1))`` costs one sparse
            factorization plus one back-solve per template, which for a scene
            of a few hundred members is most of the solve. Pass False where
            only the fluxes are wanted -- the seed of an intermediate residual,
            say -- and ``err`` comes back all-NaN rather than silently zero.
        Returns
        -------
        SimpleNamespace
            Fields ``flux`` (unwhitened fluxes), ``err`` (1σ errors),
            ``shifts`` (shift coefficients, ``None`` on the flux-only path)
            and ``info`` (solver provenance; the solve is a direct sparse
            factorization, so there is no iteration count to report).
        """
        # Flux regularization must use only the photometric ridge; astrom_reg
        # is reserved for the shift block below. Three-state semantics:
        # None -> adaptive ridge 1e-6 * median positive diagonal (the
        # conditioning default), 0.0 -> genuinely no ridge, >0 -> that value.
        Areg = _with_flux_ridge(A, config)

        # empty shift blocks (no bright member at all) fall back to flux-only
        if AB is not None and BB is not None and bB is not None and AB.shape[1] > 0:
            scale_BB = _positive_diagonal_scale(BB)
            astrom_reg = _finite_nonnegative(getattr(config, "astrom_reg", 1e-4))
            lam_b = astrom_reg * scale_BB
            BBreg = BB + sp.eye(BB.shape[0], format="csr") * lam_b

            flux, err, shifts, shift_cov, info = SceneFitter._solve_flux_and_shifts(
                Areg, b, AB, BBreg, bB, config, errors=errors
            )
        else:
            flux, err, info = SceneFitter.solve_flux(Areg, b, config, errors=errors)
            shifts, shift_cov = None, None

        return SimpleNamespace(
            flux=flux, err=err, shifts=shifts, shift_cov=shift_cov, info=info
        )

    @staticmethod
    def solve_field(
        A: sp.spmatrix, b: np.ndarray, config: Optional[FitConfig] = None,
        touching: np.ndarray | None = None, noise: float = 1.0,
    ) -> SimpleNamespace:
        """Fluxes and errors of all sources of a field together.

        The solution of :meth:`solve_flux`, for a matrix too large to be made dense. The
        bound of ``config.fit_method`` is met by an active set: solve the free sources by
        conjugate gradients, free the held ones that want to rise, hold the free ones below
        the bound, and stop when no source changes sides. The errors come from
        groups of neighboring sources, each with all sources that overlap it; in two real
        fields they are within 0.5% of the full inverse.

        Args:
            A: normal matrix of the field, without ridge.
            b: right-hand side.
            config: fit configuration; reads ``reg_flux``, ``fit_method``, ``floor_sigma``,
                ``floor_sigma_touching``.
            touching: mask of the sources whose segment touches another. With
                ``floor_sigma_touching`` set they are bounded at that, and every error
                is half the 16 to 84% range of the allowed fluxes (:func:`bounded_err`).
            noise: the real noise over the noise of the weights of ``A`` (1 / sigma_true of the
                weight calibration where the weight map was right). The draws take the real
                noise; the errors stay in the units of ``A``, as the others.

        Returns:
            Fields ``flux``, ``err`` and ``at_bound`` (held at the bound).
        """
        cfg = config or FitConfig()
        method = str(cfg.fit_method).lower()
        A = _with_flux_ridge(A, cfg)
        d = np.sqrt(np.maximum(A.diagonal(), 1e-12))
        W = (sp.diags(1.0 / d) @ A @ sp.diags(1.0 / d)).tocsr()  # fluxes in units of their error
        n = d.size
        k = float(cfg.floor_sigma) if method == "floor" else 0.0
        own_bound = method == "floor" and touching is not None and cfg.floor_sigma_touching is not None
        if own_bound:
            k = np.where(touching, float(cfg.floor_sigma_touching), k)
        rhs = b / d + W @ (k * np.ones(n))
        y, free = np.zeros(n), np.ones(n, dtype=bool)
        for _ in range(FIELD_ROUNDS):
            on = sp.diags(free.astype(float))
            y, failed = cg(on @ W @ on + sp.diags(1.0 - free), rhs * free, x0=y * free,
                           rtol=0.0, atol=FIELD_TOL, maxiter=10000)
            if failed:
                logger.warning("field solve: conjugate gradients stopped before %g errors", FIELD_TOL)
            if method not in ("floor", "nnls"):
                break
            now = np.where(free, y > 0, rhs - W @ y > FIELD_TOL)
            if np.array_equal(now, free):
                break
            free = now
        else:
            logger.warning("field solve: the sources at the bound still change after %d rounds", FIELD_ROUNDS)
        x = y - k
        at_bound = x < 0 if method == "clip" else ~free
        if method == "clip":
            x = np.maximum(x, 0.0)

        err = np.empty(n)
        order = reverse_cuthill_mckee(W, symmetric_mode=True)  # neighbors next to each other
        for start in range(0, n, FIELD_GROUP):
            own = np.sort(order[start : start + FIELD_GROUP])
            rows = W[own]
            near = np.union1d(own, rows.indices[np.abs(rows.data) > FIELD_COUPLING])
            block = SceneFitter._flux_errors(W[near][:, near].toarray())
            err[own] = block[np.searchsorted(near, own)]
        if own_bound and np.any(touching):
            # for all sources: a bound on one also narrows what its neighbors can be
            err = bounded_err(W, rhs / noise, np.maximum(y, 0.0) / noise)
        return SimpleNamespace(flux=x / d, err=err / d, at_bound=at_bound)

    @staticmethod
    def fnnls(
        A: sp.spmatrix | np.ndarray,
        b: np.ndarray,
        *,
        free: np.ndarray | None = None,
        tol: float | None = None,
        max_iter: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Non-negative least squares from the normal equations.

        Minimizes ``||M x - d||`` subject to ``x >= 0`` given only the Gram
        matrix ``A = M^T M`` and ``b = M^T d`` -- which is what a scene holds,
        so no design matrix has to be reconstructed. This is the Bro & de Jong
        (1997) "fast NNLS" rearrangement of Lawson-Hanson: the active-set logic
        is unchanged, but every inner least-squares problem is solved from the
        Gram submatrix rather than from ``M``.

        The difference from clipping matters most where template fitting is
        hardest. Forcing one template to zero changes what its *neighbours*
        should be: in a blend they took flux only because the negative one was
        there. The active set re-solves the survivors each time the passive set
        changes; a clip does not, and leaves the scene inconsistent.

        Args:
            A: Gram matrix, ``(n, n)``, symmetric positive semi-definite.
            b: Right-hand side ``M^T d``, ``(n,)``.
            free: Optional ``(n,)`` mask of components that are *not*
                constrained -- they stay in the passive set throughout and may
                go negative. This is what lets the joint flux+shift system use
                the same routine: a shift coefficient has no sign to respect,
                only the fluxes do.
            tol: Optimality tolerance on the KKT (gradient) test. Default
                scales with the problem: ``n * eps * max|diag(A)|``.
            max_iter: Outer-iteration cap. Default ``30 * n``, the
                Lawson-Hanson convention; hitting it warns and returns the
                current feasible point rather than raising, because a scene
                that fails to converge should still produce fluxes.

        Returns:
            ``(x, passive)``: the solution, and the boolean mask of components
            left free (not pinned at the bound). The mask is what callers need
            in order to say which errors describe a constrained parameter.
        """
        A_d = np.asarray(A.todense() if sp.issparse(A) else A, dtype=float)
        b = np.asarray(b, dtype=float).ravel()
        n = b.size
        if tol is None:
            diag_max = float(np.max(np.abs(np.diag(A_d)))) if n else 0.0
            tol = max(n * np.finfo(float).eps * diag_max, 1e-12)
        if max_iter is None:
            max_iter = 30 * max(n, 1)

        free = (np.zeros(n, dtype=bool) if free is None
                else np.asarray(free, dtype=bool))

        def _solve_passive(passive: np.ndarray) -> np.ndarray:
            out = np.zeros(n)
            idx = np.where(passive)[0]
            if idx.size == 0:
                return out
            sub = A_d[np.ix_(idx, idx)]
            try:
                out[idx] = np.linalg.solve(sub, b[idx])
            except np.linalg.LinAlgError:
                out[idx] = np.linalg.lstsq(sub, b[idx], rcond=None)[0]
            return out

        def _optimal(x: np.ndarray, passive: np.ndarray) -> bool:
            """KKT test: feasible, and no blocked component wants to grow."""
            if np.any(x[passive & ~free] < -tol) or np.any(x[~passive] != 0.0):
                return False
            blocked = ~passive
            if not blocked.any():
                return True
            return bool(np.all((b - A_d @ x)[blocked] <= tol))

        # Warm start. Lawson-Hanson begins at x = 0 and admits one component
        # per iteration, so a scene whose solution is entirely positive -- the
        # common case -- pays n growing solves to reach what one solve gives.
        # Try the unconstrained answer first and keep it if it satisfies the
        # KKT conditions; that is a proof of optimality, not a guess, so the
        # shortcut cannot return a different solution from the long route.
        guess_passive = np.ones(n, dtype=bool)
        guess = _solve_passive(guess_passive)
        if _optimal(guess, guess_passive):
            return guess, guess_passive

        # Second try: drop whatever the solve wanted negative and re-solve,
        # a few times. Each round is one solve and the result is checked
        # against the same KKT test, so this can only save work -- a guess that
        # does not survive the test is discarded and the exact loop below runs
        # from scratch. In practice the active set settles in two or three
        # rounds even when a fifth of the scene is pinned.
        guess_passive = np.ones(n, dtype=bool)
        settled = False
        for _ in range(10):
            shrunk = free | (guess > tol)
            if np.array_equal(shrunk, guess_passive):
                settled = True
                break
            guess_passive = shrunk
            guess = _solve_passive(guess_passive)
            guess[~guess_passive] = 0.0
            if _optimal(guess, guess_passive):
                return guess, guess_passive

        if settled:
            # The rounds settled on a feasible point that is the exact solve on
            # its passive set, short of optimal only because some pinned
            # components want back in: a valid Lawson-Hanson state, so the exact
            # loop continues from it instead of re-admitting the whole passive
            # set one component at a time from x = 0.
            passive = guess_passive.copy()
            x = guess.copy()
        else:
            # Unconstrained components start in the passive set and never
            # leave, so the first solve already carries them.
            passive = free.copy()
            x = _solve_passive(passive) if passive.any() else np.zeros(n)
            x[~passive] = 0.0

        for _ in range(max_iter):
            w = b - A_d @ x  # -gradient of 0.5 x'Ax - b'x
            blocked = ~passive
            if not blocked.any() or np.all(w[blocked] <= tol):
                break
            # bring in the blocked component with the steepest descent
            candidates = np.where(blocked)[0]
            passive[candidates[np.argmax(w[candidates])]] = True

            # exact solve on the passive set, then walk back to feasibility
            for _ in range(max_iter):
                s = _solve_passive(passive)
                # only constrained components have a sign to violate
                check = passive & ~free
                if not check.any() or np.all(s[check] > 0):
                    x = s
                    break
                bad = np.where(check & (s <= 0))[0]
                denom = x[bad] - s[bad]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratios = np.where(denom != 0, x[bad] / denom, 0.0)
                alpha = float(np.min(ratios))
                x = x + alpha * (s - x)
                passive &= free | (x > tol)
                x[~passive] = 0.0
            else:
                logger.warning("fnnls inner loop hit %d iterations", max_iter)
                break
        else:
            logger.warning(
                "fnnls did not converge in %d iterations; returning the "
                "current feasible point", max_iter,
            )
        return x, passive

    @staticmethod
    def solve_flux(
        A: sp.spmatrix,
        b: np.ndarray,
        config: Optional[FitConfig] = None,
        *,
        errors: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Solve ``A x = b`` for flux parameters (flux-only path).

        The matrix is whitened by its diagonal, ``A_w = D^-1 A D^-1`` with
        ``D = diag(sqrt(A_ii))``, solved directly, and unwhitened. Errors
        are ``sqrt(diag(A_w^-1)) / d``, or all-NaN when ``errors`` is False.

        ``config.fit_method`` then decides what happens to negatives:
        ``"lls"`` keeps them, ``"clip"`` clamps them to zero, ``"nnls"``
        re-solves under the constraint (:meth:`fnnls`), ``"floor"`` re-solves
        under ``x >= -k / d`` with ``k = config.floor_sigma``. Whitening makes
        every covariance-free error ``1/d`` equal to 1, so that bound is
        ``x_w >= -k``, and NNLS on ``y = x_w + k`` (right-hand side
        ``b_w + k A_w 1``) solves it with the same routine. The unconstrained
        fluxes are returned whichever runs, in ``info["flux_uncon"]``: a
        clipped or pinned zero is not recoverable from the constrained answer,
        and faint-source statistics need the negative half of the noise
        distribution.
        """
        cfg = config or FitConfig()
        A = A.tocsr()

        d = np.sqrt(np.maximum(A.diagonal(), 1e-12))
        Dinv = sp.diags(1.0 / d, 0, format="csr")
        A_w = Dinv @ A @ Dinv
        b_w = Dinv @ b

        x_w = _spsolve(A_w, b_w)
        x = x_w / d
        err = SceneFitter._flux_errors(A_w) / d if errors else np.full_like(x, np.nan)
        info: dict = {"solver": "spsolve", "flux_uncon": x.copy()}

        method = str(cfg.fit_method).lower()
        if method in ("nnls", "floor"):
            # solved whitened, like the unconstrained path: the constraint
            # x >= 0 is preserved by the positive diagonal scaling, and the
            # floor shifts it to x_w >= -k (k = 0 is NNLS)
            k = float(cfg.floor_sigma) if method == "floor" else 0.0
            y, passive = SceneFitter.fnnls(A_w, b_w + k * (A_w @ np.ones(d.size)))
            x = (y - k) / d
            info["solver"] = "fnnls"
            info["at_bound"] = ~passive
        elif method == "clip":
            x = np.maximum(0.0, x)
            info["at_bound"] = info["flux_uncon"] < 0.0

        return x, err, info

    @staticmethod
    def _solve_flux_and_shifts(
        A: sp.spmatrix,
        b: np.ndarray,
        AB: sp.spmatrix,
        BB: sp.spmatrix,
        bB: np.ndarray | None = None,
        config: Optional[FitConfig] = None,
        *,
        errors: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        cfg = config or FitConfig()
        A = A.tocsr()
        AB = AB.tocsr()
        BB = BB.tocsr()

        # --- flux whitening
        d = np.sqrt(np.maximum(A.diagonal(), 1e-12))
        Dinv = sp.diags(1.0 / d, 0, format="csr")

        # --- shift whitening
        L = np.linalg.cholesky(BB.toarray())
        Linv = np.linalg.inv(L)

        A_w = Dinv @ A @ Dinv
        # whiten flux-shift coupling with inverse Cholesky factor
        AB_w = (Dinv @ AB) @ Linv.T
        #        AB_w = (Dinv @ AB) @ Linv.T
        BB_wI = sp.eye(BB.shape[0], format="csr")
        b_w = Dinv @ b
        bB_w = Linv @ bB

        # --- joint solve in whitened variables
        K = sp.bmat([[A_w, AB_w], [AB_w.T, BB_wI]], format="csr")
        rhs = np.concatenate([b_w, bB_w])
        na = A.shape[0]
        nb = rhs.size - na

        sol = _spsolve(K, rhs)
        xw_uncon = sol[:na]

        solver = "spsolve"
        at_bound = None
        method = str(cfg.fit_method).lower()
        if method in ("nnls", "floor"):
            # Same active set as the flux-only path, with the shift
            # coefficients held free: a shift has no sign to respect, only the
            # fluxes do. Solving the coupled system this way keeps the shifts
            # consistent with whichever fluxes survive, which is the whole
            # reason the two blocks are solved together. The floor shifts the
            # whitened fluxes alone, as in solve_flux.
            free = np.concatenate([np.zeros(na, bool), np.ones(nb, bool)])
            k = float(cfg.floor_sigma) if method == "floor" else 0.0
            shift = np.concatenate([np.full(na, k), np.zeros(nb)])
            sol, passive = SceneFitter.fnnls(K, rhs + K @ shift, free=free)
            sol = sol - shift
            at_bound = ~passive[:na]
            solver = "fnnls"

        xw = sol[:na]
        betaw = sol[na:]

        # unwhiten
        x = xw / d
        beta = np.linalg.solve(L.T, betaw)

        # Marginalize over the shift block: Schur complement S_w = A_w − AB_w AB_wᵀ
        # (BB_wI = I after whitening). Errors are sqrt(diag(S_w⁻¹)) / d.
        if errors:
            if sp.issparse(AB_w):
                S_w = (A_w - AB_w @ AB_w.T).toarray()
            else:
                S_w = A_w.toarray() - AB_w @ AB_w.T
            err = SceneFitter._flux_errors(S_w) / d
        else:
            err = np.full_like(x, np.nan)
        shift_cov = SceneFitter._shift_covariance(A_w, AB_w, Linv)

        info = {"solver": solver, "flux_uncon": xw_uncon / d}
        if str(cfg.fit_method).lower() == "clip":
            x = np.maximum(0.0, x)
            info["at_bound"] = info["flux_uncon"] < 0.0
        elif at_bound is not None:
            info["at_bound"] = at_bound

        return x, err, beta, shift_cov, info

    @staticmethod
    def _shift_covariance(
        A_w: sp.spmatrix, AB_w: sp.spmatrix, Linv: np.ndarray
    ) -> np.ndarray:
        """Covariance of the unwhitened shift coefficients, fluxes marginalized.

        The counterpart of :meth:`_flux_errors`, for the other block. In
        whitened variables the joint matrix is ``[[A_w, AB_w], [AB_wᵀ, I]]``,
        so the shift block of its inverse is
        ``(I − AB_wᵀ A_w⁻¹ AB_w)⁻¹`` -- the shift information *after* the
        fluxes have been allowed to absorb what they can. Unwhitening with
        ``beta = L⁻ᵀ betaw`` gives ``Linvᵀ · cov · Linv``.

        Ignoring the marginalization and taking ``BB⁻¹`` instead would be free
        (``Linvᵀ Linv``) but wrong by the flux-shift degeneracy, which reaches
        tens of percent once a neighbour sits about a FWHM from an anchor.

        Cost is one sparse factorization of the flux block plus ``nB``
        back-solves, and ``nB`` is 2 at the default order 0.

        Parameters
        ----------
        A_w
            Whitened flux block.
        AB_w
            Whitened flux-shift coupling, ``(nA, nB)``.
        Linv
            Inverse Cholesky factor of the shift block used to whiten it.

        Returns
        -------
        ndarray
            ``(nB, nB)`` covariance, or NaN where the factorization or the
            inverse fails.
        """
        ABd = AB_w.toarray() if sp.issparse(AB_w) else np.asarray(AB_w, dtype=float)
        nB = ABd.shape[1]
        if nB == 0:
            return np.zeros((0, 0), dtype=float)
        try:
            factor = splu((A_w.tocsc() if sp.issparse(A_w) else sp.csc_matrix(A_w)))
            Ainv_AB = np.column_stack([factor.solve(ABd[:, k]) for k in range(nB)])
            cov_w = np.linalg.inv(np.eye(nB) - ABd.T @ Ainv_AB)
        except (np.linalg.LinAlgError, RuntimeError, ValueError):
            logger.debug("[scenes] shift covariance unavailable", exc_info=True)
            return np.full((nB, nB), np.nan, dtype=float)
        cov = Linv.T @ cov_w @ Linv
        return cov if np.all(np.isfinite(cov)) else np.full((nB, nB), np.nan)

    @staticmethod
    def _flux_errors(A, dense_threshold: int = 500) -> np.ndarray:
        """Return ``sqrt(diag(A^{-1}))`` — 1-σ errors with off-diagonal coupling.

        ``A`` is expected SPD (a whitened normal matrix or its Schur
        complement). The sparse path -- factor once, back-solve one unit
        column at a time -- only pays when the matrix really is sparse, so the
        dispatch is on what ``A`` *is*, not on its size alone.

        That distinction matters because the two callers pass different
        things. The flux-only solve passes the whitened normal matrix, which is
        genuinely sparse (each template overlaps a handful of neighbours). The
        joint flux+shift solve passes the Schur complement
        ``S_w = A_w - AB_w AB_w^T``, and that outer product is fully populated,
        so ``S_w`` arrives as a dense ndarray. Routing it through
        ``csc_matrix`` + ``splu`` factorises a dense matrix as though it were
        sparse: for a 1718-template scene, 118 MB and n back-solves (5.1
        Gflop) against 47 MB and one LAPACK inversion (1.7 Gflop).

        A parameter that the data do not constrain gets NaN and a warning: all
        of them for a singular ``A``, those with a non-positive inverse
        diagonal for an indefinite one.
        """
        n = A.shape[0]
        try:
            if not sp.issparse(A):
                # dense in, dense out: converting to csc here would only add the
                # index arrays of an n^2-nonzero matrix on top of the values
                diag = np.diag(np.linalg.inv(np.asarray(A)))
            elif n <= dense_threshold:
                diag = np.diag(np.linalg.inv(A.toarray()))
            else:
                Acsc = A.tocsc() if sp.issparse(A) else sp.csc_matrix(A)
                factor = splu(Acsc)
                diag = np.empty(n)
                e = np.zeros(n)
                for i in range(n):
                    e[i] = 1.0
                    diag[i] = factor.solve(e)[i]
                    e[i] = 0.0
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            logger.warning("no flux errors for a scene of %d templates: %s", n, exc)
            return np.full(n, np.nan)
        valid = diag > 0
        if not valid.all():
            logger.warning(
                "no flux error for %d of %d templates in a scene: the normal matrix is not "
                "positive definite", int((~valid).sum()), n,
            )
        return np.sqrt(np.where(valid, diag, np.nan))
