from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import List, Tuple, Optional, Sequence
import numpy as np
import scipy.sparse as sp

from .templates import Template, Templates
from .fit import FitConfig
from .scene_fitter import SceneFitter, _slice_intersection
from .astrometry import cheb_basis, n_terms, AstroCorrect
from scipy.sparse.csgraph import connected_components
from .templates import _slices_from_bbox

logger = logging.getLogger(__name__)


def _bbox_union(templates: Sequence[Template]) -> Tuple[int, int, int, int]:
    """Return the union bounding box of ``templates``.

    Parameters
    ----------
    templates
        Sequence of :class:`~mophongo.templates.Template` objects.
    """
    y0 = min(t.bbox[0] for t in templates)
    y1 = max(t.bbox[1] for t in templates)
    x0 = min(t.bbox[2] for t in templates)
    x1 = max(t.bbox[3] for t in templates)
    return y0, y1, x0, x1


def _bbox_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return not (a[1] <= b[0] or b[1] <= a[0] or a[3] <= b[2] or b[3] <= a[2])


def _astrom_isolation_mask(A: sp.spmatrix, b: np.ndarray, thresh: float) -> np.ndarray:
    """Return bool mask: True where source contributes >= thresh of its own local flux.

    dominance[i] = (alpha0[i] * ATA[i,i]) /
                   (alpha0[i] * ATA[i,i] + sum_j alpha0[j] * |ATA[i,j]|)

    ATA[i,j] is the integral of T_i * T_j over the image, so alpha0[j] * ATA[i,j]
    is exactly the neighbor flux falling within source i's template footprint.
    """
    n = A.shape[0]
    diag = np.maximum(A.diagonal(), 1e-12)
    alpha0 = np.abs(b) / diag
    Au = sp.triu(A, k=1).tocoo()
    if Au.nnz == 0:
        return np.ones(n, dtype=bool)
    i, j, aij = Au.row, Au.col, np.abs(Au.data)
    neighbor_flux = np.zeros(n)
    np.add.at(neighbor_flux, i, alpha0[j] * aij)
    np.add.at(neighbor_flux, j, alpha0[i] * aij)
    self_flux = alpha0 * diag
    dominance = self_flux / np.maximum(self_flux + neighbor_flux, 1e-12)
    return dominance >= thresh


def build_scene_tree_from_normal(
    ATA: sp.spmatrix,
    ATb: np.ndarray,
    *,
    coupling_thresh: float = 0.01,  # 3% leakage threshold
    max_size: int | None = None,
    return_0_based: bool = False,
) -> tuple[np.ndarray, int]:
    """
    Scene partition from normal-equation couplings.
    Connect i–j if the predicted cross-leakage between their diagonal-only
    fits exceeds `coupling_thresh`, then take connected components.

    Parameters
    ----------
    ATA : (n,n) sparse
        Un-whitened normal matrix (your `_ata`).
    ATb : (n,) array
        RHS (your `_atb`).
    coupling_thresh : float
        Edge if max(|A_ij α_j|/(A_ii|α_i|), |A_ij α_i|/(A_jj|α_j|)) >= threshold.
        0.02–0.05 works well; higher → more aggressive splitting.
    max_size : int, optional
        Soft cap on templates per component. A component over the cap is split
        by raising the threshold *locally* — bisecting over that component's
        own edge scores until its pieces fit — so strong couplings elsewhere
        in the field are never cut on behalf of one crowded region. The final
        local threshold is logged: it is the cross-scene leakage accepted
        inside that region. None (default) disables the cap.
    return_0_based : bool
        If True, labels are 0..K-1; else 1..K (default).

    Returns
    -------
    labels : (n) int array
        Scene id per template.
    nscene : int
        Number of scenes.
    """
    if not sp.isspmatrix(ATA):
        raise TypeError("ATA must be a SciPy sparse matrix")
    n = ATA.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), 0

    A = ATA.tocsr()
    d = A.diagonal().astype(float)
    # Numerical floor: if a diagonal is ~0 it should already have been pruned,
    # but keep it safe.
    eps_d = max(1e-30, 1e-12 * np.median(d[d > 0])) if np.any(d > 0) else 1e-30

    # Diagonal-only amplitudes
    alpha = np.divide(ATb, d, out=np.zeros_like(ATb, dtype=float), where=d > eps_d)
    abs_alpha = np.abs(alpha)

    # Work on strict upper triangle only
    # (coo is convenient to vectorize)
    Au = sp.triu(A, k=1).tocoo()
    if Au.nnz == 0:
        labs = np.arange(n, dtype=int)
        return (labs if return_0_based else labs + 1), n

    i = Au.row
    j = Au.col
    aij = np.abs(Au.data)

    di = d[i]
    dj = d[j]
    ai = abs_alpha[i]
    aj = abs_alpha[j]

    # r_ij = |A_ij α_j| / (A_ii |α_i| + eps),   r_ji = aij * ai / (denom_j + eps_j)
    denom_i = di * ai
    denom_j = dj * aj

    # add small stabilization only where denom ~ 0
    eps_i = np.where(denom_i > 0, 0.0, eps_d)
    eps_j = np.where(denom_j > 0, 0.0, eps_d)

    r_ij = aij * aj / (denom_i + eps_i)
    r_ji = aij * ai / (denom_j + eps_j)
    score = np.maximum(r_ij, r_ji)

    mask = score >= float(coupling_thresh)
    if not np.any(mask):
        labs = np.arange(n, dtype=int)
        return (labs if return_0_based else labs + 1), n

    ii = i[mask]
    jj = j[mask]
    # Build symmetric adjacency for the kept edges
    m = mask.sum()
    data = np.ones(m * 2, dtype=np.uint8)
    rows = np.concatenate([ii, jj])
    cols = np.concatenate([jj, ii])
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()

    nscene, labels0 = connected_components(adj, directed=False)

    if max_size is not None and np.bincount(labels0).max() > int(max_size):
        sizes = np.bincount(labels0)
        next_label = int(labels0.max()) + 1
        t_hi = 0.0
        n_split = 0
        for comp in np.nonzero(sizes > int(max_size))[0]:
            # Kept edges live entirely inside one component, so testing one
            # endpoint suffices.
            em = mask & (labels0[i] == comp)
            ei, ej, es = i[em], j[em], score[em]
            memb = np.nonzero(labels0 == comp)[0]
            loc = np.full(n, -1, dtype=int)
            loc[memb] = np.arange(memb.size)
            li, lj = loc[ei], loc[ej]
            # Bisect over this component's own edge scores for the smallest
            # local threshold whose pieces all fit; dropping every edge leaves
            # singletons, so a solution always exists.
            cands = np.unique(es)
            lo, hi = 0, cands.size
            best_labs, best_t = None, 0.0
            while lo < hi:
                mid = (lo + hi) // 2
                keep = es >= cands[mid]
                data_m = np.ones(keep.sum() * 2, dtype=np.uint8)
                adj_m = sp.coo_matrix(
                    (
                        data_m,
                        (
                            np.concatenate([li[keep], lj[keep]]),
                            np.concatenate([lj[keep], li[keep]]),
                        ),
                    ),
                    shape=(memb.size, memb.size),
                ).tocsr()
                _, labs_m = connected_components(adj_m, directed=False)
                if np.bincount(labs_m).max() <= int(max_size):
                    hi = mid
                    best_labs, best_t = labs_m, float(cands[mid])
                else:
                    lo = mid + 1
            if best_labs is None:
                best_labs = np.arange(memb.size)  # drop all edges
                best_t = float(cands[-1]) if cands.size else 0.0
            labels0 = labels0.copy()
            labels0[memb] = next_label + best_labs
            next_label += int(best_labs.max()) + 1
            t_hi = max(t_hi, best_t)
            n_split += 1
        labels0 = np.unique(labels0, return_inverse=True)[1]
        nscene = int(labels0.max()) + 1
        # pre-merge component count: confusing at INFO (merge_small_scenes
        # absorbs most of these); only the final scene summary is reported
        logger.debug(
            "split %d component(s) over max_size=%d locally: threshold up to "
            "%.3g (floor %.3g), max component %d, %d pre-merge components",
            n_split,
            int(max_size),
            t_hi,
            float(coupling_thresh),
            int(np.bincount(labels0).max()),
            nscene,
        )

    return (labels0 if return_0_based else labels0 + 1), int(nscene)


from shapely.geometry import Point
from shapely.strtree import STRtree


def _split_oversized_spatial(
    labels: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    max_extent: float,
) -> tuple[np.ndarray, int]:
    """Median-bisect scenes wider than ``max_extent`` along their longer axis.

    :func:`build_scene_tree_from_normal` bounds a scene's *template count*, by
    raising the coupling threshold locally until the pieces fit. That leaves
    the scene's *shape* free, and connected components near the percolation
    threshold are dendritic: a MINERVA UDS run produced a 25-template scene
    whose anchors spanned 18.8 Mpx -- 25 sources strung across 4300 px. Two
    things go wrong with a scene that thin. Its astrometric shift field is
    fitted over an extent much larger than the correlation length the model
    assumes (``astrom_kwargs['gp']['length_scale']``, 400 px), and the
    derivative columns in :func:`assemble_scene_system_AB` are dense planes
    over the anchors' bounding box, so a scene's memory follows its bbox area
    rather than its member count.

    Bisecting at the median of the longer axis fixes both, and fixes
    elongation in particular: halving the long axis of a thin scene squares it
    up, and each pass strictly reduces membership, so the recursion
    terminates. Splitting on geometry cuts couplings that the threshold pass
    chose to keep, which is the cost -- the cut is across the scene's thin
    direction, where the leakage it severs is whatever happened to bridge two
    distant clumps.

    Parameters
    ----------
    labels
        Scene label per template, any integer labelling.
    x, y
        Template positions, aligned to ``labels``.
    max_extent
        Longest bounding-box side a scene may have, in pixels.

    Returns
    -------
    labels : ndarray
        0-based compact labels.
    nscene : int
        Number of scenes.
    """
    labs = np.unique(labels, return_inverse=True)[1]
    if labs.size == 0:
        return labs, 0
    cap = float(max_extent)
    next_label = int(labs.max()) + 1
    stack = list(np.unique(labs))
    n_split = 0
    while stack:
        c = stack.pop()
        memb = np.nonzero(labs == c)[0]
        # a single template is its own floor: its stamp sets the extent and no
        # split can shrink it
        if memb.size < 2:
            continue
        xs, ys = x[memb], y[memb]
        dx, dy = float(xs.max() - xs.min()), float(ys.max() - ys.min())
        if max(dx, dy) <= cap:
            continue
        v = xs if dx >= dy else ys
        # memb.size // 2 is >= 1 and < memb.size for size >= 2, so every split
        # strictly shrinks both pieces and the recursion terminates
        half = memb[np.argsort(v, kind="stable")[: memb.size // 2]]
        labs[half] = next_label
        stack.extend((c, next_label))
        next_label += 1
        n_split += 1
    uniq, inv = np.unique(labs, return_inverse=True)
    if n_split:
        logger.debug(
            "[scenes] spatial split: %d bisection(s) at max_extent=%g px, "
            "%d scenes", n_split, cap, int(uniq.size),
        )
    return inv, int(uniq.size)


def merge_small_scenes(
    labels: np.ndarray,
    templates: list[Template],
    bright_mask: np.ndarray,
    *,
    order: int = 1,
    minimum_bright: int = 10,
    max_merge_radius: float = np.inf,  # pixels
    max_size: int | None = None,
    max_iter: int = 64,
) -> tuple[np.ndarray, int]:
    """
    Merge scenes below the bright threshold into their nearest scene.
    Uses Shapely 2.x STRtree.query_nearest (bulk) and unions all pairs per round.
    Returns (1-based labels, n_scenes).

    ``max_size`` caps the merged scene, in templates. Without it the cap that
    :func:`build_scene_tree_from_normal` applies is only advisory: it splits
    oversized components, and then this pass merges them straight back past the
    limit chasing ``minimum_bright``. A MINERVA UDS run configured with
    ``scene_max_size=800`` produced a 1718-template scene that way. The cap
    wins over ``minimum_bright``: a scene that cannot merge without breaching
    it is left short of anchors rather than grown without bound, because the
    solve cost is quadratic in the scene size (the joint path's Schur
    complement is dense).

    ``max_merge_radius`` does double duty, and both duties are the same limit:
    it bounds how far an underfilled scene looks for a partner, and it caps the
    merged scene's longer bounding-box side. The second is what
    :func:`_split_oversized_spatial` enforces on the split side, and without it
    here two compact scenes would merge into one long thin scene and undo that
    pass, exactly as merging used to undo ``max_size``. A centroid-distance
    bound alone does not give it: merging a scene already 3000 px wide with a
    neighbour 900 px away leaves a scene wider still.
    """

    # Work with compact 0..K-1 labels for bincounts
    labs = np.unique(labels, return_inverse=True)[1]

    # Per-template positions & bright flags
    x = np.array([t.position_original[0] for t in templates], dtype=float)
    y = np.array([t.position_original[1] for t in templates], dtype=float)
    b = bright_mask.astype(np.int64)

    for _ in range(max_iter):
        counts = np.bincount(labs)
        K = counts.size
        if K <= 1:
            break

        valid = counts > 0
        ids = np.nonzero(valid)[0]
        if ids.size <= 1:
            break

        # Per-scene aggregates
        sumx = np.bincount(labs, weights=x, minlength=K)
        sumy = np.bincount(labs, weights=y, minlength=K)
        nbright = np.bincount(labs, weights=b, minlength=K).astype(int)

        cx = np.full(K, np.nan, dtype=float)
        cy = np.full(K, np.nan, dtype=float)
        cx[valid] = sumx[valid] / counts[valid]
        cy[valid] = sumy[valid] / counts[valid]

        under = np.where((nbright < minimum_bright) & valid)[0]
        if under.size == 0:
            break

        # Build STRtree over centroids of valid scenes (targets)
        pts = [Point(float(cx[i]), float(cy[i])) for i in ids]
        tree = STRtree(pts)

        # Query nearest for each underfilled scene (sources)
        q_pts = [Point(float(cx[i]), float(cy[i])) for i in under]

        if np.isfinite(max_merge_radius):
            pair_idx, _ = tree.query_nearest(
                q_pts,
                exclusive=True,
                return_distance=True,
                max_distance=float(max_merge_radius),
            )
            if pair_idx.size == 0:
                break
        else:
            pair_idx, _ = tree.query_nearest(q_pts, exclusive=True, return_distance=True)

        # Map query indices back to scene ids in [0..K-1]
        src = under[pair_idx[0].astype(int)]
        dst = ids[pair_idx[1].astype(int)]

        # Remove any accidental self-pairs (shouldn’t happen with exclusive=True)
        m = src != dst
        if not np.any(m):
            break
        src = src[m]
        dst = dst[m]

        # -------- union all pairs in one go (prevents A↔B label swaps) -------
        parent = np.arange(K, dtype=int)
        # running membership per root, so the cap is tested against the scene
        # as it grows within this round, not against the pre-merge pair
        size = counts.copy()
        cap = np.inf if max_size is None else int(max_size)
        # running bbox per root, for the same reason as `size`: a chain of
        # merges within one round must be tested against the scene it is
        # building, not against each pair in isolation
        cap_ext = float(max_merge_radius)
        bx0 = np.full(K, np.inf); bx1 = np.full(K, -np.inf)
        by0 = np.full(K, np.inf); by1 = np.full(K, -np.inf)
        np.minimum.at(bx0, labs, x); np.maximum.at(bx1, labs, x)
        np.minimum.at(by0, labs, y); np.maximum.at(by1, labs, y)

        def find(a: int) -> int:
            # path compression
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        merged, blocked = 0, 0
        for u, v in zip(src, dst):
            ru, rv = find(u), find(v)
            if ru == rv:
                continue
            if size[ru] + size[rv] > cap:
                blocked += 1
                continue
            ux0, ux1 = min(bx0[ru], bx0[rv]), max(bx1[ru], bx1[rv])
            uy0, uy1 = min(by0[ru], by0[rv]), max(by1[ru], by1[rv])
            if max(ux1 - ux0, uy1 - uy0) > cap_ext:
                blocked += 1
                continue
            # union by simple heuristic: attach smaller index to larger
            if ru < rv:
                parent[ru] = rv
                size[rv] += size[ru]
                bx0[rv], bx1[rv], by0[rv], by1[rv] = ux0, ux1, uy0, uy1
            else:
                parent[rv] = ru
                size[ru] += size[rv]
                bx0[ru], bx1[ru], by0[ru], by1[ru] = ux0, ux1, uy0, uy1
            merged += 1

        if merged == 0:
            # nothing moved, so the centroids that produced these pairs will
            # not move either and no later round can do better
            if blocked:
                logger.info(
                    "[scenes] %d underfilled scene(s) left unmerged: a merge "
                    "with the nearest scene would exceed max_size=%s or "
                    "max_merge_radius=%g px in extent (no other is tried)",
                    len(under),
                    "none" if max_size is None else int(cap),
                    cap_ext,
                )
            break

        # Relabel all members by representative
        labs = np.fromiter((find(int(li)) for li in labs), dtype=int, count=labs.size)

        # loop: recompute aggregates on merged labels

    # Final compact relabel to 1..K (1-based)
    uniq, inv = np.unique(labs, return_inverse=True)
    new_labs = (inv + 1).astype(int)
    return new_labs, int(uniq.size)


def make_scene_basis(
    templates: List[Template],
    bright: np.ndarray,
    order: int = 1,
) -> tuple[
    List[Optional[np.ndarray]],
    tuple[float, float],  # center (x0, y0)
    tuple[float, float],  # scales (Sx, Sy)
]:
    """
    Build per-template polynomial bases for a *single* scene.

    Parameters
    ----------
    templates : list[Template]
        Templates belonging to one scene, in scene-local order.
    bright : (n,) bool array
        Bright mask aligned to `templates`. Only bright members get a basis.
    order : int
        Chebyshev polynomial order.

    Returns
    -------
    basis : list[Optional[np.ndarray]]
        For each template, either a basis vector (bright) or None (faint).
    center : (x0, y0)
        Scene center used for normalization.
    scales : (Sx, Sy)
        Half-range scales used to map positions roughly to [-1, 1].
    """
    bright = np.asarray(bright, dtype=bool)
    n = len(templates)
    basis: List[Optional[np.ndarray]] = [None] * n
    if n == 0:
        return basis, (0.0, 0.0), (1.0, 1.0)

    xs = np.array([t.position_original[0] for t in templates], dtype=float)
    ys = np.array([t.position_original[1] for t in templates], dtype=float)

    use = np.nonzero(bright)[0]
    if use.size == 0:
        # Fall back to all members if no brights in the scene
        use = np.arange(n)

    x0 = float(xs[use].mean())
    y0 = float(ys[use].mean())

    # Half-range scaling with a small pad, guard for degeneracy
    def _half_range(a):
        if a.size == 0:
            return 1.0
        return 0.5 * float(a.max() - a.min())

    Sx = max(1.0, 1.05 * _half_range(xs[use]))
    Sy = max(1.0, 1.05 * _half_range(ys[use]))

    for i in range(n):
        if not bright[i]:
            continue
        u = (xs[i] - x0) / Sx
        v = (ys[i] - y0) / Sy
        basis[i] = cheb_basis(u, v, order)

    return basis, (x0, y0), (Sx, Sy)


import numpy as np
import scipy.sparse as sp
from typing import List, Optional, Tuple
from .templates import Template
from .astrometry import cheb_basis


def _scene_residual(
    templates: Sequence[Template],
    image: np.ndarray,
    flux: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    """Residual of ``image`` after ``flux``-scaled templates, over their union.

    Parameters
    ----------
    templates
        Scene members, in scene-local order.
    image
        Full-frame band image.
    flux
        Per-template amplitudes aligned to ``templates``.

    Returns
    -------
    tuple
        ``(resid, y0, x0)``: the residual on the union footprint of the
        templates, and the origin of that footprint in image coordinates. The
        union is taken over ``slices_original``, the same convention
        :func:`assemble_scene_system_AB` uses for its derivative buffers.
    """
    y0 = min(t.slices_original[0].start for t in templates)
    y1 = max(t.slices_original[0].stop for t in templates)
    x0 = min(t.slices_original[1].start for t in templates)
    x1 = max(t.slices_original[1].stop for t in templates)

    resid = np.array(image[y0:y1, x0:x1], dtype=float, copy=True)
    for t, f in zip(templates, flux):
        so = t.slices_original
        sl = (
            slice(so[0].start - y0, so[0].stop - y0),
            slice(so[1].start - x0, so[1].stop - x0),
        )
        resid[sl] -= float(f) * t.data[t.slices_cutout]
    return resid, y0, x0


def _local_slice(
    outer: tuple[slice, slice], inner: tuple[slice, slice]
) -> tuple[slice, slice]:
    """``inner`` re-expressed as offsets into an array laid out over ``outer``.

    Both are slices in image coordinates and ``inner`` must lie inside
    ``outer``, which is what :func:`~mophongo.scene_fitter._slice_intersection`
    guarantees for the intersections it returns.
    """
    return (
        slice(inner[0].start - outer[0].start, inner[0].stop - outer[0].start),
        slice(inner[1].start - outer[1].start, inner[1].stop - outer[1].start),
    )


def measure_anchor_shifts(
    templates: Sequence[Template],
    resid: np.ndarray,
    weights: np.ndarray,
    origin: tuple[int, int],
    bright_idx: Sequence[int],
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-anchor implied shift, information and misfit, from one residual.

    Each anchor is given a private displacement and flux correction and fitted
    on its own footprint against ``resid``, by least squares on the three
    columns :math:`(T_i, -\\partial_x T_i, -\\partial_y T_i)`. That is a
    3x3 normal system per anchor, and it yields everything the robust
    weighting needs:

    * ``eps`` -- the displacement that anchor's residual implies,
    * ``info`` -- its Fisher information, marginalized over the anchor's own
      flux (the 2x2 Schur complement of the flux row), so a source whose
      template is nearly degenerate with its own gradient is correctly
      reported as uninformative,
    * ``chi2_red`` -- what is *left* of the residual once that displacement and
      flux correction are removed. This is the discriminator between a source
      that has moved and one whose template is simply wrong: a pure
      displacement lives entirely in the span of the two gradient columns, so
      projecting them out leaves noise, while a colour gradient leaves
      structure behind.

    The residual to pass is the **flux-only** one. The shift block's effective
    right-hand side after eliminating the fluxes is exactly
    :math:`B^\\top W (d - A\\hat\\alpha_0)`, so measuring against that residual
    is what the joint solve itself responds to, not an approximation of it.

    The local system is **conditional on the anchor's neighbourhood**, which
    is what makes the estimate usable in a blend. It holds a flux column for
    every template overlapping the anchor, and a free displacement for every
    overlapping template that is itself an anchor, fitted over their union
    footprint so each of those parameters is constrained by all of its own
    pixels. Neither addition is a refinement; each is the difference between a
    right and a wrong answer, and both were measured:

    * **A neighbour's free flux.** The residual arrives with the fluxes already
      fitted, and a neighbour to one side absorbs part of a dipole by adjusting
      its brightness. Projecting out only the anchor's own flux left that
      absorption in place: a bright anchor with a faint blended neighbour read
      0.095 px against a true 0.20 -- half its shift, in the blend direction,
      with no misfit to show for it -- while its isolated twin read 0.20
      exactly.
    * **A neighbouring anchor's free shift.** Two overlapping sources that have
      both moved leave overlapping dipoles. Holding the neighbour's shift at
      zero split them badly: a pair at 6 px read 0.089 and 0.039 px against a
      true 0.20, both low, both agreeing with each other, and both carrying
      more information than the honest anchors they disagreed with. With the
      neighbour's displacement free, 0.171 and 0.151.

    The numerator ``<G_i, w, r0>`` is right in every version; it is the
    information divided by that has to be marginalized over everything local
    and free.

    The local system is assembled from slice intersections, and its entries
    are cached across anchors. Both are bookkeeping, not approximations: a
    column is zero off its own template's slice, so integrating it over the
    neighbourhood's union footprint adds only zeros, and ``<c_p, w, c_q>``
    depends on the two columns and the weight map rather than on whose system
    it is part of. What that avoids is a cost of ``ncol^2 / 2`` products over
    the whole footprint per anchor, for columns each supported on one stamp;
    on a 920-template scene at MINERVA density it is the difference between
    1.3 s and 0.2 s (``scratch/bench_anchor_shifts.py``).

    Two approximations remain, both bounded by construction. Neighbours of
    neighbours are not included, and the union footprint stands in for the
    global flux constraint. What survives of them is smaller than the anchor's
    own reported uncertainty, which is the property that matters -- a residual
    bias inside the error bar cannot make a blend look like a liar. A
    non-anchor that has itself moved is not modelled anywhere, by design, so
    its dipole lands in ``chi2_red``: the anchor's stamp genuinely no longer
    explains its own footprint.

    Parameters
    ----------
    templates
        Scene members, in scene-local order.
    resid
        Flux-only residual on the union footprint, from :func:`_scene_residual`.
    weights
        Full-frame inverse-variance weights.
    origin
        ``(y0, x0)`` of ``resid`` in image coordinates.
    bright_idx
        Scene-local indices of the anchors to measure. Other entries come back
        as ``nan`` shift, zero information.
    alpha
        Per-template flux seed, aligned to ``templates``. It sets the amplitude
        of the gradient columns, so it must be the same seed the blocks will be
        built with, or the weights will not correspond to the information the
        blocks carry.

    Returns
    -------
    tuple
        ``(eps, info, chi2_red)`` of shapes ``(n, 2)``, ``(n,)``, ``(n,)``.
    """
    n = len(templates)
    y0, x0 = origin
    eps = np.full((n, 2), np.nan, dtype=float)
    info = np.zeros(n, dtype=float)
    chi2_red = np.full(n, np.nan, dtype=float)

    slices = [t.slices_original for t in templates]
    anchors = {int(k) for k in bright_idx}

    # A column is a key ``(template, kind)``: FLUX is the template itself, GX
    # and GY its negated gradients. Nothing is ever laid out on the union
    # footprint, because a column is zero everywhere off its own template's
    # slice -- so every inner product below runs over the intersection of two
    # slices, and a pair that does not overlap is zero without being touched.
    #
    # The keys are what makes the cache possible as well. ``<c_p, W, c_q>``
    # depends on the two columns and the weight map, not on which anchor's
    # system it appears in, and neighbouring anchors share most of their
    # neighbourhoods -- so a scene's anchors share most of their entries.
    FLUX, GX, GY = 0, 1, 2
    grads: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}

    def _col(key: tuple[int, int]) -> np.ndarray | None:
        """Column ``key`` over its own template's slice, or None if degenerate."""
        j, kind = key
        t = templates[j]
        if kind == FLUX:
            return t.data[t.slices_cutout]
        if j not in grads:
            if t.data.shape[0] < 2 or t.data.shape[1] < 2:
                grads[j] = None
            else:
                gx_j, gy_j = t.gradients()
                sc_j = t.slices_cutout
                grads[j] = (-gx_j[sc_j], -gy_j[sc_j])
        g = grads[j]
        return None if g is None else g[kind - GX]

    gram: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
    rhs: dict[tuple[int, int], float] = {}

    def _gram(ka: tuple[int, int], kb: tuple[int, int]) -> float:
        key = (ka, kb) if ka <= kb else (kb, ka)
        if key in gram:
            return gram[key]
        ja, jb = key[0][0], key[1][0]
        inter = _slice_intersection(slices[ja], slices[jb])
        if inter is None:
            val = 0.0
        else:
            # float64 on the left so the products are taken in float64 whatever
            # the stamps are stored as, which is what the padded buffers this
            # replaced did by construction.
            ca = np.asarray(_col(key[0])[_local_slice(slices[ja], inter)], dtype=float)
            cb = _col(key[1])[_local_slice(slices[jb], inter)]
            val = float(np.sum(ca * weights[inter] * cb))
        gram[key] = val
        return val

    def _rhs(key: tuple[int, int]) -> float:
        if key in rhs:
            return rhs[key]
        sl = slices[key[0]]
        r = resid[
            sl[0].start - y0 : sl[0].stop - y0, sl[1].start - x0 : sl[1].stop - x0
        ]
        c = np.asarray(_col(key), dtype=float)
        rhs[key] = float(np.sum(c * weights[sl] * r))
        return rhs[key]

    for i in bright_idx:
        i = int(i)
        a = float(alpha[i])
        if not np.isfinite(a) or a == 0.0:
            continue
        if _col((i, GX)) is None:
            continue

        # Every template overlapping this anchor joins the local fit, so each
        # one's flux is constrained by all of its own pixels rather than only
        # the part under the anchor.
        si = slices[i]
        nb = [
            j
            for j, sj in enumerate(slices)
            if sj[0].start < si[0].stop
            and si[0].start < sj[0].stop
            and sj[1].start < si[1].stop
            and si[1].start < sj[1].stop
        ]
        # Columns: a flux for every overlapping template, then a free
        # displacement for every overlapping *anchor*, with this anchor's own
        # pair last so its conditional block is the trailing 2x2.
        cols: list[tuple[int, int]] = [(j, FLUX) for j in nb]
        for k in nb:
            if k in anchors and k != i and _col((k, GX)) is not None:
                cols += [(k, GX), (k, GY)]
        cols += [(i, GX), (i, GY)]

        ncol = len(cols)
        nrest = ncol - 2
        M = np.empty((ncol, ncol), dtype=float)
        s = np.empty(ncol, dtype=float)
        for p_ in range(ncol):
            s[p_] = _rhs(cols[p_])
            for q_ in range(p_, ncol):
                M[p_, q_] = M[q_, p_] = _gram(cols[p_], cols[q_])

        # A rank-deficient local system (flat template, all-zero weights, two
        # anchors so blended their displacements are indistinguishable) carries
        # no usable positional information; leave it at info = 0 for the caller
        # to drop.
        try:
            theta = np.linalg.solve(M, s)
            rest_inv = np.linalg.solve(M[:nrest, :nrest], M[:nrest, nrest:])
        except np.linalg.LinAlgError:
            continue
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(rest_inv))):
            continue

        schur = M[nrest:, nrest:] - M[nrest:, :nrest] @ rest_inv
        iso = 0.5 * (schur[0, 0] + schur[1, 1])
        if not (iso > 0):
            continue

        eps[i] = theta[nrest:] / a
        info[i] = a**2 * iso

        # Misfit is judged on the anchor's own stamp, not on the whole local
        # footprint: the question is whether *this* template fits, and a
        # neighbour's problems should not be charged to it. So the model is
        # only ever built there.
        model = np.zeros(
            (si[0].stop - si[0].start, si[1].stop - si[1].start), dtype=float
        )
        for key, th in zip(cols, theta):
            inter = _slice_intersection(si, slices[key[0]])
            if inter is None:
                continue
            model[_local_slice(si, inter)] += (
                th * _col(key)[_local_slice(slices[key[0]], inter)]
            )
        w_own = np.asarray(weights[si], dtype=float)
        dof = int(np.count_nonzero(w_own > 0)) - ncol
        if dof > 0:
            left = resid[
                si[0].start - y0 : si[0].stop - y0, si[1].start - x0 : si[1].stop - x0
            ] - model
            chi2_red[i] = float(np.sum(left * w_own * left)) / dof

    return eps, info, chi2_red


def assemble_scene_system_AB(
    templates: List[Template],
    image: np.ndarray,
    weights: np.ndarray,
    basis_vals: List[Optional[np.ndarray]],
    *,
    alpha0: np.ndarray | float | None,  # per-template flux (unwhitened), scene-local
    order: int = 1,
    include_y: bool = True,
    leverage_cap: float | None = None,
    anchor_weights: np.ndarray | None = None,
) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """
    Build the (A,B) coupling blocks and beta RHS for a *single scene*.

    These are the exact normal-equation blocks of the linearized joint
    design (``docs/fitting.md``). Writing the shift field as
    :math:`\\delta x_i = S_i \\cdot \\beta^x`, the model is

    .. math::
        m = \\sum_i \\alpha_i
            [T_i - (S_i \\beta^x) \\partial_x T_i - (S_i \\beta^y) \\partial_y T_i]

    so the design columns are :math:`A_j = T_j` for the fluxes and
    :math:`B_k = -\\sum_i \\alpha_i S_{ik} \\nabla T_i` for the shift
    coefficients, and the blocks are :math:`A^\\top W B`,
    :math:`B^\\top W B` and :math:`B^\\top W d`.

    Each :math:`B_k` sums over *every* bright anchor in the scene, so the
    blocks retain the cross-template terms: a flux row couples to gradients
    of its neighbours, distinct anchors couple to each other, and the x-y
    block is populated. Accumulating only each template's own products
    instead is exact for isolated anchors but, in a blend, mistakes the
    residual dipole of an overlapping neighbour for a shift.

    Parameters
    ----------
    templates
        Templates belonging to this scene (scene-local order).
    image, weights
        Full image and weight arrays (same shape); slicing is done per-template.
    basis_vals
        List aligned to `templates`; element i is either a basis vector (bright)
        or None (faint) for template i.
    alpha0
        Scene-local unwhitened flux seed(s). Can be:
          - array-like of shape (n_scene,)
          - scalar (broadcast to all)
          - None (treated as zeros)
    order
        Chebyshev polynomial order for the shift basis (only used for nB sizing).
    include_y
        If True, include ∂/∂y block (else only ∂/∂x).
    leverage_cap
        Quantile in (0, 1] at which to cap each anchor's leverage, or None
        to leave the weights alone.

        An anchor's information is ``I_i = a_i^2 <Gx,w,Gx>``, so leverage
        grows as flux squared and one bright source can carry a scene on its
        own. That is a problem when the source is extended with an asymmetric
        colour gradient: its residual is a dipole aligned with the template
        gradient, formally indistinguishable from a shift. Capping at
        ``I_cap = quantile(I, leverage_cap)`` scales that anchor down by
        ``wl_i = min(1, I_cap / I_i)`` while leaving the shift it implies
        untouched -- it still says what it says, it just counts less.

        The cap is a weight on the shift equations, not a rescaling of the
        anchor, so it enters the blocks at two different powers. ``AB`` and
        ``bB`` are linear in a derivative column and take ``wl_i``; ``BB`` is
        quadratic and takes ``sqrt(wl_i wl_j)``, which leaves ``wl_i`` on the
        diagonal. That is what keeps the implied shift
        ``dx_i = -bB_i / BB_ii`` invariant under capping, and it reduces to
        scaling that source's pixel weights exactly when nothing overlaps.
        The flux block is not touched, so photometry is unchanged.

        Note what this does *not* do: it cannot tell which anchor is wrong,
        so it clips the brightest, which are often the best anchors, and it
        does nothing in a scene whose offender is the only bright member.
        ``anchor_weights`` is the measured alternative.
    anchor_weights
        Per-template multiplier on the same leverage weight, or None. This is
        where :func:`mophongo.astrom_robust.robust_anchor_weights` delivers its
        verdict: an anchor that disagrees with the field its neighbours define,
        or whose own stamp does not fit once it is allowed to move, arrives
        here scaled down or at zero.

        Entries at exactly zero drop the anchor from the derivative columns
        altogether, which is both cheaper (it no longer enlarges the dense
        buffers below) and cleaner. The two-power split above is exact for the
        shift-only block, but the flux-marginalization term ``AB^T A^-1 AB``
        ends up scaled as ``c_i c_j`` where the information it corrects scales
        as ``sqrt(c_i c_j)``; one ``AB`` matrix cannot satisfy both. The
        mismatch is worst at intermediate weights and vanishes identically at
        ``c_i = 0``, where the anchor becomes exactly equivalent to one that
        was never bright.

    Returns
    -------
    AB : csr_matrix (nA, nB)
    BB : csr_matrix (nB, nB)
    bB : ndarray (nB,)
    """
    nA = len(templates)
    if nA == 0:
        return sp.csr_matrix((0, 0)), sp.csr_matrix((0, 0)), np.zeros(0, float)

    # Determine if the scene has enough bright members to solve for shifts.
    # One anchor is enough: it contributes two constraints (dx and dy), which
    # exactly determines the default order-0 basis. Higher orders are
    # underdetermined by a single anchor and lean on the shift-block ridge
    # (FitConfig.astrom_reg, 1e-4 of the diagonal scale), which pulls the
    # unconstrained coefficients to zero rather than letting them run.
    bright_idx = [i for i, S in enumerate(basis_vals) if S is not None]

    # A robustly rejected anchor is dropped here rather than carried at zero
    # weight: it would otherwise still enlarge the dense derivative buffers
    # below while contributing nothing to them.
    aw = None
    if anchor_weights is not None:
        aw = np.clip(np.asarray(anchor_weights, dtype=float), 0.0, 1.0)
        if aw.shape != (nA,):
            raise ValueError(
                f"anchor_weights must have shape ({nA},), got {aw.shape}"
            )
        n_before = len(bright_idx)
        bright_idx = [i for i in bright_idx if aw[i] > 0]
        if len(bright_idx) < n_before:
            logger.debug(
                "[scenes] %d of %d anchor(s) dropped by anchor_weights",
                n_before - len(bright_idx), n_before,
            )

    has_shift = len(bright_idx) >= 1
    if not has_shift:
        return sp.csr_matrix((nA, 0)), sp.csr_matrix((0, 0)), np.zeros(0, float)

    p = len(cheb_basis(0.0, 0.0, order))
    nB = p * (2 if include_y else 1)

    bB = np.zeros(nB, dtype=float)

    # Normalize/validate alpha0 → scene-local array
    if alpha0 is None:
        a = np.zeros(nA, dtype=float)
    elif np.isscalar(alpha0):
        a = np.full(nA, float(alpha0), dtype=float)
    else:
        a = np.asarray(alpha0, dtype=float)
        if a.shape != (nA,):
            raise ValueError(f"alpha0 must have shape ({nA},), got {a.shape}")

    # Cache gradients per local index
    grad_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _gx_gy_for(i_local: int) -> tuple[np.ndarray, np.ndarray]:
        if i_local not in grad_cache:
            shape = templates[i_local].data.shape
            if shape[0] < 2 or shape[1] < 2:
                gx, gy = np.zeros(shape), np.zeros(shape)
            else:
                gx, gy = templates[i_local].gradients()
            grad_cache[i_local] = (gx, gy)
        return grad_cache[i_local]

    # Per-anchor leverage, known before any solve: it depends on the
    # template, its flux seed and the weight map, not on the residual. So
    # the cap is a single pass here, unlike an IRLS scheme which has to see
    # the fit first.
    lev_w = np.ones(nA, dtype=float)
    if leverage_cap is not None and 0 < float(leverage_cap) <= 1:
        info = np.zeros(nA, dtype=float)
        for row in bright_idx:
            ti = templates[row]
            w = weights[ti.slices_original]
            Gx, Gy = _gx_gy_for(row)
            gxc = Gx[ti.slices_cutout]
            iso = float(np.sum(gxc * w * gxc))
            if include_y:
                gyc = Gy[ti.slices_cutout]
                iso = 0.5 * (iso + float(np.sum(gyc * w * gyc)))
            info[row] = a[row] ** 2 * iso
        pos = info[info > 0]
        if pos.size:
            cap = float(np.quantile(pos, float(leverage_cap)))
            if cap > 0:
                over = info > cap
                lev_w[over] = cap / info[over]
                if over.any():
                    logger.debug(
                        "[scenes] leverage cap q=%.2f: %d of %d anchor(s) "
                        "clipped, min weight %.3g",
                        float(leverage_cap), int(over.sum()), len(bright_idx),
                        float(lev_w[over].min()),
                    )

    # The measured weight composes with the quantile cap: the cap bounds
    # leverage before any residual is seen, the measured weight acts on
    # disagreement after. They fail in different places, so neither subsumes
    # the other.
    if aw is not None:
        lev_w = lev_w * aw

    # Scene-wide derivative columns B_k = sum_i (-a_i S_ik) grad(T_i),
    # accumulated over the union footprint of the bright anchors. Faint
    # members contribute no column of their own but still couple to these
    # through their AB row. Two weightings are carried so the leverage cap
    # keeps its per-anchor meaning (see `leverage_cap` above): `Bq` holds
    # sqrt(wl_i) and builds BB, `Bl` holds wl_i and builds AB and bB. They
    # are the same array unless some anchor is actually capped.
    y0 = min(templates[i].slices_original[0].start for i in bright_idx)
    y1 = max(templates[i].slices_original[0].stop for i in bright_idx)
    x0 = min(templates[i].slices_original[1].start for i in bright_idx)
    x1 = max(templates[i].slices_original[1].stop for i in bright_idx)
    logger.debug(
        "[scenes] shift columns: %d x (%d, %d) buffer, %.1f MB",
        nB, y1 - y0, x1 - x0, nB * (y1 - y0) * (x1 - x0) * 8 / 1e6,
    )

    Bq = np.zeros((nB, y1 - y0, x1 - x0), dtype=float)
    capped = bool(np.any(lev_w[bright_idx] < 1.0))
    Bl = np.zeros_like(Bq) if capped else Bq

    for i in bright_idx:
        ti = templates[i]
        Si = basis_vals[i]
        Gx, Gy = _gx_gy_for(i)
        gx = Gx[ti.slices_cutout]
        gy = Gy[ti.slices_cutout] if include_y else None
        sl = (
            slice(ti.slices_original[0].start - y0, ti.slices_original[0].stop - y0),
            slice(ti.slices_original[1].start - x0, ti.slices_original[1].stop - x0),
        )
        cq = -float(a[i]) * np.sqrt(lev_w[i])
        cl = -float(a[i]) * lev_w[i]
        for k in range(p):
            Bq[k][sl] += (cq * Si[k]) * gx
            if include_y:
                Bq[p + k][sl] += (cq * Si[k]) * gy
        if capped:
            for k in range(p):
                Bl[k][sl] += (cl * Si[k]) * gx
                if include_y:
                    Bl[p + k][sl] += (cl * Si[k]) * gy

    wbuf = weights[y0:y1, x0:x1]
    dbuf = image[y0:y1, x0:x1]

    # BB = B^T W B (cross-anchor and x-y terms included), bB = B^T W d
    BB = np.empty((nB, nB), dtype=float)
    for k in range(nB):
        bw = Bq[k] * wbuf
        for m in range(k, nB):
            BB[k, m] = BB[m, k] = float(np.sum(bw * Bq[m]))
        bB[k] = float(np.sum(Bl[k] * wbuf * dbuf))

    # AB = A^T W B, one row per template: a faint member's row is simply its
    # overlap with the anchors' derivative columns.
    AB = np.zeros((nA, nB), dtype=float)
    for row, tj in enumerate(templates):
        so = tj.slices_original
        ya, yb = max(so[0].start, y0), min(so[0].stop, y1)
        xa, xb = max(so[1].start, x0), min(so[1].stop, x1)
        if ya >= yb or xa >= xb:
            continue  # no overlap with any anchor
        sc = tj.slices_cutout
        tsl = (
            slice(sc[0].start + ya - so[0].start, sc[0].start + yb - so[0].start),
            slice(sc[1].start + xa - so[1].start, sc[1].start + xb - so[1].start),
        )
        tw = tj.data[tsl] * weights[ya:yb, xa:xb]
        bsl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
        for k in range(nB):
            AB[row, k] = float(np.sum(tw * Bl[k][bsl]))

    return sp.csr_matrix(AB), sp.csr_matrix(BB), bB


def generate_scenes(
    templates: Sequence[Template],
    image: np.ndarray,
    weight: np.ndarray | None = None,
    *,
    coupling_thresh: float = 0.01,
    max_size: int | None = None,
    astrom_minimum_snr: float = 7.0,
    isolation_thresh: float = 0.0,
    minimum_bright: int | None = None,
    max_merge_radius: float = np.inf,
    exclude_stars: bool = False,
    isolate_saturated: bool = True,
    normal: tuple[sp.csr_matrix, np.ndarray] | None = None,
) -> tuple[List["Scene"], np.ndarray]:
    """
    Partition templates into independent Scenes using normal-equation couplings.

    Steps:
      1) build (ATA, ATb) from templates, image, weight
      2) build_scene_tree_from_normal(ATA, ATb, coupling_thresh)
      2b) _split_oversized_spatial(labels, x, y, max_extent), if asked
      3) merge_small_scenes(labels, templates, bright_mask, order, max_merge_radius)
      4) create Scene objects with:
           - subset of templates
           - per-scene ATA, ATb blocks
           - links to image, weight

    Parameters
    ----------
    templates : Sequence[Template]
        Templates to partition.
    image : np.ndarray
        Fit image.
    weight : np.ndarray, optional
        Inverse-variance weights; ``None`` means unit weights.
    coupling_thresh : float
        Passed to :func:`build_scene_tree_from_normal`. The pipeline passes
        ``FitConfig.scene_coupling_thresh`` (default ``1e-3``).
    max_size : int, optional
        Soft per-scene template cap (pipeline passes
        ``FitConfig.scene_max_size``, default 800).
    astrom_minimum_snr : float
        Bright-anchor cut on the SNR proxy ``b_i / sqrt(A_ii)``.
    isolation_thresh : float
        If positive, a template only counts as a bright anchor when its own
        flux dominance within its footprint (self flux over self plus
        neighbor flux, from the full-field normal matrix) meets this
        fraction.
    minimum_bright : int, optional
        Minimum bright anchors per scene, forwarded to
        :func:`merge_small_scenes`. The pipeline passes
        ``FitConfig.scene_minimum_anchors``; the ``None`` default means 0,
        which merges nothing.
    max_merge_radius : float
        The scene length scale in pixels (pipeline passes
        ``FitConfig.scene_max_merge_radius``, 1500 px). One limit, read three
        ways: a scene wider than this is bisected by
        :func:`_split_oversized_spatial`, an underfilled scene looks no further
        than this for a merge partner, and a merge that would leave the scene
        wider than this is refused. ``np.inf`` disables all three, which is the
        behaviour before 2026-08-13.
    exclude_stars : bool
        Remove templates with ``is_star`` set from the bright-anchor mask.
    isolate_saturated : bool
        Move saturated/repaired templates into singleton scenes. Their PSF
        wings extend far beyond their segment and would corrupt the flux
        solution of every neighbor caught in the same coupling graph.
    normal : tuple, optional
        ``(ATA, ATb)`` of all templates, if the caller has built it already.

    Returns
    -------
    scenes : list[Scene]
        Scene objects with per-scene A/b attached as attributes (scene.A, scene.b).
    labels : ndarray (n_templates,)
        1-based scene labels for each template (after merge).
    """
    import numpy as np
    import scipy.sparse as sp
    from .scene_fitter import build_normal as build_normal_tree

    if len(templates) == 0:
        return [], np.zeros(0, dtype=int)
    if minimum_bright is None:
        minimum_bright = 0
    if weight is None:
        weight = np.ones_like(image, dtype=np.float32)

    # 1) Normal matrix from templates
    ATA, ATb = normal or build_normal_tree(list(templates), image, weight)[:2]  # csr, (n,)

    # 1b) Saturated templates are held out of the partitioning entirely.
    # A saturated star's wings couple to everything under them, so leaving
    # it in the graph glues its neighbours into one huge scene and then the
    # star is pulled back out again, leaving that scene shaped by a member
    # it no longer has. Partition the rest on its own, and give the star's
    # fragments their own scene afterwards.
    sat_mask = (
        np.asarray([bool(getattr(t, "is_saturated", False)) for t in templates], dtype=bool)
        if isolate_saturated
        else np.zeros(len(templates), dtype=bool)
    )
    keep = np.where(~sat_mask)[0]

    # 2) Initial scene labels from normal-equation couplings
    ATA_k = ATA[keep[:, None], keep].tocsr() if sat_mask.any() else ATA
    ATb_k = ATb[keep] if sat_mask.any() else ATb
    labels0_k, _ = build_scene_tree_from_normal(
        ATA_k, ATb_k, coupling_thresh=coupling_thresh, max_size=max_size,
        return_0_based=False,
    )

    # 2b) The count cap above leaves a scene's shape free, so bound the extent
    # too, at the same length scale the merge pass uses. Positions come from
    # the templates, which is why this cannot live inside
    # build_scene_tree_from_normal: that function sees only ATA/ATb.
    if np.isfinite(max_merge_radius):
        xk = np.array([templates[i].position_original[0] for i in keep], dtype=float)
        yk = np.array([templates[i].position_original[1] for i in keep], dtype=float)
        n_before = int(np.unique(labels0_k).size)
        labels0_k, n_after = _split_oversized_spatial(
            labels0_k, xk, yk, float(max_merge_radius)
        )
        labels0_k = labels0_k + 1  # back to 1-based, as the merge pass expects
        if n_after != n_before:
            logger.info(
                "[scenes] spatial split at max_merge_radius=%g px: "
                "%d -> %d scene(s)",
                float(max_merge_radius), n_before, n_after,
            )

    # 3) Merge scenes that are too small in terms of "bright" members
    #    SNR proxy: snr_i ≈ b_i / sqrt(diag(A)_i)
    d = np.asarray(ATA.diagonal(), dtype=float)
    snr_proxy = np.divide(
        ATb, np.sqrt(np.maximum(d, 1e-12)), out=np.zeros_like(ATb, dtype=float), where=d > 0
    )
    bright_mask = np.asarray(snr_proxy > float(astrom_minimum_snr), dtype=bool)
    if exclude_stars:
        bright_mask &= ~np.array([t.is_star for t in templates], dtype=bool)
    isolated = np.ones(len(templates), dtype=bool)
    if isolation_thresh > 0:
        # Count only isolated sources toward minimum_bright, so merged scenes
        # are guaranteed enough usable astrometric anchors. The full-field
        # normal matrix makes this dominance measure stricter (more honest)
        # than the per-scene one at solve time: out-of-scene neighbours still
        # count against a source here.
        isolated = _astrom_isolation_mask(ATA, ATb, float(isolation_thresh))
        bright_mask &= isolated

    labels_k, nscene = merge_small_scenes(
        labels0_k,
        [templates[i] for i in keep],
        bright_mask[keep],
        minimum_bright=minimum_bright,
        max_merge_radius=max_merge_radius,
        max_size=max_size,
    )
    labels = np.zeros(len(templates), dtype=labels_k.dtype)
    labels[keep] = labels_k

    # 3b) Scenes for the saturated templates held out above. Templates
    # sharing a ``sat_group`` id (the star's core segment id from
    # FLAG_SATURATED_*) are the fragments of ONE star and go into ONE scene
    # together, fit jointly against the repaired image. Ungrouped saturated
    # templates (legacy 0/1 flags, or group id 1 which is indistinguishable
    # from a legacy flag) each get their own scene. These scenes never see
    # merge_small_scenes, so they are exempt from minimum_bright by
    # construction.
    if sat_mask.any():
        next_label = int(labels.max()) + 1
        group_label: dict[int, int] = {}
        n_alone = 0
        for i in np.where(sat_mask)[0]:
            group = int(getattr(templates[i], "sat_group", 0) or 0)
            if group > 1:
                if group not in group_label:
                    group_label[group] = next_label
                    next_label += 1
                labels[i] = group_label[group]
            else:
                labels[i] = next_label
                next_label += 1
                n_alone += 1
        logger.info(
            "held %d saturated template(s) out of the partitioning: "
            "%d star scene(s) + %d ungrouped",
            int(sat_mask.sum()), len(group_label), n_alone,
        )

    # 4) Instantiate per-scene objects with sub-blocks of ATA/ATb and links to data
    # What the scene solves leave out: the couplings between different scenes.
    between = ATA.tocoo()
    other = labels[between.row] != labels[between.col]
    between = sp.csr_matrix(
        (between.data[other], (between.row[other], between.col[other])), shape=ATA.shape
    )
    scenes: List[Scene] = []
    # labels are 1-based; build index lists
    for sid in range(1, labels.max() + 1):
        idx = np.where(labels == sid)[0]
        if idx.size == 0:
            continue

        # subset
        ts = [templates[i] for i in idx]
        for t in ts:
            t.id_scene = int(sid)
        A_s = ATA[idx[:, None], idx].tocsr()
        b_s = ATb[idx]

        scn = Scene(
            id=int(sid),
            templates=ts,
            fitter=SceneFitter(),  # minimal stateless fitter
            bbox=_bbox_union(ts),
            image=image,
            weights=weight,
            config=FitConfig(),  # default; caller can override later
        )

        # attach per-scene normal blocks
        scn.A = A_s  # flux block (csr_matrix)
        scn.b = b_s  # rhs (ndarray)
        scn.A_other = between[idx]
        scn.isolated_in_field = isolated[idx]
        scn.is_bright = bright_mask[idx]

        scenes.append(scn)

    if scenes:
        sizes = np.array([len(s.templates) for s in scenes])
        logger.info(
            "%d scenes for %d templates: sizes %d-%d (median %d), "
            "%d scene(s) without bright members",
            len(scenes), int(sizes.sum()), int(sizes.min()), int(sizes.max()),
            int(np.median(sizes)), int(sum(not s.is_bright.any() for s in scenes)),
        )
    return scenes, labels


#: A scene is solved again by :func:`solve_cut_scenes` when the light of other scenes
#: under one of its templates exceeds this many flux errors (covariance-free).
CUT_MIN_LIGHT = 0.05
#: Templates of other scenes are solved along with a cut scene when their normalized
#: coupling ``A_ij / sqrt(A_ii A_jj)`` to a member exceeds this: for a Gaussian PSF,
#: the sources closer than 1.8 FWHM.
CUT_MARGIN_COUPLING = 0.01


def _light_of_other_scenes(scene: "Scene", flux: np.ndarray) -> np.ndarray:
    """``T^T W (models of the other scenes)`` per member of ``scene``; ``flux`` of all templates."""
    if scene.A_other is None:
        return np.zeros(len(scene.templates))
    return scene.A_other @ np.nan_to_num(flux)


def measure_scene_leaks(scenes: Sequence["Scene"], templates: Sequence[Template]) -> np.ndarray:
    """Expected flux offset of each template from the light of other scenes, in flux errors.

    A scene is solved alone, on an image that still holds its neighbor scenes. Where the
    size or extent limit cut a blend, their light ``c`` stays in the right-hand side, and
    the unconstrained solution moves by ``A^-1 c``. Changes no flux.

    Args:
        scenes: solved scenes of :func:`generate_scenes`.
        templates: the templates given to :func:`generate_scenes`, in the same order.

    Returns:
        The offset over the flux error, per template. Zero in scenes without a cut
        (light below :data:`CUT_MIN_LIGHT` everywhere). Also set as ``Template.scene_leak``.
    """
    flux = np.array([t.flux for t in templates], dtype=float)
    for s in scenes:
        light = _light_of_other_scenes(s, flux)
        d = np.sqrt(np.maximum(s.A.diagonal(), 1e-12))
        leak = np.zeros(light.size)
        if np.any(np.abs(light) > CUT_MIN_LIGHT * d):
            sol = SceneFitter.solve(s.A, light, config=FitConfig(fit_method="lls"), errors=False)
            leak = sol.flux / np.array([t.err for t in s.templates], dtype=float)
        for t, v in zip(s.templates, leak):
            t.scene_leak = float(v)
    return np.array([t.scene_leak for t in templates], dtype=float)


def solve_cut_scenes(
    scenes: Sequence["Scene"],
    templates: Sequence[Template],
    image: np.ndarray,
    weight: np.ndarray,
    config: FitConfig,
) -> int:
    """Solve the fluxes of cut scenes once more, across the cut (``FitConfig.scene_cut_overlap``).

    For each scene that holds light of others, one flux-only solve of its members and a
    margin: the templates of other scenes that overlap a member
    (:data:`CUT_MARGIN_COUPLING`). The light of everything beyond the margin is
    subtracted with its last fluxes. The solve updates the margin too, so each one lowers
    the chi-square of the whole field, and the next scene starts from better neighbors.
    Flux errors come from the same solve, so they know the neighbors across the cut.
    The astrometric shifts stay as they are. A saturated star, which has its own scene,
    counts as a cut scene too.

    Args:
        scenes, templates: as in :func:`measure_scene_leaks`, after the scene solves.
        image, weight: the band as fitted.
        config: the fit configuration.

    Returns:
        Number of scenes solved again.
    """
    from .scene_fitter import build_normal

    flux = np.nan_to_num(np.array([t.flux for t in templates], dtype=float))
    cut = [
        s for s in scenes
        if np.any(np.abs(_light_of_other_scenes(s, flux))
                  > CUT_MIN_LIGHT * np.sqrt(np.maximum(s.A.diagonal(), 1e-12)))
    ]
    if not cut:
        return 0
    A, b, _ = build_normal(list(templates), image, weight)
    d = np.sqrt(np.maximum(A.diagonal(), 1e-12))
    scene_id = np.array([t.id_scene for t in templates])
    solved = np.zeros(flux.size, dtype=bool)
    at_bound = np.zeros(flux.size, dtype=bool)
    for s in cut:
        own = np.flatnonzero(scene_id == s.id)
        near = A[own].tocoo()
        near = near.col[np.abs(near.data) > CUT_MARGIN_COUPLING * d[own][near.row] * d[near.col]]
        block = np.union1d(own, near)
        A_rows = A[block]
        A_block = A_rows[:, block]
        rhs = b[block] - A_rows @ flux + A_block @ flux[block]
        sol = SceneFitter.solve(A_block, rhs, config=config)
        flux[block], solved[block] = sol.flux, True
        at_bound[block] = sol.info.get("at_bound", False)
        member = np.searchsorted(block, own)
        s.solution = SimpleNamespace(
            flux=sol.flux[member], err=sol.err[member], shifts=None, shift_cov=None,
            info={k: v[member] if isinstance(v, np.ndarray) else v for k, v in sol.info.items()},
        )
        for t, e in zip(s.templates, s.solution.err):
            t.err = e
    for i in np.flatnonzero(solved):
        templates[i].flux = flux[i]
        templates[i].at_bound = bool(at_bound[i])
    for s in scenes:  # a margin reaches into scenes that are not in ``cut`` too
        s.solution.flux = np.array([t.flux for t in s.templates])
    return len(cut)


@dataclass
class Scene:
    """Container for templates belonging to a single scene.

    Attributes
    ----------
    id : int
        1-based scene label.
    templates : list[Template]
        Scene members, in scene-local order.
    fitter : SceneFitter
        Stateless solver instance.
    bbox : tuple[int, int, int, int], optional
        Union bounding box ``(y0, y1, x0, x1)`` of the member templates.
    image, weights : np.ndarray, optional
        Full-frame band image and inverse-variance weights (sliced per
        template).
    config : FitConfig, optional
        Per-scene fit configuration.
    shift_basis : list, optional
        ``[basis, (x0, y0), (Sx, Sy)]`` stored by :meth:`solve` for shift
        evaluation.
    flux, err : np.ndarray, optional
        Declared but never filled by :meth:`solve`: per-source results are
        written onto ``solution`` and onto each template.
    shifts : np.ndarray, optional
        Fitted Chebyshev coefficients after a joint solve.
    is_bright : np.ndarray, optional
        Per-template bright-anchor mask.
    solution : SimpleNamespace, optional
        Full solver result (``flux``, ``err``, ``shifts``, ``info``).
    A, b, tree
        Scene-local normal block (``csr_matrix``), right-hand side
        (``ndarray``), and spatial index (``STRtree``); rebuilt from the
        current band by :meth:`solve` when absent.
    A_other
        Couplings of the members to the templates of other scenes (members x all
        templates of the band), on the unshifted templates of
        :func:`generate_scenes`. :meth:`solve` does not use them.
    isolated_in_field
        Per-template isolation mask against the sources of all scenes, from
        :func:`generate_scenes`; :meth:`solve` applies it to the anchors when
        ``FitConfig.scene_cut_overlap`` is on.
    """

    id: int
    templates: List[Template]
    fitter: SceneFitter
    bbox: Tuple[int, int, int, int] | None = None
    image: np.ndarray | None = None
    weights: np.ndarray | None = None
    config: FitConfig | None = None
    shift_basis: List | None = None
    flux: np.ndarray | None = None
    err: np.ndarray | None = None
    shifts: np.ndarray | None = None
    # Covariance of `shifts`, kept beside them rather than only on `solution`:
    # the run closes with a flux-only solve on the final templates, and that
    # solution carries no shift block, so a covariance left there alone would
    # be discarded on every scene of every run (`sigma_shift` all NaN).
    shift_cov: np.ndarray | None = None
    is_bright: np.ndarray | None = None  # per-template
    #    info: int | None = None
    solution: SimpleNamespace | None = None
    # store per-scene normal blocks (scene-local ordering)
    A: sp.csr_matrix | None = None
    b: np.ndarray | None = None
    tree: STRtree | None = None  # STRtree over templates in this scene
    A_other: sp.csr_matrix | None = None
    isolated_in_field: np.ndarray | None = None
    # astrometric-refinement bookkeeping, written by the caller driving the
    # passes (Pipeline.run): scenes converge at their own rate, so each one
    # records the increment of its last pass, how many passes it took, and
    # whether it got under astrom_shift_tol before the budget ran out.
    astrom_step: float | None = None
    astrom_niter: int = 0
    astrom_converged: bool | None = None
    # Post-run field check (Pipeline._astrom_field_check): the shift the
    # scene's own fit left (mean over its templates), the shift field of its
    # trusted neighbors at the scene, where that field came from (see
    # mophongo.astrom_field: trusted_r1, trusted_r2, fitted_r2, none, zero), and
    # whether the scene went wild and was re-solved at that field (flag_astrom
    # 2). None where the check did not run, or (the field) found no neighbors.
    astrom_fit_shift: tuple[float, float] | None = None
    astrom_field: tuple[float, float] | None = None
    astrom_field_source: str | None = None
    astrom_field_replaced: bool = False
    # Verdict of the last robust anchor pass (FitConfig.astrom_robust), an
    # mophongo.astrom_robust.AnchorWeights; None when that pass never ran.
    anchor_report: object | None = None
    # Sky level fitted with the fluxes and its error, per native pixel of the
    # band (FitConfig.fit_sky); already subtracted from ``image`` and ``b``.
    sky: float | None = None
    sky_err: float | None = None

    def __post_init__(self) -> None:
        pass

    def set_band(
        self,
        image: np.ndarray,
        weight: np.ndarray | None = None,
        psf: np.ndarray | None = None,
        config: Optional[object] = None,
    ) -> None:
        """Cache per-band data for this scene.

        ``psf`` is accepted but currently unused. ``weight=None`` means unit
        weights; ``config``, if given, replaces the scene's fit
        configuration.
        """
        # cache I/O for this band
        self.image = image
        self.weights = np.ones_like(image, dtype=np.float32) if weight is None else weight
        if config is not None:
            self.config = config

    def solve(
        self,
        *,
        config: FitConfig | None = None,
        apply_shifts: bool = True,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Solve the scene and return ``(flux, err, shifts, info)``.

        Rebuilds ``A``/``b`` from the current band if needed, recomputes the
        bright mask (SNR proxy above ``config.astrom_minimum_snr``, isolation
        above ``config.astrom_isolation_thresh``, optional star exclusion),
        then either solves flux-only (when ``config.fit_astrometry_joint``
        is false or ``fit_astrometry_niter <= 0``) or the joint flux+shift
        system. Results are stored on the scene (``solution``, ``shifts``)
        and on each template (``tmpl.flux``, ``tmpl.err``,
        ``tmpl.is_bright``, ``tmpl.at_bound``).

        After a joint solve the fitted shift field is always evaluated at
        each template position, scaled by ``config.astrom_damping``, and
        stored on ``tmpl.to_shift``; ``apply_shifts=True`` additionally
        resamples the templates
        (:meth:`~mophongo.templates.Templates.apply_template_shifts`) and
        clears ``A``/``b`` so the next pass rebuilds them against the
        shifted templates. A scene with no member passing the anchor cuts
        falls back to flux-only and leaves its templates unshifted (logged as
        a warning); one anchor is enough to solve the default order-0 shift.
        In a scene made only of saturated templates every member anchors one
        rigid order-0 shift; with ``config.astrom_saturated_shift`` False it is
        solved flux-only with no anchors.
        """
        cfg = config or self.config or FitConfig()
        if self.image is None or self.weights is None:
            raise RuntimeError(
                "Scene image/weights not set. Call set_band() or generate_scenes()."
            )

        # ensure flux block is available or rebuild
        if self.A is None or self.b is None:
            # build normal from current band
            from .scene_fitter import build_normal

            self.A, self.b, self.tree = build_normal(self.templates, self.image, self.weights)

        A, b = self.A, self.b

        # bright mask: SNR cut + isolation cut (+ optional star exclusion)
        d = np.asarray(A.diagonal(), dtype=float)
        snr_proxy = np.divide(
            b, np.sqrt(np.maximum(d, 1e-12)), out=np.zeros_like(b, dtype=float), where=d > 0
        )
        isolated = _astrom_isolation_mask(A, b, float(cfg.astrom_isolation_thresh))
        if cfg.scene_cut_overlap and self.isolated_in_field is not None:
            # A source at a cut looks isolated inside its own scene, while the light of
            # the scene next to it pulls the shift: such an anchor sent whole scenes off
            # by several pixels in a dense mock.
            isolated = isolated & self.isolated_in_field
        self.is_bright = (snr_proxy > float(cfg.astrom_minimum_snr)) & isolated
        if getattr(cfg, "astrom_exclude_stars", False):
            self.is_bright &= ~np.array([t.is_star for t in self.templates], dtype=bool)

        # A saturated-star scene holds the fragments of ONE star: fit a
        # single rigid shift for the whole group. The usual anchor cuts
        # would disable astrometry here — the fragments fail the isolation
        # cut against each other (and star exclusion) — yet the star is by
        # far the brightest thing in its scene and its repaired centroid
        # can be off by a fraction of a pixel.
        sat_scene = bool(self.templates) and all(
            getattr(t, "is_saturated", False) for t in self.templates
        )
        # With FitConfig.astrom_saturated_shift False such a scene gets no
        # shift at all: it is solved flux-only and has no anchors. A saturated
        # group is often a bright galaxy shredded into blended fragments,
        # whose MIRI light need not follow its F444W fragments; in the Abell
        # 2744 run4 fits many of these shifts did not converge and ran to
        # 4-14 fit pixels.
        sat_no_shift = sat_scene and not getattr(cfg, "astrom_saturated_shift", True)
        if sat_scene:
            self.is_bright = np.full(len(self.templates), not sat_no_shift, dtype=bool)

        # flux-only path
        if (
            (not cfg.fit_astrometry_joint)
            or int(getattr(cfg, "fit_astrometry_niter", 0)) <= 0
            or sat_no_shift
        ):
            sol = SceneFitter.solve(A, b, config=cfg, **kwargs)
        else:
            # first guess solution from diagonal-only solution
            # used to correctly scale the AB/BB blocks
            alpha0 = np.divide(b, d, out=np.zeros_like(b, dtype=float), where=d > 0)
            # joint path: build basis and coupling blocks
            order = int(cfg.astrom_kwargs["poly"]["order"])  # assume defined in cfg
            if sat_scene:
                order = 0  # one constant (dx, dy) — the fragments move rigidly

            basis, (x0, y0), (Sx, Sy) = make_scene_basis(
                self.templates, self.is_bright, order=order
            )
            self.shift_basis = [basis, (x0, y0), (Sx, Sy)]

            # The measured weight supersedes the quantile cap rather than
            # composing with it. Both bound how much one bright anchor can
            # move the field, but the cap does it blind -- it clips whichever
            # anchors carry the most information, which are usually the best
            # ones -- while the robust pass sets the same ceiling from the
            # anchors' own scatter. Where the robust pass declines to judge,
            # the cap is still the only protection and stays on.
            anchor_weights = None
            leverage_cap = getattr(cfg, "astrom_leverage_cap", None)
            if getattr(cfg, "astrom_robust", False):
                anchor_weights = self._robust_anchor_weights(A, b, basis, alpha0, cfg)
                if anchor_weights is not None:
                    leverage_cap = None

            AB, BB, bB = assemble_scene_system_AB(
                self.templates,
                self.image,
                self.weights,
                basis,
                alpha0=alpha0,
                order=order,
                include_y=True,
                leverage_cap=leverage_cap,
                anchor_weights=anchor_weights,
            )
            # if no valid AB BB solve will fall back to flux-only
            # @@@ scenefitter.solve should take regularization directly rather
            # than the whole config
            sol = SceneFitter.solve(A, b, AB=AB, BB=BB, bB=bB, config=cfg, **kwargs)
            self.shifts = sol.shifts
            self.shift_cov = sol.shift_cov

            if self.shifts is not None and len(self.shifts) > 0:
                # record per object shift in templates
                predict = AstroCorrect.build_poly_predictor(self.shifts, x0, y0, order, Sx, Sy)
                pts = np.array([t.position_original for t in self.templates], dtype=float)
                dx, dy = predict(pts[:, 0], pts[:, 1])
                damp = float(getattr(cfg, "astrom_damping", 1.0))
                for k, tmpl in enumerate(self.templates):
                    tmpl.to_shift = damp * np.array(
                        [float(dx[k]), float(dy[k])], dtype=float
                    )

                # optionally apply shifts to templates now and clear A/b
                if apply_shifts:
                    Templates.apply_template_shifts(self.templates)
                    self.A, self.b = None, None

                sid = getattr(self, "id", -1)
                beta_scene = self.shifts
                p = len(cheb_basis(0.0, 0.0, order))
                bx = beta_scene[:p]
                by = beta_scene[p : 2 * p]
                phi0 = cheb_basis(0.0, 0.0, order)
                mean_dx = float(phi0 @ bx)
                mean_dy = float(phi0 @ by)
                # One line per scene per iteration: the robust-weighting
                # numbers ride along here rather than as a second record.
                report = getattr(self, "anchor_report", None)
                anchors = ""
                if report is not None and report.applied:
                    anchors = (
                        f"; {report.n_rejected}/{len(report.weight)} anchor(s) "
                        f"rejected, floor {report.sys_floor:.3f} px, "
                        f"{report.n_eff:.1f} effective"
                    )
                logger.info(
                    "[Scenes] Scene %s (%d templates) shift at x0,y0 ≈ "
                    "(%.3f, %.3f) px (applied x%.2f)%s",
                    sid, len(self.templates), mean_dx, mean_dy, damp, anchors,
                )

                logger.debug(
                    "[Scenes] center=(%.3f, %.3f) scale=(%.3f, %.3f) order=%d",
                    x0,
                    y0,
                    Sx,
                    Sy,
                    int(order),
                )
                logger.debug(f"[scenes] betas {self.id}:{self.shifts}")
            else:
                # no bright members: shift blocks were empty and the solver
                # fell back to flux-only — leave templates unshifted.
                # TODO: consider merging this scene with a neighbor rather
                # than skipping. merge_small_scenes applies the same three
                # cuts against the full-field normal matrix, where a source
                # also competes with neighbours outside its scene, so a scene
                # that passed there can still fall short here.
                for tmpl in self.templates:
                    tmpl.to_shift = np.zeros(2, dtype=float)
                logger.warning(
                    "[Scenes] Scene %s (%d templates): no source passes the "
                    "astrometric anchor cuts (SNR > %g, isolation >= %g%s); "
                    "astrometry skipped for this scene.",
                    getattr(self, "id", -1),
                    len(self.templates),
                    float(cfg.astrom_minimum_snr),
                    float(cfg.astrom_isolation_thresh),
                    ", stars excluded" if getattr(cfg, "astrom_exclude_stars", False) else "",
                )

        # store solution
        self.solution = sol

        #        self.flux, self.err, self.info = sol.flux, sol.err, sol.shifts, sol.info
        # "lls" has no bound, so its info has no such key
        at_bound = sol.info.get("at_bound", np.zeros(len(self.templates), dtype=bool))
        for tmpl, flux, err, bright, held in zip(
            self.templates, sol.flux, sol.err, self.is_bright, at_bound
        ):
            tmpl.flux = flux
            tmpl.err = err
            tmpl.is_bright = bright
            tmpl.at_bound = bool(held)

        return sol.flux, sol.err, sol.shifts, sol.info

    def _robust_anchor_weights(
        self,
        A: sp.spmatrix,
        b: np.ndarray,
        basis: List[Optional[np.ndarray]],
        alpha0: np.ndarray,
        cfg: FitConfig,
    ) -> np.ndarray | None:
        """Weight this scene's anchors by their agreement with each other.

        Solves the scene flux-only, measures what displacement each anchor's
        own residual implies (:func:`measure_anchor_shifts`), and hands the
        resulting table to
        :func:`mophongo.astrom_robust.robust_anchor_weights`.

        The flux-only solve is not an approximation of the joint one: after
        eliminating the fluxes, the shift block's right-hand side is exactly
        ``B^T W (d - A alpha_hat_0)``, so the flux-only residual is the thing
        the shift block responds to. Measuring the anchors against it needs no
        iteration around the joint solve and no lag -- the weights are known
        before the joint system is assembled.

        Parameters
        ----------
        A, b
            Scene flux block and right-hand side.
        basis
            Per-template shift basis from :func:`make_scene_basis`; ``None``
            marks a non-anchor.
        alpha0
            Flux seed the blocks will be built with. The same seed must be
            used here, or the measured weights will not correspond to the
            information the blocks carry.
        cfg
            Fit configuration; reads ``scene_minimum_anchors`` as the anchor
            gate. That is the same floor :func:`merge_small_scenes` merges
            scenes up to, so a scene assembled to support the shift model is
            by construction large enough for the robust pass to judge, and
            raising the polynomial order raises both together.

        Returns
        -------
        ndarray or None
            Per-template multiplier for ``assemble_scene_system_AB``, or
            ``None`` when the robust pass declined to judge (too few anchors,
            or rejection would have left too few standing). The verdict is
            kept on :attr:`anchor_report` and on each anchor's
            ``Template.astrom_weight`` either way.
        """
        from .astrom_robust import (
            anchor_gate,
            inactive_anchor_weights,
            robust_anchor_weights,
        )

        bright_idx = [i for i, S in enumerate(basis) if S is not None]
        if not bright_idx:
            return None

        # Gate before measuring, not after. `robust_anchor_weights` refuses a
        # scene with too few anchors anyway, but `measure_anchor_shifts` below
        # is the expensive part of the pass -- a local least-squares fit per
        # anchor over its whole neighbourhood -- and a scene short of the gate
        # would only have that thrown away. Same gate either way, from
        # `anchor_gate`, so the two paths cannot drift apart.
        p = len(np.atleast_1d(basis[bright_idx[0]]))
        gate = anchor_gate(int(getattr(cfg, "scene_minimum_anchors", 0) or 0), p)
        if len(bright_idx) < gate:
            report = inactive_anchor_weights(
                len(bright_idx), p,
                f"{len(bright_idx)} anchor(s) < {gate} required for order "
                f"with {p} term(s)",
            )
            self.anchor_report = report
            for i in bright_idx:
                self.templates[i].astrom_weight = 1.0
            logger.debug(
                "[scenes] Scene %s: robust anchor weighting inactive (%s)",
                getattr(self, "id", -1), report.reason,
            )
            return None

        # Only the fluxes are wanted here -- they seed the residual the anchors
        # are measured against -- and their errors cost a factorization plus a
        # back-solve per template.
        flux0 = SceneFitter.solve(A, b, config=cfg, errors=False).flux
        resid, y0, x0 = _scene_residual(self.templates, self.image, flux0)
        eps, info, chi2_red = measure_anchor_shifts(
            self.templates, resid, self.weights, (y0, x0), bright_idx, alpha0
        )

        rows = np.asarray(bright_idx, dtype=int)
        report = robust_anchor_weights(
            eps[rows],
            info[rows],
            np.asarray([basis[i] for i in bright_idx], dtype=float),
            chi2_red=chi2_red[rows],
            min_anchors=int(getattr(cfg, "scene_minimum_anchors", 0) or 0),
        )
        self.anchor_report = report
        for k, i in enumerate(bright_idx):
            self.templates[i].astrom_weight = float(report.weight[k])

        if not report.applied:
            logger.debug(
                "[scenes] Scene %s: robust anchor weighting inactive (%s)",
                getattr(self, "id", -1), report.reason,
            )
            return None

        # Reported on the scene's shift line instead, to keep one record per
        # scene per iteration.
        logger.debug(
            "[scenes] Scene %s: %d/%d anchor(s) rejected, systematic floor "
            "%.3f px, %.1f effective anchor(s)",
            getattr(self, "id", -1), report.n_rejected, rows.size,
            report.sys_floor, report.n_eff,
        )
        weights = np.ones(len(self.templates), dtype=float)
        weights[rows] = report.weight
        return weights

    def n_anchors(self) -> int:
        """Templates that anchor this scene's shift field.

        The bright mask rather than the basis rows: `make_scene_basis` gives a
        row to exactly the bright members, and the mask is also what the
        ``n_anchor`` column of the scene catalog counts, so the figure and the
        table cannot disagree. It also survives a reload, which the per-template
        basis does not.
        """
        if self.is_bright is None:
            return 0
        return int(np.sum(np.asarray(self.is_bright, dtype=bool)))

    def _residual_summary(self, residual: np.ndarray | None = None) -> str:
        """How well this scene was fitted, for the residual panel's title.

        The anchor count with its rejections, then the two scalars the scene
        catalog carries for the same scene: the robust pass's systematic floor
        and the reduced chi-square over the bbox. Terms that do not apply --
        no robust pass, no weights to form a chi-square from -- are left out
        rather than printed as NaN.
        """
        n = self.n_anchors()
        label = f"{n} anchor" + ("" if n == 1 else "s")
        report = getattr(self, "anchor_report", None)
        applied = report is not None and getattr(report, "applied", False)
        if applied and report.n_rejected:
            label += f", {int(report.n_rejected)} rejected"
        parts = [f"({label})"]
        if applied and np.isfinite(report.sys_floor):
            parts.append(f"floor {float(report.sys_floor):.3f} px")
        chi2 = self.chi2_dof(residual)
        if np.isfinite(chi2):
            # 3 significant figures: a badly fitted scene runs to 1e4 and the
            # note has to stay inside the panel it is drawn on
            parts.append(f"chi2/dof {chi2:.3g}")
        return "  ".join(parts)

    def mean_shift(self) -> np.ndarray:
        """Mean accumulated shift of this scene's templates, in fit pixels.

        The scene's one reported shift, at the centroid of its own templates.
        Deliberately the plain average of ``Template.shifted`` rather than a
        Chebyshev field evaluated at the centre: the accumulated shift is a sum
        of damped increments, each fitted at whatever the previous pass left
        behind, so at order >= 1 the total is not in general representable by
        the functional form of any single pass. Refitting the form to it is an
        approximation of something already known exactly, and the two can
        differ by ~0.1 px.

        Returns
        -------
        ndarray
            ``(dx, dy)``, or zeros when the scene has no templates with a
            finite shift.
        """
        if not self.templates:
            return np.zeros(2, dtype=float)
        sh = np.array([np.asarray(t.shifted, dtype=float)[:2] for t in self.templates])
        ok = np.isfinite(sh).all(axis=1)
        return sh[ok].mean(axis=0) if ok.any() else np.zeros(2, dtype=float)

    def shift_error(self) -> float:
        """Formal 1-sigma on this scene's fitted shift at its centre, in pixels.

        Propagated from the shift block's covariance with the fluxes
        marginalized out (:meth:`~mophongo.scene_fitter.SceneFitter._shift_covariance`),
        evaluated at the basis origin and averaged over the two axes. Without
        it the reported ``dx``, ``dy`` and ``astrom_floor`` have no scale, and
        a 0.2 px shift cannot be told from zero.

        It is the last pass's number. Passes re-measure the same pixels, so at
        convergence the accumulated shift is determined about as well as any
        single pass determines it -- treat it as the scale on the total, not
        as an error that shrinks with the number of passes.

        Read from :attr:`shift_cov`, not from ``solution``: the run's closing
        solve is flux-only, so ``solution`` at the end of a run holds no shift
        block at all.

        Returns
        -------
        float
            NaN when no shift was fitted or the covariance was unavailable.
        """
        cov = getattr(self, "shift_cov", None)
        if cov is None or np.size(cov) == 0 or self.shift_basis is None:
            return float("nan")
        cov = np.asarray(cov, dtype=float)
        p = cov.shape[0] // 2
        if p < 1:
            return float("nan")
        # invert n_terms(order) = (order+1)(order+2)/2 by search: orders are
        # small and this keeps the mapping in one place
        order = next((o for o in range(8) if n_terms(o) == p), None)
        if order is None:
            return float("nan")
        phi0 = cheb_basis(0.0, 0.0, order)
        var = [float(phi0 @ cov[s:s + p, s:s + p] @ phi0) for s in (0, p)]
        if not all(np.isfinite(v) and v >= 0 for v in var):
            return float("nan")
        return float(np.sqrt(0.5 * (var[0] + var[1])))

    def chi2_dof(self, residual: np.ndarray | None = None) -> float:
        """Reduced chi-square over this scene's bounding box.

        The one number that ranks scenes by how badly they are fitted, which is
        what finding the next problem scene actually needs.

        Parameters
        ----------
        residual
            Full-frame residual with *every* scene's model subtracted, as
            :meth:`~mophongo.pipeline.Pipeline.write_outputs` holds it. That is
            the honest choice: :meth:`residual` subtracts only this scene's
            model, so neighbours' light still sits in the footprint and
            inflates the number. Falls back to :meth:`residual` when omitted.

        Returns
        -------
        float
            NaN when the scene has no weights, no solution to count parameters
            from, or no positive-weight pixels left after the free parameters.
        """
        if self.weights is None or self.bbox is None:
            return float("nan")
        sl = _slices_from_bbox(self.bbox)
        r = np.asarray(residual[sl] if residual is not None else self.residual(), float)
        w = np.asarray(self.weights[sl], dtype=float)
        if r.shape != w.shape:
            return float("nan")
        good = np.isfinite(r) & np.isfinite(w) & (w > 0)
        # one free amplitude per template, plus the shift coefficients when a
        # shift was fitted for this scene
        nfree = len(self.templates) + (
            len(self.shifts) if self.shifts is not None else 0
        )
        dof = int(good.sum()) - nfree
        if dof <= 0:
            return float("nan")
        return float(np.sum(w[good] * r[good] ** 2) / dof)

    def shift_scatter(self) -> float:
        """RMS spread of the applied shifts about :meth:`mean_shift`, in pixels.

        How much the shift field varied across the scene, as applied. At
        order 0 it is zero for any number of passes: every template receives
        the same offset every pass, so a scene that walks rather than
        converges still walks rigidly. At higher order it is the amplitude of
        the gradient the field actually carried, which is the direct way to
        see whether the extra terms did anything.

        Identical shifts are detected before the mean is subtracted. Without
        that, an order-0 scene reports ``x - mean(x)`` at one ulp of the
        accumulated shift -- ~1e-15 px, which reads as a measurement rather
        than as the exact zero it is.

        Returns
        -------
        float
            Zero when the scene has fewer than two templates with a finite
            shift, or when every template carries the same shift.
        """
        if len(self.templates) < 2:
            return 0.0
        sh = np.array([np.asarray(t.shifted, dtype=float)[:2] for t in self.templates])
        ok = np.isfinite(sh).all(axis=1)
        if ok.sum() < 2 or np.all(sh[ok] == sh[ok][0]):
            return 0.0
        d = sh[ok] - sh[ok].mean(axis=0)
        return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))

    def shift_at(self, x: ndarray, y: ndarray) -> Tuple[ndarray, ndarray]:
        """Evaluate the already-applied shift at positions ``(x, y)``.

        Nearest-template lookup; returns ``(dx, dy)`` arrays. Returns zeros
        unless the scene has both a shift fit and a spatial index — ``tree``
        is only populated when :meth:`solve` rebuilds ``A``/``b`` itself, so
        a scene straight out of :func:`generate_scenes` returns zeros on its
        first pass.
        """

        if self.shifts is None or self.shift_basis is None or self.tree is None:
            return np.zeros_like(x), np.zeros_like(y)

        # Ensure x, y are arrays, remembering whether they were scalars
        scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)

        # Convert coordinates to Shapely Point objects
        from shapely.geometry import Point

        pts = [Point(float(xi), float(yi)) for xi, yi in zip(x, y)]

        # Query nearest template(s) for each (x, y)
        nearest_idxs = self.tree.nearest(pts)
        # nearest_idxs: indices into self.templates

        # For each query point, get the shift of the nearest template
        shifts = np.zeros((len(pts), 2), dtype=float)
        for i, idx in enumerate(nearest_idxs):
            if hasattr(self.templates[idx], "to_shift"):
                shifts[i] = self.templates[idx].shifted
            else:
                shifts[i] = [0.0, 0.0]

        # If input was scalar, return scalars
        if scalar:
            return float(shifts[0, 0]), float(shifts[0, 1])
        return shifts[:, 0], shifts[:, 1]

    @staticmethod
    def create_scene_graph(templates: List[Template]) -> np.ndarray:
        """Return zero-based connected-component labels from template overlaps."""
        n = len(templates)
        labels = np.full(n, -1, dtype=int)
        current = 0
        for i in range(n):
            if labels[i] >= 0:
                continue
            stack = [i]
            labels[i] = current
            while stack:
                j = stack.pop()
                for k in range(n):
                    if labels[k] >= 0:
                        continue
                    if Scene._overlaps(templates[j].bbox, templates[k].bbox):
                        labels[k] = current
                        stack.append(k)
            current += 1
        return labels

    @staticmethod
    def overlay_scene_graph(
        templates: List[Template], shape: Tuple[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Overlay scene labels onto an empty image of ``shape``."""
        labels = Scene.create_scene_graph(templates)
        seg = np.zeros(shape, dtype=int)
        for lbl, tmpl in zip(labels, templates):
            y0, y1, x0, x1 = tmpl.bbox
            seg[y0:y1, x0:x1] = int(lbl) + 1
        return seg, labels

    @staticmethod
    def _overlaps(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
        """Return True if bounding boxes ``a`` and ``b`` overlap."""
        y0a, y1a, x0a, x1a = a
        y0b, y1b, x0b, x1b = b
        return not (y1a <= y0b or y1b <= y0a or x1a <= x0b or x1b <= x0a)

    @staticmethod
    def _draw_region_outlines(
        axis,
        outlines: Sequence[np.ndarray] | None,
        origin: tuple[int, int],
        shape: tuple[int, int],
    ) -> int:
        """Draw full-frame boundary rings over one panel, in panel coordinates.

        Rings whose bounding box misses the panel are skipped: a region map can
        hold a thousand of them and a scene sees one or two, so drawing the rest
        would cost more than the panel. Returns how many were drawn.
        """
        if not outlines:
            return 0
        from matplotlib.collections import LineCollection

        ox, oy = float(origin[0]), float(origin[1])
        ny, nx = shape
        paths = []
        for ring in outlines:
            ring = np.asarray(ring, dtype=float)
            if ring.ndim != 2 or ring.shape[0] < 2:
                continue
            local = ring - (ox, oy)
            lo, hi = local.min(axis=0), local.max(axis=0)
            if hi[0] < -0.5 or lo[0] > nx - 0.5 or hi[1] < -0.5 or lo[1] > ny - 0.5:
                continue
            paths.append(local)
        if not paths:
            return 0
        # autolim off: the panel is an image, and letting a ring that runs off
        # the cutout stretch the axes would shrink the residual to a corner
        axis.add_collection(
            LineCollection(paths, colors="lightblue", linewidths=0.6, zorder=5),
            autolim=False,
        )
        return len(paths)

    def plot(
        self,
        tmpl_image: np.ndarray,
        seg_image: np.ndarray,
        display_sig: float = 3.0,
        display_sig_by_title: dict[str, float] | None = None,
        residual_image: np.ndarray | None = None,
        null_segments: Sequence[int] | None = None,
        region_outlines: Sequence[np.ndarray] | None = None,
        ax=None,
        **imshow_kwargs,
    ) -> tuple["matplotlib.figure.Figure", np.ndarray]:
        """Plot the six-panel scene diagnostic (template, image, model,
        segmap, residual, color composite), with the fitted shift field
        drawn as arrows on the model panel.

        Parameters
        ----------
        tmpl_image
            Full-frame high-resolution template image corresponding to
            ``self.image``.
        seg_image
            Full-frame segmentation map on the same grid as ``tmpl_image``.
        display_sig
            Sigma level used to scale grayscale panels. Defaults to ``3``.
        display_sig_by_title
            Optional per-panel overrides of ``display_sig``, keyed by panel
            title.
        residual_image
            Optional full-frame residual on the fit grid with *all* scene
            models subtracted. If given, the residual panel shows this global
            residual over the scene bbox. If ``None``, the panel falls back to
            ``self.residual()``, which subtracts only this scene's model and
            therefore still contains the (masked) light of sources belonging
            to other scenes.
        null_segments
            Segmentation labels of sources whose brightness would otherwise
            dominate a neighbouring scene's display — typically the saturated
            stars' segments. They are *nulled* in the residual panel, where the
            fit residual under a saturated core is meaningless, and still drawn
            in the image panel. Labels belonging to THIS scene's templates are
            never affected. The template and colour panels ignore the list.
            Keeping them out of the display scale no longer needs the list:
            every foreign source is out of it (see ``foreign`` below).
        region_outlines
            Boundary rings to draw over the residual panel, each an ``(N, 2)``
            array of ``(x, y)`` vertices in *full-frame fit-grid pixels*.
            Typically the lo-res PSF region map, whose edges are where the PSF
            and the matching kernel change: a residual pattern that stops at
            one is a PSF-map artefact rather than a source. Rings that miss the
            scene bbox are dropped. Plain arrays rather than a region map, so
            this stays free of the PSF-map domain.
        ax
            Optional array of matplotlib axes to draw on.
        **imshow_kwargs
            Additional keyword arguments forwarded to ``imshow`` for grayscale
            panels.

        Returns
        -------
        tuple
            Matplotlib figure and flattened array of axes.
        """

        from copy import deepcopy
        from astropy.stats import sigma_clipped_stats
        from astropy.visualization import make_lupton_rgb
        from photutils.segmentation import SegmentationImage
        import matplotlib.pyplot as plt
        from astropy.wcs.utils import proj_plane_pixel_scales
        from matplotlib.colors import ListedColormap

        if self.image is None or self.bbox is None:
            raise ValueError("Scene has no image data or bounding box")

        y0, y1, x0, x1 = self.bbox
        sl = _slices_from_bbox(self.bbox)
        tmpl_cut = tmpl_image[sl]
        seg_cut = seg_image[sl]
        img_cut = self.image[sl]

        # Foreign saturated segments stay visible in the image panel — it
        # shows the data as it is — but are kept out of its display scale,
        # which their brightness would otherwise flatten. The residual panel
        # nulls them: the fit residual under a saturated core is meaningless
        # and would set the whole panel's stretch.
        img_raw = img_cut  # un-nulled, for the colour composite below
        own_ids = {int(t.id) for t in self.templates}
        null_ids = [int(s) for s in (null_segments or []) if int(s) not in own_ids]
        null_mask = None
        if null_ids:
            mask = np.isin(seg_cut, np.asarray(null_ids))
            if mask.any():
                null_mask = mask

        scene_cut = np.zeros_like(seg_cut)
        scene_cut[seg_cut > 0] = int(self.id)

        segm = SegmentationImage(seg_cut)
        segmap_cmap = segm.cmap
        scene_cmap = deepcopy(segmap_cmap)
        scene_cmap.colors[0] = (1.0, 1.0, 1.0, 0.0)

        model_cut = self.model_image()
        if residual_image is not None:
            res_cut = np.asarray(residual_image)[sl].copy()
            if self.weights is not None:
                res_cut[(self.weights[sl] <= 0) | np.isnan(self.weights[sl])] = 0.0
        else:
            res_cut = self.residual()
        if null_mask is not None and null_mask.any():
            res_cut = np.where(null_mask, 0.0, res_cut)

        b = tmpl_cut / np.nanstd(tmpl_cut) if np.nanstd(tmpl_cut) != 0 else tmpl_cut
        r = img_raw / np.nanstd(img_raw) if np.nanstd(img_raw) != 0 else img_raw
        g = (r + b) / 2.0
        col_cut = make_lupton_rgb(r, g, b, stretch=display_sig / 1.5)

        aspect = img_cut.shape[1] / img_cut.shape[0]

        # Create figure if not provided
        if ax is None:
            fig, ax = plt.subplots(2, 3, figsize=(15, 10))
            ax = ax.flatten()
            created_fig = True
        else:
            fig = ax[0].figure
            created_fig = False

        # Create scene-specific segmap overlay for template panel
        scene_segmap = np.zeros_like(seg_cut)
        template_ids = [t.id for t in self.templates]  # Get all template IDs in this scene
        for template_id in template_ids:
            scene_segmap[seg_cut == template_id] = 1

        if residual_image is not None:
            # global residual already has every scene's model subtracted
            res_cut_masked = res_cut
        else:
            # Mask residual to only show pixels belonging to this scene
            res_cut_masked = res_cut.copy()
            # Set residual to zero where segmap shows sources NOT in this scene
            # (i.e., where seg_cut > 0 but scene_segmap == 0)
            other_sources_mask = (seg_cut > 0) & (scene_segmap == 0)
            res_cut_masked[other_sources_mask] = 0.0

        # Plot panels - use the masked residual
        images = [tmpl_cut, img_cut, model_cut, seg_cut, res_cut_masked, col_cut]
        titles = ["Template", "Image", "Model", "Segmap", "Residual", "Color"]
        # Drawn inside their panels, not appended to the titles: the titles say
        # what a panel *is*, and three numbers in one of them reads as clutter
        # long before it reads as a diagnostic. chi2 comes off the same
        # residual the panel shows -- the global one when it was handed in,
        # which is what `write_scene_catalog` reports too.
        notes = {
            "Template": f"{len(self.templates)} templates",
            "Residual": self._residual_summary(residual_image),
        }

        # Pixels each panel's greyscale stretch is measured on, which is not
        # what it displays: sources belonging to OTHER scenes are dropped.
        # One bright neighbour inside the bbox set a stretch ~50x the scene's
        # own and flattened every panel to grey. This generalizes what
        # `null_segments` did for saturated stars on the image panel alone --
        # that mask is folded in, and is a subset of this one by construction,
        # since labels of this scene's own templates are never in it.
        foreign = (seg_cut > 0) & (scene_segmap == 0)
        if null_mask is not None:
            foreign |= null_mask
        scale_data = [
            img[~foreign] if img.shape == foreign.shape else img for img in images
        ]

        # Panels whose nonzero pixels are noise, so a bright source that
        # survives the mask -- one of this scene's own -- must not set the
        # stretch either. Not the template and model panels: their nonzero
        # pixels ARE the signal, mostly near-zero wings, and a robust scale
        # there collapses to zero and burns the panel white.
        noise_panels = {"Image", "Residual"}

        def _panel_std(ref: np.ndarray, fallback: np.ndarray, robust: bool) -> float:
            values = ref[ref != 0]
            if values.size == 0:
                values = fallback[fallback != 0]
            if values.size == 0:
                return 1.0
            if robust:
                clipped = float(
                    sigma_clipped_stats(values, sigma=3.0, maxiters=5)[2]
                )
                if np.isfinite(clipped) and clipped > 0:
                    return clipped
            return float(np.std(values)) or 1.0

        for i, (img, title) in enumerate(zip(images, titles)):
            sig = (display_sig_by_title or {}).get(title, display_sig)
            if "Segmap" in title:
                ax[i].imshow(img, origin="lower", cmap=segmap_cmap, interpolation="nearest")
            elif "Residual" in title:  # residual
                std = _panel_std(scale_data[i], img, title in noise_panels)
                ax[i].imshow(
                    img,
                    origin="lower",
                    cmap="gray",
                    vmin=-sig * std,
                    vmax=sig * std,
                    **imshow_kwargs,
                )
                outside_fit = np.abs(model_cut) <= 0.0
                if np.any(outside_fit):
                    masked_outside = np.ma.masked_where(~outside_fit, np.ones_like(model_cut))
                    ax[i].imshow(
                        masked_outside,
                        origin="lower",
                        cmap=ListedColormap([(1.0, 1.0, 1.0, 0.28)]),
                        interpolation="nearest",
                    )
                self._draw_region_outlines(ax[i], region_outlines, (x0, y0), img.shape)
            elif "Color" in title:  # color
                ax[i].imshow(img, origin="lower", **imshow_kwargs)
            else:
                std = _panel_std(scale_data[i], img, title in noise_panels)
                ax[i].imshow(
                    img,
                    origin="lower",
                    cmap="gray",
                    vmin=-sig * std,
                    vmax=sig * std,
                    **imshow_kwargs,
                )

                # Overlay scene segmentation on template panel
                if "Template" in title:
                    # Create a masked array where 0 values are transparent
                    scene_overlay = np.ma.masked_where(scene_segmap == 0, scene_segmap)
                    ax[i].imshow(
                        scene_overlay, origin="lower", cmap="autumn", alpha=0.15, vmin=0, vmax=1
                    )

            ax[i].set_title(title)
            if notes.get(title):
                ax[i].text(
                    0.02, 0.98, notes[title],
                    transform=ax[i].transAxes, va="top", ha="left",
                    color="red", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8),
                )
            ax[i].set_xticks([])
            ax[i].set_yticks([])

        # Add shift field overlay on the model panel (index 3)
        if self.shifts is not None and self.shift_basis is not None and len(self.templates) > 0:
            model_ax = ax[2]

            # Create a coarse grid for displaying shifts
            h, w = model_cut.shape
            step = max(h // 7, w // 7, 10)  # ~15 arrows per dimension, minimum 10 pixels

            # start inside the box: on a scene thinner than step // 2 the grid
            # would otherwise be empty and the max() below would raise
            gy0 = step // 2 if h > step // 2 else h // 2
            gx0 = step // 2 if w > step // 2 else w // 2
            y_grid, x_grid = np.mgrid[gy0 : h : step, gx0 : w : step]
            dx_grid = np.zeros_like(x_grid, dtype=float)
            dy_grid = np.zeros_like(y_grid, dtype=float)

            # Get shifts at grid positions (convert to scene coordinates)
            for i in range(x_grid.shape[0]):
                for j in range(x_grid.shape[1]):
                    # Convert cutout coordinates to original image coordinates
                    x_orig = x_grid[i, j] + x0
                    y_orig = y_grid[i, j] + y0

                    try:
                        dx, dy = self.shift_at(x_orig, y_orig)
                        dx_grid[i, j] = dx
                        dy_grid[i, j] = dy
                    except:
                        # If shift_at fails, use zero shift
                        dx_grid[i, j] = 0.0
                        dy_grid[i, j] = 0.0

            # Scale arrows for visibility (make them ~1/20 of the image size)
            max_shift = np.sqrt(dx_grid**2 + dy_grid**2).max()
            if max_shift > 0:
                arrow_scale = min(h, w) / 20.0 / max_shift
                dx_display = dx_grid * arrow_scale
                dy_display = dy_grid * arrow_scale

                # Plot quiver arrows
                model_ax.quiver(
                    x_grid,
                    y_grid,
                    dx_display,
                    dy_display,
                    color="red",
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    alpha=0.8,
                    width=0.003,
                    headwidth=3,
                    headlength=3,
                )

            # Add size bar to show 1 pixel scale
            # Try to get pixel scale from template WCS if available
            pixel_scale_arcsec = None
            if hasattr(self.templates[0], "wcs") and self.templates[0].wcs is not None:
                try:
                    scales = proj_plane_pixel_scales(self.templates[0].wcs)
                    pixel_scale_arcsec = float(scales[0] * 3600)  # convert to arcsec
                except:
                    pass

            # Position size bar in bottom-right corner
            bar_length = 1.0  # 1 pixel
            bar_x = w - 0.15 * w
            bar_y = 0.1 * h

            # Draw the size bar
            model_ax.plot(
                [bar_x, bar_x + bar_length],
                [bar_y, bar_y],
                color="white",
                linewidth=3,
                solid_capstyle="butt",
            )
            model_ax.plot(
                [bar_x, bar_x + bar_length],
                [bar_y, bar_y],
                color="black",
                linewidth=1,
                solid_capstyle="butt",
            )

            # Add label
            if pixel_scale_arcsec is not None:
                label = f'1 pix = {pixel_scale_arcsec:.3f}"'
            else:
                label = "1 pixel"

            model_ax.text(
                bar_x + bar_length / 2,
                bar_y - 0.03 * h,
                label,
                ha="center",
                va="top",
                color="white",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.7),
            )

            # Add shift scale indicator
            if max_shift > 0:
                # the scene's one number: mean applied shift over its
                # templates, matching the scene catalog (see mean_shift)
                mean_dx, mean_dy = self.mean_shift()
                shift_text = f"shift dx={mean_dx:+.2f}, dy={mean_dy:+.2f} pix"
                model_ax.text(
                    0.02,
                    0.98,
                    shift_text,
                    transform=model_ax.transAxes,
                    va="top",
                    ha="left",
                    color="red",
                    fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8),
                )

        if created_fig:
            plt.tight_layout()
            return fig, ax
        else:
            return fig, ax

    def model_image(self) -> np.ndarray:
        """Return the model image over the scene's bounding box."""
        if self.solution is None:
            raise RuntimeError("No solution available")
        bb = self.bbox
        model_scene = np.zeros((bb[1] - bb[0] + 1, bb[3] - bb[2] + 1), dtype=np.float32)
        for t in self.templates:
            sl = t.slices_original
            sl_local_scene = (
                slice(sl[0].start - bb[0], sl[0].stop - bb[0]),
                slice(sl[1].start - bb[2], sl[1].stop - bb[2]),
            )
            # t.flux is an np.float64 out of the solve, so this product forms in
            # float64 and rounds once on the accumulate. Wrapping it in float()
            # would make it a weak scalar (NEP 50), computing the product in
            # float32 and rounding twice, for no saving: the temporary is one
            # stamp either way, and the buffer above is where the memory is.
            model_scene[sl_local_scene] += t.flux * t.data[t.slices_cutout]
        return model_scene

    def residual(self) -> np.ndarray:
        """Return image-model residual over the scene's bounding box.

        Zero-weight pixels are nulled when the weight map is still attached;
        ``Pipeline.run`` releases it after the solve on runs that plot nothing
        (see ``Pipeline._scene_pixels_needed``), and the raw residual is the
        honest answer then.
        """
        bb = self.bbox
        sl = _slices_from_bbox(bb)
        res_scene = self.image[sl] - self.model_image()
        if self.weights is not None:
            res_scene[(self.weights[sl] <= 0) | np.isnan(self.weights[sl])] = 0.0
        return res_scene

