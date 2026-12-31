"""One constant sky level per scene, solved together with the template fluxes.

A background map measured before the fit (:func:`mophongo.catalog.get_bg_and_ivar`)
masks what is detected in the low-resolution image. In a confused image the light
between the detections is not sky: it is faint sources and PSF wings, most of which
have a template. That light is then subtracted once with the map and again by the
fit, or the image already has a sky below zero because its maker did the same. A
constant sky error of ``s`` per pixel moves every flux by about ``-s / sum(P**2)``
(``P`` the unit PSF), whatever the flux.

Here the levels are extra free columns of the flux solve, so the fit itself divides
the light. Everything is done on blocks of pixels, on which the sky is constant: the
normal equations need only the weighted sums of the image and of each template per
block, and the residual on blocks follows from them without building a model image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from astropy.io import fits
from astropy.table import Table
from scipy import ndimage
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, QhullError, cKDTree

from .scene_fitter import build_normal
from .templates import Template

logger = logging.getLogger(__name__)

#: Blocks whose residual is off by more than this many robust sigma are left out of the
#: sky: light that the model does not explain (halos of bright stars beyond the template
#: stamps, sources without a template) would otherwise be fitted as sky.
CLIP_SIGMA = 4.0
#: The selection of blocks has settled when at most this fraction changes.
MAX_CHANGED = 0.005
MAX_ITER = 10


@dataclass
class GroupSky:
    """Sky levels per scene and the map made of them (units of the image fitted)."""

    ids: np.ndarray  # scene ids, ascending
    level: np.ndarray  # sky level per scene, per pixel of the fit grid
    err: np.ndarray  # its formal error, fluxes marginalized
    n_blocks: np.ndarray  # blocks the level was measured on
    left_out: float  # fraction of the blocks left out: light the model does not explain
    map: np.ndarray  # level per block; 0 where the band has no weight
    block: int  # block size, pixels of the fit grid

    def write(self, path: str | Path) -> None:
        """Write the map (one pixel per block) and the levels, for :func:`read_sky_map`."""
        hdu = fits.PrimaryHDU(self.map)
        hdu.header["BLOCK"] = (self.block, "pixels of the fit grid per map pixel")
        hdu.header["LEFTOUT"] = (self.left_out, "fraction of the blocks not used")
        table = Table({"id": self.ids, "sky": self.level, "sky_err": self.err, "n_blocks": self.n_blocks})
        fits.HDUList([hdu, fits.BinTableHDU(table, name="LEVELS")]).writeto(path, overwrite=True)

    def subtract_from(self, image: np.ndarray) -> None:
        """Subtract the sky map from ``image`` in place, touching covered rows and columns only."""
        rows, cols = np.nonzero(self.map.any(1))[0], np.nonzero(self.map.any(0))[0]
        if rows.size == 0:
            return
        b, x = self.block, slice(cols[0] * self.block, (cols[-1] + 1) * self.block)
        width = image[:1, x].shape[1]
        for r in range(rows[0], rows[-1] + 1):
            line = np.repeat(self.map[r, cols[0]: cols[-1] + 1], b)[:width]
            image[r * b: (r + 1) * b, x] -= line.astype(image.dtype)


def read_sky_map(path: str | Path) -> GroupSky:
    """Read the sky of a finished run (:meth:`GroupSky.write`)."""
    with fits.open(path) as h:
        t = Table(h["LEVELS"].data)
        return GroupSky(
            ids=np.array(t["id"]), level=np.array(t["sky"]), err=np.array(t["sky_err"]),
            n_blocks=np.array(t["n_blocks"]), left_out=float(h[0].header["LEFTOUT"]),
            map=np.array(h[0].data), block=int(h[0].header["BLOCK"]),
        )


def _block_sums(weight: np.ndarray, block: int, image: np.ndarray | None = None) -> np.ndarray:
    """Sum of ``weight``, or of ``weight * image``, in blocks (the last ones may be partial).

    One row of blocks at a time, so that no second full-size array is made.
    """
    rows = []
    for y in range(0, weight.shape[0], block):
        w = weight[y: y + block].astype(np.float64)
        rows.append((w if image is None else w * image[y: y + block]).sum(0))
    return np.add.reduceat(np.stack(rows), np.arange(0, weight.shape[1], block), axis=1)


def template_block_sums(templates: Sequence[Template], weight: np.ndarray, block: int) -> sp.csr_matrix:
    """Weighted sum of each template in each block: templates x blocks, sparse."""
    nbx = -(-weight.shape[1] // block)
    n_blocks = -(-weight.shape[0] // block) * nbx
    rows, cols, vals = [], [], []
    for j, t in enumerate(templates):
        sy, sx = t.slices_original
        by, bx = np.arange(sy.start, sy.stop) // block, np.arange(sx.start, sx.stop) // block
        y0, x0 = np.flatnonzero(np.diff(by, prepend=-1)), np.flatnonzero(np.diff(bx, prepend=-1))
        s = np.asarray(t.data[t.slices_cutout], np.float64) * weight[sy, sx]
        s = np.add.reduceat(np.add.reduceat(s, y0, axis=0), x0, axis=1)
        cols.append((by[y0][:, None] * nbx + bx[x0]).ravel())
        rows.append(np.full(s.size, j))
        vals.append(s.ravel())
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(templates), n_blocks),
    )


def _normal_without(
    cut: np.ndarray, templates: Sequence[Template], image: np.ndarray, weight: np.ndarray,
    normal: tuple[sp.spmatrix, np.ndarray], tw: sp.csr_matrix, block: int,
) -> tuple[sp.spmatrix, np.ndarray]:
    """``normal`` without the pixels of the blocks in ``cut`` (2-D mask); ``tw`` finds the templates there."""
    touch = np.flatnonzero(tw[:, np.flatnonzero(cut)].getnnz(axis=1))
    if touch.size == 0:
        return normal
    w = np.zeros(weight.shape, weight.dtype)  # only the pages of these blocks are ever touched
    for y, x in np.argwhere(cut) * block:
        w[y: y + block, x: x + block] = weight[y: y + block, x: x + block]
    a, b, _ = build_normal([templates[i] for i in touch], image, w)
    pick = sp.csr_matrix((np.ones(touch.size), (touch, np.arange(touch.size))), shape=(len(templates), touch.size))
    return normal[0] - pick @ a @ pick.T, normal[1] - pick @ b


def solve_levels(
    ata: sp.spmatrix, atb: np.ndarray, tw: sp.csr_matrix, dw: np.ndarray, w: np.ndarray,
    group: np.ndarray, n_group: int, ridge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the sky levels with all fluxes free and unconstrained.

    Between the passes only the blocks used for the levels change, not ``ata``. So ``ata`` is
    factored once, and each pass solves the small dense system of the levels that is left when
    the fluxes are eliminated (its Schur complement).

    Args:
        ata, atb: normal matrix and right-hand side of the fluxes, all scenes together.
        tw: weighted template sums, templates x blocks (:func:`template_block_sums`).
        dw, w: weighted image sum and weight sum per block, 2-D.
        group: group index per block, 2-D; -1 where the block may not be used (``ata`` and
            ``atb`` must not hold its pixels: :func:`_normal_without`).
        n_group: number of groups.
        ridge: added to the diagonal of ``ata``, for templates without data in the blocks that remain.

    Returns:
        ``(level, err, used)``: level per group (the median of the others where no block is
        left), its error (NaN there), and the 2-D mask of the blocks used.
    """
    a = (ata + ridge * sp.eye(ata.shape[0])).tocsc()
    # symmetric and positive definite: an order made for its pattern, pivots on the diagonal
    lu = splu(a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    flat, d_, w_ = group.ravel(), dw.ravel(), w.ravel()
    allowed = flat >= 0
    used, level = allowed.copy(), np.zeros(n_group)
    for n_iter in range(1, MAX_ITER + 1):
        # The sky of a block left out is held at the last level of its group, so the
        # templates there keep all their data and only the levels stop looking at it.
        held = np.where(allowed & ~used, level[np.maximum(flat, 0)], 0.0)
        k = np.flatnonzero(used)
        g = sp.csc_matrix((np.ones(k.size), (k, flat[k])), shape=(flat.size, n_group))
        c, dd = (tw @ g).toarray(), g.T @ w_
        some = dd > 0
        from_c, from_b = lu.solve(c), lu.solve(atb - tw @ held)
        schur = np.diag(np.where(some, dd, 1.0)) - c.T @ from_c
        new = np.linalg.solve(schur, g.T @ d_ - c.T @ from_b)
        flux = from_b - from_c @ new
        new = np.where(some, new, np.median(new[some]) if some.any() else 0.0)
        resid = (d_ - np.where(allowed, new[np.maximum(flat, 0)], 0.0) * w_ - tw.T @ flux).reshape(w.shape)
        resid[~allowed.reshape(w.shape)] = 0.0
        ww = np.where(allowed, w_, 0.0).reshape(w.shape)
        sw = ndimage.uniform_filter(ww, 3, mode="constant") * 9
        z = np.where(ww > 0, ndimage.uniform_filter(resid, 3, mode="constant") * 9 / np.sqrt(np.maximum(sw, 1e-300)), 0.0)
        zz = z[ww > 0]
        mid = np.median(zz)
        bad = np.abs(z - mid) > CLIP_SIGMA * 1.4826 * np.median(np.abs(zz - mid))
        bad = ndimage.binary_dilation(bad & (ww > 0), np.ones((3, 3)), iterations=2)
        keep = allowed & ~bad.ravel()
        changed, level = np.count_nonzero(keep != used), new
        if changed <= MAX_CHANGED * np.count_nonzero(allowed) or n_iter == MAX_ITER:
            break
        used = keep
    logger.debug("sky levels: %d iteration(s), %d block(s) changed in the last", n_iter, changed)
    # formal error, fluxes marginalized: the diagonal of the inverse at the levels
    err = np.where(some, np.sqrt(np.maximum(np.diag(np.linalg.inv(schur)), 0.0)), np.nan)
    return level, err, used.reshape(w.shape)


def fit_group_sky(
    templates: Sequence[Template], labels: np.ndarray, image: np.ndarray, weight: np.ndarray,
    normal: tuple[sp.spmatrix, np.ndarray], block: int,
) -> tuple[GroupSky, np.ndarray]:
    """Fit one sky level per scene, together with all template fluxes.

    A block belongs to the scene of its nearest template. Sources outside the convex hull
    of the templates (in the margin of a trial patch) have no template. The blocks there and
    the blocks next to them, at the edge of the hull, are left out of the solve, for the
    templates too. Where the image is confused, a sky level and a constant added to all
    fluxes are almost the same model, and light without a template there would choose
    between the two. Where the templates enclose no center of a block (a few sources close
    together, a narrow strip), all blocks are used.

    Args:
        templates, labels: the convolved templates and the scene id of each.
        image, weight: the band on the fit grid, with inverse-variance weights.
        normal: ``(ATA, ATb)`` of all templates on that image.
        block: block size in pixels of the fit grid.

    Returns:
        The sky, and the change of ``ATb`` when it is subtracted (to be subtracted too).
    """
    w = _block_sums(weight, block)
    dw = _block_sums(weight, block, image)
    tw = template_block_sums(templates, weight, block)
    xy = np.array([t.position_original for t in templates], dtype=float)
    by, bx = np.nonzero(w > 0)
    centers = np.c_[bx, by] * block + (block - 1) / 2.0
    ids, index = np.unique(labels, return_inverse=True)
    nearest = np.full(w.shape, -1)
    nearest[by, bx] = index[cKDTree(xy).query(centers)[1]]
    group = nearest.copy()
    try:
        inside = Delaunay(xy).find_simplex(centers) >= 0
    except (QhullError, ValueError):
        inside = np.zeros(len(centers), bool)
    if inside.any():
        group[by, bx] = np.where(inside, nearest[by, bx], -1)
    else:
        logger.warning(
            "sky per scene: %d template(s) enclose no center of a sky block, all blocks used; "
            "light of sources without a template counts as sky", len(xy),
        )
    cut = (w > 0) & (group < 0)
    edge = ndimage.binary_dilation(cut, np.ones((3, 3))) & (w > 0)
    if np.any(group[~edge] >= 0):
        cut = edge
    else:
        logger.warning("sky per scene: no block away from the edge of the templates; the sky is less certain")
    group[cut] = -1
    ata, atb = _normal_without(cut, templates, image, weight, normal, tw, block)
    ridge = 1e-6 * np.median(normal[0].diagonal())
    level, err, used = solve_levels(ata, atb, tw, dw, w, group, ids.size, ridge)
    sky = GroupSky(
        ids=ids, level=level, err=err, n_blocks=np.bincount(group[used], minlength=ids.size),
        left_out=1.0 - used.sum() / max((group >= 0).sum(), 1),
        map=np.where(nearest >= 0, level[np.maximum(nearest, 0)], 0.0), block=block,
    )
    return sky, tw @ sky.map.ravel()
