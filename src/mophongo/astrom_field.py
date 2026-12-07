"""Post-run check of the scene astrometric shifts against the field of their neighbors.

Every scene of a band fits its own astrometric shift
(:meth:`~mophongo.pipeline.Pipeline._refine_scene_astrometry`). Most scenes agree
with their neighbors to a fraction of a fit pixel; a few go wild. In the
Abell 2744 run4 fits (MIRI v0.3, 2026-12-07) 6-9% of the scenes per band were
off the field of their well-anchored neighbors by 4-46 fit pixels: scenes that
did not converge, and saturated groups (the fragments of one saturated source,
fitted with one rigid shift). A scene with one or two anchors can also walk
several pixels onto an untemplated neighbor and still converge there (review
finding F094), and a scene with no anchor stays at zero shift while its
neighbors follow a coherent band offset (F148).

This module holds the rule that finds them, as pure functions on arrays, so the
pipeline (which re-solves those scenes at the field shift) and the
``mophongo astrometry`` command (which checks a finished run) apply the same
rule.

* **Trusted** scenes: converged (``flag_astrom`` 0), at least
  :attr:`FieldRule.min_anchors` anchors, not a saturated group.
* **Fitted** scenes: a shift of their own in hand, at least one anchor, not a
  saturated group; converged, or not converged with a non-zero shift (the
  last iterate of a run before #137; a scene that fell back to zero carries
  no fitted shift).
* **Field** at a scene, from its neighbors only, leaving the scene itself out
  (``field_source``): the median shift of the trusted scenes within
  :attr:`FieldRule.radius_arcmin` = r1, if there are at least three
  (``trusted_r1``); otherwise of the five nearest trusted scenes within
  2 r1, if at least three (``trusted_r2``); otherwise of all fitted scenes
  within 2 r1, if at least three (``fitted_r2``, the local fitted field, robust
  to a few wild ones); otherwise the scene has no field (``none``). A band
  median is never imposed across a gap: a sub-mosaic with its own offset keeps
  it.
* **sigma**: the band's per-axis scatter of trusted scenes about the field
  (over the trusted scenes whose field came from trusted neighbors),
  median(\|shift - field\|) / sqrt(2 ln 2) (the median of the length of a
  2-D Gaussian offset is 1.1774 sigma per axis).
* **Wild**, for a scene with a field: \|shift - field\| >
  max(:attr:`FieldRule.nsigma` sigma, :attr:`FieldRule.floor_px`), or not
  converged (``flag_astrom`` 1), or a saturated group, or no shift fitted
  (``flag_astrom`` -1: no anchors, not a saturated group). A scene with no
  field is not wild: a converged one keeps its own fit, the others stay as
  they are (zero shift after #137 and #138).
* Fewer than :attr:`FieldRule.min_trusted` trusted scenes in the whole band:
  no field anywhere. The reference is zero shift (``field_source`` ``zero``)
  and a scene is wild beyond :attr:`FieldRule.abs_px`, or not converged, or a
  saturated group; a scene with no shift fitted is not wild (it is at zero
  already).

A wild scene is **replaced** (moved to its reference and re-solved) unless the
reference is zero and the scene already sits at zero shift: a scene that did
not converge and fell back to zero, or a saturated group fitted without shift,
in a band without a field, keeps its shift and its flag.

Shifts are in fit-grid pixels (the grid the templates live on), positions in
arcmin on the sky.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from astropy.table import Table

logger = logging.getLogger(__name__)

#: The median of |r| for a 2-D Gaussian offset with per-axis sigma s is
#: sqrt(2 ln 2) s = 1.1774 s.
MEDIAN_R_PER_SIGMA = float(np.sqrt(2.0 * np.log(2.0)))
#: Fewer trusted neighbors than this within the radius: widen the search.
MIN_NEAR = 3
#: The widened search takes this many nearest trusted scenes ...
K_NEAREST = 5
#: ... within this multiple of the radius.
WIDE_RADIUS_FACTOR = 2.0

#: Reasons a scene is wild, as written in the ``reason`` column.
REASON_DEVIATION = "deviation"
REASON_NOT_CONVERGED = "not converged"
REASON_SATURATED = "saturated group"
REASON_NO_SHIFT = "no shift fitted"
REASONS = (REASON_DEVIATION, REASON_NOT_CONVERGED, REASON_SATURATED, REASON_NO_SHIFT)

#: Where a scene's field came from, as written in the ``field_source`` column.
SOURCE_TRUSTED_R1 = "trusted_r1"  # >= 3 trusted scenes within the radius
SOURCE_TRUSTED_R2 = "trusted_r2"  # >= 3 of the 5 nearest trusted within twice it
SOURCE_FITTED_R2 = "fitted_r2"  # >= 3 fitted scenes within twice the radius
SOURCE_NONE = "none"  # no neighbors to take a field from: the scene is left alone
SOURCE_ZERO = "zero"  # too few trusted scenes in the band: zero reference everywhere


@dataclass(frozen=True)
class FieldRule:
    """The numbers of the field check (defaults agreed 2026-12-07).

    Attributes:
        min_anchors: Anchors a converged scene needs to be trusted.
        radius_arcmin: Radius of the neighborhood the field is the median of.
        nsigma: Wild beyond this many sigma of the trusted scatter ...
        floor_px: ... and never closer than this (fit pixels).
        min_trusted: Fewer trusted scenes than this in the band: no field.
        abs_px: Without a field, wild beyond this shift (fit pixels).
    """

    min_anchors: int = 5
    radius_arcmin: float = 1.0
    nsigma: float = 5.0
    floor_px: float = 1.0
    min_trusted: int = 10
    abs_px: float = 3.0

    @classmethod
    def from_config(cls, config: Any) -> "FieldRule":
        """The rule a :class:`~mophongo.fit.FitConfig` sets (``astrom_field_*``)."""
        return cls(
            min_anchors=int(config.astrom_field_min_anchors),
            radius_arcmin=float(config.astrom_field_radius_arcmin),
            nsigma=float(config.astrom_field_nsigma),
            floor_px=float(config.astrom_field_floor_px),
            min_trusted=int(config.astrom_field_min_trusted),
            abs_px=float(config.astrom_field_abs_px),
        )


@dataclass
class FieldCheck:
    """Result of :func:`field_check` for one band, one entry per scene.

    Attributes:
        dx_field, dy_field: The field shift at each scene: zero in a band
            without a field, NaN for a scene with no neighbors to take one from.
        field_source: Where it came from (``trusted_r1``, ``trusted_r2``,
            ``fitted_r2``, ``none``, ``zero``; see the module docstring).
        deviation: \\|shift - field\\| (fit pixels; NaN without a field).
        trusted: The scene is trusted (may enter its neighbors' field).
        wild: The scene went wild.
        replace: The scene is moved to the reference (the field, or zero
            without a field) and re-solved: wild, and not already at a zero
            reference.
        reason: Why it is wild (``"deviation"``, ``"not converged"``,
            ``"saturated group"``, ``"no shift fitted"``, joined by ``"; "``),
            empty otherwise.
        sigma: Per-axis scatter of trusted scenes about the field; NaN without
            a field.
        threshold: The deviation beyond which a scene is wild.
        has_field: False when the band had too few trusted scenes.
    """

    dx_field: np.ndarray
    dy_field: np.ndarray
    field_source: np.ndarray
    deviation: np.ndarray
    trusted: np.ndarray
    wild: np.ndarray
    replace: np.ndarray
    reason: list[str] = field(default_factory=list)
    sigma: float = float("nan")
    threshold: float = float("nan")
    has_field: bool = False

    @property
    def n_trusted(self) -> int:
        """Number of trusted scenes."""
        return int(np.sum(self.trusted))


def scene_offsets_arcmin(ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scene positions as offsets on the sky from the band's median, in arcmin.

    East is +x. RA differences are wrapped to (-180, 180] degrees so that a
    field across RA = 0 stays contiguous.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    if not len(ra):
        return ra.copy(), dec.copy()

    def wrap(d: np.ndarray) -> np.ndarray:
        return (d + 180.0) % 360.0 - 180.0

    # the median of the RAs themselves is wrong across RA = 0: take it of
    # the differences from one of them
    ra0 = float(ra[0] + np.median(wrap(ra - ra[0])))
    dec0 = float(np.median(dec))
    cosd = np.cos(np.radians(dec0))
    x = wrap(ra - ra0) * cosd * 60.0
    y = (dec - dec0) * 60.0
    return x, y


def field_check(
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    n_anchor: np.ndarray,
    flag: np.ndarray,
    saturated: np.ndarray,
    rule: FieldRule = FieldRule(),
) -> FieldCheck:
    """The shift field at every scene of a band, and which scenes went wild.

    Args:
        x, y: Scene centers, arcmin on the sky (:func:`scene_offsets_arcmin`).
        dx, dy: Each scene's fitted shift, fit pixels.
        n_anchor: Astrometric anchors of each scene's fit.
        flag: Convergence verdict as ``flag_astrom`` writes it before the
            check: 0 converged, 1 not converged, -1 no shift fitted.
        saturated: The scene is a saturated group (all members saturated).
        rule: The numbers of the check.

    Returns:
        The field, deviation and verdict per scene (see :class:`FieldCheck`).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    shift = np.column_stack([np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)])
    n_anchor = np.asarray(n_anchor, dtype=int)
    flag = np.asarray(flag, dtype=int)
    saturated = np.asarray(saturated, dtype=bool)
    n = len(x)
    if not (len(y) == len(shift) == len(n_anchor) == len(flag) == len(saturated) == n):
        raise ValueError("field_check: all inputs need one entry per scene")
    if np.any(~np.isin(flag, (-1, 0, 1))):
        raise ValueError(
            "field_check: flag must be -1, 0 or 1 (the verdict before the check); "
            f"got {sorted(set(flag.tolist()) - {-1, 0, 1})}"
        )

    trusted = (flag == 0) & (n_anchor >= rule.min_anchors) & ~saturated
    # a shift of the scene's own in hand: converged, or the last iterate of a
    # scene that did not converge (a run before #137); one that fell back to
    # zero (#137) carries none
    moved = np.any(shift != 0.0, axis=1)
    fitted = (n_anchor >= 1) & ~saturated & ((flag == 0) | ((flag == 1) & moved))
    it, ifit = np.flatnonzero(trusted), np.flatnonzero(fitted)
    fld = np.zeros((n, 2), dtype=float)
    source = np.full(n, SOURCE_ZERO, dtype=object)
    has_field = len(it) >= rule.min_trusted
    r1, r2 = rule.radius_arcmin, WIDE_RADIUS_FACTOR * rule.radius_arcmin
    if has_field:
        for i in range(n):
            d = np.hypot(x[it] - x[i], y[it] - y[i])
            d[it == i] = np.inf  # leave the scene itself out
            near = d < r1
            if near.sum() >= MIN_NEAR:
                fld[i], source[i] = np.median(shift[it][near], axis=0), SOURCE_TRUSTED_R1
                continue
            idx = np.argsort(d)[:K_NEAREST]
            idx = idx[d[idx] < r2]
            if len(idx) >= MIN_NEAR:
                fld[i], source[i] = np.median(shift[it][idx], axis=0), SOURCE_TRUSTED_R2
                continue
            d = np.hypot(x[ifit] - x[i], y[ifit] - y[i])
            near = (d < r2) & (ifit != i)
            if near.sum() >= MIN_NEAR:
                fld[i], source[i] = np.median(shift[ifit][near], axis=0), SOURCE_FITTED_R2
                continue
            fld[i], source[i] = np.nan, SOURCE_NONE
        local = source != SOURCE_NONE
        from_trusted = trusted & np.isin(source, (SOURCE_TRUSTED_R1, SOURCE_TRUSTED_R2))
        resid = np.hypot(*(shift[from_trusted] - fld[from_trusted]).T)
        sigma = float(np.median(resid) / MEDIAN_R_PER_SIGMA) if len(resid) else float("nan")
        threshold = max(rule.nsigma * sigma, rule.floor_px) if len(resid) else rule.floor_px
    else:
        local = np.ones(n, dtype=bool)
        sigma = float("nan")
        threshold = rule.abs_px

    deviation = np.hypot(*(shift - fld).T)
    # never fitted a shift (no anchors, not a saturated group): it takes the
    # field where there is one (F148) and stays at zero otherwise
    no_shift = (flag < 0) & ~saturated
    with np.errstate(invalid="ignore"):
        off = deviation > threshold  # NaN (no field) compares False
    not_conv = flag == 1
    wild = local & ((~no_shift & (off | not_conv | saturated)) | (no_shift & has_field))
    # moved only where that changes something: against a zero reference, a
    # scene already at zero (fallen back, or fitted without shift) stays
    replace = wild & (has_field | moved)
    reason = [
        "; ".join(r for r, hit in ((REASON_DEVIATION, off[i] and not no_shift[i]),
                                   (REASON_NOT_CONVERGED, not_conv[i]),
                                   (REASON_SATURATED, saturated[i]),
                                   (REASON_NO_SHIFT, no_shift[i])) if hit)
        if wild[i] else ""
        for i in range(n)
    ]
    return FieldCheck(
        dx_field=fld[:, 0].copy(), dy_field=fld[:, 1].copy(),
        field_source=source.astype(str), deviation=deviation,
        trusted=trusted, wild=wild, replace=replace, reason=reason, sigma=sigma,
        threshold=float(threshold), has_field=bool(has_field),
    )


def check_table(scenes: Table, rule: FieldRule = FieldRule()) -> tuple[Table, FieldCheck]:
    """Run :func:`field_check` on a per-scene table.

    Args:
        scenes: One row per scene with ``id``, ``ra``, ``dec``, ``n_anchor``,
            ``dx_fit``, ``dy_fit`` (the shift the scene's own fit left),
            ``flag`` (-1/0/1 as in :func:`field_check`) and ``saturated``.
        rule: The numbers of the check.

    Returns:
        A copy of ``scenes`` with ``dx_field``, ``dy_field``, ``field_source``,
        ``deviation``, ``trusted``, ``wild``, ``replace`` and ``reason`` added (``meta``
        holds ``sigma``, ``threshold``, ``has_field``, ``n_trusted``), and the
        check itself.
    """
    x, y = scene_offsets_arcmin(scenes["ra"], scenes["dec"])
    chk = field_check(x, y, scenes["dx_fit"], scenes["dy_fit"], scenes["n_anchor"],
                      scenes["flag"], scenes["saturated"], rule)
    out = Table(scenes, copy=True)
    out["dx_field"] = chk.dx_field
    out["dy_field"] = chk.dy_field
    out["field_source"] = chk.field_source
    out["deviation"] = chk.deviation
    out["trusted"] = chk.trusted
    out["wild"] = chk.wild
    out["replace"] = chk.replace
    out["reason"] = np.array(chk.reason, dtype=str) if len(out) else np.array([], dtype=str)
    out.meta.update(sigma=chk.sigma, threshold=chk.threshold, has_field=chk.has_field,
                    n_trusted=chk.n_trusted)
    return out, chk


def read_scene_table(scene_catalog: str | Path, fit_table: str | Path, ifilt: int = 1) -> Table:
    """The per-scene input of :func:`check_table` from a finished run's files.

    Reads ``<name>_scene_catalog.csv`` (positions, anchors, shifts) and
    ``<name>_fit_table.fits``: a scene is a saturated group when every source
    of it (``scene_<ifilt>``) carries a ``FLAG_SATURATED_*`` group; the
    convergence verdict comes from the ``SCENES`` extension's
    ``astrom_converged`` when present, which survives the check, and from the
    catalog's ``flag_astrom`` otherwise. The fitted shift is ``dx_fit``,
    ``dy_fit`` where the catalog has them (runs with the check) and ``dx``,
    ``dy`` before.

    Raises:
        ValueError: If the catalog carries ``flag_astrom`` 2 and the fit table
            no ``SCENES`` extension to recover the verdict from.
    """
    from astropy.io import fits

    cat = Table.read(str(scene_catalog), format="ascii.csv")
    ids = np.asarray(cat["id"], dtype=int)
    with fits.open(fit_table, memmap=True) as hdul:
        src = hdul[1].data
        scene_of = np.asarray(src[f"scene_{ifilt}"], dtype=int)
        sat_cols = [c for c in src.columns.names if c.startswith("FLAG_SATURATED_")]
        sat = np.zeros(len(scene_of), dtype=bool)
        for c in sat_cols:
            sat |= np.asarray(src[c], dtype=int) != 0
        conv = None
        if "SCENES" in hdul:
            sc = hdul["SCENES"].data
            conv = dict(zip(np.asarray(sc["id"], dtype=int).tolist(),
                            np.asarray(sc["astrom_converged"], dtype=int).tolist()))
    # a scene is a saturated group when it has members and all are saturated
    n_mem = np.bincount(scene_of[scene_of > 0], minlength=ids.max(initial=0) + 1)
    n_sat = np.bincount(scene_of[(scene_of > 0) & sat], minlength=len(n_mem))
    saturated = np.array([0 < i < len(n_mem) and n_mem[i] > 0 and n_sat[i] == n_mem[i]
                          for i in ids], dtype=bool)

    written = np.asarray(cat["flag_astrom"], dtype=int)
    if conv is not None:
        # astrom_converged: 1 converged, 0 not, -1 no shift fitted
        flag = np.array([{1: 0, 0: 1}.get(conv.get(int(i), -1), -1) for i in ids], dtype=int)
    elif np.any(written == 2):
        raise ValueError(f"{Path(scene_catalog).name} has flag_astrom 2 and "
                         f"{Path(fit_table).name} no SCENES extension: the "
                         "convergence verdict of the replaced scenes is lost")
    else:
        flag = written

    has_fit = "dx_fit" in cat.colnames
    return Table({
        "id": ids,
        "ra": np.asarray(cat["ra"], dtype=float),
        "dec": np.asarray(cat["dec"], dtype=float),
        "n_anchor": np.asarray(cat["n_anchor"], dtype=int),
        "dx_fit": np.asarray(cat["dx_fit" if has_fit else "dx"], dtype=float),
        "dy_fit": np.asarray(cat["dy_fit" if has_fit else "dy"], dtype=float),
        "flag": flag,
        "saturated": saturated,
        "flag_astrom": written,
    })


#: Map colors: scene classes, and the ring of a wild scene (always labeled).
COLORS = {"normal": "#2a78d6", "saturated": "#eb6834", "none": "#8a8a86",
          "field": "#1a1a19", "wild": "#c2185b"}
#: Reference arrows by where the field came from (the legend names each).
SOURCE_COLORS = {SOURCE_TRUSTED_R1: "#1a1a19", SOURCE_TRUSTED_R2: "#1a1a19",
                 SOURCE_FITTED_R2: "#7b3fa0", SOURCE_ZERO: "#1a1a19"}


def plot_field_check(
    table: Table,
    *,
    save: str | Path | None = None,
    title: str = "",
    pix_to_sky: np.ndarray | None = None,
    pixel_scale_mas: float | None = None,
    replaced: bool = True,
):
    """Sky map of the scene shifts with the wild scenes marked.

    One arrow per scene from its center along its fitted shift (``dx_fit``,
    ``dy_fit``), on a common scale where the wild threshold is 4% of the map;
    saturated groups as squares, scenes that did not converge with a black
    edge, scenes without a fitted shift as gray crosses, and the scenes the
    check replaces ringed, each with a thin arrow for the reference shift it
    was given: black from trusted neighbors (or zero), purple from the local
    fitted field. Scenes with no neighbors to take a field from are marked
    with a gray ring.

    Args:
        table: The output of :func:`check_table`.
        save: Write the figure here.
        title: Leading part of the title.
        pix_to_sky: 2x2 matrix taking a fit-grid shift (dx, dy) to a direction
            on the sky (east, north); default north up, east left
            (``[[-1, 0], [0, 1]]``).
        pixel_scale_mas: Fit-grid pixel in mas, to label the scale key.
        replaced: The scenes were re-solved at the reference (the run); False
            for a check of a run made without it.

    Returns:
        ``(fig, ax)``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    m = np.array([[-1.0, 0.0], [0.0, 1.0]]) if pix_to_sky is None else np.asarray(pix_to_sky, float)
    x, y = scene_offsets_arcmin(table["ra"], table["dec"])
    fit = m @ np.vstack([np.asarray(table["dx_fit"], float), np.asarray(table["dy_fit"], float)])
    fld = m @ np.vstack([np.asarray(table["dx_field"], float), np.asarray(table["dy_field"], float)])
    sat = np.asarray(table["saturated"], bool)
    flag = np.asarray(table["flag"], int)
    wild = np.asarray(table["wild"], bool)
    repl = np.asarray(table["replace"], bool)
    src = np.asarray(table["field_source"], str) if "field_source" in table.colnames \
        else np.full(len(table), SOURCE_ZERO)
    none = (flag < 0) & ~sat
    thresh = float(table.meta.get("threshold", 1.0)) or 1.0
    span = max(np.ptp(x) if len(x) else 0.0, np.ptp(y) if len(y) else 0.0, 0.5)
    k = 0.04 * span / thresh  # arcmin of map per fit pixel of shift

    fig, ax = plt.subplots(figsize=(8.5, 8.0))
    for i in range(len(table)):
        if src[i] == SOURCE_NONE:
            ax.plot(x[i], y[i], "o", ms=13, mfc="none", mec=COLORS["none"], mew=1.0, zorder=5)
        if repl[i]:
            ax.plot(x[i], y[i], "o", ms=13, mfc="none", mec=COLORS["wild"], mew=1.4, zorder=5)
            ax.annotate("", xy=(x[i] + fld[0, i] * k, y[i] + fld[1, i] * k), xytext=(x[i], y[i]),
                        arrowprops=dict(arrowstyle="-|>", color=SOURCE_COLORS[src[i]], lw=0.7,
                                        mutation_scale=6, shrinkA=0, shrinkB=0), zorder=6)
        if none[i]:
            ax.plot(x[i], y[i], "x", color=COLORS["none"], ms=4, mew=1.0, zorder=2)
            continue
        col = COLORS["saturated" if sat[i] else "normal"]
        ax.annotate("", xy=(x[i] + fit[0, i] * k, y[i] + fit[1, i] * k), xytext=(x[i], y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2 if sat[i] else 0.8,
                                    mutation_scale=7, shrinkA=0, shrinkB=0), zorder=3)
        ax.plot(x[i], y[i], "s" if sat[i] else "o", ms=5 if sat[i] else 3, color=col,
                mec="#1a1a19" if flag[i] == 1 else col, mew=1.2 if flag[i] == 1 else 0.5, zorder=4)

    pad = 0.1 * span
    xlo, xhi = (x.min() - pad, x.max() + pad) if len(x) else (-1, 1)
    ylo, yhi = (y.min() - pad, y.max() + pad) if len(y) else (-1, 1)
    ax.set_xlim(xhi, xlo)  # east left
    ax.set_ylim(ylo, yhi)
    ax.set_aspect("equal")
    ax.grid(color="#e4e3df", lw=0.5)
    # scale key: the wild threshold
    kx, ky = xhi - 0.05 * span, ylo + 0.05 * span
    ax.annotate("", xy=(kx - thresh * k, ky), xytext=(kx, ky),
                arrowprops=dict(arrowstyle="-|>", color="#1a1a19", lw=0.8, mutation_scale=7))
    key = f"{thresh:.2f} px" + (f" = {thresh * pixel_scale_mas:.0f} mas" if pixel_scale_mas else "")
    ax.text(kx - 0.5 * thresh * k, ky + 0.02 * span, key, fontsize=7, ha="center", color="#1a1a19")
    ax.set_xlabel("RA offset (arcmin, east left)")
    ax.set_ylabel("Dec offset (arcmin)")

    meta = table.meta
    reasons = np.asarray(table["reason"], str)[repl]
    counts = {r: int(sum(r in s for s in reasons)) for r in REASONS}
    kept = int((wild & ~repl).sum())
    nfit = int((src == SOURCE_FITTED_R2).sum())
    ref = (f"field of trusted neighbors, sigma {meta.get('sigma', np.nan):.2f} px"
           + (f" ({nfit} from the local fitted field)" if nfit else "")
           if meta.get("has_field") else "no field (too few trusted scenes): zero shift")
    ax.set_title(
        f"{title}{': ' if title else ''}{len(table)} scenes, {int(meta.get('n_trusted', 0))} trusted; "
        f"{ref}\n{int(repl.sum())} replaced (> {thresh:.2f} px: {counts[REASON_DEVIATION]}, "
        f"not converged: {counts[REASON_NOT_CONVERGED]}, saturated groups: "
        f"{counts[REASON_SATURATED]}, no shift fitted: {counts[REASON_NO_SHIFT]})"
        + (f"; {kept} wild already at zero" if kept else "")
        + (f"; {int((src == SOURCE_NONE).sum())} with no local field"
           if (src == SOURCE_NONE).any() else ""),
        fontsize=9, loc="left",
    )
    handles = [
        Line2D([], [], marker="o", ls="", color=COLORS["normal"], ms=4, label="fitted shift"),
        Line2D([], [], marker="s", ls="", color=COLORS["saturated"], ms=5, label="saturated group"),
        Line2D([], [], marker="o", ls="", color="white", mec="#1a1a19", mew=1.2, ms=5,
               label="not converged"),
        Line2D([], [], marker="x", ls="", color=COLORS["none"], ms=5, label="no shift fitted (0)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=COLORS["wild"], mew=1.4, ms=9,
               label=("shift replaced" if replaced else "would be replaced") + " (flag_astrom 2)"),
        Line2D([], [], color=SOURCE_COLORS[SOURCE_TRUSTED_R1], lw=0.8,
               label="reference shift: trusted neighbors (or 0)"),
        Line2D([], [], color=SOURCE_COLORS[SOURCE_FITTED_R2], lw=0.8,
               label="reference shift: local fitted field"),
        Line2D([], [], marker="o", ls="", mfc="none", mec=COLORS["none"], mew=1.0, ms=9,
               label="no local field: left as fitted"),
    ]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper left",
              bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig, ax
