#!/usr/bin/env python
"""Maps of the EAZY zeropoint residual across a field, per band, and of the flux ratio of two catalogs.

``resid``: the per-source residuals that ``iterate_zeropoints.py`` writes (``<stem>.zpiter.resid.fits``:
flux x final zeropoint / model for the sources of its last iteration). Each panel is one band: the median of
that ratio in cells on the sky, on a diverging scale centered on 1, so a zeropoint that varies across the field
(between pointings, detectors or programs) shows as structure; the title gives the band's median and the
scatter of the cell medians.

``ratio``: the median of ``A / B`` of one flux column in two row-matched catalogs (e.g. mophongo's MIRI over
Y. Asada's), for sources with S/N > 20 in both, per cell.

    python zeropoint_maps.py resid <run>/<stem>.zpiter.resid.fits --out maps.png --bands f770w f1280w
    python zeropoint_maps.py ratio <mMIRI catalog> --columns f_f770w:f_aper_f770w ... --out ratio.png
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

log = logging.getLogger("zp_maps")
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"
MIN_N = 5


def cell_median(ra: np.ndarray, dec: np.ndarray, value: np.ndarray, cell_arcmin: float
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median of ``value`` in square cells of ``cell_arcmin`` on the sky (RA scaled by cos Dec).

    Returns:
        Cell edges in RA and Dec (degrees), the median per cell (NaN with fewer than MIN_N), and the counts.
    """
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(value)
    ra, dec, value = ra[ok], dec[ok], value[ok]
    cosd = np.cos(np.deg2rad(np.median(dec)))
    step = cell_arcmin / 60
    ra_edges = np.arange(ra.min(), ra.max() + step / cosd, step / cosd)
    dec_edges = np.arange(dec.min(), dec.max() + step, step)
    i = np.clip(np.digitize(ra, ra_edges) - 1, 0, len(ra_edges) - 2)
    j = np.clip(np.digitize(dec, dec_edges) - 1, 0, len(dec_edges) - 2)
    med = np.full((len(dec_edges) - 1, len(ra_edges) - 1), np.nan)
    count = np.zeros_like(med, dtype=int)
    for jj, ii in set(zip(j, i)):
        sel = (i == ii) & (j == jj)
        count[jj, ii] = int(sel.sum())
        if sel.sum() >= MIN_N:
            med[jj, ii] = float(np.median(value[sel]))
    return ra_edges, dec_edges, med, count


def panel_grid(n: int) -> tuple[plt.Figure, np.ndarray]:
    """A figure with ``n`` map panels, up to four per row."""
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.2 * nrow + 0.6), facecolor=SURFACE,
                             squeeze=False, gridspec_kw={"wspace": 0.35, "hspace": 0.45})
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes


def draw(ax: plt.Axes, ra_edges: np.ndarray, dec_edges: np.ndarray, med: np.ndarray, title: str,
         span: float) -> matplotlib.collections.QuadMesh:
    """One map: the cell medians on a diverging scale 1 +- ``span``, RA increasing to the left."""
    ax.set_facecolor("#efeee9")
    mesh = ax.pcolormesh(ra_edges, dec_edges, med, cmap="RdBu_r", vmin=1 - span, vmax=1 + span, shading="flat")
    ax.invert_xaxis()
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(dec_edges))))
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.tick_params(labelsize=7.5, colors=INK_2)
    ax.set_xlabel("RA (deg)", fontsize=8, color=INK_2)
    ax.set_ylabel("Dec (deg)", fontsize=8, color=INK_2)
    return mesh


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("resid", "ratio"))
    ap.add_argument("table", type=Path, help="residual table (resid) or catalog (ratio)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bands", nargs="*", default=None, help="resid: bands to map (default: all)")
    ap.add_argument("--columns", nargs="*", default=[], metavar="A:B", help="ratio: flux columns A over B")
    ap.add_argument("--cell", type=float, default=1.0, help="cell size, arcmin")
    ap.add_argument("--span", type=float, default=0.15, help="color scale is 1 +- span")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    tab = Table.read(args.table)
    ra = np.ma.filled(np.ma.asarray(tab["ra"], dtype=float), np.nan)
    dec = np.ma.filled(np.ma.asarray(tab["dec"], dtype=float), np.nan)
    maps = []
    if args.mode == "resid":
        bands = args.bands or [c[2:] for c in tab.colnames if c.startswith("r_")]
        for band in bands:
            maps.append((band.upper(), np.ma.filled(np.ma.asarray(tab[f"r_{band}"], dtype=float), np.nan)))
    else:
        for pair in args.columns:
            a, b = pair.split(":")
            fa, fb = (np.ma.filled(np.ma.asarray(tab[c], dtype=float), np.nan) for c in (a, b))
            ea, eb = (np.ma.filled(np.ma.asarray(tab[c.replace("f_", "e_", 1)], dtype=float), np.nan) for c in (a, b))
            good = (fa / ea > 20) & (fb / eb > 20)
            if "use_phot" in tab.colnames:
                good &= np.asarray(tab["use_phot"]) == 1
            maps.append((f"{a} / {b}", np.where(good, fa / fb, np.nan)))
    fig, axes = panel_grid(len(maps))
    log.info("| map | n | median | scatter of cell medians | cells |")
    log.info("|---|---|---|---|---|")
    mesh = None
    for ax, (label, value) in zip(axes.flat, maps):
        ra_e, dec_e, med, count = cell_median(ra, dec, value, args.cell)
        n = int(np.isfinite(value).sum())
        glob = float(np.nanmedian(value)) if n else np.nan
        cells = med[np.isfinite(med)]
        scatter = float(1.4826 * np.median(np.abs(cells - np.median(cells)))) if cells.size > 2 else np.nan
        log.info("| %s | %d | %.3f | %.3f | %d |", label, n, glob, scatter, cells.size)
        mesh = draw(ax, ra_e, dec_e, med, f"{label}\nmedian {glob:.3f}, cell scatter {scatter:.3f}, n {n}",
                    args.span)
    if mesh is not None:
        cbar = fig.colorbar(mesh, ax=axes.ravel().tolist(), shrink=0.8, pad=0.02)
        cbar.set_label("flux x zeropoint / model" if args.mode == "resid" else "ratio", color=INK_2)
    fig.suptitle(args.title or f"{args.table.name}: median per {args.cell:g}' cell (min {MIN_N} sources)",
                 fontsize=10.5, color=INK, x=0.02, ha="left")
    fig.savefig(args.out, dpi=130, facecolor=SURFACE, bbox_inches="tight")
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
