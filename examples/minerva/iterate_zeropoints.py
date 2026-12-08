#!/usr/bin/env python
"""Iterate the EAZY zeropoints of a MINERVA catalog the release way, with or without the MIRI bands.

``mophongo.photoz.iterate_zeropoints`` (aperpy ``eazy_photoz.py``, ``ITERATE_ZP``: 5 iterations on the
``use_phot`` sources with S/N > 10 in more than 6 bands, normalized to ``PRIOR_FILTER``), starting from
zeropoints of 1, with the release setup of the catalog (``eazy/<field>_<n>_v<ver>``, as ``run_eazy.py``).
By default only the release's HST and NIRCam bands enter; ``--with-miri free`` adds every MIRI band with an
``f_<band>`` column and iterates its zeropoint too, ``--with-miri fixed`` adds them with their zeropoint held at 1. Writes ``<stem>.zpiter.{fits,zeropoint}`` and a figure against the release
zeropoints into ``--out``.

    python iterate_zeropoints.py <catalog> --out <dir>/zp_nircam
    python iterate_zeropoints.py <wMIRI catalog> --out <dir>/zp_miri_fixed --with-miri fixed
    python iterate_zeropoints.py <wMIRI catalog> --out <dir>/zp_miri_free --with-miri free

Run with eazy-py installed (``pip install eazy==0.8.6``) and ``--inputs`` (or ``$EAZYCODE``) an
eazy-photoz checkout.
"""
from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from mophongo import photoz
from run_eazy import nircam_setup

log = logging.getLogger("zpiter")


def plot(table: Table, release: dict[int, float], path: Path, title: str) -> None:
    """Zeropoint correction against pivot wavelength: this iteration and the release's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor="#fcfcfa")
    ax.set_facecolor("#fcfcfa")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e4e4e0", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color="#52514e", linewidth=0.8)
    last = table.colnames[-1]
    pivot, zp = np.asarray(table["pivot"]), np.asarray(table[last])
    rel = np.array([release.get(int(n), np.nan) for n in table["f_number"]])
    ax.scatter(pivot, rel, s=46, facecolor="none", edgecolor="#8a8984", linewidth=1.2,
               label="release ZPiter (HST + NIRCam)", zorder=2)
    ax.scatter(pivot, zp, s=34, color="#2a6fdb", label=f"this run ({last.replace('zp_', 'iteration ')})", zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("pivot wavelength (micron)", color="#52514e")
    ax.set_ylabel("zeropoint correction", color="#52514e")
    ax.set_ylim(0.8, 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(title, fontsize=10, loc="left", color="#1d1d1b")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="#fcfcfa")
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("catalog", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="output directory (a version)")
    ap.add_argument("--inputs", type=Path, default=os.environ.get("EAZYCODE"),
                    help="eazy-photoz checkout (default $EAZYCODE)")
    ap.add_argument("--setup", type=Path, default=None, help="release setup directory (default: from the catalog)")
    ap.add_argument("--with-miri", choices=("fixed", "free"), default=None,
                    help="add the MIRI bands: zeropoint held at 1 (fixed) or iterated (free)")
    ap.add_argument("--niter", type=int, default=5)
    ap.add_argument("--n-proc", type=int, default=8)
    args = ap.parse_args()
    if args.inputs is None:
        ap.error("give --inputs or set $EAZYCODE")
    setup_dir = args.setup or nircam_setup(args.catalog)
    release = photoz.EazySetup.from_dir(setup_dir)
    setup = replace(release, zeropoints={})              # start at 1, as the release run
    if args.with_miri:
        cols = set(Table.read(args.catalog, memmap=True).colnames)
        miri = {b: n for b, n in photoz.MIRI_FILTERS.items() if f"f_{b}" in cols and f"e_{b}" in cols}
        setup = setup.with_bands(miri)
        log.info("MIRI bands added: %s", ", ".join(miri))
    fixed = tuple(miri.values()) if args.with_miri == "fixed" else ()
    table_path = photoz.iterate_zeropoints(args.catalog, setup, args.out, args.inputs, niter=args.niter,
                                           n_proc=args.n_proc, fixed=fixed)
    table = Table.read(table_path)
    last = table.colnames[-1]
    log.info("%-8s %6s %8s %8s %8s", "band", "filter", "pivot", "this run", "release")
    for row in table:
        log.info("%-8s %6d %8.3f %8.3f %8.3f", row["band"], row["f_number"], row["pivot"], row[last],
                 release.zeropoints.get(int(row["f_number"]), np.nan))
    miri_text = {None: "", "fixed": " + MIRI (held at 1)", "free": " + MIRI (iterated)"}[args.with_miri]
    title = (f"{Path(args.catalog).stem}: zeropoints iterated on HST + NIRCam{miri_text}, "
             f"normalized to F{release.params.get('PRIOR_FILTER', '?')}")
    plot(table, release.zeropoints, table_path.with_suffix(".png"), title)


if __name__ == "__main__":
    main()
