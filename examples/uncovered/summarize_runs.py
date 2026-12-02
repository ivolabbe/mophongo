#!/usr/bin/env python
"""One line per Abell 2744 run: depth, colors, astrometry flags, estimator coverage.

Reads the small outputs of finished runs (fit table, scene catalog, log), as
``./oz.sh fetch`` leaves them or as a local run writes them, and prints a
Markdown table. Colors are against the catalog's F444W total flux.

    ./oz.sh fetch a2744_f770w a2744_f1000w
    python summarize_runs.py ../../scratch/ozstar/out/a2744_f*w
    python summarize_runs.py a2744_f770w            # a local run directory
"""
from __future__ import annotations

import csv
import logging
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.table import Table, join

log = logging.getLogger("summary")

CATALOG = (Path.home() / "Astro/PROJECTS/UNCOVER/sci/miri/data/A2744/v5.4.1"
           / "UNCOVER_v5.4.1_LW_SUPER_CATALOG_row1.fits")
#: AB magnitude of one data unit (10 nJy)
ZEROPOINT = 28.9


def filled(column) -> np.ndarray:
    """A table column as floats, masked entries as NaN."""
    return np.asarray(np.ma.filled(column.astype(float), np.nan))


def summarize(run: Path, cat: Table) -> dict[str, str]:
    """The table row of one run directory."""
    table = Table.read(next(run.glob("*_fit_table.fits")), hdu=1)
    scenes = list(csv.DictReader(open(next(run.glob("*_scene_catalog.csv")))))
    j = join(table, cat, keys="id")
    flux, err, f444 = filled(j["flux_1_total"]), filled(j["err_1_total"]), filled(j["f_f444w"])
    snr = flux / err
    with np.errstate(all="ignore"):
        color = -2.5 * np.log10(f444 / flux)
    use = (np.asarray(j["use_phot"]) == 1) & np.isfinite(color)

    def median_color(limit: float) -> str:
        sel = use & (snr > limit)
        return f"{np.median(color[sel]):+.2f} ({sel.sum()})" if sel.any() else "-"

    flagged = filled(j["flag_astrom_1"]) != 0
    chi2 = np.array([float(s["chi2_dof"]) for s in scenes])
    chi2 = chi2[np.isfinite(chi2)]
    logs = sorted(run.glob("*.log"))
    took = re.findall(r"finished in ([\d.]+)s", logs[-1].read_text()) if logs else []
    return {
        "run": run.name,
        "sources": str(len(j)),
        "S/N > 5": str(int((snr > 5).sum())),
        "5 sigma (AB)": f"{ZEROPOINT - 2.5 * np.log10(5 * np.nanmedian(err)):.2f}",
        "[F444W] - band, S/N > 5 (n)": median_color(5),
        "S/N > 20 (n)": median_color(20),
        "scenes": str(len(scenes)),
        "scenes flagged": str(sum(s["flag_astrom"] not in ("0", "0.0") for s in scenes)),
        "sources in flagged scenes": f"{100 * flagged.mean():.1f}%",
        "chi2/dof median": f"{np.median(chi2):.2f}" if len(chi2) else "-",
        "est3 set": f"{100 * np.isfinite(filled(j['ap_flux_est3_1'])).mean():.1f}%",
        "wall (min)": f"{float(took[-1]) / 60:.0f}" if took else "-",
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.simplefilter("ignore")
    cat = Table.read(CATALOG)["id", "f_f444w", "use_phot"]
    rows = []
    for arg in sys.argv[1:]:
        run = Path(arg)
        if not list(run.glob("*_fit_table.fits")):
            log.warning("%s: no fit table, skipped", run)
            continue
        rows.append(summarize(run, cat))
    if not rows:
        return
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for row in rows:
        print("| " + " | ".join(row[k] for k in keys) + " |")


if __name__ == "__main__":
    main()
