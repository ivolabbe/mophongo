#!/usr/bin/env python
"""MIRI flux scale of a MINERVA field from quiescent galaxies: MIRI fluxes against an EAZY fit without them.

The MINERVA counterpart of UNCOVER's ``checks/galaxy_flux_scale.py``. A finished EAZY run with the MIRI bands
(``run_eazy.py``, its ``.eazypy.h5``) is refitted at a fixed redshift (the catalog's ``z_spec`` where positive,
else the release z_phot) with every MIRI band masked, so the fit sees HST and NIRCam only; the MIRI flux of each
quiescent galaxy is divided by the flux that fit predicts. UVJ-quiescent galaxies of the release run are used:
their rest-frame 1 to 4 micron light is stellar, which the templates predict from NIRCam. Because the fit does not
see MIRI, one fit serves every set of MIRI photometry: ``--miri`` names the column prefixes to compare (mophongo
``f_``, Y. Asada's ``f_aper_`` in an mMIRI catalog built on a ``_wMIRI`` catalog).

    python galaxy_flux_scale.py --h5 <run>.eazypy.h5 --catalog <mMIRI catalog> \\
        --release-zout <release zout> --out <dir> --miri mophongo=f_ asada=f_aper_

Run where eazy-py and the h5 are (a full field takes some 50 GB): an OzStar compute node. Writes
``galaxy_flux_scale.{log,csv}`` into ``--out``.
"""
from __future__ import annotations

import argparse
import contextlib
import logging
import warnings
from pathlib import Path

import numpy as np
from astropy.table import Table

from mophongo.photoz import MIRI_FILTERS, uvj_class

log = logging.getLogger("galaxy_flux_scale")
#: Redshift bins
Z_BINS = ((0.2, 1.0), (1.0, 2.0), (2.0, 4.0))
MIN_SNR = 10.0
MIN_N = 5


def filled(table: Table, name: str) -> np.ndarray:
    """A column as a float array with masked entries set to NaN."""
    return np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan)


def median_and_error(ratio: np.ndarray) -> tuple[float, float]:
    """Median and its error from the scatter (1.4826 MAD / sqrt(n))."""
    med = float(np.median(ratio))
    return med, float(1.4826 * np.median(np.abs(ratio - med)) / np.sqrt(ratio.size))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--h5", type=Path, required=True, help="EAZY run with the MIRI bands (.eazypy.h5)")
    ap.add_argument("--catalog", type=Path, required=True, help="the catalog that run fitted (row-matched)")
    ap.add_argument("--release-zout", type=Path, required=True, help="release zout: z_phot and rest-frame UVJ")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--miri", nargs="+", default=["mophongo=f_"], metavar="LABEL=PREFIX",
                    help="MIRI photometry sets: catalog column prefix of the flux (error: e_ in its place)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(args.out / "galaxy_flux_scale.log", mode="w")])
    warnings.simplefilter("ignore")
    np.seterr(all="ignore")
    import eazy.hdf5

    h5 = args.h5.resolve()
    with contextlib.chdir(h5.parent):                 # eazy reads FILTER.RES.latest from the working directory
        ez = eazy.hdf5.initialize_from_hdf5(str(h5), verbose=False)
    cat, release = Table.read(args.catalog), Table.read(args.release_zout)
    assert np.array_equal(np.asarray(cat["id"]), np.asarray(ez.cat["id"]))
    assert np.array_equal(np.asarray(cat["id"]), np.asarray(release["id"]))
    z_spec = filled(cat, "z_spec")
    z_fix = np.where(z_spec > 0, z_spec, filled(release, "z_phot"))
    u_v = -2.5 * np.log10(filled(release, "restU") / filled(release, "restV"))
    v_j = -2.5 * np.log10(filled(release, "restV") / filled(release, "restJ"))
    quiescent = uvj_class(u_v, v_j) == 1

    columns = [c[2:] for c in ez.flux_columns]
    is_miri = np.array([c in MIRI_FILTERS for c in columns])
    ez.ok_data[:, is_miri] = False                   # fit_at_zbest leaves masked bands out
    ez.fit_at_zbest(zbest=z_fix.astype(ez.ARRAY_DTYPE), prior=False, beta_prior=False, get_err=False)
    predicted = ez.fmodel.copy()                     # catalog flux units, HST + NIRCam fit
    bands = [c for c in columns if c in MIRI_FILTERS]

    clean = np.ones(len(cat), dtype=bool)
    for band in bands:
        if f"miri_flag_{band}" in cat.colnames:
            clean &= np.asarray(cat[f"miri_flag_{band}"]) == 0
    galaxy = (np.asarray(cat["use_phot"]) == 1) & (np.asarray(cat["flag_star"]) == 0) & clean & quiescent \
        & (z_fix > 0)
    sets = dict(item.split("=", 1) for item in args.miri)
    log.info("%s: MIRI flux over the flux predicted by an EAZY fit without MIRI (%s, fixed redshift: z_spec, "
             "else the release z_phot).", args.catalog.name, h5.name)
    log.info("UVJ-quiescent galaxies of the release run, use_phot = 1, flag_star = 0, no MIRI flag, S/N > %g "
             "in the band. Cells: median +- error (n).\n", MIN_SNR)
    log.info("| band | set | " + " | ".join(f"{lo:g} < z < {hi:g}" for lo, hi in Z_BINS) + " |")
    log.info("|---|---|" + "---|" * len(Z_BINS))
    rows = []
    for band in ["f356w", "f444w"] + bands:
        k = columns.index(band)
        for label, prefix in (sets.items() if band in MIRI_FILTERS else [("catalog", "f_")]):
            fname, ename = f"{prefix}{band}", f"{prefix.replace('f_', 'e_', 1)}{band}"
            if fname not in cat.colnames or ename not in cat.colnames:
                continue
            flux, err = filled(cat, fname), filled(cat, ename)
            cells = []
            for lo, hi in Z_BINS:
                sel = galaxy & (z_fix >= lo) & (z_fix < hi) & (flux / err > MIN_SNR) & (predicted[:, k] > 0)
                if sel.sum() < MIN_N:
                    cells.append("")
                    continue
                med, e = median_and_error(flux[sel] / predicted[sel, k])
                cells.append(f"{med:.3f} +- {e:.3f} ({int(sel.sum())})")
                rows.append({"band": band, "set": label, "z_lo": lo, "z_hi": hi, "n": int(sel.sum()),
                             "ratio": med, "error": e,
                             "rest_micron": float(ez.pivot[k] / 1e4 / (1 + np.median(z_fix[sel])))})
            log.info(f"| {band} | {label} | " + " | ".join(cells) + " |")
    Table(rows).write(args.out / "galaxy_flux_scale.csv", overwrite=True)


if __name__ == "__main__":
    main()
