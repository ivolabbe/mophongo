#!/usr/bin/env python
"""EAZY on a MINERVA mMIRI catalog: the release photo-z run with the mophongo MIRI bands added.

The release setups are in ``eazy/`` (one directory per catalog version, README there):
the NIRCam-only ``ZPiter`` runs the MINERVA catalogs were released with, and
Y. Asada's ``_wMIRI`` runs with aperture MIRI photometry. By default the setup is
the NIRCam run of the catalog the mMIRI columns were added to (header ``MIRIBASE``,
``n3.0_m3.1_v1.2.1`` -> ``n3.0_v1.2``), and every MIRI band with an ``f_<band>``
column is added at zeropoint 1, as Asada's runs do. ``f_aper_<band>`` (Asada's
fluxes, renamed by ``make_mmiri_catalog.py``) are not fitted.

    python run_eazy.py <mMIRI catalog> --inputs <eazy-photoz> --out v1                 # full run
    python run_eazy.py <mMIRI catalog> --inputs <eazy-photoz> --out v1 --mask-flag 4   # leave out MIRI fluxes flagged 4
    python run_eazy.py <catalog> --inputs ... --out control --no-miri --subset 4000 --release-zout <zout>
    python run_eazy.py <wMIRI catalog> --setup eazy/uds_n3.0_m3.1_v1.2.1_wMIRI --inputs ... --out asada \\
        --subset 2000 --release-zout <wMIRI zout>                                    # reproduce Asada's run

``--subset`` fits that many random ``use_phot = 1`` objects and, with
``--release-zout``, reports |dz|/(1+z) against the release: the check that the
setup reproduces the release before a full fit. ``--release-zout`` takes a path,
or a file name looked up where the site keeps its inputs (``sites.py``: the
OzStar data directory, where ``minerva_latest.py`` stages the release zout and
h5, or the local staged tree).

``--inputs`` (default ``$EAZYCODE``) is an eazy-photoz checkout, cloned by whoever
runs this (``git clone https://github.com/gbrammer/eazy-photoz``; UNCOVER used
commit 0499b4b), with ``FILTER.RES.latest`` at its top (link
``filters/FILTER.RES.latest`` and ``.info`` there). Needs eazy-py in the mophongo
environment (``pip install eazy==0.8.6``). Outputs: ``<catalog stem>.eazypy.zout.fits``
(the release zout columns plus ``u_v``, ``v_j``, ``uvj_class``) and ``.eazypy.h5``
in ``--out``. A full field (UDS 346k objects, EGS 521k) belongs on a compute node.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from mophongo import photoz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sites  # noqa: E402

log = logging.getLogger("eazy")

SETUPS = HERE / "eazy"
#: MINERVA catalog names: field, NIRCam image version, MIRI version, catalog version
NAME = re.compile(r"MINERVA-(?P<field>[A-Z]+)_(?P<n>n[\d.]+)(?:_(?P<m>m[\d.]+))?_v(?P<v>[\d.]+)_")


def nircam_setup(catalog: Path) -> Path:
    """The release NIRCam setup of ``catalog``: of its ``MIRIBASE`` when it is an mMIRI catalog.

    ``_wMIRI`` catalogs (``n3.0_m3.1_v1.2.1``) carry the NIRCam photometry of
    ``n3.0_v1.2``, so that is the run they map to.
    """
    base = str(fits.getheader(catalog, 1).get("MIRIBASE", catalog.name))
    m = NAME.match(base)
    if m is None:
        raise SystemExit(f"{base}: not a MINERVA catalog name; give --setup")
    # a MIRI catalog adds a patch number to the NIRCam catalog version: v1.2.1 -> v1.2
    version = m["v"] if m["m"] is None else m["v"].rsplit(".", 1)[0]
    directory = SETUPS / f"{m['field'].lower()}_{m['n']}_v{version}"
    if not directory.is_dir():
        raise SystemExit(f"no release setup {directory.name} in {SETUPS}; give --setup")
    return directory


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("catalog", type=Path)
    ap.add_argument("--inputs", type=Path, default=os.environ.get("EAZYCODE"),
                    help="eazy-photoz checkout (default $EAZYCODE)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (a version)")
    ap.add_argument("--site", choices=sites.SITES, default=sites.detect(),
                    help="where the inputs are (default: ozstar on the cluster, else local)")
    ap.add_argument("--setup", type=Path, help="release setup directory (default: from the catalog)")
    ap.add_argument("--no-miri", action="store_true", help="fit the setup's bands only")
    ap.add_argument("--mask-flag", type=int, default=0,
                    help="leave out MIRI fluxes whose miri_flag_<band> has any of these bits")
    ap.add_argument("--subset", type=int, default=0, help="fit this many random use_phot = 1 objects only")
    ap.add_argument("--release-zout", type=Path,
                    help="release zout to compare the subset with: a path, or a staged file name")
    ap.add_argument("--n-proc", type=int, default=8)
    args = ap.parse_args()
    if args.inputs is None:
        raise SystemExit("give --inputs or set EAZYCODE to an eazy-photoz checkout")
    if args.release_zout and not args.release_zout.is_file() and args.release_zout.name == str(args.release_zout):
        args.release_zout = sites.find_input(args.release_zout.name, args.site)

    setup = photoz.EazySetup.from_dir(args.setup or nircam_setup(args.catalog))
    header = fits.getheader(args.catalog, 1)
    columns = {header[f"TTYPE{i}"] for i in range(1, header["TFIELDS"] + 1)}
    fitted = setup.bands()
    miri = {b: n for b, n in photoz.MIRI_FILTERS.items() if f"f_{b}" in columns and b not in fitted}
    if not args.no_miri:
        setup = setup.with_bands(miri, zeropoint=1.0)
    log.info("setup %s: %d bands%s", setup.source, len(fitted),
             "" if args.no_miri or not miri else f" + MIRI {', '.join(miri)}")
    missing = sorted(c for c in setup.translate if c not in columns)
    if missing:
        raise SystemExit(f"{args.catalog.name} lacks {', '.join(missing)}")

    mask_bands = [b for b in photoz.MIRI_FILTERS if b in setup.bands() and f"miri_flag_{b}" in columns]
    dest = photoz.run(args.catalog, setup, args.out, args.inputs, n_proc=args.n_proc,
                      mask_flag=args.mask_flag, mask_bands=mask_bands, subset=args.subset)
    if args.subset and args.release_zout:
        new = Table.read(dest)
        ref = Table.read(args.release_zout)
        row = {int(i): k for k, i in enumerate(ref["id"])}
        k = np.array([row[int(i)] for i in new["id"]])
        stats = photoz.dz_stats(np.asarray(new["z_phot"]), np.asarray(ref["z_phot"])[k])
        log.info("subset against %s: %s", args.release_zout.name,
                 ", ".join(f"{key} {val:.4g}" for key, val in stats.items()))


if __name__ == "__main__":
    main()
