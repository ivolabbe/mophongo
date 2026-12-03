#!/usr/bin/env python
"""Stage the MINERVA SUPER catalogs for mophongo: the release catalog plus four columns.

Per field, the catalog ``make_minerva_configs.py`` finds is read and written to
``MINERVA/data/stage/catalogs/<catalog stem>_mophongo.fits`` with

    fauto_filled, kron_radius_circ_filled   Kron columns defined for every source
                                            (``mophongo.catalog_prep.add_kron_fill``)
    tot_cor_cen, tot_cor_cen_src            aperture-to-total for a centered aperture
                                            (``mophongo.catalog_prep.add_totcor_centered``)

and nothing else changed, row for row. ``make_minerva_configs.py`` then points
the configs at the staged file and names those columns in ``fit.phot``.

The second pair corrects the aperpy offset: UDS v1.2.1 and EGS v1.3.1 measured
their color apertures one pixel right and up of every source (562 and 336
stars reproduce the catalog F444W flux exactly at x + 1, y + 1; see mophongo
``docs/TOTAL_CORRECTIONS.md`` section 4). A catalog that does not pass that
check is not staged: COSMOS v1.0.1 is centered, and its aperture fluxes are
0.90 of the ``n3.0`` mosaic's, so it keeps the release catalog until that is
understood.

    python stage_catalogs.py            # every field
    python stage_catalogs.py uds egs    # selected fields

The staged catalogs are not on CANFAR. For OzStar, ``../ozstar/upload_local.py``
sends them (and finds the mosaics already in ``<base>/data``). Run with the
mophongo environment; the EGS F444W mosaic takes 5 GB of memory.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_minerva_configs as mmc  # noqa: E402
from mophongo import catalog_prep  # noqa: E402

log = logging.getLogger("stage_catalogs")

#: Detection-stack suffix of the SUPER catalogs' Kron and color-aperture flux columns.
DET_STACK = "KRON"


def stage(rel: mmc.Release) -> Path | None:
    """Write the staged catalog of one field; None when the field cannot be staged."""
    root = mmc.DATA / rel.local
    sci_hi = mmc._find(root / rel.nircam, "*-f444w-clear_drc_sci_bkgsub.fits", "F444W bkgsub sci")
    catalog = mmc._find_release(root, rel.cat_dir, "*SUPER_CATALOG*.fits", "SUPER catalog",
                                exclude=".eazypy.")
    if sci_hi is None or catalog is None:
        return None
    out = mmc.staged_catalog(catalog)
    if out.exists():
        log.info("%s: have %s", rel.local, out.name)
        return out
    log.info("%s: %s", rel.local, catalog.name)
    tab = Table.read(catalog)
    catalog_prep.add_kron_fill(tab, DET_STACK)
    try:
        catalog_prep.add_totcor_centered(tab, sci_hi)
    except ValueError as err:
        log.warning("%s: not staged: %s", rel.local, err)
        return None
    tab.meta["ORIGFILE"] = catalog.name
    tab.meta["STAGED"] = "fauto_filled, kron_radius_circ_filled, tot_cor_cen, tot_cor_cen_src"
    tab.meta["TCORIMG"] = sci_hi.name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tab.write(tmp, format="fits", overwrite=True)
    tmp.rename(out)
    log.info("%s: wrote %s (%d rows, %d columns)", rel.local, out, len(tab), len(tab.colnames))
    return out


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    want = set(argv)
    for rel in mmc.RELEASES:
        if not want or rel.field in want:
            stage(rel)


if __name__ == "__main__":
    main(sys.argv[1:])
