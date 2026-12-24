#!/usr/bin/env python
"""Stage the MINERVA SUPER catalogs for mophongo: the release catalog plus four columns.

Per field, the catalog ``make_minerva_configs.py`` finds is read and written to
``MINERVA/data/stage/catalogs/`` with

    fauto_filled, kron_radius_circ_filled   Kron columns defined for every source
                                            (``mophongo.catalog_prep.add_kron_fill``)
    tot_cor_cen, tot_cor_cen_src            aperture-to-total for a centered aperture
                                            (``mophongo.catalog_prep.add_totcor_per_source``)

and nothing else changed, row for row. ``make_minerva_configs.py`` then points
the configs at the staged file and names those columns in ``fit.phot``.

The second pair corrects the aperpy offset: UDS v1.2.1 and EGS v1.3.1 measured
their color apertures one pixel right and up of every source (562 and 336
stars reproduce the catalog F444W flux exactly at x + 1, y + 1; see mophongo
``docs/TOTAL_CORRECTIONS.md`` section 4). Each source gets the ratio of its own
two apertures; it is NaN where the F444W flux or an aperture sum is not positive,
and ``ap_flux_est3`` stays unset there. A catalog that does not pass that
check is not staged: COSMOS v1.0.1 is centered, and its aperture fluxes are
0.90 of the ``n3.0`` mosaic's, so it keeps the release catalog until that is
understood.

    python stage_catalogs.py            # every field
    python stage_catalogs.py uds egs    # selected fields
    python stage_catalogs.py --catalog <release fits> --sci <F444W bkgsub sci> \\
        --wht <F444W wht> --segmap <release segmap> --out-dir <dir>

The staged file is named after the release with one more version level
(``make_minerva_configs.staged_name``: ``v1.2.1`` -> ``v1.2.1.3``, ``v1.3`` ->
``v1.3.0.3``); its header card ``ORIGFILE`` names the release catalog. The
third form stages one catalog from explicit paths, which is how the catalogs
are made on OzStar, next to the mosaics in the shared ``$OZSTAR_MINERVA`` (``<field>/catalogs/``, ``<field>/mosaics/``); they are then listed
in ``../ozstar/fred_catalogs_stage.tsv`` (``fred:`` rows), which ``ozify.py`` and
``make_minerva_configs.py`` read. A catalog staged on this machine goes to OzStar
with ``../ozstar/upload_local.py``. Run with the mophongo environment; the EGS
F444W mosaic, weight and segmap take 15 GB of memory.
"""
from __future__ import annotations

import argparse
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
    wht_hi = mmc._find(root / rel.nircam, "*-f444w-clear_drc_wht.fits", "F444W wht")
    segmap = mmc._find_release(root, rel.seg_dir, "*ACS+WEBB*SEGMAP.fits", "segmap")
    catalog = mmc._find_release(root, rel.cat_dir, "*ACS+WEBB*SUPER_CATALOG*.fits", "SUPER catalog",
                                exclude=mmc.CATALOG_EXCLUDE)
    if sci_hi is None or wht_hi is None or segmap is None or catalog is None:
        return None
    return stage_file(catalog, sci_hi, wht_hi, segmap, mmc.staged_catalog(catalog))


def stage_file(catalog: Path, sci_hi: Path, wht_hi: Path, segmap: Path, out: Path) -> Path | None:
    """Write ``out``: ``catalog`` plus the four columns; None when the catalog fails the check."""
    if out.exists():
        log.info("have %s", out.name)
        return out
    log.info("%s", catalog.name)
    tab = Table.read(catalog)
    catalog_prep.add_kron_fill(tab, DET_STACK)
    try:
        catalog_prep.add_totcor_per_source(tab, sci_hi, wht_hi, segmap)
    except ValueError as err:
        log.warning("%s: not staged: %s", catalog.name, err)
        return None
    tab.meta["ORIGFILE"] = catalog.name
    tab.meta["STAGED"] = "fauto_filled, kron_radius_circ_filled, tot_cor_cen, tot_cor_cen_src"
    tab.meta["TCORIMG"] = sci_hi.name
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tab.write(tmp, format="fits", overwrite=True)
    tmp.rename(out)
    log.info("wrote %s (%d rows, %d columns)", out, len(tab), len(tab.colnames))
    return out


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("fields", nargs="*", help="fields to stage from the local tree (default: all)")
    ap.add_argument("--catalog", type=Path, help="stage this release catalog instead")
    ap.add_argument("--sci", type=Path, help="with --catalog: the F444W mosaic it was measured on")
    ap.add_argument("--wht", type=Path, help="with --catalog: the weight map of --sci")
    ap.add_argument("--segmap", type=Path, help="with --catalog: the release segmap")
    ap.add_argument("--out-dir", type=Path, help="with --catalog: directory of the staged file")
    args = ap.parse_args(argv)
    if args.catalog is not None:
        if None in (args.sci, args.wht, args.segmap, args.out_dir) or args.fields:
            ap.error("--catalog needs --sci, --wht, --segmap and --out-dir, and no fields")
        if stage_file(args.catalog, args.sci, args.wht, args.segmap,
                      args.out_dir / mmc.staged_name(args.catalog.name)) is None:
            raise SystemExit(1)
        return
    for rel in mmc.RELEASES:
        if not args.fields or rel.field in args.fields:
            stage(rel)


if __name__ == "__main__":
    main(sys.argv[1:])
