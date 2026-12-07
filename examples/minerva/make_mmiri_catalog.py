#!/usr/bin/env python
"""mMIRI for a MINERVA field: the mophongo MIRI totals added to the NIRCam SUPER catalog.

Writes ``<out>/<NIRCam catalog stem>_mMIRI_<version>.fits``: the field's NIRCam SUPER
catalog (``n<X>_v<Y>``, no MIRI), row for row, with ``f_``, ``e_``, ``w_`` per fitted
MIRI band after the NIRCam bands and ``miri_flag_<band>`` at the end, as the UNCOVER
mMIRI catalogs (``mophongo.value_added``; flag bits there). Where the field has only the
``_wMIRI`` catalog (Y. Asada's MIRI aperture photometry added), that is the base and its
MIRI columns are kept as ``f_aper_<band>``, ``e_aper_<band>``, ``w_aper_<band>``.

    python make_mmiri_catalog.py uds --tables <run dir> --version v0.1 --run run3 --out <dir>

``--tables`` holds ``<field>_<band>/<field>_<band>_fit_table.fits`` (``submit.py fetch``);
every band found there is added. The weight maps and the grids come from the band
configs in this directory. The fit tables need ``ap_flux_est3_1`` and ``ap_err_est3_1``,
which the run3 tables of August 2026 lack: a photometry pass in run3 writes them
(``../ozstar/MANUAL.md`` 3.6). Run with the mophongo environment.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_minerva_configs as mmc  # noqa: E402
from mophongo import value_added  # noqa: E402

log = logging.getLogger("mmiri")

HERE = Path(__file__).resolve().parent
UNIT = "10 nJy"
BAND_DIR = re.compile(r"^(?P<field>[a-z0-9]+)_(?P<band>f\d+w)$")
#: MIRI band order of the catalogs
MIRI_ORDER = ("f560w", "f770w", "f1000w", "f1130w", "f1280w", "f1500w", "f1800w", "f2100w", "f2550w")


def read_config(path: Path) -> dict:
    """A run config: JSON with ``#`` comment lines."""
    return json.loads(re.sub(r"(?m)^\s*#.*$", "", path.read_text()))


def base_catalog(rel: mmc.Release) -> tuple[Path, bool]:
    """The field's NIRCam SUPER catalog, or its ``_wMIRI`` catalog when there is no other.

    Returns ``(path, has_miri)``.
    """
    root = mmc.DATA / rel.local
    nircam = sorted(p for p in root.rglob("*ACS+WEBB_Kf444w_SUPER_CATALOG.fits") if rel.seg_dir in str(p))
    if nircam:
        return nircam[0], False
    wmiri = mmc._find_release(root, rel.cat_dir, "*SUPER_CATALOG_wMIRI.fits", "SUPER catalog wMIRI",
                              exclude=".eazypy.")
    if wmiri is None:
        raise SystemExit(f"{rel.local}: no SUPER catalog")
    return wmiri, True


def check_positions(base: Table, fit_table: Path, base_name: str, tol: float = 0.5) -> None:
    """Stop unless every fitted id sits where the base catalog has it, within ``tol`` pixels.

    ``value_added.band_columns`` joins the fit table to the base by id alone, and
    a fit on another catalog version can carry an id that names another source
    there. The fit table keeps the x, y of the catalog it was fitted on.
    """
    fit = fits.getdata(fit_table, 1)
    row = {int(i): k for k, i in enumerate(base["id"])}
    both = np.array([int(i) in row for i in fit["id"]], dtype=bool)
    k = np.array([row[int(i)] for i in fit["id"][both]], dtype=int)
    off = np.hypot(value_added._floats(base, "x")[k] - np.asarray(fit["x"], float)[both],
                   value_added._floats(base, "y")[k] - np.asarray(fit["y"], float)[both])
    moved = int(np.sum(off > tol))
    if moved:
        raise SystemExit(f"{fit_table.name} was not fitted on {base_name}: {moved} of {len(off)} "
                         f"ids sit more than {tol} px from the same id there "
                         f"(up to {np.nanmax(off):.0f} px)")


def bin_factor(sci_hi: str, sci_lo: str) -> int:
    """Low-resolution pixels per high-resolution pixel, along one axis."""
    scale = [abs(WCS(fits.getheader(p)).pixel_scale_matrix[1, 1]) for p in (sci_hi, sci_lo)]
    k = scale[1] / scale[0]
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"{sci_lo} is not an integer binning of {sci_hi} ({k:.6f})")
    return int(round(k))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("field", choices=[r.field for r in mmc.RELEASES])
    ap.add_argument("--tables", type=Path, required=True, help="directory of <field>_<band>/ fit tables")
    ap.add_argument("--version", required=True, help="mMIRI version, e.g. v0.1")
    ap.add_argument("--run", required=True, help="mophongo run the tables come from, e.g. run3")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    args = ap.parse_args()
    rel = next(r for r in mmc.RELEASES if r.field == args.field)

    names = {m["band"]: d for d in args.tables.iterdir()
             if d.is_dir() and (m := BAND_DIR.match(d.name)) and m["field"] == rel.field
             and (d / f"{d.name}_fit_table.fits").exists()}
    bands = [b for b in MIRI_ORDER if b in names]
    if not bands:
        raise SystemExit(f"no {rel.field}_<band>/ fit tables in {args.tables}")
    path, has_miri = base_catalog(rel)
    log.info("%s: base %s%s; bands %s", rel.local, path.name,
             " (MIRI aperture columns renamed)" if has_miri else "", ", ".join(bands))
    base = Table.read(path)
    if has_miri:
        value_added.rename_aperture_columns(base, list(MIRI_ORDER))

    columns = {}
    for band in bands:
        cfg = read_config(HERE / f"{rel.field}_{band}.json")
        k = bin_factor(cfg["sci_hi"], cfg["sci_lo"])
        # catalog (x, y) on the detection grid -> pixel of the nested MIRI grid
        x = (value_added._floats(base, "x") + 0.5) / k - 0.5
        y = (value_added._floats(base, "y") + 0.5) / k - 0.5
        name = names[band].name
        check_positions(base, names[band] / f"{name}_fit_table.fits", path.name)
        columns[band] = value_added.band_columns(base, names[band] / f"{name}_fit_table.fits",
                                                 Path(cfg["wht_lo"]), x, y,
                                                 wht_kind=cfg.get("wht_lo_kind", "ivar"))
    out = value_added.add_band_columns(base, columns, UNIT)

    psf = value_added.anchor_meta(columns)
    phot = {str(c.meta.get("PHOTCFG", "")) for c in columns.values()}
    totcor = ("tot_cor_cen, centered apertures" if all("tot_cor_cen" in p for p in phot)
              else "rebuilt from the Kron columns")
    out.meta["MIRIVER"] = (args.version, "version of the MIRI photometry")
    out.meta["MIRIRUN"] = (args.run, "mophongo run it was made from")
    out.meta["MIRIPHOT"] = ("mophongo ap_flux_est3", "source of the MIRI f_/e_ columns")
    out.meta["MIRICODE"] = psf.pop("MIRICODE")
    out.meta["MIRIMOS"] = (f"MINERVA {rel.local} MIRI {rel.miri}", "MIRI mosaics")
    out.meta["MIRITOT"] = (totcor, "aperture-to-total of the MIRI fluxes")
    out.meta["MIRIBASE"] = (path.name[:68], "catalog the columns were added to")
    out.meta.update(psf)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"{path.stem}_mMIRI_{args.version}.fits"
    out.write(dest, overwrite=True)
    finite = {b: int(np.isfinite(c.flux).sum()) for b, c in columns.items()}
    log.info("wrote %s: %d rows, %d columns (%d new); fluxes per band %s", dest, len(out),
             len(out.colnames), len(out.colnames) - len(base.colnames), finite)


if __name__ == "__main__":
    main()
