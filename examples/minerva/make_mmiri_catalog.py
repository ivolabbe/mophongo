#!/usr/bin/env python
"""mMIRI for a MINERVA field: the mophongo MIRI totals added to the release catalog the fits used.

Writes ``<out>/<catalog stem>_mMIRI_<version>.fits``: the release SUPER catalog the
band configs name (their ``catalog``, without the ``_mophongo`` suffix of a locally
staged copy), row for row, with ``f_``, ``e_``, ``w_`` per fitted MIRI band after the
NIRCam bands and ``miri_flag_<band>`` at the end, as the UNCOVER mMIRI catalogs
(``mophongo.value_added``; flag bits there). The fits were made on that catalog, so
its ids are the fit tables' ids. A ``_wMIRI`` catalog (Y. Asada's MIRI aperture
photometry added) keeps its MIRI columns as ``f_aper_<band>``, ``e_aper_<band>``,
``w_aper_<band>``.

    python make_mmiri_catalog.py uds --tables <run>/uds --version v0.1 --run run3 --out <dir>

``--tables`` holds ``<field>_<band>/<field>_<band>_fit_table.fits`` (on OzStar the
run's field directory, ``$OZSTAR_BASE/run3/uds``; elsewhere ``submit.py fetch``);
every band found there is added. ``--site`` says where the inputs are
(``sites.py``): ``ozstar`` reads the run's configs
(``$OZSTAR_BASE/$OZSTAR_RUN/config/<field>_<band>_ozstar.json``) and the catalog in
the OzStar data directory; ``local`` reads the configs in this directory and the
local staged tree. It defaults to ``ozstar`` on the cluster. The fit tables need
``ap_flux_est3_1`` and ``ap_err_est3_1``: a photometry pass in the fit's run writes
them (``../ozstar/MANUAL.md`` 3.6). Run with the mophongo environment.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_minerva_configs as mmc  # noqa: E402
import sites  # noqa: E402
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


def base_catalog(configs: dict[str, dict], site: str) -> tuple[Path, bool]:
    """The release catalog the band ``configs`` were fitted on, at ``site``.

    A staged copy (the release catalog plus the columns the fit reads) names its
    release catalog in the header card ``ORIGFILE``; one staged before
    2026-12-20 (``..._mophongo.fits``) without the suffix.
    Returns ``(path, has_miri)``.
    """
    names = {Path(c["catalog"]).name.replace("_mophongo.fits", ".fits") for c in configs.values()}
    if len(names) != 1:
        raise SystemExit(f"the band configs name {len(names)} catalogs: {sorted(names)}")
    name = names.pop()
    orig = fits.getheader(sites.find_input(name, site), 1).get("ORIGFILE")
    if orig:
        name = str(orig)
    return sites.find_input(name, site), name.endswith("_wMIRI.fits")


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


def totcor_label(columns: dict, configs: dict[str, dict]) -> str:
    """The ``MIRITOT`` card: which aperture-to-total the bands' ``est3`` totals used.

    A photometry pass records its settings in the fit table (card ``PHOTCFG``);
    a fit that wrote ``est3`` itself has no such card, and its run config's
    ``fit.phot.totcor_col`` says which column it read.
    """
    used = [str(c.meta.get("PHOTCFG") or configs[b].get("fit", {}).get("phot", {}).get("totcor_col"))
            for b, c in columns.items()]
    return ("tot_cor_cen, centered apertures" if all("tot_cor_cen" in u for u in used)
            else "rebuilt from the Kron columns")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("field", choices=[r.field for r in mmc.RELEASES])
    ap.add_argument("--tables", type=Path, required=True, help="directory of <field>_<band>/ fit tables")
    ap.add_argument("--version", required=True, help="mMIRI version, e.g. v0.1")
    ap.add_argument("--run", required=True, help="mophongo run the tables come from, e.g. run3")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--site", choices=sites.SITES, default=sites.detect(),
                    help="where the configs and inputs are (default: ozstar on the cluster, else local)")
    args = ap.parse_args()
    rel = next(r for r in mmc.RELEASES if r.field == args.field)

    names = {m["band"]: d for d in args.tables.iterdir()
             if d.is_dir() and (m := BAND_DIR.match(d.name)) and m["field"] == rel.field
             and (d / f"{d.name}_fit_table.fits").exists()}
    bands = [b for b in MIRI_ORDER if b in names]
    if not bands:
        raise SystemExit(f"no {rel.field}_<band>/ fit tables in {args.tables}")
    configs = {band: read_config(sites.band_config(rel.field, band, args.site)) for band in bands}
    path, has_miri = base_catalog(configs, args.site)
    log.info("%s: base %s%s; bands %s", rel.local, path.name,
             " (MIRI aperture columns renamed)" if has_miri else "", ", ".join(bands))
    base = Table.read(path)
    if has_miri:
        value_added.rename_aperture_columns(base, list(MIRI_ORDER))

    columns = {}
    for band in bands:
        cfg = configs[band]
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
    totcor = totcor_label(columns, configs)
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
