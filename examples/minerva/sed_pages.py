#!/usr/bin/env python
"""SED overview pages and single-source pages of a MINERVA mMIRI catalog (``mophongo.sed_pages``).

Ported from the UNCOVER MIRI diagnostics (``eazy/diagnostics.py``, ``objects/v2/``).
Every subcommand reads and writes ``--out``:

    select     targets.json: class -> catalog ids, the first --per-class (default 5) of each
    fits       eazy_fits.pkl: the release and the new EAZY fit of every target (needs eazy-py)
    residuals  miri_fit_residuals.png and .csv: observed over model flux per band (needs eazy-py)
    stamps     cutouts/: MIRI as observed, the mophongo residual on the MIRI grid and the
               segmentation map, from the mosaics of --site and the band directories of --run-dir
    dja        cutouts/: HST and NIRCam cutouts from the DJA service (HTTP; on the laptop)
    overview   sed_<class>.png, photoz_comparison.png, diagnostics.md
    pages      <class>/<NN>_<id>_summary.png, NN the panel of the source on sed_<class>.png

    python sed_pages.py select   --catalog <mMIRI> --zout <new zout> --release-zout <zout> --out <dir>
    python sed_pages.py fits     --catalog <mMIRI> --h5 <new h5> --release-h5 <h5> --out <dir>
    python sed_pages.py stamps   --catalog <mMIRI> --run-dir <run>/uds --out <dir>
    python sed_pages.py dja      --catalog <mMIRI> --out <dir> [--ids ...] [--bands ...]
    python sed_pages.py overview --catalog <mMIRI> --zout ... --release-zout ... --out <dir>
    python sed_pages.py pages    --catalog <mMIRI> --zout ... --release-zout ... --out <dir> [--ids ...]

The new run is ``run_eazy.py`` on the mMIRI catalog (its ``.eazypy.zout.fits`` and
``.eazypy.h5``); the release run is the zout and h5 of the NIRCam catalog the mMIRI
columns were added to. Both zouts are in the catalog's row order. ``--lrds`` names a
table of little red dots (``ra``, ``dec``); without it that class is empty.
Spectroscopic redshifts are the catalog's ``z_spec`` where positive.

``fits`` and ``residuals`` load a full EAZY run each (the chi2 grid of a 350k-object
field is over 1 GB): run them where eazy-py and the h5 files are, with a few GB of
memory. ``--run-dir`` is the run's field directory holding ``<field>_<band>/``
(OzStar ``$OZSTAR_BASE/<run>/<field>``); ``stamps`` reads each band's residual
``<field>_<band>/<field>_<band>_residual.fits`` there, and the MIRI mosaics and the
segmap named by the band configs of ``--site`` (``sites.py``). Labels in the page
titles come from the catalog header (``MIRIVER``, ``MIRIRUN``) and the directory
of ``--zout``, unless given.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.utils.exceptions import AstropyWarning
from astropy.wcs import WCS

from mophongo import sed_pages as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sites  # noqa: E402

log = logging.getLogger("sed_pages")

COMMANDS = ("select", "fits", "residuals", "stamps", "dja", "overview", "pages")
RELEASE, NEW = "release", "with MIRI"
#: Half-width of the DJA cutouts (arcsec): 8 arcsec boxes for the 4 arcsec stamps.
DJA_HALF = 4.0
NAME = re.compile(r"MINERVA-(?P<field>[A-Z]+)_")


def need(args: argparse.Namespace, *names: str) -> None:
    """Exit unless every option in ``names`` was given."""
    missing = [f"--{n.replace('_', '-')}" for n in names if getattr(args, n) is None]
    if missing:
        raise SystemExit(f"{args.command} needs {', '.join(missing)}")


def read_table(path: Path) -> Table:
    """A FITS table, memory-mapped: the selections read a few columns of a 0.5 GB catalog."""
    return Table.read(path, memmap=True)


def field_of(args: argparse.Namespace) -> str:
    """The field: ``--field``, else from the catalog name (``MINERVA-UDS_...`` -> ``uds``)."""
    if args.field:
        return args.field
    hit = NAME.search(args.catalog.name)
    if hit is None:
        raise SystemExit(f"no field in {args.catalog.name}: give --field")
    return hit["field"].lower()


def targets(out: Path, ids: list[int] | None = None) -> dict[str, list[int]]:
    """``targets.json`` of ``out``; only ``ids`` where given."""
    path = out / "targets.json"
    if not path.is_file():
        raise SystemExit(f"no {path}: run select first")
    chosen = {cls: list(v) for cls, v in json.loads(path.read_text()).items()}
    return {cls: [i for i in v if not ids or i in ids] for cls, v in chosen.items()}


def all_ids(chosen: dict[str, list[int]]) -> list[int]:
    """The ids of every class, each once."""
    return list(dict.fromkeys(i for v in chosen.values() for i in v))


def read_fits(out: Path, chosen: dict[str, list[int]]) -> dict[int, dict]:
    """``eazy_fits.pkl`` of ``out``; exits if a target has no fit there."""
    path = out / "eazy_fits.pkl"
    eazy_fits = pickle.loads(path.read_bytes()) if path.is_file() else {}
    missing = [i for i in all_ids(chosen) if i not in eazy_fits]
    if missing:
        raise SystemExit(f"no EAZY fits of {missing} in {path}: run fits first")
    return eazy_fits


def positions(cat: Table, ids: list[int]) -> dict[str, tuple[float, float]]:
    """Stamp centers by name (the id as a string): catalog RA and Dec."""
    row = {int(i): k for k, i in enumerate(cat["id"])}
    return {str(i): (float(cat["ra"][row[i]]), float(cat["dec"][row[i]])) for i in ids}


def image_header(path: Path) -> fits.Header:
    """Header of the first 2-D image HDU."""
    with fits.open(path, memmap=True) as hdul:
        return sp.image_hdu(hdul).header.copy()


def cmd_select(args: argparse.Namespace, cat: Table) -> None:
    need(args, "zout", "release_zout")
    lrds = Table.read(args.lrds) if args.lrds else None
    chosen = sp.select_classes(cat, read_table(args.zout), read_table(args.release_zout), n=args.per_class,
                               lrds=lrds)
    (args.out / "targets.json").write_text(json.dumps(chosen, indent=1) + "\n")
    log.info("wrote %s: %s", args.out / "targets.json", {c: len(v) for c, v in chosen.items()})


def cmd_fits(args: argparse.Namespace, cat: Table) -> None:
    need(args, "h5", "release_h5")
    ids = all_ids(targets(args.out, args.ids))
    row = {int(i): k for k, i in enumerate(cat["id"])}
    z = sp.spec_redshifts(cat)
    z_spec = {i: float(z[row[i]]) for i in ids if np.isfinite(z[row[i]])}
    dest = args.out / "eazy_fits.pkl"
    kept = pickle.loads(dest.read_bytes()) if dest.exists() else {}
    new = sp.extract_fits({RELEASE: args.release_h5, NEW: args.h5}, ids, z_spec, workdir=args.h5.parent)
    dest.write_bytes(pickle.dumps(kept | new))
    log.info("wrote %s: %d sources (%d new or replaced)", dest, len(kept | new), len(new))


def cmd_residuals(args: argparse.Namespace, cat: Table) -> None:
    need(args, "h5")
    ez = sp.load_run(args.h5, args.h5.parent)
    if not np.array_equal(np.asarray(ez.cat["id"]).astype(int), np.asarray(cat["id"]).astype(int)):
        raise SystemExit(f"{args.h5.name} is not in the catalog's row order")
    bands = [c[2:] for c in ez.flux_columns]
    stats = sp.residual_stats(np.asarray(ez.fnu), np.asarray(ez.efnu_orig), np.asarray(ez.fmodel),
                              np.asarray(ez.ok_data), bands, np.asarray(cat["use_phot"]) == 1)
    stats.write(args.out / "miri_fit_residuals.csv", overwrite=True)
    sp.residual_page(stats, args.out / "miri_fit_residuals.png")
    log.info("wrote miri_fit_residuals.png and .csv: %s", ", ".join(stats["band"]))


def cmd_stamps(args: argparse.Namespace, cat: Table) -> None:
    pos = positions(cat, all_ids(targets(args.out, args.ids)))
    cut = args.out / "cutouts"
    field = field_of(args)
    from mophongo.pipeline import RunConfig
    from mophongo.utils import bin_factor_from_wcs

    segmap = None
    for band in sp.miri_bands(cat):
        path = sites.band_config(field, band, args.site)
        if not path.is_file():
            log.warning("%s: no band config %s, no stamps", band, path)
            continue
        cfg = RunConfig.from_json(path)
        segmap = segmap or Path(cfg.segmap)
        sp.cut_stamps(Path(cfg.sci_lo), "miri_sci", band, pos, cut)
        if args.run_dir is None:
            log.info("%s: no --run-dir, no residual stamps", band)
            continue
        resid = args.run_dir / cfg.name / f"{cfg.name}_residual.fits"
        if not resid.is_file():
            log.warning("%s: no residual %s", band, resid)
            continue
        k = bin_factor_from_wcs(WCS(image_header(resid)).celestial, WCS(image_header(Path(cfg.sci_lo))).celestial)
        if k != 2:
            log.warning("%s: residual grid is %d times finer than the MIRI grid, not 2: no residual stamps", band, k)
            continue
        sp.cut_stamps(resid, "miri_resid", band, pos, cut, bin2=True)
    if segmap is not None:
        sp.cut_stamps(segmap, "seg", "lw", pos, cut)


def cmd_dja(args: argparse.Namespace, cat: Table) -> None:
    pos = positions(cat, all_ids(targets(args.out, args.ids)))
    hst, nircam, _ = sp.band_groups(cat)
    bands = [b for b in (*hst, *nircam) if not args.bands or b in args.bands]
    cut = args.out / "cutouts"

    def get(job: tuple[str, str]) -> str:
        name, band = job
        dest = cut / f"dja_{name}_{band}.fits"
        if dest.exists():
            return ""
        try:
            sp.fetch_cutout(*pos[name], DJA_HALF * u.arcsec, band, dest)
            return f"{name} {band}: {dest.stat().st_size} bytes"
        except Exception as exc:  # noqa: BLE001 - the service fails for some bands; keep going
            return f"{name} {band}: failed ({str(exc)[:80]})"

    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(get, [(n, b) for n in pos for b in bands]):
            if line:
                log.info(line)


def cmd_overview(args: argparse.Namespace, cat: Table) -> None:
    need(args, "zout", "release_zout")
    zout, rel = read_table(args.zout), read_table(args.release_zout)
    chosen = targets(args.out)
    eazy_fits = read_fits(args.out, chosen)
    q = sp.quantities(cat, zout, rel)
    lrds = Table.read(args.lrds) if args.lrds else None
    every = sp.select_classes(cat, zout, rel, n=None, lrds=lrds)
    row = {int(i): k for k, i in enumerate(cat["id"])}
    survey = f"MINERVA {field_of(args).upper()}"
    for cls, ids in chosen.items():
        rows = [row[i] for i in ids]
        titles, notes = sp.panel_text(cls, cat, rows, q)
        left_out = {i: sp.catalog_miri(cat, row[i], eazy_fits[i][NEW]["band"]) for i in ids}
        sp.overview_page(eazy_fits, ids, titles, notes, args.out / f"sed_{cls}.png",
                         f"{survey}: {sp.class_title(cls)}. The first {len(ids)} of {len(every[cls])}.", left_out,
                         label=NEW, draw_fit=cls != "stars", overlay=RELEASE if cls == "z9" else None)
    use = np.asarray(cat["use_phot"]) == 1
    lines = [f"# {survey}: EAZY with MIRI, diagnostics", "",
             f"Catalog {args.catalog.name}; new run {args.zout.name}; release run {args.release_zout.name}. "
             f"{len(cat)} objects; {int((use & (q.n_det > 0)).sum())} with use_phot = 1 and S/N > "
             f"{sp.DETECTED:g} in at least one MIRI band.", ""]
    lines += sp.photoz_comparison(q, use, args.out / "photoz_comparison.png")
    lines += ["", "## Classes", "", "| class | sources | on the pages |", "|---|---|---|"]
    lines += [f"| {cls} | {len(every[cls])} | {', '.join(map(str, chosen.get(cls, [])))} |" for cls in sp.CLASSES]
    stats = args.out / "miri_fit_residuals.csv"
    if stats.is_file():
        lines += ["", "## Observed over best-fit model flux, per band (use_phot = 1, S/N > 10 in the band)", "",
                  "| band | n | median | 16th to 84th percentile |", "|---|---|---|---|"]
        lines += [f"| {r['band']} | {r['n']} | {r['median']:.3f} | {r['p16']:.2f} to {r['p84']:.2f} |"
                  for r in Table.read(stats)]
    (args.out / "diagnostics.md").write_text("\n".join(lines) + "\n")
    log.info("wrote the sed_<class>.png pages, photoz_comparison.png and diagnostics.md")


def cmd_pages(args: argparse.Namespace, cat: Table) -> None:
    need(args, "zout", "release_zout")
    zout, rel = read_table(args.zout), read_table(args.release_zout)
    full = targets(args.out)
    chosen = targets(args.out, args.ids)
    eazy_fits = read_fits(args.out, chosen)
    header = fits.getheader(args.catalog, 1)
    hst, nircam, miri = sp.band_groups(cat)
    setup = sp.PageSetup(survey=f"MINERVA {field_of(args).upper()}",
                         miri_version=args.miri_version or header.get("MIRIVER", "(no MIRIVER)"),
                         eazy_run=args.eazy_run or args.zout.parent.name,
                         mophongo_run=args.mophongo_run or header.get("MIRIRUN", "(no MIRIRUN)"),
                         stamps=args.out / "cutouts", hst=hst, nircam=nircam, miri=miri,
                         release=RELEASE, new=NEW)
    row = {int(i): k for k, i in enumerate(cat["id"])}
    z_spec = sp.spec_redshifts(cat)
    for cls, ids in chosen.items():
        for sid in ids:
            panel = full[cls].index(sid) + 1
            k = row[sid]
            path = args.out / cls / f"{panel:02d}_{sid}_summary.png"
            sp.summary_page(sid, cls, panel, cat, k, eazy_fits[sid], rel, zout, float(z_spec[k]), setup, path,
                            z_origin="catalog")
            log.info("%s %02d %d: %s", cls, panel, sid, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", category=AstropyWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--catalog", type=Path, required=True, help="mMIRI catalog")
    ap.add_argument("--zout", type=Path, help="zout of the new run (with MIRI)")
    ap.add_argument("--release-zout", type=Path, help="zout of the release run")
    ap.add_argument("--h5", type=Path, help=".eazypy.h5 of the new run (its directory holds FILTER.RES.latest)")
    ap.add_argument("--release-h5", type=Path, help=".eazypy.h5 of the release run")
    ap.add_argument("--run-dir", type=Path, help="the mophongo run's field directory, holding <field>_<band>/")
    ap.add_argument("--field", help="uds, cosmos, egs (default: from the catalog name)")
    ap.add_argument("--site", choices=sites.SITES, default=sites.detect(),
                    help="where the mosaics and band configs are (default: ozstar on the cluster, else local)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (a version)")
    ap.add_argument("--per-class", type=int, default=5, help="sources per class (select)")
    ap.add_argument("--lrds", type=Path, help="table of little red dots with ra, dec")
    ap.add_argument("--ids", type=int, nargs="+", help="only these targets (fits, stamps, dja, pages)")
    ap.add_argument("--bands", nargs="+", help="only these bands (dja)")
    ap.add_argument("--miri-version", help="MIRI photometry label (default: catalog MIRIVER)")
    ap.add_argument("--eazy-run", help="label of the new EAZY run (default: the directory of --zout)")
    ap.add_argument("--mophongo-run", help="label of the mophongo run (default: catalog MIRIRUN)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cat = read_table(args.catalog)
    {"select": cmd_select, "fits": cmd_fits, "residuals": cmd_residuals, "stamps": cmd_stamps, "dja": cmd_dja,
     "overview": cmd_overview, "pages": cmd_pages}[args.command](args, cat)


if __name__ == "__main__":
    main()
