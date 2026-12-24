#!/usr/bin/env python
"""Find the newest MINERVA release on CANFAR arc, from OzStar, and write its staging manifests.

Runs on the OzStar login node with the transfer venv (``$VOS/bin/python``: vos
and the standard library, nothing else), so the release is chosen on the
machine the data land on and nothing passes through the laptop.
``submit.py latest`` drives it::

    python submit.py latest              # scan arc from OzStar
    python submit.py latest --get        # ... then one datamover job per field: arc -> $OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>

or by hand on the login node::

    $VOS/bin/python minerva_latest.py --out $CFGDIR [--fields uds cosmos egs]

What it picks, per field:

* **catalog**: the ACS+WEBB SUPER catalog of the newest NIRCam catalog
  version, whether a release with MIRI columns (``catalogs/n*_m*_v*``,
  ``*SUPER_CATALOG_wMIRI.fits``) or a NIRCam-only one (``catalogs/n*_v*``,
  ``*SUPER_CATALOG.fits``). Versions compare by the NIRCam mosaic and the
  catalog number: ``n3.0_m3.1_v1.2.1`` (v1.2 plus MIRI columns) beats
  ``n3.0_v1.2``, and ``n3.0_v1.3`` beats ``n3.0_m3.0_v1.0.1`` (COSMOS: the
  aperpy v1.3 of July 2026 against the v1.0.1 whose star totals are 0.76 of a
  direct total). mophongo needs the NIRCam columns, not MIRI ones;
* **segmap**: from the NIRCam-only catalog that catalog was built on,
  ``catalogs/n<N>_v<X.Y>`` (``n3.0_m3.1_v1.2.1`` -> ``n3.0_v1.2``): its labels
  are the catalog's ids;
* **F444W** template, weight and frame table: from the NIRCam mosaic version
  the catalog was detected on (``n<N>``), not simply the newest one, because
  the segmap lives on that grid;
* **MIRI**: the newest ``mosaics/miri/m*``. For each band it takes the
  ``_drz_sci_extrabkg`` mosaic, the ``rms_maps/..._drz_rms_extrabkg`` noise
  map and the frame table. It never takes ``_drz_wht``: that is jwst
  resample's 1/VAR_RNOISE (header ``RESWHT = ivm``, read noise only), whose
  ratio to the real inverse variance changes between programs. The configs
  read the rms map with ``wht_lo_kind = "rms"``. A band without an rms map is
  left out and reported;
* **photo-z**, when arc has it: the ``zout`` table and ``.eazypy.h5`` of the
  release EAzY run on the segmap's NIRCam catalog (SUPER catalog,
  ``sfhz_blue_agn`` templates, iterated zeropoints: ``ZPiter``), for
  ``examples/minerva/run_eazy.py`` and its SED pages. The fits do not need
  them, so a release without one is staged without it.

Writes into ``--out``:

* ``minerva_latest.json``: the versions and, per input, its arc URI and the
  basename it is staged as;
* ``minerva_latest_<field>_stage.tsv``: ``<uri>\\t<basename>`` lines in the
  format ``jobs/stage.sh`` copies and ``ozify.py`` reads as a manifest.

Staged names drop ``.gz``, because ``stage.sh`` decompresses on the way. The
MIRI frame tables ship as ``*_f770_wcs.csv`` and are staged as
``*_f770w_wcs.csv``, which is what mophongo's filter parser expects.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from typing import Callable, Dict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "canfar"))
from arcify import ARC, _version_key, _version_shape  # noqa: E402

log = logging.getLogger("minerva_latest")

FIELDS = ("uds", "cosmos", "egs")
DETECTION = "ACS+WEBB_chi-mean"     # the SUPER catalog and its segmap are keyed to this detection

#: name -> is a directory, for the children of one arc node. typing spellings: this runs
#: under the OS python of the OzStar transfer venv, which may predate 3.9.
Lister = Callable[[str], Dict[str, bool]]

F444W = {
    "sci_hi": ("bkgsub", re.compile(r"-f444w-clear_drc_sci_bkgsub\.fits(\.gz)?$")),
    "wht_hi": ("grizli", re.compile(r"-f444w-clear_drc_wht\.fits(\.gz)?$")),
    "csv_hi": ("grizli", re.compile(r"-f444w-clear_wcs\.csv$")),
}
SUPER_CATALOG = re.compile(r"_ACS\+WEBB_.*SUPER_CATALOG_wMIRI\.fits$")
SUPER_CATALOG_NIRCAM = re.compile(r"_ACS\+WEBB_.*SUPER_CATALOG\.fits$")
SEGMAP = re.compile(r"_ACS\+WEBB_SEGMAP\.fits(\.gz)?$")
MIRI_SCI = re.compile(r"-80mas-(f\d+w)_drz_sci_extrabkg\.fits(\.gz)?$")
#: The release photo-z of a NIRCam catalog: the SUPER-catalog run with the
#: sfhz_blue_agn templates and iterated zeropoints (ZPiter), not noZPiter, the
#: LARSON templates or the fixed-aperture (D020, D032) catalogs.
EAZY_FILES = {"zout": re.compile(r"zout\.fits$"), "h5": re.compile(r"\.h5$")}
EAZY_DEPTH = 4                      # EAzY/SFHZ_BLUE_AGN/SUPER/ZPiter/<file>


def is_release_photoz(path: str) -> bool:
    """Whether ``path`` (below ``EAzY/``) belongs to the NIRCam ZPiter sfhz_blue_agn run."""
    low = path.lower()
    name = path.rsplit("/", 1)[-1]
    return ("sfhz_blue_agn" in low and "zpiter" in low and "nozpiter" not in low
            and "larson" not in low and "SUPER" in name and "checkpoint" not in low)


def staged_name(name: str) -> str:
    """The basename a file is staged as: no ``.gz``, and ``f770w`` in a MIRI frame table."""
    name = re.sub(r"\.gz$", "", name)
    return re.sub(r"_(f\d+)_wcs\.csv$", r"_\1w_wcs.csv", name)


def catalog_key(version: str) -> tuple:
    """Order catalogs by NIRCam version, then catalog number, a MIRI-added release first on a tie.

    The MIRI version comes last, so one catalog reissued against two MIRI
    reductions orders by the reduction rather than by arc's listing order.
    """
    parts = dict((p[0], p[1:]) for p in version.split("_"))
    num = tuple(int(x) for x in parts["v"].split("."))
    miri = tuple(int(x) for x in parts.get("m", "0").split("."))
    return (tuple(int(x) for x in parts["n"].split(".")), num[:2], "m" in parts, num[2:], miri)


def newest(names: list[str], shape: tuple[str, ...]) -> str | None:
    """The newest release directory of one version shape (``('n', 'm', 'v')`` etc.)."""
    same = [n for n in names if re.fullmatch(r"[nmv][\d.]+(_[nmv][\d.]+)*", n)
            and _version_shape(n) == shape]
    return max(same, key=_version_key) if same else None


def one(lister: Lister, node: str, pattern: re.Pattern, what: str) -> dict[str, str]:
    """The single file under ``node`` matching ``pattern``, as ``{"uri", "name"}``."""
    try:
        children = lister(node)
    except Exception as exc:  # reported with the node it came from
        raise SystemExit(f"cannot list {node}: {exc}") from exc
    hits = sorted(n for n, is_dir in children.items() if not is_dir and pattern.search(n))
    staged = {staged_name(h) for h in hits}
    if len(staged) != 1:
        raise SystemExit(f"{what}: {len(staged)} match(es) for {pattern.pattern} in {node}: {hits}")
    pick = hits[0]
    return {"uri": f"{node}/{pick}", "name": staged_name(pick)}


def frame_table(children: dict[str, bool], node: str, band: str) -> dict[str, str] | None:
    """The MIRI frame table of ``band``, shipped as ``_f770_wcs.csv`` or ``_f770w_wcs.csv``."""
    pattern = re.compile(rf"_({band}|{band[:-1]})_wcs\.csv$")
    hits = sorted(n for n, is_dir in children.items()
                  if not is_dir and pattern.search(n) and "checkpoint" not in n)
    return {"uri": f"{node}/{hits[0]}", "name": staged_name(hits[0])} if hits else None


def walk(lister: Lister, node: str, depth: int) -> list[str]:
    """Paths of the files below ``node``, relative to it, at most ``depth`` levels down."""
    files: list[str] = []
    for name, is_dir in lister(node).items():
        if not is_dir:
            files.append(name)
        elif depth > 1 and not name.startswith("."):
            files += [f"{name}/{f}" for f in walk(lister, f"{node}/{name}", depth - 1)]
    return files


def release_photoz(lister: Lister, node: str, what: str) -> dict[str, dict[str, str]]:
    """The NIRCam ZPiter photo-z under ``node`` (an ``EAzY`` directory), as zout and h5.

    ``{}`` when arc has none: the photo-z is staged when it exists and its absence
    stops nothing, since the fits do not need it.
    """
    try:
        files = [f for f in walk(lister, node, EAZY_DEPTH) if is_release_photoz(f)]
    except Exception as exc:  # no EAzY directory for this catalog
        log.warning("%s: no release photo-z (%s)", what, exc)
        return {}
    out = {}
    for key, pattern in EAZY_FILES.items():
        hits = sorted(f for f in files if pattern.search(f))
        if len(hits) == 1:
            out[key] = {"uri": f"{node}/{hits[0]}", "name": staged_name(hits[0].rsplit("/", 1)[-1])}
        else:
            log.warning("%s: %d release photo-z %s file(s) in %s: %s", what, len(hits), key, node, hits)
    return out


def scan_field(field: str, lister: Lister) -> dict:
    """Versions and inputs of the newest release of one field."""
    root = f"{ARC}/{field}"
    catalogs = [n for n, d in lister(f"{root}/catalogs").items() if d]
    versions = [n for n in catalogs if re.fullmatch(r"n[\d.]+(_m[\d.]+)?_v[\d.]+", n)]
    if not versions:
        raise SystemExit(f"{field}: no catalogs/n*_v* or n*_m*_v* directory on arc")
    cat = max(versions, key=catalog_key)
    n_ver, v_cat = cat.split("_")[0], cat.split("_")[-1]
    seg = f"{n_ver}_{'.'.join(v_cat.split('.')[:2])}"          # v1.2.1 -> v1.2
    if seg not in catalogs:
        raise SystemExit(f"{field}: SUPER catalog {cat} has no NIRCam catalog {seg} for its segmap")
    miri = newest([n for n, d in lister(f"{root}/mosaics/miri").items() if d], ("m",))
    if miri is None:
        raise SystemExit(f"{field}: no mosaics/miri/m* directory on arc")

    nircam = f"{root}/mosaics/nircam/{n_ver}"
    inputs = {key: one(lister, f"{nircam}/{sub}", pattern, f"{field} {key}")
              for key, (sub, pattern) in F444W.items()}
    inputs["catalog"] = one(lister, f"{root}/catalogs/{cat}/{DETECTION}",
                            SUPER_CATALOG if "_m" in cat else SUPER_CATALOG_NIRCAM, f"{field} SUPER catalog")
    inputs["segmap"] = one(lister, f"{root}/catalogs/{seg}/{DETECTION}/ancillary", SEGMAP,
                           f"{field} segmap")

    miri_node = f"{root}/mosaics/miri/{miri}"
    miri_files = lister(miri_node)
    rms_files = lister(f"{miri_node}/rms_maps") if miri_files.get("rms_maps") else {}
    bands: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for name in sorted(n for n, d in miri_files.items() if not d and MIRI_SCI.search(n)):
        band = MIRI_SCI.search(name).group(1)
        rms = sorted(n for n in rms_files
                     if re.search(rf"-80mas-{band}_drz_rms_extrabkg\.fits(\.gz)?$", n))
        csv = frame_table(miri_files, miri_node, band)
        if not rms:
            skipped[band] = "no rms map (never fall back to _drz_wht)"
            continue
        if csv is None:
            skipped[band] = "no frame table"
            continue
        bands[band] = {
            "sci_lo": {"uri": f"{miri_node}/{name}", "name": staged_name(name)},
            "wht_lo": {"uri": f"{miri_node}/rms_maps/{rms[0]}", "name": staged_name(rms[0])},
            "wht_lo_kind": "rms",
            "csv_lo": csv,
        }
    for band, why in skipped.items():
        log.warning("%s %s skipped: %s", field, band, why)
    # the release photo-z of the NIRCam photometry the catalog carries (that of `seg`)
    eazy = release_photoz(lister, f"{root}/catalogs/{seg}/{DETECTION}/EAzY", f"{field} {seg}")
    versions = {"nircam": n_ver, "miri": miri, "catalog": cat, "segmap": seg}
    log.info("%-6s %s; MIRI bands %s; photo-z %s", field,
             "  ".join(f"{k} {v}" for k, v in versions.items()), " ".join(bands) or "none",
             " ".join(eazy) or "none")
    return {"versions": versions, "inputs": inputs, "bands": bands, "skipped": skipped,
            "eazy": eazy}


def stage_lines(release: dict) -> list[str]:
    """``<uri>\\t<basename>`` for every input of one field, each basename once.

    The inputs of the fits, then the release photo-z (``eazy``) when arc has it.
    """
    files = list(release["inputs"].values()) + list(release.get("eazy", {}).values())
    for band in release["bands"].values():
        files += [band["sci_lo"], band["wht_lo"], band["csv_lo"]]
    seen: dict[str, str] = {}
    for f in files:
        seen.setdefault(f["name"], f["uri"])
    return [f"{uri}\t{name}" for name, uri in seen.items()]


def write(scan: dict[str, dict], out: Path) -> None:
    """``minerva_latest.json`` and one ``minerva_latest_<field>_stage.tsv`` per field into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    doc = {"scanned": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "arc": ARC,
           "fields": scan}
    (out / "minerva_latest.json").write_text(json.dumps(doc, indent=1) + "\n")
    for field, release in scan.items():
        (out / f"minerva_latest_{field}_stage.tsv").write_text("\n".join(stage_lines(release)) + "\n")
    log.info("wrote %s and %d staging manifest(s)", out / "minerva_latest.json", len(scan))


def vos_lister(cert: Path) -> Lister:
    """List one arc node with the vos client (imported here: tests run without it)."""
    from vos import Client

    client = Client(vospace_certfile=str(cert))

    def lister(node: str) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for child in client.get_children_info(node):
            if child.islink():
                continue
            name = getattr(child, "name", None) or child.uri.rstrip("/").rsplit("/", 1)[-1]
            out[name] = bool(child.isdir())
        return out

    return lister


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, required=True, help="where the manifests go (the run's config dir)")
    p.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS))
    p.add_argument("--cert", type=Path, default=Path.home() / ".ssl/cadcproxy.pem")
    args = p.parse_args()
    if not args.cert.is_file():
        raise SystemExit(f"no CADC certificate at {args.cert}: run 'submit.py cert' from the laptop")
    lister = vos_lister(args.cert)
    write({field: scan_field(field, lister) for field in args.fields}, args.out)


if __name__ == "__main__":
    main()
