#!/usr/bin/env python
"""A local run directory that reuses the fits of an earlier run for a photometry-only pass.

The local counterpart of ``photometry_run.sh``, for runs whose full outputs are on this
machine (``scratch/ozstar/out``: Abell 2744 run1; the MINERVA runs are on OzStar only). Per
band, in ``<out>/<new run>/<name>/``:

    copied  the fit tables (all versions), templates, scene catalog and PSF maps: what a
            photometry pass reads and rewrites or archives
    linked  the residual, the template stamps and the kernel map: read only by the pass (it
            writes the fit table alone). ``repaired/`` is not linked: the pass writes there
            when the repair cache does not match, and must not write into the earlier run

and each ``--repair-cache`` file (``<field>_repair_cache.fits``), copied into the new run.
The pass configs go to ``<new run>/configs/``: the config snapshot the earlier run saved per
band, with the cluster paths replaced by the inputs of the source config of the same name in
``--config-dir``, ``fit.phot`` set to the settings of the earlier run's last photometry pass
(header card ``PHOTCFG`` of its fit table), the given ``psf.ee_anchor``, and ``out_dir`` the
new band directory. Refuses to touch a run directory that exists.

    python photometry_run_local.py run1 run2 --config-dir ../uncovered \\
        --repair-cache ../../scratch/ozstar/out/a2744_repair_cache.fits
    python -m mophongo.pipeline <run2>/configs/a2744_f770w.json phot      # per band

``run1`` of Abell 2744 sits at the top of the output directory (it was fetched before local
runs were versioned); every later run is ``<out>/<run>``.
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import re
import shutil
from dataclasses import fields
from pathlib import Path

from astropy.io import fits

log = logging.getLogger("photometry_run_local")

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "scratch" / "ozstar" / "out"
#: A band's run name, ``<field>_f<band>w``; variants (``_trial``, ``_bcgfit``) do not match.
BAND_NAME = re.compile(r"^[a-z0-9]+_f\d+w$")
INPUTS = ("sci_hi", "wht_hi", "segmap", "catalog", "csv_hi", "sci_lo", "wht_lo", "csv_lo")
COPY = ("_templates.fits", "_scene_catalog.csv", "_psf_hi.fits", "_psf_hi.geojson", "_psf_lo.fits",
        "_psf_lo.geojson")
LINK = ("_residual.fits", "_stamps.h5", "_kernel.fits", "_kernel.geojson")


def read_config(path: Path) -> dict:
    """A run config: JSON with ``#`` comment lines."""
    return json.loads("".join(line for line in path.open() if not line.lstrip().startswith("#")))


def phot_settings(fit_table: Path) -> dict:
    """The ``fit.phot`` settings of a fit table's last photometry pass, from its header card ``PHOTCFG``."""
    card = fits.getheader(fit_table, 1)["PHOTCFG"]
    inner = re.fullmatch(r"PhotConfig\((.*)\)", card).group(1)
    return {k: ast.literal_eval(v) for k, v in re.findall(r"(\w+)=('[^']*'|[^,]+)", inner)}


def pass_config(src_dir: Path, name: str, config_dir: Path, dst_dir: Path, ee_anchor: str) -> dict:
    """The config of the photometry pass of one band (see the module docstring)."""
    from mophongo.fit import PhotConfig

    cfg = read_config(src_dir / f"{name}.json")
    local = read_config(config_dir / f"{name}.json")
    for key in INPUTS:
        if Path(cfg[key]).name != Path(local[key]).name:
            raise ValueError(f"{name} {key}: {cfg[key]} is not the local {local[key]}")
        cfg[key] = local[key]
    cfg["psf"]["dir"] = local["psf"]["dir"]
    cfg["psf"]["ee_anchor"] = ee_anchor
    cfg["out_dir"] = str(dst_dir)
    phot = phot_settings(src_dir / f"{name}_fit_table.fits")
    unknown = set(phot) - {f.name for f in fields(PhotConfig)}
    if unknown:
        raise ValueError(f"{name}: PHOTCFG has settings this code lacks: {sorted(unknown)}")
    cfg["fit"]["phot"].update(phot)
    left = [f"{k} = {v}" for k, v in _strings(cfg) if "/fred/" in v]
    if left:
        raise ValueError(f"{name}: cluster paths left in the config: {left}")
    return cfg


def _strings(d: dict, pre: str = "") -> list[tuple[str, str]]:
    """Every string value of a nested dict, with its dotted key."""
    out = []
    for k, v in d.items():
        if isinstance(v, dict):
            out += _strings(v, f"{pre}{k}.")
        elif isinstance(v, str):
            out.append((pre + k, v))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("src", help="earlier run, e.g. run1")
    p.add_argument("dst", help="new run, e.g. run2")
    p.add_argument("--config-dir", type=Path, required=True,
                   help="the local source configs, <name>.json (e.g. ../uncovered)")
    p.add_argument("--repair-cache", type=Path, nargs="+", default=[],
                   help="the earlier run's <field>_repair_cache.fits, copied into the new run")
    p.add_argument("--ee-anchor", default="crds", choices=("crds", "none"))
    p.add_argument("--names", nargs="+", help="band runs to take (default: every <field>_f<band>w)")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    src = args.out if args.src == "run1" else args.out / args.src
    dst = args.out / args.dst
    if dst.exists():
        raise SystemExit(f"{dst} exists; not touching it")
    names = args.names or sorted(d.name for d in src.iterdir() if d.is_dir() and BAND_NAME.match(d.name))
    if not names:
        raise SystemExit(f"no <field>_f<band>w directories in {src}")
    (dst / "configs").mkdir(parents=True)
    for cache in args.repair_cache:
        if not cache.name.endswith("_repair_cache.fits"):
            raise SystemExit(f"{cache} is not a <field>_repair_cache.fits")
        shutil.copy2(cache, dst / cache.name)
    for name in names:
        s, d = src / name, dst / name
        d.mkdir()
        for f in sorted(s.glob(f"{name}_fit_table*.fits")):
            shutil.copy2(f, d / f.name)
        for suffix in COPY:
            shutil.copy2(s / f"{name}{suffix}", d / f"{name}{suffix}")
        for suffix in LINK:
            os.symlink(s / f"{name}{suffix}", d / f"{name}{suffix}")
        cfg = pass_config(s, name, args.config_dir, d, args.ee_anchor)
        (dst / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        log.info("%s: %d entries, config written", name, len(list(d.iterdir())))


if __name__ == "__main__":
    main()
