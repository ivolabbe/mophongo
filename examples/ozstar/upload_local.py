#!/usr/bin/env python
"""Stage a config's inputs on OzStar from this machine instead of from CANFAR.

``stage.sh`` copies inputs from ``arc:`` on a datamover node, which covers a
survey whose release lives on CANFAR. Inputs that exist only on a laptop (the
UNCOVER Abell 2744 mosaics, which come from Google Drive and a local
conversion) have no arc path, and no cluster node can reach back to the laptop.
So for those the copy runs the other way, from here, and this script is the
whole of the difference: the rest of the toolkit is used unchanged.

Per config it does two things::

    python upload_local.py ../uncovered/a2744_f770w.json [...]
    python upload_local.py ../uncovered/*.json --dry-run

1. Writes ``<name>_stage.tsv`` here, one ``local:<path>\\t<basename>`` row per
   input. ``ozify.py`` resolves an input from the manifests in this directory
   before it reads arc, so with these in place it rewrites the configs without
   a CADC certificate and without a network.
2. Uploads every input that is not yet in ``$OZSTAR_MINERVA/<field>/{catalogs,mosaics}/<version>``. ``campaign.py``
   and ``submit.py stage`` then find a field short of nothing and submit no
   staging job.

Files are gzipped on the way and decompressed on arrival: mosaics are mostly
zeros and travel at a third of their size. Each lands under a hidden temporary
name and is moved into place only when its size matches, the same rule
``stage.sh`` follows, so a dropped connection never leaves a truncated input
under a name a fit would read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "canfar"))

from arcify import PATH_KEYS  # noqa: E402

import ozroot  # noqa: E402
import submit  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("upload")

#: Marks a manifest source that is a path on the machine that wrote it.
LOCAL = "local:"


def local_inputs(cfg_path: Path) -> tuple[str, dict[str, Path]]:
    """``(run name, staged basename -> local path)`` for one source config."""
    cfg = json.loads(re.sub(r"(?m)^\s*#.*$", "", cfg_path.read_text()))
    inputs: dict[str, Path] = {}
    for key in PATH_KEYS:
        value = cfg.get(key)
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = (cfg_path.parent / path).resolve()
        if not path.is_file():
            raise SystemExit(f"{cfg_path.name}: {key} is not a local file: {path}")
        inputs[path.name] = path
    return cfg.get("name", cfg_path.stem), inputs


def write_manifest(name: str, inputs: dict[str, Path], out_dir: Path) -> Path:
    """Write ``<name>_stage.tsv`` with ``local:`` sources."""
    tsv = out_dir / f"{name}_stage.tsv"
    tsv.write_text("".join(f"{LOCAL}{path}\t{base}\n"
                           for base, path in inputs.items()))
    return tsv


def remote_sizes() -> dict[str, int]:
    """``basename -> bytes`` of what is already in the shared <field>/mosaics and <field>/catalogs directories."""
    out = submit.ssh(
        f"find {shlex.quote(ozroot.minerva_dir())}/*/mosaics {shlex.quote(ozroot.minerva_dir())}/*/catalogs "
        f"{shlex.quote(ozroot.data_dir())} -type f -printf '%s %f\\n' 2>/dev/null", check=False)
    sizes: dict[str, int] = {}
    for line in out.splitlines():
        size, _, base = line.partition(" ")
        if size.isdigit() and base and not base.startswith(".") and not base.endswith(".gz"):
            sizes[base] = int(size)
    return sizes


def remote_md5(bases: list[str]) -> dict[str, str]:
    """``basename -> md5`` of the named files in the shared <field>/mosaics and <field>/catalogs directories."""
    if not bases:
        return {}
    out = submit.ssh(
        "md5sum -- " + " ".join(shlex.quote(ozroot.input_path(b)) for b in bases), check=False)
    digests: dict[str, str] = {}
    for line in out.splitlines():
        digest, _, path = line.partition("  ")
        if path:
            digests[Path(path).name] = digest
    return digests


def local_md5(path: Path) -> str:
    """MD5 of a local file, read in chunks so a mosaic is never held whole."""
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_one(path: Path, base: str) -> None:
    """Stream one file to its shared directory (<field>/mosaics or <field>/catalogs), compressed in transit."""
    final = ozroot.input_path(base)
    data = str(Path(final).parent)
    tmp = f"{data}/.{base}.upload"
    size = path.stat().st_size
    remote = (
        f"umask 002 && mkdir -p {shlex.quote(data)} && gunzip -c > {shlex.quote(tmp)} && "
        f'[ "$(stat -c %s {shlex.quote(tmp)})" = "{size}" ] && '
        f"mv {shlex.quote(tmp)} {shlex.quote(final)}"
    )
    gz = subprocess.Popen(["gzip", "-1", "-c", str(path)], stdout=subprocess.PIPE)
    sent = subprocess.run(["ssh", ozroot.ssh_target(), remote], stdin=gz.stdout)
    gz.stdout.close()
    if gz.wait() != 0 or sent.returncode != 0:
        raise SystemExit(f"upload of {base} failed; nothing was put in place")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", type=Path, help="local RunConfig JSON files")
    ap.add_argument("--out-dir", type=Path, default=HERE,
                    help="where the manifests go; ozify.py reads them from here")
    ap.add_argument("--replace", action="store_true",
                    help="overwrite an input already on /fred whose content "
                         "differs from the local file")
    ap.add_argument("--dry-run", action="store_true",
                    help="write the manifests and list what would be sent, "
                         "without contacting the cluster")
    args = ap.parse_args()

    wanted: dict[str, Path] = {}
    for cfg_path in args.configs:
        name, inputs = local_inputs(cfg_path)
        tsv = write_manifest(name, inputs, args.out_dir)
        log.info("%-18s -> %s  (%d inputs)", name, tsv.name, len(inputs))
        for base, path in inputs.items():
            if wanted.setdefault(base, path) != path:
                raise SystemExit(f"two inputs share the name {base}: "
                                 f"{wanted[base]} and {path}")

    total = sum(p.stat().st_size for p in wanted.values())
    log.info("%d distinct input(s), %.1f GB, for %s", len(wanted), total / 1e9,
             ozroot.minerva_dir())
    have = {} if args.dry_run else remote_sizes()
    # An equal size is not equal content: a FITS file remade on the same grid
    # keeps its byte count. Hash those, and only those, on both ends.
    same_size = [b for b, p in wanted.items() if have.get(b) == p.stat().st_size]
    have_md5 = remote_md5(same_size)
    for base, path in sorted(wanted.items()):
        size = path.stat().st_size
        if base in have_md5 and have_md5[base] == local_md5(path):
            log.info("  have   %s", base)
            continue
        if base in have and not args.replace:
            # Same name, different bytes: a staged input is about to change
            # under every run that has read it. That is a decision, not a retry.
            raise SystemExit(
                f"{base} is on /fred with {have[base]} bytes and local has "
                f"{size}{' with a different MD5' if have[base] == size else ''}. "
                "Pass --replace to overwrite it, or give the new "
                "file a name that carries its version.")
        log.info("  %-7s %s  (%.2f GB)", "replace" if base in have else "send",
                 base, size / 1e9)
        if args.dry_run:
            continue
        upload_one(path, base)
    log.info("dry run: nothing was sent" if args.dry_run else "inputs are in place")


if __name__ == "__main__":
    main()
