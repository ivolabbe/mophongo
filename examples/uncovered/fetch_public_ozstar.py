#!/usr/bin/env python
"""Put the Abell 2744 inputs that are public on the web onto OzStar from there.

The laptop's uplink is the slow leg of a release (well under 1 MB/s), and three
of the inputs can be had on OzStar without it:

* the F444W bCG-subtracted science image, a public UNCOVER DR3 file on Google
  Drive (``uncover_v5.2.0_abell2744clu_f444w_bcgs_out_sci.fits.gz``);
* the F444W weight image, the DJA grizli v7.2 mosaic on S3;
* the F444W frame table, likewise.

Everything else exists only in private Drive folders or is made by the staging
on this machine (MIRI mosaics, segmentation map, catalog), and goes up with
``../ozstar/upload_local.py``.

The staged files differ from the public ones by a crop to the nested grid and
by their header, so the cluster does not just download. For each image this
script sends the staged file's header (a few kB) and its MD5; the cluster
streams the public file, keeps the same rows, writes header + pixels, and
installs the result in ``$OZSTAR_BASE/data`` only if its MD5 equals the staged
file's. A file that fails the comparison is left out and reported, and
``upload_local.py`` then sends it the slow way.

    export OZSTAR_USER=<cluster username>
    python fetch_public_ozstar.py            # fetch, verify, install
    python fetch_public_ozstar.py --dry-run  # show the plan
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ozstar"))
os.environ.setdefault(
    "OZSTAR_BASE",
    f"/fred/{os.environ.get('OZSTAR_PROJECT', 'oz030')}/"
    f"{os.environ.get('OZSTAR_USER', '')}/mophongo_uncover",
)
import ozroot  # noqa: E402

log = logging.getLogger("fetch")

DATA = Path(os.environ.get("DATA", Path.home() / "Astro/PROJECTS/UNCOVER/sci/miri/data"))
N72 = DATA / "A2744" / "n7.2"
DJA = "https://s3.amazonaws.com/grizli-v2/JwstMosaics/v7"
DRIVE = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"


@dataclass(frozen=True)
class Public:
    """A staged file and the public file it can be rebuilt from."""

    staged: Path
    url: str
    crop: bool  # a release image cropped to the nested grid; False: the file as is


PUBLIC = [
    # UNCOVER DR3 page, NIRCam table, F444W "bCG-subtracted"
    Public(N72 / "uncover_v7.2_abell2744clu_f444w_bcgs_sci_f444w-matched_row1.fits",
           DRIVE.format(id="1TyZGsMbzjYkT_3iVPiB666NHuDzKkuTX"), crop=True),
    Public(N72 / "uncover_v7.2_abell2744clu_f444w_bcgs_wht_f444w-matched_row1.fits",
           f"{DJA}/abell2744clu-grizli-v7.2-f444w-clear_drc_wht.fits.gz", crop=True),
    Public(N72 / "abell2744clu-grizli-v7.2-f444w-clear_wcs.csv",
           f"{DJA}/abell2744clu-grizli-v7.2-f444w-clear_wcs.csv", crop=False),
]

BLOCK = 2880


def read_header(fh) -> bytes:
    """The primary header of an open FITS file, padding included."""
    out = b""
    while True:
        block = fh.read(BLOCK)
        if len(block) < BLOCK:
            raise ValueError("no END card")
        out += block
        if any(block[i:i + 80].rstrip() == b"END" for i in range(0, BLOCK, 80)):
            return out


def card(header: bytes, key: str) -> int:
    """An integer header value."""
    for i in range(0, len(header), 80):
        if header[i:i + 8].rstrip() == key.encode():
            return int(header[i + 10:i + 80].split(b"/")[0])
    raise KeyError(key)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def job(item: Public) -> dict:
    """What the cluster needs to rebuild and check one staged file."""
    out = {"name": item.staged.name, "url": item.url, "md5": md5(item.staged),
           "size": item.staged.stat().st_size}
    if item.crop:
        with open(item.staged, "rb") as fh:
            header = read_header(fh)
        out.update(header=base64.b64encode(header).decode(),
                   nx=card(header, "NAXIS1"), ny=card(header, "NAXIS2"),
                   bitpix=card(header, "BITPIX"),
                   x0=card(header, "NESTX0"), y0=card(header, "NESTY0"))
    return out


# Runs on the cluster with the system python3: standard library only.
REMOTE = r'''
import base64, hashlib, json, os, subprocess, sys, urllib.request, zlib
BLOCK = 2880
data_dir, src_dir = sys.argv[1], sys.argv[2]
jobs = json.load(open(sys.argv[3]))
os.makedirs(data_dir, exist_ok=True); os.makedirs(src_dir, exist_ok=True)

def read_exact(fh, n):
    buf = b""
    while len(buf) < n:
        chunk = fh.read(n - len(buf))
        if not chunk:
            break
        buf += chunk
    return buf

def header_of(fh):
    out = b""
    while True:
        block = read_exact(fh, BLOCK)
        if len(block) < BLOCK:
            raise ValueError("no END card")
        out += block
        if any(block[i:i + 80].rstrip() == b"END" for i in range(0, BLOCK, 80)):
            return out

def card(header, key):
    for i in range(0, len(header), 80):
        if header[i:i + 8].rstrip() == key.encode():
            return int(header[i + 10:i + 80].split(b"/")[0])
    raise KeyError(key)

status = 0
for job in jobs:
    dst = os.path.join(data_dir, job["name"])
    if os.path.exists(dst) and os.path.getsize(dst) == job["size"]:
        print("have    %s" % job["name"]); continue
    raw = os.path.join(src_dir, job["name"] + ".public")
    subprocess.run(["curl", "-sSL", "--fail", "-o", raw, job["url"]], check=True)
    tmp = dst + ".fetch"
    digest = hashlib.md5()
    if "header" not in job:
        os.replace(raw, tmp)
        digest.update(open(tmp, "rb").read())
    else:
        opener = ["gunzip", "-c", raw] if open(raw, "rb").read(2) == b"\x1f\x8b" else ["cat", raw]
        proc = subprocess.Popen(opener, stdout=subprocess.PIPE)
        src = header_of(proc.stdout)
        nx, bytepix = card(src, "NAXIS1"), abs(card(src, "BITPIX")) // 8
        # the crop keeps whole rows, so the columns and the pixel type must agree
        if card(src, "BITPIX") != job["bitpix"] or job["x0"] != 0 or nx != job["nx"]:
            print("MISMATCH %s: public file is BITPIX %d, %d columns" % (job["name"], card(src, "BITPIX"), nx))
            proc.kill(); status = 1; continue
        row = nx * bytepix
        read_exact(proc.stdout, job["y0"] * row)  # rows below the nested grid
        head = base64.b64decode(job["header"])
        with open(tmp, "wb") as out:
            out.write(head); digest.update(head)
            left = job["ny"] * row
            while left:
                chunk = read_exact(proc.stdout, min(left, 1 << 24))
                if not chunk:
                    break
                out.write(chunk); digest.update(chunk); left -= len(chunk)
            pad = b"\0" * (-(len(head) + job["ny"] * row) % BLOCK)
            out.write(pad); digest.update(pad)
        proc.kill()
        os.remove(raw)
    if digest.hexdigest() == job["md5"]:
        os.replace(tmp, dst)
        print("fetched %s: identical to the staged file" % job["name"])
    else:
        os.remove(tmp)
        print("MISMATCH %s: the public file does not give the staged pixels" % job["name"])
        status = 1
sys.exit(status)
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show the plan, contact nothing")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    target, data_dir = ozroot.ssh_target(), ozroot.data_dir()
    src_dir = f"{ozroot.base_root()}/src"
    for item in PUBLIC:
        log.info("%-75s <- %s", item.staged.name, item.url.split("?")[0])
    if args.dry_run:
        log.info("(dry run) into %s:%s", target, data_dir)
        return
    jobs = [job(item) for item in PUBLIC]
    remote_dir = f"{ozroot.base_root()}/bin"
    payload = {"fetch_public.py": REMOTE, "fetch_public.json": json.dumps(jobs)}
    subprocess.run(["ssh", target, f"mkdir -p {remote_dir} {src_dir}"], check=True)
    for name, text in payload.items():
        subprocess.run(["ssh", target, f"cat > {remote_dir}/{name}"],
                       input=text.encode(), check=True)
    done = subprocess.run(
        ["ssh", target, f"python3 {remote_dir}/fetch_public.py {data_dir} {src_dir} "
                        f"{remote_dir}/fetch_public.json"])
    if done.returncode:
        log.warning("some files could not be rebuilt from public sources; "
                    "upload_local.py will send them")


if __name__ == "__main__":
    main()
