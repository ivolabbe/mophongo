#!/usr/bin/env python
"""Full-field RGB of the residual maps of three bands, for inspection.

Each band's residual (data minus all fitted models, on the 40 mas grid) is
summed 2 x 2 to the 80 mas MIRI pixels and scaled linearly by its own noise:
zero residual is mid-gray, +CLIP sigma is white, -CLIP sigma is black. A
neutral gray image is a clean subtraction; a colored blob is a residual in one
band, a bright or dark one a residual in all three. Pixels a band does not cover
are mid-gray in that channel, and black where no band has data.

The same is written for the images that were fitted (data minus background),
with the same scaling, so that the two can be blinked.

    python residual_rgb.py <dir with a2744_<band>/ outputs> <out dir> [--bands f1500w f1000w f770w]

Writes ``a2744_miri_residual_rgb_<r>_<g>_<b>.jpg`` (full resolution) and
``..._small.png`` (binned 4 x 4 more), and the same with ``data`` in the name.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

log = logging.getLogger("rgb")

DATA = Path.home() / "Astro/PROJECTS/UNCOVER/sci/miri/data/A2744/m0.2"
SCI = "abell2744clu-uncovered-v0.2-80mas-{band}_bcgsub_drz_sci.fits"
WHT = "abell2744clu-uncovered-v0.2-80mas-{band}_drz_wht.fits"
BIN = 2          # residual pixels per MIRI pixel, along one axis
CLIP = 6.0       # sigma mapped to black and white
SMALL = 4        # extra binning of the overview
MARGIN = 40      # pixels kept around the covered area

Image.MAX_IMAGE_PIXELS = None


def block_sum(image: np.ndarray, n: int) -> np.ndarray:
    """Sum n x n blocks, dropping a ragged edge."""
    ny, nx = (image.shape[0] // n) * n, (image.shape[1] // n) * n
    return image[:ny, :nx].reshape(ny // n, n, nx // n, n).sum(axis=(1, 3))


def robust_sigma(values: np.ndarray) -> float:
    """1.4826 x median absolute deviation of a subsample."""
    sample = values[:: max(values.size // 2_000_000, 1)]
    return float(1.4826 * np.median(np.abs(sample - np.median(sample))))


def channel(image: np.ndarray, covered: np.ndarray, sigma: float) -> np.ndarray:
    """A band as 8-bit values: linear, mid-gray at zero and where there are no data."""
    scaled = 0.5 + np.where(covered, image, 0.0) / (2 * CLIP * sigma)
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bands", nargs=3, default=["f1500w", "f1000w", "f770w"],
                    metavar=("R", "G", "B"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    residual, data, any_cover = [], [], None
    for band in args.bands:
        wht = fits.getdata(DATA / WHT.format(band=band))
        covered = np.isfinite(wht) & (wht > 0)
        res = block_sum(np.nan_to_num(fits.getdata(
            args.runs / f"a2744_{band}" / f"a2744_{band}_residual.fits").astype(np.float32)), BIN)
        sci = np.nan_to_num(fits.getdata(DATA / SCI.format(band=band)).astype(np.float32))
        if res.shape != covered.shape:
            raise ValueError(f"{band}: residual {res.shape} and mosaic {covered.shape} differ")
        sigma = robust_sigma(res[covered])
        # the fitted image has its background removed; do the same with a median here
        sci = sci - np.median(sci[covered][::50])
        log.info("%s: %.1f%% of the frame covered, residual sigma %.4f (10 nJy per pixel), "
                 "white at %+.3f", band, 100 * covered.mean(), sigma, CLIP * sigma)
        residual.append(channel(res, covered, sigma))
        data.append(channel(sci, covered, sigma))
        any_cover = covered if any_cover is None else (any_cover | covered)

    tag = "_".join(args.bands)
    # crop to the covered area; the offsets go into a sidecar so pixels can be traced back
    rows, cols = np.flatnonzero(any_cover.any(axis=1)), np.flatnonzero(any_cover.any(axis=0))
    y0, y1 = max(rows[0] - MARGIN, 0), min(rows[-1] + MARGIN + 1, any_cover.shape[0])
    x0, x1 = max(cols[0] - MARGIN, 0), min(cols[-1] + MARGIN + 1, any_cover.shape[1])
    (args.out / f"a2744_miri_rgb_{tag}.txt").write_text(
        f"R, G, B = {', '.join(args.bands)}; linear, mid-gray = 0, white/black = +-{CLIP:g} sigma\n"
        f"80 mas MIRI pixels, north up; image pixel (i, j) from the top left is mosaic pixel "
        f"x = {x0} + i, y = {y1 - 1} - j (0-indexed)\n")
    for name, layers in (("residual", residual), ("data", data)):
        rgb = np.dstack(layers)
        rgb[~any_cover] = 0
        rgb = rgb[y0:y1, x0:x1][::-1]   # north up: FITS rows run bottom to top
        full = args.out / f"a2744_miri_{name}_rgb_{tag}.jpg"
        Image.fromarray(rgb).save(full, quality=90, subsampling=0)
        ny, nx = (rgb.shape[0] // SMALL) * SMALL, (rgb.shape[1] // SMALL) * SMALL
        small = rgb[:ny, :nx].reshape(ny // SMALL, SMALL, nx // SMALL, SMALL, 3).mean(axis=(1, 3))
        Image.fromarray(small.astype(np.uint8)).save(full.with_name(full.stem + "_small.png"))
        log.info("wrote %s (%d x %d) and the overview", full.name, rgb.shape[1], rgb.shape[0])


if __name__ == "__main__":
    main()
