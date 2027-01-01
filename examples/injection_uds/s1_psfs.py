"""Stage 1: the drizzled PSFs of the section, F444W and F770W, as mophongo builds them for a real run.

mophongo's own PSF step (Pipeline.build_psfs: STDPSF grids at the exposure dates, drizzled through the exposures of
the grizli _wcs.csv tables, CRDS encircled-energy anchor, the default MIRI Gaussian broadening) runs on empty stand-in
mosaics with the WCS of the section (40 mas) and of the nested 80 mas grid. The stamps are then read at one position
each (mophongo.cli.psf_to_fits) on the 40 mas grid:

    F444W  the center of the section (the MINERVA-UDS n3.0 F444W exposures, shipped with onecat)
    F770W  the center of the part of the section that MIRI covers (18%; MINERVA-UDS m3.1 F770W exposures)

Both stamps keep the sums mophongo gives them (the encircled energy inside the 4" stamp). The mock renders every
source with these stamps at these sums, and the fits use them as psf.file_hi / psf.file_lo, so sim and fit share
one PSF per band (idealized: no PSF error).

Writes <OUT>/psf/psf_f444w.fits, psf_f770w.fits (101 x 101 at 40 mas, PIXSCALE card) and the build log.

usage: python s1_psfs.py [band ...]   (MIRI bands of common.MIRI, default f770w; F1500W from v5 on: its build runs in
psf/run_f1500w and writes psf_f1500w*.fits; the F444W stamp is written only when missing)
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common as C


def main() -> None:
    log = C.setup_logging("s1_psfs")
    from onecat.layout import field_dir
    from regionmap import read_wcs_csv
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from mophongo.pipeline import Pipeline

    d = C.OUT / "psf"
    d.mkdir(parents=True, exist_ok=True)
    csv_hi = d / "uds-n3.0-f444w_wcs.csv"
    with gzip.open(field_dir(C.FIELD) / "wcs" / "f444w_wcs.csv.gz", "rb") as f, open(csv_hi, "wb") as g:
        shutil.copyfileobj(f, g)

    whi, wlo = C.section_wcs_hi(), C.section_wcs_lo()
    ny, nx = C.REGION[3], C.REGION[2]
    C.write_image(d / "stub_f444w_sci.fits", np.zeros((ny, nx), np.float32), whi, FILTER="F444W")
    C.write_image(d / "stub_f444w_wht.fits", np.ones((ny, nx), np.float32), whi, FILTER="F444W")
    seg = np.zeros((ny, nx), np.int32)
    seg[ny // 2 - 2:ny // 2 + 3, nx // 2 - 2:nx // 2 + 3] = 1
    fits.writeto(d / "stub_seg.fits", seg, whi.to_header(), overwrite=True)
    ra, dec = whi.pixel_to_world_values(nx / 2 - 0.5, ny / 2 - 0.5)
    Table({"id": [1], "x": [nx / 2 - 0.5], "y": [ny / 2 - 0.5], "ra": [float(ra)], "dec": [float(dec)]}).write(
        d / "stub_cat.fits", overwrite=True)

    corners = whi.pixel_to_world_values([-0.5, nx - 0.5, nx - 0.5, -0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5])
    sec = Polygon(np.column_stack(corners))
    for mb in sys.argv[1:] or ["f770w"]:
        mi = C.MIRI[mb]
        C.write_image(d / f"stub_{mb}_sci.fits", np.zeros((ny // 2, nx // 2), np.float32), wlo, FILTER=mb.upper())
        C.write_image(d / f"stub_{mb}_wht.fits", np.ones((ny // 2, nx // 2), np.float32), wlo, FILTER=mb.upper())
        # where MIRI covers the section
        miri = unary_union(list(read_wcs_csv(str(mi["csv"])).footprints.values())).intersection(sec)
        lo_pos = miri.representative_point() if not miri.centroid.within(miri) else miri.centroid
        log.info("MIRI %s covers %.1f%% of the section; its PSF at (%.5f, %.5f), F444W PSF at (%.5f, %.5f)",
                 mb, 100 * miri.area / sec.area, lo_pos.x, lo_pos.y, ra, dec)
        cfg_name = "psf_run.json" if mb == "f770w" else f"psf_run_{mb}.json"
        cfg = {
            "name": "psf", "out_dir": str(d / ("run" if mb == "f770w" else f"run_{mb}")),
            "sci_hi": str(d / "stub_f444w_sci.fits"), "wht_hi": str(d / "stub_f444w_wht.fits"),
            "segmap": str(d / "stub_seg.fits"), "catalog": str(d / "stub_cat.fits"),
            "sci_lo": str(d / f"stub_{mb}_sci.fits"), "wht_lo": str(d / f"stub_{mb}_wht.fits"),
            "csv_hi": str(csv_hi), "csv_lo": str(mi["csv"]), "filter_lo": mb,
            "psf": {"dir": str(C.PSF_DIR), "pattern_hi": r"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4",
                    "pattern_lo": mi["pattern"], "size": 4.0, "date_mode": "all",
                    "provenance": "warn", "blur_fwhm": "default"},
        }
        (d / cfg_name).write_text(json.dumps(cfg, indent=2))
        Pipeline.from_config(d / cfg_name).build_psfs()
        stamps = [(mb, "psf_lo", (lo_pos.x, lo_pos.y))]
        if not (d / "psf_f444w_odd.fits").exists():
            stamps.insert(0, ("f444w", "psf_hi", (float(ra), float(dec))))
        write_stamps(d, cfg_name, stamps, log)
    log.info("wrote %s", d)


def write_stamps(d, cfg_name: str, stamps: list, log) -> None:
    """Read each PSF stamp at its position on the 40 mas grid, log its EE, and write the recentered odd stamp."""
    from mophongo.cli import psf_to_fits

    for band, kind, pos in stamps:
        out = d / f"psf_{band}.fits"
        psf_to_fits(str(d / cfg_name), pos[0], pos[1], str(out), kind=kind, pixel_scale=C.PIX_HI)
        with fits.open(out, mode="update") as h:
            p = h[0].data.astype(np.float64)
            h[0].header["PIXSCALE"] = (C.PIX_HI, "arcsec")
            h[0].header["PSFRA"], h[0].header["PSFDEC"] = pos
            yy, xx = np.indices(p.shape)
            c = (np.array(p.shape) - 1) / 2
            r = np.hypot(yy - c[0], xx - c[1]) * C.PIX_HI
            ee = {rad: p[r <= rad].sum() / p.sum() for rad in (0.1, 0.2, 0.35, 0.5, 1.0)}
            log.info("%s PSF: %s, sum %.4f (EE in the 4\" stamp), peak %.4f; fraction of the stamp sum within "
                     "r = %s", band, p.shape, p.sum(), p.max() / p.sum(),
                     ", ".join(f'{k}": {v:.3f}' for k, v in ee.items()))
        odd = recenter_odd(fits.getdata(out).astype(np.float64))
        h = fits.getheader(out)
        h["COMMENT"] = "padded to odd size and shifted (cubic spline) so the centroid within r = 3 px is the center"
        fits.writeto(d / f"psf_{band}_odd.fits", odd.astype(np.float32), h, overwrite=True)
        log.info("%s PSF recentered to %s, sum %.4f", band, odd.shape, odd.sum())


def recenter_odd(p: np.ndarray, rad: float = 3.0, niter: int = 5) -> np.ndarray:
    """Pad an even stamp by one row and column and shift it (cubic spline) so that its centroid within `rad` px of
    the center lands on the central pixel; the sum is kept."""
    from scipy import ndimage

    if p.shape[0] % 2 == 0:
        p = np.pad(p, ((0, 1), (0, 1)))
    c = (p.shape[0] - 1) / 2
    yy, xx = np.indices(p.shape)
    q = p.copy()
    total = (0.0, 0.0)
    for _ in range(niter):
        m = np.hypot(yy - c, xx - c) <= rad
        dy = (q[m] * (yy[m] - c)).sum() / q[m].sum()
        dx = (q[m] * (xx[m] - c)).sum() / q[m].sum()
        total = (total[0] - dy, total[1] - dx)
        q = ndimage.shift(p, total, order=3, mode="constant")
        if max(abs(dy), abs(dx)) < 1e-4:
            break
    if max(abs(total[0]), abs(total[1])) > 1.0:
        raise RuntimeError(f"PSF centroid more than 1 px from the stamp center: shift {total}")
    return q * p.sum() / q.sum()


if __name__ == "__main__":
    main()
