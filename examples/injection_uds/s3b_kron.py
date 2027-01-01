"""Stage 3b: Kron columns on the onecat catalogs, so that mophongo can build the release estimator est3.

The release catalogs (aperpy) carry a Kron (AUTO) flux, the flux in a fixed aperture and the circularized Kron radius
of the detection band; mophongo turns them into totcor_cat = (f_kron / f_aper) / EE_H(R_kron) and est3 =
ap_model x cor x totcor_cat + ap_res. Here they are measured with SEP on the mock F444W, as SExtractor does: Kron
radius from the first moment within 6 x the onecat ellipse, Kron factor 2.5, minimum radius 3.5 px (circle below
r_min = 1.75 in units of sqrt(a b)), other segments masked; the fixed apertures are 0.2, 0.32, 0.5 and 1.0"
diameter (0.32" = 8 px is the release catalog aperture; the others feed the s7 color test).

Adds to <OUT>/detect/<cat>/<cat>_cat.fits: kron_radius, kron_radius_circ (arcsec, Kron factor included), f_kron,
f_aper020, f_aper032, f_aper050, f_aper100 (10 nJy; no segment masking, as aperpy), kron_flag.
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common as C

KRON_K, R_MIN, APER_D = 2.5, 1.75, 0.32
APER_DS = (0.20, 0.32, 0.50, 1.00)      # arcsec diameters; column f_aper<100 D>


def main() -> None:
    import sep

    log = C.setup_logging("s3b_kron")
    sci = fits.getdata(C.OUT / "mock" / "mock_f444w_sci.fits").astype(np.float64)
    for cat in ("mock", "mock_deep"):
        p = C.OUT / "detect" / cat / f"{cat}_cat.fits"
        if not p.exists():                       # v5 realizations run the std catalog only
            log.info("%s: no catalog, skipped", cat)
            continue
        t = Table.read(p)
        seg = fits.getdata(C.OUT / "detect" / cat / f"{cat}_segmap.fits").astype(np.int32)
        x, y = np.asarray(t["x"], float), np.asarray(t["y"], float)
        a, b = np.asarray(t["a"], float), np.asarray(t["b"], float)
        th = np.clip(np.asarray(t["theta"], float), -np.pi / 2, np.pi / 2)    # float32 pi/2 rounds above pi/2
        ids = np.asarray(t["id"], np.int32)
        kr, kflag = sep.kron_radius(sci, x, y, a, b, th, 6.0, segmap=seg, seg_id=ids)
        kr = np.where(np.isfinite(kr) & (kr > 0), kr, 0.0)
        circ = kr * np.sqrt(a * b) < R_MIN
        e = ~circ
        fk = np.zeros(len(t))
        fflag = np.zeros(len(t), np.int16)
        fk[e], _, fflag[e] = sep.sum_ellipse(sci, x[e], y[e], a[e], b[e], th[e], KRON_K * kr[e], subpix=1,
                                             segmap=seg, seg_id=ids[e])
        fk[circ], _, fflag[circ] = sep.sum_circle(sci, x[circ], y[circ], 2 * R_MIN, subpix=1, segmap=seg,
                                                  seg_id=ids[circ])
        r_circ = np.where(circ, 2 * R_MIN, KRON_K * kr * np.sqrt(a * b)) * C.PIX_HI
        fa = {f"f_aper{round(100 * d):03d}": sep.sum_circle(sci, x, y, d / 2 / C.PIX_HI, subpix=5)[0] for d in APER_DS}
        for col in ("kron_radius", "kron_radius_circ", "f_kron", *fa, "kron_flag"):
            if col in t.colnames:
                t.remove_column(col)
        t["kron_radius"], t["kron_radius_circ"] = kr, r_circ
        t["f_kron"] = fk
        for col, v in fa.items():
            t[col] = v
        t["kron_flag"] = kflag | fflag
        t.meta["KRONK"], t.meta["APERD"] = KRON_K, APER_D
        t.write(p, overwrite=True)
        log.info("%s: Kron radius circ median %.3f\" (%.0f%% at the 3.5 px minimum); f_kron/f_aper032 median %.2f",
                 cat, np.median(r_circ), 100 * circ.mean(), np.nanmedian(fk / fa["f_aper032"]))


if __name__ == "__main__":
    main()
