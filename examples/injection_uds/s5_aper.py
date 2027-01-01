"""Stage 5: basic F770W aperture photometry at the onecat positions, for comparison with mophongo.

A circular aperture of radius 0.35" (diameter 0.7", 2.6 x the F770W FWHM) on the 80 mas mock, centered on the
detection position, no local background (the mock's sky is zero, as mophongo's background map assumes), no neighbor
subtraction, and the point-source aperture correction of the stage-1 F770W PSF summed 2 x 2 onto the 80 mas grid
(its stamp sum is the encircled energy inside 4", so the correction goes to the total). The error is the empty-aperture
noise: the same aperture at 20000 random positions of the noise-only F770W mock (1.4826 x MAD).

Writes <OUT>/aper/aper_<catalog>.ecsv for the std and deep catalogs.
"""
from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common as C

R_AP = 0.35            # arcsec


def main() -> None:
    import sep

    log = C.setup_logging("s5_aper")
    d = C.OUT / "aper"
    d.mkdir(parents=True, exist_ok=True)
    sci = fits.getdata(C.OUT / "mock" / "mock_f770w_sci.fits").astype(np.float64)
    noise = fits.getdata(C.OUT / "noise" / "noise_f770w.fits").astype(np.float64)
    psf = fits.getdata(C.OUT / "psf" / "psf_f770w_odd.fits").astype(np.float64)
    r = R_AP / C.PIX_LO
    # PSF on the 80 mas grid, binned as the mock: lo pixel j covers hi pixels 2j and 2j+1, so hi coordinate u maps
    # to lo (u - 0.5) / 2. Pad the 101 x 101 stamp (center hi 50) by one in front: center hi 51 -> lo 25.25.
    big = np.pad(psf, ((1, 0), (1, 0)))
    lo = big.reshape(51, 2, 51, 2).sum(axis=(1, 3))
    c = (51 - 0.5) / 2
    ee_ap = sep.sum_circle(np.ascontiguousarray(lo), np.array([c]), np.array([c]), r, subpix=5)[0][0]
    apcorr = 1.0 / ee_ap
    rng = np.random.default_rng([C.SEED, 5])
    xs, ys = rng.uniform(40, 2008, 20000), rng.uniform(40, 2008, 20000)
    f = sep.sum_circle(noise, xs, ys, r, subpix=5)[0]
    sig = 1.4826 * np.median(np.abs(f - np.median(f)))
    log.info("F770W r = %.2f\": point-source aperture fraction of the total %.4f (correction %.3f); empty-aperture "
             "sigma %.4f (10 nJy) -> 5 sigma total depth %.2f AB (point source)", R_AP, ee_ap, apcorr, sig,
             C.ZP - 2.5 * np.log10(5 * sig * apcorr))
    for cat in ("mock", "mock_deep"):
        t = Table.read(C.OUT / "detect" / cat / f"{cat}_cat.fits")
        x, y = (np.asarray(t["x"], float) - 0.5) / 2, (np.asarray(t["y"], float) - 0.5) / 2
        fa = sep.sum_circle(sci, x, y, r, subpix=5)[0]
        out = Table({"id": t["id"], "x": t["x"], "y": t["y"], "ap_flux": fa, "ap_err": np.full(len(t), sig),
                     "ap_flux_total": fa * apcorr, "ap_err_total": np.full(len(t), sig * apcorr)})
        out.meta.update({"r_arcsec": R_AP, "apcorr": apcorr, "empty_sigma": sig})
        out.write(d / f"aper_{cat}.ecsv", overwrite=True)
        log.info("%s: %d apertures", cat, len(out))


if __name__ == "__main__":
    main()
