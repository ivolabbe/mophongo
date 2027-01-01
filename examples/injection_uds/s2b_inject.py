"""Stage 2b: inject 2000 sources into the mock noise of both bands, with truth.

Population (seeded, common.SEED):
- 2000 sources: 1700 at uniform positions (64 px from the edges) and 300 companions, each 0.2-1.5" (uniform in
  radius) from a random earlier source, so that close pairs are well sampled.
- 10% stars (point sources); galaxies Sersic with n from three families (55% U(0.6, 1.5), 30% U(1.5, 3),
  15% U(3, 5)), axis ratio U(0.25, 1), position angle U(0, pi).
- Brightness: S/N log-uniform in 1-300, where S/N = F444W total flux / sigma_ap, the 1-sigma noise of a
  0.32" diameter aperture at the source position (empty apertures on the noise mock, scaled by the local weight).
- Size: log10(r_e / arcsec) = log10(0.12) - 0.10 (m_F444W - 27) + N(0, 0.20), clipped to 0.02-1.0"
  (high-z NIRCam size-magnitude relation, roughly 0.1" at m = 28; semi-major axis).
- F770W: the same profile, f770 = f444 x 10^(0.4 x 0.5) (m_F444W - m_F770W = 0.5 for every source).

Population "pairs" (INJ_POP=pairs, version v2) and "pairs_bright" (v3): 1000 pairs, 2000 sources, for the crowding
test ("pairs_color", v4: as v3 with every source's color uniform in -2 to 1). Pair centers uniform; the primary has
S/N log-uniform in 10-300 (v2) or 30-3000 (v3, v4), the companion is 0-4 mag fainter (uniform in delta m) at 0.2-1.5"
(uniform) in a random direction. Primaries have m_F444W - m_F770W = 0.5, companions a color uniform in -0.5 to 1.5,
so that light taken from the wrong member changes the color. Stars, Sersic indices, sizes and shapes as above.

Population "mixed" (INJ_POP=mixed, v5): 1000 field sources at uniform positions with F444W S/N log-uniform in 10-3000,
plus 500 pairs as in v3-v4 (primary S/N 30-3000, companion 0-4 mag fainter at 0.2-1.5"). Every source has
m444 - m770 and m444 - m1500 drawn independently, uniform in -2 to 1.

Population "pairs_contam" (v7): 1000 pairs, primary S/N 50-3000, companion from 1.5 mag fainter to 3.5 mag brighter
in F444W (uniform in mag) at 0.25-0.9" (wide enough that a neighbor 1.5 mag bluer, i.e. 4x fainter in MIRI relative to
F444W, still reaches MIRI neighbor/own ~2); primary colors as "mixed", companion = primary + s (1.5 + N(0, 0.2)) mag in both MIRI
bands with s = +1 or -1 at random per pair (Ivo: neighbor 1.5 mag redder, and 1.5 mag bluer), so both offsets get the
same brightness and contamination range; fills neighbor/own light 0-2.5 at MIRI S/N > 5.

Population "mixed_dc" (v6): as "mixed", but each pair's companion has the primary's colors plus s x (1.5 + N(0, 0.2))
mag in both MIRI bands, s = +1 or -1 at random per pair (Ivo: a contaminant typically 1.5 mag redder, or 1.5 mag
fainter in MIRI). Field sources keep independent colors.

Populations "contam_rand" (v8) and "contam_dc" (v9): as "mixed" and "mixed_dc" (1000 field sources, 500 pairs), but
brighter and more crowded, so that both MIRI bands reach S/N ~2500 and neighbor/own light ~2 (Ivo, 2026-12-19: "run both
experiments to 2x neighbor light, to 2500"). Base: 900 field sources at F444W S/N 10-3000 and 450 pairs with primary
S/N 50-3000; bright tail: 100 field sources at S/N 3e3-3e5 and 50 pairs with primary S/N 3e3-1e5, half of the bright
sources stars (stars dominate the counts at m < 19). A first try with field S/N 10-3e5 and primaries 50-1e5 for all
sources put ~670 galaxies with 20-40 arcsec^2 segments in each field: segments covered 66% of it and swallowed the faint
sources (29% matched at S/N 10-100). Companions at 0.25-0.9". The pair magnitude difference is drawn in F770W (companion 1.5 mag fainter to 3.5 mag brighter, uniform in
mag): the companion's F444W flux follows from its color, so a bluer and a redder neighbor reach the same MIRI
neighbor/own range (contamination is normalized to the source's own MIRI light). v8: companion colors U(-2, 1),
independent; v9: companion = primary + s (1.5 + N(0, 0.2)) mag as in v6.

MIRI bands: F770W always; F1500W too where <OUT>/noise/noise_f1500w.fits and psf/psf_f1500w_odd.fits exist (v5 on).

Rendering: onecat.inject.render.render_source (exact Sersic pixel integration convolved with the PSF), on the 40 mas
grid in both bands with the stage-1 PSFs (odd 101 x 101 stamps, 4"); F770W is then summed 2 x 2 onto the 80 mas grid.
Each source carries flux x stamp sum (the light beyond the 4" stamp is lost, as mophongo's PSF model assumes).

Truth per source includes the noiseless aperture fluxes of the source alone and of all sources (F444W r = 0.16",
F770W r = 0.35"), so that the flux from neighbors inside the aperture (contamination) is known.

Writes <OUT>/mock/: mock_f444w_sci.fits, mock_f444w_wht.fits, mock_f770w_sci.fits, mock_f770w_rms.fits,
model_f444w.fits, model_f770w.fits, truth.ecsv, inject_stamps.png.
"""
from __future__ import annotations

import os
import time

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common as C

N_TOTAL, N_COMP, F_STAR = 2000, 300, 0.10
SNR_RANGE = (1.0, 300.0)
AP_SNR_R = 0.16          # arcsec: radius of the aperture that defines the injected S/N
AP_770_R = 0.35          # arcsec: F770W aperture radius of the truth contamination and the aperture photometry
MARGIN = 64
POP = os.environ.get("INJ_POP", "field")  # field (v1), pairs (v2), pairs_bright (v3), pairs_color (v4), mixed (v5)
N_FIELD_MIXED, FIELD_SNR_MIXED, COLOR_RANGE_MIXED = 1000, (10.0, 3000.0), (-2.0, 1.0)
PAIR_DCOLOR, PAIR_DCOLOR_SCATTER = 1.5, 0.2      # v6 (mixed_dc): companion - primary color, sign random per pair
AP_MIRI_R = {"f770w": 0.35, "f1500w": 0.65}     # arcsec: truth contamination apertures (~1.3 x FWHM)
N_PAIRS, PAIR_DM, PAIR_SEP = 1000, (0.0, 4.0), (0.2, 1.5)
CONTAM_POPS = ("contam_rand", "contam_dc")   # v8, v9: pair delta m drawn in F770W, bright range to MIRI S/N ~2500
N_BRIGHT_FIELD, N_BRIGHT_PAIRS = (100, 50) if POP in CONTAM_POPS else (0, 0)
BRIGHT_SNR_FIELD, BRIGHT_SNR_PAIR, BRIGHT_F_STAR = (3.0e3, 3.0e5), (3.0e3, 1.0e5), 0.5
if POP in ("pairs_contam",) + CONTAM_POPS:      # v7: fill MIRI neighbor/own light 0-2.5 for both color signs (a 1.5 mag bluer neighbor
    PAIR_DM, PAIR_SEP = (-3.5, 1.5), (0.25, 0.9)   # puts 4x less MIRI light in for the same F444W flux)
# m444 - m770 of (primary, companion): fixed 0.5 / U(-0.5, 1.5) in v2-v3; both U(-2, 1) in v4 (Ivo, 2026-12-18)
PAIR_COLORS = {"pairs": (None, (-0.5, 1.5)), "pairs_bright": (None, (-0.5, 1.5)),
               "pairs_color": ((-2.0, 1.0), (-2.0, 1.0)), "mixed": ((-2.0, 1.0), (-2.0, 1.0)),
               "mixed_dc": ((-2.0, 1.0), (-2.0, 1.0)), "pairs_contam": ((-2.0, 1.0), (-2.0, 1.0)),
               "contam_rand": ((-2.0, 1.0), (-2.0, 1.0)), "contam_dc": ((-2.0, 1.0), (-2.0, 1.0))}.get(POP)
# primary F444W S/N: v2's 10-300 reaches F770W S/N ~ 37 at most, so a companion 2-4 mag fainter never has F770W
# S/N > 5; v3 (pairs_bright) puts the primaries at 30-3000 (F770W S/N up to ~370)
PAIR_SNR = {"pairs": (10.0, 300.0), "pairs_bright": (30.0, 3000.0), "pairs_color": (30.0, 3000.0),
            "mixed": (30.0, 3000.0), "mixed_dc": (30.0, 3000.0), "pairs_contam": (50.0, 3000.0),
            "contam_rand": (50.0, 3000.0), "contam_dc": (50.0, 3000.0)}.get(POP)


def population(rng: np.random.Generator, shape: tuple[int, int], sigma_ap) -> Table:
    ny, nx = shape
    x = np.empty(N_TOTAL)
    y = np.empty(N_TOTAL)
    parent = np.full(N_TOTAL, -1)
    n_prim = N_TOTAL - N_COMP
    x[:n_prim] = rng.uniform(MARGIN, nx - 1 - MARGIN, n_prim)
    y[:n_prim] = rng.uniform(MARGIN, ny - 1 - MARGIN, n_prim)
    for i in range(n_prim, N_TOTAL):
        while True:
            p = rng.integers(0, i)
            r = rng.uniform(0.2, 1.5) / C.PIX_HI
            phi = rng.uniform(0, 2 * np.pi)
            xi, yi = x[p] + r * np.cos(phi), y[p] + r * np.sin(phi)
            if MARGIN <= xi <= nx - 1 - MARGIN and MARGIN <= yi <= ny - 1 - MARGIN:
                break
        x[i], y[i], parent[i] = xi, yi, p
    snr = np.exp(rng.uniform(np.log(SNR_RANGE[0]), np.log(SNR_RANGE[1]), N_TOTAL))
    flux = snr * sigma_ap(x, y)
    color = np.full(N_TOTAL, C.COLOR_444_770)
    if POP.startswith("pairs"):
        x, y, parent, flux, snr, color = pairs(rng, shape, sigma_ap)
    elif POP in ("mixed", "mixed_dc") + CONTAM_POPS:
        x, y, parent, flux, snr, color = mixed(rng, shape, sigma_ap)
    color1500 = (rng.uniform(*COLOR_RANGE_MIXED, N_TOTAL) if POP in ("mixed", "mixed_dc", "pairs_contam") + CONTAM_POPS
                 else np.full(N_TOTAL, np.nan))
    if POP in ("mixed_dc", "pairs_contam", "contam_dc"):        # companion = primary + s (1.5 + N(0, 0.2)), both MIRI bands
        comp = np.flatnonzero(parent >= 0)         # sign s random per pair (v6, v7)
        sign = rng.choice([-1.0, 1.0], comp.size)
        dcol = sign * (PAIR_DCOLOR + rng.normal(0, PAIR_DCOLOR_SCATTER, comp.size))
        color[comp] = color[parent[comp]] + dcol
        color1500[comp] = color1500[parent[comp]] + dcol
    if POP in CONTAM_POPS:   # v8, v9: pairs() drew delta m as if in F444W; move it to F770W (same delta m there)
        comp = np.flatnonzero(parent >= 0)
        fac = 10 ** (0.4 * (color[parent[comp]] - color[comp]))
        flux[comp] *= fac
        snr[comp] *= fac
    mag = C.ZP - 2.5 * np.log10(flux)
    star = rng.random(N_TOTAL) < F_STAR
    if N_BRIGHT_FIELD + N_BRIGHT_PAIRS:      # v8, v9: half of the bright tail are stars (layout as in mixed())
        npair = (N_TOTAL - N_FIELD_MIXED) // 2
        bright = np.zeros(N_TOTAL, bool)
        bright[N_FIELD_MIXED - N_BRIGHT_FIELD:N_FIELD_MIXED] = True
        bright[N_FIELD_MIXED + npair - N_BRIGHT_PAIRS:N_FIELD_MIXED + npair] = True
        bright[N_TOTAL - N_BRIGHT_PAIRS:] = True
        star[bright] = rng.random(bright.sum()) < BRIGHT_F_STAR
    fam = rng.choice(3, N_TOTAL, p=[0.55, 0.30, 0.15])
    n = np.select([fam == 0, fam == 1], [rng.uniform(0.6, 1.5, N_TOTAL), rng.uniform(1.5, 3, N_TOTAL)],
                  rng.uniform(3, 5, N_TOTAL))
    re = np.clip(10 ** (np.log10(0.12) - 0.10 * (mag - 27) + rng.normal(0, 0.20, N_TOTAL)), 0.02, 1.0)
    q = rng.uniform(0.25, 1.0, N_TOTAL)
    theta = rng.uniform(0, np.pi, N_TOTAL)
    re[star], n[star], q[star], theta[star] = 0.0, 0.0, 1.0, 0.0
    t = Table({"id": np.arange(1, N_TOTAL + 1), "x": x, "y": y, "parent_id": np.where(parent >= 0, parent + 1, 0),
               "star": star, "snr_in": snr, "flux_f444w": flux, "mag_f444w": mag,
               "flux_f770w": flux * 10 ** (0.4 * color), "color_444_770": color,
               "flux_f1500w": flux * 10 ** (0.4 * color1500), "color_444_1500": color1500, "re_arcsec": re, "sersic_n": n, "q": q, "theta": theta})
    t["flux_f444w"].description = "total F444W flux (10 nJy), the light beyond the 4\" PSF stamp included"
    return t


def mixed(rng: np.random.Generator, shape: tuple[int, int], sigma_ap) -> tuple[np.ndarray, ...]:
    """v5: N_FIELD_MIXED field sources, then (N_TOTAL - N_FIELD_MIXED) / 2 pairs (primaries, then companions)."""
    ny, nx = shape
    nf = N_FIELD_MIXED
    xf, yf = rng.uniform(MARGIN, nx - 1 - MARGIN, nf), rng.uniform(MARGIN, ny - 1 - MARGIN, nf)
    loguni = lambda rr, n: np.exp(rng.uniform(np.log(rr[0]), np.log(rr[1]), n))  # noqa: E731
    sf = loguni(FIELD_SNR_MIXED, nf - N_BRIGHT_FIELD)
    if N_BRIGHT_FIELD:
        sf = np.concatenate([sf, loguni(BRIGHT_SNR_FIELD, N_BRIGHT_FIELD)])
    npair = (N_TOTAL - nf) // 2
    sp0 = None                               # v5, v6: primary S/N drawn inside pairs() (keeps their random sequence)
    if N_BRIGHT_PAIRS:
        sp0 = np.concatenate([loguni(PAIR_SNR, npair - N_BRIGHT_PAIRS), loguni(BRIGHT_SNR_PAIR, N_BRIGHT_PAIRS)])
    xp, yp, pp, fp, sp, cp = pairs(rng, shape, sigma_ap, n=npair, snr_primary=sp0)
    return (np.concatenate([xf, xp]), np.concatenate([yf, yp]), np.concatenate([np.full(nf, -1), np.where(pp >= 0, pp + nf, -1)]),
            np.concatenate([sf * sigma_ap(xf, yf), fp]), np.concatenate([sf, sp]),
            np.concatenate([rng.uniform(*COLOR_RANGE_MIXED, nf), cp]))


def pairs(rng: np.random.Generator, shape: tuple[int, int], sigma_ap, n: int = N_PAIRS,
          snr_primary: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
    """Positions, parent index, F444W flux, S/N and color of n primary-companion pairs (primaries first)."""
    ny, nx = shape
    xp = rng.uniform(MARGIN + 40, nx - 1 - MARGIN - 40, n)
    yp = rng.uniform(MARGIN + 40, ny - 1 - MARGIN - 40, n)
    r = rng.uniform(*PAIR_SEP, n) / C.PIX_HI
    phi = rng.uniform(0, 2 * np.pi, n)
    x = np.concatenate([xp, xp + r * np.cos(phi)])
    y = np.concatenate([yp, yp + r * np.sin(phi)])
    parent = np.concatenate([np.full(n, -1), np.arange(n)])
    if snr_primary is None:
        snr_primary = np.exp(rng.uniform(np.log(PAIR_SNR[0]), np.log(PAIR_SNR[1]), n))
    fp = snr_primary * sigma_ap(xp, yp)
    flux = np.concatenate([fp, fp * 10 ** (-0.4 * rng.uniform(*PAIR_DM, n))])
    snr = flux / sigma_ap(x, y)
    cp, cc = PAIR_COLORS
    color = np.concatenate([np.full(n, C.COLOR_444_770) if cp is None else rng.uniform(*cp, n),
                            rng.uniform(*cc, n)])
    return x, y, parent, flux, snr, color


def render_into(img: np.ndarray, psf: np.ndarray, x: float, y: float, re_pix: float, n: float, q: float,
                theta: float, flux: float) -> tuple[int, int, np.ndarray]:
    """Add one source to img (in place); returns its stamp and the stamp's lower-left corner."""
    from onecat.inject.render import render_source

    hs = int(min(250, max(25, 8 * re_pix))) + psf.shape[0] // 2
    xi, yi = int(round(x)), int(round(y))
    stamp = render_source(psf, (2 * hs + 1, 2 * hs + 1), hs + (x - xi), hs + (y - yi), re_pix, n=max(n, 0.3),
                          q=q, theta=theta) * flux
    y0, x0 = yi - hs, xi - hs
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1 = min(stamp.shape[0], img.shape[0] - y0)
    sx1 = min(stamp.shape[1], img.shape[1] - x0)
    img[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] += stamp[sy0:sy1, sx0:sx1].astype(img.dtype)
    return x0, y0, stamp


def circ_sum(img: np.ndarray, x: np.ndarray, y: np.ndarray, r_pix: float) -> np.ndarray:
    import sep

    f, _, _ = sep.sum_circle(np.ascontiguousarray(img, dtype=np.float64), x, y, r_pix, subpix=5)
    return f


def main() -> None:
    log = C.setup_logging("s2b_inject")
    d = C.OUT / "mock"
    d.mkdir(parents=True, exist_ok=True)
    nd = C.OUT / "noise"
    noise4 = fits.getdata(nd / "noise_f444w.fits").astype(np.float32)
    wht4 = fits.getdata(nd / "wht_f444w.fits").astype(np.float32)
    noise7 = fits.getdata(nd / "noise_f770w.fits").astype(np.float32)
    rms7 = fits.getdata(nd / "rms_f770w.fits").astype(np.float32)
    psf4 = fits.getdata(C.OUT / "psf" / "psf_f444w_odd.fits").astype(np.float64)
    psf7 = fits.getdata(C.OUT / "psf" / "psf_f770w_odd.fits").astype(np.float64)
    s4, s7 = psf4.sum(), psf7.sum()
    rng = np.random.default_rng([C.SEED, 3])

    # sigma_ap: empty 0.32" apertures on the F444W noise mock, scaled by the local weight
    r_ap = AP_SNR_R / C.PIX_HI
    xs, ys = rng.uniform(MARGIN, 4096 - MARGIN, 20000), rng.uniform(MARGIN, 4096 - MARGIN, 20000)
    f = circ_sum(noise4, xs, ys, r_ap)
    wloc = wht4[ys.astype(int), xs.astype(int)]
    a_ap = 1.4826 * np.median(np.abs(f * np.sqrt(wloc) - np.median(f * np.sqrt(wloc))))
    sigma_ap = lambda x, y: a_ap / np.sqrt(wht4[np.asarray(y).astype(int), np.asarray(x).astype(int)])  # noqa: E731
    depth = C.ZP - 2.5 * np.log10(5 * np.median(a_ap / np.sqrt(wht4[wht4 > 0][::97])))
    log.info("F444W empty-aperture noise (r = %.2f\"): median 5 sigma depth %.2f AB", AP_SNR_R, depth)

    t = population(rng, noise4.shape, sigma_ap)
    log.info("population: %d sources (%d stars, %d companions); m_F444W %.2f-%.2f; r_e median %.3f\" (galaxies)",
             len(t), t["star"].sum(), (t["parent_id"] > 0).sum(), t["mag_f444w"].min(), t["mag_f444w"].max(),
             np.median(t["re_arcsec"][~t["star"]]))

    model4 = np.zeros_like(noise4)
    model7_hi = np.zeros(noise4.shape, np.float32)
    self4 = np.zeros(len(t))
    self7 = np.zeros(len(t))
    r7 = AP_770_R / C.PIX_HI
    t0 = time.time()
    for k, row in enumerate(t):
        re_pix = row["re_arcsec"] / C.PIX_HI
        x0, y0, st = render_into(model4, psf4, row["x"], row["y"], re_pix, row["sersic_n"], row["q"], row["theta"],
                                 row["flux_f444w"] * s4)
        self4[k] = circ_sum(st, np.array([row["x"] - x0]), np.array([row["y"] - y0]), r_ap)[0]
        x0, y0, st = render_into(model7_hi, psf7, row["x"], row["y"], re_pix, row["sersic_n"], row["q"],
                                 row["theta"], row["flux_f770w"] * s7)
        self7[k] = circ_sum(st, np.array([row["x"] - x0]), np.array([row["y"] - y0]), r7)[0]
        if (k + 1) % 250 == 0:
            log.info("rendered %d / %d (%.0f s)", k + 1, len(t), time.time() - t0)
    model7 = model7_hi.reshape(2048, 2, 2048, 2).sum(axis=(1, 3))
    all4 = circ_sum(model4, t["x"], t["y"], r_ap)
    all7 = circ_sum(model7_hi, t["x"], t["y"], r7)
    t["ap_f444w_self"], t["ap_f444w_all"] = self4, all4
    t["ap_f770w_self"], t["ap_f770w_all"] = self7, all7
    t["contam_f444w"] = (all4 - self4) / np.maximum(self4, 1e-30)
    t["contam_f770w"] = (all7 - self7) / np.maximum(self7, 1e-30)
    # further MIRI bands (v5 on: F1500W), rendered the same way; truth contamination in an r = AP_MIRI_R aperture
    for band in [b for b in C.MIRI if b != "f770w" and (nd / f"noise_{b}.fits").exists()
                 and (C.OUT / "psf" / f"psf_{b}_odd.fits").exists()]:
        noise_b = fits.getdata(nd / f"noise_{band}.fits").astype(np.float32)
        rms_b = fits.getdata(nd / f"rms_{band}.fits").astype(np.float32)
        psf_b = fits.getdata(C.OUT / "psf" / f"psf_{band}_odd.fits").astype(np.float64)
        s_b, r_b = psf_b.sum(), AP_MIRI_R[band] / C.PIX_HI
        hi_b = np.zeros(noise4.shape, np.float32)
        self_b = np.zeros(len(t))
        for k, row in enumerate(t):
            x0, y0, st = render_into(hi_b, psf_b, row["x"], row["y"], row["re_arcsec"] / C.PIX_HI, row["sersic_n"],
                                     row["q"], row["theta"], row[f"flux_{band}"] * s_b)
            self_b[k] = circ_sum(st, np.array([row["x"] - x0]), np.array([row["y"] - y0]), r_b)[0]
        all_b = circ_sum(hi_b, t["x"], t["y"], r_b)
        t[f"ap_{band}_self"], t[f"ap_{band}_all"] = self_b, all_b
        t[f"contam_{band}"] = (all_b - self_b) / np.maximum(self_b, 1e-30)
        model_b = hi_b.reshape(2048, 2, 2048, 2).sum(axis=(1, 3))
        wlo_b = C.section_wcs_lo()
        C.write_image(d / f"model_{band}.fits", model_b, wlo_b, FILTER=band.upper())
        C.write_image(d / f"mock_{band}_sci.fits", noise_b + model_b, wlo_b, FILTER=band.upper())
        C.write_image(d / f"mock_{band}_rms.fits", rms_b, wlo_b, FILTER=band.upper())
        t.meta[f"psf_sum_{band}"], t.meta[f"ap_{band}_r_arcsec"] = s_b, AP_MIRI_R[band]
        log.info("%s rendered (%.0f s); contamination r = %.2f\" > 10%%: %d, > 50%%: %d", band, time.time() - t0,
                 AP_MIRI_R[band], (t[f"contam_{band}"] > 0.1).sum(), (t[f"contam_{band}"] > 0.5).sum())
    # nearest neighbor (any brightness) and the brightest neighbor within 1"
    from scipy.spatial import cKDTree

    xy = np.column_stack([t["x"], t["y"]])
    tree = cKDTree(xy)
    dd, ii = tree.query(xy, k=2)
    t["nn_dist_arcsec"] = dd[:, 1] * C.PIX_HI
    t["nn_flux_ratio"] = t["flux_f444w"][ii[:, 1]] / t["flux_f444w"]
    wcs = C.section_wcs_hi()
    ra, dec = wcs.pixel_to_world_values(t["x"], t["y"])
    t["ra"], t["dec"] = ra, dec
    t.meta.update({"psf_sum_f444w": s4, "psf_sum_f770w": s7, "sigma_ap_coeff": a_ap, "ap_snr_r_arcsec": AP_SNR_R,
                   "ap_770_r_arcsec": AP_770_R, "zp": C.ZP, "population": POP, "seed": C.SEED,
                   "x_y": "zero-based pixels of the 40 mas section; F770W pixel = (x - 0.5) / 2"})
    t.write(d / "truth.ecsv", overwrite=True)

    whi, wlo = C.section_wcs_hi(), C.section_wcs_lo()
    C.write_image(d / "model_f444w.fits", model4, whi, FILTER="F444W")
    C.write_image(d / "model_f770w.fits", model7, wlo, FILTER="F770W")
    C.write_image(d / "mock_f444w_sci.fits", noise4 + model4, whi, FILTER="F444W")
    C.write_image(d / "mock_f444w_wht.fits", wht4, whi, FILTER="F444W")
    C.write_image(d / "mock_f770w_sci.fits", noise7 + model7, wlo, FILTER="F770W")
    C.write_image(d / "mock_f770w_rms.fits", rms7, wlo, FILTER="F770W")
    log.info("contamination (neighbor flux / own flux in the aperture): F770W r=0.35\" > 10%%: %d sources, "
             "> 50%%: %d; F444W r=0.16\" > 10%%: %d", (t["contam_f770w"] > 0.1).sum(), (t["contam_f770w"] > 0.5).sum(),
             (t["contam_f444w"] > 0.1).sum())
    stamps(d / "inject_stamps.png", noise4 + model4, noise7 + model7, t)
    log.info("wrote %s", d)


def stamps(path, sci4, sci7, t) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = [int(np.argmin(np.abs(t["snr_in"] - s))) for s in (3, 10, 30, 100, 300)]
    pair = np.flatnonzero((t["parent_id"] > 0) & (t["snr_in"] > 30))[:3]
    pick = pick + list(pair)
    fig, ax = plt.subplots(2, len(pick), figsize=(2.2 * len(pick), 4.6), constrained_layout=True)
    for j, k in enumerate(pick):
        x, y = t["x"][k], t["y"][k]
        c4 = sci4[int(y) - 40:int(y) + 41, int(x) - 40:int(x) + 41]
        c7 = sci7[int(y / 2) - 20:int(y / 2) + 21, int(x / 2) - 20:int(x / 2) + 21]
        for i, c in enumerate((c4, c7)):
            v = np.percentile(c, 99.5)
            ax[i, j].imshow(c, origin="lower", cmap="gray_r", vmin=-0.1 * v, vmax=v)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
        kind = "star" if t["star"][k] else f"n={t['sersic_n'][k]:.1f}"
        ax[0, j].set_title(f"S/N {t['snr_in'][k]:.0f}, {kind}\nr_e {t['re_arcsec'][k]:.2f}\"", fontsize=8)
    ax[0, 0].set_ylabel("F444W (3.2\")")
    ax[1, 0].set_ylabel("F770W (3.3\")")
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
