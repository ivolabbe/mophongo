"""Stage 2a: mock noise images with the statistics of the real data, learned with onecat.

F444W (40 mas, 4096^2): the real MINERVA-UDS n3.0 section (common.REGION). onecat.layout rasterizes the exposure
layout of the section from the F444W exposure table; learn_band_params measures per exposure region, on the blank sky
of the data, the noise factor over the layout's rms, the extra correlation at the PSF scale on top of drizzle's, the
sky offset and the bad-pixel fraction; layout_band_model + survey_mock (no sources) draw a noise image from them.

F770W (80 mas, 2048^2): the most fully covered 2048^2 box of the MINERVA-UDS m3.1 F770W mosaic (rms map). onecat's
learn_band_noise (one region) measures the noise factor over the rms map, kappa -> a Gaussian correlation and the sky;
the mock has a constant rms map (the box's median) and noise = factor x rms, correlated.

Background excursions: the blank sky averaged in blocks of B px (B = 8, 16, 32, 64), as S/N per pixel. Sources only
push block means up, so the width comes from the lower half (median - 15.87th percentile; the same statistic on the
negated image's upper half). Where the data's block width exceeds the mock's, a Gaussian random field at that scale
with the excess variance is added to the mock (per band, the scale with the largest excess); the same check is
repeated on the final mock.

F1500W (v5 on, `python s2a_noise.py f1500w`): the same on the m3.1 F1500W mosaic, kernel 6 px (0.48").

Writes <OUT>/noise/: noise_f444w.fits, wht_f444w.fits, noise_f770w.fits, rms_f770w.fits, the learned parameters,
noise_stats.json and noise_check.png.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

import common as C

BLOCKS = (8, 16, 32, 64)


def lower_half_sigma(v: np.ndarray) -> float:
    """median - 15.87th percentile."""
    return float(np.median(v) - np.percentile(v, 15.865))


def block_widths(z: np.ndarray, blank: np.ndarray, blocks=BLOCKS, min_frac: float = 0.7) -> dict[int, float]:
    """Lower-half width of block means of z over blank pixels, for blocks with >= min_frac blank pixels."""
    out = {}
    for b in blocks:
        ny, nx = (z.shape[0] // b) * b, (z.shape[1] // b) * b
        zz = np.where(blank, z, 0.0)[:ny, :nx].reshape(ny // b, b, nx // b, b)
        nn = blank[:ny, :nx].reshape(ny // b, b, nx // b, b).sum(axis=(1, 3))
        ok = nn >= min_frac * b * b
        means = zz.sum(axis=(1, 3))[ok] / nn[ok]
        out[b] = lower_half_sigma(means) if ok.sum() > 50 else float("nan")
    return out


def acf_profile(z: np.ndarray, blank: np.ndarray, maxlag: int = 6) -> np.ndarray:
    """Autocorrelation of z on blank pixels at lags 0..maxlag along x and y (mean of the two)."""
    v = np.where(blank, z - np.median(z[blank]), 0.0)
    m = blank.astype(float)
    out = []
    for d in range(maxlag + 1):
        num = (v[:, d:] * v[:, :v.shape[1] - d]).sum() + (v[d:, :] * v[:v.shape[0] - d, :]).sum()
        den = (m[:, d:] * m[:, :m.shape[1] - d]).sum() + (m[d:, :] * m[:m.shape[0] - d, :]).sum()
        out.append(num / den)
    out = np.array(out)
    return out / out[0]


def grf(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance Gaussian random field smoothed by a Gaussian of sigma px."""
    from scipy import ndimage

    f = ndimage.gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
    return (f / f.std()).astype(np.float32)


def add_excursions(name: str, noise: np.ndarray, sigma_pix: np.ndarray, blank_mock: np.ndarray,
                   real_w: dict[int, float], log, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Add a Gaussian random field where the data's block widths exceed the mock's: the block size with the largest
    excess variance sets the smoothing (sigma = B / 2), the amplitude is scaled until the mock matches there."""
    z = np.where(sigma_pix > 0, noise / np.where(sigma_pix > 0, sigma_pix, 1), 0)
    mock_w = block_widths(z, blank_mock)
    excess = {b: real_w[b] ** 2 - mock_w[b] ** 2 for b in BLOCKS}
    rel = {b: excess[b] / mock_w[b] ** 2 for b in BLOCKS}
    log.info("%s block widths (S/N per pixel, lower half) real / mock: %s", name,
             ", ".join(f"{b}px {real_w[b]:.4f}/{mock_w[b]:.4f}" for b in BLOCKS))
    best = max(BLOCKS, key=lambda b: excess[b])
    info = {"mock_before": mock_w, "excess_var": excess, "rel_excess": rel, "added": None}
    if rel[best] < 0.1:
        log.info("%s: no block scale with > 10%% excess variance in the data (largest %.1f%% at %d px): no field added",
                 name, 100 * rel[best], best)
        return noise, info
    field = grf(noise.shape, best / 2, rng)
    fw = block_widths(field, blank_mock)[best]
    amp = np.sqrt(excess[best]) / fw                       # in units of the pixel S/N
    out = noise + (amp * field * sigma_pix).astype(np.float32)
    info["added"] = {"block": best, "sigma_px": best / 2, "amp_snr_per_pix": float(amp)}
    log.info("%s: data exceed the mock by %.1f%% in variance at %d px blocks: added a field of sigma %g px, "
             "amplitude %.4f x the pixel noise", name, 100 * rel[best], best, best / 2, amp)
    return out, info


def miri_noise(band: str, d, rng: np.random.Generator, log, stats: dict) -> tuple:
    """Learn one MIRI band's noise on the most fully covered 2048^2 box of its m3.1 mosaic and write the mock."""
    from onecat.noise import blank_sky, footprint_inner, matched_snr
    from onecat.noisemock import learn_band_noise
    from onecat.significance import gaussian_kernel

    with fits.open(C.MIRI[band]["rms"], memmap=True) as h:
        rms_all = h[0].data
        b = 32
        ny, nx = (rms_all.shape[0] // b) * b, (rms_all.shape[1] // b) * b
        cov = np.isfinite(rms_all[:ny:b, :nx:b]) & (rms_all[:ny:b, :nx:b] > 0)
        n = 2048 // b
        cs = np.pad(np.cumsum(np.cumsum(cov, 0), 1), ((1, 0), (1, 0)))
        box = cs[n:, n:] - cs[:-n, n:] - cs[n:, :-n] + cs[:-n, :-n]
        j, i = np.unravel_index(np.argmax(box), box.shape)
        y0, x0 = j * b, i * b
        rms = np.array(rms_all[y0:y0 + 2048, x0:x0 + 2048], np.float32)
        hdr = h[0].header
    with fits.open(C.MIRI[band]["sci"], memmap=True) as h:
        sci7 = np.array(h[0].data[y0:y0 + 2048, x0:x0 + 2048], np.float32)
    good = np.isfinite(rms) & (rms > 0) & np.isfinite(sci7)
    log.info(band.upper() + ": noise learned on the m3.1 box x0 %d, y0 %d (2048^2 at 80 mas), %.1f%% covered", x0, y0,
             100 * good.mean())
    sci7 = np.where(good, sci7, 0).astype(np.float32)
    wht7 = np.where(good, 1 / np.where(good, rms, 1) ** 2, 0).astype(np.float32)
    k3 = gaussian_kernel(C.MIRI[band]["kernel_px"])    # ~ the band's PSF FWHM (80 mas pixels)
    m7 = learn_band_noise(band, sci7, wht7, np.where(good, 0, -1), k3)
    rms_med = float(np.median(rms[good]))
    log.info(band.upper() + ": noise factor over the rms map %.3f, kappa %.3f -> Gaussian correlation sigma %.3f px; sky %.4g; "
             "median rms %.4g (10 nJy)", m7.pixel_factors[0], m7.kappa, m7.corr_sigma, m7.sky[0], rms_med)
    from scipy import ndimage
    shape7 = (C.REGION[3] // 2, C.REGION[2] // 2)
    z = rng.normal(size=shape7).astype(np.float32)
    if m7.corr_sigma > 0:
        z = ndimage.gaussian_filter(z, m7.corr_sigma)
        z /= z.std()
    sig7 = np.full(shape7, m7.pixel_factors[0] * rms_med, np.float32)
    noise7 = (z * sig7).astype(np.float32)
    blank_d7 = blank_sky(matched_snr(sci7, wht7, k3), footprint_inner(good, 20)).mask
    wm = np.full(shape7, 1 / rms_med**2, np.float32)
    blank_m7 = blank_sky(matched_snr(noise7, wm, k3), footprint_inner(wm > 0, 20)).mask
    z_d7 = np.where(good, sci7 / (m7.pixel_factors[0] * np.where(good, rms, 1)), 0)
    real7 = block_widths(z_d7, blank_d7)
    noise7, info7 = add_excursions(band.upper(), noise7, sig7, blank_m7, real7, log, rng)
    z_m7 = noise7 / sig7
    stats[band] = {"box": [int(x0), int(y0), 2048, 2048], "real_block": real7,
                      "mock_block_final": block_widths(z_m7, blank_m7), **info7,
                      "factor": float(m7.pixel_factors[0]), "kappa": m7.kappa, "corr_sigma": m7.corr_sigma,
                      "rms_median": rms_med, "sky": float(m7.sky[0]),
                      "real_pix_sigma": lower_half_sigma(z_d7[blank_d7]),
                      "mock_pix_sigma": lower_half_sigma(z_m7[blank_m7]),
                      "real_acf": acf_profile(z_d7, blank_d7).tolist(), "mock_acf": acf_profile(z_m7, blank_m7).tolist(),
                      "real_matched_sigma": lower_half_sigma(matched_snr(sci7, wht7, k3)[blank_d7] / m7.pixel_factors[0]),
                      "mock_matched_sigma": lower_half_sigma(matched_snr(noise7, wm, k3)[blank_m7] / m7.pixel_factors[0])}
    wlo = C.section_wcs_lo()
    C.write_image(d / f"noise_{band}.fits", noise7, wlo, FILTER=band.upper())
    C.write_image(d / f"rms_{band}.fits", np.full(shape7, rms_med, np.float32), wlo, FILTER=band.upper(),
                  COMMENT="rms map convention of MINERVA m3.1; true pixel noise = NOISEFAC x rms")
    with fits.open(d / f"rms_{band}.fits", mode="update") as h:
        h[0].header["NOISEFAC"] = (float(m7.pixel_factors[0]), "true pixel noise over the rms map (learned)")
    return (z_d7[blank_d7][::3], z_m7[blank_m7][::3]), (sci7[800:1056, 800:1056], noise7[800:1056, 800:1056])


def main() -> None:
    log = C.setup_logging("s2a_noise")
    from onecat import layout as lo
    from onecat.noise import blank_sky, footprint_inner, matched_snr
    from onecat.noisemock import learn_band_noise, survey_mock
    from onecat.significance import gaussian_kernel

    d = C.OUT / "noise"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([C.SEED, 2])
    stats: dict = {}
    if sys.argv[1:]:                    # MIRI bands only (v5: f1500w), F444W and F770W kept as they are
        for band in sys.argv[1:]:
            rng_b = np.random.default_rng([C.SEED, 2, int(band[1:-1])])
            st: dict = {}
            miri_noise(band, d, rng_b, log, st)
            (d / f"noise_stats_{band}.json").write_text(json.dumps(st, indent=1, default=float))
        return

    # ---------------- F444W ----------------
    sci = np.load(C.SECTION_CACHE / "f444w_sci.npy").astype(np.float32)
    wht = np.load(C.SECTION_CACHE / "f444w_wht.npy").astype(np.float32)
    whi = C.section_wcs_hi()
    k4 = gaussian_kernel(4.0)
    lay = lo.exposure_layout(lo.field_dir(C.FIELD) / "wcs" / "f444w_wcs.csv.gz", whi, sci.shape, "f444w",
                             work=d / "layout")
    params = lo.learn_band_params(sci, wht, lay, k4, 4.0, source=f"MINERVA-UDS n3.0 F444W section {C.REGION}")
    params.write(d / "f444w_params.ecsv")
    model = lo.layout_band_model(lay, params, k4, seed=C.SEED)
    mock = survey_mock([model], k4, source_density=0.0, seed=C.SEED)
    noise4, wht4 = mock.scis["f444w"], mock.whts["f444w"]
    reg = np.clip(model.regions, 0, len(model.pixel_factors) - 1)
    sig4 = np.where(wht4 > 0, model.pixel_factors[reg] / np.sqrt(np.where(wht4 > 0, wht4, 1)), 0).astype(np.float32)
    # the data: noise factor per layout region as learned
    reg_d = np.clip(lay.regions, 0, len(params.table) - 1)
    sig_d = np.where(wht > 0, np.asarray(params.table["factor"])[reg_d] / np.sqrt(np.where(wht > 0, wht, 1)), 0)
    blank_d = blank_sky(matched_snr(sci, wht, k4), footprint_inner(wht > 0, 20)).mask
    blank_m = blank_sky(matched_snr(noise4, wht4, k4), footprint_inner(wht4 > 0, 20)).mask
    z_d = np.where(sig_d > 0, sci / np.where(sig_d > 0, sig_d, 1), 0)
    real4 = block_widths(z_d, blank_d)
    noise4, info4 = add_excursions("F444W", noise4, sig4, blank_m, real4, log, rng)
    z_m = np.where(sig4 > 0, noise4 / np.where(sig4 > 0, sig4, 1), 0)
    stats["f444w"] = {"real_block": real4, "mock_block_final": block_widths(z_m, blank_m), **info4,
                      "real_pix_sigma": lower_half_sigma(z_d[blank_d]), "mock_pix_sigma": lower_half_sigma(z_m[blank_m]),
                      "real_acf": acf_profile(z_d, blank_d).tolist(), "mock_acf": acf_profile(z_m, blank_m).tolist(),
                      "real_matched_sigma": lower_half_sigma(matched_snr(sci, wht, k4)[blank_d]),
                      "mock_matched_sigma": lower_half_sigma(matched_snr(noise4, wht4, k4)[blank_m]),
                      "kappa": params.meta.get("kappa_drizzle"), "bad_fraction": params.bad_fraction,
                      "n_regions": len(params.table), "blank_frac_real": float(blank_d.mean()),
                      "blank_frac_mock": float(blank_m.mean())}
    C.write_image(d / "noise_f444w.fits", noise4, whi, FILTER="F444W")
    C.write_image(d / "wht_f444w.fits", wht4, whi, FILTER="F444W")
    C.write_image(d / "sigma_f444w.fits", sig4, whi, FILTER="F444W")
    hist4 = (z_d[blank_d][::7], z_m[blank_m][::7])
    cut4 = (sci[1800:2312, 1800:2312], noise4[1800:2312, 1800:2312])

    hist7, cut7 = miri_noise("f770w", d, rng, log, stats)
    (d / "noise_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    plot(d / "noise_check.png", stats, hist4, hist7, cut4, cut7)
    log.info("wrote %s", d)


def plot(path, stats, hist4, hist7, cut4, cut7) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 4, figsize=(17, 8.2), constrained_layout=True)
    for row, (band, hist, cut) in enumerate((("f444w", hist4, cut4), ("f770w", hist7, cut7))):
        s = stats[band]
        a = ax[row, 0]
        bins = np.linspace(-6, 6, 121)
        a.hist(hist[0], bins, histtype="step", density=True, color="k", label=f"data ({s['real_pix_sigma']:.3f})")
        a.hist(hist[1], bins, histtype="step", density=True, color="C1", label=f"mock ({s['mock_pix_sigma']:.3f})")
        a.set_yscale("log")
        a.set_xlabel("pixel S/N (blank sky)")
        a.set_title(f"{band.upper()} pixel S/N, lower-half width")
        a.legend(fontsize=8)
        a = ax[row, 1]
        lag = np.arange(len(s["real_acf"]))
        a.plot(lag, s["real_acf"], "ko-", label="data")
        a.plot(lag, s["mock_acf"], "s--", color="C1", label="mock")
        a.set_xlabel("lag (px)")
        a.set_title(f"{band.upper()} noise autocorrelation")
        a.legend(fontsize=8)
        a = ax[row, 2]
        bl = list(BLOCKS)
        a.plot(bl, [s["real_block"][b] for b in bl], "ko-", label="data")
        a.plot(bl, [s["mock_before"][b] for b in bl], "s:", color="C1", alpha=0.6, label="mock, noise only")
        a.plot(bl, [s["mock_block_final"][b] for b in bl], "s-", color="C1", label="mock, final")
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("block size (px)")
        a.set_title(f"{band.upper()} block-mean width (lower half)")
        a.legend(fontsize=8)
        a = ax[row, 3]
        both = np.hstack([cut[0], np.full((cut[0].shape[0], 4), np.nan), cut[1]])
        v = 3 * np.nanstd(cut[1])
        a.imshow(both, origin="lower", cmap="gray_r", vmin=-v, vmax=2 * v)
        a.set_title(f"{band.upper()}: data (left) | mock noise (right)")
        a.set_xticks([])
        a.set_yticks([])
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
