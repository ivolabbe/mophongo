"""Stage 9 (v5): F444W - MIRI colors, est3 against a basic PSF-matched aperture, for F770W and F1500W, stacked over
the realizations of one version (<OUT>/ and <OUT>/rNN/).

Colors at the catalog aperture D = 0.32":
    est3   m444 - m_MIRI = -2.5 log10(f_aper032 / (ap_flux_est3_1 / totcor_cat)), from the band's std_default fit
    basic  F444W convolved with the fit's F444W -> MIRI kernel, binned 2 x 2 onto the 80 mas grid and scaled by the
           ratio of the PSF stamp sums (MIRI / F444W); then the same 0.32" circle on it and on the MIRI mock
Truth: the color of the light the detection holds (matched source + missed sources centered in its segment).
Errors: est3 from ap_err_est3_1 / totcor_cat; apertures from empty apertures on the noise mocks (F444W scaled by the
local sigma). Pull = (f_MIRI - R f444) / error, R the true flux ratio.

Classes (per band, matched detections at true band S/N > 5):
    compact   stars and galaxies with r_e < 0.1";  extended  galaxies with r_e >= 0.2"
    isolated  neighbor light in the band's truth aperture (r = 0.35" F770W, 0.65" F1500W) < 5% of the source's own
    crowded   that fraction > 30%
    Both bands use r = 0.35" (CONTAM_R): for F770W it is the truth table's contam_f770w; for F1500W (whose truth
    aperture is 0.65") it is recomputed here (contam_r035), each source's noiseless F1500W stamp binned onto the 80 mas
    grid against the noiseless 80 mas model, and cached as mock/contam_f1500w_r035.npy.
True band S/N: true total over the empty-aperture noise of a point-source total in the truth aperture.

v6, v9 (INJ_POP=mixed_dc, contam_dc; pair partners 1.5 mag apart in color): the same per sign of the partner's color offset
(partner - self > +0.75: contaminant redder; < -0.75: contaminant fainter in MIRI), fig_colors_dc.png and "dc" in the
summary.

usage: INJ_VERSION=v5 python s9_colors.py
Writes <OUT>/stack/colors_<band>.ecsv, colors_summary.json, fig_colors.png (v6: fig_colors_dc.png).
"""
from __future__ import annotations

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

import common as C
from s6_compare import match, nmad
from s7_color import color_of, empty_sigma

BANDS = ("f770w", "f1500w")
AP_R = {"f770w": 0.35, "f1500w": 0.65}       # truth S/N aperture radius per band
CONTAM_R = 0.35                                # neighbor-light aperture radius, both bands
D = 0.32
SCENARIOS = (("isolated", "compact"), ("isolated", "extended"), ("crowded", "compact"), ("crowded", "extended"))
CONTAM_EDGES = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
SNR_EDGES = np.array([3, 5, 7, 10, 15, 25, 40, 70, 150, 300, 600, 1200, 2500, 5000])   # to S/N 2500 (v8, v9)
METHOD_COLORS = {"est3": "#0072B2", "basic": "#D55E00"}


def contam_r035(out, band: str, truth: Table) -> np.ndarray:
    """Neighbor light over own light in r = CONTAM_R at the band's PSF, on the 80 mas grid, per truth source."""
    import sep
    from onecat.inject.render import render_source

    if band == "f770w":
        return np.asarray(truth["contam_f770w"], float)          # s2b: r = 0.35" on the 40 mas grid
    cache = out / "mock" / f"contam_{band}_r035.npy"
    if cache.exists():
        return np.load(cache)
    psf = fits.getdata(out / "psf" / f"psf_{band}_odd.fits").astype(np.float64)
    model = fits.getdata(out / "mock" / f"model_{band}.fits").astype(np.float64)
    r_lo = CONTAM_R / C.PIX_LO
    x, y = np.asarray(truth["x"], float), np.asarray(truth["y"], float)
    own = np.zeros(len(truth))
    for k, row in enumerate(truth):
        re_pix = row["re_arcsec"] / C.PIX_HI
        hs = int(min(250, max(25, 8 * re_pix))) + psf.shape[0] // 2      # as s2b.render_into
        xi, yi = int(round(row["x"])), int(round(row["y"]))
        st = render_source(psf, (2 * hs + 1, 2 * hs + 1), hs + (row["x"] - xi), hs + (row["y"] - yi), re_pix,
                           n=max(row["sersic_n"], 0.3), q=row["q"], theta=row["theta"]) * row[f"flux_{band}"] * psf.sum()
        x0, y0 = xi - hs, yi - hs
        px, py = x0 % 2, y0 % 2                       # align the stamp to the 2 x 2 binning of the mock
        st = np.pad(st, ((py, 0), (px, 0)))
        st = np.pad(st, ((0, st.shape[0] % 2), (0, st.shape[1] % 2)))
        lo = np.ascontiguousarray(st.reshape(st.shape[0] // 2, 2, st.shape[1] // 2, 2).sum(axis=(1, 3)))
        lx0, ly0 = (x0 - px) // 2, (y0 - py) // 2
        own[k] = sep.sum_circle(lo, np.array([(row["x"] - 0.5) / 2 - lx0]), np.array([(row["y"] - 0.5) / 2 - ly0]),
                                r_lo, subpix=5)[0][0]
    tot = sep.sum_circle(np.ascontiguousarray(model), (x - 0.5) / 2, (y - 0.5) / 2, r_lo, subpix=5)[0]
    c = (tot - own) / np.maximum(own, 1e-30)
    np.save(cache, c)
    return c


def realizations() -> list:
    """This version's realizations, plus those of the versions in INJ_STACK_EXTRA (e.g. v7 stacked into v6)."""
    import os
    outs = []
    for base in [C.OUT] + [C.OUT.parent / v for v in os.environ.get("INJ_STACK_EXTRA", "").split(",") if v]:
        outs += [base] + sorted(p for p in base.glob("r[0-9][0-9]") if (p / "logs" / "chain.done").exists())
    return outs


def one(out, band: str, log) -> Table:
    """Per matched detection of one realization: truth, class columns and both methods' colors in one band."""
    import sep
    from scipy.signal import fftconvolve

    truth = Table.read(out / "mock" / "truth.ecsv")
    cat = Table.read(out / "detect" / "mock" / "mock_cat.fits")
    run = "std_default" if band == "f770w" else f"std_default_{band}"
    fit = Table.read(out / "fit" / run / f"mock_{band}_std_default_fit_table.fits", hdu=1)
    t_of_d, _ = match(cat, truth)
    m = t_of_d >= 0

    # blend-aware truth in both bands
    seg = fits.getdata(out / "detect" / "mock" / "mock_segmap.fits")
    missed = np.ones(len(truth), bool)
    missed[t_of_d[m]] = False
    lab = seg[np.round(np.asarray(truth["y"])).astype(int), np.round(np.asarray(truth["x"])).astype(int)]
    row = {int(i): k for k, i in enumerate(cat["id"])}
    b444 = np.where(m, np.asarray(truth["flux_f444w"])[np.maximum(t_of_d, 0)], np.nan)
    bmi = np.where(m, np.asarray(truth[f"flux_{band}"])[np.maximum(t_of_d, 0)], np.nan)
    for j in np.flatnonzero(missed & (lab > 0)):
        k = row.get(int(lab[j]))
        if k is not None and m[k]:
            b444[k] += truth["flux_f444w"][j]
            bmi[k] += truth[f"flux_{band}"][j]

    # fit columns by id
    frow = {int(i): j for j, i in enumerate(fit["id"])}
    jf = np.array([frow.get(int(i), -1) for i in cat["id"]])

    def fcol(name: str) -> np.ndarray:
        v = np.ma.filled(np.ma.asarray(fit[name], float), np.nan)
        return np.where(jf >= 0, v[np.maximum(jf, 0)], np.nan)

    x, y = np.asarray(cat["x"], float), np.asarray(cat["y"], float)
    xl, yl = (x - 0.5) / 2, (y - 0.5) / 2
    r_hi, r_lo = D / 2 / C.PIX_HI, D / 2 / C.PIX_LO
    s444 = fits.getdata(out / "noise" / "sigma_f444w.fits").astype(np.float64)
    n444 = fits.getdata(out / "noise" / "noise_f444w.fits").astype(np.float64)
    sig_loc = s444[np.clip(np.round(y).astype(int), 0, 4095), np.clip(np.round(x).astype(int), 0, 4095)]
    f444 = np.asarray(cat["f_aper032"], float)
    e444 = empty_sigma(np.ascontiguousarray(n444 / s444), r_hi, 1, 60) * sig_loc

    # est3
    totcor = fcol("totcor_cat")
    f_e3, e_e3 = fcol("ap_flux_est3_1") / totcor, fcol("ap_err_est3_1") / totcor

    # basic, PSF-matched on the 80 mas grid
    k = fits.getdata(out / "fit" / run / f"mock_{band}_std_default_kernel.fits")[0].astype(np.float64)
    psf444 = fits.getdata(out / "psf" / "psf_f444w_odd.fits").astype(np.float64)
    psfmi = fits.getdata(out / "psf" / f"psf_{band}_odd.fits").astype(np.float64)
    ee = psfmi.sum() / psf444.sum()

    def to_lo(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a.reshape(2048, 2, 2048, 2).sum(axis=(1, 3)))

    sci444 = fits.getdata(out / "mock" / "mock_f444w_sci.fits").astype(np.float64)
    msci = to_lo(fftconvolve(sci444, k, mode="same"))
    munit = to_lo(fftconvolve(n444 / s444, k, mode="same"))
    fb444 = sep.sum_circle(msci, xl, yl, r_lo, subpix=5)[0] * ee
    eb444 = empty_sigma(munit, r_lo, 3, 55) * sig_loc * ee
    scimi = fits.getdata(out / "mock" / f"mock_{band}_sci.fits").astype(np.float64)
    nmi = fits.getdata(out / "noise" / f"noise_{band}.fits").astype(np.float64)
    fbmi = sep.sum_circle(scimi, xl, yl, r_lo, subpix=5)[0]
    ebmi = empty_sigma(nmi, r_lo, 2, 40)

    # true S/N in the band: point-source total over the empty-aperture noise in the truth aperture
    psf_lo = np.pad(psfmi, ((1, 0), (1, 0))).reshape(51, 2, 51, 2).sum(axis=(1, 3))
    r_t = AP_R[band] / C.PIX_LO
    ee_t = sep.sum_circle(np.ascontiguousarray(psf_lo), np.array([25.25]), np.array([25.25]), r_t, subpix=5)[0][0]
    sig_tot = empty_sigma(nmi, r_t, 4, 40) / ee_t

    # pair partner's color minus this source's, in this band (NaN for field sources)
    parent = np.asarray(truth["parent_id"], int)
    idx = {int(i): k for k, i in enumerate(truth["id"])}
    partner = np.full(len(truth), -1)
    for kk in np.flatnonzero(parent > 0):
        jj = idx[parent[kk]]
        partner[kk], partner[jj] = jj, kk
    col_b = np.asarray(truth["color_444_770" if band == "f770w" else "color_444_1500"], float)
    pdc = np.where(partner >= 0, col_b[np.maximum(partner, 0)] - col_b, np.nan)

    ti = np.maximum(t_of_d, 0)
    tab = Table({"partner_dcolor": np.where(m, pdc[ti], np.nan),"id": cat["id"], "truth_idx": t_of_d,
                 "true_star": np.where(m, np.asarray(truth["star"])[ti], False),
                 "true_re": np.where(m, np.asarray(truth["re_arcsec"], float)[ti], np.nan),
                 "true_contam": np.where(m, contam_r035(out, band, truth)[ti], np.nan),
                 "true_contam_f444w": np.where(m, np.asarray(truth["contam_f444w"], float)[ti], np.nan),
                 "true_snr": np.where(m, np.asarray(truth[f"flux_{band}"], float)[ti], np.nan) / sig_tot,
                 "true_ratio": bmi / b444,
                 "f444_est3": f444, "e444_est3": e444, "fmi_est3": f_e3, "emi_est3": e_e3,
                 "f444_basic": fb444, "e444_basic": eb444, "fmi_basic": fbmi, "emi_basic": np.full(len(cat), ebmi)})
    tab["true_color"] = 2.5 * np.log10(tab["true_ratio"])
    tab = tab[m]
    log.info("%s %s: %d matched detections; sigma_tot %.3f (10 nJy), basic F444W/MIRI aperture sigma %.3f / %.3f",
             out.name, band, len(tab), sig_tot, np.median(eb444[m]), ebmi)
    return tab


def classes(t: Table) -> dict:
    re, star, c = np.asarray(t["true_re"], float), np.asarray(t["true_star"], bool), np.asarray(t["true_contam"], float)
    ok = np.asarray(t["true_snr"], float) > 5
    size = {"compact": star | (re < 0.1), "extended": ~star & (re >= 0.2)}
    env = {"isolated": c < 0.05, "crowded": c > 0.3}
    return {f"{e} {s}": ok & env[e] & size[s] for e, s in SCENARIOS}


def offsets(t: Table, method: str) -> tuple[np.ndarray, np.ndarray]:
    f4, e4 = np.asarray(t[f"f444_{method}"], float), np.asarray(t[f"e444_{method}"], float)
    fm, em = np.asarray(t[f"fmi_{method}"], float), np.asarray(t[f"emi_{method}"], float)
    r = np.asarray(t["true_ratio"], float)
    dc = color_of(f4, fm) - np.asarray(t["true_color"], float)
    pull = (fm - r * f4) / np.hypot(em, r * e4)
    return dc, pull


def stats(dc: np.ndarray, pull: np.ndarray, sel: np.ndarray) -> dict:
    d, p = dc[sel], pull[sel]
    fin = np.isfinite(d)
    return {"n": int(sel.sum()), "n_neg": int((~fin).sum()),
            "bias": float(np.median(d[fin])) if fin.any() else float("nan"), "nmad": nmad(d),
            "pull_nmad": nmad(p[np.isfinite(p)])}


def binned(x: np.ndarray, y: np.ndarray, edges: np.ndarray, nmin: int = 20):
    c, med, sc, err = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi) & np.isfinite(y)
        if s.sum() >= nmin:
            c.append(np.median(x[s])), med.append(np.median(y[s])), sc.append(nmad(y[s]))
            err.append(1.2533 * sc[-1] / np.sqrt(s.sum()))
    return np.array(c), np.array(med), np.array(sc), np.array(err)


def figure(path, tabs: dict) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for r, band in enumerate(BANDS):
        t = tabs[band]
        snr, c = np.asarray(t["true_snr"], float), np.asarray(t["true_contam"], float)
        for meth, colr in METHOD_COLORS.items():
            dc, _ = offsets(t, meth)
            sel = snr > 5
            x, med, sc, err = binned(c[sel], dc[sel], CONTAM_EDGES)
            a = axes[r, 0]
            a.errorbar(x, med, yerr=err, fmt="o-", color=colr, lw=1.8, ms=4, label=f"{meth}: median")
            a.plot(x, sc, "--", color=colr, lw=1.4, label=f"{meth}: NMAD")
            for env, ls, cut in (("isolated", "-", c < 0.05), ("crowded", "--", c > 0.3)):
                x, med, sc, err = binned(snr[cut], dc[cut], SNR_EDGES)
                axes[r, 1].plot(x, sc, ls, color=colr, lw=1.8, marker="o", ms=3, label=f"{meth}, {env}")
        a = axes[r, 0]
        a.axhline(0, color="0.3", lw=0.8)
        a.set_xlim(0, 2.5)
        a.set_ylim(-0.6, 0.6)
        a.set_xlabel(f"neighbor light / own light in r = {CONTAM_R}\" at the {band.upper()} PSF (truth)")
        a.set_ylabel(f"(m444 - m{band[1:-1]}) - truth [mag]")
        a.set_title(f"{band.upper()}: color offset and scatter vs contamination (S/N > 5)", fontsize=10)
        a.legend(fontsize=8, loc="lower left")
        b = axes[r, 1]
        b.set_xscale("log")
        b.set_xlim(3, 5000)
        b.set_xticks([3, 10, 30, 100, 300, 1000, 2500], ["3", "10", "30", "100", "300", "1000", "2500"])
        b.minorticks_off()
        b.set_ylim(0, 0.5)
        b.set_xlabel(f"true {band.upper()} S/N")
        b.set_ylabel("color NMAD [mag]")
        b.set_title(f"{band.upper()}: color scatter vs S/N", fontsize=10)
        b.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


DC_SIGNS = (("contaminant redder", 0.75, 9.0), ("contaminant fainter in MIRI", -9.0, -0.75))


def figure_dc(path, tabs: dict) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharey=True)
    for r, band in enumerate(BANDS):
        t = tabs[band]
        snr, c = np.asarray(t["true_snr"], float), np.asarray(t["true_contam"], float)
        pdc = np.asarray(t["partner_dcolor"], float)
        for col, (name, lo, hi) in enumerate(DC_SIGNS):
            a = axes[r, col]
            sel = (snr > 5) & (pdc > lo) & (pdc < hi)
            for meth, colr in METHOD_COLORS.items():
                dc, _ = offsets(t, meth)
                x, med, sc, err = binned(c[sel], dc[sel], CONTAM_EDGES)
                a.errorbar(x, med, yerr=err, fmt="o-", color=colr, lw=1.8, ms=4, label=f"{meth}: median")
                a.plot(x, sc, "--", color=colr, lw=1.4, label=f"{meth}: NMAD")
            a.axhline(0, color="0.3", lw=0.8)
            a.set_xlim(0, 2.5)
            a.set_ylim(-0.9, 0.7)
            a.set_title(f"{band.upper()}, pair members, {name} (n = {sel.sum()})", fontsize=10)
            a.set_xlabel(f"neighbor light / own light in r = {CONTAM_R}\" at the {band.upper()} PSF (truth)")
            if col == 0:
                a.set_ylabel(f"(m444 - m{band[1:-1]}) - truth [mag]")
            a.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    log = C.setup_logging("s9_colors")
    import matplotlib
    matplotlib.use("Agg")
    d = C.OUT / "stack"
    d.mkdir(parents=True, exist_ok=True)
    summary: dict = {"realizations": [p.name for p in realizations()], "D_arcsec": D}
    tabs = {}
    for band in BANDS:
        parts = []
        for k, out in enumerate(realizations()):
            tb = one(out, band, log)
            tb["realization"] = k
            parts.append(tb)
        t = vstack(parts, metadata_conflicts="silent")
        t.write(d / f"colors_{band}.ecsv", overwrite=True)
        tabs[band] = t
        cl = classes(t)
        summary[band] = {}
        for meth in METHOD_COLORS:
            dc, pull = offsets(t, meth)
            summary[band][meth] = {name: stats(dc, pull, sel) for name, sel in cl.items()}
            snr, c = np.asarray(t["true_snr"], float), np.asarray(t["true_contam"], float)
            summary[band][meth]["contam"] = {f"{lo:g}-{hi:g}": stats(dc, pull, (snr > 5) & (c >= lo) & (c < hi))
                                             for lo, hi in zip(CONTAM_EDGES[:-1], CONTAM_EDGES[1:])}
            summary[band][meth]["snr_isolated"] = {f"{lo:g}-{hi:g}": stats(dc, pull, (c < 0.05) & (snr >= lo) & (snr < hi))
                                                   for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:])}
            for name in cl:
                s = summary[band][meth][name]
                log.info("%s %-5s %-18s n %4d  bias %+.3f  NMAD %.3f  pull NMAD %.2f", band, meth, name, s["n"],
                         s["bias"], s["nmad"], s["pull_nmad"])
    pop = Table.read(C.OUT / "mock" / "truth.ecsv").meta.get("population")
    if pop in ("mixed_dc", "pairs_contam", "contam_dc"):
        for band in BANDS:
            t = tabs[band]
            snr, c = np.asarray(t["true_snr"], float), np.asarray(t["true_contam"], float)
            pdc = np.asarray(t["partner_dcolor"], float)
            summary[band]["dc"] = {}
            for name, lo, hi in DC_SIGNS:
                sg = (snr > 5) & (pdc > lo) & (pdc < hi)
                summary[band]["dc"][name] = {}
                for meth in METHOD_COLORS:
                    dc, pull = offsets(t, meth)
                    e = {"crowded": stats(dc, pull, sg & (c > 0.3)), "isolated": stats(dc, pull, sg & (c < 0.05))}
                    e["contam"] = {f"{a:g}-{b:g}": stats(dc, pull, sg & (c >= a) & (c < b))
                                   for a, b in zip(CONTAM_EDGES[:-1], CONTAM_EDGES[1:])}
                    summary[band]["dc"][name][meth] = e
                    log.info("%s %s %-5s crowded n %4d bias %+.3f NMAD %.3f pull NMAD %.2f", band, name, meth,
                             e["crowded"]["n"], e["crowded"]["bias"], e["crowded"]["nmad"], e["crowded"]["pull_nmad"])
        figure_dc(d / "fig_colors_dc.png", tabs)
    (d / "colors_summary.json").write_text(json.dumps(summary, indent=1))
    figure(d / "fig_colors.png", tabs)
    log.info("wrote %s", d)


if __name__ == "__main__":
    main()
