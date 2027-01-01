"""Stage 7: F444W - F770W colors in matched apertures, against the truth (every source has m444 - m770 = 0.5).

Totals are not needed for a color. est3 applies one joint PSF and aperture correction that carries the F770W flux to
the F444W system, so the F770W flux inside a catalog aperture of diameter D at the F444W PSF is
    f770_D = est3_D / totcor_D,     totcor_D = (f_kron / f_D) / EE_H(R_kron)
(mophongo docs/outputs.md, est3), with est3_D from the stage-7a aperture pass at catalog aperture D. The color is
    m444 - m770 = -2.5 log10(f444_D / f770_D),     f444_D = f_aper<D> of stage 3b (circle on the mock F444W).
F444W loses the same fraction of an extended galaxy's light in D as F770W does at the F444W PSF, so the color needs
no galaxy profile.

Compared with:
    basic aperture  PSF-matched: F444W convolved with mophongo's F444W -> F770W kernel (the fit run's
                    _kernel.fits, unit sum), then
                    binned 2 x 2 onto the F770W 80 mas grid, and the same D on both bands at the same pixels; no
                    aperture correction, no neighbor subtraction. The stamps hold
                    different fractions of a point source (EE inside 4": 0.958 F444W, 0.869 F770W) and a unit-sum
                    kernel keeps the F444W one, so the smoothed F444W is scaled by 0.869 / 0.958
    model / Kron    flux_1_total over the catalog Kron total f_kron / EE_H(R_kron) (D-independent)

Errors: F770W from ap_err_est3 / totcor_D (or the empty-aperture noise for basic, as for the smoothed F444W); F444W from empty apertures on the
noise-only mock in units of the sigma map, times the local sigma. Pull = (f770 - 10^0.2 f444) / its error, so a
negative flux does not drop out.

Truth: the color of the light a detection holds: its matched source plus the missed sources centered in its segment
(s6, blend-aware). In v1 every source has 0.5 mag; in v2 (pairs) companions have their own colors.

Pairs (v2, INJ_POP=pairs): per detected pair member, the partner's separation and brightness difference
dm = m_partner - m_self (negative: the partner is brighter); resolved = both members detected, merged = the partner is
missed and centered in this detection's segment. Color and F770W total-flux offsets per method in bins of separation
and dm; figure fig_pairs_color.png, table pairs in color_summary.json.

usage: python s7_color.py
Writes <OUT>/compare/color_summary.json, color_<run>.ecsv and fig_color_*.png.
"""
from __future__ import annotations

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table

import common as C
from s3b_kron import APER_DS
from s6_compare import COLORS, ENV, nmad
from s7a_rephot import aper_col

RUNS = ("std_default", "deep_default")
_MATCHED: dict = {}
RE_BINS = ((0.0, 0.08), (0.08, 0.15), (0.15, 0.25), (0.25, 2.0))
SNR_BINS = ((3, 5), (5, 10), (10, 30), (30, 1e9))
D_COLORS = ("#9ecae1", "#4292c6", "#2171b5", "#08306b")     # sequential: D small -> large


def empty_sigma(noise: np.ndarray, r_pix: float, seed: int, margin: int) -> float:
    """1.4826 x MAD of the aperture sums at 20000 random positions."""
    import sep
    rng = np.random.default_rng([C.SEED, 7, seed])
    ny, nx = noise.shape
    xs, ys = rng.uniform(margin, nx - margin, 20000), rng.uniform(margin, ny - margin, 20000)
    f = sep.sum_circle(noise, xs, ys, r_pix, subpix=5)[0]
    return float(1.4826 * np.median(np.abs(f - np.median(f))))


def matched_444(sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """F444W mock and its unit-sigma noise field convolved to the F770W PSF and binned onto the 80 mas grid; the
    stamp EE ratio F770W / F444W."""
    from scipy.signal import fftconvolve
    if not _MATCHED:
        k = fits.getdata(C.OUT / "fit" / "std_default" / "mock_f770w_std_default_kernel.fits")[0].astype(np.float64)
        sci = fits.getdata(C.OUT / "mock" / "mock_f444w_sci.fits").astype(np.float64)
        unit = fits.getdata(C.OUT / "noise" / "noise_f444w.fits").astype(np.float64) / sigma
        ee = (fits.getdata(C.OUT / "psf" / "psf_f770w_odd.fits").sum()
              / fits.getdata(C.OUT / "psf" / "psf_f444w_odd.fits").sum())
        def to_lo(a: np.ndarray) -> np.ndarray:          # 2 x 2 sum, as the F770W mock was made
            ny, nx = a.shape
            return np.ascontiguousarray(a.reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3)))
        _MATCHED.update(sci=to_lo(fftconvolve(sci, k, mode="same")), unit=to_lo(fftconvolve(unit, k, mode="same")),
                        ee=float(ee))
    return _MATCHED["sci"], _MATCHED["unit"], _MATCHED["ee"]


def color_of(f444: np.ndarray, f770: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((f444 > 0) & (f770 > 0), -2.5 * np.log10(f444 / f770), np.nan)


def build(run: str, log) -> tuple[Table, dict]:
    """Per detection: truth class, then f444, f770, error and color per D and method."""
    import sep

    t = Table.read(C.OUT / "compare" / f"matched_{run}.ecsv")
    cat_name = {"std": "mock", "deep": "mock_deep"}[run.split("_")[0]]
    cat = Table.read(C.OUT / "detect" / cat_name / f"{cat_name}_cat.fits")
    row = {int(i): k for k, i in enumerate(cat["id"])}
    k = np.array([row[int(i)] for i in t["id"]])
    x, y = np.asarray(cat["x"], float)[k], np.asarray(cat["y"], float)[k]

    n444 = fits.getdata(C.OUT / "noise" / "noise_f444w.fits").astype(np.float64)
    s444 = fits.getdata(C.OUT / "noise" / "sigma_f444w.fits").astype(np.float64)
    sig_loc = s444[np.clip(np.round(y).astype(int), 0, s444.shape[0] - 1),
                   np.clip(np.round(x).astype(int), 0, s444.shape[1] - 1)]
    unit444 = np.ascontiguousarray(n444 / s444)
    n770 = fits.getdata(C.OUT / "noise" / "noise_f770w.fits").astype(np.float64)
    sci770 = fits.getdata(C.OUT / "mock" / "mock_f770w_sci.fits").astype(np.float64)
    xl, yl = (x - 0.5) / 2, (y - 0.5) / 2

    # truth: the color of the light the detection holds (matched source + missed sources in its segment)
    t["true_ratio"] = np.asarray(t["true_flux_blend770"], float) / np.asarray(t["true_flux_blend444"], float)
    t["true_color"] = 2.5 * np.log10(t["true_ratio"])
    meta: dict = {}
    for d in APER_DS:
        tag = f"D{round(100 * d):03d}"
        ft = Table.read(C.OUT / "fit" / "color" / f"{run}_{tag}" / f"mock_f770w_{run}_fit_table.fits", hdu=1)
        frow = {int(i): j for j, i in enumerate(ft["id"])}
        j = np.array([frow.get(int(i), -1) for i in t["id"]])

        def col(name: str) -> np.ndarray:
            v = np.ma.filled(np.ma.asarray(ft[name], float), np.nan)
            return np.where(j >= 0, v[np.maximum(j, 0)], np.nan)

        f444 = np.asarray(cat[aper_col(d)], float)[k]
        r_hi, r_lo = d / 2 / C.PIX_HI, d / 2 / C.PIX_LO
        e444 = empty_sigma(unit444, r_hi, 1, 60) * sig_loc
        totcor = col("totcor_cat")
        f770, e770 = col("ap_flux_est3_1") / totcor, col("ap_err_est3_1") / totcor
        t[f"f444_{tag}"], t[f"e444_{tag}"] = f444, e444
        t[f"f770_est3_{tag}"], t[f"e770_est3_{tag}"] = f770, e770
        t[f"aper770_{tag}"] = col("aper_1")

        # basic (PSF-matched): smoothed F444W and F770W in the same D on the same 80 mas pixels, no aperture correction
        msci, munit, ee_ratio = matched_444(s444)
        fm = sep.sum_circle(msci, xl, yl, r_lo, subpix=5)[0] * ee_ratio
        em = empty_sigma(munit, r_lo, 3, 55) * sig_loc * ee_ratio
        fb = sep.sum_circle(sci770, xl, yl, r_lo, subpix=5)[0]
        eb = empty_sigma(n770, r_lo, 2, 40)
        t[f"f444_basic_{tag}"], t[f"e444_basic_{tag}"] = fm, em
        t[f"f770_basic_{tag}"], t[f"e770_basic_{tag}"] = fb, np.full(len(t), eb)
        meta[tag] = {"sigma444_unit": float(np.median(e444 / sig_loc)), "sigma770": eb,
                     "totcor_med": float(np.nanmedian(totcor)), "aper770_med": float(np.nanmedian(col("aper_1")))}
        log.info("%s %s: totcor_D median %.3f; F770W measured in %.3f\" (median); F770W aperture sigma %.3f",
                 run, tag, meta[tag]["totcor_med"], meta[tag]["aper770_med"], eb)
        if d == 0.32:
            # model / Kron: F444W Kron total of the catalog convention vs the fitted F770W total
            t["f444tot_kron"] = f444 * totcor
            t["e444tot_kron"] = e444 * totcor
            t["f770_model"], t["e770_model"] = col("flux_1_total"), col("err_1_total")
    return t, meta


def methods() -> list[tuple[str, str, str, str, str]]:
    """(label, f444, e444, f770, e770) column names."""
    out = []
    for d in APER_DS:
        tag = f"D{round(100 * d):03d}"
        out.append((f"est3 {d:.2f}\"", f"f444_{tag}", f"e444_{tag}", f"f770_est3_{tag}", f"e770_est3_{tag}"))
    for d in APER_DS:
        tag = f"D{round(100 * d):03d}"
        out.append((f"basic {d:.2f}\"", f"f444_basic_{tag}", f"e444_basic_{tag}", f"f770_basic_{tag}",
                    f"e770_basic_{tag}"))
    out.append(("model / Kron", "f444tot_kron", "e444tot_kron", "f770_model", "e770_model"))
    return out


def stats(t: Table, m: tuple, sel: np.ndarray) -> dict:
    _, a, ea, b, eb = m
    f4, e4, f7, e7 = (np.asarray(t[c], float)[sel] for c in (a, ea, b, eb))
    ok = np.isfinite(f4) & np.isfinite(f7) & np.isfinite(e7) & (e7 > 0)
    tc, ratio = np.asarray(t["true_color"], float)[sel][ok], np.asarray(t["true_ratio"], float)[sel][ok]
    dc = color_of(f4[ok], f7[ok]) - tc
    pull = (f7[ok] - ratio * f4[ok]) / np.hypot(e7[ok], ratio * e4[ok])
    fin = np.isfinite(dc)
    return {"n": int(ok.sum()), "n_neg": int((~fin).sum()),
            "bias": float(np.median(dc[fin])) if fin.any() else float("nan"),
            "nmad": nmad(dc), "pull_med": float(np.median(pull)) if ok.any() else float("nan"),
            "pull_nmad": nmad(pull),
            "out3": float(np.mean(np.abs(dc[fin]) > 3 * 1.0857 * np.hypot(
                (e7[ok] / f7[ok])[fin], (e4[ok] / f4[ok])[fin]))) if fin.any() else float("nan")}


def selections(t: Table) -> dict[str, np.ndarray]:
    m = (t["truth_idx"] >= 0) & (t["true_snr770"] > 5)
    gal = ~np.asarray(t["true_star"], bool)
    re = np.asarray(t["true_re_arcsec"], float)
    out = {env: m & (t["env"] == env) for env, _, _ in ENV}
    out["stars"] = m & ~gal & (t["env"] == "isolated")
    for lo, hi in RE_BINS:
        out[f"isolated gal re {lo:g}-{hi:g}"] = m & gal & (t["env"] == "isolated") & (re >= lo) & (re < hi)
    m0 = (t["truth_idx"] >= 0) & (t["env"] == "isolated")
    for lo, hi in SNR_BINS:
        out[f"isolated snr {lo:g}-{hi:g}"] = m0 & (t["true_snr770"] >= lo) & (t["true_snr770"] < hi)
    return out


def running(x: np.ndarray, y: np.ndarray, edges: np.ndarray, nmin: int = 8):
    c, med, sc = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi) & np.isfinite(y)
        if s.sum() >= nmin:
            c.append(np.sqrt(lo * hi)), med.append(np.median(y[s])), sc.append(nmad(y[s]))
    return np.array(c), np.array(med), np.array(sc)


def fig_snr(path, t: Table) -> None:
    import matplotlib.pyplot as plt
    ms = methods()
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True, sharey=True)
    m = t["truth_idx"] >= 0
    snr = np.asarray(t["true_snr770"], float)
    edges = np.logspace(np.log10(2), np.log10(300), 12)
    titles = {"est3": "mophongo est3 / totcor", "basic": "basic aperture (PSF-matched)"}
    for r, kind in enumerate(("est3", "basic")):
        for c, d in enumerate(APER_DS):
            a = axes[r, c]
            lab, f4, _, f7, _ = next(x for x in ms if x[0] == f"{kind} {d:.2f}\"")
            dc = color_of(np.asarray(t[f4], float), np.asarray(t[f7], float)) - np.asarray(t["true_color"], float)
            for env, _, _ in ENV:
                s = m & (t["env"] == env)
                a.scatter(snr[s], np.clip(dc[s], -1.45, 1.45), s=5, alpha=0.35, color=COLORS[env], lw=0)
                cc, med, sc = running(snr[s], dc[s], edges)
                if cc.size:
                    a.plot(cc, med, "-", color=COLORS[env], lw=2, label=f"{env} (n={s.sum()})")
            a.axhline(0, color="0.3", lw=0.8)
            a.set_xscale("log")
            a.set_ylim(-1.5, 1.5)
            a.set_title(titles[kind] + f", D = {d:.2f}\"", fontsize=10)
            if r == 1:
                a.set_xlabel("true F770W S/N")
            if c == 0:
                a.set_ylabel("(m444 - m770) - 0.5  [mag]")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_size(path, t: Table) -> None:
    import matplotlib.pyplot as plt
    ms = methods()
    m = (t["truth_idx"] >= 0) & (t["true_snr770"] > 5) & (t["env"] == "isolated") & ~np.asarray(t["true_star"], bool)
    re = np.asarray(t["true_re_arcsec"], float)
    edges = np.array([0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.4, 1.0])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for a, kind, title in ((axes[0], "est3", "mophongo est3 / totcor_D"),
                           (axes[1], "basic", "basic aperture (PSF-matched)")):
        for d, colr in zip(APER_DS, D_COLORS):
            _, f4, _, f7, _ = next(x for x in ms if x[0] == f"{kind} {d:.2f}\"")
            dc = color_of(np.asarray(t[f4], float), np.asarray(t[f7], float)) - np.asarray(t["true_color"], float)
            cc, med, sc = running(re[m], dc[m], edges)
            a.plot(cc, med, "o-", color=colr, lw=2, ms=4, label=f"D = {d:.2f}\"")
            a.fill_between(cc, med - sc, med + sc, color=colr, alpha=0.10)
        a.set_title(title + " (isolated gal., S/N > 5)", fontsize=10)
    _, f4, _, f7, _ = ms[-1]
    for a in axes:
        a.axhline(0, color="0.3", lw=0.8)
        a.set_xscale("log")
        a.set_xticks([0.05, 0.1, 0.2, 0.5], ["0.05", "0.1", "0.2", "0.5"])
        a.minorticks_off()
        a.set_xlabel("true r_e [arcsec]")
    dc = color_of(np.asarray(t[f4], float), np.asarray(t[f7], float)) - np.asarray(t["true_color"], float)
    cc, med, sc = running(re[m], dc[m], edges)
    axes[2].plot(cc, med, "o-", color="#555555", lw=2, ms=4, label="flux_1_total vs Kron total")
    axes[2].fill_between(cc, med - sc, med + sc, color="#555555", alpha=0.12)
    axes[2].set_title("mophongo model total / catalog Kron total", fontsize=10)
    axes[0].set_ylabel("(m444 - m770) - 0.5  [mag]")
    axes[0].set_ylim(-0.6, 0.6)
    for a in axes:
        a.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_pull(path, t: Table) -> None:
    import matplotlib.pyplot as plt
    ms = methods()
    m = (t["truth_idx"] >= 0) & (t["true_snr770"] > 5)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    bins = np.linspace(-6, 6, 49)
    xx = np.linspace(-6, 6, 200)
    for a, d in zip(axes, APER_DS):
        lab, f4, e4, f7, e7 = next(x for x in ms if x[0] == f"est3 {d:.2f}\"")
        for env, _, _ in ENV:
            s = m & (t["env"] == env)
            ratio = np.asarray(t["true_ratio"], float)
            p = (np.asarray(t[f7], float) - ratio * np.asarray(t[f4], float)) / np.hypot(
                np.asarray(t[e7], float), ratio * np.asarray(t[e4], float))
            p = p[s][np.isfinite(p[s])]
            if p.size >= 20:                 # crowded has 7 at S/N > 5: no histogram
                a.hist(np.clip(p, -5.99, 5.99), bins, density=True, histtype="step", color=COLORS[env], lw=1.6,
                       label=f"{env}: med {np.median(p):+.2f}, NMAD {nmad(p):.2f}")
        a.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), "k:", lw=1)
        a.set_title(f"est3 color pull, D = {d:.2f}\" (S/N > 5)", fontsize=10)
        a.set_xlabel("(f770 - 10^0.2 f444) / error")
        a.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


PAIR_METHODS = ("est3 0.32\"", "est3 0.50\"", "basic 0.32\"", "basic 0.50\"", "model / Kron")
PAIR_COLORS = ("#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#555555")     # Okabe-Ito, fixed order
SEP_BINS = ((0.2, 0.4), (0.4, 0.7), (0.7, 1.0), (1.0, 1.5))
CONTAM_BINS = ((0.0, 0.1), (0.1, 0.3), (0.3, 100.0))
DM_BINS = ((-4.0, -2.0), (-2.0, -0.5), (-0.5, 0.5), (0.5, 2.0), (2.0, 4.0))
FLUX_METHODS = (("est3 total", "ap_flux_est3_1"), ("model total", "flux_1_total"))


def pair_columns(t: Table, truth: Table) -> None:
    """Partner separation, dm = m_partner - m_self and pair state (resolved, merged, partner_lost) per detection."""
    parent = np.asarray(truth["parent_id"], int)
    idx = {int(i): k for k, i in enumerate(truth["id"])}
    partner = np.full(len(truth), -1)
    for k in np.flatnonzero(parent > 0):
        j = idx[parent[k]]
        partner[k], partner[j] = j, k
    ti = np.asarray(t["truth_idx"], int)
    detected = np.zeros(len(truth), bool)
    detected[ti[ti >= 0]] = True
    n = len(t)
    sep_, dm, state = np.full(n, np.nan), np.full(n, np.nan), np.full(n, "none", dtype="U12")
    dcol = np.full(n, np.nan)
    color = np.asarray(truth["color_444_770"], float)
    for k in np.flatnonzero(ti >= 0):
        j = partner[ti[k]]
        if j < 0:
            continue
        sep_[k] = np.hypot(truth["x"][j] - truth["x"][ti[k]], truth["y"][j] - truth["y"][ti[k]]) * C.PIX_HI
        dm[k] = truth["mag_f444w"][j] - truth["mag_f444w"][ti[k]]
        dcol[k] = color[j] - color[ti[k]]
        state[k] = "resolved" if detected[j] else ("merged" if t["n_blend"][k] > 0 else "partner_lost")
    t["pair_sep"], t["pair_dm"], t["pair_state"], t["partner_dcolor"] = sep_, dm, state, dcol
    # neighbor light in the 0.32" F444W aperture over the source's own (noiseless truth, s2b)
    t["true_contam_f444w"] = np.where(ti >= 0, np.asarray(truth["contam_f444w"], float)[np.maximum(ti, 0)], np.nan)


def pair_stats(t: Table) -> dict:
    ms = {m[0]: m for m in methods()}
    base = (t["truth_idx"] >= 0) & (t["true_snr770"] > 5)
    sep_, dm = np.asarray(t["pair_sep"], float), np.asarray(t["pair_dm"], float)
    out: dict = {"n_state": {st: int((base & (t["pair_state"] == st)).sum())
                             for st in ("resolved", "merged", "partner_lost")}}
    for st in ("resolved", "merged"):
        for lo, hi in DM_BINS:
            for slo, shi in SEP_BINS + ((0.2, 1.5),):
                sel = base & (t["pair_state"] == st) & (dm >= lo) & (dm < hi) & (sep_ >= slo) & (sep_ < shi)
                key = f"{st}|dm {lo:g} {hi:g}|sep {slo:g} {shi:g}"
                out[key] = {lab: stats(t, ms[lab], sel) for lab in PAIR_METHODS}
                for lab, col in FLUX_METHODS:
                    f, tr = np.asarray(t[col], float)[sel], np.asarray(t["true_flux_blend770"], float)[sel]
                    dr = (f - tr) / tr
                    out[key][lab] = {"n": int(np.isfinite(dr).sum()),
                                     "bias": float(np.nanmedian(dr)) if np.isfinite(dr).any() else float("nan"),
                                     "nmad": nmad(dr)}
    # faint members (partner >= 0.5 mag brighter) within 1": color offset against the partner's share of the light in
    # the 0.32" F444W catalog aperture, the term est3 keeps on the F444W side and removes on the F770W side
    c444 = np.asarray(t["true_contam_f444w"], float)
    faint = base & (t["pair_state"] == "resolved") & (dm < -0.5) & (sep_ < 1.0)
    for lo, hi in CONTAM_BINS:
        sel = faint & (c444 >= lo) & (c444 < hi)
        out[f"faint<1|contam444 {lo:g} {hi:g}"] = {lab: stats(t, ms[lab], sel) for lab in PAIR_METHODS}
        out[f"faint<1|contam444 {lo:g} {hi:g}"]["predicted_f444_only"] = (
            float(np.median(-2.5 * np.log10(1 + c444[sel]))) if sel.any() else float("nan"))
    return out


def fig_pairs(path, ps: dict) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(DM_BINS), figsize=(19, 7.4), sharex=True, sharey="row")
    xc = np.array([np.mean(b) for b in SEP_BINS])
    for c, (lo, hi) in enumerate(DM_BINS):
        for r, metric in enumerate(("bias", "nmad")):
            a = axes[r, c]
            for k, (lab, colr) in enumerate(zip(PAIR_METHODS, PAIR_COLORS)):
                v = [ps[f"resolved|dm {lo:g} {hi:g}|sep {slo:g} {shi:g}"][lab] for slo, shi in SEP_BINS]
                y = np.array([x[metric] if x["n"] >= 8 else np.nan for x in v])
                n = np.array([x["n"] for x in v])
                err = (1.2533 * np.array([x["nmad"] for x in v]) / np.sqrt(np.maximum(n, 1))) if metric == "bias" else None
                a.errorbar(xc + 0.012 * (k - 2), y, yerr=err, fmt="o-", color=colr, lw=1.6, ms=4, capsize=0,
                           label=lab)
            if metric == "bias":
                a.axhline(0, color="0.3", lw=0.8)
                a.set_ylim(-0.5, 0.5)
                who = ("faint member" if hi <= -0.5 else "bright member" if lo >= 0.5 else "similar brightness")
                a.set_title(f"partner {-hi:g} to {-lo:g} mag brighter" if hi <= 0 else
                            f"partner {lo:g} to {hi:g} mag fainter" if lo >= 0 else "partner within 0.5 mag",
                            fontsize=10)
                a.text(0.03, 0.95, who, transform=a.transAxes, va="top", fontsize=9, color="0.3")
            else:
                a.set_ylim(0, 0.6)
                a.set_xlabel("separation [arcsec]")
        axes[0, 0].set_ylabel("median color offset [mag]")
        axes[1, 0].set_ylabel("color NMAD [mag]")
    axes[0, -1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Resolved pairs (both members detected), own true F770W S/N > 5: (m444 - m770) - truth", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    log = C.setup_logging("s7_color")
    import matplotlib
    matplotlib.use("Agg")

    d = C.OUT / "compare"
    summary: dict = {"apertures": list(APER_DS)}
    for run in RUNS:
        t, meta = build(run, log)
        t.write(d / f"color_{run}.ecsv", overwrite=True)
        sel = selections(t)
        summary[run] = {"meta": meta, "stats": {lab: {k: stats(t, mm, s) for k, s in sel.items()}
                                                for mm in methods() for lab in [mm[0]]}}
        for lab in ("est3 0.32\"", "basic 0.32\"", "model / Kron"):
            s = summary[run]["stats"][lab]["isolated"]
            log.info("%s %s isolated S/N>5: n %d, color bias %+.3f mag, NMAD %.3f, pull NMAD %.2f", run, lab,
                     s["n"], s["bias"], s["nmad"], s["pull_nmad"])
        truth = Table.read(C.OUT / "mock" / "truth.ecsv")
        if str(truth.meta.get("population", "")).startswith("pairs"):
            pair_columns(t, truth)
            t.write(d / f"color_{run}.ecsv", overwrite=True)
            summary[run]["pairs"] = pair_stats(t)
            log.info("%s pairs at own S/N > 5: %s", run, summary[run]["pairs"]["n_state"])
            if run == "std_default":
                fig_pairs(d / "fig_pairs_color.png", summary[run]["pairs"])
        if run == "std_default":
            fig_snr(d / "fig_color_snr.png", t)
            fig_size(d / "fig_color_size.png", t)
            fig_pull(d / "fig_color_pull.png", t)
    (d / "color_summary.json").write_text(json.dumps(summary, indent=1))
    log.info("wrote %s", d / "color_summary.json")


if __name__ == "__main__":
    main()
