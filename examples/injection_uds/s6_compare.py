"""Stage 6: compare detections and F770W photometry with the truth, and the methods and fit variants with each other.

Matching: every detection takes the nearest injected source within 0.12" (3 px); a source claimed by two detections
keeps the nearer one. Unmatched detections are spurious (noise peaks or blend fragments); unmatched sources are missed.

F770W methods (total fluxes):
    mophongo model     flux_1_total: the fitted template amplitude over the PSF stamp's encircled energy
    mophongo est3      ap_flux_est3_1, the release column: ap_model x cor x totcor_cat + ap_res, totcor_cat from the
                       F444W Kron columns of stage 3b
    mophongo aperture  ap_flux_corr_1: 50%-EE aperture on (data - neighbor models), to total with the source's own
                       model (the release est3 column is this with the catalog's Kron correction instead)
    basic aperture     0.7" diameter on the data, point-source aperture correction, no neighbor subtraction (s5)

Truth of a detection: the flux of its matched source plus that of every missed source centered in its segment (an
unresolved blend is one detection, so its photometry is judged against the light it holds); the matched-only truth
is kept as true_flux_f770w.

Environment, from the truth (neighbor light in the 0.35" F770W aperture over the source's own, noiseless):
    isolated < 5%, neighbor 5-50%, crowded > 50%.
True F770W S/N: true total over the noise of the basic aperture's total (point source, 0.7").

Writes <OUT>/compare/: matched_<run>.ecsv, summary.json, and the figures fig_*.png.
"""
from __future__ import annotations

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table, join

import common as C

MATCH_R = 3.0                       # px (0.12")
ENV = (("isolated", 0.0, 0.05), ("neighbor", 0.05, 0.5), ("crowded", 0.5, np.inf))
SNR_BINS = ((0, 3), (3, 10), (10, 30), (30, 1e9))
METHODS = (("mophongo model", "flux_1_total", "err_1_total"),
           ("mophongo est3", "ap_flux_est3_1", "ap_err_est3_1"),
           ("mophongo aperture", "ap_flux_corr_1", "ap_err_corr_1"),
           ("basic aperture", "ap_flux_total", "ap_err_total"))
TRUTH = "true_flux_blend770"        # matched source + the missed sources centered in its segment
COLORS = {"isolated": "#2a7ab9", "neighbor": "#e69f00", "crowded": "#c0392b"}
VARIANT_ORDER = ("cut0", "default", "cut5", "snrlo0", "snrlo15")


def nmad(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def match(det: Table, truth: Table) -> tuple[np.ndarray, np.ndarray]:
    """truth index for every detection (-1: none), and detection index for every truth source (-1: missed)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([truth["x"], truth["y"]]))
    d, i = tree.query(np.column_stack([det["x"], det["y"]]), distance_upper_bound=MATCH_R)
    t_of_d = np.where(np.isfinite(d), i, -1)
    d_of_t = np.full(len(truth), -1)
    best = np.full(len(truth), np.inf)
    for k, (j, dist) in enumerate(zip(t_of_d, d)):
        if j >= 0 and dist < best[j]:
            if d_of_t[j] >= 0:
                t_of_d[d_of_t[j]] = -1
            d_of_t[j], best[j] = k, dist
        elif j >= 0:
            t_of_d[k] = -1
    return t_of_d, d_of_t


def env_class(contam: np.ndarray) -> np.ndarray:
    out = np.empty(len(contam), dtype="U8")
    for name, lo, hi in ENV:
        out[(contam >= lo) & (contam < hi)] = name
    return out


def build(run: str, truth: Table, sig_tot: float) -> Table:
    cat = "mock_deep" if run.startswith("deep") else "mock"
    det = Table.read(C.OUT / "detect" / cat / f"{cat}_cat.fits")
    fit = Table.read(C.OUT / "fit" / run / f"mock_f770w_{run}_fit_table.fits", hdu=1)
    ap = Table.read(C.OUT / "aper" / f"aper_{cat}.ecsv")
    keep = ["id", "flux_1_total", "err_1_total", "ap_flux_corr_1", "ap_err_corr_1", "ap_flux_est3_1",
            "ap_err_est3_1", "flux_1", "err_1", "totcor_cat"]
    if "snr_tmpl" in fit.colnames:
        keep.append("snr_tmpl")
    t = join(det["id", "x", "y", "det_snr", "f_f444w", "e_f444w"], fit[keep], keys="id", join_type="left")
    t = join(t, ap["id", "ap_flux_total", "ap_err_total"], keys="id", join_type="left")
    t.sort("id")
    t_of_d, _ = match(t, truth)
    t["truth_idx"] = t_of_d
    m = t_of_d >= 0
    cols = ["id", "flux_f770w", "flux_f444w", "snr_in", "contam_f770w", "star", "re_arcsec", "nn_dist_arcsec",
            "parent_id"]
    if "color_444_770" in truth.colnames:           # v2 on: one color per source
        cols.append("color_444_770")
    for col in cols:
        v = np.full(len(t), np.nan) if col != "star" else np.zeros(len(t), bool)
        v[m] = np.asarray(truth[col])[t_of_d[m]]
        t[f"true_{col}"] = v
    # blend-aware truth: missed sources add their flux to the detection whose segment holds their center
    seg = fits.getdata(C.OUT / "detect" / cat / f"{cat}_segmap.fits")
    missed = np.ones(len(truth), bool)
    missed[t_of_d[m]] = False
    lab = seg[np.round(np.asarray(truth["y"])).astype(int), np.round(np.asarray(truth["x"])).astype(int)]
    row_of_id = {int(i): k for k, i in enumerate(t["id"])}
    blend = np.where(m, np.asarray(t["true_flux_f770w"]), np.nan)
    blend444 = np.where(m, np.asarray(t["true_flux_f444w"]), np.nan)
    nb = np.zeros(len(t), int)
    for j in np.flatnonzero(missed & (lab > 0)):
        k = row_of_id.get(int(lab[j]))
        if k is not None and m[k]:
            blend[k] += truth["flux_f770w"][j]
            blend444[k] += truth["flux_f444w"][j]
            nb[k] += 1
    t["true_flux_blend770"], t["true_flux_blend444"], t["n_blend"] = blend, blend444, nb
    t["true_snr770"] = t["true_flux_f770w"] / sig_tot
    t["env"] = np.where(m, env_class(np.nan_to_num(t["true_contam_f770w"], nan=0.0)), "none")
    for col in [c for c in t.colnames if hasattr(t[c], "mask")]:
        t[col] = t[col].filled(np.nan) if t[col].dtype.kind == "f" else t[col].filled(0)
    return t


def stats(t: Table, flux: str, err: str, sel: np.ndarray, truth: str = TRUTH) -> dict:
    f, e, tr = np.asarray(t[flux], float)[sel], np.asarray(t[err], float)[sel], np.asarray(t[truth])[sel]
    ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
    dr = (f[ok] - tr[ok]) / tr[ok]
    pull = (f[ok] - tr[ok]) / e[ok]
    return {"n": int(ok.sum()), "n_nan": int((~ok).sum()), "bias": float(np.median(dr)) if ok.any() else float("nan"),
            "scatter": nmad(dr), "pull_med": float(np.median(pull)) if ok.any() else float("nan"),
            "pull_nmad": nmad(pull), "pull_std_clip": float(np.std(np.clip(pull, -5, 5))) if ok.any() else float("nan"),
            "out5": float(np.mean(np.abs(pull) > 5)) if ok.any() else float("nan")}


def main() -> None:
    log = C.setup_logging("s6_compare")
    import matplotlib
    matplotlib.use("Agg")

    d = C.OUT / "compare"
    d.mkdir(parents=True, exist_ok=True)
    truth = Table.read(C.OUT / "mock" / "truth.ecsv")
    apm = Table.read(C.OUT / "aper" / "aper_mock.ecsv").meta
    sig_tot = apm["empty_sigma"] * apm["apcorr"]
    runs = sorted(p.name for p in (C.OUT / "fit").iterdir() if p.is_dir() and p.name not in ("bak", "color"))
    tabs = {r: build(r, truth, sig_tot) for r in runs}
    for r, t in tabs.items():
        t.write(d / f"matched_{r}.ecsv", overwrite=True)
    summary: dict = {"runs": runs, "sigma_total_770": sig_tot}

    # ---- detection: completeness and the negated-noise check
    summary["detection"] = detection_summary(truth, log)
    fig_detection(d / "fig_detection.png", truth, summary["detection"])

    # ---- photometry of the standard run, per method, environment and S/N
    t = tabs["std_default"]
    m = t["truth_idx"] >= 0
    phot = {}
    for name, fcol, ecol in METHODS:
        phot[name] = {}
        for env, _, _ in ENV:
            for lo, hi in SNR_BINS:
                sel = m & (t["env"] == env) & (t["true_snr770"] >= lo) & (t["true_snr770"] < hi)
                phot[name][f"{env}|{lo}-{hi:g}"] = stats(t, fcol, ecol, sel)
            phot[name][f"{env}|all"] = stats(t, fcol, ecol, m & (t["env"] == env))
            phot[name][f"{env}|snr>5"] = stats(t, fcol, ecol, m & (t["env"] == env) & (t["true_snr770"] > 5))
            phot[name][f"{env}|snr>5|matched-only truth"] = stats(t, fcol, ecol, m & (t["env"] == env)
                                                                  & (t["true_snr770"] > 5), truth="true_flux_f770w")
        for kind, sel in (("stars", m & t["true_star"]), ("galaxies", m & ~t["true_star"]),
                          ("compact re<0.1", m & ~t["true_star"] & (t["true_re_arcsec"] < 0.1)),
                          ("extended re>0.25", m & ~t["true_star"] & (t["true_re_arcsec"] > 0.25))):
            phot[name][kind + "|snr>5"] = stats(t, fcol, ecol, sel & (t["true_snr770"] > 5))
            phot[name][kind + "|all"] = stats(t, fcol, ecol, sel)
    summary["phot_std_default"] = phot
    summary["n_env"] = {env: int((m & (t["env"] == env)).sum()) for env, _, _ in ENV}
    log.info("std_default: %d detections, %d matched; environments %s; %d detections hold missed sources",
             len(t), m.sum(), summary["n_env"], (t["n_blend"] > 0).sum())
    for name in phot:
        log.info("%-18s S/N770>5: isolated bias %+.1f%% scatter %.1f%% | neighbor %+.1f%% %.1f%% | crowded %+.1f%% "
                 "%.1f%%; pull NMAD iso %.2f crowded %.2f", name,
                 *[100 * phot[name][f"{e}|snr>5"][k] for e in ("isolated", "neighbor", "crowded")
                   for k in ("bias", "scatter")],
                 phot[name]["isolated|snr>5"]["pull_nmad"], phot[name]["crowded|snr>5"]["pull_nmad"])
        log.info("%-18s S/N770>5 stars bias %+.1f%% pull NMAD %.2f; galaxies r_e > 0.25\" bias %+.1f%%; crowded vs "
                 "matched-only truth %+.1f%%", name, 100 * phot[name]["stars|snr>5"]["bias"],
                 phot[name]["stars|snr>5"]["pull_nmad"], 100 * phot[name]["extended re>0.25|snr>5"]["bias"],
                 100 * phot[name]["crowded|snr>5|matched-only truth"]["bias"])
    summary["size"] = fig_size(d / "fig_size.png", t)
    fig_recovery(d / "fig_recovery.png", t)
    fig_env(d / "fig_environment.png", phot)
    fig_pulls(d / "fig_pulls.png", t)

    # ---- fit variants
    summary["variants"] = variants_summary(tabs, log)
    fig_variants(d / "fig_variants.png", summary["variants"])
    fig_examples(d / "fig_examples.png", t, truth)
    (d / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log.info("wrote %s", d)


def detection_summary(truth: Table, log) -> dict:
    from scipy import ndimage

    out = {}
    for cat in ("mock", "mock_deep"):
        det = Table.read(C.OUT / "detect" / cat / f"{cat}_cat.fits")
        meta = json.loads((C.OUT / "detect" / cat / f"{cat}_meta.json").read_text())
        t_of_d, d_of_t = match(det, truth)
        found = d_of_t >= 0
        edges = np.geomspace(1, 300, 13)
        comp = [float(found[(truth["snr_in"] >= a) & (truth["snr_in"] < b)].mean()) for a, b in zip(edges[:-1], edges[1:])]
        comp_star = [float(found[truth["star"] & (truth["snr_in"] >= a) & (truth["snr_in"] < b)].mean())
                     if (truth["star"] & (truth["snr_in"] >= a) & (truth["snr_in"] < b)).any() else float("nan")
                     for a, b in zip(edges[:-1], edges[1:])]
        snr50 = float(np.interp(0.5, comp, np.sqrt(edges[:-1] * edges[1:])))
        n_spur = int((t_of_d < 0).sum())
        # spurious detections: near a brighter injected source (blend fragment) or in the open (noise)
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([truth["x"], truth["y"]]))
        dd, _ = tree.query(np.column_stack([det["x"], det["y"]])[t_of_d < 0])
        out[cat] = {"n_det": len(det), "n_matched": int((t_of_d >= 0).sum()), "n_spurious": n_spur,
                    "spurious_near_source": int((dd < 1.0 / C.PIX_HI).sum()),
                    "threshold": meta.get("thresh_sigma", meta.get("threshold")), "snr_edges": edges.tolist(),
                    "completeness": comp, "completeness_stars": comp_star, "snr50": snr50}
        log.info("%s: %d detections, %d matched, %d spurious (%d within 1\" of an injected source); 50%% complete at "
                 "injected S/N %.1f", cat, len(det), out[cat]["n_matched"], n_spur, out[cat]["spurious_near_source"],
                 snr50)
    # the negative excursions of G: components of G < -t (min 3 px) per arcmin^2, data and mock
    neg = {}
    for name in ("mock", "real"):
        g = fits.getdata(C.OUT / "detect" / name / f"{name}.fits").astype(np.float32)
        area = np.isfinite(g).sum() * (C.PIX_HI / 60) ** 2
        cnt = []
        for th in (3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
            lab, n = ndimage.label(np.nan_to_num(g, nan=0.0) < -th)
            sizes = np.bincount(lab.ravel())[1:]
            cnt.append(float((sizes >= 3).sum() / area))
        neg[name] = cnt
    out["negated"] = {"thresholds": [3.5, 4.0, 4.5, 5.0, 5.5, 6.0], **neg}
    log.info("negative G components per arcmin^2 at 3.5-6 sigma: mock %s; real %s",
             np.round(neg["mock"], 2).tolist(), np.round(neg["real"], 2).tolist())
    return out


def running(x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, med, sc = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (x >= a) & (x < b) & np.isfinite(y)
        if s.sum() >= 8:
            c.append(np.sqrt(a * b))
            med.append(np.median(y[s]))
            sc.append(nmad(y[s]))
    return np.array(c), np.array(med), np.array(sc)


def fig_detection(path, truth, det) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for cat, ls, lab in (("mock", "-", "std (p_astro 0.8)"), ("mock_deep", "--", "deep (p_astro 0.3)")):
        e = np.array(det[cat]["snr_edges"])
        c = np.sqrt(e[:-1] * e[1:])
        ax[0].plot(c, det[cat]["completeness"], ls, color="k",
                   label=f"{lab}: {det[cat]['threshold']:.2f}σ, 50% at S/N {det[cat]['snr50']:.1f}")
        ax[0].plot(c, det[cat]["completeness_stars"], ls, color="#2a7ab9", alpha=0.7,
                   label="  stars only" if cat == "mock" else None)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("injected F444W S/N (total flux / 0.32\" aperture noise)")
    ax[0].set_ylabel("fraction detected")
    ax[0].set_title("onecat completeness (F444W mock)")
    ax[0].legend(fontsize=8)
    n = det["negated"]
    ax[1].plot(n["thresholds"], n["real"], "ko-", label="real UDS section")
    ax[1].plot(n["thresholds"], n["mock"], "s--", color="#e69f00", label="mock")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("threshold on G (σ)")
    ax[1].set_ylabel("negative peaks per arcmin² (≥3 px)")
    ax[1].set_title("noise tail: G < −t (the negated-data false detections)")
    ax[1].legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_recovery(path, t) -> None:
    import matplotlib.pyplot as plt

    m = (t["truth_idx"] >= 0)
    fig, ax = plt.subplots(1, len(METHODS), figsize=(5 * len(METHODS), 4.6), sharey=True, constrained_layout=True)
    edges = np.geomspace(0.3, 60, 14)
    for a, (name, fcol, _) in zip(ax, METHODS):
        for env, _, _ in ENV:
            s = m & (t["env"] == env)
            x = np.asarray(t["true_snr770"])[s]
            y = (np.asarray(t[fcol])[s] - np.asarray(t[TRUTH])[s]) / np.asarray(t[TRUTH])[s]
            a.scatter(x, y, s=5, alpha=0.35, color=COLORS[env], lw=0)
            c, med, sc = running(x, y, edges)
            a.plot(c, med, "-", color=COLORS[env], lw=2, label=f"{env} (n={s.sum()})")
            a.fill_between(c, med - sc, med + sc, color=COLORS[env], alpha=0.12)
        a.axhline(0, color="k", lw=0.8)
        a.set_xscale("log")
        a.set_ylim(-1.5, 2.5)
        a.set_xlabel("true F770W S/N (point source, 0.7\" aperture)")
        a.set_title(name)
        a.legend(fontsize=8, loc="upper right")
    ax[0].set_ylabel("(measured − true) / true, F770W total")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_size(path, t) -> dict:
    """Median (measured - true) / true against r_e, isolated sources at true F770W S/N > 5, per method."""
    import matplotlib.pyplot as plt

    m = (t["truth_idx"] >= 0) & (t["env"] == "isolated") & (t["true_snr770"] > 5)
    groups = [("stars", m & t["true_star"])] + [
        (f"{lo:g}-{hi:g}\"", m & ~t["true_star"] & (t["true_re_arcsec"] >= lo) & (t["true_re_arcsec"] < hi))
        for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.0))]
    out = {}
    fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
    x = np.arange(len(groups))
    for k, (name, fcol, ecol) in enumerate(METHODS):
        y = [100 * stats(t, fcol, ecol, s)["bias"] for _, s in groups]
        e = [100 * stats(t, fcol, ecol, s)["scatter"] / np.sqrt(max(s.sum(), 1)) * 1.25 for _, s in groups]
        out[name] = dict(zip([g for g, _ in groups], y))
        ax.errorbar(x + (k - 1.5) * 0.12, y, e, fmt="o-", ms=6, lw=1.6, capsize=0, label=name,
                    color=("#1f5f8b", "#2a7ab9", "#7fb3d5", "#999999")[k])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}\n(n={s.sum()})" for g, s in groups])
    ax.set_xlabel("half-light radius r_e (galaxies)")
    ax.set_ylabel("median bias of the F770W total (%)")
    ax.set_title("isolated sources, true F770W S/N > 5")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    out["n"] = {g: int(s.sum()) for g, s in groups}
    return out


def fig_env(path, phot) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    envs = [e for e, _, _ in ENV]
    w = 0.2
    for k, (name, _, _) in enumerate(METHODS):
        b = [100 * phot[name][f"{e}|snr>5"]["bias"] for e in envs]
        s = [100 * phot[name][f"{e}|snr>5"]["scatter"] for e in envs]
        p = [phot[name][f"{e}|snr>5"]["pull_nmad"] for e in envs]
        x = np.arange(3) + (k - 1.5) * w
        for a, v in zip(ax, (b, s, p)):
            a.bar(x, v, w * 0.92, label=name, color=("#1f5f8b", "#2a7ab9", "#7fb3d5", "#999999")[k])
    for a, lab in zip(ax, ("median bias (%)", "scatter, NMAD (%)", "NMAD of (meas − true)/error")):
        a.set_xticks(range(3))
        a.set_xticklabels(envs)
        a.set_title(lab + ", true F770W S/N > 5")
        a.axhline(0 if "bias" in lab else (1 if "error" in lab else 0), color="k", lw=0.8)
    ax[0].legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_pulls(path, t) -> None:
    import matplotlib.pyplot as plt

    m = t["truth_idx"] >= 0
    fig, ax = plt.subplots(1, len(METHODS), figsize=(4.7 * len(METHODS), 3.8), sharey=True, constrained_layout=True)
    bins = np.linspace(-6, 6, 49)
    g = np.exp(-0.5 * ((bins[:-1] + bins[1:]) / 2) ** 2) / np.sqrt(2 * np.pi)
    for a, (name, fcol, ecol) in zip(ax, METHODS):
        for env, _, _ in ENV:
            s = m & (t["env"] == env)
            p = (np.asarray(t[fcol])[s] - np.asarray(t[TRUTH])[s]) / np.asarray(t[ecol])[s]
            p = p[np.isfinite(p)]
            a.hist(np.clip(p, -5.99, 5.99), bins, density=True, histtype="step", color=COLORS[env], lw=1.6,
                   label=f"{env}: med {np.median(p):+.2f}, NMAD {nmad(p):.2f}")
        a.plot((bins[:-1] + bins[1:]) / 2, g, "k:", label="N(0, 1)")
        a.set_title(name)
        a.set_xlabel("(measured − true) / error")
        a.legend(fontsize=7)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def variants_summary(tabs: dict, log) -> dict:
    out = {}
    bins = ((0, 5), (5, 10), (10, 30), (30, 1e9))
    for r, t in tabs.items():
        m = t["truth_idx"] >= 0
        fitted = np.isfinite(np.asarray(t["flux_1_total"], float))
        spur = ~m & fitted
        row = {"n_det": len(t), "n_fitted": int(fitted.sum()), "n_fitted_real": int((m & fitted).sum()),
               "n_fitted_spurious": int(spur.sum())}
        fs = np.asarray(t["flux_1_total"])[spur] / np.asarray(t["err_1_total"])[spur]
        row["spurious_snr770_med"] = float(np.median(fs)) if fs.size else float("nan")
        row["spurious_snr770_gt3"] = int((fs > 3).sum())
        for lo, hi in bins:
            s = m & (t["det_snr"] >= lo) & (t["det_snr"] < hi)
            row[f"det{lo}-{hi:g}"] = stats(t, "flux_1_total", "err_1_total", s)
        nb = m & (t["env"] != "isolated")
        row["not_isolated"] = stats(t, "flux_1_total", "err_1_total", nb)
        row["not_isolated_snr>5"] = stats(t, "flux_1_total", "err_1_total", nb & (t["true_snr770"] > 5))
        row["all_snr>5"] = stats(t, "flux_1_total", "err_1_total", m & (t["true_snr770"] > 5))
        out[r] = row
        log.info("%-14s fitted %4d (%4d real, %3d spurious, %2d of them F770W S/N>3); faint templates (det S/N<5) "
                 "pull %+.2f / NMAD %.2f; bias %+.1f%%; not isolated S/N770>5 bias %+.1f%% NMAD pull %.2f", r,
                 row["n_fitted"], row["n_fitted_real"], row["n_fitted_spurious"], row["spurious_snr770_gt3"],
                 row["det0-5"]["pull_med"], row["det0-5"]["pull_nmad"], 100 * row["det0-5"]["bias"],
                 100 * row["not_isolated_snr>5"]["bias"], row["not_isolated_snr>5"]["pull_nmad"])
    return out


def fig_variants(path, v) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    keys = ("det0-5", "det5-10", "det10-30", "det30-1e+09")
    labels = ("<5", "5–10", "10–30", ">30")
    for cat, ls in (("std", "-"), ("deep", "--")):
        for k, var in enumerate(VARIANT_ORDER):
            r = f"{cat}_{var}"
            if r not in v:
                continue
            col = f"C{k}"
            ax[0].plot(labels, [v[r][kk]["pull_med"] for kk in keys], ls, marker="o", color=col,
                       label=r)
            ax[1].plot(labels, [v[r][kk]["pull_nmad"] for kk in keys], ls, marker="o", color=col)
        ax[2].bar([f"{cat}\n{var}" for var in VARIANT_ORDER if f"{cat}_{var}" in v],
                  [v[f"{cat}_{var}"]["n_fitted_spurious"] for var in VARIANT_ORDER if f"{cat}_{var}" in v],
                  color=[f"C{k}" for k, var in enumerate(VARIANT_ORDER) if f"{cat}_{var}" in v],
                  alpha=1.0 if cat == "deep" else 0.5)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[1].axhline(1, color="k", lw=0.8)
    ax[0].set_title("median pull, mophongo model total, by template S/N")
    ax[1].set_title("NMAD of pull")
    for a in ax[:2]:
        a.set_xlabel("onecat det_snr (F444W template)")
    ax[2].set_title("spurious detections that get a F770W flux")
    ax[2].tick_params(axis="x", labelsize=7)
    ax[0].legend(fontsize=7, ncol=2)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_examples(path, t, truth) -> None:
    """Crowded F770W cases: data, mophongo residual (on the 80 mas data grid), basic aperture vs truth."""
    import matplotlib.pyplot as plt

    sci = fits.getdata(C.OUT / "mock" / "mock_f770w_sci.fits")
    res_path = C.OUT / "fit" / "std_default" / "mock_f770w_std_default_residual.fits"
    res = fits.getdata(res_path)
    m = (t["truth_idx"] >= 0) & (t["env"] == "crowded") & (t["true_snr770"] > 8)
    idx = np.flatnonzero(m)
    idx = idx[np.argsort(-np.asarray(t["true_contam_f770w"])[idx])][:6]
    if not len(idx):
        return
    fig, ax = plt.subplots(2, len(idx), figsize=(2.6 * len(idx), 5.6), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for j, k in enumerate(idx):
        x, y = t["x"][k], t["y"][k]
        xl, yl = int(round((x - 0.5) / 2)), int(round((y - 0.5) / 2))
        c = sci[yl - 15:yl + 16, xl - 15:xl + 16]
        if res.shape == sci.shape:
            r = res[yl - 15:yl + 16, xl - 15:xl + 16]
        else:
            xi, yi = int(round(x)), int(round(y))
            r = res[yi - 31:yi + 31, xi - 31:xi + 31].reshape(31, 2, 31, 2).sum(axis=(1, 3))
        v = np.percentile(c, 99)
        ax[0, j].imshow(c, origin="lower", cmap="gray_r", vmin=-0.15 * v, vmax=v)
        ax[1, j].imshow(r, origin="lower", cmap="gray_r", vmin=-0.15 * v, vmax=v)
        tr = t[TRUTH][k]
        ax[0, j].set_title(f"contam {t['true_contam_f770w'][k]:.1f}x, S/N {t['true_snr770'][k]:.0f}\n"
                           f"model {t['flux_1_total'][k] / tr:.2f}, est3 {t['ap_flux_est3_1'][k] / tr:.2f}, "
                           f"ap {t['ap_flux_total'][k] / tr:.2f} × true",
                           fontsize=8)
        for a in ax[:, j]:
            a.set_xticks([])
            a.set_yticks([])
            a.plot(15, 15, "+", color="#c0392b", ms=10)
    ax[0, 0].set_ylabel("F770W mock (2.5\")")
    ax[1, 0].set_ylabel("mophongo residual")
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
