"""Stage 10 (v5 on): how much of the neighbors' light inside a source's aperture mophongo subtracts.

Per matched detection, in a circle of r = 0.35" (CONTAM_R, the contamination axis of s9) at the true source position,
in each MIRI band:
    neighbor_true     noiseless neighbor light in the circle (truth model minus the source's own light; s9 contam_r035)
    neighbor_removed  mophongo's models of all other detections in the circle (sum of flux x template stamps from
                      <run>_stamps.h5 minus the source's own stamp, on the fit's 40 mas grid)
    f_subtracted      neighbor_removed / neighbor_true
    contam_left       (neighbor_true - neighbor_removed) / own light = true_contam x (1 - f_subtracted)
Detections whose segment holds a missed truth source (a merged neighbor) are dropped: s9 counts such a neighbor as
the detection's own light. Classes and S/N as s9 (true band S/N > 5).

usage: INJ_VERSION=v8 python s10_subtracted.py
Writes <OUT>/stack/subtracted_<band>.ecsv, subtracted_summary.json, fig_subtracted.png.
"""
from __future__ import annotations

import json

import h5py
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

import common as C
import s9_colors as S9

EDGES = S9.CONTAM_EDGES
SIGNS = (("all pairs", -99.0, 99.0, "0.2"), ("neighbor redder", 0.75, 99.0, "#D55E00"),
         ("neighbor fainter in MIRI", -99.0, -0.75, "#0072B2"))


def fit_model(out, band: str) -> tuple[np.ndarray, dict, np.ndarray]:
    """mophongo's model image on the 40 mas fit grid, the per-source stamp table and the per-source stamps."""
    run = "std_default" if band == "f770w" else f"std_default_{band}"
    with h5py.File(out / "fit" / run / f"mock_{band}_std_default_stamps.h5") as h:
        src = {k: h["sources/" + k][:] for k in h["sources"]}
        off, pix = h["tmpl_lo/offset"][:], h["tmpl_lo/pixels"][:]
        n = int(h.attrs["NX_LO"])
    model = np.zeros((n, n))
    stamps = []
    for i in range(len(src["id"])):
        ny, nx = int(src["ny_lo"][i]), int(src["nx_lo"][i])
        st = pix[off[i]:off[i + 1]].reshape(ny, nx).astype(np.float64) * src["flux"][i]
        x0, y0 = int(src["x0_lo"][i]), int(src["y0_lo"][i])
        ya, yb, xa, xb = max(y0, 0), min(y0 + ny, n), max(x0, 0), min(x0 + nx, n)
        model[ya:yb, xa:xb] += st[ya - y0:yb - y0, xa - x0:xb - x0]
        stamps.append((x0, y0, st))
    return model, src, stamps


def one(out, band: str, log) -> Table:
    import sep

    t = S9.one(out, band, log)
    truth = Table.read(out / "mock" / "truth.ecsv")
    cat = Table.read(out / "detect" / "mock" / "mock_cat.fits")
    crow = {int(i): k for k, i in enumerate(cat["id"])}

    # detections that absorbed a missed truth source (merged neighbor): dropped
    t_of_d, _ = S9.match(cat, truth)
    seg = fits.getdata(out / "detect" / "mock" / "mock_segmap.fits")
    missed = np.ones(len(truth), bool)
    missed[t_of_d[t_of_d >= 0]] = False
    lab = seg[np.round(np.asarray(truth["y"])).astype(int), np.round(np.asarray(truth["x"])).astype(int)]
    merged = set(int(v) for v in lab[missed & (lab > 0)])

    ti = np.asarray(t["truth_idx"], int)
    x, y = np.asarray(truth["x"], float)[ti], np.asarray(truth["y"], float)[ti]
    r_hi, r_lo = S9.CONTAM_R / C.PIX_HI, S9.CONTAM_R / C.PIX_LO

    # truth: neighbor light = total - own, own = total / (1 + contam)
    tm = np.ascontiguousarray(fits.getdata(out / "mock" / f"model_{band}.fits").astype(np.float64))
    tot = sep.sum_circle(tm, (x - 0.5) / 2, (y - 0.5) / 2, r_lo, subpix=5)[0]
    c = np.asarray(t["true_contam"], float)
    own_true = tot / (1 + c)
    nb_true = tot - own_true

    # mophongo: all models minus the detection's own stamp
    model, src, stamps = fit_model(out, band)
    all_fit = sep.sum_circle(model, x, y, r_hi, subpix=5)[0]
    srow = {int(i): k for k, i in enumerate(src["id"])}
    own_fit = np.zeros(len(t))
    for k, did in enumerate(t["id"]):
        j = srow.get(int(did))
        if j is None:
            own_fit[k] = np.nan
            continue
        x0, y0, st = stamps[j]
        own_fit[k] = sep.sum_circle(np.ascontiguousarray(st), np.array([x[k] - x0]), np.array([y[k] - y0]), r_hi,
                                    subpix=5)[0][0]
    removed = all_fit - own_fit
    t["neighbor_true"], t["neighbor_removed"] = nb_true, removed
    t["f_subtracted"] = removed / np.where(nb_true > 0, nb_true, np.nan)
    t["contam_left"] = (nb_true - removed) / own_true
    t["merged"] = np.array([int(i) in merged for i in t["id"]])
    keep = ~t["merged"] & np.isfinite(own_fit)
    log.info("%s %s: %d detections, %d dropped (merged neighbor or not fit)", out.name, band, len(t), (~keep).sum())
    return t[keep]


def binned(c: np.ndarray, v: np.ndarray, sel: np.ndarray, nmin: int = 20) -> tuple[np.ndarray, ...]:
    xs, med, lo, hi, n = [], [], [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        s = sel & (c >= a) & (c < b) & np.isfinite(v)
        if s.sum() >= nmin:
            xs.append(np.median(c[s]))
            p16, p50, p84 = np.percentile(v[s], [16, 50, 84])
            med.append(p50), lo.append(p16), hi.append(p84), n.append(int(s.sum()))
    return np.array(xs), np.array(med), np.array(lo), np.array(hi), np.array(n)


def figure(path, tabs: dict, split: bool) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for r, band in enumerate(S9.BANDS):
        t = tabs[band]
        c = np.asarray(t["true_contam"], float)
        ok = (np.asarray(t["true_snr"], float) > 5) & (c > 0.02)
        pdc = np.asarray(t["partner_dcolor"], float)
        for name, lo, hi, col in (SIGNS[1:] if split else SIGNS[:1]):
            sel = ok & ((pdc > lo) & (pdc < hi) if split else True)
            for a, key in ((axes[r, 0], "f_subtracted"), (axes[r, 1], "contam_left")):
                x, med, p16, p84, n = binned(c, np.asarray(t[key], float), sel)
                a.fill_between(x, p16, p84, color=col, alpha=0.18, lw=0)
                a.plot(x, med, "o-", color=col, lw=1.8, ms=4, label=f"{name}: median, 16-84%")
        a = axes[r, 0]
        a.axhline(1, color="0.3", lw=0.8)
        a.set_ylim(0, 1.3)
        a.set_ylabel("neighbor light subtracted / neighbor light in aperture")
        a.set_title(f"{band.upper()}: fraction of the neighbors' light that mophongo subtracts (S/N > 5)", fontsize=10)
        b = axes[r, 1]
        b.plot([0, 2.5], [0, 2.5], ":", color="0.5", lw=1, label="nothing subtracted")
        b.axhline(0, color="0.3", lw=0.8)
        b.set_ylim(-0.3, 1.0)
        b.set_ylabel("neighbor light left / own light")
        b.set_title(f"{band.upper()}: neighbor light left after subtraction", fontsize=10)
        for a in axes[r]:
            a.set_xlim(0, 2.5)
            a.set_xlabel(f"neighbor light / own light in r = {S9.CONTAM_R}\" at the {band.upper()} PSF (truth)")
            a.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    log = C.setup_logging("s10_subtracted")
    import matplotlib
    matplotlib.use("Agg")
    d = C.OUT / "stack"
    d.mkdir(parents=True, exist_ok=True)
    pop = Table.read(C.OUT / "mock" / "truth.ecsv").meta.get("population")
    split = pop in ("mixed_dc", "pairs_contam", "contam_dc")
    tabs, summary = {}, {"realizations": [p.name for p in S9.realizations()], "r_arcsec": S9.CONTAM_R}
    for band in S9.BANDS:
        parts = []
        for k, out in enumerate(S9.realizations()):
            tb = one(out, band, log)
            tb["realization"] = k
            parts.append(tb)
        t = vstack(parts, metadata_conflicts="silent")
        t.write(d / f"subtracted_{band}.ecsv", overwrite=True)
        tabs[band] = t
        c = np.asarray(t["true_contam"], float)
        ok = np.asarray(t["true_snr"], float) > 5
        pdc = np.asarray(t["partner_dcolor"], float)
        summary[band] = {}
        for name, lo, hi, _ in SIGNS:
            sel = ok & (pdc > lo) & (pdc < hi) if name != "all pairs" else ok
            x, med, p16, p84, n = binned(c, np.asarray(t["f_subtracted"], float), sel & (c > 0.02))
            _, cl, _, _, _ = binned(c, np.asarray(t["contam_left"], float), sel & (c > 0.02))
            summary[band][name] = [{"contam": float(a), "f_subtracted": float(m), "p16": float(p), "p84": float(q),
                                    "contam_left": float(l), "n": int(nn)}
                                   for a, m, p, q, l, nn in zip(x, med, p16, p84, cl, n)]
            for row in summary[band][name]:
                log.info("%s %-24s contam %.2f: subtracted %.2f (16-84%% %.2f-%.2f), left %.3f of own, n %d", band,
                         name, row["contam"], row["f_subtracted"], row["p16"], row["p84"], row["contam_left"],
                         row["n"])
    (d / "subtracted_summary.json").write_text(json.dumps(summary, indent=1))
    figure(d / "fig_subtracted.png", tabs, split)
    log.info("wrote %s", d)


if __name__ == "__main__":
    main()
