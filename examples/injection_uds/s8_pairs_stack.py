"""Stage 8: stack the pair realizations of one version and redo the pair statistics with the pooled sample.

v4 is one population (INJ_POP=pairs_color: 1000 pairs per realization, every source's m444 - m770 uniform in -2 to 1)
drawn ten times: <OUT>/ (seed 20261218) and <OUT>/r01 ... r09 (seed + N). Each realization went through s2b-s7; this
stage reads their compare/color_<run>.ecsv, stacks them (column `realization`) and recomputes s7's pair statistics.

Contamination test (faint members, partner >= 0.5 mag brighter, resolved, < 1"): the color offset against the
partner's share of the light in the 0.32" F444W catalog aperture (noiseless truth, c444) and against the color
difference partner - self. est3 removes the partner in F770W but keeps it in f444_D, so its offset should follow
-2.5 log10(1 + c444) whatever the colors; the basic aperture keeps the partner in both bands, so its offset should
follow the color difference.

usage: INJ_VERSION=v4 python s8_pairs_stack.py
Writes <OUT>/stack/: color_<run>_stack.ecsv, pairs_stack.json, fig_pairs_color.png, fig_pairs_contam.png.
"""
from __future__ import annotations

import json

import numpy as np
from astropy.table import Table, vstack

import common as C
from s6_compare import nmad
from s7_color import PAIR_COLORS, PAIR_METHODS, color_of, fig_pairs, methods, pair_stats

RUNS = ("std_default", "deep_default")


def load(run: str, log) -> Table:
    dirs = [C.OUT] + sorted(p for p in C.OUT.glob("r[0-9][0-9]") if (p / "logs" / "chain.done").exists())
    tabs = []
    for k, d in enumerate(dirs):
        f = d / "compare" / f"color_{run}.ecsv"
        if not f.exists():
            log.warning("%s missing, skipped", f)
            continue
        t = Table.read(f)
        t["realization"] = 0 if d == C.OUT else int(d.name[1:])
        tabs.append(t)
    t = vstack(tabs, metadata_conflicts="silent")
    log.info("%s: %d realizations, %d detections", run, len(tabs), len(t))
    return t


def running(x: np.ndarray, y: np.ndarray, edges: np.ndarray, nmin: int = 15):
    c, med, err = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi) & np.isfinite(y)
        if s.sum() >= nmin:
            c.append(np.median(x[s])), med.append(np.median(y[s])), err.append(1.2533 * nmad(y[s]) / np.sqrt(s.sum()))
    return np.array(c), np.array(med), np.array(err)


def fig_contam(path, t: Table) -> None:
    import matplotlib.pyplot as plt
    ms = {m[0]: m for m in methods()}
    faint = ((t["truth_idx"] >= 0) & (t["true_snr770"] > 5) & (t["pair_state"] == "resolved")
             & (np.asarray(t["pair_dm"], float) < -0.5) & (np.asarray(t["pair_sep"], float) < 1.0))
    c444 = np.asarray(t["true_contam_f444w"], float)
    dcol = np.asarray(t["partner_dcolor"], float)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    edges_c = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.22, 0.32, 0.5, 0.8, 1.5, 5.0])
    edges_d = np.linspace(-3, 3, 9)
    for lab, colr in zip(PAIR_METHODS[:4], PAIR_COLORS[:4]):
        _, f4, _, f7, _ = ms[lab]
        dc = color_of(np.asarray(t[f4], float), np.asarray(t[f7], float)) - np.asarray(t["true_color"], float)
        cc, med, err = running(c444[faint], dc[faint], edges_c)
        axes[0].errorbar(cc, med, yerr=err, fmt="o-", color=colr, lw=1.6, ms=4, label=lab)
        for a, sel, title in ((axes[1], faint & (c444 >= 0.1), "F444W contamination > 10%"),
                              (axes[2], faint & (c444 < 0.1), "F444W contamination < 10%")):
            cc, med, err = running(dcol[sel], dc[sel], edges_d)
            a.errorbar(cc, med, yerr=err, fmt="o-", color=colr, lw=1.6, ms=4, label=lab)
            a.set_title(f"faint members < 1\", {title} (n = {sel.sum()})", fontsize=10)
    x = np.linspace(0, 1.6, 100)
    axes[0].plot(x, -2.5 * np.log10(1 + x), "k--", lw=1, label="-2.5 log(1 + c444)")
    axes[0].set_xlim(0, 1.6)
    axes[0].set_xlabel("partner light / own light, 0.32\" F444W aperture (truth)")
    axes[0].set_title(f"faint members < 1\", partner >= 0.5 mag brighter (n = {faint.sum()})", fontsize=10)
    for a in axes[1:]:
        a.set_xlabel("color difference partner - self [mag]")
    for a in axes:
        a.axhline(0, color="0.3", lw=0.8)
        a.set_ylim(-0.6, 0.6)
        a.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("(m444 - m770) - truth [mag]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def contam_table(t: Table) -> dict:
    """Median offset, NMAD and n of the faint members per c444 bin, with the F444W-only prediction."""
    from s7_color import stats
    ms = {m[0]: m for m in methods()}
    faint = ((t["truth_idx"] >= 0) & (t["true_snr770"] > 5) & (t["pair_state"] == "resolved")
             & (np.asarray(t["pair_dm"], float) < -0.5) & (np.asarray(t["pair_sep"], float) < 1.0))
    c444 = np.asarray(t["true_contam_f444w"], float)
    out = {}
    for lo, hi in ((0.0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 100.0)):
        sel = faint & (c444 >= lo) & (c444 < hi)
        out[f"{lo:g}-{hi:g}"] = {lab: stats(t, ms[lab], sel) for lab in PAIR_METHODS}
        out[f"{lo:g}-{hi:g}"]["predicted_f444_only"] = (float(np.median(-2.5 * np.log10(1 + c444[sel])))
                                                       if sel.any() else float("nan"))
    return out


def main() -> None:
    log = C.setup_logging("s8_pairs_stack")
    import matplotlib
    matplotlib.use("Agg")
    d = C.OUT / "stack"
    d.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for run in RUNS:
        t = load(run, log)
        t.write(d / f"color_{run}_stack.ecsv", overwrite=True)
        ps = pair_stats(t)
        summary[run] = {"pairs": ps, "contam": contam_table(t),
                        "n_realizations": int(len(np.unique(t["realization"])))}
        log.info("%s pairs at own S/N > 5: %s", run, ps["n_state"])
        if run == "std_default":
            fig_pairs(d / "fig_pairs_color.png", ps)
            fig_contam(d / "fig_pairs_contam.png", t)
    (d / "pairs_stack.json").write_text(json.dumps(summary, indent=1))
    log.info("wrote %s", d)


if __name__ == "__main__":
    main()
