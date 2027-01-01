"""Stage 4: mophongo F770W template fits of the mock, on the onecat catalog and segmentation map.

Settings follow the MINERVA-UDS / UNCOVER release runs (examples/minerva/uds_f770w.json): joint astrometry fit,
bg_filter_sigma 64, est3 aperture photometry at 50% EE with totcor_cat rebuilt from the stage-3b Kron columns
(0.32" catalog aperture), rms noise map (wht_lo_kind rms), extend_mode psf_wings. The
PSFs are the stage-1 stamps as image files (psf.file_hi / file_lo, 40 mas; the F770W stamp already carries mophongo's
MIRI broadening, so blur_fwhm is null): sim and fit share one PSF per band.

Variants (template S/N cut on F444W, psf_wings_snrlo):
    default   template_min_snr 3, snrlo 5     the UNCOVER default (2026-12-18)
    cut0      0, 5                            fit every detection
    cut5      5, 5                            the earlier UNCOVER cut
    snrlo0    3, 0                            no blend toward the PSF: data templates at every S/N
    snrlo15   3, 15                           blend up to S/N 15 (the IDL code's hard switch)

Each variant runs on two onecat catalogs: std (p_astro 0.8) and deep (p_astro 0.3), as <catalog>_<variant>.

usage: python s4_fit.py [run ...]      (e.g. std_default deep_cut0; default: all; two at a time, 4 threads each)
Writes <OUT>/fit/<run>/ (mophongo run directory) and <OUT>/fit/<run>.json. With INJ_BAND=f1500w (v5 on) the fit is of
F1500W and the run is <OUT>/fit/<run>_f1500w/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import common as C

VARIANTS = {
    "default": {"template_min_snr": 3.0, "psf_wings_snrlo": 5.0},
    "cut0": {"template_min_snr": 0.0, "psf_wings_snrlo": 5.0},
    "cut5": {"template_min_snr": 5.0, "psf_wings_snrlo": 5.0},
    "snrlo0": {"template_min_snr": 3.0, "psf_wings_snrlo": 0.0},
    "snrlo15": {"template_min_snr": 3.0, "psf_wings_snrlo": 15.0},
}


CATALOGS = {"std": "mock", "deep": "mock_deep"}
RUNS = [f"{c}_{v}" for c in CATALOGS for v in VARIANTS]


def run_dir(name: str) -> str:
    """Run directory name under fit/: the run name for F770W, <run>_<band> for any other MIRI band."""
    return name if C.BAND == "f770w" else f"{name}_{C.BAND}"


def config(name: str, fit_extra: dict) -> dict:
    det_name = CATALOGS[name.split("_")[0]]
    m, det, psf = C.OUT / "mock", C.OUT / "detect" / det_name, C.OUT / "psf"
    b = C.BAND
    return {
        "name": f"mock_{b}_{name}", "out_dir": str(C.OUT / "fit" / run_dir(name)),
        "sci_hi": str(m / "mock_f444w_sci.fits"), "wht_hi": str(m / "mock_f444w_wht.fits"),
        "segmap": str(det / f"{det_name}_segmap.fits"), "catalog": str(det / f"{det_name}_cat.fits"),
        "sci_lo": str(m / f"mock_{b}_sci.fits"), "wht_lo": str(m / f"mock_{b}_rms.fits"), "wht_lo_kind": "rms",
        "filter_lo": b,
        "psf": {"file_hi": str(psf / "psf_f444w_odd.fits"), "file_lo": str(psf / f"psf_{b}_odd.fits"),
                "size": 4.0, "blur_fwhm": None},
        "bg_filter_sigma": 64.0,
        "fit": {"fit_astrometry_joint": True,
                "phot": {"aperture_ee": 0.5, "aperture_catalog": 0.32, "kron_flux_col": "f_kron",
                         "aper_flux_col": "f_aper032", "kron_radius_col": "kron_radius_circ"},
                **fit_extra},
    }


def main() -> None:
    log = C.setup_logging("s4_fit")
    names = sys.argv[1:] or RUNS
    (C.OUT / "fit").mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
                        "MPLBACKEND": "Agg"}
    queue = list(names)
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    while queue or running:
        while queue and len(running) < 2:
            n = queue.pop(0)
            cfg = C.OUT / "fit" / f"{run_dir(n)}.json"
            cfg.write_text(json.dumps(config(n, VARIANTS[n.split("_", 1)[1]]), indent=2))
            f = open(C.OUT / "fit" / f"{run_dir(n)}.out", "w")
            running[n] = (subprocess.Popen([sys.executable, "-m", "mophongo.pipeline", str(cfg)], env=env, stdout=f,
                                           stderr=subprocess.STDOUT), time.time())
            log.info("started %s: %s", n, VARIANTS[n.split("_", 1)[1]])
        time.sleep(5)
        for n, (p, t0) in list(running.items()):
            if p.poll() is not None:
                del running[n]
                if p.returncode:
                    raise SystemExit(f"{n} failed (exit {p.returncode}); see {C.OUT / 'fit' / (run_dir(n) + '.out')}")
                log.info("%s done in %.0f s", n, time.time() - t0)


if __name__ == "__main__":
    main()
