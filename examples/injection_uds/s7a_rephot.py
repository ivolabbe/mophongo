"""Stage 7a: mophongo aperture pass (no refit) with the catalog aperture set to D = 0.2, 0.32, 0.5 and 1.0".

The color test (s7_color.py) needs est3 with totcor_cat defined at each catalog diameter D:
totcor_D = (f_kron / f_D) / EE_H(R_kron), and cor_D = ap_hi(D/2) ee_psf_hi / (ap_lo(R) ee_psf_lo), where the F770W
measurement radius is R = max(D/2, r_EE50). est3_D / totcor_D is then the F770W flux inside D at the F444W PSF, to set
against f_D(F444W) for the color.

The fit is reused: for each D the fit products of fit/<run>/ are copied (named files only, not the scenes/ directory)
to fit/color/<run>_D<100 D>/, and `python -m mophongo.pipeline <cfg> phot` (Pipeline.rerun_photometry) redoes the
aperture columns there. The original run directory is never written. D = 0.32 repeats the fit's own pass; the
model and residual sums agree exactly, the corrections to 0.1-0.4% (the pass rereads ee_psf_lo from the PSF map, as
rerun_photometry documents). The check below stops at a median est3 difference above 1%.

usage: python s7a_rephot.py [run ...]      (default: std_default)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
from astropy.table import Table

import common as C
from s3b_kron import APER_DS
from s4_fit import VARIANTS, config


def aper_col(d: float) -> str:
    return f"f_aper{round(100 * d):03d}"


def main() -> None:
    log = C.setup_logging("s7a_rephot")
    runs = sys.argv[1:] or ["std_default"]
    env = os.environ | {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
                        "MPLBACKEND": "Agg"}
    for run in runs:
        src = C.OUT / "fit" / run
        for d in APER_DS:
            dst = C.OUT / "fit" / "color" / f"{run}_D{round(100 * d):03d}"
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.iterdir()):
                if f.is_file() and f.suffix != ".png" and not f.name.endswith(".log"):
                    shutil.copy2(f, dst / f.name)
            cfg = config(run, VARIANTS[run.split("_", 1)[1]])
            cfg["out_dir"] = str(dst)
            cfg["fit"]["phot"].update({"aperture_catalog": d, "aper_flux_col": aper_col(d)})
            p = dst.with_suffix(".json")
            p.write_text(json.dumps(cfg, indent=2))
            with open(dst.with_suffix(".out"), "w") as out:
                rc = subprocess.run([sys.executable, "-m", "mophongo.pipeline", str(p), "phot"], env=env,
                                    stdout=out, stderr=subprocess.STDOUT).returncode
            if rc:
                raise SystemExit(f"{dst.name} failed (exit {rc}); see {dst.with_suffix('.out')}")
            t = Table.read(dst / f"{cfg['name']}_fit_table.fits", hdu=1)
            col = {c: np.ma.filled(np.ma.asarray(t[c], float), np.nan) for c in ("aper_1", "cor_1", "totcor_cat")}
            log.info("%s: D = %.2f\": aper_1 (diameter) median %.3f\", cor_1 median %.3f, totcor_cat median %.3f",
                     dst.name, d, np.nanmedian(col["aper_1"]),
                     np.nanmedian(col["cor_1"]), np.nanmedian(col["totcor_cat"]))
            if d == 0.32:
                t0 = Table.read(src / f"{cfg['name']}_fit_table.fits", hdu=1)
                a, b = (np.ma.filled(np.ma.asarray(x["ap_flux_est3_1"], float), np.nan) for x in (t0, t))
                ok = np.isfinite(a) & np.isfinite(b)
                dev = np.median(np.abs(b[ok] / a[ok] - 1))
                if dev > 0.01 or ok.sum() != np.isfinite(a).sum():
                    raise SystemExit(f"D = 0.32 does not reproduce the fit's est3 (median rel dev {dev:.2e})")
                log.info("D = 0.32 reproduces the fit's est3: %d sources, median |ratio - 1| %.4f", ok.sum(), dev)


if __name__ == "__main__":
    main()
