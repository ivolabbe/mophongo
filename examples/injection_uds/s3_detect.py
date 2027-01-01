"""Stage 3: onecat detection (onecat run) on the mock F444W, and on the real section for comparison.

Settings as the MINERVA release detection, single band: flat f_nu template, kernel FWHM 3.5 px, SEP minarea 3,
deblend 64 / 1e-5, segments grown by rings at 3 sigma (onecat 0.2 default), purity threshold p_astro = 0.8 from the
negated data, one 0.32" aperture. Noise per exposure region from the layout's region map (the regions the mock noise
was drawn in).

mock_deep: the same with p_astro = 0.3, a deeper catalog with more spurious entries (as a multi-band stack detection
gives a single-band template), so that the template S/N cut of the fits has sources to act on.

The real-section run is the check that the mock behaves like the data where it matters for detection: threshold,
the negated-data false-detection curve and the faintest detections.

Writes <OUT>/detect/{mock,real}/: <name>.fits (G), _segmap, _objects, _cat, _purity.ecsv, _meta.json, the log.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

import common as C

TOML = """name = "{name}"
out = "{out}"
bank = "flat"

[data]
sci = "{sci}"
wht = "{wht}"
bands = ["f444w"]
regions = "{regions}"

[detect]
kernel_fwhm = 3.5

[segment]
minarea = 3
deblend_nthresh = 64
deblend_cont = 1e-5
clean = false
ring_snr = 3.0

[catalog]
p_astro = {p_astro}
aper_diam_pix = 8
"""


def main() -> None:
    log = C.setup_logging("s3_detect")
    which = sys.argv[1:] or ["mock", "mock_deep", "real"]
    regions = C.OUT / "noise" / "layout" / "f444w_layout_regions.geojson"
    env = os.environ | {"OMP_NUM_THREADS": "6", "ONECAT_THREADS": "6"}
    for name in which:
        out = C.OUT / "detect" / name
        out.mkdir(parents=True, exist_ok=True)
        if name.startswith("mock"):
            sci, wht = C.OUT / "mock" / "mock_{band}_sci.fits", C.OUT / "mock" / "mock_{band}_wht.fits"
        else:
            sci, wht = out / "real_{band}_sci.fits", out / "real_{band}_wht.fits"
            w = C.section_wcs_hi()
            for kind in ("sci", "wht"):
                p = out / f"real_f444w_{kind}.fits"
                if not p.exists():
                    C.write_image(p, np.load(C.SECTION_CACHE / f"f444w_{kind}.npy"), w, FILTER="F444W")
        cfg = out / "onecat.toml"
        cfg.write_text(TOML.format(name=name, out=out, sci=sci, wht=wht, regions=regions,
                                p_astro=0.3 if name == "mock_deep" else 0.8))
        log.info("onecat run %s", cfg)
        r = subprocess.run([sys.executable, "-m", "onecat.cli", "run", str(cfg), "-q"], env=env,
                           capture_output=True, text=True)
        (out / "stdout.txt").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise SystemExit(f"onecat run {name} failed (exit {r.returncode}); see {out / 'stdout.txt'}")
        log.info("%s: done", name)


if __name__ == "__main__":
    main()
