"""Shared settings of the UDS injection test (see README.md).

Every stage script imports this module: paths, the section, the photometric constants and the logging setup.
Run the stages from this directory with the mophongo venv and onecat on the path:

    PYTHONPATH=../../src:$HOME/code/onecat-seg/src ../../../../mophongo/.venv/bin/python s1_psfs.py
"""
from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
VERSION = os.environ.get("INJ_VERSION", "v1")
OUT = Path(os.environ.get("INJ_OUT", Path.home() / "data" / "mophongo" / "injection_uds")) / VERSION

# The real 4096^2 F444W section of MINERVA-UDS n3.0 (onecat examples/noise_check/configs/uds_4k_local.toml)
REGION = (11951, 11951, 4096, 4096)            # x0, y0, width, height (mosaic pixels, zero-based)
SECTION_CACHE = Path.home() / Path("data/minerva/kron_injections/detection_strategies/v01/background/v01/"
                     "sections_c14000_4096")
FIELD = "uds_n3.0"                             # onecat.layout field data (exposure tables, mosaic grid)

# MINERVA-UDS m3.1 MIRI F770W (the release mophongo run, examples/minerva/uds_f770w.json): exposure table for the
# drizzled PSF, and the 80 mas mosaic with its rms map for the noise
M31 = Path.home() / Path("Astro/PROJECTS/MINERVA/data/UDS/m3.1")
CSV_F770W = M31 / "uds-v3.1_f770w_wcs.csv"
REAL_F770W_SCI = M31 / "uds-sbkgsub-v3.1-80mas-f770w_drz_sci_extrabkg.fits"
REAL_F770W_RMS = M31 / "rms_maps" / "uds-sbkgsub-v3.1-80mas-f770w_drz_rms_extrabkg.fits"
PSF_DIR = Path.home() / Path("Astro/PROJECTS/MOPHONGO/mophongo/mophongo/data/PSF")

# MIRI bands of the mock (v5 on: F770W and F1500W): exposure table, m3.1 mosaic and rms map, STDPSF pattern, FWHM.
# INJ_BAND selects the band a fit or analysis stage works on (default F770W, the only band before v5).
MIRI = {
    "f770w": {"csv": CSV_F770W, "sci": REAL_F770W_SCI, "rms": REAL_F770W_RMS,
              "pattern": r"STDPSF_MIRI_F770W_MJD\d+_GRID9_OS4", "fwhm": 0.27, "kernel_px": 3.0},
    "f1500w": {"csv": M31 / "uds-v3.1_f1500w_wcs.csv", "sci": M31 / "uds-sbkgsub-v3.1-80mas-f1500w_drz_sci_extrabkg.fits",
               "rms": M31 / "rms_maps" / "uds-sbkgsub-v3.1-80mas-f1500w_drz_rms_extrabkg.fits",
               "pattern": r"STDPSF_MIRI_F1500W_MJD\d+_GRID9_OS4", "fwhm": 0.49, "kernel_px": 6.0},
}
BAND = os.environ.get("INJ_BAND", "f770w")

ZP = 28.9                  # AB zero point of 10 nJy pixels (MINERVA mosaics)
COLOR_444_770 = 0.5        # m_F444W - m_F770W of every source: f770 = f444 * 10**(0.4 * 0.5)
FLUX_RATIO_770 = 10 ** (0.4 * COLOR_444_770)
PIX_HI = 0.04              # arcsec
PIX_LO = 0.08
SEED = 20261218 + int(os.environ.get("INJ_REAL", "0"))     # INJ_REAL: realization number (v4/rNN)


def setup_logging(name: str) -> logging.Logger:
    """INFO on screen, DEBUG to <OUT>/logs/<name>.log with the code version and command first."""
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(OUT / "logs" / f"{name}.log", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
    logging.captureWarnings(True)
    for noisy in ("matplotlib", "PIL", "numexpr"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger(name)
    log.info("command: %s; host %s; python %s", " ".join(sys.argv), platform.node(), platform.python_version())
    for repo in (HERE, Path.home() / "code" / "onecat-seg"):
        log.info("code %s: %s", repo.name, git_version(repo))
    return log


def git_version(repo: Path) -> str:
    """Commit of a checkout, '+' when its tree has changes."""
    try:
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def section_wcs_hi() -> WCS:
    """WCS of the 40 mas section."""
    from onecat.layout import section_wcs

    return section_wcs(FIELD, REGION)


def section_wcs_lo() -> WCS:
    """WCS of the 80 mas grid nested in the section: lo pixel (i, j) covers hi pixels (2i, 2i+1) x (2j, 2j+1)."""
    hi = section_wcs_hi()
    if hi.sip is not None:
        raise RuntimeError("section WCS has SIP terms; the nested grid below assumes a linear WCS")
    w = hi.deepcopy()
    w.wcs.crpix = (np.asarray(hi.wcs.crpix) + 0.5) / 2         # 1-based: lo pixel 1 is centered on hi pixel 1.5
    if w.wcs.has_cd():
        w.wcs.cd = hi.wcs.cd * 2
    else:
        w.wcs.cdelt = np.asarray(hi.wcs.cdelt) * 2
    w.pixel_shape = None
    w.wcs.set()
    a = np.array(w.pixel_to_world_values(0.0, 0.0))
    b = np.array(hi.pixel_to_world_values(0.5, 0.5))
    if np.max(np.abs(a - b)) * 3600 > 1e-4:
        raise RuntimeError(f"80 mas grid not nested in the 40 mas one: offset {(a - b) * 3600} arcsec")
    return w


def write_image(path: Path, data: np.ndarray, wcs: WCS, **cards: object) -> None:
    """float32 FITS image with the WCS and extra cards (10 nJy units)."""
    h = wcs.to_header()
    h["BUNIT"] = "10*nJy"
    h["ZP"] = (ZP, "AB zero point")
    for k, v in cards.items():
        h[k] = v
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, np.asarray(data, np.float32), h, overwrite=True)
