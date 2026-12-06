"""Absolute scale of PSF stamps from the JWST encircled-energy reference.

The sum of a PSF stamp is used as the fraction of a point source's light that
the stamp holds (``ee_psf_lo``, ``ee_psf_hi``), which converts fitted
amplitudes and aperture fluxes into totals. That is right only if the stamps
are on an absolute scale, and stpsf does not guarantee one. For MIRI below
13 micron stpsf builds the detector-scattering kernel (the cruciform) on the
PSF array and rescales the array to the sum it had before
(``stpsf.detectors.apply_miri_scattering``): a PSF computed on a small field
of view scatters less light and keeps all of it. Between an 11 and a
40 arcsec field the light inside 4 arcsec differs by 4% in F560W and 2.5% in
F770W; the shape inside the stamp is the same to four decimals.

The JWST flux calibration is defined together with the encircled-energy curves
of the CRDS aperture-correction reference files (for MIRI: Gordon et al. 2025,
AJ 169, 6, section 2.1). This module ties the stamps of a band to that curve
with one factor per band: the median stamp is made to hold the reference
encircled energy inside the largest radius the reference tabulates that fits
in the stamp. The shape of the stamps is not touched.

The reference is ``data/ee_reference.ecsv``, written by :func:`build_reference`
from the two CRDS files named in its header, where their origin is recorded::

    python -m mophongo.ee_anchor jwst_miri_apcorr_0014.fits jwst_nircam_apcorr_0005.fits
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import date
from functools import cache
from importlib import resources
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from photutils.aperture import CircularAperture

logger = logging.getLogger(__name__)

REFERENCE = "ee_reference.ecsv"
CRDS_URL = "https://jwst-crds.stsci.edu/unchecked_get/references/jwst/"
#: Native pixel scales (arcsec) that turn the pixel radii of the CRDS tables into angles.
PIXEL = {"MIRI": 0.11, "NIRCAM_SW": 0.031, "NIRCAM_LW": 0.063}
#: NIRCam bands shortward of this wavelength (in units of 10 nm, as in the band name) are short-wavelength.
NIRCAM_LW_FROM = 240
#: Reference radii holding at least this much light enter the comparison of shapes. Inside them the
#: curve is set by the core, which pixel size, drizzling and the broadening of the stamps change.
SHAPE_FROM = 0.7
#: Above these the pipeline warns: disagreement in shape at another reference radius, and a factor far from 1.
SHAPE_TOLERANCE = 0.02
SCALE_TOLERANCE = 0.10


@dataclass(frozen=True)
class EEAnchor:
    """How the stamps of one band compare with the encircled-energy reference.

    Attributes:
        instrument: ``"MIRI"`` or ``"NIRCAM"``.
        band: Filter name, upper case.
        radius: Anchor radius in arcsec, the largest reference radius inside the stamp.
        ee_ref: Reference encircled energy inside ``radius``.
        ee_stamp: Median over the stamps of their light inside ``radius``.
        scale: ``ee_ref / ee_stamp``, the factor that puts the stamps on the reference.
        scatter: Robust scatter of the stamps' light inside ``radius``, relative.
        n_stamps: Number of stamps measured.
        shape_radius: Other reference radius where the scaled stamps differ most from the reference, arcsec.
        shape_dev: That difference, (scaled stamp) / reference - 1; NaN without another radius.
        reference: The CRDS file the curve comes from.
    """

    instrument: str
    band: str
    radius: float
    ee_ref: float
    ee_stamp: float
    scale: float
    scatter: float
    n_stamps: int
    shape_radius: float
    shape_dev: float
    reference: str


@cache
def load_reference() -> Table:
    """The encircled-energy reference: instrument, band, radius (arcsec), ee."""
    with resources.as_file(resources.files("mophongo") / "data" / REFERENCE) as path:
        return Table.read(path, format="ascii.ecsv")


def reference_curve(instrument: str, band: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Reference radii (arcsec, ascending), encircled energies and source file of one band.

    Raises:
        KeyError: The reference has no curve for this band.
    """
    table = load_reference()
    rows = table[(table["instrument"] == instrument.upper()) & (table["band"] == band.upper())]
    if not len(rows):
        raise KeyError(
            f"no encircled-energy reference for {instrument} {band} in {REFERENCE}; "
            "rebuild it from a CRDS file that has the band, or set psf.ee_anchor to 'none'"
        )
    order = np.argsort(np.asarray(rows["radius"], dtype=float))
    source = table.meta["sources"][instrument.upper()]["crds_file"]
    return (np.asarray(rows["radius"], dtype=float)[order],
            np.asarray(rows["ee"], dtype=float)[order], str(source))


def band_from_pattern(pattern: str) -> tuple[str, str] | None:
    """Instrument and band named by a STDPSF grid pattern, or None if it is not a JWST grid.

    ``STDPSF_NRC.._F444W_MJD\\d+_GRID25_OS4`` gives ``("NIRCAM", "F444W")``; the
    ``STDPSF`` prefix is not required, as PSFFactory's prefix is configurable.
    """
    match = re.search(r"(?:^|_)(NRC|MIRI)[^_]*_(F\d{3,4}[A-Z]\d?)", pattern, flags=re.IGNORECASE)
    if match is None:
        return None
    return ("NIRCAM" if match.group(1).upper() == "NRC" else "MIRI"), match.group(2).upper()


def stamp_ee(stamps: np.ndarray, pscale: float, radii: np.ndarray) -> np.ndarray:
    """Light inside circles about the stamp center, with exact pixel overlap.

    Args:
        stamps: One stamp ``(ny, nx)`` or a cube ``(..., ny, nx)``; non-finite pixels count as zero.
        pscale: Stamp pixel scale in arcsec.
        radii: Circle radii in arcsec.

    Returns:
        Array ``(n_stamp, n_radius)``.
    """
    ny, nx = np.shape(stamps)[-2:]
    cube = np.nan_to_num(np.asarray(stamps, dtype=float)).reshape(-1, ny, nx)
    center = ((nx - 1) / 2.0, (ny - 1) / 2.0)          # the convention of psf._radius_image
    out = np.empty((len(cube), len(radii)))
    for k, radius in enumerate(radii):
        weights = CircularAperture(center, r=float(radius) / pscale).to_mask(method="exact").to_image((ny, nx))
        out[:, k] = np.tensordot(cube, weights, axes=([1, 2], [0, 1]))
    return out


def measure_anchor(stamps: np.ndarray, pscale: float, instrument: str, band: str) -> EEAnchor:
    """Compare PSF stamps with the reference curve of their band. The stamps are not changed.

    Args:
        stamps: Stamp or cube of stamps of one band, on any scale.
        pscale: Stamp pixel scale in arcsec.
        instrument: ``"MIRI"`` or ``"NIRCAM"``.
        band: Filter name.

    Raises:
        KeyError: The reference has no curve for the band.
        ValueError: No reference radius fits inside the stamp, or the stamps hold no light there.
    """
    radius, ee, source = reference_curve(instrument, band)
    ny, nx = np.shape(stamps)[-2:]
    r_max = 0.5 * min(ny, nx) * float(pscale)
    inside = radius <= r_max
    if not inside.any():
        raise ValueError(
            f"{instrument} {band}: the stamp ({r_max:.2f} arcsec to its edge) is smaller than the "
            f"smallest reference radius ({radius[0]:.2f} arcsec)"
        )
    k = int(np.flatnonzero(inside)[-1])
    use = np.flatnonzero(inside & ((ee >= SHAPE_FROM) | (np.arange(len(ee)) == k)))
    values = stamp_ee(stamps, pscale, radius[use])
    at_anchor = values[:, list(use).index(k)]
    ee_stamp = float(np.median(at_anchor))
    if not np.isfinite(ee_stamp) or ee_stamp <= 0.0:
        raise ValueError(f"{instrument} {band}: the stamps hold no light inside {radius[k]:.2f} arcsec")
    scale = float(ee[k] / ee_stamp)
    deviation = scale * np.median(values, axis=0) / ee[use] - 1.0
    deviation[list(use).index(k)] = 0.0
    worst = int(np.argmax(np.abs(deviation)))
    others = len(use) > 1
    return EEAnchor(
        instrument=instrument.upper(), band=band.upper(), radius=float(radius[k]), ee_ref=float(ee[k]),
        ee_stamp=ee_stamp, scale=scale,
        scatter=float(1.4826 * np.median(np.abs(at_anchor - ee_stamp)) / ee_stamp),
        n_stamps=len(at_anchor),
        shape_radius=float(radius[use][worst]) if others else float("nan"),
        shape_dev=float(deviation[worst]) if others else float("nan"),
        reference=source,
    )


def _source_meta(path: Path) -> dict[str, str]:
    """What a CRDS reference file says about itself, for the header of the reference table."""
    header = fits.getheader(path)
    return {
        "crds_file": path.name,
        "url": CRDS_URL + path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "delivered_as": str(header.get("FILENAME", "")),
        "reftype": str(header.get("REFTYPE", "")),
        "exp_type": str(header.get("EXP_TYPE", "")),
        "date": str(header.get("DATE", "")),
        "useafter": str(header.get("USEAFTER", "")),
        "pedigree": str(header.get("PEDIGREE", "")),
        "author": str(header.get("AUTHOR", "")),
        "description": str(header.get("DESCRIP", "")),
        "history": " ".join(str(line).strip() for line in header.get("HISTORY", []) if str(line).strip()),
    }


def build_reference(miri_apcorr: Path, nircam_apcorr: Path, out: Path | None = None) -> Table:
    """Write the encircled-energy reference from the CRDS aperture-correction files.

    Args:
        miri_apcorr: CRDS ``jwst_miri_apcorr_NNNN.fits`` (MIR_IMAGE).
        nircam_apcorr: CRDS ``jwst_nircam_apcorr_NNNN.fits`` (NRC_IMAGE).
        out: Where to write; default the package's ``data/ee_reference.ecsv``.

    Returns:
        The table: one row per instrument, band and tabulated radius.
    """
    rows: list[tuple[str, str, float, float]] = []
    miri = Table.read(miri_apcorr, hdu=1)
    for row in miri[np.char.strip(np.asarray(miri["subarray"], dtype=str)) == "FULL"]:
        rows.append(("MIRI", str(row["filter"]).strip().upper(),
                     float(row["radius"]) * PIXEL["MIRI"], float(row["eefraction"])))
    for row in Table.read(nircam_apcorr, hdu=1):
        element, pupil = str(row["filter"]).strip().upper(), str(row["pupil"]).strip().upper()
        band = element if pupil == "CLEAR" else pupil          # the pupil-wheel filters
        channel = "NIRCAM_LW" if int(band[1:4]) >= NIRCAM_LW_FROM else "NIRCAM_SW"
        rows.append(("NIRCAM", band, float(row["radius"]) * PIXEL[channel], float(row["eefraction"])))
    table = Table(rows=rows, names=("instrument", "band", "radius", "ee"))
    table.sort(["instrument", "band", "radius"])
    table["radius"] = np.round(table["radius"], 6)
    table["radius"].unit = "arcsec"
    table["radius"].description = "aperture radius: the pixel radius of the CRDS table times the native pixel scale"
    table["ee"] = np.round(table["ee"], 6)
    table["ee"].description = ("fraction of a point source's light inside the radius "
                               "(EEFRACTION of the CRDS table; the total is the light out to infinity)")
    table.meta = {
        "content": "Encircled energy of a point source against aperture radius, JWST imaging, per band.",
        "use": ("mophongo ties its PSF stamps to these curves (mophongo.ee_anchor, psf.ee_anchor = 'crds'). "
                "The JWST flux calibration is defined with them: a calibrated point-source flux is the "
                "aperture flux times the aperture correction of the same file."),
        "sources": {"MIRI": _source_meta(Path(miri_apcorr)), "NIRCAM": _source_meta(Path(nircam_apcorr))},
        "selection": {"MIRI": "rows with SUBARRAY = FULL",
                      "NIRCAM": "every FILTER and PUPIL pair; the band is the pupil element where PUPIL is not CLEAR"},
        "pixel_scale_arcsec": dict(PIXEL),
        "literature": ("MIRI: Gordon et al. 2025, AJ 169, 6 (arXiv:2409.10443), section 2.1: the calibration "
                       "factor is defined with these aperture corrections. NIRCam: see 'history' of the source."),
        "made_by": "mophongo.ee_anchor.build_reference",
        "made_on": date.today().isoformat(),
    }
    if out is None:
        out = Path(__file__).resolve().parent / "data" / REFERENCE
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write(out, format="ascii.ecsv", overwrite=True)
    logger.info("wrote %s: %d rows, %d MIRI and %d NIRCam bands", out, len(table),
                len(set(table["band"][table["instrument"] == "MIRI"])),
                len(set(table["band"][table["instrument"] == "NIRCAM"])))
    return table


def main(argv: list[str] | None = None) -> None:
    """Command line: rebuild the reference table from two CRDS files."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("miri_apcorr", type=Path, help="CRDS jwst_miri_apcorr_NNNN.fits")
    parser.add_argument("nircam_apcorr", type=Path, help="CRDS jwst_nircam_apcorr_NNNN.fits")
    parser.add_argument("--out", type=Path, default=None, help="output file (default: the package's copy)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_reference(args.miri_apcorr, args.nircam_apcorr, args.out)


if __name__ == "__main__":
    main()
