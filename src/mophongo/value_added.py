"""mMIRI: mophongo MIRI photometry added to a NIRCam SUPER catalog.

The value-added catalog is the NIRCam catalog, row for row, with per MIRI band

    f_<band>   total flux in the catalog's unit (mophongo ``ap_flux_est3``)
    e_<band>   its 1 sigma error (``ap_err_est3``)
    w_<band>   weight at the source over the 99th percentile of the weight map

placed after the last NIRCam band, and one flag column per band at the end
(``miri_flag_<band>``, bits below). ``ap_flux_est3`` is the template-fit model
flux in the measurement aperture, corrected to the catalog aperture at the
detection-band PSF and to total with the catalog's own aperture-to-total, plus
the residual in the aperture: a total on the convention of every other ``f_``
column, so colors against them are aperture-matched (``docs/TOTAL_CORRECTIONS.md``).

The base is the NIRCam catalog. Where only a catalog with MIRI aperture
photometry exists (MINERVA ``_wMIRI``, Y. Asada), its MIRI ``f_``, ``e_`` and
``w_`` columns are kept as ``f_aper_<band>``, ``e_aper_<band>`` and
``w_aper_<band>`` (:func:`rename_aperture_columns`).

The survey scripts supply paths, the pixel mapping and the header
(UNCOVER ``catalogs/make_miri_catalog.py``, ``examples/minerva/make_mmiri_catalog.py``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Column, MaskedColumn, Table

from .pipeline import WEIGHT_KINDS, ivar_from_rms

logger = logging.getLogger(__name__)

#: Bits of ``miri_flag_<band>``.
FLAG_ASTROMETRY = 1        # scene astrometry flagged (``flag_astrom``)
FLAG_SATURATED = 2         # saturated template (``FLAG_SATURATED_TMPL``)
FLAG_NO_COUNTERPART = 4    # detected in the band, reference band measured with S/N < FAINT
FLAG_NO_REFERENCE = 8      # detected in the band, the catalog has no reference-band measurement
#: A MIRI detection above DETECTED sigma on a source below FAINT sigma in the
#: reference band (F444W) is not that source's light: F444W is 3 magnitudes or
#: more deeper than any MIRI band, and the template of an undetected source is noise.
DETECTED, FAINT = 5.0, 5.0
#: Half size of the weight box: 9 x 9 pixels, as aperpy.
BOX = 4
#: Fit-table header cards carried into the catalog meta.
META_CARDS = ("TABVER", "PHOTVER", "PHOTCFG", "EEANC1", "EESCL1", "EEANC0", "EESCL0")


@dataclass
class BandColumns:
    """The three catalog columns and the flag of one MIRI band, on the catalog's rows."""

    flux: np.ndarray
    err: np.ndarray
    weight: np.ndarray
    flag: np.ndarray
    meta: dict[str, object] = field(default_factory=dict)


def _floats(tab: Table, name: str) -> np.ndarray:
    """A column as floats, masked entries as NaN."""
    return np.asarray(np.ma.filled(tab[name].astype(float), np.nan))


def relative_weight(wht: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean positive weight in a 9 x 9 box at each pixel (x, y), over the map's 99th percentile.

    The definition of the SUPER catalogs' ``w_`` columns, so that every ``w_``
    column of a catalog means the same thing: the inverse variance (1/err**2) at
    the source relative to the map's maximum, taken as its 99th percentile
    (aperpy ``SRC_MEDWHT / MAX_WHT``; despite its name, aperpy stores the box
    *mean* in ``SRC_MEDWHT``, source_extract.py). Values slightly above 1 occur
    in the SUPER catalogs too. Zero where the box holds no positive weight or the
    position is not finite; NaN where the pixel is off the map. Non-finite pixels
    of the map (inf, NaN) are ignored, in the box and in the percentile.
    """
    top = float(np.percentile(wht[np.isfinite(wht) & (wht > 0)], 99))
    out = np.zeros(len(x))
    ny, nx = wht.shape
    for i, (xi, yi) in enumerate(zip(x, y)):
        if not (np.isfinite(xi) and np.isfinite(yi)):
            continue
        ix, iy = int(xi), int(yi)
        if not (0 <= ix < nx and 0 <= iy < ny):
            # off the map: no weight there to report (a negative slice stop
            # would otherwise wrap round to nearly the whole map)
            out[i] = np.nan
            continue
        box = wht[max(iy - BOX, 0):min(iy + BOX + 1, ny), max(ix - BOX, 0):min(ix + BOX + 1, nx)]
        box = box[np.isfinite(box) & (box > 0)]
        if box.size:
            out[i] = float(np.mean(box)) / top
    return out


def band_columns(
    base: Table,
    fit_table: Path,
    wht_path: Path,
    x_lo: np.ndarray,
    y_lo: np.ndarray,
    ref_band: str = "f444w",
    unmeasured_as_faint: bool = False,
    wht_kind: str = "ivar",
) -> BandColumns:
    """The mophongo columns of one band, on the rows of ``base``.

    Args:
        base: NIRCam catalog; its ``id`` ties the rows to the fit table.
        fit_table: The band's ``<name>_fit_table.fits`` (fitted band index 1).
        wht_path: The band's weight map, as fitted (the config's ``wht_lo``; see ``wht_kind``).
        x_lo, y_lo: Pixel of each ``base`` row on the weight map (0-indexed,
            rounded to the nearest pixel here).
        ref_band: Detection-side band whose catalog S/N decides bits 4 and 8.
        unmeasured_as_faint: Set bit 4, not 8, where ``ref_band`` is not
            measured (UNCOVER MIRI v0.1 did).
        wht_kind: What ``wht_path`` holds, as the run config's ``wht_lo_kind``:
            ``"ivar"`` (a weight map) or ``"rms"`` (a noise map, read as 1/rms**2
            with ``pipeline.ivar_from_rms``, as the fit read it).
    """
    with fits.open(fit_table) as hdul:
        header = hdul[1].header
        fit = Table(hdul[1].data)
    need = [c for c in ("id", "ap_flux_est3_1", "ap_err_est3_1", "flag_astrom_1") if c not in fit.colnames]
    if need:
        raise ValueError(f"{fit_table.name} has no {', '.join(need)}: tables from before the est3 "
                         "fixes (2026-12) get them from a photometry pass (the phot step)")
    row = {int(i): k for k, i in enumerate(base["id"])}
    missing = [int(i) for i in fit["id"] if int(i) not in row]
    if missing:
        raise ValueError(f"{fit_table.name}: {len(missing)} ids not in the catalog, e.g. {missing[:3]}")
    idx = np.array([row[int(i)] for i in fit["id"]], dtype=int)
    n = len(base)
    flux, err = np.full(n, np.nan), np.full(n, np.nan)
    flag = np.zeros(n, dtype=np.int16)
    flux[idx] = _floats(fit, "ap_flux_est3_1")
    err[idx] = _floats(fit, "ap_err_est3_1")
    # a flux without an error, or the reverse, is not a measurement
    bad = ~(np.isfinite(flux) & np.isfinite(err) & (err > 0))
    flux[bad] = err[bad] = np.nan
    bits = np.zeros(len(fit), dtype=np.int16)
    bits[_floats(fit, "flag_astrom_1") != 0] |= FLAG_ASTROMETRY
    if "FLAG_SATURATED_TMPL" in fit.colnames:
        bits[_floats(fit, "FLAG_SATURATED_TMPL") != 0] |= FLAG_SATURATED
    flag[idx] = bits
    flag[bad] = 0
    fref, eref = _floats(base, f"f_{ref_band}"), _floats(base, f"e_{ref_band}")
    measured = np.isfinite(fref) & np.isfinite(eref) & (eref > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        detected = flux / err > DETECTED
        faint = measured & ~(fref / eref >= FAINT)
    if unmeasured_as_faint:
        orphan, unmeasured = detected & (faint | ~measured), np.zeros(n, dtype=bool)
    else:
        orphan, unmeasured = detected & faint, detected & ~measured
    flag[orphan] |= FLAG_NO_COUNTERPART
    flag[unmeasured] |= FLAG_NO_REFERENCE

    if wht_kind not in WEIGHT_KINDS:
        raise ValueError(f"wht_kind must be one of {WEIGHT_KINDS}, not {wht_kind!r}")
    wht = fits.getdata(wht_path).astype(np.float32)
    if wht_kind == "rms":
        wht = ivar_from_rms(wht)
    weight = relative_weight(wht, np.rint(x_lo), np.rint(y_lo))
    meta = {key: header[key] for key in META_CARDS if key in header}
    with np.errstate(invalid="ignore", divide="ignore"):
        snr5 = int(np.nansum(flux / err > 5))
    logger.info("%s: %d fitted, %d with a flux, %d with S/N > 5 (%d of them faint in %s, %d without "
                "a %s measurement), %d flagged; table version %s, code %s, PSF scale %s (factor %s)",
                fit_table.name, len(fit), int(np.isfinite(flux).sum()), snr5, int(orphan.sum()),
                ref_band.upper(), int(unmeasured.sum()), ref_band.upper(), int((flag != 0).sum()),
                meta.get("TABVER", "?"), meta.get("PHOTVER", "?"), meta.get("EEANC1", "stpsf grids"),
                meta.get("EESCL1", 1.0))
    return BandColumns(flux=flux, err=err, weight=weight, flag=flag, meta=meta)


def rename_aperture_columns(tab: Table, bands: list[str]) -> list[str]:
    """Keep MIRI aperture photometry already in ``tab`` as ``f_aper_``, ``e_aper_``, ``w_aper_``.

    Returns the new names. A catalog without MIRI columns is left alone.
    """
    renamed = []
    for band in bands:
        for prefix in ("f", "e", "w"):
            old = f"{prefix}_{band}"
            if old in tab.colnames:
                tab.rename_column(old, f"{prefix}_aper_{band}")
                renamed.append(f"{prefix}_aper_{band}")
    if renamed:
        logger.info("MIRI aperture photometry of the input catalog kept as %s", ", ".join(renamed))
    return renamed


def after_last_band(tab: Table) -> str:
    """The column after which the MIRI bands go: the last column of the last band with a ``w_`` column.

    UNCOVER v5.4.1: ``w_f480m``; MINERVA: ``t_f480m``.
    """
    import re

    bands = [c[2:] for c in tab.colnames if re.fullmatch(r"w_f\d+\w*", c)]
    if not bands:
        raise ValueError("no w_<band> column to place the MIRI bands after")
    last = bands[-1]
    return [c for c in tab.colnames if c.endswith(f"_{last}")][-1]


def add_band_columns(base: Table, bands: dict[str, BandColumns], unit: str,
                     after: str | None = None) -> Table:
    """A copy of ``base`` with ``f_``, ``e_``, ``w_`` per band after ``after`` and the flags at the end.

    The new flux columns take the dtype of ``base["f_<first band of after>"]``
    where there is one, else float32.

    Args:
        base: NIRCam catalog (MIRI columns renamed already, if any).
        bands: Band name -> its columns, in catalog order.
        unit: Unit of the flux columns, the catalog's (``"10 nJy"``).
        after: Column after which the bands go; default :func:`after_last_band`.
    """
    out = base.copy()
    after = after or after_last_band(out)
    position = out.colnames.index(after) + 1
    dtype = out["f_f444w"].dtype if "f_f444w" in out.colnames else np.float32
    flags = []
    for band, b in bands.items():
        for prefix, values, column_unit in (("f", b.flux, unit), ("e", b.err, unit), ("w", b.weight, None)):
            name = f"{prefix}_{band}"
            if name in out.colnames:
                raise ValueError(f"{name} is already in the catalog; rename_aperture_columns first")
            out.add_column(MaskedColumn(values, name=name, unit=column_unit, mask=~np.isfinite(values),
                                        dtype=dtype), index=position)
            position += 1
        flags.append(Column(b.flag, name=f"miri_flag_{band}"))
    out.add_columns(flags)
    return out


def anchor_meta(bands: dict[str, BandColumns]) -> dict[str, tuple[object, str]]:
    """Header cards on the PSF scale of the bands (``psf.ee_anchor``), for the catalog meta."""
    meta: dict[str, tuple[object, str]] = {}
    anchors = {str(b.meta.get("EEANC1", "none")) for b in bands.values()}
    meta["MIRIPSF"] = ("CRDS encircled energy" if anchors == {"crds"} else
                       "stpsf grids" if anchors == {"none"} else "mixed", "scale of the MIRI PSF stamps")
    for band, b in bands.items():
        if "EESCL1" in b.meta:
            meta[f"EES{band[1:].upper()}"] = (float(b.meta["EESCL1"]), f"{band.upper()} PSF stamp scale factor")
    scales0 = [b.meta["EESCL0"] for b in bands.values() if "EESCL0" in b.meta]
    if scales0:
        meta["EESF444W"] = (float(scales0[0]), "F444W PSF stamp scale factor")
    codes = sorted({str(b.meta.get("PHOTVER", "?")) for b in bands.values()})
    meta["MIRICODE"] = (", ".join(codes)[:60], "mophongo that wrote the MIRI photometry")
    return meta
