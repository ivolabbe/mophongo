"""SED overview pages and single-source summary pages of a MIRI-added catalog.

Ported from the UNCOVER MIRI diagnostics (``eazy/diagnostics.py`` and
``objects/v2/``). A catalog here is an mMIRI catalog (:mod:`mophongo.value_added`):
a NIRCam SUPER catalog, row for row, with ``f_``/``e_<band>`` of the MIRI bands
and ``miri_flag_<band>``, fluxes in units of AB zeropoint :data:`ZP`.

* :func:`select_classes`: catalog ids per source class (stars, red from F444W to
  F770W, z > 9, little red dots, high redshift, quiescent).
* :func:`extract_fits`: the EAZY fits of those sources from one or more
  ``.eazypy.h5`` runs, as a picklable dict, so pages render without eazy-py.
* :func:`overview_page`: one page of SED panels per class.
* :func:`cut_stamps` and :func:`fetch_cutout`: image stamps, from local mosaics
  and from the DJA cutout service.
* :func:`summary_page`: one page per source: facts, the SED in f_nu and in
  f_lambda with both fits, p(z), color images, segmentation map, the image
  mophongo fitted with its model and residual, and a stamp of every band.
* :func:`photoz_comparison` and :func:`residual_stats`: run-level diagnostics.

Stamp files are ``<kind>_<id>_<band>.fits`` in one directory, with these kinds:
``dja`` (HST and NIRCam from DJA), ``miri_sci`` (MIRI as observed), the image
mophongo fitted where that differs (UNCOVER ``miri_bcgsub``), ``miri_resid``
(the mophongo residual on the MIRI grid) and ``seg`` (the segmentation map, band
``lw``, the name of the UNCOVER detection image; kept so that UNCOVER stamp
directories read as they are).

Survey paths and run labels come from the caller (``examples/sed_pages.py``,
for any aperpy NIRCam catalog with mophongo MIRI columns). eazy-py, reproject
and requests are imported inside the functions that need them.
"""
from __future__ import annotations

import contextlib
import logging
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.table import Table
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.axes import Axes
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from mophongo.photoz import MIRI_FILTERS, rest_colors, uvj_class
from mophongo.value_added import FLAG_ASTROMETRY, FLAG_NO_COUNTERPART, FLAG_NO_REFERENCE, FLAG_SATURATED

logger = logging.getLogger(__name__)

#: AB zeropoint of the catalog fluxes (UNCOVER and MINERVA: 10 nJy units).
ZP = 28.9
#: Catalog fluxes at or below this are "not observed" (EAZY ``NOT_OBS_THRESHOLD``).
NOT_OBSERVED = -90.0
#: The MIRI band of the star, red and flag selections, and of the wide, model
#: and residual panels of the summary page.
REF_BAND = "f770w"
#: A MIRI detection: S/N above this in a band.
DETECTED = 5.0
#: Bits of ``miri_flag_<band>`` that say the MIRI flux is not the light of a
#: detected F444W source; the high-z and quiescent classes leave such sources out.
NOT_CLEAN = FLAG_NO_COUNTERPART | FLAG_NO_REFERENCE
#: ``miri_flag_<band>`` bits in words.
FLAG_WORDS = ((FLAG_ASTROMETRY, "astrometry flagged"), (FLAG_SATURATED, "saturated F444W template"),
              (FLAG_NO_COUNTERPART, "no F444W counterpart"), (FLAG_NO_REFERENCE, "no F444W measurement"))
#: Stars: ``flag_star = 1``, ``flux_radius`` below STAR_RADIUS arcsec, REF_BAND S/N
#: above STAR_SNR, and REF_BAND below STAR_FALL times F444W (a star falls by a
#: factor 3 from 4.4 to 7.7 micron; a source that stays flat is not one).
STAR_RADIUS, STAR_SNR, STAR_FALL = 0.5, 10.0, 0.6
#: Red: F444W - F770W above RED_COLOR (AB), F770W S/N above RED_SNR, z at least
#: RED_ZMIN (spectroscopic, else the release z_phot).
RED_COLOR, RED_SNR, RED_ZMIN = 1.0, 5.0, 1.0
#: z > 9: spectroscopic, or release z_phot above Z9 with z16 above Z9_Z16 and F444W S/N above Z9_SNR.
Z9, Z9_Z16, Z9_SNR = 9.0, 8.0, 5.0
#: High z: z_spec above HIGHZ, or no z_spec and HIGHZ < z_phot < HIGHZ_MAX in both runs.
HIGHZ, HIGHZ_MAX = 7.0, 12.0
#: Redshift bins of the quiescent class (UVJ-quiescent in the release run).
QUIESCENT_BINS = ((1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0))
#: A list LRD matches a catalog source within this many arcsec.
LRD_MATCH = 0.3
#: Source classes, in page order.
CLASSES = ("stars", "red", "red_flagged", "z9", "lrds", "highz", "quiescent")
#: The class of sources asked for by id that no selection class holds.
REQUESTED = "requested"
#: Stamp side of the summary page (arcsec), and the catalog aperture radius
#: drawn where the catalog has no ``use_aper`` (a diameter).
BOX, APER = 4.0, 0.16
#: Stamps are cut this much (arcsec) beyond BOX, so that a stamp centered off
#: the pixel grid still fills its frame (:func:`extent`).
MARGIN = 0.2
#: f_lambda in 1e-20 erg s-1 cm-2 A-1 of 1 microjansky at 1 micron (c / lambda^2, units folded in).
FLAM_PER_UJY = 29.9792458
#: Display resolution of the template SEDs on the summary page (lambda / FWHM of a Gaussian).
SED_RESOLUTION = 80.0
SED_YLABEL = {"fnu": "f_nu (microjansky)", "flam": "f_lambda (1e-20 erg s-1 cm-2 A-1)"}
#: DJA cutout service; NIRCam filters need the pupil (``f150w-clear``).
CUTOUT_URL = "https://grizli-cutout.herokuapp.com"
NIRCAM_FILTERS = frozenset({
    "f070w", "f090w", "f115w", "f140m", "f150w", "f150w2", "f162m", "f164n", "f182m", "f187n", "f200w", "f210m",
    "f212n", "f250m", "f277w", "f300m", "f322w2", "f323n", "f335m", "f356w", "f360m", "f405n", "f410m", "f430m",
    "f444w", "f460m", "f466n", "f470n", "f480m"})
#: A filter name (``f444w``, ``f850lp``, ``f150w2``), as against ``aper_f770w`` of a renamed column.
FILTER_NAME = re.compile(r"f\d+(w|m|n|lp|w2)")
#: NIRCam bands below this wavelength (micron) are short-wavelength (SW), the others long-wavelength (LW).
NIRCAM_SW_MAX = 2.4
#: HST bands with a stamp on the summary page: ACS only; WFC3 is not shown (Ivo, 2026-12-14).
ACS_FILTERS = frozenset({"f435w", "f475w", "f555w", "f606w", "f625w", "f775w", "f814w", "f850lp"})
#: Bands without a stamp on the summary page: F470N, the narrow band behind F444W (Ivo, 2026-12-14).
STAMP_SKIP = frozenset({"f470n"})
#: Inverse-variance stacks of the first stamp row: (name, stamp kind, bands). The LW stack is the band set of
#: :func:`coadd_snr` in the EGS selections (Ivo, 2026-12-14).
STACKS = (("SW", "dja", ("f070w", "f090w", "f115w", "f150w", "f200w")),
          ("LW", "dja", ("f277w", "f356w", "f444w")),
          ("MIRI", "miri_sci", ("f560w", "f770w", "f1000w")))

# chart colors (validated pair), inks and surface
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
#: MIRI photometry on the summary page SEDs (a darker step of ORANGE, which draws the fit with MIRI).
RUST = "#b2421a"


# --------------------------------------------------------------------------- catalog columns


def _floats(table: Table, name: str) -> np.ndarray:
    """A column as floats, masked entries as NaN."""
    return np.asarray(np.ma.filled(np.ma.asarray(table[name], dtype=float), np.nan))


def to_ujy(flux: np.ndarray | float, zp: float = ZP) -> np.ndarray | float:
    """Catalog flux at AB zeropoint ``zp`` in microjansky."""
    return flux * 10 ** (-0.4 * (zp - 23.9))


def fluxes(cat: Table, band: str) -> tuple[np.ndarray, np.ndarray]:
    """``f_<band>`` and ``e_<band>``, NaN where masked, not observed or without a positive error."""
    f, e = _floats(cat, f"f_{band}"), _floats(cat, f"e_{band}")
    bad = ~np.isfinite(f) | ~(f > NOT_OBSERVED) | ~(e > 0)
    return np.where(bad, np.nan, f), np.where(bad, np.nan, e)


def _value(table: Table, name: str, k: int) -> float:
    """One entry of a column as a float, masked as NaN."""
    return float(np.ma.filled(np.ma.asarray(table[name][k], dtype=float), np.nan))


def flux_at(cat: Table, band: str, k: int) -> tuple[float, float]:
    """``f_<band>`` and ``e_<band>`` of row ``k``, by the rules of :func:`fluxes`; NaN without the column."""
    if f"f_{band}" not in cat.colnames:
        return np.nan, np.nan
    f, e = _value(cat, f"f_{band}", k), _value(cat, f"e_{band}", k)
    if not (np.isfinite(f) and f > NOT_OBSERVED and e > 0):
        return np.nan, np.nan
    return f, e


def coadd_snr(cat: Table, bands: tuple[str, ...]) -> np.ndarray:
    """S/N of the inverse-variance weighted mean flux of ``bands``, per row.

    sum(f / e^2) / sqrt(sum(1 / e^2)) over the bands where the row has a flux (the rules of :func:`fluxes`);
    NaN where it has none. A band without columns is left out.
    """
    num, den = np.zeros(len(cat)), np.zeros(len(cat))
    for band in bands:
        if f"f_{band}" not in cat.colnames:
            continue
        f, e = fluxes(cat, band)
        ok = np.isfinite(f) & np.isfinite(e)
        num += np.where(ok, f / np.where(ok, e, 1) ** 2, 0)
        den += np.where(ok, 1 / np.where(ok, e, 1) ** 2, 0)
    return np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1)), np.nan)


def _short(band: str) -> str:
    """The number of a filter name, for stack labels (``f070w`` 70, ``f1000w`` 1000)."""
    return re.match(r"f0*(\d+)", band).group(1)


def micron(band: str) -> float:
    """Pivot wavelength of a filter from its name, roughly (``f444w`` 4.44, ``f1000w`` 10.0, ``f070w`` 0.70)."""
    return int(re.match(r"f(\d+)", band).group(1)) / 100


def miri_bands(cat: Table) -> tuple[str, ...]:
    """MIRI bands with an ``f_<band>`` column, in wavelength order."""
    return tuple(b for b in MIRI_FILTERS if f"f_{b}" in cat.colnames)


def band_groups(cat: Table) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """HST, NIRCam and MIRI bands with ``f_`` and ``e_`` columns; HST and NIRCam in catalog order."""
    bands = [c[2:] for c in cat.colnames
             if c.startswith("f_") and f"e_{c[2:]}" in cat.colnames and FILTER_NAME.fullmatch(c[2:])]
    return (tuple(b for b in bands if b not in NIRCAM_FILTERS and b not in MIRI_FILTERS),
            tuple(b for b in bands if b in NIRCAM_FILTERS), miri_bands(cat))


def miri_flag(cat: Table, band: str) -> np.ndarray:
    """``miri_flag_<band>`` as integers; zeros, with a warning, where the catalog has no flag column."""
    name = f"miri_flag_{band}"
    if name not in cat.colnames:
        logger.warning("%s: no column, taken as 0 (not an mMIRI catalog?)", name)
        return np.zeros(len(cat), dtype=int)
    return np.asarray(np.ma.filled(np.ma.asarray(cat[name]), 0)).astype(int)


def spec_redshifts(cat: Table) -> np.ndarray:
    """The catalog's ``z_spec`` where positive, NaN elsewhere."""
    z = _floats(cat, "z_spec")
    return np.where(z > 0, z, np.nan)


def uvj(zout: Table) -> np.ndarray:
    """UVJ class of a zout: its ``uvj_class`` column, else from ``restU``, ``restV``, ``restJ``."""
    if "uvj_class" in zout.colnames:
        return _floats(zout, "uvj_class")
    return uvj_class(*rest_colors(zout))


def _order(select: np.ndarray, key: np.ndarray) -> list[int]:
    """Rows where ``select``, by ``key`` from high to low (NaN last)."""
    rows = np.flatnonzero(select)
    return [int(i) for i in rows[np.argsort(-np.nan_to_num(key[rows], nan=-np.inf), kind="stable")]]


def _check_rows(cat: Table, **tables: Table) -> None:
    """Raise unless every table has the catalog's ids in the catalog's order."""
    ids = np.asarray(cat["id"]).astype(int)
    for name, table in tables.items():
        if not np.array_equal(np.asarray(table["id"]).astype(int), ids):
            raise ValueError(f"{name} is not in the catalog's row order")


# --------------------------------------------------------------------------- selection


@dataclass
class Quantities:
    """Per-row numbers of the class selections and of the panel notes.

    Attributes:
        z_spec: Spectroscopic redshift, NaN if none.
        z_new: z_phot of the new run (with MIRI).
        z_old: z_phot of the release run.
        snr: S/N per MIRI band, 0 where not measured.
        n_det: Number of MIRI bands with S/N above :data:`DETECTED`.
        flags: ``miri_flag_<band>`` per MIRI band.
        red_color: F444W - REF_BAND (AB); a lower limit where ``faint``.
        faint: F444W below 2 sigma: the color uses 2 sigma in F444W.
        in_miri: Measured in at least one MIRI band.
    """

    z_spec: np.ndarray
    z_new: np.ndarray
    z_old: np.ndarray
    snr: dict[str, np.ndarray]
    n_det: np.ndarray
    flags: dict[str, np.ndarray]
    red_color: np.ndarray
    faint: np.ndarray
    in_miri: np.ndarray


def quantities(cat: Table, zout: Table, zout_release: Table, z_spec: np.ndarray | None = None) -> Quantities:
    """The numbers :func:`select_classes` and :func:`panel_text` use, per catalog row.

    Args:
        cat: mMIRI catalog.
        zout: zout of the new run (with MIRI), in the catalog's row order.
        zout_release: zout of the release run, in the catalog's row order.
        z_spec: Spectroscopic redshift per row (NaN if none); default
            :func:`spec_redshifts` of the catalog.
    """
    _check_rows(cat, zout=zout, zout_release=zout_release)
    bands = miri_bands(cat)
    if REF_BAND not in bands:
        raise ValueError(f"the catalog has no f_{REF_BAND}: the classes are defined on it")
    measured = {b: fluxes(cat, b) for b in bands}
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = {b: np.nan_to_num(f / e) for b, (f, e) in measured.items()}
        f444, e444 = fluxes(cat, "f444w")
        faint = ~(f444 > 2 * e444)
        red_color = -2.5 * np.log10(np.where(faint, 2 * e444, f444) / measured[REF_BAND][0])
    return Quantities(
        z_spec=spec_redshifts(cat) if z_spec is None else np.asarray(z_spec, float),
        z_new=_floats(zout, "z_phot"), z_old=_floats(zout_release, "z_phot"), snr=snr,
        n_det=np.sum([snr[b] > DETECTED for b in bands], axis=0),
        flags={b: miri_flag(cat, b) for b in bands}, red_color=red_color, faint=faint,
        in_miri=np.any([np.isfinite(f) for f, _ in measured.values()], axis=0))


def select_classes(cat: Table, zout: Table, zout_release: Table, n: int | None = 5, lrds: Table | None = None,
                   z_spec: np.ndarray | None = None) -> dict[str, list[int]]:
    """Catalog ids per source class, the first ``n`` of each, in :data:`CLASSES` order.

    ``use_phot = 1`` below includes sources with the catalog's star flag, which also marks AGN.

    * ``stars``: ``flag_star = 1``, ``flux_radius < STAR_RADIUS`` arcsec, REF_BAND
      S/N above STAR_SNR and unflagged, REF_BAND below STAR_FALL times F444W; by
      REF_BAND S/N.
    * ``red``, ``red_flagged``: F444W - F770W above RED_COLOR, F770W S/N above
      RED_SNR, z (spectroscopic, else release z_phot) at least RED_ZMIN; F770W
      unflagged and flagged; by F770W S/N.
    * ``z9``: in the MIRI footprint; z_spec above Z9, or no z_spec,
      ``use_phot = 1``, release z_phot above Z9, z160 above Z9_Z16 and F444W S/N
      above Z9_SNR; by F444W flux.
    * ``lrds``: the sources of ``lrds`` (ra, dec in degrees) within LRD_MATCH
      arcsec of a catalog source measured in MIRI, in list order, each once;
      empty when ``lrds`` is None.
    * ``highz``: ``use_phot = 1``, detected in MIRI, no NOT_CLEAN
      bit in any band; z_spec above HIGHZ, or no z_spec and HIGHZ < z_phot <
      HIGHZ_MAX in both runs; by F444W flux.
    * ``quiescent``: as ``highz`` but UVJ-quiescent in the release run with z
      (spectroscopic, else release z_phot) in QUIESCENT_BINS; the brightest in
      F444W of each bin in turn, listed in bin order.

    Args:
        cat: mMIRI catalog (``id``, ``ra``, ``dec``, ``use_phot``, ``flag_star``,
            ``flux_radius`` in arcsec, ``f_``/``e_<band>``, ``miri_flag_<band>``).
        zout: zout of the new run, in the catalog's row order.
        zout_release: zout of the release run, in the catalog's row order
            (``z_phot``, ``z160``, and ``uvj_class`` or ``restU``/``restV``/``restJ``).
        n: Sources per class; None for all.
        lrds: Table of little red dots with ``ra`` and ``dec``, or None.
        z_spec: Spectroscopic redshift per row (NaN if none); default the
            catalog's ``z_spec`` where positive.

    Returns:
        Class -> catalog ``id`` values.
    """
    q = quantities(cat, zout, zout_release, z_spec)
    ids = np.asarray(cat["id"]).astype(int)
    # The star flag of a catalog also marks compact AGN and sets use_phot = 0 (UNCOVER 58453):
    # it keeps no source out of a class, and the page names it.
    star_flag = np.asarray(cat["flag_star"]) == 1
    use = (np.asarray(cat["use_phot"]) == 1) | star_flag
    f444 = fluxes(cat, "f444w")[0]
    f_ref = fluxes(cat, REF_BAND)[0]
    with np.errstate(invalid="ignore"):
        rows: dict[str, list[int]] = {}
        flagged_star = star_flag & (_floats(cat, "flux_radius") < STAR_RADIUS) \
            & (q.snr[REF_BAND] > STAR_SNR) & (q.flags[REF_BAND] == 0)
        rows["stars"] = _order(flagged_star & (f_ref < STAR_FALL * f444), q.snr[REF_BAND])

        z_ref = np.where(np.isfinite(q.z_spec), q.z_spec, q.z_old)
        red = (q.snr[REF_BAND] > RED_SNR) & (q.red_color > RED_COLOR) & (z_ref >= RED_ZMIN)
        rows["red"] = _order(red & (q.flags[REF_BAND] == 0), q.snr[REF_BAND])
        rows["red_flagged"] = _order(red & (q.flags[REF_BAND] > 0), q.snr[REF_BAND])

        has_z = np.isfinite(q.z_spec)
        snr444 = np.nan_to_num(f444 / fluxes(cat, "f444w")[1])
        z9 = q.in_miri & ((has_z & (q.z_spec > Z9)) | (
            ~has_z & use & (q.z_old > Z9) & (_floats(zout_release, "z160") > Z9_Z16) & (snr444 > Z9_SNR)))
        rows["z9"] = _order(z9, f444)

        rows["lrds"] = _match_lrds(cat, lrds, q.in_miri)

        clean = np.all([(q.flags[b] & NOT_CLEAN) == 0 for b in q.flags], axis=0)
        good = use & clean & (q.n_det > 0)
        highz = good & ((has_z & (q.z_spec > HIGHZ))
                        | (~has_z & (np.minimum(q.z_old, q.z_new) > HIGHZ)
                           & (np.maximum(q.z_old, q.z_new) < HIGHZ_MAX)))
        rows["highz"] = _order(highz, f444)

        quiescent = good & (uvj(zout_release) == 1)
        ranked = []          # (rank in its bin, bin, row): the brightest of each bin in turn
        for b, (lo, hi) in enumerate(QUIESCENT_BINS):
            in_bin = _order(quiescent & (z_ref >= lo) & (z_ref < hi), f444)
            ranked += [(r, b, i) for r, i in enumerate(in_bin)]
        rows["quiescent"] = [i for _, _, i in sorted(ranked)]

    for cls in CLASSES:
        logger.info("%-12s %6d sources", cls, len(rows[cls]))
    first = {cls: rows[cls][:n] for cls in CLASSES}
    in_bin_order = {i: (b, r) for r, b, i in ranked}
    first["quiescent"] = sorted(first["quiescent"], key=lambda i: in_bin_order[i])
    return {cls: [int(ids[i]) for i in first[cls]] for cls in CLASSES}


def _match_lrds(cat: Table, lrds: Table | None, in_miri: np.ndarray) -> list[int]:
    """Catalog rows of the ``lrds`` list measured in MIRI, in list order, each once."""
    if lrds is None:
        logger.info("no LRD list given: the lrds class is empty")
        return []
    c_cat = SkyCoord(_floats(cat, "ra") * u.deg, _floats(cat, "dec") * u.deg)
    c_lrd = SkyCoord(np.asarray(lrds["ra"], float) * u.deg, np.asarray(lrds["dec"], float) * u.deg)
    match, sep, _ = c_lrd.match_to_catalog_sky(c_cat)
    rows = [int(i) for i, s in zip(match, sep.arcsec) if s < LRD_MATCH and in_miri[i]]
    logger.info("LRDs: %d of %d listed match a catalog source measured in MIRI", len(rows), len(lrds))
    return list(dict.fromkeys(rows))


def class_title(cls: str) -> str:
    """What a class is, for the title of its overview page."""
    return {
        "stars": f"Stars (flag_star = 1, flux_radius < {STAR_RADIUS:g}\", {REF_BAND.upper()} S/N > {STAR_SNR:g}, "
                 f"{REF_BAND.upper()} < {STAR_FALL:g} F444W) by {REF_BAND.upper()} S/N: photometry only, no "
                 "stellar model",
        "red": f"F444W - F770W > {RED_COLOR:g} (AB), F770W S/N > {RED_SNR:g}, z > {RED_ZMIN:g} (spectroscopic, "
               "else release z_phot), no F770W flag, by F770W S/N. Gray: the run's EAZY fit; open circles: MIRI "
               "fluxes it left out",
        "red_flagged": f"F444W - F770W > {RED_COLOR:g} (AB), F770W S/N > {RED_SNR:g}, z > {RED_ZMIN:g} "
                       "(spectroscopic, else release z_phot), F770W flux flagged, by F770W S/N. Gray: the run's "
                       "EAZY fit; open circles: MIRI fluxes it left out",
        "z9": f"z > {Z9:g} (spectroscopic, or release z_phot > {Z9:g} with z16 > {Z9_Z16:g} and F444W S/N > "
              f"{Z9_SNR:g}) in the MIRI footprint, by F444W flux. Gray: EAZY with MIRI; dashed: release fit",
        "lrds": "Little red dots of the given list in the MIRI footprint, in list order, with the EAZY fit",
        "highz": f"z > {HIGHZ:g} (spectroscopic, or {HIGHZ:g} < z_phot < {HIGHZ_MAX:g} in both runs) detected in "
                 "MIRI, unflagged: the brightest in F444W, with the EAZY fit",
        "quiescent": f"Quiescent galaxies at {QUIESCENT_BINS[0][0]:g} < z < {QUIESCENT_BINS[-1][1]:g} (UVJ, "
                     "release run) detected in MIRI, unflagged: the brightest in F444W of each redshift bin "
                     "in turn, in order of bin, with the EAZY fit",
        REQUESTED: "Sources requested by id, in order of request, with the EAZY fit",
    }[cls]


def panel_text(cls: str, cat: Table, rows: list[int], q: Quantities) -> tuple[list[str], list[tuple[str, ...]]]:
    """Titles and in-panel notes of the overview panels of catalog ``rows`` of class ``cls``."""
    ids = np.asarray(cat["id"]).astype(int)
    prefix = {"stars": "star ", "lrds": "LRD "}.get(cls, "")
    f444 = fluxes(cat, "f444w")[0]
    f_ref = fluxes(cat, REF_BAND)[0]

    def redshifts(i: int) -> tuple[str, str]:
        if np.isfinite(q.z_spec[i]):
            return f"z_spec = {q.z_spec[i]:.3f}", f"z_phot = {q.z_new[i]:.2f} (release {q.z_old[i]:.2f})"
        return f"z_phot = {q.z_new[i]:.2f}", f"z_phot, release = {q.z_old[i]:.2f}"

    def flag_words(i: int) -> str:
        words = [text for bit, text in FLAG_WORDS if q.flags[REF_BAND][i] & bit]
        words += ["near a bCG"] if "flag_nearbcg" in cat.colnames and _floats(cat, "flag_nearbcg")[i] == 1 else []
        words += ["use_phot = 0"] if int(cat["use_phot"][i]) != 1 else []
        words += ["star flag"] if cls != "stars" and int(cat["flag_star"][i]) == 1 else []
        return ", ".join(words)

    notes: list[tuple[str, ...]] = []
    for i in rows:
        if cls == "stars":
            notes.append((f"{REF_BAND.upper()} / F444W = {f_ref[i] / f444[i]:.2f}",))
        elif cls in ("red", "red_flagged"):
            notes.append((*redshifts(i), f"F444W - F770W {'>' if q.faint[i] else '='} {q.red_color[i]:.2f}",
                          *textwrap.wrap(flag_words(i), 40)))
        elif cls == "z9":
            first = ((f"z_spec = {q.z_spec[i]:.3f}", f"z_phot release {q.z_old[i]:.2f}, with MIRI {q.z_new[i]:.2f}")
                     if np.isfinite(q.z_spec[i]) else
                     (f"z_phot, release = {q.z_old[i]:.2f}", f"z_phot, with MIRI = {q.z_new[i]:.2f}"))
            notes.append((*first, f"F444W {ZP - 2.5 * np.log10(f444[i]):.2f} AB"))
        else:
            notes.append(redshifts(i))
    return [f"{prefix}{ids[i]}" for i in rows], notes


def add_requested(chosen: dict[str, list[int]], ids: list[int]) -> dict[str, list[int]]:
    """``chosen`` (class -> ids) with each of ``ids`` that no class holds appended to class :data:`REQUESTED`."""
    known = {i for v in chosen.values() for i in v}
    out = {cls: list(v) for cls, v in chosen.items()}
    extra = [int(i) for i in ids if int(i) not in known]
    if extra:
        out[REQUESTED] = list(dict.fromkeys(out.get(REQUESTED, []) + extra))
    return out


def survey_name(catalog: Path) -> str:
    """Survey and field for page titles: the catalog file name up to its first underscore.

    ``MINERVA-UDS_n3.0_m3.1_v1.2.1_..._mMIRI_v0.1.fits`` gives ``"MINERVA UDS"``,
    ``UNCOVER_v5.5-setC_LW_SUPER_CATALOG_mMIRI_v0.5.fits`` gives ``"UNCOVER"``.
    """
    return Path(catalog).name.split("_")[0].replace("-", " ")


def band_configs(names: dict[Path, str], bands: tuple[str, ...]) -> dict[str, Path]:
    """The mophongo run config of each band, found by run name.

    The run of a band is named ``<field>_<band>`` (``uds_f770w``, ``a2744_f770w``);
    a run with anything after the band (``uds_f770w_trial``) is not it.

    Args:
        names: Config file -> its run name (``RunConfig.name``).
        bands: The bands wanted.

    Returns:
        Band -> config file, for the bands that have one.

    Raises:
        ValueError: Two configs are runs of one band.
    """
    out: dict[str, Path] = {}
    for path, name in names.items():
        band = name.rsplit("_", 1)[-1].lower()
        if band not in bands:
            continue
        if band in out:
            raise ValueError(f"{band}: two run configs, {out[band]} and {path}; give only one field's configs, "
                             "e.g. a glob such as <dir>/uds_*.json")
        out[band] = Path(path)
    return out


# --------------------------------------------------------------------------- EAZY fits


def load_run(h5: Path, workdir: Path) -> object:
    """An eazy-py ``PhotoZ`` object from a ``.eazypy.h5``.

    EAZY reads ``FILTER.RES.latest`` relative to the working directory, so the
    load runs in ``workdir`` (a run directory of :func:`mophongo.photoz.run`
    holds a link to it).
    """
    from .photoz import load_h5

    h5 = Path(h5).resolve()  # before the chdir: a relative h5 is relative to the caller's directory
    with contextlib.chdir(workdir):
        return load_h5(h5)


def fitted_photometry(ez: object, rows: int | slice = slice(None)) -> tuple[np.ndarray, np.ndarray]:
    """Flux and catalog error of ``rows`` on the scale EAZY fitted: catalog value times the run's zeropoint per band.

    ``ez.fnu`` and ``ez.efnu_orig`` are the catalog values; ``ez.fmodel`` and
    the output of ``ez.show_fit`` are on the corrected scale.
    """
    scale = np.asarray(ez.ext_redden) * np.asarray(ez.zp)
    return np.asarray(ez.fnu[rows]) * scale, np.asarray(ez.efnu_orig[rows]) * scale


def extract_run(ez: object, h5: Path, ids: list[int], z_spec: dict[int, float], workdir: Path) -> dict[int, dict]:
    """The fits of ``ids`` from one loaded EAZY run, as plain arrays (see :func:`extract_fits`)."""
    import h5py

    h5, workdir = Path(h5).resolve(), Path(workdir).resolve()
    row = {int(i): k for k, i in enumerate(np.asarray(ez.cat["id"]))}
    missing = [i for i in ids if int(i) not in row]
    if missing:
        raise KeyError(f"{Path(h5).name} has no fit of ids {missing}")
    scale = 10 ** (-0.4 * (float(ez.param["PRIOR_ABZP"]) - 23.9))         # catalog unit -> microjansky
    bands = [c[2:] for c in ez.flux_columns]
    out = {}
    with h5py.File(h5, "r") as f, contextlib.chdir(workdir):
        chi2 = f["fit/chi2_fit"]
        for sid in ids:
            k = row[int(sid)]
            data = ez.show_fit(k, id_is_idx=True, get_spec=True, show_fnu=1)
            unit = (1 * data["flux_unit"]).to_value(u.uJy)
            fnu, efnu = fitted_photometry(ez, k)
            c2 = np.asarray(chi2[k], float)
            p = np.exp(-0.5 * (c2 - np.nanmin(c2)))
            p /= np.trapezoid(p, ez.zgrid)
            fit = {"z": float(ez.zbest[k]), "chi2": float(np.nanmin(c2)), "nband": int(ez.ok_data[k].sum()),
                   "wave": np.asarray(data["templz"]) / 1e4, "flux": np.asarray(data["templf"]) * unit,
                   "model": np.asarray(data["model"]) * unit, "zgrid": np.asarray(ez.zgrid), "pz": p,
                   "band": bands, "pivot": np.asarray(ez.pivot) / 1e4, "fnu": fnu * scale,
                   "efnu": efnu * scale, "ok": np.asarray(ez.ok_data[k], bool)}
            zs = z_spec.get(int(sid))
            if zs is not None and np.isfinite(zs):
                fixed = ez.show_fit(k, id_is_idx=True, zshow=zs, get_spec=True, show_fnu=1)
                fit["fixed"] = {"z": float(zs), "wave": np.asarray(fixed["templz"]) / 1e4,
                                "flux": np.asarray(fixed["templf"]) * unit,
                                "model": np.asarray(fixed["model"]) * unit, "chi2": float(fixed["chi2"])}
            out[int(sid)] = fit
    return out


def extract_fits(h5: dict[str, Path], ids: list[int], z_spec: dict[int, float], workdir: Path) -> dict[int, dict]:
    """SED fits and p(z) of ``ids`` from EAZY runs, as a picklable dict.

    Args:
        h5: Label -> ``.eazypy.h5``, e.g. ``{"release": ..., "with MIRI": ...}``.
        ids: Catalog ids.
        z_spec: Spectroscopic redshift by id, for the sources that have one; each
            run is also fitted there (the pages draw only that fit).
        workdir: Directory holding ``FILTER.RES.latest`` (see :func:`load_run`).

    Returns:
        ``{id: {label: fit}}``. A fit holds ``z``, ``chi2`` (minimum), ``nband``
        (bands fitted), the template SED ``wave`` (micron) and ``flux``
        (microjansky), ``model`` (microjansky at the bands), ``zgrid`` and ``pz``
        (p(z) from chi2, no prior), the photometry the run fitted (``band``,
        ``pivot`` in micron, ``fnu``, ``efnu`` in microjansky with the run's
        zeropoints applied, :func:`fitted_photometry`, and ``ok``), and, with a
        z_spec, ``fixed``: ``z``, ``wave``, ``flux``, ``model``, ``chi2`` of the fit there.
    """
    out: dict[int, dict] = {int(i): {} for i in ids}
    for label, path in h5.items():
        ez = load_run(path, workdir)
        for sid, fit in extract_run(ez, path, ids, z_spec, workdir).items():
            out[sid][label] = fit
        logger.info("%s: %d fits from %s", label, len(ids), Path(path).name)
    return out


def shown_fit(fit: dict) -> tuple[dict, str]:
    """The fit a page draws, and where: at z_spec if the source has one, else at z_phot.

    Args:
        fit: One fit of :func:`extract_fits`.

    Returns:
        The fit (``wave``, ``flux``, ``model``, ``chi2`` and the rest of ``fit``)
        and its redshift as text, ``"at z_spec = 4.467"`` or ``"z = 4.66"``.
    """
    g = fit.get("fixed")
    if g is None:
        return fit, f"z = {fit['z']:.2f}"
    return {**fit, **g}, f"at z_spec = {g['z']:.3f}"


def catalog_miri(cat: Table, k: int, bands: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Catalog MIRI flux and error of row ``k`` in microjansky on ``bands``; NaN for the other bands."""
    pairs = np.array([flux_at(cat, b, k) if b in MIRI_FILTERS else (np.nan, np.nan) for b in bands],
                     float).reshape(-1, 2)
    return to_ujy(pairs[:, 0]), to_ujy(pairs[:, 1])


# --------------------------------------------------------------------------- overview pages


def style(ax: Axes) -> None:
    """Recessive axes and grid."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def overview_page(eazy_fits: dict[int, dict], ids: list[int], titles: list[str], notes: list[tuple[str, ...]],
                  path: Path, suptitle: str, left_out: dict[int, tuple[np.ndarray, np.ndarray]] | None = None, *,
                  label: str = "with MIRI", draw_fit: bool = True, overlay: str | None = None) -> None:
    """A page of SED panels, four to a row: photometry and the EAZY fit (at z_spec where there is one).

    Args:
        eazy_fits: :func:`extract_fits` output.
        ids: Catalog ids, one panel each.
        titles: Panel titles.
        notes: Lines written inside each panel, top left.
        path: Output PNG.
        suptitle: Page title.
        left_out: Catalog MIRI flux and error by id (microjansky, on the bands
            of ``label``); those the run did not fit are drawn as open circles.
        label: The fit whose photometry and template are drawn.
        draw_fit: False draws the photometry only (stars).
        overlay: Label of a second fit, drawn dashed, with its redshift in the panel.
    """
    if not ids:
        logger.info("%s: no sources, no page", Path(path).name)
        return
    ncol = 4
    nrow = int(np.ceil(len(ids) / ncol))
    fig = Figure(figsize=(4.1 * ncol, 3.0 * nrow), facecolor=SURFACE)
    axes = fig.subplots(nrow, ncol, squeeze=False)
    for ax, sid, title, note in zip(axes.flat, ids, titles, notes):
        style(ax)
        fit = eazy_fits[sid][label]
        wave, flux, err = fit["pivot"], fit["fnu"].copy(), fit["efnu"].copy()
        is_miri = np.array([b in MIRI_FILTERS for b in fit["band"]])
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = fit["ok"] & np.isfinite(flux) & (err > 0)
            if draw_fit:
                shown, where = shown_fit(fit)
                ax.plot(shown["wave"], shown["flux"], color=INK_2, linewidth=0.8, zorder=1, label=f"EAZY, {where}")
                ax.scatter(wave[ok], shown["model"][ok], s=22, facecolor="none", edgecolor=INK_2, linewidth=0.8,
                           zorder=2)
            if overlay is not None and overlay in eazy_fits[sid]:
                other, where = shown_fit(eazy_fits[sid][overlay])
                ax.plot(other["wave"], other["flux"], color=PURPLE, linewidth=0.9, linestyle=(0, (4, 2)),
                        zorder=1.5, label=f"{overlay}, {where}")
                if "fixed" not in eazy_fits[sid][overlay]:
                    note = (*note, f"{overlay}: z = {other['z']:.2f}")
                ax.legend(frameon=False, fontsize=6.5, labelcolor=INK_2, loc="lower right")
            for sel, color, name in ((ok & ~is_miri, BLUE, "HST, NIRCam"), (ok & is_miri, ORANGE, "MIRI")):
                det = sel & (flux / err > 2)
                ax.errorbar(wave[det], flux[det], err[det], fmt="o", color=color, markersize=4.5,
                            markeredgecolor=SURFACE, markeredgewidth=0.6, linewidth=1.0, zorder=3, label=name)
                lim = sel & ~det
                ax.scatter(wave[lim], np.clip(flux[lim], 0, None) + 2 * err[lim], marker="v", s=22, color=color,
                           alpha=0.55, zorder=3)
            if left_out is not None and sid in left_out:
                lo_f, lo_e = left_out[sid]
                out = is_miri & ~ok & np.isfinite(lo_f) & (lo_e > 0)
                flux, err = np.where(out, lo_f, flux), np.where(out, lo_e, err)
                det = out & (flux / err > 2)
                ax.errorbar(wave[det], flux[det], err[det], fmt="o", color=ORANGE, markersize=4.5,
                            markerfacecolor=SURFACE, markeredgewidth=1.0, linewidth=1.0, zorder=3)
                ok = ok | out
            pos = flux[ok & (flux / err > 2)]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.35, 30)
        if pos.size:
            # room above the data for the lines of text; a star's SED peaks right under them
            n_lines = sum(bool(line) for line in note)
            top = 6 if not draw_fit else 3 * 2.5 ** max(n_lines - 2, 0)
            ax.set_ylim(max(pos.min() * 0.3, pos.max() * 1e-4), pos.max() * top)
        ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.text(0.04, 0.95, "\n".join(line for line in note if line), transform=ax.transAxes, va="top",
                ha="left", fontsize=8.5, color=INK, linespacing=1.35, zorder=5,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.85, "pad": 2.0}).set_in_layout(False)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.supxlabel("observed wavelength (micron)", color=INK_2, fontsize=10)
    fig.supylabel("flux density, run zeropoints applied (microjansky)", color=INK_2, fontsize=10)
    fig.suptitle("\n".join(textwrap.wrap(suptitle, 165)), color=INK, fontsize=11.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.97))
    fig.savefig(path, dpi=140, facecolor=SURFACE)


# --------------------------------------------------------------------------- run diagnostics


def nmad(dz: np.ndarray) -> float:
    """Normalized median absolute deviation."""
    return float(1.4826 * np.median(np.abs(dz - np.median(dz))))


def photoz_stats(z_phot: np.ndarray, z_spec: np.ndarray) -> tuple[int, float, float]:
    """Number, NMAD of dz/(1+z) and the fraction beyond 0.15."""
    dz = (z_phot - z_spec) / (1 + z_spec)
    return len(dz), nmad(dz), float(np.mean(np.abs(dz) > 0.15))


def photoz_comparison(q: Quantities, use: np.ndarray, path: Path) -> list[str]:
    """Redshifts with MIRI against the release run and against z_spec, for sources detected in MIRI.

    Writes ``path`` (three panels) and returns the numbers as Markdown lines.
    """
    z_new, z_old, z_spec, det = q.z_new, q.z_old, q.z_spec, q.n_det > 0
    fig = Figure(figsize=(15, 4.9), facecolor=SURFACE)
    axes = fig.subplots(1, 3)
    sel = use & det & (z_new > 0) & (z_old > 0)
    edge = use & det & (z_new < 0) & (z_old > 0)
    ax = axes[0]
    style(ax)
    ax.scatter(z_old[sel], z_new[sel], s=5, color=BLUE, alpha=0.5, linewidth=0)
    ax.plot([0, 12], [0, 12], color=INK_2, linewidth=0.8)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.set_xlabel("z_phot, release", color=INK_2)
    ax.set_ylabel("z_phot, with MIRI", color=INK_2)
    dz = (z_new[sel] - z_old[sel]) / (1 + z_old[sel])
    moved = float(np.mean(np.abs(dz) > 0.15)) if sel.any() else np.nan
    ax.set_title(f"{sel.sum()} sources with a MIRI detection: {100 * moved:.1f}% move by more than 0.15 (1 + z)",
                 fontsize=9.5, color=INK, loc="left")
    lines = ["## Redshifts", "",
             f"- Sources with a MIRI detection (S/N > {DETECTED:g}, use_phot = 1): {sel.sum()}. Median |dz|/(1+z) "
             f"against the release run {np.median(np.abs(dz)) if sel.any() else np.nan:.4f}; {100 * moved:.1f}% "
             f"move by more than 0.15. A further {int(edge.sum())} that had a redshift in the release are now "
             "best fitted below z = 0 (z_phot < 0).", "",
             "| sample with a spectroscopic redshift | n | NMAD, release | outliers, release | NMAD, with MIRI | "
             "outliers, with MIRI |", "|---|---|---|---|---|---|"]
    spec = use & np.isfinite(z_spec) & (z_new > 0) & (z_old > 0)
    for ax, zp, label, color in ((axes[1], z_old, "release", BLUE), (axes[2], z_new, "with MIRI", ORANGE)):
        style(ax)
        s = spec & det
        ax.scatter(z_spec[s], zp[s], s=12, color=color, alpha=0.8, linewidth=0)
        ax.plot([0, 10], [0, 10], color=INK_2, linewidth=0.8)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        if s.any():
            n, sig, eta = photoz_stats(zp[s], z_spec[s])
            ax.set_title(f"{label}: n = {n}, NMAD {sig:.3f}, outliers {100 * eta:.1f}%", fontsize=9.5, color=INK,
                         loc="left")
        ax.set_xlabel("z_spec", color=INK_2)
        ax.set_ylabel("z_phot", color=INK_2)
    for name, s in (("MIRI detection", spec & det), ("no MIRI detection", spec & ~det),
                    ("MIRI detection, z_spec > 3", spec & det & (z_spec > 3))):
        if s.sum() < 5:
            continue
        a, b = photoz_stats(z_old[s], z_spec[s]), photoz_stats(z_new[s], z_spec[s])
        lines.append(f"| {name} | {a[0]} | {a[1]:.3f} | {100 * a[2]:.1f}% | {b[1]:.3f} | {100 * b[2]:.1f}% |")
    fig.suptitle("Photometric redshifts with the MIRI bands added (sources detected in MIRI)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    return lines


def residual_stats(fnu: np.ndarray, efnu: np.ndarray, fmodel: np.ndarray, ok: np.ndarray, bands: list[str],
                   use: np.ndarray, snr_min: float = 10.0) -> Table:
    """Observed over best-fit model flux per band, MIRI and F356W, F444W (:func:`fitted_photometry`, ``ez.fmodel``).

    Rows with ``use``, the band fitted, S/N above ``snr_min`` and a positive
    model; bands with fewer than five such sources are left out.

    Returns:
        Table of ``band``, ``n``, ``median``, ``p16``, ``p84``, ``miri``.
    """
    rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, band in enumerate(bands):
            if not (band in MIRI_FILTERS or band in ("f356w", "f444w")):
                continue
            s = use & ok[:, j] & (fnu[:, j] / efnu[:, j] > snr_min) & (fmodel[:, j] > 0)
            if s.sum() < 5:
                continue
            lo, med, hi = np.percentile(fnu[s, j] / fmodel[s, j], [16, 50, 84])
            rows.append((band, int(s.sum()), med, lo, hi, band in MIRI_FILTERS))
    return Table(rows=rows, names=("band", "n", "median", "p16", "p84", "miri"),
                 dtype=(str, int, float, float, float, bool))


def residual_page(stats: Table, path: Path) -> list[str]:
    """Plot of :func:`residual_stats` to ``path``; returns its Markdown table."""
    fig = Figure(figsize=(9, 4.6), facecolor=SURFACE)
    ax = fig.subplots()
    style(ax)
    lines = ["| band | n | median | 16th to 84th percentile |", "|---|---|---|---|"]
    for k, row in enumerate(stats):
        color = ORANGE if row["miri"] else BLUE
        ax.plot([k, k], [row["p16"], row["p84"]], color=color, linewidth=2.0, solid_capstyle="round")
        ax.scatter([k], [row["median"]], s=60, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.annotate(f"{row['median']:.2f}\nn={row['n']}", (k, row["p84"]), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=8, color=INK_2)
        lines.append(f"| {row['band']} | {row['n']} | {row['median']:.3f} | {row['p16']:.2f} to {row['p84']:.2f} |")
    ax.axhline(1.0, color=INK_2, linewidth=0.9)
    ax.set_xticks(range(len(stats)), [str(b).upper() for b in stats["band"]])
    ax.set_ylim(0.4, 1.9)
    ax.set_ylabel("observed / best-fit model flux", color=INK_2)
    ax.set_title("Median and 16th to 84th percentile, sources with S/N > 10 in the band", fontsize=10, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    return lines


# --------------------------------------------------------------------------- stamps


def image_hdu(hdul: fits.HDUList) -> fits.ImageHDU | fits.PrimaryHDU:
    """The first 2-D image HDU."""
    for hdu in hdul:
        if int(hdu.header.get("NAXIS", 0)) == 2:
            return hdu
    raise ValueError(f"no 2-D image HDU in {hdul.filename()}")


def cut_stamps(mosaic: Path, kind: str, band: str, positions: dict[str, tuple[float, float]], out_dir: Path,
               half: float = 10.0, bin2: bool = False) -> list[Path]:
    """Stamps ``<out_dir>/<kind>_<name>_<band>.fits`` of every position, from an uncompressed mosaic.

    The mosaic is memory-mapped; a stamp that runs off its edge is NaN there.
    Each stamp carries the mosaic's WCS shifted to its first pixel. Existing
    stamps are kept.

    Args:
        mosaic: FITS image (the first 2-D HDU is read).
        kind: Stamp kind, the first part of the file name.
        band: Band, the last part of the file name.
        positions: Name -> (RA, Dec) in degrees of the stamp centers.
        out_dir: Output directory (created).
        half: Half-width in arcsec, on the output grid.
        bin2: Sum 2 x 2 blocks, for a mophongo residual on the reference grid
            whose 2 x 2 blocks from its first pixel are the MIRI pixels (the
            nested grids of :mod:`mophongo.pipeline`): the stamp is then on the
            MIRI grid, pixel for pixel with a MIRI stamp of the same position.

    Returns:
        The stamps written.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with fits.open(mosaic, memmap=True) as hdul:
        hdu = image_hdu(hdul)
        wcs = WCS(hdu.header).celestial
        scale = proj_plane_pixel_scales(wcs)[0] * 3600 * (2 if bin2 else 1)
        npx = int(round(half / scale))
        for name, (ra, dec) in positions.items():
            dest = out_dir / f"{kind}_{name}_{band}.fits"
            if dest.exists():
                continue
            x, y = (float(v) for v in wcs.all_world2pix(ra, dec, 0))
            if bin2:
                # the binned pixel holding (x, y) is the one a MIRI stamp centers on
                x0, y0 = 2 * (int(round((x - 0.5) / 2)) - npx), 2 * (int(round((y - 0.5) / 2)) - npx)
                n = 2 * (2 * npx + 1)
            else:
                x0, y0 = int(round(x)) - npx, int(round(y)) - npx
                n = 2 * npx + 1
            data = np.full((n, n), np.nan, dtype=np.float32)
            ylo, yhi = max(y0, 0), min(y0 + n, hdu.data.shape[0])
            xlo, xhi = max(x0, 0), min(x0 + n, hdu.data.shape[1])
            if yhi > ylo and xhi > xlo:
                data[ylo - y0:yhi - y0, xlo - x0:xhi - x0] = hdu.data[ylo:yhi, xlo:xhi]
            sub = wcs.deepcopy()
            if bin2:
                data = data.reshape(n // 2, 2, n // 2, 2).sum(axis=(1, 3))
                sub.wcs.crpix = (sub.wcs.crpix - np.array([x0, y0]) - 0.5) / 2 + 0.5
                if sub.wcs.has_cd():
                    sub.wcs.cd = sub.wcs.cd * 2
                else:
                    sub.wcs.cdelt = sub.wcs.cdelt * 2
            else:
                sub.wcs.crpix = sub.wcs.crpix - np.array([x0, y0])
            fits.writeto(dest, data, sub.to_header())
            written.append(dest)
    logger.info("%s %s: %d stamps from %s", kind, band, len(written), Path(mosaic).name)
    return written


def fetch_cutout(ra: float, dec: float, size: u.Quantity, band: str, dest: Path, timeout: int = 180) -> Path:
    """A DJA cutout (SCI and WHT HDUs) of one band at (``ra``, ``dec``), kept in ``dest``.

    Args:
        ra: Right ascension, degrees.
        dec: Declination, degrees.
        size: Half-width of the box (4 arcsec gives 8 x 8 arcsec).
        band: Filter, e.g. ``f444w`` or ``f814w``.
        dest: Output FITS; an existing file is returned as it is.
        timeout: Seconds to wait for the service.

    Raises:
        RuntimeError: The service answered with something other than FITS.
    """
    import requests

    dest = Path(dest)
    if dest.exists():
        return dest
    name = band.lower()
    params = {"ra": ra, "dec": dec, "size": float(size.to_value(u.arcsec)), "output": "fits_weight",
              "filters": f"{name}-clear" if name in NIRCAM_FILTERS else name}
    reply = requests.get(f"{CUTOUT_URL}/thumb", params=params, timeout=timeout)
    reply.raise_for_status()
    if not reply.content.startswith(b"SIMPLE"):
        raise RuntimeError(f"cutout service answered without FITS for {reply.url}: {reply.content[:80]!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(reply.content)
    return dest


# --------------------------------------------------------------------------- summary pages


@dataclass
class PageSetup:
    """What a summary page shows of a survey and its runs.

    Attributes:
        survey: Name in the page title, e.g. ``"MINERVA UDS"``.
        miri_version: Label of the MIRI photometry, e.g. ``"v0.1"``.
        eazy_run: Label of the EAZY run with MIRI, e.g. ``"v1"``.
        mophongo_run: Label of the mophongo run of the model and residual.
        stamps: Directory of the stamp files.
        hst: HST bands, in wavelength order; the stamp rows show the ACS ones (``ACS_FILTERS``).
        nircam: NIRCam bands.
        miri: MIRI bands.
        fitted: Stamp kind of the image mophongo fitted (UNCOVER ``miri_bcgsub``).
        fitted_label: That image in words, for the residual panel.
        release: Label of the comparison fit (the release run, or a run without MIRI) in the
            :func:`extract_fits` dict; also its name on the page.
        new: Label of the fit with MIRI.
        catalog: Name of the catalog file, for the caption of the SEDs.
        lines: (name, rest wavelength in micron) marked on the SEDs at z_spec,
            else at the z_phot of the fit with MIRI; take them from dotfit.
    """

    survey: str
    miri_version: str
    eazy_run: str
    mophongo_run: str
    stamps: Path
    hst: tuple[str, ...]
    nircam: tuple[str, ...]
    miri: tuple[str, ...]
    fitted: str = "miri_sci"
    fitted_label: str = "as observed"
    release: str = "release"
    new: str = "with MIRI"
    catalog: str = ""
    lines: tuple[tuple[str, float], ...] = ()


def stamp(path: Path, center: SkyCoord, size: float = BOX + MARGIN) -> tuple[np.ndarray, WCS] | None:
    """A ``size`` arcsec cutout of a stamp file about ``center``; None if missing, outside or empty."""
    path = Path(path)
    if not path.exists() or path.stat().st_size < 3000:
        return None
    with fits.open(path) as hdul:
        hdu = hdul[0]
        if hdu.data is None:
            return None
        wcs = WCS(hdu.header).celestial
        try:
            cut = Cutout2D(np.asarray(hdu.data, dtype=float), center, size * u.arcsec, wcs=wcs, mode="partial",
                           fill_value=np.nan)
        except Exception:  # noqa: BLE001 - outside the stamp
            return None
    if not (np.isfinite(cut.data) & (cut.data != 0)).any():   # no coverage: zeros or NaN only
        return None
    return cut.data, cut.wcs


def extent(item: tuple[np.ndarray, WCS], center: SkyCoord) -> tuple[float, float, float, float]:
    """imshow extent in arcsec east and north of ``center``, so that the catalog position falls on (0, 0).

    Cutout2D centers a cutout on the nearest whole pixel, so the array center
    misses the position by up to half a pixel in each axis. The stamps are north
    up, east left (no rotation).
    """
    data, wcs = item
    xc, yc = (float(v) for v in wcs.world_to_pixel(center))
    s = float(proj_plane_pixel_scales(wcs)[0]) * 3600
    ny, nx = data.shape[:2]
    return (xc + 0.5) * s, (xc - nx + 0.5) * s, (-0.5 - yc) * s, (ny - 0.5 - yc) * s


def frame(ax: Axes, box: float = BOX) -> None:
    """Axis limits of a stamp: ``box`` arcsec about the catalog position, east left."""
    ax.set_xlim(box / 2, -box / 2)
    ax.set_ylim(-box / 2, box / 2)


def noise(data: np.ndarray) -> tuple[float, float]:
    """Median and robust scatter of the finite, nonzero pixels."""
    good = data[np.isfinite(data) & (data != 0)]
    if good.size < 20:
        return 0.0, 1.0
    med = float(np.median(good))
    sig = float(1.4826 * np.median(np.abs(good - med)))
    return med, sig if sig > 0 else 1.0


def stretch(data: np.ndarray) -> AsinhNorm:
    """Asinh scale: linear within 3 sigma of the background, logarithmic above, up to the brightest pixel."""
    med, sig = noise(data)
    top = np.nanmax(data) if np.isfinite(data).any() else med + 10 * sig
    return AsinhNorm(linear_width=3 * sig, vmin=med - 2 * sig, vmax=max(top, med + 10 * sig))


def show(ax: Axes, item: tuple[np.ndarray, WCS] | None, center: SkyCoord, label: str, note: str = "",
         box: float = BOX, aper: float = APER) -> None:
    """One stamp panel, ``box`` arcsec about ``center``, with the catalog aperture (radius ``aper`` arcsec)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(MUTED)
        side.set_linewidth(0.6)
    ax.set_title(label, fontsize=7.5, color=INK, pad=2, loc="left")
    if item is None:
        ax.set_facecolor("#efeee9")
        ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=7, color=MUTED, transform=ax.transAxes)
        return
    ax.imshow(item[0], origin="lower", cmap="gray_r", norm=stretch(item[0]), extent=extent(item, center),
              interpolation="nearest")
    frame(ax, box)
    ax.add_patch(Circle((0, 0), aper, fill=False, edgecolor=ORANGE, linewidth=0.8))
    if note:
        ax.text(0.03, 0.04, note, fontsize=6.5, color=INK, transform=ax.transAxes,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.8, "pad": 1.0})


def rgb(channels: list[np.ndarray | None], soft: float = 2.0, top: float = 20.0) -> np.ndarray | None:
    """Color image from three noise-normalized channels (R, G, B), asinh stretch.

    Black at the background, linear within ``soft`` sigma, white at ``top`` sigma or at the 99.5th percentile
    of the central sixth of the image (the source; a bright one keeps its structure), whichever is higher. The
    first pages used soft 3, top 40 and the black point at -1 sigma; Ivo asked for more contrast (2026-12-14).
    """
    if any(c is None for c in channels):
        return None
    planes = []
    for c in channels:
        med, sig = noise(c)
        planes.append(np.nan_to_num((c - med) / sig))
    x = np.clip(np.stack(planes, axis=-1), 0, None)
    ny, nx = x.shape[:2]
    core = x[ny // 2 - ny // 12:ny // 2 + ny // 12 + 1, nx // 2 - nx // 12:nx // 2 + nx // 12 + 1].max(axis=-1)
    white = max(top, float(np.percentile(core, 99.5)))
    return np.clip(np.arcsinh(x / soft) / np.arcsinh(white / soft), 0, 1)


def stack(items: list[tuple[np.ndarray, WCS] | None]) -> tuple[np.ndarray, WCS] | None:
    """Inverse-variance weighted mean of stamps, on the grid of the first one present.

    Each stamp is resampled onto that grid (flux per pixel kept), its background median subtracted, and weighted
    by 1 / sigma^2 of its background (:func:`noise`), one weight per stamp. Pixels without data in a stamp do
    not count for it. None when no stamp is present.
    """
    present = [it for it in items if it is not None]
    if not present:
        return None
    ref = present[0]
    num, den = np.zeros(ref[0].shape), np.zeros(ref[0].shape)
    for item in present:
        data = item[0] if item is ref else on_grid(item, ref)
        good = np.isfinite(data) & (data != 0)
        med, sig = noise(data)
        num += np.where(good, data - med, 0) / sig ** 2
        den += good / sig ** 2
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), ref[1]


def on_grid(item: tuple[np.ndarray, WCS] | None, ref: tuple[np.ndarray, WCS]) -> np.ndarray | None:
    """``item`` resampled onto the grid of ``ref``, flux per pixel kept."""
    if item is None:
        return None
    from reproject import reproject_interp

    data, wcs = item
    out, _ = reproject_interp((np.nan_to_num(data), wcs), ref[1], shape_out=ref[0].shape)
    area = (abs(proj_plane_pixel_scales(ref[1])[0]) / abs(proj_plane_pixel_scales(wcs)[0])) ** 2
    return out * area


def _nearby(cat: Table, k: int, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows within a box of half-width ``radius`` arcsec about row ``k``, with their east and north offsets."""
    ra, dec = _floats(cat, "ra"), _floats(cat, "dec")
    cosd = np.cos(np.radians(dec[k]))
    box = (np.abs(dec - dec[k]) * 3600 < radius) & (np.abs(ra - ra[k]) * cosd * 3600 < radius)
    rows = np.flatnonzero(box)
    dra, ddec = SkyCoord(ra[k] * u.deg, dec[k] * u.deg).spherical_offsets_to(
        SkyCoord(ra[rows] * u.deg, dec[rows] * u.deg))
    return rows, dra.to_value(u.arcsec), ddec.to_value(u.arcsec)


def neighbors(cat: Table, k: int, radius: float = 2.0) -> list[str]:
    """Catalog sources within ``radius`` arcsec of row ``k``, with separation and F444W magnitude."""
    rows, dx, dy = _nearby(cat, k, radius)
    sep = np.hypot(dx, dy)
    keep = (sep < radius) & (rows != k)
    out = []
    for j, s in sorted(zip(rows[keep], sep[keep]), key=lambda t: t[1]):
        f444 = flux_at(cat, "f444w", j)[0]
        mag = f" (F444W {ZP - 2.5 * np.log10(f444):.1f})" if f444 > 0 else ""
        out.append(f"{int(cat['id'][j])} at {s:.2f}\"{mag}")
    return out


def _snr_label(cat: Table, k: int, band: str) -> str:
    """Catalog S/N of row ``k`` in ``band``, as a stamp label; empty if the catalog has no flux there."""
    f, e = flux_at(cat, band, k)
    return f"S/N {f / e:.1f}" if np.isfinite(f) else ""


def in_unit(wave: np.ndarray, fnu_ujy: np.ndarray, unit: str) -> np.ndarray:
    """Flux density in ``unit`` from microjansky at ``wave`` micron.

    ``"fnu"``: microjansky; ``"flam"``: 1e-20 erg s-1 cm-2 A-1.
    """
    fnu_ujy = np.asarray(fnu_ujy, float)
    if unit == "fnu":
        return fnu_ujy
    if unit == "flam":
        return fnu_ujy * FLAM_PER_UJY / np.asarray(wave, float) ** 2
    raise ValueError(f"unit must be 'fnu' or 'flam', got {unit!r}")


def smooth_sed(wave: np.ndarray, flux: np.ndarray, resolution: float = SED_RESOLUTION) -> tuple[np.ndarray, np.ndarray]:
    """A template on a log-wavelength grid, convolved to ``resolution`` (Gaussian), for display only."""
    wave, flux = np.asarray(wave, float), np.asarray(flux, float)
    ok = np.isfinite(wave) & np.isfinite(flux) & (wave > 0)
    if ok.sum() < 10:
        return wave, flux
    lw = np.log10(wave[ok])
    step = 1.0 / (resolution * 8 * np.log(10))                  # 8 steps per resolution element
    grid = np.arange(lw.min(), lw.max(), step)
    f = np.interp(grid, lw, flux[ok])
    sigma = 1.0 / (resolution * 2.3548 * np.log(10)) / step       # FWHM = lambda / R, in grid steps
    x = np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2)
    kern = np.exp(-0.5 * (x / sigma) ** 2)
    return 10 ** grid, np.convolve(f, kern / kern.sum(), mode="same")


def sed_panel(ax: Axes, fit: dict, cat: Table, k: int, z_spec: float, unit: str, setup: PageSetup) -> None:
    """SED of catalog row ``k`` in ``unit`` (``"fnu"`` or ``"flam"``): photometry and both EAZY fits.

    With a z_spec both fits are drawn there only (:func:`shown_fit`). The
    templates are smoothed to SED_RESOLUTION so that lines do not dominate; open
    squares are the model band fluxes. The f_nu panel carries the AB magnitude
    axis and the legend.
    """
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator, NullLocator

    ax.set_facecolor(SURFACE)
    ax.axvspan(5.0, 30, color="#f3efe6", zorder=0, linewidth=0)
    ax.text(5.3, 0.985, "MIRI", transform=ax.get_xaxis_transform(), fontsize=8, color=MUTED, va="top")
    names = {setup.release: f"EAZY {setup.release}", setup.new: f"EAZY {setup.eazy_run} {setup.new}"}
    for label, color in ((setup.release, BLUE), (setup.new, ORANGE)):
        f, where = shown_fit(fit[label])          # with a z_spec, the fit there only; p(z) keeps the photo-z
        w, fl = smooth_sed(f["wave"], f["flux"])
        ax.plot(w, in_unit(w, fl, unit), color=color, linewidth=1.6, alpha=0.9, zorder=2,
                label=f"{names[label]} {where}, chi2 = {f['chi2']:.0f} ({f['nband']} bands)")
        m = np.asarray(f["model"], float)
        sel = np.isfinite(m) & (m > 0)
        ax.scatter(f["pivot"][sel], in_unit(f["pivot"][sel], m[sel], unit), marker="s", s=34, facecolor="none",
                   edgecolor=color, linewidth=1.0, alpha=0.9, zorder=3)
    z_mark = z_spec if np.isfinite(z_spec) else fit[setup.new]["z"]
    for name, rest in setup.lines if z_mark > 0 else ():
        obs = rest * (1 + z_mark)
        if 0.3 < obs < 28:
            ax.axvline(obs, color=MUTED, linewidth=0.7, linestyle=(0, (1, 2)), zorder=1)
            ax.text(obs * 1.02, 0.03, name, transform=ax.get_xaxis_transform(), fontsize=7.5, color=MUTED,
                    rotation=90, va="bottom")
    phot = fit[setup.new]
    wave = phot["pivot"]
    is_miri = np.array([b in MIRI_FILTERS for b in phot["band"]])
    flux, err = in_unit(wave, phot["fnu"], unit), in_unit(wave, phot["efnu"], unit)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(phot["ok"], phot["fnu"] / phot["efnu"], np.nan)
        for sel, color, name in ((~is_miri, INK, "HST, NIRCam"), (is_miri, RUST, "MIRI")):
            det = sel & np.isfinite(snr) & (snr > 2)
            ax.errorbar(wave[det], flux[det], err[det], fmt="o", color=color, markersize=6, markeredgecolor=SURFACE,
                        markeredgewidth=0.8, linewidth=1.1, capsize=0, zorder=5, label=name)
            lim = sel & np.isfinite(snr) & (snr <= 2)
            ax.scatter(wave[lim], np.clip(flux[lim], 0, None) + 2 * err[lim], marker="v", s=20, color=color,
                       alpha=0.55, zorder=4)
            # strongly negative fluxes are a symptom worth seeing: mark them with a line
            for w in wave[sel & np.isfinite(snr) & (snr < -3)]:
                ax.axvline(w, color=PURPLE, linewidth=0.6, alpha=0.5, zorder=1)
        # MIRI fluxes the run left out: the catalog's, open circles
        cat_f, cat_e = (in_unit(wave, v, unit) for v in catalog_miri(cat, k, phot["band"]))
        out = is_miri & ~phot["ok"] & np.isfinite(cat_f) & (cat_e > 0)
        left_det = out & (cat_f / cat_e > 2)
        if left_det.any():
            ax.errorbar(wave[left_det], cat_f[left_det], cat_e[left_det], fmt="o", color=ORANGE, markersize=4.5,
                        markerfacecolor=SURFACE, markeredgewidth=1.0, linewidth=0.9, zorder=4,
                        label=f"MIRI, left out of EAZY {setup.eazy_run}")
        lim = out & ~left_det
        ax.scatter(wave[lim], np.clip(cat_f[lim], 0, None) + 2 * cat_e[lim], marker="v", s=20, facecolor=SURFACE,
                   edgecolor=ORANGE, alpha=0.7, zorder=4)
        good = np.concatenate([flux[np.isfinite(snr) & (snr > 2)], cat_f[left_det]])
    ax.set_xscale("log")
    ax.set_yscale("log")
    if good.size:
        ax.set_ylim(max(good.min() * 0.3, good.max() * 1e-3), good.max() * 4)
    ax.set_xlim(0.3, 28)
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 5, 10, 20], ["0.3", "0.5", "1", "2", "3", "5", "10", "20"])
    ax.set_xlabel("observed wavelength (micron)", color=INK_2)
    ax.set_ylabel(SED_YLABEL[unit], color=INK_2)
    ax.grid(color=GRID, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if unit != "fnu":
        return
    mag = ax.secondary_yaxis("right", functions=(lambda f: 23.9 - 2.5 * np.log10(np.clip(f, 1e-12, None)),
                                                 lambda m: 10 ** (-0.4 * (m - 23.9))))
    mag.yaxis.set_major_locator(MultipleLocator(1))
    mag.yaxis.set_major_formatter(FormatStrFormatter("%d"))
    mag.yaxis.set_minor_locator(NullLocator())
    mag.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")


def summary_page(sid: int, cls: str, panel: int, cat: Table, k: int, fit: dict, zout_release: Table, zout: Table,
                 z_spec: float, setup: PageSetup, path: Path, z_origin: str = "") -> None:
    """The page of one source.

    Args:
        sid: Catalog id.
        cls: Its class, for the title.
        panel: Its panel number on the class overview page.
        cat: The mMIRI catalog.
        k: Its catalog row.
        fit: Its :func:`extract_fits` entry (both labels of ``setup``).
        zout_release: Release zout, in the catalog's row order.
        zout: zout of the run with MIRI, in the catalog's row order.
        z_spec: Spectroscopic redshift, NaN if none.
        setup: Survey, labels, bands and stamp directory.
        path: Output PNG.
        z_origin: Where z_spec comes from, for the header.
    """
    center = SkyCoord(float(cat["ra"][k]) * u.deg, float(cat["dec"][k]) * u.deg)
    aper = _value(cat, "use_aper", k) / 2 if "use_aper" in cat.colnames else np.nan
    aper = aper if np.isfinite(aper) and aper > 0 else APER
    # stamp rows (Ivo, 2026-12-14): the stacks and MIRI, NIRCam LW, NIRCam SW, ACS; WFC3 and F470N left out
    nircam = [b for b in setup.nircam if b not in STAMP_SKIP]
    groups = [("stacks; MIRI", None, ()),
              ("NIRCam LW, DJA", "dja", tuple(b for b in nircam if micron(b) >= NIRCAM_SW_MAX)),
              ("NIRCam SW, DJA", "dja", tuple(b for b in nircam if micron(b) < NIRCAM_SW_MAX)),
              ("ACS, DJA", "dja", tuple(b for b in setup.hst if b in ACS_FILTERS and b not in STAMP_SKIP))]
    groups = [g for g in groups if g[1] is None or g[2]]
    ncol = max(10, len(STACKS) + len(setup.miri), *(len(g[2]) for g in groups))
    height = 8.55 + 1.81 * len(groups) + 0.45               # inches; blocks are placed in inches from the top
    fig = Figure(figsize=(17, height), facecolor=SURFACE)

    def y(inches: float) -> float:
        """Figure fraction of a height given in inches from the top of the page."""
        return 1 - inches / height

    def get(kind: str, band: str) -> tuple[np.ndarray, WCS] | None:
        return stamp(setup.stamps / f"{kind}_{sid}_{band}.fits", center)

    left, right = 0.04, 0.985
    # wspace leaves room between the SEDs for the AB magnitudes of the f_nu panel and the f_lambda label
    gs = fig.add_gridspec(1, 3, width_ratios=(2.5, 2.5, 1.35), wspace=0.3, left=left, right=right, top=y(1.75),
                          bottom=y(5.4))
    images = fig.add_gridspec(1, 8, wspace=0.12, left=left, right=right, top=y(6.4), bottom=y(8.2))
    band_grid = fig.add_gridspec(max(len(groups), 1), ncol, wspace=0.08, hspace=0.22, left=left, right=right,
                                 top=y(8.55), bottom=y(height - 0.45))

    # SED in f_nu and in f_lambda, side by side
    catalog = setup.catalog or "the catalog"
    # two lines, so that a long catalog name stays clear of the p(z) title
    fig.text(left, y(1.68), f"Photometry: {catalog} (MIRI {setup.miri_version}), "
             f"zeropoints of EAZY {setup.eazy_run} applied\nopen squares: model band fluxes; "
             "triangles: 2 sigma limits; purple lines: bands below -3 sigma; right axis of f_nu: AB magnitude",
             fontsize=9, color=INK, va="bottom", ha="left", linespacing=1.3)
    for col, unit in enumerate(("fnu", "flam")):
        sed_panel(fig.add_subplot(gs[0, col]), fit, cat, k, z_spec, unit, setup)
    names = {setup.release: f"EAZY {setup.release}", setup.new: f"EAZY {setup.eazy_run} {setup.new}"}

    # p(z)
    ax = fig.add_subplot(gs[0, 2])
    for label, color in ((setup.release, BLUE), (setup.new, ORANGE)):
        f = fit[label]
        ax.plot(f["zgrid"], f["pz"], color=color, linewidth=1.2, label=names[label])
    if np.isfinite(z_spec):
        ax.axvline(z_spec, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_xlim(0, 20)
    ax.set_xlabel("redshift", color=INK_2)
    ax.set_ylabel("p(z), no prior", color=INK_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    origin = f" ({z_origin})" if z_origin else ""

    def zline(name: str, t: Table) -> str:
        z, lo, hi = (_value(t, c, k) for c in ("z_phot", "z160", "z840"))
        return f"{name}: z_phot {z:.2f}\n    16-84%: {lo:.2f}-{hi:.2f}"  # two lines: long run labels fit

    ax.set_title(zline(setup.release, zout_release) + "\n" + zline(setup.eazy_run, zout)
                 + (f"\nz_spec{origin} {z_spec:.3f}, dotted" if np.isfinite(z_spec) else ""),
                 fontsize=8.5, color=INK, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # facts
    f444, f_ref = flux_at(cat, "f444w", k)[0], flux_at(cat, REF_BAND, k)[0]
    flag_of = {n: _value(cat, n, k) for n in cat.colnames if n.startswith(("flag_", "miri_flag_"))}
    flags = {n: int(v) for n, v in flag_of.items() if n.startswith("flag_") and np.isfinite(v) and v != 0}
    miri_flags = {n[10:]: int(v) for n, v in flag_of.items() if n.startswith("miri_flag_") and np.isfinite(v) and v}
    ref = REF_BAND.upper()
    near = neighbors(cat, k)
    msa = _value(cat, "id_msa", k) if "id_msa" in cat.colnames else np.nan      # UNCOVER: the NIRSpec MSA id
    msa_text = f", MSA {msa:.0f}" if np.isfinite(msa) and msa > 0 else ""
    text = [f"id {sid}   RA {float(cat['ra'][k]):.6f}  Dec {float(cat['dec'][k]):.6f}   use_phot = "
            f"{int(cat['use_phot'][k])}" + (f"   z_spec {z_spec:.3f}{origin}" if np.isfinite(z_spec) else "")
            + (f"   id_msa {msa:.0f}" if msa_text else ""),
            f"flags: {flags or 'none'};  MIRI flags: {miri_flags or 'none'}",
            f"F444W {ZP - 2.5 * np.log10(f444):.2f} AB" if f444 > 0 else f"F444W {to_ujy(f444) * 1e3:.1f} nJy",
            f"{ref} {ZP - 2.5 * np.log10(f_ref):.2f} AB; F444W - {ref} = {2.5 * np.log10(f_ref / f444):.2f}"
            if f_ref > 0 and f444 > 0 else f"{ref} {to_ujy(f_ref) * 1e3:.1f} nJy",
            f"flux_radius {_value(cat, 'flux_radius', k):.2f}\"; catalog aperture {2 * aper:.2f}\" diameter",
            "neighbors within 2\": " + ("; ".join(near[:5]) + (f"; and {len(near) - 5} more" if len(near) > 5 else "")
                                        if near else "none")]   # 5: the line ends before the p(z) panel's title
    fig.text(0.04, y(0.44), "\n".join(text[:2]), fontsize=10, color=INK, va="top", ha="left", linespacing=1.5)
    fig.text(0.60, y(0.44), "\n".join(text[2:4]), fontsize=10, color=INK, va="top", ha="left", linespacing=1.5)
    fig.text(0.04, y(0.95), text[4] + "\n" + text[5], fontsize=8.5, color=INK_2, va="top", ha="left",
             linespacing=1.5)

    # color images and the segmentation map
    nircam_rgb = None
    ref_444 = get("dja", "f444w")
    if ref_444 is not None:
        chans = [[get("dja", b) for b in group] for group in (("f356w", "f444w"), ("f200w", "f277w"),
                                                              ("f115w", "f150w"))]
        nircam_rgb = rgb([None if any(c is None for c in g) else sum(on_grid(c, ref_444) for c in g)
                          for g in chans])
    miri_rgb, rgb_bands = None, setup.miri[:3][::-1]              # the three shortest: R, G, B
    ref_miri = get("miri_sci", rgb_bands[1]) if len(rgb_bands) == 3 else None
    if ref_miri is not None:
        miri_rgb = rgb([on_grid(get("miri_sci", b), ref_miri) for b in rgb_bands])
    miri_title = ("MIRI as observed:\n" + ", ".join(f"{c} {b.upper()}" for c, b in zip("RGB", rgb_bands))
                  if len(rgb_bands) == 3 else "MIRI: fewer than three bands")
    for i, (title, image, grid) in enumerate((
            ("NIRCam, DJA: R F356W+F444W,\nG F200W+F277W, B F115W+F150W", nircam_rgb, ref_444),
            (miri_title, miri_rgb, ref_miri))):
        ax = fig.add_subplot(images[0, i])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        if image is None:
            ax.set_facecolor("#efeee9")
            ax.text(0.5, 0.5, "no data", ha="center", va="center", fontsize=7, color=MUTED, transform=ax.transAxes)
        else:
            ax.imshow(image, origin="lower", extent=extent((image, grid[1]), center), interpolation="nearest")
            frame(ax)
            ax.add_patch(Circle((0, 0), aper, fill=False, edgecolor="white", linewidth=0.8))
    seg = get("seg", "lw")
    ax = fig.add_subplot(images[0, 2])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("segmentation map\n(this source orange)", fontsize=7.5, color=INK, loc="left")
    if seg is not None:
        s = np.nan_to_num(seg[0])
        ids = np.unique(s[s > 0])
        shown = np.zeros(s.shape + (3,)) + 0.97
        rng = np.random.default_rng(1)
        for i in ids:
            shown[s == i] = (1.0, 0.41, 0.2) if i == sid else rng.uniform(0.45, 0.85, 3)
        e = extent(seg, center)
        ax.imshow(shown, origin="lower", extent=e, interpolation="nearest")
        frame(ax)
        for i in ids:
            yy, xx = np.nonzero(s == i)
            px = e[0] - (xx.mean() + 0.5) / s.shape[1] * (e[0] - e[1])
            py = e[2] + (yy.mean() + 0.5) / s.shape[0] * (e[3] - e[2])
            ax.text(px, py, str(int(i)), fontsize=6, color=INK, ha="center", va="center", clip_on=True)

    # the mophongo fit of every catalog source in the reference band: the image it fitted, the model and the
    # residual, all BOX wide on the scale of the data
    data, resid = get(setup.fitted, REF_BAND), get("miri_resid", REF_BAND)
    model = None if data is None or resid is None else (data[0] - on_grid(resid, data), data[1])
    for i, (title, item) in enumerate(((f"{ref} {setup.fitted_label}\n(as fitted)", data),
                                       (f"{ref} mophongo {setup.mophongo_run} model\n(all catalog sources)", model),
                                       (f"{ref} mophongo {setup.mophongo_run} residual\n({setup.fitted_label} - "
                                        "model)", resid))):
        ax = fig.add_subplot(images[0, 3 + i])
        show(ax, item, center, title, aper=aper)
        if item is not None and data is not None:
            ax.images[0].set_norm(stretch(data[0]))
    ax = fig.add_subplot(images[0, 6:])
    ax.axis("off")
    rows_text = []
    for b in ("f444w", *setup.miri):
        if f"f_{b}" not in cat.colnames:
            continue
        fl, er = (to_ujy(v) * 1e3 for v in flux_at(cat, b, k))
        rows_text.append(f"{b.upper():7s} {fl:9.1f} +- {er:7.1f} nJy  (S/N {fl / er:6.1f})")
    row = cat[k:k + 1]
    for name, _, bands in STACKS:
        have = tuple(b for b in bands if f"f_{b}" in cat.colnames)
        if have:
            rows_text.append(f"{name} stack ({'+'.join(map(_short, have))}) S/N {coadd_snr(row, have)[0]:.1f}")
    ax.text(0.04, 0.97, "Catalog fluxes\n" + "\n".join(rows_text), fontsize=9.5, family="monospace", color=INK,
            va="top", transform=ax.transAxes)

    # a stamp of every band; the first row: the inverse-variance stacks, then MIRI as observed
    row = cat[k:k + 1]
    for r, (title, kind, bands) in enumerate(groups):
        if kind is None:
            cells = []
            for name, skind, sbands in STACKS:
                have = [b for b in sbands if (skind != "miri_sci" or b in setup.miri) and f"f_{b}" in cat.colnames]
                snr = coadd_snr(row, tuple(have))[0] if have else np.nan
                cells.append((f"{name} stack",
                              stack([get(skind, b) for b in have]), f"S/N {snr:.1f}" if np.isfinite(snr) else ""))
            cells += [(b.upper(), get("miri_sci", b), _snr_label(cat, k, b)) for b in setup.miri]
        else:
            cells = [(b.upper(), get(kind, b), _snr_label(cat, k, b)) for b in bands]
        for c in range(ncol):
            ax = fig.add_subplot(band_grid[r, c])
            if c >= len(cells):
                ax.axis("off")
                continue
            show(ax, cells[c][1], center, cells[c][0], cells[c][2], aper=aper)
            if c == 0:
                ax.set_ylabel(title, fontsize=8.5, color=INK, labelpad=4)
    bands_of = "; ".join(f"{name} {'+'.join(b.upper() for b in bands)}" for name, _, bands in STACKS)
    fig.text(left, y(height - 0.15), f"Stacks: {bands_of} (bands with data), weighted by 1/sigma^2 of the stamp "
             "background; S/N of their inverse-variance mean catalog flux", fontsize=8.5, color=INK_2, va="center")
    fig.suptitle(f"{setup.survey} {sid}{msa_text} ({cls} panel {panel}): stamps {BOX:g}\" wide, north up, east left, asinh "
                 f"per stamp, linear within 3 sigma; circle: catalog aperture {2 * aper:.2f}\"; S/N from the catalog "
                 f"(MIRI {setup.miri_version})", fontsize=11.5, color=INK, x=0.04, ha="left", y=y(0.06))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor=SURFACE)
