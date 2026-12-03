"""Columns a run needs that a SUPER detection catalog does not give as they are.

mophongo's catalog-tied estimators (``phot.aperture_catalog``, ``phot.totcor_col``
and the Kron columns, see ``docs/TOTAL_CORRECTIONS.md``) read the detection
catalog. Two properties of the aperpy SUPER catalogs (UNCOVER v5.4.1, MINERVA
UDS v1.2, EGS v1.3, COSMOS v1.3) need columns of their own before a run:

* ``use_circle = 1`` sources (blended or point-like) have no Kron radius, and
  often no Kron flux: the catalog corrects their color aperture as a point
  source. :func:`add_kron_fill` adds Kron columns defined for every source.
* the color apertures sit one pixel right and up of every source (aperpy
  ``src/source_extract.py`` line 297 hands 1-indexed positions to ``sep``;
  astrowhit/aperpy PR 1). ``tot_cor`` is right for the catalog's own fluxes and
  too large for a centered aperture. :func:`add_totcor_centered` adds
  ``tot_cor_cen``, the catalog total over the centered aperture flux.

Both add columns and change nothing else, and both leave a table that already
has their columns alone. The staging scripts of the surveys call them
(UNCOVER ``data/stage/stage_uncover.py``, ``examples/minerva/stage_catalogs.py``).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

logger = logging.getLogger(__name__)

#: Catalog signal-to-noise in the reference band from which the centering ratio
#: of a source is measured on the source itself. Below it the ratio is noise
#: (UNCOVER: 16th to 84th percentile 0.90 to 1.02 at S/N 5 to 10, 0.73 to 1.17
#: below 3), and the median of the source's aperture class is used.
CENTER_MIN_SNR = 10.0
#: Where aperpy put the apertures, in pixels of the detection grid.
APERPY_OFFSET = (1.0, 1.0)


def _floats(tab: Table, name: str) -> np.ndarray:
    """A column as floats, masked entries as NaN."""
    return np.asarray(np.ma.filled(tab[name].astype(float), np.nan))


def add_kron_fill(tab: Table, stack: str) -> bool:
    """Add ``fauto_filled`` and ``kron_radius_circ_filled``; False if both are present.

    mophongo's rebuilt catalog-side aperture-to-total is ``(f_kron / f_aper) /
    EE(R_kron)``. The catalog applies no Kron factor to ``use_circle = 1``
    sources, leaves their ``kron_radius_circ`` empty (UNCOVER, MINERVA UDS and
    EGS) and corrects their color aperture as a point source instead. The two
    columns carry that convention: for ``use_circle = 1`` the Kron flux is the
    color-aperture flux and the Kron radius is the aperture radius, so the same
    formula gives ``1 / EE(R_aper)``. For every other source they equal
    ``fauto_<stack>`` and ``kron_radius_circ``. A source without the flux the
    formula needs stays NaN.

    Args:
        tab: SUPER catalog, changed in place.
        stack: Suffix of the detection-stack flux columns, ``"f277w+f356w+f444w"``
            (UNCOVER) or ``"KRON"`` (MINERVA).
    """
    if "fauto_filled" in tab.colnames and "kron_radius_circ_filled" in tab.colnames:
        return False
    circle = np.asarray(tab["use_circle"]) == 1
    fauto = _floats(tab, f"fauto_{stack}")
    faper = _floats(tab, f"faper_{stack}")
    tab["fauto_filled"] = np.where(circle, faper, fauto)
    tab["fauto_filled"].unit = tab[f"fauto_{stack}"].unit
    tab["kron_radius_circ_filled"] = np.where(
        circle, np.asarray(tab["use_aper"], float) / 2.0, _floats(tab, "kron_radius_circ"))
    tab["kron_radius_circ_filled"].unit = "arcsec"
    missing = ~(np.isfinite(tab["fauto_filled"]) & np.isfinite(tab["kron_radius_circ_filled"]))
    logger.info("Kron columns filled for %d use_circle sources; %d sources still lack one",
                int(circle.sum()), int(missing.sum()))
    return True


def aperture_sums(image: np.ndarray, x: np.ndarray, y: np.ndarray, radius: np.ndarray,
                  offset: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Sums in circles at (x, y) and at (x, y) + offset, the way aperpy measures.

    ``sep.sum_circle`` with exact pixel overlap (``subpix=0``), no mask, no
    local sky; positions count from 0. Non-finite pixels count as zero.

    Returns:
        ``(centered, shifted)``.
    """
    import sep

    # one native-order copy (sep needs it, and a memory-mapped FITS image is
    # big-endian), cleaned in place: a 35000-pixel-square mosaic is 5 GB
    data = np.array(image, dtype=np.float32, order="C")
    data[~np.isfinite(data)] = 0.0
    centered, _, _ = sep.sum_circle(data, x, y, r=radius, subpix=0)
    shifted, _, _ = sep.sum_circle(data, x + offset[0], y + offset[1], r=radius, subpix=0)
    return np.asarray(centered, float), np.asarray(shifted, float)


def add_totcor_centered(
    tab: Table,
    sci_path: str | Path,
    band: str = "f444w",
    offset: tuple[float, float] = APERPY_OFFSET,
    min_snr: float = CENTER_MIN_SNR,
    min_exact: float = 0.5,
) -> bool:
    """Add ``tot_cor_cen`` and ``tot_cor_cen_src``; False if ``tot_cor_cen`` is present.

    For each source the image is summed in the catalog aperture (``use_aper``,
    a diameter in arcsec) at the catalog position and at the offset one, and

        tot_cor_cen = tot_cor * F(< use_aper at x + dx, y + dy) / F(< use_aper at x, y)

    which is the catalog total over the flux of a centered aperture. The
    ratio is the source's own where the catalog signal-to-noise in ``band`` is
    at least ``min_snr`` and both sums are positive (``tot_cor_cen_src = 1``);
    every other source gets the median ratio of those with the same
    ``use_aper`` (``tot_cor_cen_src = 0``).

    The premise is checked first: the offset aperture times ``tot_cor`` must
    reproduce the catalog flux ``f_<band>`` of the sources above ``min_snr``,
    to 0.5% in the median and to 0.2% for at least ``min_exact`` of them. A
    catalog that fails was not measured on this image with this offset, and
    the function raises rather than write a correction for it. UNCOVER v5.4.1
    reproduces for every source. The MINERVA catalogs (aperpy v1.2, v1.3) do
    not for the 16% of sources with another segment's light in the aperture,
    whose catalog fluxes are lower than a plain sum by an amount that is not
    the neighbors' segments either; those get the same geometric ratio as
    everyone else.

    Args:
        tab: SUPER catalog with ``x``, ``y`` (0-indexed pixels of ``sci_path``),
            ``use_aper``, ``tot_cor``, ``f_<band>`` and ``e_<band>``; changed in place.
        sci_path: The image the catalog measured ``band`` on, on the grid of ``x``, ``y``.
        band: Catalog band of that image.
        offset: Where the catalog put its apertures, pixels.
        min_snr: See above.
        min_exact: Fraction of the sources above ``min_snr`` the premise must hold for.

    Raises:
        ValueError: The catalog fluxes are not the offset apertures times ``tot_cor``.
    """
    if "tot_cor_cen" in tab.colnames:
        return False
    header = fits.getheader(sci_path)
    pixel = float(np.hypot(*WCS(header).pixel_scale_matrix[:, 0])) * 3600.0
    x, y = np.asarray(tab["x"], float), np.asarray(tab["y"], float)
    use_aper = np.asarray(tab["use_aper"], float)
    centered, shifted = aperture_sums(fits.getdata(sci_path, memmap=True), x, y,
                                      use_aper / 2.0 / pixel, offset)

    flux, err, tot_cor = _floats(tab, f"f_{band}"), _floats(tab, f"e_{band}"), _floats(tab, "tot_cor")
    with np.errstate(all="ignore"):
        check = shifted * tot_cor / flux
        bright = flux / err >= min_snr
        measured = bright & (centered > 0) & (shifted > 0)
    good = np.isfinite(check) & bright
    if not good.any():
        raise ValueError(f"no source has catalog {band} S/N >= {min_snr:g}")
    mid = float(np.median(check[good]))
    exact = float(np.mean(np.abs(check[good] - mid) < 2e-3))
    if not (abs(mid - 1) < 5e-3 and exact >= min_exact):
        raise ValueError(
            f"the catalog's {band} flux is not the aperture at {offset[0]:+g}, {offset[1]:+g} "
            f"pixels times tot_cor on {Path(sci_path).name}: median ratio {mid:.4f}, "
            f"{100 * exact:.1f}% of the sources within 0.2% of it; another image, another "
            "offset, or a remade catalog?")

    ratio = np.ones(len(tab))
    ratio[measured] = shifted[measured] / centered[measured]
    for aper in np.unique(use_aper[np.isfinite(use_aper)]):
        cls = use_aper == aper
        if (cls & measured).any():
            typical = float(np.median(ratio[cls & measured]))
            ratio[cls & ~measured] = typical
            logger.info('use_aper %.2f": ratio %.4f (median of %d measured), given to %d others',
                        aper, typical, int((cls & measured).sum()), int((cls & ~measured).sum()))
    tab["tot_cor_cen"] = tot_cor * ratio
    tab["tot_cor_cen_src"] = measured.astype(np.int16)
    logger.info("offset aperture x tot_cor / f_%s = %.4f, exact to 0.2%% for %.1f%% of %d sources "
                "with S/N >= %g", band, mid, 100 * exact, int(good.sum()), min_snr)
    return True
