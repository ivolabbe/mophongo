"""Generate one :class:`~mophongo.pipeline.RunConfig` JSON per MINERVA field and
MIRI band from whatever is staged under ``MINERVA/data``.

The configs follow ``uds_770_dr0.json``: F444W template on the 40 mas NIRCam
grid, the release segmap and SUPER catalog, and one 80 mas MIRI band as the
low-resolution image to fit. Everything that can be read off the staged files
is read off them -- the trial-patch centre from the weight map -- so the
generator does not carry hand-copied numbers.

The MIRI weight is the release's rms map (``m<ver>/rms_maps/*_drz_rms_extrabkg.fits``)
read as 1/rms**2 (``"wht_lo_kind": "rms"``), never the ``_drz_wht`` next to the
mosaic: that is jwst resample's 1/VAR_RNOISE (header ``RESWHT = ivm``, read
noise only), whose ratio to the real inverse variance changes with each
program's sky-to-read-noise ratio. With it the errors of COSMOS F770W were off
by 4x between programs (mophongo TODO, "Calibrate the inverse variance per
depth tier"). The rms maps follow the measured pixel noise in every region
(sci / rms scatters 1.03-1.15). A band without an rms map gets no config.

Usage (from ``examples/``)::

    python make_minerva_configs.py            # all staged field/band pairs
    python make_minerva_configs.py uds egs    # selected fields
    python make_minerva_configs.py --latest ozstar/minerva_latest.json   # the release scanned on arc

``--latest`` takes the release ``ozstar/submit.py latest`` found on arc from
OzStar (``ozstar/minerva_latest.py``) instead of the hard-coded ``RELEASES``.
The data need not be on this machine: paths follow the staged layout
(``<DATA>/<FIELD>/<version>/<file>``), ``ozify.py`` maps them to
``<base>/data`` and finds their arc sources in the scan's manifests. Without
the local rms map there is no trial centre (``"trial": null``, a full-field
run, which is what a release is); without a staged catalog the release
catalog is used and est3 rebuilds its correction (``minerva/stage_catalogs.py``).

Outputs go to ``examples/minerva/<field>_<band>.json``.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.nddata import block_reduce
from astropy.wcs import WCS
from scipy.ndimage import uniform_filter

from mophongo.pipeline import ivar_from_rms

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("configs")

DATA = Path("/Users/ivo/Astro/PROJECTS/MINERVA/data")
PSF_DIR = Path(__file__).resolve().parent.parent / "data" / "PSF"
OUT = Path(__file__).resolve().parent / "minerva"
#: Staged SUPER catalogs (``minerva/stage_catalogs.py``): outside the field
#: directories, so the release globs below never find them.
STAGE = DATA / "stage" / "catalogs"


#: Staged catalogs made on OzStar (``minerva/stage_catalogs.py --catalog``), as
#: the ``fred:`` manifest ``ozstar/ozify.py`` reads: a catalog listed here is
#: staged even without a copy on this machine.
FRED_CATALOGS = Path(__file__).resolve().parent / "ozstar" / "fred_catalogs_stage.tsv"


#: Fourth version level of the staged catalogs. Raise it when their columns change.
#: 1: ``tot_cor_cen`` with a pooled median for faint sources (2026-12-20). 2: each
#: source's own ratio, else NaN (2026-12-21), made outside this repository. 3: the
#: same values as 2, made by ``minerva/stage_catalogs.py`` (2026-12-24).
STAGE_LEVEL = 3


def staged_name(name: str) -> str:
    """File name of the staged copy of a release catalog: one more version level.

    ``..._v1.2.1_ACS+WEBB_...`` becomes ``..._v1.2.1.3_ACS+WEBB_...`` and
    ``v1.3`` becomes ``v1.3.0.3`` (``STAGE_LEVEL``). Release numbers have at most three levels,
    so the name cannot collide with a later aperpy release. The staged file's
    header card ``ORIGFILE`` names the release catalog.
    """
    m = re.search(r"_v(\d+(?:\.\d+){0,2})_", name)
    if m is None:
        raise ValueError(f"no release version (_v<major>.<minor>[.<patch>]_) in {name}")
    parts = m.group(1).split(".")
    parts += ["0"] * (3 - len(parts))
    return f"{name[:m.start(1)]}{'.'.join(parts)}.{STAGE_LEVEL}{name[m.end(1):]}"


def staged_catalog(catalog: Path) -> Path:
    """Where ``minerva/stage_catalogs.py`` writes the staged copy of a release catalog."""
    return STAGE / staged_name(catalog.name)


def is_staged(staged: Path) -> bool:
    """A staged catalog exists here, or on OzStar (listed in ``FRED_CATALOGS``)."""
    if staged.exists():
        return True
    if not FRED_CATALOGS.exists():
        return False
    names = {line.split("\t")[1] for line in FRED_CATALOGS.read_text().splitlines() if "\t" in line}
    return staged.name in names


#: ``fit.phot`` catalog columns. With a staged catalog: the catalog's own
#: aperture-to-total for a centered aperture (``tot_cor_cen``; the release
#: apertures are one pixel off, aperpy PR 1) and Kron columns defined for
#: every source, as for Abell 2744 (``make_uncover_configs.py``). Without one
#: the generator stops: the release Kron columns are empty for ``use_circle = 1``
#: sources, and est3 would leave them without a total.
PHOT_STAGED = {
    "totcor_col": "tot_cor_cen",
    "kron_flux_col": "fauto_filled",
    "aper_flux_col": "faper_KRON",
    "kron_radius_col": "kron_radius_circ_filled",
}

R_TRIAL_ARCMIN = 3.0  # trial-patch radius; set 0 in the config for a full run

# Photometric aperture diameter per MIRI band, arcsec. The four UDS values are
# the ones classic IDL subphot uses (Y. Asada; see examples/run_uds_770_wren.py),
# so raw aperture fluxes are directly comparable between the two codes. F560W,
# F1000W and F2100W have no IDL counterpart and are interpolated on the same
# roughly linear trend with wavelength.
APERTURE_DIAM_ARCSEC: dict[str, float] = {
    "f560w": 0.60,
    "f770w": 0.70,
    "f1000w": 0.90,
    "f1280w": 1.20,
    "f1500w": 1.20,
    "f1800w": 1.50,
    "f2100w": 1.70,
}


@dataclass(frozen=True)
class Release:
    """The staged directories of one field."""

    field: str  # arc/grizli field name, e.g. "uds"
    local: str  # local directory under MINERVA/data
    nircam: str  # NIRCam mosaic version directory, e.g. "n3.0"
    miri: str  # MIRI mosaic version directory, e.g. "m3.1"
    seg_dir: str  # release prefix of the directory holding the segmap
    cat_dir: str  # release prefix of the directory holding the SUPER catalog
    # Put every band on one trial patch instead of each band's own deepest spot.
    # Set for EGS, where the MIRI strips are so thin that per-band centres land
    # in different places and no source is measured in all seven bands.
    common_center: bool = False


RELEASES = [
    Release("uds", "UDS", "n3.0", "m3.1", "n3.0_v1.2", "n3.0_m3.1_v1.2.1"),
    # COSMOS v1.0.1 cannot be staged (centered apertures, aperture fluxes 0.90 of
    # the n3.0 mosaic's: minerva/stage_catalogs.py); v1.3 (S. Cutler, 2026-07-04) can.
    Release("cosmos", "COSMOS", "n3.0", "m3.0", "n3.0_v1.3", "n3.0_v1.3"),
    Release("egs", "EGS", "n2.0", "m2.1", "n2.0_v1.3", "n2.0_m2.1_v1.3.1",
            common_center=True),
]


def _one(paths: list[Path], what: str) -> Path | None:
    """Return the single match, or None with a warning."""
    if not paths:
        log.warning("  missing %s", what)
        return None
    if len(paths) > 1:
        log.warning("  %d matches for %s, taking %s", len(paths), what, paths[0].name)
    return paths[0]


def _find(root: Path, pattern: str, what: str) -> Path | None:
    """Glob ``pattern`` anywhere under ``root``."""
    if not root.exists():
        log.warning("  no directory %s", root)
        return None
    return _one(sorted(root.rglob(pattern)), what)


#: Photo-z products that match ``*SUPER_CATALOG*.fits`` but are not the catalog:
#: ``..._wMIRI.eazypy.zout.fits`` (UDS, EGS) and, in the COSMOS v1.3 delivery,
#: ``EAzY/LARSON/.../..._SUPER_CATALOG_larson.zout.fits``.
CATALOG_EXCLUDE = (".eazypy.", "/EAzY/")


def _find_release(root: Path, prefer: str, pattern: str, what: str,
                  exclude: tuple[str, ...] = ()) -> Path | None:
    """Glob ``pattern`` under the field root, preferring the ``prefer`` release.

    The same product can sit in more than one release directory (and the
    directory name varies: ``n3.0_v1.2`` from CANFAR, ``n3.0_v1.2_SEC`` from
    the Drive delivery), so match on the release prefix rather than an exact
    directory name and fall back to any release that has the file.

    ``exclude`` drops paths containing any of its substrings. The glob is recursive,
    so a pattern can reach products that merely share a stem: the EAzY photo-z
    output is ``..._SUPER_CATALOG_wMIRI.eazypy.zout.fits``, which matches
    ``*SUPER_CATALOG*.fits`` and, sitting in ``EAzY/``, sorts *before* the
    catalog it derives from. mophongo wants the SUPER catalog's id/x/y/ra/dec,
    not photometric redshifts.
    """
    if not root.exists():
        log.warning("  no directory %s", root)
        return None
    hits = sorted(root.rglob(pattern))
    hits = [h for h in hits if not any(e in str(h) for e in exclude)]
    return _one([h for h in hits if prefer in str(h)] or hits, what)


# Coverage fractions accepted for the trial box, tried in order. The last two
# are for the thin EGS MIRI strips: F560W, F1280W and F1800W cover 3-6% of their
# mosaic and their best 6 arcmin box reaches only 0.24-0.31, so anything stricter
# sends them to a full-field run. A sparse patch still beats the whole field,
# since footprint_filter drops the uncovered sources anyway.
COVERAGE_STEPS = (0.999, 0.95, 0.9, 0.75, 0.5, 0.3, 0.2)


def read_ivar(rms_path: Path) -> tuple[np.ndarray, WCS]:
    """Inverse variance 1/rms**2 of a MIRI rms map, and its WCS."""
    with fits.open(rms_path, memmap=True) as hdul:
        hdu = hdul[0] if hdul[0].data is not None else hdul[1]
        return ivar_from_rms(hdu.data), WCS(hdu.header)


def deepest_patch(rms_path: Path, radius_arcmin: float) -> tuple[float, float] | None:
    """Return ``(ra, dec)`` of the deepest well-covered patch of an rms map (depth = 1/rms**2).

    The weight map is block-averaged to about 2 arcsec per pixel, smoothed with
    a box the size of the trial patch, and the peak is taken over positions
    where the box is covered. Full coverage is tried first and the requirement
    is relaxed in steps, because MIRI footprints can be fragmented enough that
    no completely covered box of that size exists -- notably in EGS. Returns
    None when the band has no usable patch at all, which the caller turns into
    a full-field run rather than a silently bogus centre.
    """
    wht, wcs = read_ivar(rms_path)
    scale = abs(wcs.pixel_scale_matrix[1, 1]) * 3600.0  # arcsec/pixel
    binf = max(1, int(round(2.0 / scale)))
    small = block_reduce(wht, binf, func=np.mean)
    box = max(3, int(round(2 * radius_arcmin * 60.0 / (scale * binf))))
    covered = uniform_filter((small > 0).astype(np.float32), box, mode="constant", cval=0.0)
    # mean over the covered pixels, so a partly covered box is not penalised
    # twice (once by the coverage cut, once by averaging in its zeros)
    depth = uniform_filter(small, box, mode="constant", cval=0.0) / np.maximum(covered, 1e-6)

    for want in COVERAGE_STEPS:
        scored = np.where(covered >= want, depth, 0.0)
        if scored.max() > 0:
            break
    else:
        log.warning("  no covered patch of %.1f arcmin: full-field run", 2 * radius_arcmin)
        return None

    iy, ix = np.unravel_index(int(np.argmax(scored)), scored.shape)
    ra, dec = wcs.all_pix2world([[(ix + 0.5) * binf - 0.5, (iy + 0.5) * binf - 0.5]], 0)[0]
    nonzero = small[small > 0]
    pct = 100.0 * float((nonzero < depth[iy, ix]).mean())
    level = "" if want == COVERAGE_STEPS[0] else f", coverage relaxed to {want:.2f}"
    log.info(
        "  trial centre %.5f %.5f  (mean wht %.3g = %.0fth pct of the footprint%s)",
        ra, dec, depth[iy, ix], pct, level,
    )
    return float(ra), float(dec)


def common_patch(rms_paths: list[Path], radius_arcmin: float) -> tuple[float, float] | None:
    """Return ``(ra, dec)`` of the best patch covered by *every* band.

    Per-band centres put each band on its own deepest spot, which is fine in
    isolation but means no source is measured in all of them. This scores the
    intersection of the bands' footprints instead, so one patch serves the whole
    field and the bands are directly comparable.

    The bands of a MIRI release share a mosaic grid, so the intersection is a
    plain AND. Depth is normalised per band before scoring and the worst band is
    taken, so the centre is one that every band covers well rather than one a
    single deep band drags around. Returns None if the bands share no pixels.
    """
    masks, depths, wcs, binf, scale = [], [], None, 1, 1.0
    for path in rms_paths:
        wht, path_wcs = read_ivar(path)
        if wcs is None:
            wcs = path_wcs
            scale = abs(wcs.pixel_scale_matrix[1, 1]) * 3600.0
            binf = max(1, int(round(2.0 / scale)))
        small = block_reduce(wht, binf, func=np.mean)
        masks.append(small > 0)
        nonzero = small[small > 0]
        if nonzero.size == 0:
            return None
        depths.append(small / np.median(nonzero))

    overlap = np.logical_and.reduce(masks)
    if not overlap.any():
        log.warning("  bands share no covered pixels: per-band centres")
        return None

    box = max(3, int(round(2 * radius_arcmin * 60.0 / (scale * binf))))
    worst = np.min(np.stack(depths), axis=0) * overlap
    score = uniform_filter(worst.astype(np.float32), box, mode="constant", cval=0.0)
    coverage = uniform_filter(overlap.astype(np.float32), box, mode="constant", cval=0.0)
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    ra, dec = wcs.all_pix2world([[(ix + 0.5) * binf - 0.5, (iy + 0.5) * binf - 0.5]], 0)[0]
    log.info(
        "  common centre %.5f %.5f  (%.1f%% of the box covered by all %d bands; "
        "the field's all-band overlap is %.2f%% of the mosaic)",
        ra, dec, 100 * coverage[iy, ix], len(rms_paths), 100 * overlap.mean(),
    )
    return float(ra), float(dec)


@dataclass
class FieldFiles:
    """One field's inputs: F444W image, weight and frame table, segmap, catalog, and per MIRI
    band its mosaic, rms map and frame table. Paths need not exist on this machine
    (``--latest``): ozify maps them to OzStar by basename."""

    sci_hi: Path
    wht_hi: Path
    csv_hi: Path
    segmap: Path
    catalog: Path
    bands: dict[str, tuple[Path, Path, Path]] = field(default_factory=dict)  # band -> sci, rms, csv


def local_files(rel: Release) -> FieldFiles | None:
    """The inputs of ``rel`` found in the staged tree under ``DATA``; None if incomplete."""
    root = DATA / rel.local
    log.info("=== %s", rel.local)

    sci_hi = _find(root / rel.nircam, "*-f444w-clear_drc_sci_bkgsub.fits", "F444W bkgsub sci")
    # The bkgsub sci breaks the automatic '_sci.fits' -> '_wht.fits' guess,
    # so name the weight map explicitly (needed by the SNR-weighted build
    # schemes and by repair_saturated).
    wht_hi = _find(root / rel.nircam, "*-f444w-clear_drc_wht.fits", "F444W wht")
    csv_hi = _find(root / rel.nircam, "*-f444w-clear_wcs.csv", "F444W wcs csv")
    # both detection flavours ship a segmap; the SUPER catalog is keyed to the
    # ACS+WEBB chi-mean one, so take that
    segmap = _find_release(root, rel.seg_dir, "*ACS+WEBB*SEGMAP.fits", "segmap")
    catalog = _find_release(root, rel.cat_dir, "*ACS+WEBB*SUPER_CATALOG*.fits",
                            "SUPER catalog", exclude=CATALOG_EXCLUDE)
    if not all([sci_hi, wht_hi, csv_hi, segmap, catalog]):
        log.warning("  %s incomplete, skipped", rel.local)
        return None
    miri_dir = root / rel.miri
    if not miri_dir.exists():
        log.warning("  no MIRI directory %s", miri_dir)
        return None
    files = FieldFiles(sci_hi, wht_hi, csv_hi, segmap, catalog)
    for sci_lo in sorted(miri_dir.glob("*_drz_sci_extrabkg.fits")):
        band = sci_lo.name.split("-80mas-")[1].split("_")[0]  # e.g. "f770w"
        rms_lo = miri_dir / "rms_maps" / sci_lo.name.replace("_drz_sci_extrabkg", "_drz_rms_extrabkg")
        csv_lo = _one(sorted(miri_dir.glob(f"*_{band}_wcs.csv")), f"{band} wcs csv")
        if not rms_lo.exists():
            log.warning("  %s: no rms map %s, skipped (never the _drz_wht)", band, rms_lo.name)
            continue
        if csv_lo is None:
            log.warning("  %s: missing wcs csv, skipped", band)
            continue
        files.bands[band] = (sci_lo, rms_lo, csv_lo)
    return files


def latest_files(rel: Release, entry: dict) -> FieldFiles:
    """The inputs of one field of a ``minerva_latest.json`` scan, placed in the staged layout."""
    root = DATA / rel.local
    log.info("=== %s (scanned on arc)", rel.local)
    ver, inp = entry["versions"], entry["inputs"]
    miri = root / ver["miri"]
    return FieldFiles(
        sci_hi=root / ver["nircam"] / inp["sci_hi"]["name"],
        wht_hi=root / ver["nircam"] / inp["wht_hi"]["name"],
        csv_hi=root / ver["nircam"] / inp["csv_hi"]["name"],
        segmap=root / ver["segmap"] / inp["segmap"]["name"],
        catalog=root / ver["catalog"] / inp["catalog"]["name"],
        bands={band: (miri / b["sci_lo"]["name"], miri / "rms_maps" / b["wht_lo"]["name"],
                      miri / b["csv_lo"]["name"])
               for band, b in entry["bands"].items()},
    )


def band_configs(rel: Release, files: FieldFiles) -> list[dict]:
    """Build one config dict per MIRI band of ``files``."""
    sci_hi, wht_hi, csv_hi, segmap, catalog = (files.sci_hi, files.wht_hi, files.csv_hi,
                                               files.segmap, files.catalog)
    staged = staged_catalog(catalog)
    if not is_staged(staged):
        # The release Kron columns are empty for use_circle = 1 sources, so est3
        # would leave them without a total; stage first (also on OzStar).
        raise FileNotFoundError(
            f"no staged catalog {staged.name} for the release {catalog.name}: run "
            "minerva/stage_catalogs.py (or stage it on OzStar, examples/ozstar/README.md)")
    catalog, phot_cols = staged, PHOT_STAGED
    log.info("  catalog: staged %s", staged.name)

    # One centre for the whole field when asked for, so every band measures the
    # same sources. Only worth it where the bands overlap poorly enough that
    # per-band centres would land in disjoint places. Trial centres need the rms
    # maps on this machine; without them the run is full field.
    have_rms = all(rms.exists() for _, rms, _ in files.bands.values())
    shared = None
    if rel.common_center and files.bands and have_rms:
        shared = common_patch([rms for _, rms, _ in files.bands.values()], R_TRIAL_ARCMIN)

    configs = []
    for band, (sci_lo, rms_lo, csv_lo) in sorted(files.bands.items()):
        log.info("  %s", band)
        if rms_lo.exists():
            patch = shared or deepest_patch(rms_lo, R_TRIAL_ARCMIN)
        else:
            patch = None
            log.info("  %s: rms map not on this machine: no trial centre (full field)", band)
        configs.append(
            {
                "name": f"{rel.field}_{band}",
                "out_dir": f"{rel.field}_{band}",
                "sci_hi": str(sci_hi),
                "wht_hi": str(wht_hi),
                "segmap": str(segmap),
                "catalog": str(catalog),
                "csv_hi": str(csv_hi),
                "sci_lo": str(sci_lo),
                # the release rms map, read as 1/rms**2; never _drz_wht (see the module docstring)
                "wht_lo": str(rms_lo),
                "wht_lo_kind": "rms",
                "csv_lo": str(csv_lo),
                "filter_lo": band,
                "psf": {
                    "dir": str(PSF_DIR),
                    # No field in the grid names: stpsf takes instrument,
                    # detector, filter, OPD date and grid geometry, and no sky
                    # position, so one grid serves every field of that epoch.
                    "pattern_hi": r"STDPSF_NRC.._F444W_MJD\d+_GRID25_OS4",
                    "pattern_lo": rf"STDPSF_MIRI_{band.upper()}_MJD\d+_GRID9_OS4",
                    # 4.0 for every band: size sets the hi-res support too,
                    # and the F444W grids are only 4.09 arcsec across, so a
                    # larger stamp would measure the grid edge (see TODO.md).
                    # The reddest MIRI bands want more, once the NIRCam grids
                    # are regenerated at a larger FOV.
                    "size": 4.0,
                    # Stated explicitly rather than left to the default: these
                    # exposure lists span up to four years across a dozen or
                    # more epochs, the grids are MJD-tagged and looked up by
                    # nearest date, and any mode that collapses the list
                    # ("modal" returns a single date) throws that resolution
                    # away invisibly.
                    "date_mode": "all",
                    # "warn" until the rebuild cost is affordable, then
                    # "rebuild" (TODO.md). Never leave it "off": a grid built
                    # another way is a silent photometric difference.
                    "provenance": "warn",
                    "blur_fwhm": "default",
                },
                "footprint_filter": True,
                # In-memory saturation repair at load time: fill the wht=0
                # cores in the F444W template image with the fitted PSF,
                # flag the star-dominated segments (FLAG_SATURATED_TMPL
                # group ids -> one scene per star), and write the per-star
                # before/after comparison to <out_dir>/repaired/. Mosaics
                # on disk stay untouched.
                # The 30" halo grids for the flag model are derived from
                # pattern_hi ({prefix}_.._FOV30_GRID1_OS4) and built once
                # on demand, so no explicit repair_psf_pattern is needed.
                "repair_saturated": True,
                "repair_kwargs": {"min_buffer_snr": 200},
                "trial": (
                    {
                        "center": [round(patch[0], 5), round(patch[1], 5)],
                        "radius": R_TRIAL_ARCMIN,
                    }
                    if patch
                    else None
                ),
                "bg_filter_sigma": 64.0,
                "fit": {
                    # The released MINERVA and UNCOVER fluxes subtract the
                    # background map. Fitting the sky per scene (the default of
                    # a new config) changes F770W by 0.1 sigma: switch with a
                    # new catalog version, not within one.
                    "fit_sky": False,
                    "fit_astrometry_joint": True,
                    # larger scenes before the local threshold bisection kicks
                    # in, and no long-range gluing of underfilled scenes
                    # (radius in 40 mas reference pixels; 1000 px = 40").
                    # The cap now also binds through merge_small_scenes, and a
                    # scene costs quadratically in its size (the joint solve's
                    # Schur complement is dense), so it is a real ceiling
                    # rather than advice; matches FitConfig's default.
                    "scene_max_size": 1000,
                    "scene_max_merge_radius": 1000,
                    # Sized by encircled energy of the band's model PSF, not by
                    # a fixed angle: the same EE in every band is the same
                    # correction factor, so it cancels in a colour, and 0.50
                    # is the background-limited SNR optimum of the MIRI PSF
                    # (FitConfig, `aperture_ee`). The realized diameter is
                    # written to aper_<i>.
                    # APERTURE_DIAM_ARCSEC above stays as the record of the
                    # IDL-matched diameters, for runs that need to tie to
                    # Y. Asada's catalog with an explicit `aperture_diam`.
                    #
                    # The column names are the SUPER catalog's, the same in
                    # UDS, COSMOS and EGS, or the staged ones (PHOT_STAGED).
                    # `use_aper` is the catalog's own aperture (arcsec
                    # diameter): a source is measured in the larger of it and
                    # the encircled-energy aperture. `totcor_col`, or else the
                    # Kron columns, give totcor_cat, which ap_flux_cat and
                    # ap_flux_est3 need. `kron_radius_circ` is already the
                    # radius of the Kron aperture in arcsec (kron_radius *
                    # sqrt(a_image * b_image) * pixel scale), so kron_k stays
                    # at its default of 1.
                    "phot": {
                        "aperture_ee": 0.5,
                        "aperture_catalog": "use_aper",
                        **phot_cols,
                    },
                },
                "scene_plots": True,
            }
        )
    return configs


HEADER = """\
# MINERVA {local} {band_up} template-fitting run (mophongo.pipeline.RunConfig).
#
# Generated by examples/make_minerva_configs.py from the staged release
# {nircam} NIRCam / {miri} MIRI / {cat_dir} catalog. Follows uds_770_dr0.json:
# F444W background-subtracted mosaic as the template image, the release segmap
# and SUPER catalog (its staged copy from minerva/stage_catalogs.py when there
# is one), one 80 mas MIRI band fitted.
#
# MIRI weight: the release rms map, read as 1/rms**2 (wht_lo_kind "rms"); the
# _drz_wht is read noise only. trial.center is the deepest fully covered {r}
# arcmin patch of that map. Set "trial" to null for a full-field run.
#
# Run from examples/minerva/:  python -m mophongo.pipeline {name}.json
"""


def main(argv: list[str]) -> None:
    latest = None
    if "--latest" in argv:
        i = argv.index("--latest")
        scan_path = Path(argv[i + 1])
        latest = json.loads(scan_path.read_text())
        argv = argv[:i] + argv[i + 2:]
        log.info("release scanned on arc %s (%s)", latest["scanned"], scan_path)
    want = [a for a in argv if a in {r.field for r in RELEASES}]
    OUT.mkdir(exist_ok=True)
    written = 0
    for rel in RELEASES:
        if want and rel.field not in want:
            continue
        if latest is not None:
            if rel.field not in latest["fields"]:
                log.warning("=== %s not in the scan, skipped", rel.local)
                continue
            ver = latest["fields"][rel.field]["versions"]
            rel = replace(rel, nircam=ver["nircam"], miri=ver["miri"],
                          seg_dir=ver["segmap"], cat_dir=ver["catalog"])
            files = latest_files(rel, latest["fields"][rel.field])
        else:
            files = local_files(rel)
            if files is None:
                continue
        for cfg in band_configs(rel, files):
            path = OUT / f"{cfg['name']}.json"
            head = HEADER.format(
                local=rel.local,
                band_up=cfg["filter_lo"].upper(),
                nircam=rel.nircam,
                miri=rel.miri,
                cat_dir=rel.cat_dir,
                r=R_TRIAL_ARCMIN,
                name=cfg["name"],
            )
            path.write_text(head + json.dumps(cfg, indent=2) + "\n")
            written += 1
            log.info("  wrote %s", path.relative_to(OUT.parent))
    log.info("%d configs in %s", written, OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
