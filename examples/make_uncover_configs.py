"""Generate one :class:`~mophongo.pipeline.RunConfig` JSON per UNCOVERed MIRI
band of Abell 2744, from whatever is staged under ``UNCOVER/sci/miri/data``.

The Abell 2744 counterpart of ``make_minerva_configs.py``, and deliberately not
a second copy of it: every setting that is not a path, a name or a trial patch
is read from a MINERVA config (``minerva/uds_f770w.json``), so the two surveys
are fitted the same way by construction, and a change to the MINERVA settings
reaches these configs the next time they are generated.

What is specific to this field:

* the template image is the bCG- and ICL-subtracted F444W mosaic
  (``--template-image f444w``, the default again from 2026-12-18 after the
  trial lw3_v1, with ``fit.template_min_snr = 3``). ``--template-image lw3``
  is the inverse-variance stack of the bCG- and
  ICL-subtracted F277W, F356W and F444W mosaics of the UNCOVER v5.5
  photometry release, PSF-matched to F444W, made by onecat (``phot`` product;
  on OzStar ``mophongo_uncover/templates/lw3_v1``, README there) and staged
  into the NIRCam directory, with a cut at 5. Both are on
  the 40 mas grizli v7.2 grid and keep the F444W PSF (``csv_hi``);
* the segmentation map and SUPER catalog are the LW-detection ones;
* the MIRI mosaics are the UNCOVERed reductions, split into grizli-style
  ``_drz_sci`` / ``_err`` (ERR) / ``_ivar`` (1/ERR**2) files by
  ``UNCOVER/sci/miri/data/stage``. The standard fits weight with the ERR map,
  read as 1/ERR**2 (``"wht_lo_kind": "rms"``), never with the WHT extension,
  which is 1/VAR_RNOISE, read noise only (run1/run2 used it: their errors are
  off by up to 1.75x between programs, ``UNCOVER/sci/miri/noise_calib/v2``).
  The bCG fits use the same ERR map, zero outside the models
  (``_bcgfit_err``, also read as 1/ERR**2);
* the MIRI mosaics still hold the bCGs the template lacks, so each band gets a
  second config, ``a2744_<band>_bcgfit.json``, that fits the F444W bCG models
  (one piece per modeled galaxy) to the mosaic. The staging step ``bcgsub``
  turns that run into ``<stem>_bcgsub_drz_sci.fits``, which is what the
  standard config fits.
* sources below isophotal S/N 3 on the F444W template are not fitted
  (``fit.template_min_snr``; Ivo 2026-12-18; with LW3 the cut is 5, Ivo
  2026-12-16/17); between 3 and ``psf_wings_snrlo`` (5) the templates blend
  towards the PSF. This is
  the one fit setting set here and not taken from the MINERVA config. The bCG
  fits fit every model piece.

Usage (from ``examples/``)::

    python make_uncover_configs.py                     # every staged band
    python make_uncover_configs.py --radius 0.5        # trial radius, arcmin
    python make_uncover_configs.py --center 3.58 -30.39
    python make_uncover_configs.py --release 0.3 --catalog v5.5-setB --miri-version f1000w=0.3.1 ...
    python make_uncover_configs.py --template-image lw3     # the onecat LW3 stack, S/N cut 5
    python make_uncover_configs.py --template-min-snr 0 --suffix _nocut   # every source fitted

Outputs go to ``examples/uncovered/a2744_<band>.json`` and
``a2744_<band>_bcgfit.json``. Per band, in ``examples/uncovered/``::

    python -m mophongo.pipeline a2744_f770w_bcgfit.json
    python <data>/stage/stage_uncover.py bcgsub --config a2744_f770w_bcgfit.json
    python -m mophongo.pipeline a2744_f770w.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path

from make_minerva_configs import PSF_DIR, _find, deepest_patch

log = logging.getLogger("configs")

HERE = Path(__file__).resolve().parent
DATA = Path("/Users/ivo/Astro/PROJECTS/UNCOVER/sci/miri/data")
OUT = HERE / "uncovered"
#: The MINERVA config every fit setting is taken from.
TEMPLATE = HERE / "minerva" / "uds_f770w.json"

#: Trial-patch radius in arcmin. Smaller than MINERVA's 3.0: this is a first
#: check that the staged inputs go through the pipeline, on a field where the
#: deepest MIRI pointing is a few arcmin across.
R_TRIAL_ARCMIN = 0.5


@dataclass(frozen=True)
class TemplateImage:
    """A template (hi-res) image staged in the NIRCam directory, with the S/N cut that goes with it."""

    tag: str  # in the staged names: ``*_<tag>_bcgs_{sci,wht}_*matched<sfx>.fits``
    label: str  # for the config header
    #: ``fit.template_min_snr``: isophotal S/N on this image below which a
    #: source gets no template. Many of the faintest catalog sources are not
    #: real, and each one fitted is a free amplitude that can take its
    #: neighbors' flux. 0 fits every source.
    min_snr: float


#: The template images by ``--template-image`` name, each with its S/N cut:
#: LW3 at 5 (Ivo, 2026-12-16: "let's just set a min SNR = 5 on the template
#: image"; 2026-12-17: "the cut needs to go in the LW3 template"), F444W at 3
#: (Ivo, 2026-12-18). On the QA window of lw3_v1, S/N >= 5 keeps 63% of the
#: segments on LW3 and 40% on F444W.
TEMPLATE_IMAGES = {
    "lw3": TemplateImage("lw3", "bCG-subtracted F277W+F356W+F444W stack (onecat), PSF-matched to F444W", 5.0),
    "f444w": TemplateImage("f444w", "bCG-subtracted F444W", 3.0),
}
#: F444W with a cut at 3 (2026-12-18, trial lw3_v1 on A2744 F770W: LW3 gives no
#: est3 gain, since the errors are MIRI-noise limited, and fits bright cores
#: worse, where its PSF matching ran over saturated F277W cores; the cut leaves
#: the kept fluxes unchanged; Ivo: "for now assume default template_min_snr = 3").
DEFAULT_TEMPLATE_IMAGE = "f444w"

#: Config keys this generator sets. Everything else is the template's.
OWN_KEYS = ("name", "out_dir", "sci_hi", "wht_hi", "segmap", "catalog",
            "csv_hi", "sci_lo", "wht_lo", "wht_lo_kind", "csv_lo", "filter_lo", "trial")


#: Detection-catalog columns named by the ``phot`` block. The block comes from
#: the MINERVA config, whose SUPER catalog spells the two flux columns
#: ``fauto_KRON`` / ``faper_KRON``; these are the UNCOVER v5.4.1 SUPER
#: catalog's. ``totcor_col`` is the catalog's aperture-to-total and is what
#: the run uses. It names ``tot_cor_cen``, which the staging derives from the
#: catalog's ``tot_cor``: v5.4.1 measured its apertures one pixel off the
#: sources (aperpy issue, astrowhit/aperpy PR 1), and ``tot_cor_cen`` is the
#: same total over the flux of a centered aperture. A remade catalog (v5.5)
#: gets its own ``tot_cor`` (``TOTCOR_COL`` below). The three Kron columns are
#: kept so that every run logs how the correction rebuilt from them compares.
#: The catalog leaves ``kron_radius_circ`` empty for the 39% of its
#: sources it corrects as point sources (``use_circle = 1``), which would
#: leave their ``totcor_cat``, ``ap_flux_cat`` and ``ap_flux_est3`` unset. The
#: ``_filled`` columns are added at staging and carry the catalog's own
#: convention for those sources: Kron flux = aperture flux, Kron radius =
#: aperture radius. For all other sources they equal ``fauto_<stack>`` and
#: ``kron_radius_circ``.
PHOT_COLUMNS = {
    "aperture_catalog": "use_aper",  # arcsec diameter of the color aperture
    "totcor_col": "tot_cor_cen",
    "kron_flux_col": "fauto_filled",
    "aper_flux_col": "faper_f277w+f356w+f444w",
    "kron_radius_col": "kron_radius_circ_filled",  # arcsec
}

#: ``totcor_col`` by catalog release directory. v5.5 (2026-12-08) centers its
#: apertures, so its own ``tot_cor`` is the one to use; v5.4.1 needs the
#: staged ``tot_cor_cen``. Its ``kron_radius_circ`` is still empty for the
#: ``use_circle = 1`` sources, so the ``_filled`` columns stay. v5.5 set C
#: scales each row by ``tot_cor_abc / tot_cor`` (ABC-Kron) and keeps set B
#: where ABC-Kron has no value; the staging writes that rule as ``tot_cor_c``.
TOTCOR_COL = {"v5.4.1": "tot_cor_cen", "v5.5-setC": "tot_cor_c"}
DEFAULT_TOTCOR_COL = "tot_cor"

#: MIRI version in a staged mosaic name, ``...-uncovered-v0.3.1-80mas-f1000w_...``
MIRI_VERSION_RE = re.compile(r"-v(?P<version>[\d.]+)-80mas-")


@dataclass(frozen=True)
class Release:
    """The staged directories of one field."""

    field: str  # run-name prefix, e.g. "a2744"
    local: str  # local directory under DATA
    nircam: str  # NIRCam mosaic version directory, e.g. "n7.2"
    miri: str  # MIRI mosaic version directory, e.g. "m0.2"
    catalog: str  # catalog release directory, e.g. "v5.4.1"
    #: name suffix of the staged F444W-grid files: v0.2 nests in the F444W grid
    #: cropped by one row (``_row1``), v0.3 in the uncropped grid (no suffix)
    hi_suffix: str = "_row1"


#: By MIRI release. v0.3 lives on OzStar only (``UNCOVER/sci/miri/data/stage/
#: ozstar_v0.3``): generate its configs there, ``--release 0.3 --data
#: <B>/uncover --out <dir>``, and ozify them with ``<B>/data`` as the data dir.
RELEASES = {
    "0.2": Release("a2744", "A2744", "n7.2", "m0.2", "v5.4.1", "_row1"),
    "0.3": Release("a2744", "A2744", "n7.2", "m0.3", "v5.4.1", ""),
}


def bcgfit_config(standard: dict, rel: Release, band: str, models: Path,
                  labels: Path, pieces: Path, wht_lo: Path, sci_lo: Path) -> dict:
    """The config that fits the bCG models to one MIRI mosaic.

    It is the standard config with the model image as template, its per-galaxy
    pieces as sources, and a weight map that is zero outside the models. The
    pieces tile the model, so they are used as they are: no PSF-wing extension
    (it would add flux across the cuts between neighbours) and no saturated-star
    repair. The patch is the model's bounding box, from the label map's header.
    """
    from astropy.io import fits

    hdr = fits.getheader(labels)
    cfg = copy.deepcopy(standard)
    cfg.update(
        name=f"{rel.field}_{band}_bcgfit",
        out_dir=f"{rel.field}_{band}_bcgfit",
        sci_hi=str(models),
        segmap=str(labels),
        catalog=str(pieces),
        sci_lo=str(sci_lo),
        wht_lo=str(wht_lo),
        wht_lo_kind="rms",                     # the ERR map, zero outside the models (staging step 'bcgs')
        trial={"center": [hdr["BCGRA"], hdr["BCGDEC"]],
               "radius": hdr["BCGRAD"], "margin": hdr["BCGMARG"]},
        repair_saturated=False,
    )
    cfg["fit"]["extend_mode"] = "none"
    # every piece is fitted: a dropped piece would leave its share of the model unfitted
    cfg["fit"]["template_min_snr"] = 0.0
    # the piece catalog has positions and nothing else
    cfg["fit"]["phot"].update(dict.fromkeys(PHOT_COLUMNS))
    return cfg


def template_settings() -> dict:
    """The MINERVA config with everything this generator owns removed."""
    cfg = json.loads(re.sub(r"(?m)^\s*#.*$", "", TEMPLATE.read_text()))
    for key in OWN_KEYS:
        cfg.pop(key, None)
    cfg["psf"].pop("pattern_lo")
    return cfg


def _find_hi(root: Path, pattern: str, rel: Release, what: str) -> Path | None:
    """``_find`` for a file on the F444W grid, in the release's cropped or uncropped spelling."""
    if not root.exists():
        log.warning("  no directory %s", root)
        return None
    hits = sorted(root.rglob(pattern.format(sfx=rel.hi_suffix)))
    if not rel.hi_suffix:                      # the uncropped name must not pick up a _row1 file
        hits = [h for h in hits if "_row1" not in h.name]
    if not hits:
        log.warning("  missing %s", what)
        return None
    return hits[0]


def band_configs(rel: Release, radius: float,
                 center: tuple[float, float] | None, suffix: str = "",
                 miri_versions: dict[str, str] | None = None,
                 template_image: str = DEFAULT_TEMPLATE_IMAGE,
                 min_snr: float | None = None) -> list[dict]:
    """Build one config dict per staged MIRI band of ``rel``.

    ``suffix`` is appended to the run name and output directory, for a variant
    that should sit beside the standard run (a second trial patch, say).
    ``miri_versions`` maps a band to the MIRI version of its mosaic where that
    is not the release's, e.g. ``{"f1000w": "0.3.1"}``; both mosaics are
    staged in the release directory, and only the named one is used.
    ``template_image`` names the template image (``TEMPLATE_IMAGES``);
    ``min_snr`` overrides its S/N cut, the standard configs'
    ``fit.template_min_snr`` (0 fits every source).
    """
    miri_versions = miri_versions or {}
    from mophongo.mock_mosaic import DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC

    root = DATA / rel.local
    log.info("=== %s (MIRI %s)", rel.local, rel.miri)
    image = TEMPLATE_IMAGES[template_image]
    min_snr = image.min_snr if min_snr is None else min_snr
    sci_hi = _find_hi(root / rel.nircam, f"*_{image.tag}_bcgs_sci_*matched{{sfx}}.fits", rel,
                      f"{image.tag} bcgs sci (template image)")
    wht_hi = _find_hi(root / rel.nircam, f"*_{image.tag}_bcgs_wht_*matched{{sfx}}.fits", rel,
                      f"{image.tag} bcgs wht (template weight)")
    csv_hi = _find(root / rel.nircam, "*-f444w-clear_wcs.csv", "F444W wcs csv")
    segmap = _find_hi(root / rel.catalog, "*_LW_SEGMAP{sfx}.fits", rel, "LW segmap")
    catalog = _find_hi(root / rel.catalog, "*_LW_SUPER_CATALOG{sfx}.fits", rel, "LW SUPER catalog")
    if not all([sci_hi, wht_hi, csv_hi, segmap]):
        log.warning("  %s incomplete, skipped; run the staging script", rel.local)
        return []
    if catalog is None:
        # the bCG fits need no catalog (their sources are the model pieces);
        # the standard fits wait for it (v0.3: the catalog with centered apertures)
        log.warning("  no staged SUPER catalog: bCG-fit configs only")

    # the bCG models the template had subtracted, split per galaxy
    bcgs = [_find_hi(root / rel.nircam, f"*_bcgs_models{kind}{{sfx}}.fits", rel, f"bCG models{kind}")
            for kind in ("", "_seg", "_cat")]
    if not all(bcgs):
        log.warning("  no staged bCG models: the standard configs fit the MIRI "
                    "mosaics as delivered, bCGs included")

    settings = template_settings()
    configs = []
    for sci_lo in sorted((root / rel.miri).glob("*_drz_sci.fits")):
        if "_bcg" in sci_lo.name:  # products of the bCG subtraction
            continue
        band = sci_lo.name.split("-80mas-")[1].split("_")[0]  # e.g. "f770w"
        version = MIRI_VERSION_RE.search(sci_lo.name)["version"]
        if version != miri_versions.get(band, rel.miri.removeprefix("m")):
            continue
        stem = sci_lo.name.removesuffix("_drz_sci.fits")
        err_lo = sci_lo.with_name(f"{stem}_err.fits")
        csv_lo = sci_lo.with_name(f"{stem}_wcs.csv")
        if not err_lo.exists() or not csv_lo.exists():
            log.warning("  %s: missing ERR map or wcs csv, skipped (staging step 'miri')", band)
            continue
        log.info("  %s", band)
        if band not in DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC:
            log.warning("  %s has no default PSF broadening: psf.blur_fwhm "
                        "'default' means none for this band", band)
        patch = center or (deepest_patch(err_lo, radius) if radius > 0 else None)

        cfg = copy.deepcopy(settings)
        cfg["psf"]["dir"] = str(PSF_DIR)
        cfg["psf"]["pattern_lo"] = rf"STDPSF_MIRI_{band.upper()}_MJD\d+_GRID9_OS4"
        cfg["fit"]["phot"].update(PHOT_COLUMNS,
                                  totcor_col=TOTCOR_COL.get(rel.catalog, DEFAULT_TOTCOR_COL))
        cfg["fit"]["template_min_snr"] = float(min_snr)
        own = {
            "name": f"{rel.field}_{band}{suffix}",
            "out_dir": f"{rel.field}_{band}{suffix}",
            "sci_hi": str(sci_hi),
            "wht_hi": str(wht_hi),
            "segmap": str(segmap),
            "catalog": str(catalog) if catalog else "",
            "csv_hi": str(csv_hi),
            "sci_lo": str(sci_lo),
            "wht_lo": str(err_lo),
            "wht_lo_kind": "rms",
            "csv_lo": str(csv_lo),
            "filter_lo": band,
            "trial": (
                {"center": [round(patch[0], 5), round(patch[1], 5)],
                 "radius": radius}
                if patch and radius > 0 else None
            ),
        }
        standard = {**own, **cfg}
        wht_bcgfit = sci_lo.with_name(f"{stem}_bcgfit_err.fits")
        sci_sub = sci_lo.with_name(f"{stem}_bcgsub_drz_sci.fits")
        if all(bcgs) and wht_bcgfit.exists():
            configs.append(bcgfit_config(standard, rel, band, *bcgs, wht_bcgfit, sci_lo))
            standard["sci_lo"] = str(sci_sub)
            if not sci_sub.exists():
                log.warning("  %s: %s is not there yet; run %s_%s_bcgfit and the "
                            "staging step 'bcgsub' first", band, sci_sub.name,
                            rel.field, band)
        elif sci_sub.exists():
            # subtracted with another version's bCG fit (F1000W v0.3.1: the
            # v0.3 model, zero where v0.3.1 moved pixels), so no bCG-fit config
            log.info("  %s: %s, no bCG fit of its own", band, sci_sub.name)
            standard["sci_lo"] = str(sci_sub)
        elif all(bcgs):
            log.warning("  %s: no bCG-fit ERR map (staging step 'bcgs'); the "
                        "config fits the mosaic as delivered", band)
        if catalog:
            configs.append(standard)
    return configs


HEADER = """\
# UNCOVER Abell 2744 {band_up} template-fitting run (mophongo.pipeline.RunConfig).
#
# Generated by examples/make_uncover_configs.py from the staged release
# {nircam} NIRCam / {miri} MIRI / {catalog} catalog. Every fit, PSF and repair
# setting is copied from examples/minerva/{template}; only the inputs, the
# name, the trial patch, the template image and its S/N cut
# (fit.template_min_snr) are this field's own.
#
# Template image: {template_image}, 40 mas. Fitted: one 80 mas MIRI band,
# {fitted}.
# Set "trial" to null for a full-field run.
#
# Run from examples/uncovered/:  python -m mophongo.pipeline {name}.json
"""

HEADER_BCGFIT = """\
# UNCOVER Abell 2744 {band_up}: fit of the F444W bCG models to the MIRI mosaic.
#
# Generated by examples/make_uncover_configs.py. The template image is the
# combined bCG model the UNCOVER team subtracted from F444W, split into one
# piece per modeled galaxy; the weight map is zero outside the models, and the
# patch is the models' bounding box. Every other setting is the standard
# run's, except extend_mode (the pieces tile the model) and the star repair.
#
# This run's residual becomes the bCG-subtracted mosaic the standard run fits:
#
#   python -m mophongo.pipeline {name}.json
#   python <data>/stage/stage_uncover.py bcgsub --config {name}.json
"""


def main() -> None:
    global DATA, OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radius", type=float, default=R_TRIAL_ARCMIN,
                    help="trial-patch radius in arcmin; 0 writes full-field configs")
    ap.add_argument("--center", type=float, nargs=2, metavar=("RA", "DEC"),
                    help="trial-patch centre in degrees, for every band; "
                         "default is each band's deepest covered patch")
    ap.add_argument("--suffix", default="",
                    help="append to the run names, e.g. _offcore, to write a "
                         "variant beside the standard configs")
    ap.add_argument("--release", choices=sorted(RELEASES), default="0.2", help="MIRI release")
    ap.add_argument("--catalog",
                    help="catalog release directory under A2744/, e.g. v5.5-setB "
                         "(default: the release's, v5.4.1)")
    ap.add_argument("--miri-version", nargs="+", default=[], metavar="BAND=VERSION",
                    help="a band's mosaic from another MIRI version, e.g. f1000w=0.3.1")
    ap.add_argument("--template-image", choices=sorted(TEMPLATE_IMAGES), default=DEFAULT_TEMPLATE_IMAGE,
                    help="template image staged in the NIRCam directory: lw3 (the "
                         "F277W+F356W+F444W stack, S/N cut 5) or f444w (default, S/N cut 3)")
    ap.add_argument("--template-min-snr", type=float,
                    help="override the template image's S/N cut (fit.template_min_snr); "
                         "0 fits every source")
    ap.add_argument("--data", type=Path, default=DATA,
                    help="staging root holding A2744/<version>/ (default: the laptop's)")
    ap.add_argument("--out", type=Path, default=OUT, help="where the configs go")
    args = ap.parse_args()

    DATA, OUT = args.data, args.out
    OUT.mkdir(parents=True, exist_ok=True)
    written = 0
    rel = RELEASES[args.release]
    if args.catalog:
        rel = replace(rel, catalog=args.catalog)
    miri_versions = dict(kv.lower().split("=", 1) for kv in args.miri_version)
    for rel in [rel]:
        center = tuple(args.center) if args.center else None
        for cfg in band_configs(rel, args.radius, center, args.suffix, miri_versions,
                                args.template_image, args.template_min_snr):
            path = OUT / f"{cfg['name']}.json"
            is_bcgfit = cfg["name"].endswith("_bcgfit")
            head = (HEADER_BCGFIT if is_bcgfit else HEADER).format(
                band_up=cfg["filter_lo"].upper(), nircam=rel.nircam,
                miri=rel.miri, catalog=rel.catalog, template=TEMPLATE.name,
                name=cfg["name"], template_image=TEMPLATE_IMAGES[args.template_image].label,
                fitted=("bCGs subtracted" if "_bcgsub_" in cfg["sci_lo"]
                        else "as delivered (bCGs included)"),
            )
            # written whole or not at all: a release may be reading the
            # configs while another band's are regenerated
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(head + json.dumps(cfg, indent=2) + "\n")
            tmp.replace(path)
            written += 1
            log.info("  wrote %s", path.name)
    log.info("%d configs in %s", written, OUT)


if __name__ == "__main__":
    main()
