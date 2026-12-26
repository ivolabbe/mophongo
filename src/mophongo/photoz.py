"""EAZY photometric redshifts: a release run repeated with the mophongo bands added.

A release photo-z run is described by three small files that EAZY writes next to
its output: the parameter file (``*.zphot.param``), the translate file
(``*.zphot.translate``, catalog column to filter number) and the zeropoint file
(``*.zphot.zeropoint``, the multiplicative corrections the run applied).
:class:`EazySetup` reads them, :meth:`EazySetup.with_bands` adds the bands of a
value-added catalog (the mophongo MIRI totals, :mod:`mophongo.value_added`) with
unit zeropoints, and :func:`run` fits a catalog with that setup. The added bands
are then the only difference from the release run, which :func:`run` checks on
a random subset (``subset``) before a full fit is worth its hours.

EAZY (eazy-py) is imported inside the functions that need it, so mophongo does
not depend on it. The templates and ``FILTER.RES.latest`` come from an
eazy-photoz checkout (``inputs``) and are linked into the output directory,
because a template list names its templates relative to the working directory.

The survey scripts supply the release files and the catalog
(``examples/minerva/run_eazy.py``; UNCOVER ``eazy/run_eazy.py``).
"""
from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy.table import MaskedColumn, Table

logger = logging.getLogger(__name__)

#: ``NOT_OBS_THRESHOLD`` of a run with MIRI bands: below any real flux, so no measured flux is left out.
NOT_OBS_THRESHOLD = "-1e9"
#: ``NOT_OBS_THRESHOLD`` of the release setups, in units of 10 nJy.
RELEASE_THRESHOLD = -90.0
#: Fluxes below :data:`RELEASE_THRESHOLD` and below this S/N are artifacts, not noise: they stay out of the fit.
SNR_MIN = -5.0

#: MIRI imaging filters: band -> number in eazy-photoz ``FILTER.RES.latest``.
MIRI_FILTERS: dict[str, int] = {
    "f560w": 395, "f770w": 396, "f1000w": 397, "f1130w": 398, "f1280w": 399,
    "f1500w": 400, "f1800w": 401, "f2100w": 402, "f2550w": 403,
}
#: Rest-frame filters of the MINERVA ``zout`` tables besides U, B, V and J: 1400 and
#: 2800 A top hats, GALEX FUV and NUV, SDSS ugriz, 2MASS JHK, synthetic u, g, i.
RF_FILTERS: tuple[int, ...] = (270, 274, 120, 121, 156, 157, 158, 159, 160, 161, 162, 163,
                               414, 415, 416)
#: Parameters naming files of the run that wrote them; :func:`run` sets them.
RUN_KEYS = ("CATALOG_FILE", "CATALOG_FORMAT", "MAIN_OUTPUT_FILE", "OUTPUT_DIRECTORY", "FILTERS_RES")
#: eazy-photoz files :func:`run` links into the output directory.
INPUT_NAMES = ("templates", "FILTER.RES.latest", "FILTER.RES.latest.info")
TRUE = ("y", "yes", "true", "1", "1.0")


def _pairs(path: Path) -> dict[str, str]:
    """``KEY value`` lines of an EAZY text file, in order; ``#`` starts a comment."""
    pairs: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        words = line.split("#", 1)[0].split()
        if len(words) >= 2:
            pairs[words[0]] = words[1]
    return pairs


@dataclass
class EazySetup:
    """One EAZY run: its parameters, translate file and zeropoints.

    Attributes:
        params: Parameter file entries, values as written.
        translate: Catalog column -> ``F<n>`` (flux) or ``E<n>`` (error).
        zeropoints: Filter number -> multiplicative zeropoint correction; a
            filter not listed is not corrected (EAZY's default of 1).
        source: Where the setup was read from, for the log and the table header.
    """

    params: dict[str, str]
    translate: dict[str, str]
    zeropoints: dict[int, float] = field(default_factory=dict)
    source: str = ""

    @classmethod
    def read(cls, param: Path, translate: Path, zeropoint: Path | None = None) -> EazySetup:
        """Reads a run's ``.param``, ``.translate`` and (optional) ``.zeropoint`` files."""
        zps = {int(k.lstrip("F")): float(v) for k, v in _pairs(zeropoint).items()} if zeropoint else {}
        return cls(_pairs(param), _pairs(translate), zps, Path(param).name)

    @classmethod
    def from_dir(cls, directory: Path) -> EazySetup:
        """The setup in ``directory``: its one ``*.param``, ``*.translate`` and ``*.zeropoint``."""
        directory = Path(directory)
        found = {}
        for suffix in ("param", "translate", "zeropoint"):
            hits = sorted(directory.glob(f"*.{suffix}"))
            if len(hits) > 1 or (not hits and suffix != "zeropoint"):
                raise FileNotFoundError(f"{directory}: expected one *.{suffix}, found {len(hits)}")
            found[suffix] = hits[0] if hits else None
        setup = cls.read(found["param"], found["translate"], found["zeropoint"])
        return replace(setup, source=directory.name)

    def bands(self) -> dict[str, int]:
        """Band -> filter number, for every ``f_<band>`` column of the translate file."""
        return {c[2:]: int(v[1:]) for c, v in self.translate.items()
                if c.startswith("f_") and v.startswith("F")}

    def with_bands(self, bands: dict[str, int], zeropoint: float = 1.0) -> EazySetup:
        """The setup with ``f_<band>``/``e_<band>`` of ``bands`` fitted, at ``zeropoint``.

        A band the setup already fits keeps its filter and takes the new zeropoint.
        ``NOT_OBS_THRESHOLD`` becomes :data:`NOT_OBS_THRESHOLD`: eazy leaves out every
        flux below it, and the release's -90 drops real, noisy MIRI fluxes in units of
        10 nJy. :func:`run` then takes out missing bands and artifacts (:func:`leave_out`).
        """
        translate, zps = dict(self.translate), dict(self.zeropoints)
        for band, number in bands.items():
            translate[f"f_{band}"], translate[f"e_{band}"] = f"F{number}", f"E{number}"
            zps[int(number)] = float(zeropoint)
        params = {**self.params, "NOT_OBS_THRESHOLD": NOT_OBS_THRESHOLD}
        return replace(self, params=params, translate=translate, zeropoints=zps)

    def write(self, directory: Path, stem: str, catalog: Path) -> tuple[Path, Path, Path]:
        """Writes ``<stem>.zphot.{param,translate,zeropoint}`` for a run on ``catalog``.

        The run keys (:data:`RUN_KEYS`) are set for a run in ``directory``, with
        ``FILTER.RES.latest`` linked there; every other parameter is the release's.
        """
        directory = Path(directory)
        params = dict(self.params)
        params.update(CATALOG_FILE=str(catalog), CATALOG_FORMAT="fits",
                      MAIN_OUTPUT_FILE=str(directory / f"{stem}.eazypy"),
                      OUTPUT_DIRECTORY=str(directory), FILTERS_RES="FILTER.RES.latest")
        width = max(len(k) for k in params) + 2
        paths = tuple(directory / f"{stem}.zphot.{s}" for s in ("param", "translate", "zeropoint"))
        paths[0].write_text(f"# from {self.source}\n" + "".join(f"{k:<{width}}{v}\n" for k, v in params.items()))
        paths[1].write_text("".join(f"{c} {v}\n" for c, v in self.translate.items()))
        paths[2].write_text("".join(f"F{n} {z:.6f}\n" for n, z in self.zeropoints.items()))
        return paths


def leave_out(ez: object) -> tuple[int, int]:
    """Takes missing bands and artifacts out of the fit of ``ez``, an eazy-py ``PhotoZ``, before it runs.

    eazy adds the systematic error in quadrature before it looks for errors <= 0, so a missing
    band given as -99 +- -99 becomes -99 +- 99. Only ``NOT_OBS_THRESHOLD`` = -90 kept it out.
    The same threshold kept out strongly negative artifacts, such as cores of saturated stars.

    Returns:
        The number of missing entries and of artifacts (``RELEASE_THRESHOLD``, ``SNR_MIN``).
    """
    missing = ~(ez.efnu_orig > 0) | ~np.isfinite(ez.fnu)
    artifact = ~missing & (ez.fnu <= RELEASE_THRESHOLD) & (ez.fnu < SNR_MIN * ez.efnu_orig)
    ez.efnu[missing | artifact] = -1.0
    ez.set_ok_data()
    if hasattr(ez, "tef_lnp"):  # computed at the start, with the bands counted then
        ez.compute_tef_lnp()
    return int(missing.sum()), int(artifact.sum())


def load_h5(h5: Path) -> object:
    """An eazy-py ``PhotoZ`` from a ``.eazypy.h5``, with the bands that the run fitted.

    ``eazy.hdf5.initialize_from_hdf5`` gives missing bands -99 +- 99 and refits the templates at
    the stored redshift. With a threshold below -99 it fits those too. Here they are NaN, as in
    the catalog, and ``cat/ok_data`` alone says what was fitted. Call it in the run's directory.
    """
    from unittest import mock

    import eazy.hdf5
    import h5py

    read_cat, read_param = eazy.hdf5.cat_from_hdf5, eazy.hdf5.param_from_hdf5

    def cat_from_hdf5(path: str) -> tuple:
        cat, trans = read_cat(path)
        with h5py.File(path, "r") as f:
            missing = ~f["cat/ok_data"][()]
            for kind in ("flux_columns", "err_columns"):
                for j, name in enumerate(f[f"cat/{kind}"].asstr()[:]):
                    cat[name][missing[:, j]] = np.nan
        return cat, trans

    def param_from_hdf5(path: str) -> object:
        param = read_param(path)
        param["NOT_OBS_THRESHOLD"] = float(NOT_OBS_THRESHOLD)
        return param

    with mock.patch.multiple(eazy.hdf5, cat_from_hdf5=cat_from_hdf5, param_from_hdf5=param_from_hdf5):
        return eazy.hdf5.initialize_from_hdf5(str(h5), verbose=False)


def mask_flagged(cat: Table, bands: list[str], mask_flag: int) -> dict[str, int]:
    """Masks ``f_``/``e_<band>`` where ``miri_flag_<band>`` has any bit of ``mask_flag``.

    Returns:
        The number of fluxes masked per band.
    """
    counts = {}
    for band in bands:
        hit = (np.asarray(cat[f"miri_flag_{band}"]) & mask_flag) > 0
        for prefix in ("f", "e"):
            name = f"{prefix}_{band}"
            if not isinstance(cat[name], MaskedColumn):
                cat[name] = MaskedColumn(cat[name])
            cat[name].mask = np.asarray(cat[name].mask) | hit
        counts[band] = int(hit.sum())
    return counts


def uvj_class(u_v: np.ndarray, v_j: np.ndarray) -> np.ndarray:
    """UVJ class: 1 quiescent, 0 star forming, -1 out of bounds or no color (UNCOVER release convention)."""
    u_v, v_j = np.asarray(u_v, float), np.asarray(v_j, float)
    cut = 0.72 * v_j + 0.75
    cut[v_j >= 1.6] = 1e20
    cut[v_j < 0.9] = 1.4
    out = np.where(u_v >= cut, 1.0, 0.0)
    out[(u_v > 2.4) | (u_v < 0.0) | (v_j < -0.6) | (v_j > 2.0)] = -1
    out[~np.isfinite(u_v) | ~np.isfinite(v_j)] = -1
    return out


def rest_colors(zout: Table) -> tuple[np.ndarray, np.ndarray]:
    """Rest-frame U-V and V-J (AB) from ``restU``, ``restV`` and ``restJ`` of a zout; NaN without both fluxes.

    EAZY writes -99 for all three where a source has no fit, so their plain ratio would be 1, a color of 0.
    """
    flux = {b: np.ma.filled(np.ma.asarray(zout[f"rest{b}"], float), np.nan) for b in "UVJ"}
    flux = {b: np.where(f > 0, f, np.nan) for b, f in flux.items()}
    return -2.5 * np.log10(flux["U"] / flux["V"]), -2.5 * np.log10(flux["V"] / flux["J"])


def dz_stats(z_new: np.ndarray, z_ref: np.ndarray) -> dict[str, float]:
    """|dz|/(1+z) of ``z_new`` against ``z_ref``: median, 95th percentile, fractions above 0.02 and 0.15."""
    z_new, z_ref = np.asarray(z_new, float), np.asarray(z_ref, float)
    ok = np.isfinite(z_new) & np.isfinite(z_ref) & (z_ref > 0)
    dz = np.abs(z_new[ok] - z_ref[ok]) / (1 + z_ref[ok])
    return {"n": int(ok.sum()), "median": float(np.median(dz)), "p95": float(np.percentile(dz, 95)),
            "above_0.02": float(np.mean(dz > 0.02)), "above_0.15": float(np.mean(dz > 0.15))}


def link_inputs(inputs: Path, directory: Path) -> None:
    """Links the eazy-photoz templates and filter file of ``inputs`` into ``directory``."""
    for name in INPUT_NAMES:
        source, link = Path(inputs).resolve() / name, Path(directory) / name
        if not source.exists():
            raise FileNotFoundError(f"{source}: not an eazy-photoz checkout (no {name})")
        if not link.exists():
            link.symlink_to(source)


def zeropoint_lines(f_numbers: list[int], zp: list[float], names: list[str]) -> str:
    """An EAZY ``.zeropoint`` file: ``F<n> <zp>  # <column>`` per band."""
    return "".join(f"F{int(n)} {float(z):.6f}  # {c}\n" for n, z, c in zip(f_numbers, zp, names))


def iterate_zeropoints(catalog: Path, setup: EazySetup, out: Path, inputs: Path, *, niter: int = 5,
                       min_snr: float = 10.0, min_bands: int = 6, n_proc: int = 8,
                       fixed: tuple[int, ...] = ()) -> Path:
    """Zeropoint corrections by the MINERVA and UNCOVER release recipe.

    The steps of aperpy ``src/eazy_photoz.py`` (``ITERATE_ZP``): ``niter`` times,
    fit the ``use_phot`` sources with S/N > ``min_snr`` in more than
    ``min_bands`` bands and update every band's zeropoint from the template
    residuals (``iterate_zp_templates``, templates fixed, error residuals from
    the second iteration on), normalized to ``PRIOR_FILTER``. The fit starts
    from the zeropoints of ``setup``: pass ``replace(setup, zeropoints={})``
    to start from 1, as the release does.

    Args:
        catalog: FITS catalog with the columns of the translate file and ``use_phot``.
        setup: The run; its translate file decides which bands enter.
        out: Output directory (created).
        inputs: eazy-photoz checkout (``templates/``, ``FILTER.RES.latest``).
        niter: Iterations (release: 5).
        min_snr: S/N a band must exceed to count (release: 10).
        min_bands: A source needs more than this many such bands (release: 6).
        n_proc: Processes for the fits.
        fixed: Filter numbers whose zeropoint stays at its start value: they
            enter every fit but are reset after each update (e.g. MIRI bands
            whose residuals reflect the templates more than the calibration).

    Returns:
        ``<stem>.zpiter.fits``: band, filter number, pivot (micron) and the
        zeropoint after each iteration (``zp_1`` ... ``zp_<niter>``); the final
        values are also written as ``<stem>.zpiter.zeropoint``. The sample of
        the last iteration is fitted once more with the final zeropoints, and
        ``<stem>.zpiter.resid.fits`` holds its residuals: ``id``, ``ra``,
        ``dec``, ``z`` and per band ``r_<band>`` = flux x zeropoint / model
        (NaN where the catalog S/N is below ``min_snr``), for maps of the zeropoint across the field.
    """
    import eazy
    import eazy.photoz

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    catalog = Path(catalog).resolve()
    link_inputs(inputs, out)
    stem = catalog.stem
    param, translate, zeropoint = setup.write(out, f"{stem}.zpiter", catalog)
    logger.info("eazy %s zeropoint iteration on %s; setup %s; %d bands; start %s", eazy.__version__,
                catalog.name, setup.source, len(setup.bands()),
                "from the setup's zeropoints" if setup.zeropoints else "at 1")
    with contextlib.chdir(out):
        ez = eazy.photoz.PhotoZ(param_file=str(param), translate_file=str(translate),
                                zeropoint_file=str(zeropoint) if setup.zeropoints else None,
                                load_prior=False, load_products=False)
        ez.cat = ez.cat.filled(-99)
        nbin = int(np.minimum(ez.NOBJ // 100, 180))
        hold = np.isin(np.asarray(ez.f_numbers), list(fixed))
        start = np.array(ez.zp, float)
        if hold.any():
            logger.info("zeropoints held fixed: %s", [c for c, h in zip(ez.flux_columns, hold) if h])
        steps = []
        for it in range(niter):
            sn = ez.fnu / ez.efnu
            clip = ((sn > min_snr).sum(axis=1) > min_bands) & (np.asarray(ez.cat["use_phot"]) == 1)
            logger.info("iteration %d: %d sources", it, int(clip.sum()))
            ez.iterate_zp_templates(idx=ez.idx[clip], update_templates=False, update_zeropoints=True,
                                    iter=it, n_proc=n_proc, save_templates=False, error_residuals=(it > 0),
                                    NBIN=nbin, get_spatial_offset=False)
            if hold.any():
                ez.zp[hold] = start[hold]
            steps.append(np.array(ez.zp, float))
            plt_close()
        # residuals of the last sample under the final zeropoints, per source, for spatial maps
        sample = ez.idx[clip]
        ez.fit_catalog(idx=sample, n_proc=n_proc, prior=False, beta_prior=False)
        # S/N from the catalog errors: error_residuals raised ez.efnu to the residual; a cut there drops large ones
        fnu, efnu, model = ez.fnu[sample] * ez.zp, ez.efnu_orig[sample], ez.fmodel[sample]
        good = ez.ok_data[sample] & (ez.fnu[sample] / efnu > min_snr) & (model > 0)
        ratio = np.where(good, fnu / np.where(model > 0, model, np.nan), np.nan)
        resid = Table({"id": np.asarray(ez.cat["id"])[sample], "z": np.asarray(ez.zbest)[sample]})
        for col in ("ra", "dec"):
            if col in ez.cat.colnames:
                resid[col] = np.asarray(ez.cat[col], float)[sample]
        for j, col in enumerate(ez.flux_columns):
            resid[f"r_{col.removeprefix('f_')}"] = ratio[:, j].astype(np.float32)
        plt_close()
    names = list(ez.flux_columns)
    table = Table({"band": [c.removeprefix("f_") for c in names], "f_number": np.asarray(ez.f_numbers, int),
                   "pivot": np.asarray(ez.pivot, float) / 1e4})
    for it, zp in enumerate(steps, start=1):
        table[f"zp_{it}"] = zp
    table.meta["EZSETUP"] = (setup.source[:68], "release setup")
    table.meta["EZCAT"] = (catalog.name[:68], "catalog")
    dest = out / f"{stem}.zpiter.fits"
    table.write(dest, overwrite=True)
    resid.write(out / f"{stem}.zpiter.resid.fits", overwrite=True)
    (out / f"{stem}.zpiter.zeropoint").write_text(zeropoint_lines(ez.f_numbers, steps[-1], names))
    logger.info("wrote %s", dest)
    return dest


def plt_close() -> None:
    """Closes the residual figures eazy opens in every iteration."""
    import matplotlib.pyplot as plt

    plt.close("all")


def run(catalog: Path, setup: EazySetup, out: Path, inputs: Path, *, n_proc: int = 8,
        mask_flag: int = 0, mask_bands: list[str] | None = None, subset: int = 0,
        seed: int = 1, rf_filters: tuple[int, ...] = RF_FILTERS, write_h5: bool = True) -> Path:
    """Fits ``catalog`` with ``setup`` in ``out``.

    Args:
        catalog: FITS catalog holding every column the translate file names.
        setup: The run, usually a release setup with bands added.
        out: Output directory (a version; created).
        inputs: eazy-photoz checkout holding ``templates/`` and ``FILTER.RES.latest``.
        n_proc: Processes for the fit.
        mask_flag: Leave out ``f_``/``e_<band>`` of ``mask_bands`` where
            ``miri_flag_<band>`` has any of these bits; 0 fits every flux.
        mask_bands: Bands ``mask_flag`` applies to (default: the MIRI bands fitted).
        subset: Fit only this many random rows (``use_phot == 1`` where the
            catalog has the column) and write ``<stem>.subset.fits`` with their
            ``id`` and ``z_phot``, to compare with the release before a full run.
        seed: Seed of the subset draw.
        rf_filters: Rest-frame filters besides U, B, V, J.
        write_h5: Write ``<stem>.eazypy.h5`` (the fit, for SED plots).

    Returns:
        The ``zout`` table (``<stem>.eazypy.zout.fits``), or the subset table.
    """
    import eazy
    import eazy.hdf5
    import eazy.photoz

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    catalog = Path(catalog).resolve()
    link_inputs(inputs, out)
    stem = catalog.stem
    if mask_flag:
        bands = mask_bands if mask_bands is not None else [b for b in setup.bands() if b in MIRI_FILTERS]
        cat = Table.read(catalog)
        counts = mask_flagged(cat, bands, mask_flag)
        logger.info("left out (miri_flag & %d): %s", mask_flag, counts)
        catalog = out / f"{stem}_masked{mask_flag}.fits"
        cat.write(catalog, overwrite=True)
    param, translate, zeropoint = setup.write(out, stem, catalog)
    prior = str(setup.params.get("APPLY_PRIOR", "n")).lower() in TRUE
    logger.info("eazy %s on %s; setup %s; %d bands", eazy.__version__, catalog.name, setup.source,
                len(setup.bands()))
    with contextlib.chdir(out):
        ez = eazy.photoz.PhotoZ(param_file=str(param), translate_file=str(translate),
                                zeropoint_file=str(zeropoint), load_prior=prior, load_products=False)
        ez.cat = ez.cat.filled(-99)
        ez.set_sys_err(positive=True)
        if float(setup.params.get("NOT_OBS_THRESHOLD", RELEASE_THRESHOLD)) < RELEASE_THRESHOLD:
            logger.info("left out: %d missing bands, %d artifacts below %.0f sigma", *leave_out(ez), SNR_MIN)
        sample = ez.idx
        if subset:
            pool = ez.idx[np.asarray(ez.cat["use_phot"]) == 1] if "use_phot" in ez.cat.colnames else ez.idx
            rng = np.random.default_rng(seed)
            sample = np.sort(rng.choice(pool, size=min(subset, len(pool)), replace=False))
        ez.fit_parallel(sample, n_proc=n_proc, prior=prior, beta_prior=False)
        if subset:
            dest = out / f"{stem}.subset.fits"
            Table({"id": np.asarray(ez.cat["id"])[sample],
                   "z_phot": np.asarray(ez.zbest)[sample]}).write(dest, overwrite=True)
            return dest
        zout, _ = ez.standard_output(prior=prior, beta_prior=False, rf_pad_width=0.5, rf_max_err=2,
                                     extra_rf_filters=list(rf_filters), n_proc=min(n_proc, 2),
                                     save_fits=False)
    u_v, v_j = rest_colors(zout)
    zout["u_v"], zout["v_j"], zout["uvj_class"] = u_v, v_j, uvj_class(u_v, v_j)
    zout.meta["EZSETUP"] = (setup.source[:68], "release setup the run repeats")
    zout.meta["EZCAT"] = (catalog.name[:68], "catalog fitted")
    dest = out / f"{stem}.eazypy.zout.fits"
    zout.write(dest, overwrite=True)
    if write_h5:
        import h5py

        h5 = out / f"{stem}.eazypy.h5"
        eazy.hdf5.write_hdf5(ez, h5file=str(h5))
        with h5py.File(h5, "r+") as f:  # eazy's own loader needs a threshold above -99 (see load_h5)
            f["fit"].attrs["NOT_OBS_THRESHOLD_FIT"] = f["fit"].attrs["NOT_OBS_THRESHOLD"]
            f["fit"].attrs["NOT_OBS_THRESHOLD"] = max(float(ez.param["NOT_OBS_THRESHOLD"]), RELEASE_THRESHOLD)
    logger.info("wrote %s", dest)
    return dest
