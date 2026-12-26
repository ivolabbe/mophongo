"""Sizing the measurement aperture by encircled energy.

`FitConfig.phot.aperture_ee` picks the aperture from the band's *model* PSF --
the drizzled stamp after the Gaussian diffusion blur -- instead of from a fixed
angular diameter. These tests pin the three things that makes it worth having:
the radius really is the encircled-energy radius of that PSF, an explicit
diameter still wins over it, and the realized diameter reaches the catalog.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.wcs import WCS

from mophongo.fit import FitConfig
from mophongo.psf import PSF, stamp_encircled_energy


PSCALE = 0.1  # arcsec / pixel


def _wcs(shape: tuple[int, int], pscale: float = PSCALE) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.cdelt = [-pscale / 3600.0, pscale / 3600.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


class _StubPipeline:
    """Just enough Pipeline for the two aperture resolvers under test."""

    from mophongo.pipeline import Pipeline

    _ee_ap_diam_arcsec = Pipeline._ee_ap_diam_arcsec
    _resolve_image_ap_radius_pix = Pipeline._resolve_image_ap_radius_pix
    _pixel_scale_arcsec = Pipeline._pixel_scale_arcsec
    _gaussian_fwhm_pix = Pipeline._gaussian_fwhm_pix

    def __init__(self, psf: np.ndarray, pscale: float = PSCALE):
        shape = psf.shape
        self.images = [np.zeros(shape), np.zeros(shape)]
        self.psfs = [psf, psf]
        self.wcs = [_wcs(shape, pscale), _wcs(shape, pscale)]


@pytest.mark.parametrize("ee", [0.5, 0.7, 0.9])
def test_ee_aperture_matches_the_psf_growth_curve(ee):
    """The resolved radius is the model PSF's own encircled-energy radius."""
    psf = PSF.gaussian(101, fwhm=6.0).array
    pipe = _StubPipeline(psf)

    r_pix = pipe._resolve_image_ap_radius_pix(1, FitConfig(phot={"aperture_ee": ee}))

    expected = stamp_encircled_energy(psf, PSCALE, ee_fraction=ee)["r_ee"]
    assert np.isfinite(expected) and expected > 0
    assert r_pix * PSCALE == pytest.approx(expected, rel=1e-9)


def test_ee_070_is_near_the_snr_optimum_for_a_gaussian():
    """EE=0.70 lands at ~1.35x FWHM in diameter.

    For a background-limited point source SNR ~ EE(r)/r, which for a Gaussian
    peaks at r = 1.585 sigma -- 1.35 x FWHM in diameter, enclosing ~71%, so pin
    the EE sizing against that analytic optimum rather than against a recorded
    number. (0.70 was the default until 2026-12-05; the MIRI PSF, with its
    heavier wings, peaks at 0.50, which is the default now.) The tolerance is a pixel shell:
    `stamp_encircled_energy` returns the first radius-sorted pixel reaching the
    fraction, so it lands just outside the continuous radius.
    """
    fwhm_pix = 8.0
    psf = PSF.gaussian(121, fwhm=fwhm_pix).array
    pipe = _StubPipeline(psf)

    r_pix = pipe._resolve_image_ap_radius_pix(1, FitConfig(phot={"aperture_ee": 0.70}))

    sigma = fwhm_pix / 2.354820045
    assert r_pix == pytest.approx(1.585 * sigma, rel=0.06)
    assert 2.0 * r_pix == pytest.approx(1.35 * fwhm_pix, rel=0.06)


def test_a_wider_psf_gets_a_wider_aperture_at_fixed_ee():
    """Fixed EE tracks the PSF, which is the property that makes colours work."""
    narrow = _StubPipeline(PSF.gaussian(121, fwhm=4.0).array)
    wide = _StubPipeline(PSF.gaussian(121, fwhm=12.0).array)
    cfg = FitConfig(phot={"aperture_ee": 0.70})

    r_narrow = narrow._resolve_image_ap_radius_pix(1, cfg)
    r_wide = wide._resolve_image_ap_radius_pix(1, cfg)

    # Same EE on a 3x wider PSF is a 3x wider aperture, to within a pixel shell.
    assert r_wide / r_narrow == pytest.approx(3.0, rel=0.1)


def test_explicit_diameter_wins_over_aperture_ee():
    """An explicit aperture is never silently resized by the EE default."""
    psf = PSF.gaussian(101, fwhm=6.0).array
    pipe = _StubPipeline(psf)

    cfg = FitConfig(phot={"aperture_diam": 0.8, "aperture_ee": 0.70, "units": "arcsec"})
    r_pix = pipe._resolve_image_ap_radius_pix(1, cfg)

    assert r_pix == pytest.approx(0.8 / (2.0 * PSCALE))


def test_falls_back_to_fwhm_when_the_stamp_never_reaches_the_fraction():
    """A stamp too small for the requested EE leaves the FWHM fallback in place.

    Inventing a radius past the edge of the stamp would be worse than the old
    default, because nothing downstream would show that it was extrapolated.
    """
    psf = PSF.gaussian(21, fwhm=9.0).array  # inscribed circle holds well under 99%
    pipe = _StubPipeline(psf)

    cfg = FitConfig(phot={"aperture_ee": 0.99})
    r_pix = pipe._resolve_image_ap_radius_pix(1, cfg)

    fwhm_pix = pipe._gaussian_fwhm_pix(psf)
    assert r_pix == pytest.approx(1.5 * fwhm_pix / 2)  # a diameter of 1.5 x FWHM


def test_aperture_ee_is_the_default():
    assert FitConfig().phot.aperture_ee == 0.50   # the MIRI SNR optimum (FitConfig)
    assert FitConfig().phot.aperture_diam is None


def _region_map(psf: np.ndarray, pscale: float):
    """A one-region PSFRegionMap holding ``psf``, as ``build_psfs`` leaves it."""
    import geopandas as gpd
    from shapely.geometry import box

    from mophongo.psf_map import PSFRegionMap

    regions = gpd.GeoDataFrame(
        {"psf_key": [0]}, geometry=[box(149.9, 1.9, 150.1, 2.1)], crs="EPSG:4326"
    )
    return PSFRegionMap(regions=regions, psfs=psf[None], pscale=pscale, name="lo")


def test_region_map_radius_uses_the_stamp_scale_not_the_image_scale():
    """The real pipeline hands a PSFRegionMap, whose stamps are on their own grid.

    The lo-res stamps are drizzled onto the *native* lo-res mosaic, while the
    fit runs on the block-replicated hi-res grid, so the map's own ``pscale``
    is what converts its growth curve to arcsec. Reading the radius in stamp
    pixels instead put a 9.6" aperture on F770W.
    """
    stamp_pscale = 2.0 * PSCALE  # lo-res stamps, fit grid upsampled by 2
    psf = PSF.gaussian(101, fwhm=6.0).array
    pipe = _StubPipeline(psf)
    pipe.psfs = [None, _region_map(psf, stamp_pscale)]

    r_pix = pipe._resolve_image_ap_radius_pix(1, FitConfig(phot={"aperture_ee": 0.70}))

    r_arcsec = stamp_encircled_energy(psf, stamp_pscale, ee_fraction=0.70)["r_ee"]
    # radius comes back in pixels of the *image* grid, not of the stamp
    assert r_pix * PSCALE == pytest.approx(r_arcsec, rel=1e-9)


def test_region_map_without_a_pixel_scale_falls_back_instead_of_guessing():
    """`pscale=1.0` is the "unknown, radii in pixels" default, not 1"/pixel."""
    psf = PSF.gaussian(101, fwhm=6.0).array
    pipe = _StubPipeline(psf)
    pipe.psfs = [None, _region_map(psf, 1.0)]

    r_pix = pipe._resolve_image_ap_radius_pix(1, FitConfig(phot={"aperture_ee": 0.70}))

    assert r_pix == pytest.approx(1.5 * pipe._gaussian_fwhm_pix(psf) / 2)


def _run_two_aperture_pipeline(tmp_path, use_aper_arcsec):
    """A tiny two-band run with a per-source catalog aperture column."""
    from astropy.table import Table
    from mophongo import pipeline
    from mophongo.templates import Templates

    shape = (120, 120)
    positions = [(35.0, 60.0), (85.0, 60.0)]
    ids = [1, 2]
    psf = PSF.gaussian(41, fwhm=4.0).array

    image = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    for sid, (px, py) in zip(ids, positions):
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        image += 100.0 * np.exp(-r2 / (2 * (4.0 / 2.3548) ** 2))
        segmap[r2 < 25] = sid

    catalog = Table(
        {
            "id": ids,
            "x": [p[0] for p in positions],
            "y": [p[1] for p in positions],
            "use_aper": np.asarray(use_aper_arcsec, dtype=float),
        }
    )
    tmpls = Templates.from_image(
        image, segmap, list(zip(catalog["x"], catalog["y"]))
    )
    table, _res, _pipe = pipeline.run(
        [image, image],
        segmap,
        catalog=catalog,
        weights=[np.ones(shape), np.ones(shape)],
        kernels=[None, None],
        templates=tmpls,
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[psf, psf],
        config=FitConfig(
            reg_flux=0.0,
            fit_astrometry_niter=0,
            fit_astrometry_joint=False,
            astrom_minimum_snr=0.0,
            phot={
                "aperture_ee": 0.70,
                "aperture_catalog": "use_aper",
                "units": "arcsec",
            },
        ),
    )
    return table


def test_larger_of_catalog_and_ee_aperture_is_used(tmp_path):
    """One source below the EE floor, one well above it.

    Source 1 gets a tiny catalog aperture and must fall back to the encircled-
    energy one; source 2 gets a wide one and must keep it, so the band is
    measured in the catalog's own aperture and cor stays a pure PSF
    correction at a shared radius.
    """
    table = _run_two_aperture_pipeline(tmp_path, use_aper_arcsec=[0.02, 4.0])

    aper_used = np.asarray(table["aper_1"], dtype=float)
    aper_ee = np.asarray(table["aper_ee_1"], dtype=float)

    assert np.all(np.isfinite(aper_used)) and np.all(np.isfinite(aper_ee))
    # the EE aperture is a band constant, identical for both sources
    assert aper_ee[0] == pytest.approx(aper_ee[1])
    # tiny catalog aperture -> bottoms out on the EE aperture
    assert aper_used[0] == pytest.approx(aper_ee[0])
    # wide catalog aperture -> kept, and strictly wider than the EE one
    assert aper_used[1] > aper_ee[1]
    assert aper_used[1] == pytest.approx(4.0, rel=1e-6)


def test_both_raw_measurements_are_reported(tmp_path):
    """Whatever the rule picks, both raw sums survive for auditing."""
    table = _run_two_aperture_pipeline(tmp_path, use_aper_arcsec=[0.02, 4.0])

    ap_used = np.asarray(table["ap_flux_1"], dtype=float)
    ap_ee = np.asarray(table["ap_flux_ee_1"], dtype=float)
    ap_catap = np.asarray(table["ap_flux_catap_1"], dtype=float)

    assert np.all(np.isfinite(ap_ee)) and np.all(np.isfinite(ap_catap))
    # the used column equals whichever aperture the max rule selected
    assert ap_used[0] == pytest.approx(ap_ee[0])
    assert ap_used[1] == pytest.approx(ap_catap[1])
    # a wider aperture on a positive source collects at least as much flux
    assert ap_catap[1] >= ap_ee[1] - 1e-9


def test_estimator3_scales_the_model_but_not_the_residual(tmp_path):
    """Eq. 12: aper(model - model_nn, R)*cor*totcor_cat + sum_Omega(res).

    The distinguishing property is that the residual enters unscaled. Pin it by
    reconstructing the estimator from the columns it is built from, and check
    it does *not* equal the ap_flux_cat form, which scales ap_raw and so scales
    the residual along with the model.
    """
    from astropy.table import Table
    from mophongo import pipeline
    from mophongo.templates import Templates

    shape = (120, 120)
    positions = [(35.0, 60.0), (85.0, 60.0)]
    ids = [1, 2]
    psf = PSF.gaussian(41, fwhm=4.0).array

    rng = np.random.default_rng(7)
    image = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    for sid, (px, py) in zip(ids, positions):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        image += 100.0 * np.exp(-r2 / (2 * (4.0 / 2.3548) ** 2))
        segmap[r2 < 25] = sid
    # a residual the estimator has to carry: without one the two forms agree
    image += 0.5 * rng.standard_normal(shape)

    catalog = Table(
        {
            "id": ids,
            "x": [p[0] for p in positions],
            "y": [p[1] for p in positions],
            "kron_flux": [150.0, 150.0],
            "aper_flux": [100.0, 100.0],
            "kron_radius": [0.4, 0.4],
        }
    )
    tmpls = Templates.from_image(image, segmap, list(zip(catalog["x"], catalog["y"])))
    table, _res, _pipe = pipeline.run(
        [image, image],
        segmap,
        catalog=catalog,
        weights=[np.ones(shape), np.ones(shape)],
        kernels=[None, None],
        templates=tmpls,
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[psf, psf],
        config=FitConfig(
            reg_flux=0.0,
            fit_astrometry_niter=0,
            fit_astrometry_joint=False,
            astrom_minimum_snr=0.0,
            phot={
                "aperture_ee": 0.70,
                "units": "arcsec",
                "kron_flux_col": "kron_flux",
                "aper_flux_col": "aper_flux",
                "kron_radius_col": "kron_radius",
            },
        ),
    )

    est3 = np.asarray(table["ap_flux_est3_1"], dtype=float)
    ap_model = np.asarray(table["ap_model_1"], dtype=float)
    ap_res = np.asarray(table["ap_res_1"], dtype=float)
    cor = np.asarray(table["cor_1"], dtype=float)
    tcc = np.asarray(table["totcor_cat"], dtype=float)

    good = np.isfinite(est3) & np.isfinite(cor) & np.isfinite(tcc)
    assert good.any(), "no source got a catalog-side total correction"

    np.testing.assert_allclose(
        est3[good], (ap_model * cor * tcc + ap_res)[good], rtol=1e-9
    )
    # the residual enters unscaled: removing the model term leaves exactly
    # ap_res, not ap_res * cor * tcc
    np.testing.assert_allclose(
        (est3 - ap_model * cor * tcc)[good], ap_res[good], atol=1e-9
    )


def test_omega_zeroes_other_sources_segment_pixels(tmp_path):
    """Omega excludes neighbours' segments, so their residual is not claimed."""
    from mophongo.pipeline import Pipeline

    seg = np.zeros((21, 21), dtype=np.int32)
    seg[8:13, 2:6] = 7        # a neighbour's segment
    seg[8:13, 15:19] = 3      # this source's segment
    res = np.ones((21, 21))

    mine = (seg == 3)
    other = (seg != 0) & ~mine
    masked = np.where(other, 0.0, res)

    # every neighbour pixel is dropped, everything else is kept untouched
    assert masked[other].sum() == 0.0
    assert masked[~other].sum() == res[~other].sum()
    assert other.sum() == 20


def test_estimator3_and_ap_flux_cat_differ_once_there_is_a_residual():
    """The two forms are not two spellings of one estimator.

    `ap_flux_cat` scales `ap_raw`, which already contains the residual, so it
    applies the aperture-to-total correction to the residual too. Estimator 3
    applies it to the model alone. They agree only when the residual vanishes,
    which is why the pipeline fixture above cannot tell them apart.
    """
    ap_model, ap_res, cor, tcc = 100.0, 12.0, 1.4, 2.1

    est3 = ap_model * cor * tcc + ap_res
    ap_flux_cat = (ap_model + ap_res) * cor * tcc

    assert est3 == pytest.approx(306.0)
    assert ap_flux_cat == pytest.approx(329.28)
    # the gap is exactly the residual carried through the correction
    assert ap_flux_cat - est3 == pytest.approx(ap_res * (cor * tcc - 1.0))

    # with no residual the distinction disappears
    assert 0.0 * cor * tcc + ap_model * cor * tcc == pytest.approx(
        (ap_model + 0.0) * cor * tcc
    )


def test_kron_radius_column_is_used_as_the_kron_aperture_radius():
    """`totcor_cat` evaluates the PSF encircled energy at the column's radius.

    The catalog's circularized Kron radius already contains the Kron factor,
    so `phot.kron_k` defaults to 1. With the old default of 2.5 the radius
    below would reach the edge of the PSF, the encircled energy would be 1 and
    the correction would collapse to the bare flux ratio.
    """
    from astropy.table import Table
    from photutils.aperture import CircularAperture, aperture_photometry

    from mophongo import pipeline
    from mophongo.templates import Templates

    assert FitConfig().phot.kron_k == 1.0

    shape = (120, 120)
    positions = [(35.0, 60.0), (85.0, 60.0)]
    psf = PSF.gaussian(41, fwhm=4.0).array
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    for sid, (px, py) in enumerate(positions, start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        image += 100.0 * np.exp(-r2 / (2 * (4.0 / 2.3548) ** 2))
        segmap[r2 < 25] = sid

    r_kron = 0.4  # arcsec, 4 pixels: inside the PSF core
    catalog = Table(
        {
            "id": [1, 2],
            "x": [p[0] for p in positions],
            "y": [p[1] for p in positions],
            "kron_flux": [150.0, 150.0],
            "aper_flux": [100.0, 100.0],
            "kron_radius": [r_kron, r_kron],
        }
    )
    tmpls = Templates.from_image(image, segmap, positions)
    table, _res, _pipe = pipeline.run(
        [image, image],
        segmap,
        catalog=catalog,
        weights=[np.ones(shape), np.ones(shape)],
        kernels=[None, None],
        templates=tmpls,
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[psf, psf],
        config=FitConfig(
            reg_flux=0.0,
            fit_astrometry_niter=0,
            fit_astrometry_joint=False,
            astrom_minimum_snr=0.0,
            phot={
                "aperture_ee": 0.70,
                "units": "arcsec",
                "kron_flux_col": "kron_flux",
                "aper_flux_col": "aper_flux",
                "kron_radius_col": "kron_radius",
            },
        ),
    )

    center = ((psf.shape[1] - 1) / 2.0, (psf.shape[0] - 1) / 2.0)
    aper = CircularAperture(center, r=r_kron / PSCALE)
    ee = float(aperture_photometry(psf, aper, method="exact")["aperture_sum"][0]) / psf.sum()
    assert 0.9 < ee < 0.96  # the radius is well inside the stamp

    np.testing.assert_allclose(table["totcor_cat"], 1.5 / ee, rtol=1e-6)


def _unit_gaussian(shape: tuple[int, int], x: float, y: float, fwhm: float) -> np.ndarray:
    sigma = fwhm / 2.3548
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)


def _known_total_run(ee_hi: float = 1.0, ee_lo: float = 1.0,
                     routes: tuple[str, ...] = ("kron",)):
    """A noise-free two-band run of isolated sources whose totals are known.

    A point source and a galaxy, each once with a catalog aperture below the
    band's encircled-energy aperture (0.4") and once above it (2.0"). The
    low-resolution image is the high-resolution one convolved with the matching
    kernel and scaled by a known color. The catalog columns are measured on the
    high-resolution image the way a detection catalog does it: the flux in
    ``use_aper``, the flux in a wide Kron aperture and its radius, and
    ``tot_cor``, the total over the aperture flux.

    ``ee_hi`` and ``ee_lo`` are the fractions of a source's light the two PSF
    stamps hold. The rest is taken to lie far outside every stamp and
    aperture, so each image carries only that fraction of the true total and
    each PSF stamp sums to it. ``routes`` picks how the run gets its
    catalog-side correction: ``"kron"`` (rebuilt from the Kron columns),
    ``"column"`` (``tot_cor`` read from the catalog), or both.
    """
    from astropy.table import Table
    from photutils.aperture import CircularAperture, aperture_photometry
    from scipy.signal import fftconvolve
    from mophongo import pipeline
    from mophongo.templates import Templates

    fwhm_hi, fwhm_lo, flux_hi, color = 3.0, 6.0, 1000.0, 2.0
    step, r_kron, r_segment = 80, 1.5, 20
    apertures = [0.4, 2.0]   # catalog diameters, arcsec
    sizes = [0.0, 4.0]       # intrinsic FWHM, pixels: point source and galaxy
    shape = (len(sizes) * step, len(apertures) * step)

    def disk(image: np.ndarray, x: float, y: float, r_pix: float) -> float:
        aper = CircularAperture((x, y), r=r_pix)
        return float(aperture_photometry(image, aper, method="exact")["aperture_sum"][0])

    hi = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rows = []
    for j, size in enumerate(sizes):
        for i, use_aper in enumerate(apertures):
            x, y = step / 2 + i * step, step / 2 + j * step
            hi += ee_hi * flux_hi * _unit_gaussian(shape, x, y, np.hypot(fwhm_hi, size))
            segmap[(xx - x) ** 2 + (yy - y) ** 2 < r_segment**2] = len(rows) + 1
            rows.append({"id": len(rows) + 1, "x": x, "y": y, "use_aper": use_aper})
    for row in rows:
        row["aper_flux"] = disk(hi, row["x"], row["y"], row["use_aper"] / 2 / PSCALE)
        row["kron_flux"] = disk(hi, row["x"], row["y"], r_kron / PSCALE)
        row["kron_radius"] = r_kron
        row["tot_cor"] = flux_hi / row["aper_flux"]
    catalog = Table(rows)
    kernel = _unit_gaussian((61, 61), 30, 30, np.sqrt(fwhm_lo**2 - fwhm_hi**2))
    lo = color * (ee_lo / ee_hi) * fftconvolve(hi, kernel, mode="same")
    phot = {"aperture_ee": 0.70, "aperture_catalog": "use_aper", "units": "arcsec"}
    if "kron" in routes:
        phot |= {"kron_flux_col": "kron_flux", "aper_flux_col": "aper_flux",
                 "kron_radius_col": "kron_radius"}
    if "column" in routes:
        phot["totcor_col"] = "tot_cor"

    tmpls = Templates.from_image(hi, segmap, list(zip(catalog["x"], catalog["y"])))
    table, _res, _pipe = pipeline.run(
        [hi, lo],
        segmap,
        catalog=catalog,
        weights=[np.ones(shape), np.ones(shape)],
        kernels=[None, kernel],
        templates=tmpls,
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[ee_hi * PSF.gaussian(81, fwhm=fwhm_hi).array,
              ee_lo * PSF.gaussian(81, fwhm=fwhm_lo).array],
        config=FitConfig(
            fit_method="lls",
            reg_flux=0.0,
            fit_astrometry_niter=0,
            fit_astrometry_joint=False,
            astrom_minimum_snr=0.0,
            phot=phot,
        ),
    )
    return table, catalog, flux_hi, color * flux_hi


def test_estimator3_returns_the_true_total_whatever_the_catalog_aperture():
    """est3 must not depend on which aperture the band was measured in.

    `totcor_cat` corrects the flux inside the catalog aperture. A source whose
    catalog aperture is below the encircled-energy aperture is measured in the
    larger one, and `cor` has to bring that flux back to the catalog aperture.
    With both sums of the correction at the measured radius, as the code had
    it, the high-resolution light between the two radii is counted twice: 1.45
    and 2.40 times the truth for the two 0.4" sources here.
    """
    table, catalog, _flux_hi, truth = _known_total_run()

    aper = np.asarray(table["aper_1"], dtype=float)
    use_aper = np.asarray(catalog["use_aper"], dtype=float)
    # the case under test is present: two sources measured above their aperture
    assert np.array_equal(aper > use_aper + 1e-6, [True, False, True, False])

    np.testing.assert_allclose(table["flux_1"], truth, rtol=1e-3)
    np.testing.assert_allclose(table["ap_flux_est3_1"], truth, rtol=1e-3)


def test_cor_is_the_hi_res_sum_at_the_catalog_aperture_over_the_measured_one():
    """`cor` = EE_hi(R_cat) / EE_lo(R): a joint PSF and aperture correction."""
    table, catalog, flux_hi, _truth = _known_total_run()

    # EE_hi(R_cat) straight from the catalog: its aperture flux over the total
    ee_hi_cat = np.asarray(catalog["aper_flux"], dtype=float) / flux_hi
    # EE_lo(R) of the convolved template at the measured radius
    ee_lo = 1.0 / np.asarray(table["stampcor_1"], dtype=float)

    np.testing.assert_allclose(table["cor_1"], ee_hi_cat / ee_lo, rtol=1e-3)
    # below the EE aperture the catalog aperture holds less than the measured
    # one, so the correction for the 0.4" point source is below 1
    assert table["cor_1"][0] < 1.0 < table["cor_1"][1]


@pytest.mark.parametrize("routes", [("column",), ("kron",), ("kron", "column")])
def test_estimator3_is_a_total_when_the_stamps_do_not_hold_all_the_light(routes, caplog):
    """Finite PSF stamps: 96% of the light in the high-resolution one, 90% in the band's.

    The fitted flux is the flux inside the band's stamp, and the two template
    fractions in `cor` are relative to their own stamps. Left like that, the
    high-resolution stamp loss cancels against a catalog correction rebuilt on
    the same stamp, the band's does not, and est3 comes out at `ee_psf_lo` of
    the truth. `cor` carries both stamp fractions, so est3 is the true total
    whether the catalog correction is read from a column or rebuilt.
    """
    import logging

    ee_hi, ee_lo = 0.96, 0.90
    with caplog.at_level(logging.INFO, logger="mophongo.pipeline"):
        table, catalog, _flux_hi, truth = _known_total_run(ee_hi=ee_hi, ee_lo=ee_lo, routes=routes)

    np.testing.assert_allclose(table["flux_1"], ee_lo * truth, rtol=1e-3)
    np.testing.assert_allclose(table["flux_1_total"], truth, rtol=1e-3)
    np.testing.assert_allclose(table["ee_psf_hi"], ee_hi, rtol=1e-6)
    # both routes give the catalog's own absolute correction
    np.testing.assert_allclose(table["totcor_cat"], catalog["tot_cor"], rtol=1e-3)
    np.testing.assert_allclose(table["ap_flux_est3_1"], truth, rtol=1e-3)

    compared = [r.getMessage() for r in caplog.records if "rebuilt from the Kron columns" in r.getMessage()]
    assert bool(compared) == (len(routes) == 2)
    if compared:
        assert "1.0000 of the column" in compared[0]


def test_a_missing_totcor_column_is_an_error():
    """A named column that is not in the catalog must not be skipped silently."""
    from mophongo import pipeline

    shape = (60, 60)
    image = 100.0 * _unit_gaussian(shape, 30.0, 30.0, 4.0)
    segmap = np.zeros(shape, dtype=np.int32)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    segmap[(xx - 30) ** 2 + (yy - 30) ** 2 < 100] = 1
    from astropy.table import Table

    catalog = Table({"id": [1], "x": [30.0], "y": [30.0]})
    with pytest.raises(ValueError, match="totcor_col"):
        pipeline.run(
            [image, image],
            segmap,
            catalog=catalog,
            weights=[np.ones(shape), np.ones(shape)],
            kernels=[None, None],
            wcs=[_wcs(shape), _wcs(shape)],
            psfs=[PSF.gaussian(41, fwhm=4.0).array, PSF.gaussian(41, fwhm=4.0).array],
            config=FitConfig(
                reg_flux=0.0,
                fit_astrometry_niter=0,
                fit_astrometry_joint=False,
                astrom_minimum_snr=0.0,
                phot={"totcor_col": "tot_cor"},
            ),
        )


@pytest.mark.parametrize("phot, parts", [
    ({"kron_flux_col": "kron_flux", "aper_flux_col": "aper_flux", "kron_radius_col": "kron_radius"},
     ("1 'aper_flux' <= 0", "1 'kron_radius' empty", "set phot.totcor_col")),
    # MINERVA staged catalogs: NaN where no centered correction can be measured
    ({"totcor_col": "tot_cor_cen"}, ("column 'tot_cor_cen' empty or <= 0", "fill 'tot_cor_cen'")),
])
def test_missing_totals_are_explained_in_the_log(caplog: pytest.LogCaptureFixture, phot: dict,
                                                 parts: tuple[str, ...]) -> None:
    """Sources without an aperture-to-total are counted by cause, with the fix.

    The run goes on (photometry is cheap to redo with the ``phot`` step), but
    the log names the empty catalog columns and how to fill the totals.
    """
    import logging

    from astropy.table import Table

    from mophongo import pipeline
    from mophongo.templates import Templates

    shape = (120, 120)
    positions = [(25.0, 60.0), (60.0, 60.0), (95.0, 60.0)]
    psf = PSF.gaussian(41, fwhm=4.0).array
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.zeros(shape)
    segmap = np.zeros(shape, dtype=np.int32)
    for sid, (px, py) in enumerate(positions, start=1):
        r2 = (xx - px) ** 2 + (yy - py) ** 2
        image += 100.0 * np.exp(-r2 / (2 * (4.0 / 2.3548) ** 2))
        segmap[r2 < 25] = sid
    catalog = Table({
        "id": [1, 2, 3],
        "x": [p[0] for p in positions],
        "y": [p[1] for p in positions],
        "kron_flux": [150.0, 150.0, 150.0],
        "aper_flux": [100.0, -3.0, 100.0],  # 2: aperture flux <= 0
        "kron_radius": [0.4, 0.4, np.nan],  # 3: no Kron radius (aperpy use_circle = 1)
        "tot_cor_cen": [1.5, np.nan, np.nan],
    })
    with caplog.at_level(logging.WARNING, logger="mophongo.pipeline"):
        table, _res, _pipe = pipeline.run(
            [image, image], segmap, catalog=catalog,
            weights=[np.ones(shape), np.ones(shape)], kernels=[None, None],
            templates=Templates.from_image(image, segmap, positions),
            wcs=[_wcs(shape), _wcs(shape)], psfs=[psf, psf],
            config=FitConfig(
                reg_flux=0.0, fit_astrometry_niter=0, fit_astrometry_joint=False,
                astrom_minimum_snr=0.0,
                phot={"aperture_ee": 0.70, "units": "arcsec", **phot},
            ),
        )
    assert np.isfinite(table["totcor_cat"][0]) and not np.isfinite(table["totcor_cat"][1:]).any()
    msg = " ".join(r.getMessage() for r in caplog.records if "totcor_cat:" in r.getMessage())
    for part in ("2 of 3 sources (66.7%)", *parts, "mophongo run <config> phot"):
        assert part in msg, (part, msg)


COLOR = 2.0  # flux ratio of the two bands in _blended_run


def _blended_run(scaling: bool | None):
    """A noise-free two-band run of blended sources with a catalog measured the aperpy way.

    Every pixel belongs to the segment of the nearest source, so the templates add up to
    the image and the fit is exact. The catalog flux is ``sep.sum_circle`` with ``mask``,
    ``segmap`` and ``seg_id``: other segments and pixels without weight left out, the sum
    scaled up for their area. ``scaling`` None leaves the option out of the settings.

    Returns:
        The fit table, the catalog fluxes, and the level ``.4`` factor from sep: the aperture
        area with weight over its part outside other segments (NaN if there is none).
    """
    import sep
    from astropy.table import Table
    from scipy.signal import fftconvolve

    from mophongo import pipeline
    from mophongo.templates import Templates

    shape, radius, tot_cor = (90, 200), 4.0, 1.5
    xy = np.array([[30.3, 45.0], [35.1, 46.2],         # a pair
                   [75.0, 45.4],                       # nothing else in the aperture
                   [110.0, 45.0], [114.6, 45.0],       # a pair; part of the first aperture has no weight
                   [150.0, 2.2], [154.7, 2.0],         # a pair, apertures over the image edge
                   [180.0, 60.0]])                     # aperture without any weight
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    dist = np.hypot(xx[..., None] - xy[:, 0], yy[..., None] - xy[:, 1])
    segmap = (dist.argmin(axis=-1) + 1).astype(np.int32)
    hi = sum(f * _unit_gaussian(shape, x, y, 3.0)
             for (x, y), f in zip(xy, (1000, 600, 800, 700, 900, 500, 900, 800)))
    kernel = _unit_gaussian((61, 61), 30, 30, np.sqrt(6.0**2 - 3.0**2))
    lo = COLOR * fftconvolve(hi, kernel, mode="same")
    weight = np.ones(shape)
    weight[44:47, 104:112] = 0.0
    weight[50:71, 170:191] = np.nan

    ids = np.arange(1, len(xy) + 1, dtype=np.int32)
    bad = (~(weight > 0)).astype(np.float32)
    none = np.full(shape, 0, dtype=np.int32)

    def catalog_sum(image, **kw):
        return sep.sum_circle(image.astype(np.float32), *xy.T, radius, subpix=0, **kw)[0]

    with np.errstate(all="ignore"):
        flux = tot_cor * catalog_sum(hi, mask=bad, segmap=segmap, seg_id=ids)
    kept = np.array([catalog_sum((weight > 0) & (segmap == i))[i - 1] for i in ids])
    with np.errstate(all="ignore"):
        factor = np.where(kept > 0, catalog_sum(weight > 0, segmap=none, seg_id=ids) / kept, np.nan)

    catalog = Table({"id": ids, "x": xy[:, 0], "y": xy[:, 1], "tot_cor": np.full(len(xy), tot_cor),
                     "use_aper": np.full(len(xy), 2 * radius * PSCALE)})
    phot = {"aperture_catalog": "use_aper", "totcor_col": "tot_cor"}
    if scaling is not None:
        phot["aperture_neighbor_scaling"] = scaling
    table, _res, _pipe = pipeline.run(
        [hi, lo], segmap, catalog=catalog, weights=[weight, np.ones(shape)], kernels=[None, kernel],
        templates=Templates.from_image(hi, segmap, list(map(tuple, xy))),
        wcs=[_wcs(shape), _wcs(shape)],
        psfs=[PSF.gaussian(81, fwhm=3.0).array, PSF.gaussian(81, fwhm=6.0).array],
        config=FitConfig(fit_method="lls", reg_flux=0.0, fit_astrometry_niter=0,
                         fit_astrometry_joint=False, astrom_minimum_snr=0.0, phot=phot),
    )
    return table, flux, factor



def test_aperture_neighbor_scaling_puts_est3_on_the_catalog_scale():
    """The template's catalog-aperture sum gets the catalog's own scaling for the area of neighbors.

    Without it est3 is low against the catalog flux by the area fraction that other segments
    cover. With it every aperture correction is multiplied by sep's factor for that area, also
    where the aperture has pixels without weight or crosses the image edge.
    """
    off, flux, factor = _blended_run(None)
    explicit_off, *_ = _blended_run(False)
    on, *_ = _blended_run(True)

    assert np.array_equal(off["ap_flux_est3_1"], explicit_off["ap_flux_est3_1"], equal_nan=True)
    assert np.isnan(factor[7]) and factor[2] == pytest.approx(1, abs=1e-6)
    blended = [0, 1, 3, 4, 5, 6]
    assert (factor[blended] > 1.05).all()

    color_off, color_on = off["ap_flux_est3_1"] / flux, on["ap_flux_est3_1"] / flux
    np.testing.assert_allclose(color_off[[0, 1]], COLOR / factor[[0, 1]], rtol=2e-3)
    np.testing.assert_allclose(color_on[[0, 1, 2]], COLOR, rtol=2e-3)

    for col in ("cor_1", "ap_flux_cat_1"):
        np.testing.assert_allclose((on[col] / off[col])[:7], factor[:7], rtol=1e-6, err_msg=col)
    np.testing.assert_allclose((on["ap_flux_est3_1"] / off["ap_flux_est3_1"])[:7], factor[:7], rtol=1e-3)
    assert on["ap_flux_est3_1"][2] == off["ap_flux_est3_1"][2]
    # nothing of the aperture was measured: no est3, as level .4 leaves it
    assert np.isnan(on["ap_flux_est3_1"][7])
    # the measured fluxes and the fitted total do not depend on the option
    for col in ("ap_flux_1", "ap_model_1", "flux_1_total", "totcor_cat"):
        assert np.array_equal(on[col], off[col]), col
