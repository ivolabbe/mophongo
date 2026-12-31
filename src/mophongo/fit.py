from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse import lil_matrix
from tqdm import tqdm

from .templates import Template, Templates

import logging

logger = logging.getLogger(__name__)

# full weights need to be calcuate like
# template_var = scipy.signal.fftconvolve(K**2, 1 / wht1, mode='same')  # same shape as template
# Iterate if needed (since A appears in w(x)):
# First fit using weights = wht2
# Compute A (amplitude)
# Recompute weights using full formula
# Refit using updated weights if you want accurate errors
# wht_tot = 1 / (1 / wht2 + A**2 * template_var)
# Pass wht_tot to your SparseFitter.
# Multiple templates: you must apply the same logic to each template independently. This means different pixels may have different total weights for each template, depending on each one's amplitude and support.
# Correlated templates (overlapping) require full covariance accounting; your current implementation approximates this by assuming per-template independence.
# If template noise is negligible, simplify to: weights = wht2 (as in your current default).
# Flux-dependent variance (via A^2) introduces mild nonlinearity; it's safe to fix A from initial fit for a single iteration.


@dataclass
class PhotConfig:
    """Aperture photometry settings (the ``phot`` block of ``fit``).

    Everything about *measuring* fluxes in apertures and about the detection
    catalog's own aperture columns. None of it enters the linear solve, which
    is why it sits apart from the rest of :class:`FitConfig` rather than
    beside the solver and astrometry knobs.
    """

    # Image measurement aperture, as a diameter:
    # - float/int: fixed size, in `units`
    # - str: column name in the input catalog for per-source sizes
    # - None: size the aperture by encircled energy instead, via `aperture_ee`
    aperture_diam: float | np.ndarray | str | None = None
    # Aperture size as a fraction of the band's encircled energy, used when
    # `aperture_diam` is None. The radius is read off the *model* PSF -- the
    # drizzled stamp after the Gaussian diffusion blur, which is the PSF the
    # kernel was matched to -- so the empirical/model mismatch is already in
    # it and no separate correction is needed.
    #
    # Sizing by EE rather than by angle is what makes a colour aperture-
    # correction-free to first order: the same EE in every band means the same
    # correction factor in every band, and it cancels in the ratio. A fixed
    # angular diameter cannot do that, because the PSF width runs with
    # wavelength.
    #
    # 0.50 is the SNR optimum for MIRI. For a background-limited point source
    # SNR ~ EE(r)/r. For a Gaussian that peaks at 71% (1.35 x FWHM in
    # diameter), but the MIRI PSF puts much more light in its wings: on the
    # CRDS curves (jwst_miri_apcorr_0014) EE(r)/r peaks at EE = 0.50 from
    # F1000W to F2550W (1.2-1.4 x FWHM) and at 0.40 in F560W and F770W, where
    # 0.50 is within 2.4% of the peak. 0.70 needs 2.2-3.0 x FWHM and loses
    # 26-33% in SNR (0.6 mag of F770W depth, measured with random empty
    # apertures in Abell 2744); it was the default until 2026-12-05. Smaller
    # apertures lean harder on the wing model: the correction to total is 2.0
    # at 0.50 against 1.43 at 0.70. Extended sources are measured in the
    # catalog aperture where that is larger (`aperture_catalog`).
    #
    # The fraction is *absolute*: it is a fraction of the source's total flux,
    # not of what the PSF stamp happens to hold. Deliberately so -- a stamp-
    # relative fraction would make the aperture a function of `psf.size`, since
    # a wider stamp catches more wings and pushes the same relative fraction
    # outward. On cosmos_f770w, where the stamp holds ee_box=0.9186, the two
    # readings differ by 0.765" and 0.566" in diameter.
    #
    # `aperture_diam` wins where both are set, so an explicit diameter (a run
    # tied to an external catalog's aperture, say) is never silently resized.
    aperture_ee: float | None = 0.50
    # Catalog aperture: a diameter, or the name of a table column holding one
    aperture_catalog: float | str | None = None
    units: str = "arcsec"  # "arcsec" or "pix", for both apertures above
    # Scale the template's sum in the catalog aperture up for the area that
    # other segments cover, as aperpy (sep) scaled the catalog's aperture flux.
    # est3 colors of blended sources then agree with the catalog's bands, and
    # their totals take over the catalog's own excess
    # (docs/TOTAL_CORRECTIONS.md, section 6). Only for catalogs measured that
    # way: MINERVA, UNCOVER v5.5.
    aperture_neighbor_scaling: bool = False

    # Catalog-side aperture-to-total, `totcor_cat`: total flux over the flux in
    # the catalog aperture, both on the detection catalog's own convention.
    #
    # The simple route is `totcor_col`, the name of the catalog column that
    # holds it (UNCOVER and MINERVA SUPER catalogs: "tot_cor"). It is read as
    # given.
    totcor_col: str | None = None
    # Without that column it is rebuilt as (f_kron/f_aper) / EE_H(k*R_kron)
    # (the flux-estimator report's "tcorH", renamed) from the three columns
    # below; radius column in arcsec. EE_H is the absolute encircled energy of
    # the high-resolution PSF, so the result is on the same scale as a catalog
    # column. With both routes set the column is used and the rebuilt value is
    # compared against it in the log.
    # These name columns of the *input* catalog rather than configuring a
    # measurement, so they read as `phot.kron_flux_col` and keep no `cat_`
    # prefix -- the block already says where they come from.
    kron_flux_col: str | None = None  # detection-catalog Kron (AUTO) flux
    aper_flux_col: str | None = None  # detection-catalog flux in the R_phi aperture
    kron_radius_col: str | None = None  # circularized Kron aperture radius [arcsec]
    # Multiplies the radius column; EE_H is evaluated at k * R_kron. 1 when the
    # column is already the radius of the Kron aperture, as in the MINERVA
    # SUPER catalogs (kron_radius_circ = kron_radius * sqrt(a_image * b_image)
    # * pixel scale, the Kron factor included). Set the catalog's Kron factor
    # here only for a column that holds the unscaled radius. Was 2.5 before
    # 2026-11-25, which applied the factor twice to such a column.
    kron_k: float = 1.0


@dataclass
class FitConfig:
    """Configuration for template fitting: solver, astrometry and apertures."""

    # How the flux block is solved. One switch, four values:
    #
    #   "lls"   unconstrained linear least squares; negative fluxes are kept
    #   "clip"  "lls" then clamp negatives to zero (what every run to date did)
    #   "nnls"  non-negative least squares, solved under the constraint
    #   "floor" least squares with every flux held at or above -floor_sigma
    #           times its covariance-free error (NNLS on the shifted fluxes)
    #
    # "clip" and "nnls" are not two spellings of one thing. Clipping pins a
    # template at zero and leaves its neighbours holding flux they took only
    # because the negative one was there; NNLS re-solves the survivors, which
    # is the whole point of the constraint in a blend.
    #
    # Neither constrained mode is free at the faint end: truncating the
    # negative half of the noise distribution biases any stack or average of
    # faint sources high, and removes the negative tail empirical depth
    # estimates rely on. The fit table marks the fluxes held at the bound with
    # `flag_bound_<i>` = 1. The unconstrained fluxes come back in
    # `info["flux_uncon"]` of the scene solution, which is not written to disk.
    #
    # "floor" is the default (2026-12-05; "nnls" before): feasible and
    # self-consistent like "nnls", without its faint-end bias (below). "clip"
    # is kept for reproducing earlier runs.
    fit_method: str = "floor"
    # Lower bound of the "floor" solve, in units of each flux's covariance-free
    # error 1/sqrt(A_ii); ignored by the other methods ("nnls" is floor 0).
    # NNLS pins a truly absent template whenever noise pulls it negative and
    # keeps it when noise pulls it positive, so its mean flux is 0.40 sigma
    # and subtracting it biases the residual photometry of every source it
    # overlaps low (more so the more neighbours share an aperture). A floor at
    # -k sigma leaves a mean of sigma * (phi(k) - k * (1 - Phi(k))): 0.083 at
    # k = 1, 0.029 at k = 1.5, 0.0085 at k = 2, and still stops the +-runaway
    # of a degenerate blend, which "lls" lets grow without limit. 1.5: in toy
    # scenes it leaves a tenth of the NNLS bias at 1.0-1.3x the blank-sky
    # scatter (k = 2: a twentieth, up to 1.5x; STATUS.md 2026-12-05).
    floor_sigma: float = 1.5
    # "floor" bound of a source whose segment touches another segment (0: its flux
    # cannot be negative), and of the rows set in the catalog column
    # ``flux_positive``. None: ``floor_sigma`` for every source. Used by the
    # field flux solve, whose errors then follow the bounds.
    floor_sigma_touching: float | None = None
    # Flux-block ridge. None (default) = adaptive, 1e-6 x the median positive
    # diagonal of the normal matrix; 0.0 = genuinely unregularized; > 0 = that
    # explicit value. JSON configs write null for the adaptive default.
    reg_flux: float | None = None
    bad_value: float = np.nan

    # condense fit astrometry flags into one: fit_astrometry_niter = 0, means not fitting astrometry
    fit_astrometry_niter: int = 5  # Max astrometry refinement passes (0 → disabled)
    # Stop iterating a scene once its largest per-template shift increment
    # drops below this tolerance (fit-grid pixels). The linearized shift solve
    # only captures part of a large offset per pass, so set
    # fit_astrometry_niter to the maximum passes allowed and let this tol stop.
    # 0.1 sits above the statistical floor of the weakest scene the anchor cuts
    # admit -- 10 bright members (scene_minimum_anchors) at
    # astrom_minimum_snr = 15 give a scene centroid good to ~0.05 fit pixels --
    # and well below PSF-matching centroid systematics, which are a bias no
    # tolerance can iterate away. The increment tested is the applied (damped)
    # one, so the last sub-tolerance step is on the templates, not discarded.
    astrom_shift_tol: float = 0.1
    # Damping applied to each pass's shift increment before it is applied to
    # the templates. The central-difference shift basis underestimates
    # gradients of sharp structure, so the linearized step can overshoot by
    # k/sin(k) per mode; damping keeps the iteration contracting even for
    # scenes dominated by marginally sampled cores, at the cost of ~1 extra
    # pass. 1.0 = undamped.
    astrom_damping: float = 0.8
    fit_astrometry_joint: bool = True  # Use joint astrometry fitting, or separate step
    # --- astrometry options -------------------------------------------------
    astrom_reg: float = 1e-4
    astrom_minimum_snr: float = 15.0  # 0 → keep all sources
    # Minimum flux dominance within its own footprint for a template to anchor
    # astrometry (0–1); 0.0 disables the cut. 0.7 admits blends no tighter
    # than about 2 sigma. This is not made redundant by `astrom_robust`: a
    # blended anchor's implied shift is *shrunk* toward zero, coherently, so
    # blended anchors agree with each other and a robust estimator -- which is
    # majority rule -- follows them rather than rejecting them. See
    # mophongo.astrom_robust and TODO.md.
    astrom_isolation_thresh: float = 0.7
    # Exclude sources flagged is_star from the astrometric shift fit. Off by
    # default: unsaturated stars are the best astrometric anchors, and
    # saturated ones are already isolated into their own scenes.
    astrom_exclude_stars: bool = False
    # Which catalog rows are stars: ``star_column`` holds one of ``star_values``. Used by
    # astrom_exclude_stars and by fit_stars_as_points.
    star_column: str = "flag_star"
    star_values: list[int] = field(default_factory=lambda: [1])
    # Fit those rows with the PSF of the detection band instead of their own stamp of the
    # detection image. Off by default: a star flag made from sizes also marks compact AGN and
    # galaxies, and the PSF is the wrong template for a source that is resolved. No source is
    # dropped; the fit table marks the rows in the column ``point_source``.
    fit_stars_as_points: bool = False
    # Columns with the x, y of point sources on the detection grid at the epoch of the fitted
    # band (stars move). A row without a finite value uses x, y. None: x_point, y_point where
    # the catalog has them, else x, y.
    star_position_columns: list[str] | None = None
    # Fit one rigid shift to each saturated-template scene (the fragments of
    # one FLAG_SATURATED_TMPL group, every fragment an anchor). False solves
    # such a scene flux-only and reports "no shift fitted" (flag_astrom -1).
    # In the Abell 2744 run4 fits (2026-12-07) the rigid shift failed to
    # converge in 5-8 of 13-18 such scenes per band and ran to 4-14 fit
    # pixels: a group is often a bright galaxy shredded into blended
    # fragments, and its MIRI light need not follow them.
    astrom_saturated_shift: bool = True
    # Cap each astrometric anchor's leverage at this quantile of the scene's
    # anchor information (a_i^2 <G,w,G>), or None to leave weights alone.
    # Leverage grows as flux squared, so one bright source can carry a scene
    # -- and if it is extended with an asymmetric colour gradient, its
    # residual dipole is indistinguishable from a shift and drags the field.
    # The cap bounds influence without changing the shift that anchor
    # measures. See assemble_scene_system_AB.
    # 0.9 clips only the top tail: the handful of anchors carrying more
    # information than nine-tenths of their scene.
    # `astrom_robust` supersedes this wherever it is active: it sets the same
    # ceiling from the anchors' measured scatter instead of from a quantile,
    # so the cap only applies in scenes the robust pass declines to judge.
    astrom_leverage_cap: float | None = 0.9
    # Weight each astrometric anchor by how well it agrees with the shift field
    # its neighbours define, and by how well its own stamp fits once it is
    # allowed to move. On by default: a redescending estimator costs a few
    # percent of efficiency on clean anchors, which is the cheaper error than
    # letting one source with a colour gradient carry a scene. Gated on
    # `scene_minimum_anchors` anchors (see below), which is also the floor scene
    # merging works to, so a scene built to support the shift model is by
    # construction big enough to be judged; below it the pass declines and
    # `astrom_leverage_cap` is the only protection left. Set False to recover
    # the unweighted fit.
    astrom_robust: bool = True
    # Post-run field check (mophongo.astrom_field): after all scenes of a band
    # are solved, a scene whose shift went wild -- more than
    # max(astrom_field_nsigma sigma, astrom_field_floor_px) off the median
    # shift of its neighbors (trusted within astrom_field_radius_arcmin, else
    # trusted within twice it, else fitted within twice it; none: left alone;
    # never the band median across a gap) (review
    # finding F094), or not converged, or a saturated group, or with no shift
    # fitted at all (F148) -- is re-solved flux-only with its shift fixed at
    # that field value (flag_astrom 2). Trusted: converged, at least
    # astrom_field_min_anchors anchors, not a saturated group; sigma is the
    # band's per-axis scatter of trusted scenes about the field. With fewer
    # than astrom_field_min_trusted trusted scenes there is no field: the
    # reference is zero shift, a scene is wild beyond astrom_field_abs_px (or
    # not converged, or a saturated group), and a scene already at zero stays
    # as it is. Shifts in fit-grid pixels. In the Abell 2744 run4 fits
    # (2026-12-07) 6-9% of the scenes per band were 4-46 px off the field of
    # their neighbors, where trusted scenes scatter by 0.4-0.8 px. Off by
    # default: switching it on changes the fluxes of those scenes.
    astrom_field_check: bool = False
    astrom_field_min_anchors: int = 5
    astrom_field_radius_arcmin: float = 1.0
    astrom_field_nsigma: float = 5.0
    astrom_field_floor_px: float = 1.0
    astrom_field_min_trusted: int = 10
    astrom_field_abs_px: float = 3.0
    # 'poly' or 'gp'. Only read by the non-joint `AstroCorrect` path
    # (`astrometry.py:329`); the joint path takes its basis order straight from
    # `astrom_kwargs["poly"]["order"]` (`scene.py:1475`) and never branches on
    # this. Defaulted to 'poly' so the two paths agree on which model is in
    # force under the default `fit_astrometry_joint=True`. A global GP is a
    # possible joint model but needs the cross-scene solve in TODO.md.
    astrom_model: str = "poly"
    astrom_centroid: str = "centroid"  # "centroid" (=old) | "correlation"
    astrom_kwargs: dict[str, dict] = field(
        default_factory=lambda: {"poly": {"order": 0}, "gp": {"length_scale": 400}}
    )
    #    astrom_kwargs={'poly': {'order': 2}, 'gp': {'length_scale': 400}}
    #    multi_resolution_method: str = "upsample"  # 'upsample' or 'downsample'
    multi_resolution_method: str = "upsample"  # 'upsample' or 'downsample'
    normal: str = "tree"  # 'loop' or 'tree'
    # Minimum bright anchors per scene: the floor `merge_small_scenes` merges
    # toward, and the gate below which `astrom_robust` declines to judge a
    # scene. 10 is what the MINERVA campaign configs set by hand, and it is a
    # statistical floor rather than an algebraic one: the default order-0 field
    # has two free parameters, so three anchors would determine it but leave
    # nothing to measure the scatter of. The robust pass raises the floor where
    # the basis is wider (`astrom_robust.anchor_gate` takes
    # `max(scene_minimum_anchors, 2p)`), so a higher polynomial order does not
    # need this changed with it.
    scene_minimum_anchors: int = 10

    # Aperture photometry and the catalog columns it compares against, as one
    # block (see PhotConfig). Nothing in the linear solve reads these.
    phot: "PhotConfig" = field(default_factory=lambda: PhotConfig())

    # Template extraction: dilate each segment by this many pixels (disk radius)
    # to capture more of the point-source PSF wings. Off by default (0): the
    # IDL reference (subphot.pro::build_cube) uses the exact segment, dilation
    # only adds a ring of sky noise, and its background tie-break is
    # catalog-id ordered rather than geometric. Proper wing recovery is the
    # job of template extension, not dilation.
    template_dilate_segmap: int = 0
    # Leave a source out of the fit when its S/N on the template image is
    # below this: no template, no fitted flux (its row keeps bad_value). The
    # S/N is isophotal: the template image summed over the source's segment,
    # over sqrt(sum 1/ivar) of the calibrated detection inverse variance
    # (get_bg_and_ivar, 8 x 8 block sums). Many of the faintest catalog
    # sources are not real (EGS v1.3.1: the 140,053 flag_lowsnr sources have
    # median F444W S/N 0.0), and each one fitted is a free amplitude that can
    # take flux from its neighbours. 0 (default) fits every source; the
    # MINERVA and UNCOVER runs use 5 (Ivo, 2026-12-16). With a positive value
    # every row gets its S/N in ``snr_tmpl``.
    template_min_snr: float = 0.0
    # By default template extension is applied to every source, including
    # catalog deblend children. Set True to preserve deblended child templates
    # without PSF-wing/model completion when that is desired for a validation run.
    skip_template_extension_for_deblended: bool = False
    # PSF-wing completion fills only background pixels of the (dilated)
    # segmentation map by default, so blended neighbours keep ownership of
    # their own segment pixels. Set False to fill every zero template pixel.
    extend_wings_background_only: bool = True

    # --- template build scheme ---------------------------------------------
    # One selector over the four schemes, for 1-1 comparison:
    #   'none'      segment-masked detection data only
    #   'psf_wings' least-squares PSF wings outside the segment, smooth faint
    #               limit, normalised before neighbour-owned pixels are zeroed
    #               (alias: 'default')
    #   'psf'       'none' + Templates.extend_with_psf (template convolved
    #               with the PSF fills the zero pixels)
    #   'psf_model' 'none' + Templates.extend_with_psf_model
    #   'wren'      wren/dev-wren _extended_composite (ownership + SNR blend)
    #   'classic'   IDL subphot.pro::build_cube (hard switch below tmpl_snrlo)
    # The build-time schemes live in mophongo.template_schemes; the knobs below
    # are theirs and are ignored by the other modes.
    extend_mode: str = "psf_wings"
    # 'psf_wings' scheme: in-segment SNR at which the template is pure data. Below it
    # the core rolls off to the scaled PSF, reaching a pure point source at 0.
    psf_wings_snrlo: float = 5.0
    psf_wings_blend_p: float = 2.0
    psf_wings_rms: float | None = None  # None: robust_sigma of the detection image
    # True: normalise the template after the neighbour-owned pixels are zeroed,
    # so a blended source is not credited with its own wing light on a
    # neighbour's segment; that light is already in the neighbour's flux. It
    # multiplies flux_<i>_total by the ee_tmpl of the default (False) and leaves
    # ap_flux_est3_<i> alone. docs/templates.md, "Normalization order".
    psf_wings_norm_after_zeroing: bool = False
    wren_ee_fraction: float = 0.95  # EE fraction setting the support cap R95
    wren_fit_snrlo_psf: float = 10.0  # core-weight onset is 1.5x this
    wren_wings_snr_psf: float = 3.0  # per-annulus weight onset
    wren_blend_p: float = 2.0  # blend-weight rolloff exponent
    wren_blend_annulus: float = 0.15  # halo annulus width, arcsec
    # Detection-image sky rms used when weights[0] is absent (the config-driven
    # path has no detection weight map). None: measure it with sky_sigma.
    wren_bg_rms: float | None = None
    classic_tmpl_snrlo: float = 15.0  # below this in-segment SNR: pure point source
    classic_rms: float | None = None  # None: robust_sigma of the detection image

    # scene processing
    run_scene_solver: bool = True  # Whether to run the scene solver at all
    scene_coupling_thresh: float = 1e-3  # 1% leakage threshold for scene splitting
    # Cap on templates per scene. Components over it are split by raising the
    # coupling threshold locally (inside that component only), and the merge
    # pass that follows will not grow a scene back past it; the accepted local
    # leakage is logged at DEBUG. None = no cap. The cost of a scene is quadratic in its
    # size -- the joint flux+shift solve forms a dense n x n Schur complement --
    # so this is what keeps the solve tractable, not just tidy.
    scene_max_size: int | None = 1000
    # The scene length scale, in pixels: one knob for how far a scene may reach
    # and how far it may span. Three things read it, all the same limit seen
    # from a different side of the partition:
    #   - a scene wider than this is median-bisected along its longer axis
    #     (scene._split_oversized_spatial)
    #   - an underfilled scene looks no further than this for a merge partner
    #   - a merge that would leave the scene wider than this is refused
    # scene_max_size bounds a scene's template *count* and leaves its shape
    # free, and components near the percolation threshold are dendritic: a
    # MINERVA UDS run produced a 25-template scene whose anchors spanned
    # 4300 px. That costs twice -- the astrometric shift field is then fitted
    # over an extent far larger than the correlation length the model assumes
    # (astrom_kwargs['gp']['length_scale'], 400 px), and the derivative columns
    # in assemble_scene_system_AB are dense planes over the anchors' bounding
    # box, so a scene's memory follows its bbox area, not its member count.
    # 1500 px is 120" = 2' at MINERVA's 0.08"/px, and ~4x the GP length scale
    # -- loose enough that a scene stays large compared with the correlation
    # length its shift field assumes, tight enough to break up the dendritic
    # cases. np.inf disables all three, the behaviour before 2026-08-13.
    scene_max_merge_radius: float = 1500.0
    # Both limits cut through blends in a dense field. That is no harm: scenes serve the
    # astrometry only, and the fluxes of the whole field are solved together afterwards.
    generate_scene_catalog: bool = False  # If True, generate scene catalog and exit
    # Fit one constant sky level per scene together with the fluxes, instead of
    # subtracting the smooth background map (group_sky.py). For confused images
    # (WISE, IRAC), where a map measured between the detections contains light
    # that has templates.
    fit_sky: bool = False

    def __post_init__(self):
        if self.fit_method not in ("lls", "clip", "nnls", "floor"):
            raise ValueError(
                f"fit_method must be 'lls', 'clip', 'nnls' or 'floor', got "
                f"{self.fit_method!r}"
            )
        if not (np.isfinite(self.floor_sigma) and self.floor_sigma >= 0):
            raise ValueError(f"floor_sigma must be finite and >= 0, got {self.floor_sigma!r}")
        k = self.floor_sigma_touching
        if k is not None and not (np.isfinite(k) and k >= 0):
            raise ValueError(f"floor_sigma_touching must be finite and >= 0, got {k!r}")
        if not isinstance(self.star_values, (list, tuple)) or not len(self.star_values):
            raise ValueError(f"star_values must be a list of values, e.g. [1], got {self.star_values!r}")
        at = self.star_position_columns
        if at is not None and (isinstance(at, str) or len(at) != 2):
            raise ValueError(f"star_position_columns must name two columns, [x, y], got {at!r}")
        if str(self.astrom_model).lower() not in ("poly", "gp"):
            raise ValueError(
                f"astrom_model must be 'poly' or 'gp', got {self.astrom_model!r}"
            )
        if str(self.astrom_centroid).lower() not in ("centroid", "correlation"):
            raise ValueError(
                f"astrom_centroid must be 'centroid' or 'correlation', got "
                f"{self.astrom_centroid!r}"
            )
        # The joint scene solve always reads the order of the polynomial basis.
        poly = self.astrom_kwargs.get("poly") or {}
        if "order" not in poly:
            logger.warning(
                "astrom_kwargs has no poly order: the scene astrometry uses order 0, one "
                "constant shift per scene"
            )
            self.astrom_kwargs = {**self.astrom_kwargs, "poly": {"order": 0, **poly}}
        if not self.fit_astrometry_joint and self.fit_astrometry_niter > 0:
            logger.warning(
                "fit_astrometry_joint=False: the scene solve fits fluxes only and "
                "applies no shift (fit_astrometry_niter=%d is ignored); the "
                "separate AstroCorrect step is not part of the pipeline",
                self.fit_astrometry_niter,
            )

        # columns are created with this value: an int (JSON -99) would make them int64
        self.bad_value = float(self.bad_value)

        # Coerce a JSON `phot` object into a PhotConfig, as RunConfig does for
        # `psf`. Unknown keys raise rather than being ignored: a misspelled
        # aperture setting that silently does nothing is worse than a stop.
        if isinstance(self.phot, dict):
            known = {f.name for f in fields(PhotConfig)}
            unknown = set(self.phot) - known
            if unknown:
                raise ValueError(
                    f"unknown phot config key(s): {sorted(unknown)}; "
                    f"known keys are {sorted(known)}"
                )
            self.phot = PhotConfig(**self.phot)



class SparseFitter:
    """Build sparse normal equations and quick flux/error estimates.

    Flux solving lives in :class:`mophongo.scene_fitter.SceneFitter`; this
    class owns the normal-matrix assembly, the model/residual images and the
    covariance-free flux and error estimators.
    """

    def __init__(
        self,
        templates: List[Template],
        image: np.ndarray,
        weights: np.ndarray | None = None,
        config: FitConfig | None = None,
    ) -> None:
        if weights is None:
            weights = np.ones_like(image)

        self._orig_templates = templates  # keep original templates List object
        self.templates = templates.copy()  # work in list copy for fitting, modifying

        self.n_flux = len(templates)
        for i, tmpl in enumerate(self.templates):
            tmpl.is_flux = True
            tmpl.col_idx = i

        self.image = image
        self.weights = weights
        self.config = config or FitConfig()
        self._ata = None
        self._atb = None
        self.solution: np.ndarray | None = None


    @staticmethod
    def _slice_intersection(
        a: tuple[slice, slice], b: tuple[slice, slice]
    ) -> tuple[slice, slice] | None:
        y0 = max(a[0].start, b[0].start)
        y1 = min(a[0].stop, b[0].stop)
        x0 = max(a[1].start, b[1].start)
        x1 = min(a[1].stop, b[1].stop)
        if y0 >= y1 or x0 >= x1:
            return None
        return slice(y0, y1), slice(x0, x1)

    def _weighted_norm(self, tmpl: Template) -> float:
        """Return the weighted L2 norm of ``tmpl``.
        The norm is computed by summing ``data * weight * data`` over the
        template support in the image space.
        """
        sl = tmpl.slices_original
        data = tmpl.data[tmpl.slices_cutout]
        w = self.weights[sl]
        # float64 accumulator: the operands are float32 stamps and weights, and
        # np.sum without dtype= accumulates in the input width, so this norm --
        # which becomes a diagonal of the normal matrix -- would carry only
        # float32 precision into the solve
        wnorm = float(np.sum(data * w * data, dtype=np.float64))
        tmpl.wnorm = wnorm
        return wnorm

    def build_normal(self) -> None:
        """Dispatch to the configured normal-matrix builder."""
        normal = getattr(self.config, "normal", "tree")
        if normal != "tree":
            raise ValueError(f"unsupported normal={normal!r}; only 'tree' is implemented")
        self.build_normal_tree()

    def build_normal_tree(self) -> None:
        """Construct normal matrix using an STRtree to find overlaps."""
        from shapely.geometry import box
        from shapely.strtree import STRtree

        # scan for low norm templates but keep them for now
        norms = np.array([self._weighted_norm(t) for t in self.templates])
        tol = 1e-6 * np.median(norms)
        if np.sum(norms < tol) > 0:
            logger.info("Found %d templates with low norm.", np.sum(norms < tol))
        # self.templates = [self.templates[i] for i in keep]
        # norms = [norms[i] for i in keep]

        n = len(self.templates)
        ata = lil_matrix((n, n))
        atb = np.zeros(n)

        boxes = []
        for i, tmpl in enumerate(tqdm(self.templates, total=n, desc="Building Normal matrix")):
            sl_i = tmpl.slices_original
            data_i = tmpl.data[tmpl.slices_cutout]
            w_i = self.weights[sl_i]
            img_i = self.image[sl_i]
            atb[i] = np.sum(data_i * w_i * img_i, dtype=np.float64)
            ata[i, i] = norms[i]

            y0, y1, x0, x1 = tmpl.bbox
            geom = box(x0, y0, x1, y1)
            boxes.append(geom)

        tree = STRtree(boxes)

        for i, geom in enumerate(boxes):
            sl_i = self.templates[i].slices_original
            for j in tree.query(geom):
                j = int(j)
                if j <= i:
                    continue
                inter = self._slice_intersection(sl_i, self.templates[j].slices_original)
                if inter is None:
                    continue
                w = self.weights[inter]
                sl_i_local = (
                    slice(
                        inter[0].start - sl_i[0].start + self.templates[i].slices_cutout[0].start,
                        inter[0].stop - sl_i[0].start + self.templates[i].slices_cutout[0].start,
                    ),
                    slice(
                        inter[1].start - sl_i[1].start + self.templates[i].slices_cutout[1].start,
                        inter[1].stop - sl_i[1].start + self.templates[i].slices_cutout[1].start,
                    ),
                )
                sl_j = self.templates[j].slices_original
                sl_j_local = (
                    slice(
                        inter[0].start - sl_j[0].start + self.templates[j].slices_cutout[0].start,
                        inter[0].stop - sl_j[0].start + self.templates[j].slices_cutout[0].start,
                    ),
                    slice(
                        inter[1].start - sl_j[1].start + self.templates[j].slices_cutout[1].start,
                        inter[1].stop - sl_j[1].start + self.templates[j].slices_cutout[1].start,
                    ),
                )
                arr_i = self.templates[i].data[sl_i_local]
                arr_j = self.templates[j].data[sl_j_local]
                val = np.sum(arr_i * arr_j * w, dtype=np.float64)
                ata[i, j] = val
                ata[j, i] = val

        self._ata = ata.tocsr()
        self._atb = atb
        self.rtree = tree

    def model_image(self) -> np.ndarray:
        if self.solution is None:
            raise ValueError("Solve system first")
        model = np.zeros_like(self.image, dtype=float)
        for coeff, tmpl in zip(self.solution, self._orig_templates):
            model[tmpl.slices_original] += coeff * tmpl.data[tmpl.slices_cutout]
        model[(self.weights <= 0) | np.isnan(self.weights)] = 0.0
        return model

    @property
    def ata(self):
        if self._ata is None:
            self.build_normal()
        return self._ata

    @property
    def atb(self):
        if self._atb is None:
            self.build_normal()
        return self._atb

    def add_flux_priors(self, idx, mu, sigma, *, floor=1e-12):
        """
        Add Gaussian flux priors to the UNwhitened normal:
            (x_i - mu_i)^2 / sigma_i^2  for i in sel.

        sel   : bool mask of length n or 1D integer indices
        mu    : scalar, length |sel| (paired with sel in order) or length n
                (indexed by sel); prior mean(s)
        sigma : same forms as mu; prior stddev(s)
        """
        import numpy as np
        import scipy.sparse as sp

        # Ensure normal is built (triggers pruning, etc., via properties)
        if self._ata is None or self._atb is None:
            _ = self.ata  # builds and caches
            _ = self.atb

        A = self._ata.tocsr()
        b = np.asarray(self._atb, dtype=float)
        n = b.shape[0]

        # normalize selection to integer indices
        idx = np.asarray(idx)
        idx = np.flatnonzero(idx) if idx.dtype == bool else idx.astype(int)
        if idx.size == 0:
            return
        nsel = len(idx)

        # broadcast mu/sigma to selected size: a length-n array is indexed by
        # the selection, anything else pairs with idx in the order given
        mu_all = np.asarray(mu, float)
        sig_all = np.asarray(sigma, float)
        full_mu = mu_all.ndim > 0 and len(mu_all) == n != nsel
        full_sig = sig_all.ndim > 0 and len(sig_all) == n != nsel
        mu_sel = mu_all[idx] if full_mu else np.broadcast_to(mu_all, (nsel,))
        sig_sel = sig_all[idx] if full_sig else np.broadcast_to(sig_all, (nsel,))

        # guards
        sig_sel = np.maximum(np.asarray(sig_sel, float), floor)
        lam = 1.0 / (sig_sel**2)  # precisions

        # RHS: b[i] += λ_i * μ_i
        b[idx] += lam * np.asarray(mu_sel, float)

        # Diagonal: A_ii += λ_i
        diag_inc = np.zeros(n, float)
        diag_inc[idx] = lam
        A = A + sp.diags(diag_inc, 0, shape=A.shape, format="csr")

        # write back
        self._ata = A
        self._atb = b


    def residual(self) -> np.ndarray:
        return self.image - self.model_image()

    def quick_flux(self, templates: Optional[List[Template]] = None) -> np.ndarray:
        """Return quick flux estimates based on template data and image."""
        if templates is None:
            templates = self._orig_templates
        return Templates.quick_flux(templates, self.image)

    def predicted_errors(self, templates: Optional[List[Template]] = None) -> np.ndarray:
        """Return per-source uncertainties ignoring template covariance."""
        if templates is None:
            templates = self._orig_templates
        return Templates.predicted_errors(templates, self.weights)

    def flux_and_rms(
        self, templates: Optional[List[Template]] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return flux estimates and RMS errors for templates.

        Uses existing template fluxes when available; otherwise computes
        quick fluxes and predicted errors for the first ``n_flux`` templates.

        Args:
            templates: Optional list of templates to evaluate. Defaults to
                the original templates supplied to the fitter.

        Returns:
            Tuple ``(flux, rms)`` containing the flux estimates and
            corresponding RMS errors for each template.
        """
        if templates is None:
            templates = self._orig_templates

        if templates and templates[0].flux != 0:
            flux = np.array([t.flux for t in templates[: self.n_flux]])
        else:
            flux = self.quick_flux(templates)[: self.n_flux]

        rms = self.predicted_errors(templates)[: self.n_flux]
        return flux, rms




