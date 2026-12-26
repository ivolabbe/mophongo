"""Post-run check of the scene astrometric shifts against the field of their neighbors.

Unit tests of the rule (:mod:`mophongo.astrom_field`) on synthetic scene
tables; the repro cases of review findings F094 (a one-anchor scene walks onto
an untemplated neighbor and converges there with flag 0) and F148 (an
anchorless scene stays at zero shift in a band with a coherent offset) on
painted Gaussian bands; and integration tests on a mock run in which one scene
is forced off: the check must re-solve it at the field shift, flag it 2, and
leave every other scene as it was.
"""

from __future__ import annotations

import os
import sys

import matplotlib
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(__file__))
from utils import make_simple_data  # noqa: E402

import mophongo.pipeline as pipeline  # noqa: E402
import mophongo.utils as mutils  # noqa: E402
from mophongo.astrom_field import (  # noqa: E402
    MEDIAN_R_PER_SIGMA,
    FieldRule,
    check_table,
    field_check,
    read_scene_table,
    scene_offsets_arcmin,
)
from mophongo.fit import FitConfig  # noqa: E402
from mophongo.scene import Scene  # noqa: E402
from mophongo.templates import Template, Templates  # noqa: E402


# --------------------------------------------------------------------------
# the rule, on synthetic scene tables
# --------------------------------------------------------------------------
def _band(n_side: int = 9, step: float = 0.5, scatter: float = 0.5, seed: int = 3):
    """A grid of trusted scenes (arcmin) with shifts scattered about a smooth field."""
    rng = np.random.default_rng(seed)
    g = (np.arange(n_side) - (n_side - 1) / 2) * step
    x, y = (a.ravel() for a in np.meshgrid(g, g))
    field = np.column_stack([0.4 + 0.05 * x, -0.3 + 0.05 * y])  # px, slowly varying
    shift = field + rng.normal(0.0, scatter, size=field.shape)
    n = len(x)
    return {
        "x": x, "y": y, "dx": shift[:, 0], "dy": shift[:, 1],
        "n_anchor": np.full(n, 12), "flag": np.zeros(n, int),
        "saturated": np.zeros(n, bool),
    }


def _check(b: dict, rule: FieldRule = FieldRule()):
    return field_check(b["x"], b["y"], b["dx"], b["dy"], b["n_anchor"], b["flag"],
                       b["saturated"], rule)


def test_trusted_scatter_is_the_per_axis_sigma():
    """sigma recovers the per-axis scatter of trusted scenes, and none of them is wild."""
    b = _band(n_side=15, scatter=0.5)
    chk = _check(b)
    assert chk.has_field and chk.n_trusted == 225
    # the field is a median of neighbors, which carries its own noise: the
    # scatter about it is slightly above the injected one
    assert 0.45 < chk.sigma < 0.62
    assert chk.threshold == pytest.approx(5.0 * chk.sigma)
    assert not chk.wild.any()
    assert MEDIAN_R_PER_SIGMA == pytest.approx(1.1774, abs=1e-4)


def test_planted_wild_scene_is_found_and_given_its_neighbors_field():
    b = _band()
    i = 40  # the center of the 9 x 9 grid
    b["dx"][i] += 6.0
    b["dy"][i] -= 2.0
    chk = _check(b)
    assert chk.wild[i] and chk.reason[i] == "deviation"
    assert chk.wild.sum() == 1
    # its field is the median of its neighbors, not of itself
    d = np.hypot(b["x"] - b["x"][i], b["y"] - b["y"][i])
    near = (d < 1.0) & (np.arange(len(d)) != i)
    assert chk.dx_field[i] == pytest.approx(np.median(b["dx"][near]))
    assert chk.dy_field[i] == pytest.approx(np.median(b["dy"][near]))
    assert chk.deviation[i] > 5.0


def test_real_regional_offset_is_not_flagged():
    """A patch of scenes that all moved together (a misregistered sub-mosaic) stays.

    As in the Abell 2744 F1000W north-west sub-mosaic: the field follows the
    patch, so its scenes agree with their neighbors and none of them is wild.
    """
    b = _band(n_side=13, scatter=0.3)
    patch = (b["x"] > 1.4) & (b["y"] > 1.4)  # a 3' x 3' corner minus the edge
    assert patch.sum() >= 9
    b["dy"][patch] += 8.0
    chk = _check(b)
    inner = patch & (b["x"] > 2.0) & (b["y"] > 2.0)
    assert inner.sum() >= 4
    assert not chk.wild[inner].any()
    # and the field there carries the offset
    assert np.all(chk.dy_field[inner] > 6.0)


def test_not_converged_saturated_and_anchorless_scenes_take_the_field():
    b = _band()
    b["flag"][3] = 1  # not converged, shift on the field
    b["dx"][4], b["dy"][4], b["flag"][4] = 0.0, 0.0, 1  # not converged, at zero (AST1)
    b["saturated"][5] = True  # a saturated group with a free shift
    b["saturated"][7] = True  # a saturated group with astrom_saturated_shift False
    b["flag"][7], b["n_anchor"][7], b["dx"][7], b["dy"][7] = -1, 0, 0.0, 0.0
    b["flag"][9], b["n_anchor"][9] = -1, 0  # no anchor, at zero shift (F148)
    b["dx"][9], b["dy"][9] = 0.0, 0.0
    chk = _check(b)
    assert chk.wild[3] and chk.reason[3] == "not converged"
    assert chk.wild[4] and chk.reason[4].startswith("not converged")
    assert chk.wild[5] and chk.reason[5] == "saturated group"
    assert chk.wild[7] and chk.reason[7] == "saturated group"
    assert chk.wild[9] and chk.reason[9] == "no shift fitted"
    # with a field every one of them is moved to it, and none is trusted
    assert chk.replace[[3, 4, 5, 7, 9]].all()
    assert chk.replace.sum() == 5
    assert not chk.trusted[[3, 4, 5, 7, 9]].any()


def test_no_field_with_few_trusted_scenes_falls_back_to_zero():
    b = {k: np.r_[v, v[:3]] for k, v in _band(n_side=3, scatter=0.2).items()}  # 12 scenes
    b["dx"][0] = 2.5  # within 3 px of zero: kept
    b["dx"][1] = 3.5  # beyond: wild, moved to zero
    b["flag"][2] = 1  # not converged with a shift: moved to zero
    b["flag"][9], b["dx"][9], b["dy"][9] = 1, 0.0, 0.0  # not converged, at zero (AST1)
    b["saturated"][3] = True  # saturated group with a converged shift: moved to zero
    b["saturated"][10] = True  # saturated group with astrom_saturated_shift False
    b["flag"][10], b["n_anchor"][10], b["dx"][10], b["dy"][10] = -1, 0, 0.0, 0.0
    b["flag"][11], b["n_anchor"][11], b["dx"][11], b["dy"][11] = -1, 0, 0.0, 0.0  # no anchor
    chk = _check(b)
    assert chk.n_trusted == 7
    assert not chk.has_field and np.isnan(chk.sigma)
    assert chk.threshold == 3.0
    assert np.all(chk.dx_field == 0.0) and np.all(chk.dy_field == 0.0)
    assert set(np.flatnonzero(chk.wild)) == {1, 2, 3, 9, 10}
    # against a zero reference, scenes already at zero stay as they are (and
    # keep flag_astrom 1 or -1); an anchorless scene is not even wild
    assert set(np.flatnonzero(chk.replace)) == {1, 2, 3}
    # the same band with the minimum lowered has a field
    assert _check(b, FieldRule(min_trusted=5)).has_field


def test_f094_numbers_in_a_band_with_a_field():
    """F094: one anchor, converged (flag 0) 3.6 px off a field near zero."""
    b = _band(scatter=0.3)
    b["n_anchor"][40], b["dx"][40], b["dy"][40] = 1, 3.62, 0.0
    chk = _check(b)
    assert chk.wild[40] and chk.replace[40] and chk.reason[40] == "deviation"
    assert not chk.trusted[40]  # one anchor: never in the field


def test_sparse_neighborhood_widens_then_gives_up():
    """Fewer than three trusted scenes within the radius: the five nearest within
    twice the radius; a scene with no neighbors within twice the radius gets no
    field, never the band median."""
    rng = np.random.default_rng(1)
    x = np.r_[np.zeros(12), 1.5, 1.6, 1.7, 9.0]
    y = np.r_[rng.uniform(-0.3, 0.3, 12), 0.0, 0.0, 0.0, 9.0]
    dx = np.r_[np.full(12, 1.0), 2.0, 2.0, 2.0, 7.0]
    n = len(x)
    chk = field_check(x, y, dx, np.zeros(n), np.full(n, 9), np.zeros(n, int),
                      np.zeros(n, bool))
    # scene 12 at x = 1.5: two trusted within 1' (13, 14); nearest five within 2'
    # are 13, 14 and three of the group at x = 0 -> median of (2, 2, 1, 1, 1) = 1
    assert chk.field_source[12] == "trusted_r2"
    assert chk.dx_field[12] == pytest.approx(1.0)
    # the far scene has nobody within 2': no field, keeps its own 7 px, not wild
    assert chk.field_source[15] == "none" and np.isnan(chk.dx_field[15])
    assert not chk.wild[15] and not chk.replace[15]
    assert chk.field_source[0] == "trusted_r1"


@pytest.mark.parametrize("after_137", [False, True])
def test_isolated_subfield_keeps_its_own_offset(after_137):
    """A sub-mosaic more than 2' from the rest of the band with its own offset of
    (-1, +9) px and only two trusted scenes, as the Abell 2744 F1000W north-west
    (PID 7078): its scenes take the local fitted field, never the band median.

    ``after_137``: its non-converged scenes have fallen back to zero (#137) and
    carry no fitted shift; the local field then rests on the converged ones."""
    b = _band(scatter=0.3)  # main band: 81 trusted scenes near (0.4, -0.3) px
    rng = np.random.default_rng(7)
    off = np.array([-1.0, 9.0])
    # patch at (8', 8'): 2 trusted, 2 converged with 2 anchors, 4 not converged
    # (one of them run away to dy +19), 3 anchorless, 1 saturated group at zero
    kinds = ["trusted"] * 2 + ["few"] * 2 + ["slow"] * 3 + ["runaway"] + ["none"] * 3 + ["sat"]
    px = 8.0 + rng.uniform(-0.6, 0.6, len(kinds))
    py = 8.0 + rng.uniform(-0.6, 0.6, len(kinds))
    sh = off + rng.normal(0.0, 0.5, (len(kinds), 2))
    sh[kinds.index("runaway")] = (-3.0, 19.0)
    n_anchor = np.array([8, 8, 2, 2, 5, 5, 5, 5, 0, 0, 0, 0])
    flag = np.array([0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1])
    sat = np.array([k == "sat" for k in kinds])
    for k in ("none", "sat"):
        sh[[i for i, kk in enumerate(kinds) if kk == k]] = 0.0
    if after_137:
        sh[flag == 1] = 0.0
    nb = len(b["x"])
    x, y = np.r_[b["x"], px], np.r_[b["y"], py]
    dx, dy = np.r_[b["dx"], sh[:, 0]], np.r_[b["dy"], sh[:, 1]]
    chk = field_check(x, y, dx, dy, np.r_[b["n_anchor"], n_anchor], np.r_[b["flag"], flag],
                      np.r_[b["saturated"], sat])
    patch = np.arange(nb, nb + len(kinds))
    band_median = np.median(np.c_[b["dx"], b["dy"]], axis=0)
    assert np.all(chk.field_source[patch] == "fitted_r2")
    fld = np.c_[chk.dx_field, chk.dy_field][patch]
    assert np.all(np.hypot(*(fld - off).T) < 1.5)  # the local offset ...
    assert np.all(np.hypot(*(fld - band_median).T) > 7.0)  # ... not the band median
    # converged scenes on the offset keep their own fit
    keep = [i for i, k in zip(patch, kinds) if k in ("trusted", "few")]
    assert not chk.replace[keep].any()
    # the runaway, the non-converged, the anchorless and the saturated group move to it
    move = [i for i, k in zip(patch, kinds) if k in ("slow", "runaway", "none", "sat")]
    assert chk.replace[move].all()
    # the main band is untouched by the patch: every field there from trusted neighbors
    assert np.all(np.isin(chk.field_source[:nb], ("trusted_r1", "trusted_r2")))
    assert not chk.wild[:nb].any()


def test_local_fitted_field_needs_three_fitted_neighbors():
    """A lone pair of fitted scenes far from the band has no field: left alone."""
    b = _band(scatter=0.3)
    nb = len(b["x"])
    x, y = np.r_[b["x"], 9.0, 9.1, 9.2], np.r_[b["y"], 9.0, 9.0, 9.0]
    dx, dy = np.r_[b["dx"], 5.0, 5.2, 0.0], np.r_[b["dy"], 0.0, 0.1, 0.0]
    chk = field_check(x, y, dx, dy, np.r_[b["n_anchor"], 3, 3, 0],
                      np.r_[b["flag"], 0, 0, -1], np.r_[b["saturated"], False, False, False])
    assert np.all(chk.field_source[nb:] == "none")
    assert not chk.wild[nb:].any() and not chk.replace[nb:].any()


def test_flag_two_is_rejected_by_the_rule():
    b = _band(n_side=3)
    b["flag"][0] = 2
    with pytest.raises(ValueError, match="flag must be -1, 0 or 1"):
        _check(b)


def test_sky_offsets_wrap_at_ra_zero():
    x, y = scene_offsets_arcmin(np.array([359.99, 0.01]), np.array([0.0, 0.0]))
    assert abs(x[1] - x[0]) == pytest.approx(0.02 * 60.0)
    assert np.all(y == 0.0)


def test_field_rule_reads_the_fit_config():
    cfg = FitConfig(astrom_field_radius_arcmin=2.0, astrom_field_nsigma=4.0,
                    astrom_field_min_trusted=7, astrom_field_abs_px=2.0,
                    astrom_field_floor_px=0.5, astrom_field_min_anchors=3)
    assert FieldRule.from_config(cfg) == FieldRule(
        min_anchors=3, radius_arcmin=2.0, nsigma=4.0, floor_px=0.5, min_trusted=7,
        abs_px=2.0,
    )
    assert FieldRule.from_config(FitConfig()) == FieldRule()
    assert FitConfig().astrom_field_check is False  # opt-in


def test_read_scene_table_recovers_the_verdict_of_replaced_scenes(tmp_path):
    """A checked run writes flag_astrom 2; the SCENES extension keeps convergence."""
    cat = Table({
        "id": [1, 2, 3, 4], "n_templates": [3, 2, 2, 1], "n_anchor": [3, 2, 0, 0],
        "ra": [10.0, 10.001, 10.002, 10.003], "dec": [-5.0] * 4,
        "dx": [0.5, 0.4, 0.0, 0.0], "dy": [0.1, 0.2, 0.0, 0.0],
        "dx_fit": [0.5, 7.0, 0.0, 0.0], "dy_fit": [0.1, 0.2, 0.0, 0.0],
        "flag_astrom": [0, 2, 2, -1],
    })
    cat.write(tmp_path / "t_scene_catalog.csv", format="ascii.csv")
    src = Table({"id": np.arange(1, 9), "scene_1": [1, 1, 1, 2, 2, 3, 3, 4],
                 "FLAG_SATURATED_TMPL": [0, 0, 0, 0, 0, 77, 77, 0]})
    scenes = Table({"id": [1, 2, 3, 4], "astrom_converged": [1, 1, -1, -1]})
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(src),
                         fits.BinTableHDU(scenes, name="SCENES")])
    hdul.writeto(tmp_path / "t_fit_table.fits")
    t = read_scene_table(tmp_path / "t_scene_catalog.csv", tmp_path / "t_fit_table.fits")
    assert t["flag"].tolist() == [0, 0, -1, -1]  # 2 resolved from SCENES
    assert t["saturated"].tolist() == [False, False, True, False]
    assert t["dx_fit"].tolist() == [0.5, 7.0, 0.0, 0.0]  # the fitted, not the applied
    assert t["flag_astrom"].tolist() == [0, 2, 2, -1]

    # without SCENES the verdict of a replaced scene is lost: say so
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(src)]).writeto(
        tmp_path / "u_fit_table.fits")
    with pytest.raises(ValueError, match="flag_astrom 2"):
        read_scene_table(tmp_path / "t_scene_catalog.csv", tmp_path / "u_fit_table.fits")


# --------------------------------------------------------------------------
# review findings F094 and F148 on painted Gaussian bands
# --------------------------------------------------------------------------
# Gaussian stamps and a painted image, as in the review's scene repro
# (findings F094 and F148, scratchpad/review/scene/common.py).
_HALF = 12


def _stamp(xc: float, yc: float, sigma: float) -> tuple[np.ndarray, tuple[int, int]]:
    n = 2 * _HALF + 1
    x0, y0 = int(round(xc)) - _HALF, int(round(yc)) - _HALF
    yy, xx = np.mgrid[y0:y0 + n, x0:x0 + n]
    g = np.exp(-0.5 * (((xx - xc) / sigma) ** 2 + ((yy - yc) / sigma) ** 2))
    return g / g.sum(), (x0, y0)


def _template(xc: float, yc: float, sigma: float, label: int, shape: tuple[int, int]) -> Template:
    s, origin = _stamp(xc, yc, sigma)
    return Template.from_stamp(s.astype(np.float32), origin, (xc, yc), shape, label=label)


def _paint(shape: tuple[int, int], sources: list, sigma: float) -> np.ndarray:
    """Sum of unit-normalized Gaussians ``(x, y, flux)`` at their true positions."""
    img = np.zeros(shape)
    for x, y, f in sources:
        s, (x0, y0) = _stamp(x, y, sigma)
        ys = slice(max(y0, 0), min(y0 + s.shape[0], shape[0]))
        xs = slice(max(x0, 0), min(x0 + s.shape[1], shape[1]))
        img[ys, xs] += f * s[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return img


def _solve_band(xy, flux, extra, true_shift, shape, sigma, noise, cfg, seed):
    """Templates at ``xy``; the image holds them at ``xy + true_shift`` plus the
    untemplated ``extra`` sources. Scenes generated and refined as ``run`` does,
    on a bare Pipeline carrying a 40 mas WCS. Returns ``(pipe, scenes, templates)``."""
    from astropy.wcs import WCS
    from mophongo.scene import generate_scenes

    rng = np.random.default_rng(seed)
    srcs = [(x + true_shift[0], y + true_shift[1], f) for (x, y), f in zip(xy, flux)] + extra
    img = (_paint(shape, srcs, sigma) + rng.normal(0, noise, shape)).astype(np.float32)
    wht = np.full(shape, 1 / noise**2, np.float32)
    tm = [_template(x, y, sigma, k + 1, shape) for k, (x, y) in enumerate(xy)]
    scenes, _ = generate_scenes(
        tm, img, wht, coupling_thresh=cfg.scene_coupling_thresh, max_size=cfg.scene_max_size,
        astrom_minimum_snr=cfg.astrom_minimum_snr, isolation_thresh=cfg.astrom_isolation_thresh,
        minimum_bright=cfg.scene_minimum_anchors, max_merge_radius=cfg.scene_max_merge_radius)
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2, shape[0] / 2]
    w.wcs.crval = [3.6, -30.4]
    w.wcs.cdelt = [-0.04 / 3600, 0.04 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    pipe = pipeline.Pipeline.__new__(pipeline.Pipeline)
    pipe.wcs, pipe.astrom_field_tables = [w], {}
    for s in scenes:
        s.set_band(img, wht, config=cfg)
        pipe._refine_scene_astrometry(s, cfg)
    return pipe, scenes, tm


def test_f094_one_anchor_scene_on_an_intruder_goes_back_to_zero():
    """F094: one bright anchor, 30 faint sources, and an untemplated source of
    twice its flux 5 px away; no true shift. The scene walks ~3.6 px onto the
    intruder and converges there (flag 0), dragging the faint fluxes down by 30%.
    The band has no field (one scene), so the check sets it back to zero (3.6 px
    is beyond astrom_field_abs_px) and flags it 2."""
    rng = np.random.default_rng(5)
    xy = [(150.0, 150.0)] + [tuple(p) for p in rng.uniform(40, 260, (30, 2))]
    flux = np.array([2000.0] + [5.0] * 30)
    cfg = FitConfig()
    pipe, scenes, tm = _solve_band(xy, flux, [(155.0, 150.0, 4000.0)], (0.0, 0.0),
                                   (300, 300), 3.0, 0.05, cfg, seed=5)
    far = np.hypot(*(np.array(xy) - 150.0).T) > 40
    far[0] = False

    def faint_ratio() -> float:
        return float(np.median(np.array([t.flux for t in tm])[far] / flux[far]))

    assert len(scenes) == 1
    s = scenes[0]
    # the defect, as the review found it
    assert int(np.sum(s.is_bright)) == 1 and s.astrom_converged is True
    assert np.hypot(*s.mean_shift()) > 3.0
    assert pipeline._scene_flag_astrom(s) == 0
    before = faint_ratio()
    assert before < 0.85

    pipe._astrom_field_check(scenes, cfg, 1)
    assert s.astrom_field_replaced and pipeline._scene_flag_astrom(s) == 2
    assert np.hypot(*s.astrom_fit_shift) > 3.0 and s.astrom_field == (0.0, 0.0)
    assert all(np.all(t.shifted == 0.0) for t in s.templates)
    assert abs(faint_ratio() - 1.0) < 0.05


def _f148_band(cfg: FitConfig):
    """Twelve groups of six bright sources (anchors) on a 4 x 3 grid and one
    cluster of 40 faint sources (no anchor), the band offset by (0.96, 1.19) px
    as UDS F770W (review finding F148)."""
    rng = np.random.default_rng(11)
    xy, flux = [], []
    for gx in (100.0, 300.0, 500.0, 700.0):
        for gy in (100.0, 300.0, 500.0):
            for a in np.arange(6) * np.pi / 3:
                xy.append((gx + 14 * np.cos(a), gy + 14 * np.sin(a)))
                flux.append(300.0)
    faint = rng.uniform((790.0, 560.0), (880.0, 680.0), (40, 2))
    xy += [tuple(p) for p in faint]
    flux = np.array(flux + [5.0] * 40)
    return _solve_band(xy, flux, [], (0.96, 1.19), (700, 900), 2.85, 0.05, cfg, seed=11), flux


@pytest.mark.parametrize("min_trusted", [10, 13])
def test_f148_anchorless_scene_takes_the_field_where_there_is_one(min_trusted):
    """F148: with a field (12 trusted scenes >= 10) the anchorless scenes take
    it, flag 2, and their fluxes come back; without one (minimum 13) they stay
    at zero shift with flag -1.

    The faint cluster also forms one scene with two anchors (blended faint
    pairs) that converges 1.5 px off the field, an F094 case: with the field it
    is replaced as well, without one it is within 3 px of zero and stays."""
    cfg = FitConfig(scene_minimum_anchors=5, scene_max_merge_radius=80.0,
                    astrom_field_min_trusted=min_trusted)
    (pipe, scenes, tm), flux = _f148_band(cfg)
    ids = {s.id: np.array([int(t.id) - 1 for t in s.templates]) for s in scenes}
    bright = [s for s in scenes if np.all(flux[ids[s.id]] > 10)]
    rest = [s for s in scenes if s not in bright]
    dark = [s for s in rest if s.astrom_converged is None]
    assert len(bright) == 12 and all(s.astrom_converged for s in bright)
    assert all(np.all(flux[ids[s.id]] < 10) for s in rest)
    assert all(int(np.sum(s.is_bright)) == 0 for s in dark)
    in_dark = np.concatenate([ids[s.id] for s in dark])
    assert len(in_dark) >= 20

    def ratio(idx: np.ndarray) -> float:
        return float(np.mean(np.array([t.flux for t in tm])[idx] / flux[idx]))

    before = ratio(in_dark)
    assert before < 0.96  # fitted at zero shift, 1.5 px off: low by ~6%
    pipe._astrom_field_check(scenes, cfg, 1)
    table = pipe.astrom_field_tables[1]
    if min_trusted <= 12:
        assert table.meta["has_field"]
        for s in rest:  # anchorless (F148) and the 2-anchor walker (F094)
            assert s.astrom_field_replaced and pipeline._scene_flag_astrom(s) == 2
            np.testing.assert_allclose(s.astrom_field, (0.96, 1.19), atol=0.05)
            for t in s.templates:
                np.testing.assert_allclose(t.shifted, s.astrom_field, atol=1e-12)
        assert abs(ratio(in_dark) - 1.0) < 0.03
        assert abs(ratio(np.flatnonzero(flux < 10)) - 1.0) < 0.03
    else:
        assert not table.meta["has_field"]
        for s in dark:
            assert not s.astrom_field_replaced and pipeline._scene_flag_astrom(s) == -1
            assert all(np.all(t.shifted == 0.0) for t in s.templates)
        assert ratio(in_dark) == before
    # the bright groups keep their own shifts either way
    assert not any(s.astrom_field_replaced for s in bright)


# --------------------------------------------------------------------------
# setting a template's shift through the Templates shift API
# --------------------------------------------------------------------------
def test_set_template_shift_resamples_once_from_the_pre_shift_pixels():
    yy, xx = np.mgrid[:41, :41]
    parent = np.exp(-((xx - 20.3) ** 2 + (yy - 19.6) ** 2) / 6.0)
    fresh = Template(parent, (20.0, 20.0), (21, 21), label=1)
    moved = Template(parent, (20.0, 20.0), (21, 21), label=1)
    base = moved.data.copy()

    # as the passes leave it: shifted twice, accumulated (1.3, -0.7)
    moved.to_shift[:] = (1.0, -0.5)
    Templates.apply_template_shifts([moved])
    moved.to_shift[:] = (0.3, -0.2)
    Templates.apply_template_shifts([moved])
    np.testing.assert_allclose(moved.shifted, [1.3, -0.7])

    pipeline._set_template_shift([moved], 0.2, 0.1)
    fresh.to_shift[:] = (0.2, 0.1)
    Templates.apply_template_shifts([fresh])
    np.testing.assert_array_equal(moved.data, fresh.data)
    np.testing.assert_array_equal(moved.shifted, [0.2, 0.1])
    np.testing.assert_array_equal(moved.to_shift, [0.0, 0.0])
    assert moved.flag & Template.FLAG_SHIFTED

    # zero: the original pixels, to the rounding of the resampling
    pipeline._set_template_shift([moved], 0.0, 0.0)
    np.testing.assert_allclose(moved.data, base, atol=1e-6 * base.max())
    np.testing.assert_array_equal(moved.shifted, [0.0, 0.0])

    # released pre-shift pixels: refuse rather than resample resampled data
    pipeline._set_template_shift([moved], 0.5, 0.5)
    moved.__dict__.pop("_data_unshifted")
    with pytest.raises(RuntimeError, match="released"):
        pipeline._set_template_shift([moved], 0.0, 0.0)


# --------------------------------------------------------------------------
# a mock run with one scene forced off
# --------------------------------------------------------------------------
OFFSET = (0.6, -0.4)  # injected band offset, px: the field the scenes fit
TARGET = 5  # scene forced off
KICK = (4.0, -3.0)  # px, added to its shift after its own refinement


def _mock_pipeline(tmp_path, *, kick: bool, slow: bool = False, **cfg) -> pipeline.Pipeline:
    """Eight scenes fitting a common offset; scene TARGET kicked off by KICK, or
    (``slow``) given a single astrometric pass, so that it does not converge and
    falls back to zero shift (#137)."""
    from astropy.wcs import WCS
    from scipy.ndimage import shift as nd_shift

    tmp_path.mkdir(parents=True, exist_ok=True)
    size = 241
    images, segmap, catalog, psfs, _truth, wht = make_simple_data(
        seed=7, nsrc=40, size=size, ndilate=2, peak_snr=50.0
    )
    images = [im.copy() for im in images]
    images[1] = nd_shift(images[1], (OFFSET[1], OFFSET[0]), order=3, mode="nearest")
    kernel = mutils.matching_kernel(psfs[0], psfs[1])
    w = WCS(naxis=2)
    w.wcs.crpix = [size / 2, size / 2]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-1e-5, 1e-5]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    config = FitConfig(
        fit_astrometry_niter=8, astrom_minimum_snr=0.0, astrom_isolation_thresh=0.0,
        scene_minimum_anchors=3, astrom_field_min_anchors=2,
        **{"astrom_field_check": True, **cfg},
    )
    pipe = pipeline.Pipeline(
        images, segmap, catalog=catalog, weights=[x.copy() for x in wht],
        kernels=[None, kernel], psfs=psfs, wcs=[w, w], config=config,
    )
    pipe.run_config = pipeline.RunConfig(
        name="t", out_dir=str(tmp_path), sci_hi="hi.fits", segmap="seg.fits",
        catalog="cat.fits", sci_lo="lo.fits", wht_lo="wht.fits",
        csv_hi="hi.csv", csv_lo="lo.csv",
    )
    pipe.out_dir = tmp_path
    if kick:
        refine = pipe._refine_scene_astrometry

        def kicked(scene, config):
            out = refine(scene, config)
            if scene.id == TARGET:
                # a runaway that converged on the wrong answer: moved on, then
                # solved there, as the closing solve would have
                for t in scene.templates:
                    t.to_shift[:] = KICK
                Templates.apply_template_shifts(scene.templates)
                scene.A, scene.b = None, None
                from dataclasses import replace
                scene.solve(config=replace(config, fit_astrometry_niter=0))
            return out

        pipe._refine_scene_astrometry = kicked
    if slow:
        refine = pipe._refine_scene_astrometry

        def one_pass(scene, config):
            from dataclasses import replace
            if scene.id == TARGET:
                config = replace(config, fit_astrometry_niter=1)
            return refine(scene, config)

        pipe._refine_scene_astrometry = one_pass
    pipe.run()
    return pipe


def _fluxes(pipe: pipeline.Pipeline) -> dict[int, np.ndarray]:
    return {s.id: np.array([t.flux for t in s.templates]) for s in pipe.scenes}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The same mock: clean, kicked with the check, kicked without it."""
    d = tmp_path_factory.mktemp("astrom_field")
    return {
        "clean": _mock_pipeline(d / "clean", kick=False, astrom_field_min_trusted=3),
        "check": _mock_pipeline(d / "check", kick=True, astrom_field_min_trusted=3),
        "off": _mock_pipeline(d / "off", kick=True, astrom_field_min_trusted=3,
                              astrom_field_check=False),
    }


def test_kicked_scene_comes_back_to_the_field(runs):
    pipe = runs["check"]
    by_id = {s.id: s for s in pipe.scenes}
    s = by_id[TARGET]
    assert len(pipe.scenes) >= 6 and len(s.templates) >= 5

    # the check saw the kick, and replaced it by the field of the others
    assert s.astrom_field_replaced
    clean = {c.id: c for c in runs["clean"].scenes}[TARGET]
    np.testing.assert_allclose(s.astrom_fit_shift,
                               np.add(clean.astrom_fit_shift, KICK), atol=1e-9)
    others = [c for c in pipe.scenes if c.id != TARGET]
    expect = np.median([c.astrom_fit_shift for c in others], axis=0)
    np.testing.assert_allclose(s.astrom_field, expect, atol=1e-12)
    for t in s.templates:
        np.testing.assert_allclose(t.shifted, s.astrom_field, atol=1e-12)
    assert not any(c.astrom_field_replaced for c in others)

    # the anchors of its shift fit are kept
    assert int(np.sum(s.is_bright)) == int(np.sum(clean.is_bright))

    # the fit table follows the scene: flag 2 for its sources, as before elsewhere
    tab = pipe.table
    in_target = np.asarray(tab["scene_1"]) == TARGET
    assert np.all(np.asarray(tab["flag_astrom_1"])[in_target] == 2)
    np.testing.assert_array_equal(
        np.asarray(tab["flag_astrom_1"])[~in_target],
        np.asarray(runs["clean"].table["flag_astrom_1"])[~in_target],
    )


def test_kicked_scene_fluxes_recover_and_the_rest_are_unchanged(runs):
    clean, check, off = (_fluxes(runs[k]) for k in ("clean", "check", "off"))
    err = np.array([t.err for t in {s.id: s for s in runs["clean"].scenes}[TARGET].templates])

    # without the check the kick costs the scene its fluxes ...
    lost = np.abs(off[TARGET] - clean[TARGET]) / err
    assert lost.max() > 5.0
    # ... with it they come back: the field is within 0.02 px of the scene's own
    # fit, and the fluxes within a fraction of their error of the clean run's
    field = {s.id: s for s in runs["check"].scenes}[TARGET].astrom_field
    own = {s.id: s for s in runs["clean"].scenes}[TARGET].astrom_fit_shift
    assert np.hypot(*np.subtract(field, own)) < 0.02
    back = np.abs(check[TARGET] - clean[TARGET]) / err
    assert back.max() < 0.5 and np.median(back) < 0.1

    # every other scene is that of the clean run (one flux solve for the field: to its tolerance)
    for scene in runs["clean"].scenes:
        if scene.id != TARGET:
            small = 1e-3 * np.array([t.err for t in scene.templates])
            assert np.all(np.abs(check[scene.id] - clean[scene.id]) < small)


def test_check_off_keeps_the_kick_and_records_no_field(runs):
    s = {c.id: c for c in runs["off"].scenes}[TARGET]
    assert not s.astrom_field_replaced and s.astrom_field is None
    for t in s.templates:
        assert np.hypot(*(t.shifted - np.add(OFFSET, KICK))) < 0.5
    assert runs["off"].astrom_field_tables == {}
    assert not np.any(np.asarray(runs["off"].table["flag_astrom_1"]) == 2)


@pytest.mark.parametrize("min_trusted", [3, 10])
def test_unconverged_scene_takes_the_field(tmp_path, min_trusted):
    """A scene that does not converge falls back to zero shift with flag 1
    (#137, test_astrom_nonconverged.py). With a field in the band (7 trusted
    neighbors >= 3) the check then moves it to the field: flag 2. Without one
    (minimum 10) it stays at zero with flag 1."""
    pipe = _mock_pipeline(tmp_path, kick=False, slow=True, astrom_field_min_trusted=min_trusted)
    s = {c.id: c for c in pipe.scenes}[TARGET]
    assert s.astrom_converged is False and s.astrom_niter == 1
    assert s.astrom_fit_shift == (0.0, 0.0)  # #137's fallback, before the check
    member = np.asarray(pipe.table["scene_1"]) == TARGET
    if min_trusted == 3:
        assert s.astrom_field_replaced and pipeline._scene_flag_astrom(s) == 2
        assert np.hypot(*s.astrom_field) > 0.5
        for t in s.templates:
            np.testing.assert_allclose(t.shifted, s.astrom_field, atol=1e-12)
        assert np.all(np.asarray(pipe.table["flag_astrom_1"])[member] == 2)
    else:
        assert not s.astrom_field_replaced and pipeline._scene_flag_astrom(s) == 1
        assert all(np.all(t.shifted == 0.0) for t in s.templates)
        assert np.all(np.asarray(pipe.table["flag_astrom_1"])[member] == 1)


def test_no_field_sets_wild_scenes_to_zero_shift(tmp_path):
    """Too few trusted scenes for a field (default minimum 10 > 8 scenes):
    the kicked scene goes back to zero shift, the others keep their own."""
    pipe = _mock_pipeline(tmp_path, kick=True)
    table = pipe.astrom_field_tables[1]
    assert not table.meta["has_field"] and table.meta["threshold"] == 3.0
    for s in pipe.scenes:
        if s.id == TARGET:
            assert s.astrom_field_replaced and s.astrom_field == (0.0, 0.0)
            assert all(np.all(t.shifted == 0.0) for t in s.templates)
        else:  # 0.72 px off zero, within 3 px: kept
            assert not s.astrom_field_replaced
            assert np.hypot(*s.mean_shift()) > 0.5


def test_outputs_carry_the_check_and_the_command_reproduces_it(runs, tmp_path):
    """Scene catalog, SCENES extension, figure; and `mophongo astrometry` on the
    finished run finds the same wild scene."""
    from mophongo.cli import astrometry_check, finished_runs, main

    pipe = runs["check"]
    out = pipe.out_dir
    fits.writeto(out / "hi.fits", np.asarray(pipe.images[0], np.float32), overwrite=True)
    pipe.run_config.sci_hi = str(out / "hi.fits")
    pipe.run_config.save_stamps = False
    pipe.run_config.scene_plots = False
    pipe.write_outputs()

    cat = Table.read(out / "t_scene_catalog.csv", format="ascii.csv")
    assert {"dx_fit", "dy_fit", "dx_field", "dy_field"} <= set(cat.colnames)
    row = cat[cat["id"] == TARGET][0]
    s = {c.id: c for c in pipe.scenes}[TARGET]
    assert row["flag_astrom"] == 2
    assert (row["dx"], row["dy"]) == pytest.approx(s.astrom_field, abs=1e-9)
    assert (row["dx_fit"], row["dy_fit"]) == pytest.approx(s.astrom_fit_shift, abs=1e-9)
    rest = cat[cat["id"] != TARGET]
    np.testing.assert_array_equal(rest["dx"], rest["dx_fit"])
    assert set(rest["flag_astrom"]) == {0}

    sc = Table.read(out / "t_fit_table.fits", hdu="SCENES")
    assert sc["astrom_replaced"].tolist() == [int(i == TARGET) for i in sc["id"]]
    # 8 scenes within 1': every field from trusted neighbors within the radius
    assert set(np.char.strip(np.asarray(sc["field_source"], str))) == {"trusted_r1"}
    assert (out / "t_shift_check.png").exists()

    # the SCENES extension puts the check back onto regrouped scenes
    pipe.scene_fit = sc
    bare = [Scene(id=int(i), templates=[], fitter=None) for i in sc["id"]]
    assert pipe.restore_scene_fit(bare) == len(bare)
    back = {b.id: b for b in bare}[TARGET]
    assert back.astrom_field_replaced
    np.testing.assert_allclose(back.astrom_field, s.astrom_field, atol=1e-12)
    assert back.astrom_field_source == "trusted_r1"

    # the command on the finished run: the same wild scene, from the files alone
    assert finished_runs(out) == [(out, "t")]
    dest = tmp_path / "diag"
    table = astrometry_check(out, "t", dest)
    assert np.asarray(table["id"])[np.asarray(table["wild"])].tolist() == [TARGET]
    np.testing.assert_allclose(
        [table[table["id"] == TARGET][0][k] for k in ("dx_field", "dy_field")],
        s.astrom_field, atol=1e-9,
    )
    wild = Table.read(dest / "t_wild_scenes.csv", format="ascii.csv")
    assert wild["id"].tolist() == [TARGET] and wild["reason"][0] == "deviation"
    assert wild["field_source"][0] == "trusted_r1"
    assert (dest / "t_shift_check.png").exists()

    main(["astrometry", str(out.parent), "-o", str(tmp_path / "cli")])
    assert (tmp_path / "cli" / "t_wild_scenes.csv").exists()
