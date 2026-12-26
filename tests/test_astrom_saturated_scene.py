"""``FitConfig.astrom_saturated_shift``: the shift of scenes of saturated templates.

A saturated group (the fragments of one ``FLAG_SATURATED_TMPL`` id) is held
out of the scene partitioning and solved as its own scene. In the Abell 2744
run4 fits (2026-12-07) the rigid shift of those scenes did not converge in 5-8
of the 13-18 such scenes per band and ran to 4-14 fit pixels. The default keeps
that shift; ``astrom_saturated_shift=False`` solves the scene flux-only, with no
anchors.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import shift as nd_shift

from mophongo.fit import FitConfig
from mophongo.scene import generate_scenes
from mophongo.scene_fitter import SceneFitter
from mophongo.templates import Templates

TRUE_DX, TRUE_DY = 0.3, 0.2


def _scenes(saturated: bool):
    """Two adjacent fragments of one source, observed shifted by (0.3, 0.2) px.

    Returns the scene holding the two fragments; with ``saturated`` they carry
    one saturated group id, so they form a saturated-group scene. Without it
    the two single-anchor scenes are merged into one (``minimum_bright=2``).
    """
    shape = (80, 80)
    positions = [(40, 38), (40, 44)]
    image = np.zeros(shape, dtype=np.float32)
    segmap = np.zeros(shape, dtype=np.int32)
    yy, xx = np.indices(shape)
    for k, (y, x) in enumerate(positions, start=1):
        mask = (yy - y) ** 2 + (xx - x) ** 2 <= 9
        image[mask] += 1.0
        segmap[mask] = k
    tmpls = Templates()
    tmpls.extract_templates(image, segmap, [(x, y) for y, x in positions])
    if saturated:
        for t in tmpls.templates:
            t.is_saturated = True
            t.sat_group = 5

    rng = np.random.default_rng(6)
    fit_img = nd_shift(image, (TRUE_DY, TRUE_DX), order=3) * 25.0
    fit_img += rng.normal(0.0, 0.01, shape).astype(np.float32)
    weight = np.full(shape, 1e4, dtype=np.float32)
    scenes, _ = generate_scenes(
        tmpls.templates, fit_img, weight, coupling_thresh=0.0, minimum_bright=2,
    )
    assert len(scenes) == 1 and len(scenes[0].templates) == 2
    return scenes[0]


def _joint_cfg(**kw) -> FitConfig:
    return FitConfig(
        fit_astrometry_joint=True, fit_astrometry_niter=1,
        astrom_isolation_thresh=0.0, astrom_damping=1.0, **kw,
    )


def test_saturated_shift_off_fits_no_shift():
    """astrom_saturated_shift=False: flux-only solve, no shift, no anchors, templates unmoved."""
    scene = _scenes(saturated=True)
    A, b = scene.A.copy(), scene.b.copy()
    flux, _, shifts, _ = scene.solve(
        config=_joint_cfg(astrom_saturated_shift=False), apply_shifts=True
    )

    assert shifts is None and scene.shifts is None
    assert not scene.is_bright.any()
    for t in scene.templates:
        assert np.all(t.to_shift == 0.0)
        assert np.all(np.asarray(t.shifted[:2]) == 0.0)
    # the fluxes are exactly the flux-only solution of the same system
    ref = SceneFitter.solve(A, b, config=replace(_joint_cfg(), fit_astrometry_niter=0))
    np.testing.assert_array_equal(flux, ref.flux)


def test_saturated_group_scene_keeps_rigid_shift_by_default():
    """Default: one rigid order-0 shift, every fragment an anchor."""
    scene = _scenes(saturated=True)
    scene.solve(config=_joint_cfg(), apply_shifts=False)

    assert scene.shifts is not None and len(scene.shifts) == 2
    assert scene.is_bright.all()
    shifts = np.array([t.to_shift for t in scene.templates])
    np.testing.assert_allclose(shifts[0], shifts[1], atol=1e-8)
    np.testing.assert_allclose(shifts[0], [TRUE_DX, TRUE_DY], atol=0.15)


def test_ordinary_scene_still_fits_its_shift():
    """The option does not touch scenes of unsaturated templates."""
    scene = _scenes(saturated=False)
    scene.solve(config=_joint_cfg(astrom_saturated_shift=False), apply_shifts=False)

    assert scene.shifts is not None and len(scene.shifts) == 2
    shifts = np.array([t.to_shift for t in scene.templates])
    np.testing.assert_allclose(shifts[0], [TRUE_DX, TRUE_DY], atol=0.15)
