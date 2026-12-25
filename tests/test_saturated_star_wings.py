"""The scenes under the wings of a saturated star must not take the star's light."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.templates import Templates

NOISE = 0.1


def _star_psf(size: int = 61) -> np.ndarray:
    """A core of FWHM 4 pixels with 10% of the light in a halo of FWHM 16."""
    yy, xx = np.indices((size, size)) - size // 2
    core, halo = (np.exp(-4 * np.log(2) * (xx**2 + yy**2) / f**2) for f in (4.0, 16.0))
    return (0.9 * core / core.sum() + 0.1 * halo / halo.sum()).astype(np.float32)


@pytest.mark.parametrize("fit_sky", [False, True])
@pytest.mark.parametrize("niter", [0, 5])
@pytest.mark.parametrize("subtract", [False, True])
def test_neighbors_of_a_saturated_star(subtract, niter, fit_sky):
    """Two stars whose wings overlap, and faint sources 6 to 14 pixels from them; the last one is far away.

    With ``subtract_saturated_stars`` the neighbors get their own flux; without it, the default, they take the
    star's light.
    """
    psf = _star_psf()
    xy = [(60, 60), (100, 60), (68, 60), (60, 46), (100, 70), (106, 60), (80, 72), (60, 160)]
    true = np.array([1e5, 3e4, 200, 100, 150, 400, 80, 100], dtype=float)
    image = np.random.default_rng(3).normal(0, NOISE, (200, 200)).astype(np.float32)
    for (x, y), f in zip(xy, true):
        image[y - 30: y + 31, x - 30: x + 31] += f * psf
    given = image.copy()
    ids = list(range(1, len(xy) + 1))
    tmpls = Templates.from_cutout_models(
        [psf] * len(ids), [(float(x), float(y)) for x, y in xy], ids,
        original_shape=image.shape, normalize=False,
    )
    for t in tmpls.templates[:2]:
        t.is_saturated = True
        t.sat_group = int(t.id)
    cat = Table({"id": ids, "x": [float(x) for x, _ in xy], "y": [float(y) for _, y in xy]})

    option = {"subtract_saturated_stars": True} if subtract else {}

    t, res, _ = pipeline.run(
        [np.ones_like(image), image], np.zeros(image.shape, dtype=np.int32), catalog=cat,
        weights=[np.ones_like(image), np.full(image.shape, NOISE**-2, np.float32)],
        kernels=[None, None], psf_throughputs=[1.0, 1.0], templates=tmpls,
        config=FitConfig(phot={"aperture_diam": None}, fit_astrometry_niter=niter, fit_sky=fit_sky, **option),
    )

    assert t["scene_1"][0] != t["scene_1"][1] and not set(t["scene_1"][:2]) & set(t["scene_1"][2:])
    pull = (np.asarray(t["flux_1"]) - true) / np.asarray(t["err_1"])
    if not subtract:
        assert np.max(pull[2:]) > 50
        return
    assert np.all(np.abs(pull[2:]) < 5), f"neighbors: flux {t['flux_1'][2:]}, true {true[2:]}, pull {pull[2:]}"
    np.testing.assert_allclose(t["flux_1"][:2], true[:2], rtol=0.01)
    np.testing.assert_array_equal(image, given, err_msg="the band's image must come back unchanged")
    assert np.std(res[0]) < 1.2 * NOISE, "the residual holds no star light"
