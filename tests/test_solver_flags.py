"""What the fit table says about fluxes that the scene solve could not measure freely."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.templates import Templates


def _gauss(size: int, dx: float = 0.0, fwhm: float = 3.0) -> np.ndarray:
    yy, xx = np.indices((size, size)) - size // 2
    g = np.exp(-4 * np.log(2) * ((xx - dx) ** 2 + yy**2) / fwhm**2)
    return (g / g.sum()).astype(np.float32)


def _fit(image: np.ndarray, weight: np.ndarray, positions: list, **cfg) -> Table:
    """Fit Gaussian templates at ``positions`` (ids 1, 2, ...); a last catalog row has no template."""
    ids = list(range(1, len(positions) + 1))
    tmpls = Templates.from_cutout_models(
        [_gauss(11)] * len(ids), positions, ids, original_shape=image.shape, normalize=False
    )
    xy = [*positions, (3.0, 3.0)]
    cat = Table({"id": [*ids, 99], "x": [p[0] for p in xy], "y": [p[1] for p in xy]})
    return pipeline.run(
        [image, image.copy()], np.zeros(image.shape, dtype=np.int32), catalog=cat,
        weights=[np.ones_like(image), weight], kernels=[None, None],
        psf_throughputs=[1.0, 0.95], templates=tmpls,
        config=FitConfig(phot={"aperture_diam": None}, **cfg),
    )[0]


@pytest.mark.parametrize("method, bound", [("floor", -1.5), ("nnls", 0.0), ("clip", 0.0), ("lls", None)])
def test_flag_bound_marks_the_fluxes_held_at_the_bound(method, bound):
    """Source 1 is positive, source 2 lies in a hole of the sky five sigma deep."""
    image = np.zeros((60, 60), dtype=np.float32)
    image[15:26, 15:26] += 100 * _gauss(11)
    image[35:46, 35:46] -= 5 * _gauss(11) / np.sqrt(np.sum(_gauss(11) ** 2))
    t = _fit(image, np.ones_like(image), [(20.0, 20.0), (40.0, 40.0)],
             fit_method=method, fit_astrometry_niter=0)

    held = 0 if bound is None else 1
    assert t["flag_bound_1"].tolist() == [0, held, -1]
    if held:
        np.testing.assert_allclose(t["flux_1"][1] / t["err_pred_1"][1], bound, atol=1e-5)
    np.testing.assert_allclose(t["flux_1"][0], 100, rtol=1e-4)
