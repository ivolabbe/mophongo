"""Tests for ``FitConfig.template_min_snr``: sources faint on the template image are not fitted."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophongo import pipeline
from mophongo.fit import FitConfig


def _scene(ivar_value: float = 1.0) -> tuple[pipeline.Pipeline, Table]:
    """A bright source (id 1: 3x3 pixels of 10, S/N 30 at unit weight) and a
    faint one (id 2: 3x3 pixels of 0.3, S/N 0.9) on one template image."""
    image = np.zeros((41, 41), dtype=np.float32)
    segmap = np.zeros(image.shape, dtype=np.int32)
    image[9:12, 9:12] = 10.0
    segmap[9:12, 9:12] = 1
    image[29:32, 29:32] = 0.3
    segmap[29:32, 29:32] = 2
    catalog = Table({"id": [1, 2], "x": [10.0, 30.0], "y": [10.0, 30.0]})
    weight = np.full(image.shape, ivar_value, dtype=np.float32)
    pipe = pipeline.Pipeline(
        [image, image.copy()],
        segmap,
        catalog=catalog,
        weights=[weight, weight.copy()],
        psfs=[np.eye(3, dtype=float), np.eye(3, dtype=float)],
        kernels=[None, None],
        extend_templates="psf",
    )
    return pipe, catalog


def test_isophotal_snr_on_the_template_image() -> None:
    pipe, catalog = _scene(ivar_value=4.0)
    # sum over 9 pixels / sqrt(9 / ivar)
    np.testing.assert_allclose(pipe._template_snr(catalog), [90.0 / 1.5, 2.7 / 1.5])


def test_sources_below_the_cut_get_no_template_and_no_flux() -> None:
    pipe, _ = _scene()
    table, _ = pipe.run(config=FitConfig(fit_astrometry_niter=0, template_min_snr=5.0))
    reference, _ = _scene()[0].run(config=FitConfig(fit_astrometry_niter=0))

    assert [int(t.id) for t in pipe.templates_extended.templates] == [1]
    np.testing.assert_allclose(table["snr_tmpl"], [30.0, 0.9])
    by_id = {int(r["id"]): r for r in table}
    # the isolated bright source is fitted as without the cut
    assert by_id[1]["flux_1"] == pytest.approx(float(reference["flux_1"][reference["id"] == 1][0]), rel=1e-6)
    assert not np.isfinite(by_id[2]["flux_1"])


def test_the_default_fits_every_source() -> None:
    pipe, _ = _scene()
    table, _ = pipe.run(config=FitConfig(fit_astrometry_niter=0))

    assert sorted(int(t.id) for t in pipe.templates_extended.templates) == [1, 2]
    assert "snr_tmpl" not in table.colnames


def test_a_cut_without_a_detection_weight_is_refused() -> None:
    pipe, catalog = _scene()
    pipe.weights = [None, pipe.weights[1]]
    with pytest.raises(ValueError, match="detection inverse variance"):
        pipe._template_snr(catalog)
