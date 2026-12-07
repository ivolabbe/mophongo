"""Review finding F036: a catalog position on a neighbor's segment.

A template takes the segment label under its rounded position as its id. When
the position of row 2 rounds onto a pixel of row 1's segment, extraction built
a second template with id 1 and none for row 2: row 1 was then fitted with two
near-identical templates (its error inflated, its aperture columns written by
whichever template came last) and row 2 got no photometry, with no warning.
The pipeline now passes the catalog ids to extraction, which skips such a
position and names it in a warning, so row 1 keeps exactly one template.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS
from scipy.signal import fftconvolve

from mophongo import pipeline
from mophongo.fit import FitConfig
from mophongo.psf import PSF
from mophongo.templates import Templates

N = 96
YY, XX = np.mgrid[:N, :N]


def _wcs() -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [N / 2, N / 2]
    w.wcs.cdelt = [-0.04 / 3600.0, 0.04 / 3600.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _gauss(px: float, py: float, f: float, fwhm: float = 2.0) -> np.ndarray:
    s = fwhm / 2.3548
    return f * np.exp(-((XX - px) ** 2 + (YY - py) ** 2) / (2 * s**2)) / (2 * np.pi * s**2)


def _kernel(size: int, fwhm: float) -> np.ndarray:
    k = np.mgrid[:size, :size] - size // 2
    g = np.exp(-(k[0] ** 2 + k[1] ** 2) / (2 * (fwhm / 2.3548) ** 2))
    return g / g.sum()


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sources 1 (bright) and 2 (8 px apart, sharing an edge) and an isolated 3."""
    hi = _gauss(40, 48, 300.0) + _gauss(48, 48, 100.0) + _gauss(75, 20, 100.0)
    seg = np.zeros((N, N), np.int32)
    seg[(XX - 40) ** 2 + (YY - 48) ** 2 < 36] = 1
    seg[((XX - 48) ** 2 + (YY - 48) ** 2 < 25) & (seg == 0)] = 2
    seg[(XX - 75) ** 2 + (YY - 20) ** 2 < 36] = 3
    kern = _kernel(31, np.sqrt(4.0**2 - 2.0**2))
    lo = fftconvolve(hi, kern, mode="same")
    lo = lo + 0.05 * np.random.default_rng(2).standard_normal((N, N))
    return hi, seg, lo, kern


def _run(x2: float) -> tuple[Table, list[int]]:
    """Fit the scene with row 2's catalog position at ``x2`` (its segment spans 44-52)."""
    hi, seg, lo, kern = _scene()
    cat = Table(
        {
            "id": [1, 2, 3],
            "x": [40.0, x2, 75.0],
            "y": [48.0, 48.0, 20.0],
            "tot_cor": [1.0, 1.0, 1.0],
        }
    )
    tab, _res, pipe = pipeline.run(
        [hi, lo],
        seg,
        catalog=cat,
        weights=[np.full((N, N), 1e4), np.full((N, N), 400.0)],
        kernels=[None, kern],
        wcs=[_wcs(), _wcs()],
        psfs=[PSF.gaussian(41, fwhm=2.0).array, PSF.gaussian(41, fwhm=4.0).array],
        config=FitConfig(
            fit_astrometry_niter=0, phot={"aperture_ee": 0.5, "totcor_col": "tot_cor"}
        ),
    )
    return tab, [int(t.id) for t in pipe.all_templates[0]]


def test_position_on_a_neighbor_segment_leaves_the_neighbor_one_template(caplog) -> None:
    clean, ids_clean = _run(48.0)
    with caplog.at_level(logging.WARNING, logger="mophongo.templates"):
        shifted, ids_shifted = _run(45.4)  # rounds to x = 45, on segment 1

    assert ids_clean == [1, 2, 3]
    assert ids_shifted == [1, 3], f"template ids {ids_shifted}"
    # the row whose position is off its own segment is named, with the neighbor
    assert "1 catalog position(s) lie on another source's segment" in caplog.text
    assert "2 on 1" in caplog.text

    row = {int(i): k for k, i in enumerate(shifted["id"])}
    r1, r2 = row[1], row[2]
    # row 1 is no longer fitted twice: its error and its released est3 flux
    # are those of the clean catalog. The light of source 2 is now unmodelled,
    # which leaves a small bias on row 1 (0.07% here), not a factor of 60.
    assert float(shifted["err_1"][r1]) == pytest.approx(float(clean["err_1"][0]), rel=0.05)
    for col in ("flux_1", "ap_model_1", "ap_flux_est3_1"):
        assert float(shifted[col][r1]) == pytest.approx(float(clean[col][0]), rel=0.01), col
    # row 2 has no template: no photometry, as for a position on background
    assert np.isnan(float(shifted["flux_1"][r2]))
    # row 3 is unaffected
    assert float(shifted["ap_flux_est3_1"][row[3]]) == pytest.approx(
        float(clean["ap_flux_est3_1"][2]), rel=1e-6
    )


def test_extract_templates_checks_the_label_only_when_given_ids() -> None:
    hi, seg, _lo, _kern = _scene()
    positions = [(40.0, 48.0), (45.4, 48.0), (75.0, 20.0)]

    # without ids every labelled position gives a template (unchanged default)
    plain = Templates().extract_templates(hi, seg, positions)
    assert [int(t.id) for t in plain] == [1, 1, 3]

    checked = Templates().extract_templates(hi, seg, positions, ids=[1, 2, 3])
    assert [int(t.id) for t in checked] == [1, 3]
    # a position on background is still skipped silently either way
    on_sky = Templates().extract_templates(hi, seg, [(5.0, 5.0)], ids=[7])
    assert on_sky == []

    with pytest.raises(ValueError, match="ids has 2 entries for 3 positions"):
        Templates().extract_templates(hi, seg, positions, ids=[1, 2])
