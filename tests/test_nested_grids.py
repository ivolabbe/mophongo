"""The lo-res mosaic must be the hi-res grid binned from a common origin."""
from __future__ import annotations

import pytest
from astropy.wcs import WCS

from mophongo.pipeline import _check_nested_grids

HI_SCALE = 0.04 / 3600.0  # deg
SHAPE_HI = (400, 600)


def _wcs(scale: float, crpix: tuple[float, float]) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [3.5875, -30.3966667]
    w.wcs.crpix = list(crpix)
    w.wcs.cd = [[-scale, 0.0], [0.0, scale]]
    return w


def _pair(dx_hi: float = 0.0, dy_hi: float = 0.0) -> tuple[WCS, WCS]:
    """A hi-res grid and a 2x lo-res grid offset by (dx_hi, dy_hi) hi-res pixels."""
    crpix_hi = (300.5, 200.5)
    # nested: crpix_lo = (crpix_hi + 0.5) / 2; an offset moves the lo-res origin
    crpix_lo = ((crpix_hi[0] + 0.5 - dx_hi) / 2, (crpix_hi[1] + 0.5 - dy_hi) / 2)
    return _wcs(HI_SCALE, crpix_hi), _wcs(2 * HI_SCALE, crpix_lo)


def test_nested_pair_passes():
    hi, lo = _pair()
    _check_nested_grids(hi, SHAPE_HI, lo, (200, 300))


def test_subpixel_wcs_offset_is_an_astrometric_offset(caplog):
    # half a hi-res pixel: every lo-res pixel still sits over its own block
    hi, lo = _pair(dx_hi=0.5, dy_hi=0.5)
    with caplog.at_level("WARNING"):
        _check_nested_grids(hi, SHAPE_HI, lo, (200, 300))
    assert "astrometric offset" in caplog.text


def test_one_row_out_of_step_is_refused():
    # pixel edges still coincide with hi-res ones; the 2x2 blocks do not
    hi, lo = _pair(dy_hi=1.0)
    with pytest.raises(ValueError, match="common origin"):
        _check_nested_grids(hi, SHAPE_HI, lo, (200, 300))


def test_offset_footprint_is_refused():
    hi, lo = _pair(dx_hi=1616.0, dy_hi=-478.0)
    with pytest.raises(ValueError, match=r"\+1616\.00, -478\.00"):
        _check_nested_grids(hi, SHAPE_HI, lo, (200, 300))


def test_shape_not_in_the_scale_ratio_is_refused():
    hi, lo = _pair()
    with pytest.raises(ValueError, match="shape"):
        _check_nested_grids(hi, SHAPE_HI, lo, (199, 300))
