"""The low-level PSF-grid helpers default to what the factory and the config do."""

from __future__ import annotations

import pandas as pd

from mophongo import jwst_psf
from mophongo.psf_factory import PSFFactory, dates_from_csv


def test_dates_from_csv_defaults_to_one_date_per_mjd(tmp_path):
    """Called without a mode it returns every epoch, as PSFFactory and psf.date_mode do."""
    csv = tmp_path / "frames_wcs.csv"
    pd.DataFrame({"mjd-avg": [60000.2, 60000.4, 60001.1, 60300.0]}).to_csv(csv, index=False)

    got = dates_from_csv(csv)

    assert got == [60000.0, 60001.0, 60300.0]
    assert got == dates_from_csv(csv, PSFFactory.date_mode)
    assert len(dates_from_csv(csv, "modal")) == 1  # what the old default returned


class _FakeInstrument:
    """Records the psf_grid call instead of running stpsf."""

    def __init__(self) -> None:
        self.options: dict = {}
        self.filter = None
        self.detector = None
        self.grid_kwargs: dict | None = None

    def psf_grid(self, **kwargs):
        self.grid_kwargs = kwargs

        class _Grid:
            meta: dict = {}

        return _Grid()


def test_build_jwst_psf_defaults_to_default_fov_pixels(monkeypatch):
    """No fov_arcsec means DEFAULT_FOV_PIXELS native pixels, not a fixed 5 arcsec."""
    inst = _FakeInstrument()
    monkeypatch.setattr(jwst_psf, "_stpsf_instrument", lambda name: inst)

    jwst_psf.build_jwst_psf(instrument="MIRI", filter="F770W")

    assert inst.grid_kwargs["fov_pixels"] == jwst_psf.DEFAULT_FOV_PIXELS
    assert "fov_arcsec" not in inst.grid_kwargs

    jwst_psf.build_jwst_psf(instrument="MIRI", filter="F770W", fov_arcsec=8.0)
    assert inst.grid_kwargs["fov_arcsec"] == 8.0
    assert "fov_pixels" not in inst.grid_kwargs
