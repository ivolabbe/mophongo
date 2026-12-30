"""Stars fitted as point sources: a star that was taken off the detection image, and one that moved."""

import json

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

from mophongo import pipeline
from test_image_psf import _gauss, _mock

K, S_HI = 6, 0.1


def test_a_removed_and_a_moved_star_come_back_with_their_flux(tmp_path):
    path = _mock(tmp_path)
    cat = Table.read(tmp_path / "cat.fits")
    hi, seg = fits.getdata(tmp_path / "hi_sci.fits"), fits.getdata(tmp_path / "seg.fits")
    hdr_hi, hdr_lo = fits.getheader(tmp_path / "hi_sci.fits"), fits.getheader(tmp_path / "lo.fits")
    lo = fits.getdata(tmp_path / "lo.fits").astype(float)
    n = hi.shape[0]
    add = lambda x, y, f: f * _gauss(n, 1.2 / S_HI, x, y).reshape(n // K, K, n // K, K).sum(axis=(1, 3))  # noqa: E731

    # a star that was taken off: its light is in the low-resolution image only, 1.3" from source 1
    x_off, y_off, f_off = float(cat["x"][0]) + 13.3, float(cat["y"][0]) + 2.6, 800.0
    lo += add(x_off, y_off, f_off)
    # source 2 moved by 0.9" between the epochs: its low-resolution light is not where the detection image has it
    dx = 9.0
    lo += add(cat["x"][1] + dx, cat["y"][1], cat["truth"][1]) - add(cat["x"][1], cat["y"][1], cat["truth"][1])
    fits.writeto(tmp_path / "lo.fits", lo.astype(np.float32), hdr_lo, overwrite=True)

    cat["point_source"] = np.arange(len(cat)) == 1
    cat["x_point"], cat["y_point"] = cat["x"] + np.where(cat["point_source"], dx, 0.0), cat["y"]
    star = Table({"id": [100], "x": [x_off], "y": [y_off], "ra": [cat["ra"][0]], "dec": [cat["dec"][0]], "truth": [f_off],
                  "point_source": [True], "x_point": [x_off], "y_point": [y_off]})
    vstack([cat, star]).write(tmp_path / "cat.fits", overwrite=True)

    pipe = pipeline.Pipeline.from_config(str(path))
    pipe.run_all()
    t = pipe.table
    flux = {int(i): float(f) for i, f in zip(t["id"], t[[c for c in t.colnames if c.startswith("flux") and c.endswith("total")][0]])}
    truth = {int(i): float(f) for i, f in zip(cat["id"], cat["truth"])} | {100: f_off}
    ratio = {i: flux[i] / truth[i] for i in truth}
    assert all(abs(r - 1) < 0.02 for r in ratio.values()), ratio
