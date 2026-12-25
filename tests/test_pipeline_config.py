"""Tests for the config-driven Pipeline runs (Pipeline.from_config)."""

from __future__ import annotations

import json

import pytest

from mophongo.pipeline import Pipeline, RunConfig, STEPS

MINIMAL = {
    "name": "test_run",
    "out_dir": "out",
    "sci_hi": "hi.fits",
    "segmap": "seg.fits",
    "catalog": "cat.fits",
    "sci_lo": "lo.fits",
    "wht_lo": "wht.fits",
    "csv_hi": "hi_wcs.csv",
    "csv_lo": "lo_wcs.csv",
}


def _write_config(tmp_path, extra=None):
    data = dict(MINIMAL)
    data["out_dir"] = str(tmp_path / "out")
    if extra:
        data.update(extra)
    path = tmp_path / "run.json"
    path.write_text("# comment line\n" + json.dumps(data))
    return path


def test_config_roundtrip_with_comments(tmp_path):
    trial = {"center": [34.4, -5.26], "radius": 0.5}
    cfg = RunConfig.from_json(
        _write_config(tmp_path, {"psf": {"size": None}, "trial": trial})
    )
    assert cfg.name == "test_run"
    assert cfg.psf.size is None
    assert cfg.trial_geometry() == ((34.4, -5.26), 0.5, 60.0)
    out = tmp_path / "echo.json"
    cfg.to_json(out)
    assert RunConfig.from_json(out) == cfg


def test_retired_trial_keys_raise(tmp_path):
    """r_trial/trial_center were folded into `trial`; say so, don't ignore."""
    for extra in ({"r_trial": 0.5}, {"trial_center": [34.4, -5.26]}):
        with pytest.raises(ValueError, match="replaced by a single `trial`"):
            RunConfig.from_json(_write_config(tmp_path, extra))


def test_retired_psf_keys_raise(tmp_path):
    """The flat psf_* keys moved into `psf`, and expect_frames is gone."""
    for extra in ({"psf_dir": "PSF"}, {"psf_size": 4.0},
                  {"expect_frames": [297, 229]}):
        with pytest.raises(ValueError, match='"psf" block|expect_frames'):
            RunConfig.from_json(_write_config(tmp_path, extra))


def test_psf_block_parses_and_round_trips(tmp_path):
    """A `psf` object becomes a PsfConfig and survives to_json/from_json."""
    from mophongo.pipeline import PsfConfig

    psf = {"dir": "PSF", "pattern_hi": "A", "size": None, "workers": 4}
    cfg = RunConfig.from_json(_write_config(tmp_path, {"psf": psf}))
    assert isinstance(cfg.psf, PsfConfig)
    assert (cfg.psf.dir, cfg.psf.size, cfg.psf.workers) == ("PSF", None, 4)
    assert cfg.psf.date_mode == "all"  # defaults fill the rest
    out = tmp_path / "echo.json"
    cfg.to_json(out)
    assert RunConfig.from_json(out) == cfg
    with pytest.raises(ValueError, match="unknown psf config keys"):
        RunConfig.from_json(_write_config(tmp_path, {"psf": {"psf_dir": "PSF"}}))


def test_trial_geometry_validates():
    def cfg(trial):
        return RunConfig(**{**MINIMAL, "trial": trial})

    assert cfg(None).trial_geometry() is None
    # radius 0 means a full-field run whatever the centre says
    assert cfg({"center": [1, 2], "radius": 0}).trial_geometry() is None
    with pytest.raises(ValueError, match="center"):
        cfg({"radius": 1.0}).trial_geometry()
    with pytest.raises(ValueError, match="unknown trial keys"):
        cfg({"center": [1, 2], "radius": 1.0, "radius_arcmin": 2}).trial_geometry()
    assert cfg(
        {"center": [1, 2], "radius": 1.5, "margin": 30.0}
    ).trial_geometry() == ((1.0, 2.0), 1.5, 30.0)


def test_config_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown config keys.*psf_sise"):
        RunConfig.from_json(_write_config(tmp_path, {"psf_sise": 2.0}))


def test_blur_resolution_modes(tmp_path):
    pipe = Pipeline.from_config(_write_config(tmp_path, {"filter_lo": "f770w"}))
    from mophongo.mock_mosaic import DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC

    assert pipe._blur_fwhm() == DEFAULT_PSF_GAUSSIAN_FWHM_ARCSEC["f770w"]

    pipe.run_config.psf.blur_fwhm = 0.1
    assert pipe._blur_fwhm() == 0.1
    pipe.run_config.psf.blur_fwhm = None
    assert pipe._blur_fwhm() is None
    # unknown filter with "default" -> no broadening
    pipe.run_config.psf.blur_fwhm = "default"
    pipe.run_config.filter_lo = "f9999w"
    assert pipe._blur_fwhm() is None


@pytest.mark.parametrize("band, blur, warns", [
    ("f1130w", "default", True), ("f2550w", "default", True), ("f1130w", None, False),
    ("f1130w", 0.11, False), ("f770w", "default", False)])
def test_default_blur_of_a_band_without_an_entry_warns_once(tmp_path, caplog, band, blur, warns):
    """F103: a missing entry means an unbroadened PSF model; the log must say so."""
    pipe = Pipeline.from_config(_write_config(tmp_path, {"filter_lo": band}))
    pipe.run_config.psf.blur_fwhm = blur
    with caplog.at_level("WARNING", logger="mophongo.pipeline"):
        for _ in range(3):  # a run asks for it several times
            pipe._blur_fwhm()
    messages = [m for m in caplog.messages if "blur_fwhm" in m]
    assert len(messages) == int(warns), messages
    if warns:
        assert band.upper() in messages[0] and "NOT broadened" in messages[0]
        assert "Measure the broadening on stars" in messages[0]


def test_cache_paths_and_step_registry(tmp_path):
    pipe = Pipeline.from_config(_write_config(tmp_path))
    assert pipe.out_dir.exists()
    assert pipe.f_psf_hi.name == "test_run_psf_hi.geojson"
    assert pipe.f_kernel.parent == pipe.out_dir
    for step, method in STEPS.items():
        assert callable(getattr(pipe, method)), (step, method)


def test_run_all_calls_steps_in_order(tmp_path, monkeypatch):
    pipe = Pipeline.from_config(_write_config(tmp_path))
    calls: list[str] = []
    for name in ("build_psfs", "build_kernels", "run", "write_outputs"):
        monkeypatch.setattr(pipe, name, lambda name=name, **kw: calls.append(name))
    pipe.run_all()
    assert calls == ["build_psfs", "build_kernels", "run", "write_outputs"]


def test_size_kw_native_vs_arcsec(tmp_path):
    pipe = Pipeline.from_config(_write_config(tmp_path, {"psf": {"size": 4.0}}))
    assert pipe._size_kw() == {"size": 4.0}
    pipe.run_config.psf.size = None
    assert pipe._size_kw() == {"size": None, "ee_fraction": None}


def test_normal_construction_unaffected():
    """Plain Pipeline(...) construction keeps run_config=None and no deferred state."""
    import numpy as np

    img = np.zeros((8, 8))
    seg = np.zeros((8, 8), dtype=int)
    pipe = Pipeline([img, img], seg)
    assert pipe.run_config is None


def test_from_config_accepts_directory(tmp_path):
    """A directory holding exactly one config JSON resolves to that config,
    so a finished run reopens with from_config(out_dir)."""
    cfg_path = _write_config(tmp_path)
    run_dir = tmp_path / "finished"
    run_dir.mkdir()
    (run_dir / "test_run.json").write_text(cfg_path.read_text())

    pipe = Pipeline.from_config(run_dir)
    assert pipe.run_config.name == "test_run"

    # zero or several JSONs is ambiguous and must fail loudly
    with pytest.raises(FileNotFoundError, match="none"):
        Pipeline.from_config(tmp_path / "out")
    (run_dir / "second.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="second.json"):
        Pipeline.from_config(run_dir)


def test_save_config_writes_full_snapshot(tmp_path):
    from dataclasses import fields as dc_fields

    from mophongo.fit import FitConfig

    pipe = Pipeline.from_config(
        _write_config(tmp_path, {"fit": {"scene_minimum_anchors": 3}})
    )
    out = pipe.save_config()
    assert out == pipe.f_config == pipe.out_dir / "test_run.json"

    # every RunConfig field explicit in the snapshot
    clean = "\n".join(
        ln for ln in out.read_text().splitlines() if not ln.lstrip().startswith("#")
    )
    data = json.loads(clean)
    assert set(data) == {f.name for f in dc_fields(RunConfig)}

    # every *used* FitConfig setting explicit, overrides preserved, and
    # round-trippable; unused scheme settings (wren_*/classic_*) are omitted
    cfg2 = RunConfig.from_json(out)
    unused = {
        f.name
        for f in dc_fields(FitConfig)
        if f.name.startswith(("wren_", "classic_"))
    }
    assert unused  # guard: the pruning groups exist in FitConfig
    assert set(cfg2.fit) == {f.name for f in dc_fields(FitConfig)} - unused
    assert cfg2.fit["scene_minimum_anchors"] == 3
    FitConfig(**cfg2.fit)


def test_save_config_keeps_selected_scheme_settings(tmp_path):
    pipe = Pipeline.from_config(
        _write_config(tmp_path, {"fit": {"extend_mode": "wren"}})
    )
    fit = RunConfig.from_json(pipe.save_config()).fit
    assert fit["extend_mode"] == "wren"
    assert any(k.startswith("wren_") for k in fit)
    assert not any(k.startswith("classic_") for k in fit)

    pipe.run_config.fit = {"extend_mode": "classic"}
    fit = RunConfig.from_json(pipe.save_config()).fit
    assert any(k.startswith("classic_") for k in fit)
    assert not any(k.startswith("wren_") for k in fit)


def test_from_config_accepts_run_directory(tmp_path):
    pipe = Pipeline.from_config(_write_config(tmp_path))
    snap = pipe.save_config()

    # directory with a single json
    pipe2 = Pipeline.from_config(pipe.out_dir)
    assert pipe2.run_config.name == "test_run"

    # <dir>/<dirname>.json wins over other jsons
    d = tmp_path / "myrun"
    d.mkdir()
    (d / "myrun.json").write_text(snap.read_text())
    (d / "zz.json").write_text("not json")
    assert Pipeline.from_config(d).run_config.name == "test_run"

    # ambiguous directory raises
    (d / "myrun.json").rename(d / "aa.json")
    with pytest.raises(FileNotFoundError, match="aa.json"):
        Pipeline.from_config(d)


def test_load_outputs_resume(tmp_path):
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    pipe = Pipeline.from_config(_write_config(tmp_path))
    pipe.save_config()  # run() writes this snapshot; needed to resume from the dir
    Table({"id": [1, 2], "flux_1": [1.0, 2.0]}).write(pipe.f_fit_table)
    fits.writeto(pipe.f_residual, np.zeros((4, 4), dtype=np.float32))

    fresh = Pipeline.from_config(pipe.out_dir).load_outputs()
    assert len(fresh.table) == 2
    assert fresh.residuals[0].shape == (4, 4)
    assert "fitted" in repr(fresh)
    assert "results: table 2 rows" in fresh.info()


def test_residual_memmap_is_the_output_file(tmp_path):
    """The residual accumulator writes through to ``f_residual``.

    run() accumulates scene models straight into the output file's data
    section rather than into anonymous memory, so what write_outputs has left
    to do is flush. The file must be a valid FITS image with the detection
    band's header, and reading it back must give the accumulated pixels.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    hi = tmp_path / "hi.fits"
    w = WCS(naxis=2)
    w.wcs.crpix = [8.0, 6.0]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-1e-5, 1e-5]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    hdr = w.to_header()
    hdr["FILTER"] = "F770W"
    fits.writeto(hi, np.zeros((11, 13), dtype=np.float32), hdr)

    pipe = Pipeline.from_config(_write_config(tmp_path, {"sci_hi": str(hi)}))
    res = pipe._residual_memmap((11, 13))
    assert isinstance(res, np.memmap)
    assert res.shape == (11, 13)

    res[:] = 0.0
    res[3, 4] = 2.5
    res[10, 12] = -1.25
    res.flush()

    got, got_hdr = fits.getdata(pipe.f_residual, header=True)
    assert got.shape == (11, 13)
    assert got[3, 4] == 2.5 and got[10, 12] == -1.25
    assert got.sum() == 1.25
    # the detection band's WCS and provenance ride along
    assert got_hdr["FILTER"] == "F770W"
    assert WCS(got_hdr).wcs.crval[0] == 150.0


def test_residual_allocation_falls_back_without_a_config():
    """API-driven runs (no out_dir) keep the residual in memory."""
    import numpy as np

    from mophongo import pipeline as pl

    pipe = pl.Pipeline.__new__(pl.Pipeline)
    pipe.run_config = None
    img = np.zeros((5, 6), dtype=np.float32)
    res = pipe._allocate_residual(img, 1)
    assert not isinstance(res, np.memmap)
    assert res.shape == img.shape and res.dtype == img.dtype


def test_repair_patches_do_not_write_through_to_the_input(tmp_path):
    """Replaying a repair patch table leaves the input mosaics untouched.

    load_data applies the patches to fresh maps of sci_hi/segmap rather than
    holding the repaired mosaics, which is only safe because astropy maps a
    read-only HDU copy-on-write.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    from mophongo.pipeline import _apply_repair_patches, _read_image

    sci_path = tmp_path / "sci.fits"
    seg_path = tmp_path / "seg.fits"
    sci0 = np.arange(48, dtype=np.float32).reshape(6, 8)
    seg0 = np.zeros((6, 8), dtype=np.int32)
    fits.writeto(sci_path, sci0)
    fits.writeto(seg_path, seg0)

    patches = Table({
        "y": np.array([1, 4], np.int32), "x": np.array([2, 7], np.int32),
        "sci": np.array([-9.0, 3.5], np.float32),
        "wht": np.array([0.0, 0.0], np.float32),
        "seg": np.array([7, 7], np.int64),
    })
    sci = _read_image(sci_path)
    seg = _read_image(seg_path)
    _apply_repair_patches(patches, sci, seg)

    assert sci[1, 2] == -9.0 and sci[4, 7] == 3.5
    assert seg[1, 2] == 7 and seg[4, 7] == 7
    # everything else is the original
    untouched = np.ones((6, 8), bool)
    untouched[[1, 4], [2, 7]] = False
    assert np.array_equal(np.asarray(sci)[untouched], sci0[untouched])

    del sci, seg
    assert np.array_equal(fits.getdata(sci_path), sci0)
    assert np.array_equal(fits.getdata(seg_path), seg0)


def test_trial_pixel_box_and_partial_read(tmp_path):
    """Only the trial box is read, into a full-shape array.

    The point of the box is that a trial run costs the patch, not the mosaic,
    while every pixel coordinate keeps its full-frame meaning.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    from mophongo.pipeline import _read_image, _trial_pixel_box

    ny, nx = 600, 800
    w = WCS(naxis=2)
    w.wcs.crpix = [nx / 2, ny / 2]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-1 / 3600.0, 1 / 3600.0]  # 1 arcsec / pixel
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    data = np.arange(ny * nx, dtype=np.float32).reshape(ny, nx)
    path = tmp_path / "img.fits"
    fits.PrimaryHDU(data, header=w.to_header()).writeto(path)

    # 1 arcmin radius + 60 arcsec margin at 1 arcsec/pix -> 120 px half-width
    box = _trial_pixel_box(w, (ny, nx), (150.0, 2.0), 1.0, 60.0)
    y0, y1, x0, x1 = box
    # 2 * 120 px of half-width, +/- a pixel of rounding at the box edges
    assert abs((y1 - y0) - 241) <= 1 and abs((x1 - x0) - 241) <= 1
    assert y0 < ny / 2 < y1 and x0 < nx / 2 < x1

    full = _read_image(path)
    part = _read_image(path, box)

    assert part.shape == full.shape          # full-frame coordinates preserved
    assert np.array_equal(part[y0:y1, x0:x1], full[y0:y1, x0:x1])
    outside = np.ones((ny, nx), dtype=bool)
    outside[y0:y1, x0:x1] = False
    assert not part[outside].any()           # nothing outside the box was read

    # a box clipped by the image edge still works
    edge = _trial_pixel_box(w, (ny, nx), (150.0, 2.0), 30.0, 0.0)
    assert edge == (0, ny, 0, nx)


def test_repair_cache_degrades_on_an_unreadable_file(tmp_path):
    """A truncated or half-written cache re-runs the repair, it does not crash.

    Every band of a field shares one cache path by default, and a campaign
    submits its bands together, so one job can read the file while another is
    still writing it. The cache is recomputable; a lost fit is not.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    pipe = Pipeline.from_config(_write_config(tmp_path))
    sci = np.zeros((4, 4), np.float32)
    seg = np.zeros((4, 4), np.int32)
    cat = Table({"id": [1]})
    prov = {"sci_hi": "x"}

    missing = tmp_path / "absent.fits"
    assert pipe._load_repair_cache(missing, prov, sci, sci, seg, cat) is None

    # a valid FITS file that is not a repair cache: no PATCHES/FLAGS tables
    wrong = tmp_path / "wrong.fits"
    fits.writeto(wrong, np.zeros((2, 2), np.float32))
    assert pipe._load_repair_cache(wrong, prov, sci, sci, seg, cat) is None

    # a truncated file: not parseable as FITS at all
    torn = tmp_path / "torn.fits"
    torn.write_bytes(b"SIMPLE  =                    T" + b"\0" * 200)
    assert pipe._load_repair_cache(torn, prov, sci, sci, seg, cat) is None

    # an empty file, the most likely shape of a write caught mid-flight
    empty = tmp_path / "empty.fits"
    empty.write_bytes(b"")
    assert pipe._load_repair_cache(empty, prov, sci, sci, seg, cat) is None


def test_repair_cache_stores_only_the_flagged_rows(tmp_path):
    """FLAGS carries the flagged ids, not every id in the catalog.

    A field flags a few hundred segments out of a few hundred thousand
    sources, so storing every id made the table almost entirely zeros and
    put a per-row python loop on the reload path of every band.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    pipe = Pipeline.from_config(_write_config(tmp_path))
    n = 500
    sci0 = np.zeros((4, 4), np.float32)
    wht0 = np.ones((4, 4), np.float32)
    seg0 = np.zeros((4, 4), np.int32)

    cat = Table({"id": np.arange(1, n + 1, dtype=np.int64)})
    cat["FLAG_SATURATED_TMPL"] = np.zeros(n, np.int32)
    cat["FLAG_SATURATED_TMPL"][[3, 17, 400]] = [1, 2, 1]

    rep = {
        "sci": sci0.copy(), "wht": wht0.copy(),
        "segmap": seg0.copy(), "catalog": cat,
    }
    rep["sci"][1, 2] = 5.0                     # one repaired pixel
    rep["segmap"][1, 2] = 7

    path = tmp_path / "repair_cache.fits"
    prov = {"sci_hi": "x"}
    pipe._save_repair_cache(path, prov, sci0, wht0, seg0, rep, cat)

    with fits.open(path) as hdul:
        assert len(hdul["FLAGS"].data) == 3     # the flagged ids, not n
        assert len(hdul["PATCHES"].data) == 1

    # a fresh catalog with no flag column at all, as a new band builds it
    fresh = Table({"id": np.arange(1, n + 1, dtype=np.int64)})
    sci, seg = sci0.copy(), seg0.copy()
    out = pipe._load_repair_cache(path, prov, sci, wht0, seg, fresh)
    assert out is not None
    assert np.array_equal(
        np.asarray(out[2]["FLAG_SATURATED_TMPL"]),
        np.asarray(cat["FLAG_SATURATED_TMPL"]),
    )
    assert out[0][1, 2] == 5.0 and out[3][1, 2] == 7
    assert out[1][1, 2] == wht0[1, 2]

    # a cache listing an id this catalog does not have is skipped, not fatal
    short = Table({"id": np.arange(1, 20, dtype=np.int64)})
    out = pipe._load_repair_cache(path, prov, sci0.copy(), wht0,
                                  seg0.copy(), short)
    assert out is not None
    flags = np.asarray(out[2]["FLAG_SATURATED_TMPL"])
    assert flags[3] == 1 and flags[17] == 2     # id 401 dropped silently
    assert flags.sum() == 3


def test_prep_and_repair_steps_are_registered_and_stop_before_the_fit(tmp_path):
    """``prep`` is psfs + repair; ``repair`` is the second half alone.

    A campaign runs one of these per field before the bands, so what every
    band shares -- the detection-band ePSF grids and the saturation repair --
    is built once instead of concurrently in each. Neither may reach the fit.
    """
    from mophongo.pipeline import STEPS

    assert STEPS["prep"] == "prep"
    assert STEPS["repair"] == "build_repair_cache"

    calls = []
    pipe = Pipeline.from_config(_write_config(tmp_path, {"repair_saturated": True}))
    pipe.save_config()
    for name in ("build_psfs", "load_data", "run", "write_outputs", "build_kernels"):
        setattr(pipe, name, lambda *a, _n=name, **k: (calls.append((_n, k)), pipe)[1])

    pipe.prep()
    assert [c[0] for c in calls] == ["build_psfs", "load_data"]
    # kernels are per-band, not shared: prep must not build them
    assert calls[1][1] == {"kernels": False}

    calls.clear()
    pipe.build_repair_cache()
    assert [c[0] for c in calls] == ["load_data"]


def test_repair_step_is_a_noop_without_saturation_repair(tmp_path):
    """Nothing to cache when the run does not repair; do not read the mosaic."""
    calls = []
    pipe = Pipeline.from_config(_write_config(tmp_path, {"repair_saturated": False}))
    pipe.load_data = lambda *a, **k: calls.append("load_data")

    pipe.build_repair_cache()
    assert calls == []


def _stdpsf(path, mjd=None):
    """A minimal STDPSF-shaped grid file."""
    import numpy as np

    from mophongo.jwst_psf import write_stdpsf

    write_stdpsf(path, np.zeros((4, 5, 5), dtype=np.float32),
                 xgrid=np.array([10, 30]), ygrid=np.array([10, 30]),
                 detector="NRCA1", filt="F444W", overwrite=True)


def _pipe_with(tmp_path, psf_dir, csv, **psf_extra):
    return Pipeline.from_config(_write_config(tmp_path, {
        "psf": {"dir": str(psf_dir), "date_mode": "all", **psf_extra},
        "csv_hi": str(csv)}))


def _csv(path, mjds):
    path.write_text("file,mjd-avg\n"
                    + "".join(f"exp{i}.fits,{m}\n" for i, m in enumerate(mjds)))
    return path


PATTERN = r"UDS_NRC.._F444W_MJD\d+_GRID25_OS4"


def test_missing_psf_dates_is_the_set_difference(tmp_path):
    """Completeness is dates required minus dates on disk, nothing else.

    A grid is its detector, filter, epoch and field of view; none of those
    depend on the rest of the exposure list, so adding a frame must cost the
    one epoch it introduces rather than invalidating the grids already there.
    """
    psf_dir = tmp_path / "PSF"
    psf_dir.mkdir()
    csv = _csv(tmp_path / "uds_wcs.csv", [60000.0, 60001.0, 60002.0])
    for mjd in (60000, 60002):
        _stdpsf(psf_dir / f"UDS_NRCA5_F444W_MJD{mjd}_FOV6_GRID25_OS4.fits")

    pipe = _pipe_with(tmp_path, psf_dir, csv)
    assert pipe._missing_psf_dates(PATTERN, str(csv)) == [60001.0]

    # the FOV token in the filenames is not compared: a drizzled stamp may be
    # smaller than the grid it comes from, and _check_psf_size_fits_grids is
    # what speaks up when it is not
    _stdpsf(psf_dir / "UDS_NRCA5_F444W_MJD60001_FOV11_GRID25_OS4.fits")
    assert pipe._missing_psf_dates(PATTERN, str(csv)) == []

    # a new frame asks for one more epoch, not for all of them again
    _csv(csv, [60000.0, 60001.0, 60002.0, 60003.0])
    assert pipe._missing_psf_dates(PATTERN, str(csv)) == [60003.0]

    assert _pipe_with(tmp_path, psf_dir, csv,
                      provenance="off")._missing_psf_dates(PATTERN, str(csv)) == []


def test_a_single_epoch_set_is_seen_as_incomplete(tmp_path):
    """The case a match count cannot see: one grid for a multi-year band.

    A set built under the old ``date_mode="modal"`` default holds one epoch,
    matches the pattern, loads, and looks entirely healthy.
    """
    psf_dir = tmp_path / "PSF"
    psf_dir.mkdir()
    csv = _csv(tmp_path / "uds_wcs.csv", [59790.0, 60154.0, 60509.0])
    _stdpsf(psf_dir / "UDS_NRCA5_F444W_MJD60154_FOV6_GRID25_OS4.fits")

    pipe = _pipe_with(tmp_path, psf_dir, csv)
    assert pipe._missing_psf_dates(PATTERN, str(csv)) == [59790.0, 60509.0]


def test_load_epsf_builds_only_the_missing_epochs(tmp_path, monkeypatch):
    """One factory call per missing date, and none for the epochs on disk."""
    psf_dir = tmp_path / "PSF"
    psf_dir.mkdir()
    csv = _csv(tmp_path / "uds_wcs.csv", [60000.0, 60001.0, 60002.0])
    _stdpsf(psf_dir / "UDS_NRCA5_F444W_MJD60000_FOV6_GRID25_OS4.fits")

    built: list[float] = []

    class _Factory:
        def __init__(self, **kw):
            built.append(kw["date_mode"])
            assert kw.get("overwrite", False) is False

        def from_csv(self, *a, **kw):
            return []

    class _Dpsf:
        class epsf_obj:
            epsf = {"one": object()}
            epsf_meta = {"one": {"fov": 6.35}}

            @staticmethod
            def load_jwst_stdpsf(**kw):
                return None

    import mophongo.psf_factory as pf
    monkeypatch.setattr(pf, "PSFFactory", _Factory)

    pipe = _pipe_with(tmp_path, psf_dir, csv)
    pipe._load_epsf(_Dpsf(), PATTERN, str(csv), "hi")
    assert built == [60001.0, 60002.0]


def test_missing_epochs_without_autobuild_warn_or_raise(tmp_path, caplog):
    """With nothing able to build them, say which epochs are absent."""
    import logging

    import pytest

    psf_dir = tmp_path / "PSF"
    psf_dir.mkdir()
    csv = _csv(tmp_path / "uds_wcs.csv", [60000.0, 60001.0])
    _stdpsf(psf_dir / "UDS_NRCA5_F444W_MJD60000_FOV6_GRID25_OS4.fits")

    class _Dpsf:
        class epsf_obj:
            epsf = {"one": object()}
            epsf_meta = {"one": {"fov": 6.35}}

            @staticmethod
            def load_jwst_stdpsf(**kw):
                return None

    warned = _pipe_with(tmp_path, psf_dir, csv, autobuild=False)
    with caplog.at_level(logging.WARNING):
        warned._load_epsf(_Dpsf(), PATTERN, str(csv), "hi")
    assert "MJD60001" in caplog.text

    strict = _pipe_with(tmp_path, psf_dir, csv,
                        autobuild=False, provenance="error")
    with pytest.raises(FileNotFoundError, match="MJD60001"):
        strict._load_epsf(_Dpsf(), PATTERN, str(csv), "hi")


def _band_map(keys, boxes, psfs):
    """Region map over explicit sky boxes, one PSF plane per ``psf_key``."""
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import box

    from mophongo.psf_map import PSFRegionMap

    gdf = gpd.GeoDataFrame(
        {"psf_key": list(keys)},
        geometry=[box(*b) for b in boxes],
        crs="EPSG:4326",
    )
    return PSFRegionMap(gdf, psfs=np.asarray(psfs, dtype=float))


def _gauss(sigma):
    import numpy as np

    y, x = np.mgrid[-6:7, -6:7]
    g = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return g / g.sum()


def test_build_kernels_indexes_the_band_maps_instead_of_redrizzling(tmp_path):
    """Every kernel is matched between its own regions' cached stamps.

    The overlay region carries the parent keys, and the map defines the PSF as
    constant inside a region, so the pair is a gather from ``prm_hi.psfs`` /
    ``prm_lo.psfs``.  The stub DrizzlePSFs here have no ``get_psf_radec``: a
    build that re-drizzled would raise instead of quietly costing 2 x N_overlay
    stamps.
    """
    import types

    import numpy as np

    import mophongo.utils as utils

    pipe = Pipeline.from_config(_write_config(tmp_path, {"psf": {"size": 4.0}}))
    pipe.dpsf_hi = types.SimpleNamespace(driz_pscale=0.04)
    pipe.dpsf_lo = types.SimpleNamespace(driz_pscale=0.04)
    pipe._ensure_dpsfs = lambda **kw: None

    # hi: left/right halves.  lo: bottom/top halves.  Overlay: four quadrants.
    pipe.prm_hi = _band_map(
        [0, 1],
        [(0, 0, 1, 2), (1, 0, 2, 2)],
        [_gauss(1.0), _gauss(1.4)],
    )
    pipe.prm_lo = _band_map(
        [0, 1],
        [(0, 0, 2, 1), (0, 1, 2, 2)],
        [_gauss(2.0), _gauss(2.6)],
    )

    seen: list[tuple[np.ndarray, np.ndarray]] = []
    real_matching_kernel = utils.matching_kernel

    def _record(psf_hi, psf_lo, **kw):
        seen.append((psf_hi, psf_lo))
        return real_matching_kernel(psf_hi, psf_lo, **kw)

    utils.matching_kernel = _record
    try:
        pipe.build_kernels(method="window")
    finally:
        utils.matching_kernel = real_matching_kernel

    prm_kern = pipe.prm_kern
    assert len(prm_kern.regions) == 4
    assert prm_kern.psfs.shape[0] == 4
    assert len(seen) == 4

    # each call saw the pair its overlay row names, up to the unit-sum copy
    for (s_hi, s_lo), (k1, k2) in zip(
        seen,
        zip(prm_kern.regions["psf_key_1"], prm_kern.regions["psf_key_2"]),
    ):
        np.testing.assert_allclose(
            s_hi, pipe.prm_hi.psfs[int(k1)] / pipe.prm_hi.psfs[int(k1)].sum(),
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            s_lo, pipe.prm_lo.psfs[int(k2)] / pipe.prm_lo.psfs[int(k2)].sum(),
            rtol=1e-6,
        )


def test_cached_kernel_map_from_the_old_drizzled_path_is_rebuilt(tmp_path, caplog):
    """A kernel map without the psf-source stamp predates the gather."""
    import logging

    from mophongo.pipeline import _provenance, _stamp_provenance
    from mophongo.psf_map import PSFRegionMap

    pipe = Pipeline.from_config(_write_config(tmp_path))
    stale = _band_map([0], [(0, 0, 1, 1)], [_gauss(1.0)])
    _stamp_provenance(stale, kernel_method="window", kernel_reg=float("nan"))
    stale.to_file(pipe.f_kernel)

    cached = PSFRegionMap.from_geojson(str(pipe.f_kernel))
    assert _provenance(cached, "kernel_psf_source") is None

    # no mosaics behind this config, so the rebuild cannot get past the
    # DrizzlePSF pair; that it tries at all is the point.
    pipe._ensure_dpsfs = lambda **kw: None
    with caplog.at_level(logging.WARNING):
        with pytest.raises(AttributeError):
            pipe.build_kernels(method="window")
    assert "being rebuilt" in caplog.text


# ---------------------------------------------------------------------------
# wht_lo_kind: inverse variance or rms noise map
# ---------------------------------------------------------------------------
def test_wht_lo_kind_default_and_validation(tmp_path):
    """Default is an inverse variance; "rms" is accepted; anything else raises."""
    assert RunConfig.from_json(_write_config(tmp_path)).wht_lo_kind == "ivar"
    cfg = RunConfig.from_json(_write_config(tmp_path, {"wht_lo_kind": "rms"}))
    assert cfg.wht_lo_kind == "rms"
    out = tmp_path / "echo.json"
    cfg.to_json(out)
    assert RunConfig.from_json(out).wht_lo_kind == "rms"
    with pytest.raises(ValueError, match="wht_lo_kind"):
        RunConfig.from_json(_write_config(tmp_path, {"wht_lo_kind": "err"}))


def test_ivar_from_rms_values():
    """1/rms**2 where rms is finite and positive, 0 (no coverage) elsewhere, float32."""
    import numpy as np

    from mophongo.pipeline import ivar_from_rms

    rms = np.array([[0.5, 2.0, 0.0], [np.nan, -1.0, np.inf]])
    ivar = ivar_from_rms(rms)
    assert ivar.dtype == np.float32
    np.testing.assert_allclose(ivar, [[4.0, 0.25, 0.0], [0.0, 0.0, 0.0]])


def test_read_weight_rms_matches_ivar_file(tmp_path):
    """Reading an rms map with kind="rms" gives the inverse variance read from its 1/rms**2 file,
    in the full frame and inside a trial box (zero outside the box)."""
    import numpy as np
    from astropy.io import fits

    from mophongo.pipeline import _read_weight

    rng = np.random.default_rng(3)
    rms = rng.uniform(0.5, 3.0, (40, 50)).astype(np.float32)
    rms[:5] = 0.0                      # uncovered strip, as in a mosaic
    rms[10, 10] = np.nan
    ivar = np.where(np.isfinite(rms) & (rms > 0), 1.0 / np.where(rms > 0, rms, 1.0) ** 2, 0.0)
    fits.writeto(tmp_path / "rms.fits", rms)
    fits.writeto(tmp_path / "ivar.fits", np.nan_to_num(ivar).astype(np.float32))
    for box in (None, (8, 30, 12, 44)):
        got = _read_weight(tmp_path / "rms.fits", box, "rms")
        want = _read_weight(tmp_path / "ivar.fits", box, "ivar")
        np.testing.assert_allclose(got, want, rtol=1e-6)
    assert _read_weight(tmp_path / "rms.fits", (8, 30, 12, 44), "rms")[0, 0] == 0.0
    with pytest.raises(ValueError, match="weight kind"):
        _read_weight(tmp_path / "rms.fits", None, "wht")


def test_lo_res_psfs_are_drizzled_onto_the_detection_grid(tmp_path, monkeypatch):
    """The lo-res DrizzlePSF puts its stamps on sci_hi's grid and keeps sci_lo's footprint.

    On sci_lo's own grid the kernel step resized the stamps k-fold, which changed their
    shape: fluxes 1.013 of the truth in F560W on a MIRI-on-F444W mock with centered even
    stamps; 1.000 with the stamps on sci_hi's grid.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from shapely.geometry import Polygon

    from mophongo.psf import DrizzlePSF

    def wcs(n: int, pscale: float) -> WCS:
        w = WCS(naxis=2)
        w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
        w.wcs.crval = [34.5, -5.2]
        w.wcs.cdelt = [-pscale / 3600, pscale / 3600]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.pixel_shape = (n, n)
        return w

    w_hi, w_lo = wcs(128, 0.04), wcs(64, 0.08)
    fits.writeto(tmp_path / "hi.fits", np.zeros((128, 128), np.float32), w_hi.to_header())
    fits.writeto(tmp_path / "lo.fits", np.zeros((64, 64), np.float32), w_lo.to_header())
    key = ("frame.fits", 1)
    info = ([key], {key: w_lo}, {key: Polygon(w_lo.calc_footprint())}, {key: fits.Header()})
    monkeypatch.setattr(DrizzlePSF, "read_wcs_csv", staticmethod(lambda *a, **k: info))

    pipe = Pipeline.from_config(_write_config(
        tmp_path, {"sci_hi": str(tmp_path / "hi.fits"), "sci_lo": str(tmp_path / "lo.fits")}))
    pipe._ensure_dpsfs()
    assert pipe.dpsf_hi.driz_pscale == pytest.approx(0.04)
    assert pipe.dpsf_lo.driz_pscale == pytest.approx(0.04)
    assert pipe.dpsf_lo.driz_footprint.equals(Polygon(w_lo.calc_footprint()))
