"""Review finding F069: the repair cache must be keyed on the segmap, the catalog and the code.

The cache stores segmap labels and FLAG_SATURATED_* values keyed by catalog id.
These tests drive the real ``Pipeline._repair_provenance``,
``_save_repair_cache`` and ``_load_repair_cache`` on one detection mosaic with
two catalog versions: in v1 the saturated star is id 7 and a galaxy id 3; in v2
(a re-detection of the same mosaic) the numbers are swapped.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

import mophongo.pipeline as pipeline
from mophongo.pipeline import Pipeline

N = 32
CORE = (slice(14, 18), slice(14, 18))


def _inputs(tmp_path: Path) -> dict[str, Path]:
    """One mosaic, and segmap + catalog in two versions that swap ids 3 and 7."""
    sci = np.zeros((N, N), np.float32)
    wht = np.ones((N, N), np.float32)
    wht[CORE] = 0.0  # saturated core
    paths = {"sci": tmp_path / "sci.fits", "wht": tmp_path / "wht.fits"}
    fits.writeto(paths["sci"], sci)
    fits.writeto(paths["wht"], wht)
    for version, (star, galaxy) in {"v1": (7, 3), "v2": (3, 7)}.items():
        seg = np.zeros((N, N), np.int32)
        seg[10:22, 10:22] = star
        seg[CORE] = 0
        seg[2:5, 2:5] = galaxy
        paths[f"seg_{version}"] = tmp_path / f"seg_{version}.fits"
        paths[f"cat_{version}"] = tmp_path / f"cat_{version}.fits"
        fits.writeto(paths[f"seg_{version}"], seg)
        Table({"id": np.array([3, 7], np.int64)}).write(paths[f"cat_{version}"])
    return paths


def _pipe(tmp_path: Path, paths: dict[str, Path], version: str) -> Pipeline:
    cfg = {
        "name": version, "out_dir": str(tmp_path / "run" / version),
        "sci_hi": str(paths["sci"]), "wht_hi": str(paths["wht"]),
        "segmap": str(paths[f"seg_{version}"]), "catalog": str(paths[f"cat_{version}"]),
        "sci_lo": "lo.fits", "wht_lo": "wht_lo.fits", "csv_hi": "hi.csv", "csv_lo": "lo.csv",
        "repair_saturated": True, "repair_kwargs": {"min_buffer_snr": 200},
    }
    path = tmp_path / f"{version}.json"
    path.write_text(json.dumps(cfg))
    return Pipeline.from_config(path)


def _save_v1_cache(pipe: Pipeline, path: Path, prov: dict[str, str]) -> None:
    """A repair under v1: core filled and labelled 7 (the star), the star flagged."""
    sci = fits.getdata(pipe.run_config.sci_hi)
    wht = fits.getdata(pipe.run_config.wht_hi)
    seg = fits.getdata(pipe.run_config.segmap)
    cat = Table.read(pipe.run_config.catalog)
    rep_sci, rep_wht, rep_seg = sci.copy(), wht.copy(), seg.copy()
    rep_sci[CORE], rep_wht[CORE], rep_seg[CORE] = 100.0, 1e-3, 7
    rep_cat = cat.copy()
    rep_cat["FLAG_SATURATED_TMPL"] = np.array([0, 7])
    pipe._save_repair_cache(path, prov, sci, wht, seg,
                            {"sci": rep_sci, "wht": rep_wht, "segmap": rep_seg,
                             "catalog": rep_cat}, cat)


def _load(pipe: Pipeline, path: Path, prov: dict[str, str]):
    sci = fits.getdata(pipe.run_config.sci_hi).copy()
    wht = fits.getdata(pipe.run_config.wht_hi)
    seg = fits.getdata(pipe.run_config.segmap).copy()
    return pipe._load_repair_cache(path, prov, sci, wht, seg,
                                   Table.read(pipe.run_config.catalog))


def test_cache_of_another_segmap_and_catalog_is_refused(tmp_path):
    """v2 must not replay v1's labels and flags onto its own ids."""
    paths = _inputs(tmp_path)
    v1, v2 = _pipe(tmp_path, paths, "v1"), _pipe(tmp_path, paths, "v2")
    cache = tmp_path / "run" / "repair_cache.fits"
    _save_v1_cache(v1, cache, v1._repair_provenance(""))

    out = _load(v2, cache, v2._repair_provenance(""))
    if out is not None:
        cat, seg = out[2], out[3]
        flags = dict(zip(cat["id"].tolist(), cat["FLAG_SATURATED_TMPL"].tolist()))
        raise AssertionError(
            f"v2 accepted the v1 cache: flags {flags} (the star is id 3), "
            f"core labels {sorted(set(seg[CORE].ravel().tolist()))}"
        )


def test_cache_is_refused_after_the_catalog_is_rewritten_in_place(tmp_path):
    """Restaging a catalog under the same path counts as another catalog."""
    paths = _inputs(tmp_path)
    v1 = _pipe(tmp_path, paths, "v1")
    cache = tmp_path / "run" / "repair_cache.fits"
    _save_v1_cache(v1, cache, v1._repair_provenance(""))

    Table({"id": np.array([3, 7], np.int64)}).write(paths["cat_v1"], overwrite=True)
    st = paths["cat_v1"].stat()
    os.utime(paths["cat_v1"], (st.st_atime, st.st_mtime + 10))
    accepted = _load(v1, cache, v1._repair_provenance("")) is not None
    assert not accepted, "cache accepted after the catalog was rewritten in place"


def test_cache_of_older_repair_code_is_refused(tmp_path, monkeypatch):
    """A cache written before a repair-code change, or before the key had a version."""
    paths = _inputs(tmp_path)
    v1 = _pipe(tmp_path, paths, "v1")
    cache = tmp_path / "run" / "repair_cache.fits"
    prov = v1._repair_provenance("")

    legacy = {k: v for k, v in prov.items()
              if k not in ("segmap", "catalog", "version", "segmap_mtime", "catalog_mtime")}
    _save_v1_cache(v1, cache, legacy)
    assert _load(v1, cache, prov) is None, "cache without segmap/catalog/version accepted"

    monkeypatch.setattr(pipeline, "REPAIR_CACHE_VERSION", "1")
    _save_v1_cache(v1, cache, v1._repair_provenance(""))
    monkeypatch.undo()
    assert _load(v1, cache, v1._repair_provenance("")) is None, "version-1 cache accepted"


def test_cache_is_reused_when_nothing_changed(tmp_path):
    """Guard: the same inputs reload the cache and apply its labels and flags."""
    paths = _inputs(tmp_path)
    v1 = _pipe(tmp_path, paths, "v1")
    cache = tmp_path / "run" / "repair_cache.fits"
    _save_v1_cache(v1, cache, v1._repair_provenance(""))

    again = _pipe(tmp_path, paths, "v1")
    out = _load(again, cache, again._repair_provenance(""))
    assert out is not None
    cat, seg = out[2], out[3]
    assert dict(zip(cat["id"].tolist(), cat["FLAG_SATURATED_TMPL"].tolist())) == {3: 0, 7: 7}
    assert set(seg[CORE].ravel().tolist()) == {7}
