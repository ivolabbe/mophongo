"""Regression tests for the documentation findings of the 2026-12-06
pre-release review: the published pages must describe the configs and files
the code accepts and writes today.

The tests read the Markdown sources under docs/ and compare them with the
config dataclasses; they need no data files and no network.
"""

from __future__ import annotations

import ast
import re
from dataclasses import MISSING, fields
from pathlib import Path

import numpy as np
import pytest

from mophongo.fit import FitConfig, PhotConfig
from mophongo.pipeline import PsfConfig, RunConfig

DOCS = Path(__file__).resolve().parents[1] / "docs"
# pages in the toctree of docs/index.md
PUBLISHED = (
    "overview", "quickstart", "pipeline", "repair", "outputs", "diagnostics",
    "psf", "psf_maps", "templates", "fitting", "catalog", "preprocessing",
    "simulation", "precision",
)
# `- `key` (*type*, default `value`) — text` or `...): text`
_BULLET = re.compile(r"^- ((?:`[a-z_0-9]+`(?:, )?)+) \(\*[^*]*\*(?:, default `(.*?)`)?\)")


def _default(cls: type, name: str) -> object:
    f = {f.name: f for f in fields(cls)}[name]
    if f.default is not MISSING:
        return f.default
    if f.default_factory is not MISSING:
        return f.default_factory()
    return MISSING


def _literal(text: str) -> object:
    """A documented default as a Python value (strings read raw, as regexes are)."""
    if text == "np.nan":
        return np.nan
    if text.startswith('"'):
        return ast.literal_eval("r" + text)
    return ast.literal_eval(text)


def _equal(documented: object, code: object) -> bool:
    if isinstance(code, float) and np.isnan(code):
        return isinstance(documented, float) and np.isnan(documented)
    if isinstance(code, PsfConfig):  # the psf block defaults to its own defaults
        return documented == {}
    return documented == code


def _section(lines: list[str], start: str, stop: str) -> list[str]:
    """Lines from ``start`` to ``stop``, each bullet joined with its continuation lines."""
    i0 = next(i for i, line in enumerate(lines) if line.startswith(start))
    i1 = next(i for i in range(i0 + 1, len(lines)) if lines[i].startswith(stop))
    out: list[str] = []
    for line in lines[i0:i1]:
        if line.startswith("  ") and out and out[-1].startswith("- "):
            out[-1] += " " + line.strip()
        else:
            out.append(line)
    return out






def _quickstart_configs() -> list[str]:
    """The run configs shown in docs/quickstart.md (code blocks holding a "name" key)."""
    text = (DOCS / "quickstart.md").read_text()
    blocks = re.findall(r"^```[a-z]*\n(.*?)^```", text, flags=re.S | re.M)
    return [b for b in blocks if b.lstrip().startswith("{") and '"name"' in b]




@pytest.mark.parametrize("stale", ["_stamps.fits", "_scene_map.png", "_scene_blobs.png"])
def test_published_docs_name_the_files_the_pipeline_writes(stale):
    """F128: the stamps file is <name>_stamps.h5 and the scene partition is
    <name>_scenes.png; no published page names the old files."""
    hits = [
        f"{page}.md:{i}"
        for page in PUBLISHED
        for i, line in enumerate((DOCS / f"{page}.md").read_text().splitlines(), 1)
        if stale in line
    ]
    assert not hits, hits
