"""Where a MINERVA script runs, and where its inputs are there.

Two sites, each with its own copy of the inputs:

* ``local``: the staged tree on this machine (``make_minerva_configs.DATA``,
  one directory per field and release) and the source configs
  ``examples/minerva/<field>_<band>.json``, whose paths point into it;
* ``ozstar``: the group's shared MINERVA inputs (``$OZSTAR_MINERVA`` = ``/fred/<project>/data/minerva``:
  ``<field>/mosaics/`` and ``<field>/catalogs/``, flat by file name, ``ozstar/README.md``) and the run's own configs
  (``$OZSTAR_BASE/$OZSTAR_RUN/config/<field>_<band>_ozstar.json``), whose paths
  point there. Inside a job, ``$OZSTAR_MINERVA`` and ``$CFGDIR`` say the same.

``detect`` picks ``ozstar`` when ``/fred`` exists or ``$OZSTAR_BASE`` is set.
Nothing is copied between the two: a script reads the inputs of the site it
runs on.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ozstar"))
import ozroot  # noqa: E402

SITES = ("local", "ozstar")


def detect() -> str:
    """``ozstar`` on the cluster (``/fred`` mounted, or ``$OZSTAR_BASE`` set), else ``local``."""
    return "ozstar" if os.environ.get("OZSTAR_BASE") or Path("/fred").is_dir() else "local"


def data_dir() -> Path:
    """The shared MINERVA inputs: ``$OZSTAR_MINERVA`` in a job, else ``/fred/<project>/data/minerva``."""
    return Path(ozroot.minerva_dir())


def config_dir() -> Path:
    """The OzStar run's config directory: ``$CFGDIR`` in a job, else ``$OZSTAR_BASE/$OZSTAR_RUN/config``."""
    return Path(os.environ.get("CFGDIR") or ozroot.config_dir())


def band_config(field: str, band: str, site: str) -> Path:
    """The run config of one band at ``site``."""
    if site == "ozstar":
        return config_dir() / f"{field}_{band}_ozstar.json"
    return HERE / f"{field}_{band}.json"


def local_root() -> Path:
    """The local staged tree, ``make_minerva_configs.DATA``."""
    sys.path.insert(0, str(HERE.parent))
    import make_minerva_configs

    return Path(make_minerva_configs.DATA)


def find_input(name: str, site: str) -> Path:
    """A staged input by file name: in the OzStar data directory, or anywhere in the local tree."""
    if site == "ozstar":
        path = Path(ozroot.input_path(name))
        if not path.is_file():
            raise SystemExit(f"{name} is not in {path.parent}: stage it (ozstar/README.md, submit.py stage)")
        return path
    hits = sorted(local_root().rglob(name))
    if not hits:
        raise SystemExit(f"{name} is not below {local_root()}")
    return hits[0]
