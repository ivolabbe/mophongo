#!/usr/bin/env python
"""Where an OzStar campaign lives, and how to reach the cluster.

The tree separates what is stable from what is per-run, mirroring the CANFAR
layout::

    /fred/<project>/<user>/mophongo/     $OZSTAR_BASE
    ├── bin/                  job scripts, shared by every run
    │   └── venv-vos/         CADC transfer tools (OS python, datamover nodes)
    ├── PSF/                  (old) ePSF grids; now one group directory, /fred/<project>/data/psf ($OZSTAR_PSF)
    ├── data/                 (old) inputs staged from CANFAR arc; they now live in the group's
    │                         shared /fred/<project>/data/minerva/<field>/{catalogs,mosaics}/<version>/ ($OZSTAR_MINERVA)
    └── run2/                 one catalog version   $OZSTAR_RUN
        ├── config/           the rewritten configs
        │   ├── mophongo/     this run's clone; git here is the version
        │   └── venv/         this run's environment (module python)
        ├── logs/             SLURM logs of jobs with no single output dir
        └── <field>/          uds, cosmos, egs
            ├── <field>_repair_cache.fits
            └── <field>_<band>/   the fit's out_dir, and its own SLURM log

What a run cannot change sits *above* the run directory: the mosaics, the
grids, the job scripts and the vos venv. A release is re-fitted many times
against the same 64 GB of inputs and the same ~500 grids, and putting any of it
inside a run would mean re-staging and rebuilding for every version. It also
keeps deleting a run from destroying anything beyond that run.

The clone and the science venv go the other way, into ``run<N>/config/``: a run
pins one mophongo version, and a shared clone meant a ``sync`` for one run
silently changed the code under every other run in the tree.

The per-field level matters too. ``RunConfig.repair_cache_path`` defaults to
``".."`` relative to ``out_dir``, so with ``<field>/<field>_<band>/`` a field's
bands share one saturation-repair cache and nothing else does.

Environment overrides, all optional except ``OZSTAR_USER``::

    OZSTAR_USER      cluster username (no default; there is nothing to guess)
    OZSTAR_HOST      login node, default nt.swin.edu.au
    OZSTAR_PROJECT   group allocation, default oz030
    OZSTAR_BASE      shared tree, default /fred/<project>/<user>/mophongo
    OZSTAR_RUN       run directory *name*, e.g. run3; no default
    OZSTAR_STPSF     STPSF reference data, default /fred/<project>/data/stpsf-data (group-writable)
    OZSTAR_PSF       ePSF grids, default /fred/<project>/data/psf (group-writable)
    OZSTAR_MINERVA   shared MINERVA inputs, default /fred/<project>/data/minerva (<field>/{catalogs,mosaics}/<version>/)

``OZSTAR_RUN`` has no default on purpose. A default names a run that already
exists sooner or later (it was ``run2`` while MINERVA was at ``run3``), and a
command that forgot to set it then writes into a finished run. Commands that
do not touch a run directory (``status``, ``cancel --any-run``) work without it.

``OZSTAR_BASE`` must be under ``/fred``: a tree in ``/home`` fills the 20 GB
quota partway through the first field.
"""
from __future__ import annotations

import os
import re

def user() -> str:
    """Cluster username from ``$OZSTAR_USER``."""
    name = os.environ.get("OZSTAR_USER", "").strip()
    if not name:
        raise SystemExit("set OZSTAR_USER to your OzStar username")
    return name


def host() -> str:
    """Login node hostname."""
    return os.environ.get("OZSTAR_HOST", "nt.swin.edu.au")


def ssh_target() -> str:
    """``user@host`` for ssh, scp and rsync."""
    return f"{user()}@{host()}"


def project() -> str:
    """Group allocation directory under ``/fred``."""
    return os.environ.get("OZSTAR_PROJECT", "oz030")


def base_root() -> str:
    """The shared tree holding bin/, PSF/, data/ and the run directories."""
    root = os.environ.get("OZSTAR_BASE", "").rstrip("/")
    if not root:
        root = f"/fred/{project()}/{user()}/mophongo"
    if not root.startswith("/fred/"):
        raise SystemExit(
            f"OZSTAR_BASE must be under /fred (got {root}); /home has a 20 GB quota"
        )
    return root


def run_name() -> str:
    """Run directory name from ``$OZSTAR_RUN``, e.g. ``run3``; there is no default."""
    name = os.environ.get("OZSTAR_RUN", "").strip("/ ")
    if not name:
        raise SystemExit(
            "set OZSTAR_RUN to the run directory, e.g. OZSTAR_RUN=run3: a new number "
            "only for a new fit, the fit's own run for anything else (a photometry "
            "pass included)")
    return name


def run_root() -> str:
    """The current run directory: outputs, configs and the environment."""
    return f"{base_root()}/{run_name()}"


def config_dir() -> str:
    """Rewritten configs and staging lists for this run."""
    return f"{run_root()}/config"


def src_dir() -> str:
    """The mophongo clone for this run, under its own config directory.

    A run pins one mophongo version. Sharing one clone across runs meant a
    `sync` for the run being worked on silently changed the code under every
    other run in the tree, so a finished run's outputs could not be tied to the
    source that produced them -- and its config, which does live per run, could
    disagree with the code that read it. Per run, the commit is a property of
    the run: the clone sits beside the configs it was used with and the outputs
    it produced, so `git` in that directory answers which source made them.
    Matches the CANFAR layout, where the same argument applies.

    The cost is a clone and a venv per run, which is minutes and a few hundred
    MB against a class of irreproducibility that is silent.
    """
    return f"{config_dir()}/mophongo"


def venv_dir() -> str:
    """The mophongo venv (module python) for this run, beside its clone.

    Installed editable from :func:`src_dir`, so it pins the same commit and has
    to move with it: a shared venv pointing at a per-run clone would resolve to
    whichever run installed last.
    """
    return f"{config_dir()}/venv"


def vos_dir() -> str:
    """The CADC transfer tools (OS python), shared and usable on datamover."""
    return f"{bin_dir()}/venv-vos"


def data_dir() -> str:
    """The old flat input directory of the shared tree; inputs now live in minerva_dir()."""
    return f"{base_root()}/data"


def minerva_dir() -> str:
    """The group's shared MINERVA inputs: ``<field>/mosaics/`` and ``<field>/catalogs/`` under ``/fred/<project>/data/minerva``.

    ``$OZSTAR_MINERVA`` overrides it. Everybody in the group reads the same files here; nothing is staged twice.
    """
    return os.environ.get("OZSTAR_MINERVA", f"/fred/{project()}/data/minerva")


_CATALOG = re.compile(r"^(?:MINERVA-|SFHZ_BLUE_AGN_)")
_FIELD = re.compile(r"MINERVA-(UDS|EGS|COSMOS)_|^(uds|egs|cosmos)-")
_CAT_VERSION = re.compile(r"MINERVA-[A-Z]+_(n\d+\.\d+(?:_m\d+\.\d+)?_v\d+(?:\.\d+)*)_ACS")
_MIRI_VERSION = re.compile(r"-sbkgsub-v(\d+\.\d+)-|^(?:uds|cosmos)-v(\d+\.\d+)_f\d+w_wcs\.csv$|^egs-m(\d+\.\d+)_f\d+w_wcs\.csv$")
_NIRCAM_VERSION = re.compile(r"-minerva-v(\d+\.\d+)-")


def input_kind(basename: str) -> str:
    """``catalogs`` for catalogs, segmaps and photo-z outputs, ``mosaics`` for images and frame tables."""
    return "catalogs" if _CATALOG.match(basename) else "mosaics"


def input_field(basename: str) -> str | None:
    """``uds``, ``egs`` or ``cosmos`` from a MINERVA file name; None for any other input (UNCOVER, ...)."""
    m = _FIELD.search(basename)
    return (m.group(1) or m.group(2)).lower() if m else None


def input_dir(basename: str) -> str:
    """The directory of a staged input, by field, kind and version (the version is read from the file name):

    * ``<minerva_dir>/<field>/catalogs/<n#[_m#]_v#>``: catalogs, segmaps and EAZY outputs, e.g. ``n3.0_m3.1_v1.2.1.2``
    * ``<minerva_dir>/<field>/mosaics/nircam/<n#>``: the F444W mosaic, weight map and frame table, e.g. ``n3.0``
    * ``<minerva_dir>/<field>/mosaics/miri/<m#>``: MIRI mosaics, rms and weight maps and frame tables, e.g. ``m3.1``

    An input that belongs to no MINERVA field keeps the old flat ``<base>/data``; a MINERVA name without a readable
    version goes to its ``<field>/catalogs`` or ``<field>/mosaics`` directory.
    """
    field = input_field(basename)
    if field is None:
        return data_dir()
    root = f"{minerva_dir()}/{field}"
    if input_kind(basename) == "catalogs":
        m = _CAT_VERSION.search(basename)
        return f"{root}/catalogs/{m.group(1)}" if m else f"{root}/catalogs"
    m = _MIRI_VERSION.search(basename)
    if m:
        return f"{root}/mosaics/miri/m{next(g for g in m.groups() if g)}"
    m = _NIRCAM_VERSION.search(basename)
    return f"{root}/mosaics/nircam/n{m.group(1)}" if m else f"{root}/mosaics"


def input_path(basename: str) -> str:
    """Where a staged input of this name lives: ``input_dir(basename)/basename``."""
    return f"{input_dir(basename)}/{basename}"


def psf_dir() -> str:
    """ePSF grids, one directory for the whole group: ``$OZSTAR_PSF`` or ``/fred/<project>/data/psf``.

    A grid depends on detector, filter and exposure date alone, so MINERVA, UNCOVER and every user share them. Runs
    write new grids here (``psf.autobuild``): the directory is group-writable (mode 2775) and the scripts that write
    set ``umask 002``.
    """
    path = os.environ.get("OZSTAR_PSF", "").rstrip("/")
    return path or f"/fred/{project()}/data/psf"


def bin_dir() -> str:
    """Job scripts, shared by every run."""
    return f"{base_root()}/bin"


def field_of(name: str) -> str:
    """Field a run name belongs to: ``cosmos_f770w_v1.0b`` -> ``cosmos``."""
    return name.split("_")[0]


def out_dir(name: str) -> str:
    """Where one band's products go: ``<run>/<field>/<name>``."""
    return f"{run_root()}/{field_of(name)}/{name}"


def stpsf_dir() -> str:
    """STPSF reference data, which compute nodes cannot download themselves: ``$OZSTAR_STPSF`` or ``/fred/<project>/data/stpsf-data``.

    One group-writable copy (mode 2775): building a grid caches the MAST wavefront files in it.
    """
    path = os.environ.get("OZSTAR_STPSF", "").rstrip("/")
    return path or f"/fred/{project()}/data/stpsf-data"
