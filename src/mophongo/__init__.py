import logging as _logging

# numexpr announces its thread count at INFO the first time it is imported,
# which it is indirectly, via astropy. The line says nothing a mophongo user
# acts on, and it lands at the top of every run and every CLI invocation. Set
# before the imports below, which are what pull numexpr in.
_logging.getLogger("numexpr").setLevel(_logging.WARNING)

# The PSF code is a package of its own, pinned to one version, so that a commit of
# mophongo still names the PSF code of a run. An environment that is older than
# the checkout stops here.
_PSF_PACKAGE_VERSION = "0.1.0"  # the tag of the psfquilt line in pyproject.toml
_PSF_PACKAGE_REMEDY = (
    "Install the dependencies of this checkout again: `poetry install`, "
    "`pip install -e <mophongo checkout>`, or `submit.py setup` for a cluster run."
)
try:
    import psfquilt as _psf_package
except ModuleNotFoundError as exc:
    raise ImportError(
        f"mophongo needs psfquilt {_PSF_PACKAGE_VERSION}, which is not installed. {_PSF_PACKAGE_REMEDY}"
    ) from exc
if getattr(_psf_package, "__version__", None) != _PSF_PACKAGE_VERSION:
    raise ImportError(
        f"mophongo needs psfquilt {_PSF_PACKAGE_VERSION} and found {getattr(_psf_package, '__version__', 'no version')} "
        f"in {_psf_package.__path__}. {_PSF_PACKAGE_REMEDY}"
    )

from .templates import Templates, Template
from .fit import SparseFitter
from .scene_fitter import SceneFitter
from .scene import Scene
from .astrometry import AstroCorrect, AstroMap
from .catalog import Catalog
from .psf_map import PSFRegionMap

from photutils.segmentation import deblend_sources

__all__ = [
    "SparseFitter",
    "SceneFitter",
    "Scene",
    "AstroCorrect",
    "AstroMap",
    "Catalog",
    "deblend_sources",
    "PSFRegionMap",
]
