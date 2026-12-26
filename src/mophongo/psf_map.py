"""Moved to :mod:`psfquilt.psf_map`. ``mophongo.psf_map`` is that same module under its old name."""
import sys

import psfquilt.psf_map as _moved

sys.modules[__name__] = _moved
