"""Moved to :mod:`psfquilt.psf`. ``mophongo.psf`` is that same module under its old name."""
import sys

import psfquilt.psf as _moved

sys.modules[__name__] = _moved
