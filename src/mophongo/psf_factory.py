"""Moved to :mod:`psfquilt.psf_factory`. ``mophongo.psf_factory`` is that same module under its old name."""
import sys

import psfquilt.psf_factory as _moved

sys.modules[__name__] = _moved
