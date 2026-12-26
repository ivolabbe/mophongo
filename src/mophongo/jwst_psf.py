"""Moved to :mod:`psfquilt.jwst_psf`. ``mophongo.jwst_psf`` is that same module under its old name."""
import sys

import psfquilt.jwst_psf as _moved

sys.modules[__name__] = _moved
