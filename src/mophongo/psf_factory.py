"""Moved to :mod:`psfquilt.psf_factory`. ``mophongo.psf_factory`` is that same module under its old name."""
import sys

import psfquilt.psf_factory as _moved

if __name__ == "__main__":  # python -m mophongo.psf_factory
    _moved.main()
else:
    sys.modules[__name__] = _moved
