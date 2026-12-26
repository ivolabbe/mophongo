"""Moved to :mod:`psfquilt.ee_anchor`. ``mophongo.ee_anchor`` is that same module under its old name."""
import sys

import psfquilt.ee_anchor as _moved

if __name__ == "__main__":  # python -m mophongo.ee_anchor
    _moved.main()
else:
    sys.modules[__name__] = _moved
