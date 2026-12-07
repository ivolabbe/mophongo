"""Review finding F227: ``_read_image`` must read scaled integer images.

Unsigned 16- and 32-bit images are stored as signed integers with a BZERO
card, and an integer image may carry BLANK. With an explicit ``memmap=True``
astropy refuses to scale such data ("Cannot load a memory-mapped image:
BZERO/BSCALE/BLANK header keywords present"), so a uint16 or uint32
segmentation map stopped ``load_data`` in its first phase, for a full field and
for a trial box alike. The release inputs (float32 mosaics, int32 or float64
segmentation maps) carry none of these cards and must stay memory-mapped.
"""

from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from mophongo.pipeline import _read_image
from mophongo.utils import as_label_array

BOX = (5, 30, 5, 30)  # y0, y1, x0, x1


def _labels() -> np.ndarray:
    seg = np.zeros((40, 50), dtype=np.int64)
    seg[10:20, 10:20] = 7
    seg[25:35, 30:45] = 4465  # fits uint16
    seg[2:4, 40:48] = 3
    return seg


def _write(tmp_path: Path, kind: str) -> Path:
    seg = _labels()
    path = tmp_path / f"seg_{kind}.fits"
    if kind == "int32+BLANK":
        hdr = fits.Header()
        hdr["BLANK"] = -1
        fits.writeto(path, seg.astype(np.int32), header=hdr)
    else:
        fits.writeto(path, seg.astype(kind))
    return path


def _expected(box: tuple[int, int, int, int] | None) -> np.ndarray:
    seg = _labels()
    if box is None:
        return seg
    y0, y1, x0, x1 = box
    out = np.zeros_like(seg)
    out[y0:y1, x0:x1] = seg[y0:y1, x0:x1]
    return out


def _memory_mapped(arr: np.ndarray) -> bool:
    """True when ``arr`` is a view of a memory-mapped file."""
    base = arr
    while base is not None:
        if isinstance(base, (mmap.mmap, np.memmap)):
            return True
        base = getattr(base, "base", None)
    return False


@pytest.mark.parametrize("box", [None, BOX], ids=["full", "box"])
@pytest.mark.parametrize("kind", ["uint16", "uint32", "int32+BLANK", "int32", "float32"])
def test_read_image_reads_label_maps_of_every_storage_type(
    tmp_path: Path, kind: str, box: tuple[int, int, int, int] | None
) -> None:
    labels = as_label_array(_read_image(_write(tmp_path, kind), box))
    np.testing.assert_array_equal(labels, _expected(box))


@pytest.mark.parametrize("kind", ["int32", "float32"])
def test_read_image_keeps_plain_images_memory_mapped(tmp_path: Path, kind: str) -> None:
    arr = _read_image(_write(tmp_path, kind))
    assert _memory_mapped(arr), f"a full-frame {kind} read is no longer memory-mapped"
    np.testing.assert_array_equal(arr, _labels().astype(kind))
