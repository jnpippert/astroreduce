"""The stack and its weight map as TIFFs, e.g. for Photoshop.

``to_tiff`` writes a FITS image as a 16-bit grayscale TIFF (ZIP compressed,
which Photoshop reads) next to it: ``coadd/<name>.fits`` ->
``coadd/<name>.tif``, ``coadd/<name>.weight.fits`` -> ``coadd/<name>.weight.tif``.

- Linear: level 0 is the lowest and level 65535 the highest value of the
  image, nothing is clipped or stretched (stretch it in Photoshop). Pixels
  without data (NaN, or weight 0 when the weight map is given) are level 0.
  A weight map goes from 0 (level 0) to its highest weight.
- The scaling is written into the TIFF's ImageDescription, so the levels can
  be turned back into the FITS values: value = low + level x (high - low) / 65535.
- FITS rows go from the bottom up, TIFF rows from the top down: the rows are
  flipped, so the TIFF looks as the FITS does in DS9 or the preview.

Command line (what pipeline.sh runs after the coadd)::

    python -m astroreduce.tiff coadd/<name>.fits coadd/<name>.weight.fits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

__all__ = ["LEVELS", "levels", "to_tiff", "main"]

LEVELS = 65535  # 16 bit


def levels(data: np.ndarray, valid: np.ndarray | None = None, low: float | None = None
           ) -> tuple[np.ndarray, float, float]:
    """``data`` scaled linearly onto 0..65535 (uint16): (levels, low, high).
    ``low`` .. ``high`` are the lowest and highest valid values (``low`` may
    be given, e.g. 0 for a weight map); invalid pixels (NaN, ``valid``
    False) are level 0."""
    data = np.asarray(data, dtype=np.float64)
    good = np.isfinite(data) if valid is None else np.isfinite(data) & valid
    if not good.any():
        return np.zeros(data.shape, np.uint16), 0.0, 0.0
    lo = float(data[good].min()) if low is None else float(low)
    hi = float(data[good].max())
    span = hi - lo if hi > lo else 1.0
    scaled = np.clip(np.round((data - lo) / span * LEVELS), 0, LEVELS)
    return np.where(good, scaled, 0).astype(np.uint16), lo, hi


def tiff_name(path: Path) -> Path:
    return Path(path).with_suffix(".tif")


def to_tiff(path: Path, weight: Path | None = None, out: Path | None = None,
            is_weight: bool = False) -> Path:
    """FITS image ``path`` -> 16-bit TIFF ``out`` (default: ``.tif`` next to it).
    ``weight``: its weight map, where 0 means no data (level 0);
    ``is_weight``: ``path`` is a weight map itself (0 stays level 0)."""
    from PIL import Image

    path = Path(path)
    out = tiff_name(path) if out is None else Path(out)
    data = fits.getdata(path)
    if data.ndim != 2:
        raise ValueError(f"{path.name}: not a 2-D image ({data.ndim} dimensions)")
    valid = None
    if weight is not None and Path(weight).exists():
        valid = fits.getdata(weight) > 0
    image, lo, hi = levels(data, valid, low=0.0 if is_weight else None)
    what = "weight" if is_weight else "value"
    description = (f"astroreduce: {path.name}, linear 16 bit: level 0 = {what} {lo:.6g}, "
                   f"level {LEVELS} = {what} {hi:.6g}; rows flipped (FITS row 1 at the bottom)")
    Image.fromarray(np.ascontiguousarray(image[::-1])).save(
        out, format="TIFF", compression="tiff_adobe_deflate", description=description)
    logger.info(f"{out.name}: {what} {lo:.6g} .. {hi:.6g} -> levels 0 .. {LEVELS}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.tiff",
                                     description="FITS images (and their weight maps) as 16-bit TIFFs next to them.")
    parser.add_argument("files", nargs="+", type=Path,
                        help="images; *.weight.fits are written as weight maps, and an image's "
                             "<name>.weight.fits marks its pixels without data")
    args = parser.parse_args(argv)
    status = 0
    for path in args.files:
        is_weight = path.name.endswith(WEIGHT_SUFFIX)
        weight = None if is_weight else Path(weight_name(path))
        try:
            print(f"TIFF written: {to_tiff(path, weight, is_weight=is_weight)}")
        except (OSError, ValueError) as error:
            print(f"ERROR tiff: {path}: {error}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
