"""Masks drawn in maskfits (satellite trails, ...) multiplied onto the weight
maps of the reduced frames.

With *Mask Satellites* on (Mask tab), pipeline.sh opens maskfits on all
reduced frames after the reduction. Each mask the user quick-exports there
(Ctrl+S, by default ``mask_<frame>.fits`` next to the frame) is a uint8 image,
1 = keep, 0 = masked, with a copy of the frame's header and OBJECT = 'MASK'.
Once maskfits is closed, this module finds each frame's mask, multiplies it
onto ``<frame>.weight.fits`` (made at staging: the hot-pixel mask, or all 1
without one; created here if missing) and moves the mask into ``masks/``, so
it is never taken for a frame. Multiplying the same mask twice changes nothing,
so a rerun is harmless.

Command line (what pipeline.sh runs)::

    python -m astroreduce.masking --masks-dir masks reduced/*.fits
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

__all__ = ["MASK_OBJECT", "MASK_KEY", "is_frame", "find_mask", "apply_mask", "apply_masks", "main"]

MASK_OBJECT = "MASK"  # OBJECT of a maskfits export
MASK_KEY = "SATMASK"  # header key of a weight map: the mask multiplied onto it
_SCALING_KEYS = ("BZERO", "BSCALE", "BLANK", "DATAMIN", "DATAMAX", "BUNIT")


def _is_mask(path: Path) -> bool:
    try:
        return str(fits.getval(path, "OBJECT")).strip().upper() == MASK_OBJECT
    except (KeyError, OSError):
        return False


def is_frame(path) -> bool:
    """A reduced frame: not a weight map, not a maskfits mask."""
    path = Path(path)
    return not path.name.endswith(WEIGHT_SUFFIX) and not _is_mask(path)


def find_mask(frame, directories: list) -> Path | None:
    """
    The maskfits mask of `frame` in `directories`: a FITS file whose name
    contains the frame's name (maskfits' export names always do), with
    OBJECT = 'MASK', the frame's DATE-OBS and its shape. The newest wins.
    """
    frame = Path(frame)
    stem = frame.name.removesuffix(".fits")
    header = fits.getheader(frame)
    shape = (header.get("NAXIS2"), header.get("NAXIS1"))
    candidates = []
    for directory in directories:
        directory = Path(directory)
        if not directory.is_dir():
            continue
        for path in directory.glob(f"*{stem}*.fit*"):
            if path.resolve() == frame.resolve() or path.name.endswith(WEIGHT_SUFFIX):
                continue
            # 'm15_r_qhy_20261202_001' must not pick the mask of '..._0010'
            end = path.name.find(stem) + len(stem)
            if path.name[end:end + 1].isdigit():
                continue
            try:
                mheader = fits.getheader(path)
            except OSError:
                continue
            if str(mheader.get("OBJECT", "")).strip().upper() != MASK_OBJECT:
                continue
            if (mheader.get("NAXIS2"), mheader.get("NAXIS1")) != shape:
                logger.warning(f"{path.name}: shape {mheader.get('NAXIS1')} x {mheader.get('NAXIS2')} does not fit {frame.name}")
                continue
            if "DATE-OBS" in header and str(mheader.get("DATE-OBS")) != str(header["DATE-OBS"]):
                continue
            candidates.append(path)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def apply_mask(frame, mask) -> tuple[Path, int]:
    """
    Multiply `mask` (1 keep, 0 masked) onto the weight map of `frame`.
    Without a weight map, one is made from the mask. Returns the weight map
    and the number of pixels the mask sets to 0.
    """
    frame, mask = Path(frame), Path(mask)
    keep = fits.getdata(mask) > 0
    weight = weight_name(frame)
    if weight.exists():
        data, header = fits.getdata(weight, header=True)
        data = np.asarray(data)
    else:
        header = fits.getheader(frame)
        for key in _SCALING_KEYS:
            header.remove(key, ignore_missing=True, remove_all=True)
        data = np.ones(keep.shape, dtype=np.uint8)
    masked = int((~keep).sum())
    data = (data * keep).astype(data.dtype)
    header["HISTORY"] = f"multiplied by the maskfits mask {mask.name} ({masked} px masked)"
    header[MASK_KEY] = (mask.name, "maskfits mask applied")
    fits.writeto(weight, data, header, overwrite=True)
    return weight, masked


def apply_masks(frames: list, masks_dir, directories: list | None = None) -> dict:
    """
    Every frame's maskfits mask onto its weight map; the masks are moved to
    `masks_dir`. `directories` to search: default each frame's folder and
    the current directory (maskfits' two export folders).

    Returns
    -------
    applied : dict
        {frame: (mask moved to masks_dir, masked pixels)}
    """
    frames = [Path(f) for f in frames if is_frame(f)]
    masks_dir = Path(masks_dir)
    applied = {}
    for frame in frames:
        search = directories if directories is not None else [frame.parent, Path.cwd()]
        mask = find_mask(frame, search)
        if mask is None:
            continue
        _, masked = apply_mask(frame, mask)
        masks_dir.mkdir(parents=True, exist_ok=True)
        target = masks_dir / mask.name
        if mask.resolve() != target.resolve():
            shutil.move(str(mask), target)
        applied[frame] = (target, masked)
        logger.info(f"{frame.name}: {masked} px masked ({mask.name})")
    logger.info(f"maskfits masks applied to {len(applied)} of {len(frames)} frames"
                + (f", kept in {masks_dir}" if applied else ""))
    return applied


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.masking", description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", nargs="+", type=Path, help="the reduced frames (reduced/*.fits)")
    parser.add_argument("--masks-dir", type=Path, default=Path("masks"), help="where the used masks go")
    parser.add_argument("--list-frames", action="store_true",
                        help="only print the frames among the files (no weight maps, no masks)")
    args = parser.parse_args(argv)
    if args.list_frames:
        for frame in args.frames:
            if is_frame(frame):
                print(frame)
        return 0
    apply_masks(args.frames, args.masks_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
