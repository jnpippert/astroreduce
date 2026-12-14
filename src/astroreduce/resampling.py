"""Resampled frames on the full grid of the resampling.

SWarp's resampling without stacking (``-COMBINE N``, astromatic/resample.sh)
writes every frame cut to its own footprint: each ``<frame>.resamp.fits`` has
its own size and CRPIX, so the same pixel is a different place on the sky in
every frame. ``to_grid`` puts a frame (and its ``.resamp.weight.fits``) into
the whole grid of ``resampled/grid.head`` - the centre and image size of the
Resampling tab - as a single-frame coadd would be: all frames then have the
same size and WCS, and a pixel is the same sky position in all of them. The
pixel values are SWarp's; the rest of the grid gets value 0 and weight 0.

Command line (what resample.sh runs)::

    python -m astroreduce.resampling --grid resampled/grid.head resampled/*.resamp.fits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

__all__ = ["read_grid", "offset", "to_grid", "main"]


def read_grid(path) -> fits.Header:
    """The grid header SWarp wrote (grid.head: 80-character cards up to END)."""
    return fits.Header.fromtextfile(str(path))


def offset(header, grid) -> tuple[int, int]:
    """(dx, dy): pixel (x, y) of the frame is pixel (x + dx, y + dy) of the
    grid. Frames of the grid differ from it by whole pixels only."""
    for key in ("CRVAL1", "CRVAL2", "CD1_1", "CD2_2"):
        a, b = header.get(key), grid.get(key)
        if a is not None and b is not None and not np.isclose(a, b, rtol=0, atol=1e-9):
            raise ValueError(f"not on the grid ({key} {a} != {b})")
    shifts = []
    for axis in (1, 2):
        shift = float(grid[f"CRPIX{axis}"]) - float(header[f"CRPIX{axis}"])
        if abs(shift - round(shift)) > 1e-6:
            raise ValueError(f"not on the grid (CRPIX{axis} offset {shift} is not a whole pixel)")
        shifts.append(int(round(shift)))
    return shifts[0], shifts[1]


def _place(path: Path, grid, dx: int, dy: int):
    with fits.open(path, mode="update") as hdul:
        header = hdul[0].header
        data = np.asarray(hdul[0].data)
        full = np.zeros((int(grid["NAXIS2"]), int(grid["NAXIS1"])), dtype=data.dtype)
        ny, nx = data.shape
        # the part of the frame inside the grid
        x0, y0 = max(0, -dx), max(0, -dy)
        x1, y1 = min(nx, full.shape[1] - dx), min(ny, full.shape[0] - dy)
        if x1 > x0 and y1 > y0:
            full[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = data[y0:y1, x0:x1]
        hdul[0].data = full
        header["CRPIX1"], header["CRPIX2"] = float(grid["CRPIX1"]), float(grid["CRPIX2"])


def to_grid(frame, grid) -> bool:
    """Put a resampled frame and its weight map into the whole `grid`, in
    place. False if it is on it already."""
    frame = Path(frame)
    header = fits.getheader(frame)
    dx, dy = offset(header, grid)
    if (dx, dy) == (0, 0) and (header["NAXIS1"], header["NAXIS2"]) == (grid["NAXIS1"], grid["NAXIS2"]):
        return False
    _place(frame, grid, dx, dy)
    weight = weight_name(frame)
    if weight.exists():
        _place(weight, grid, dx, dy)
    return True


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.resampling", description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", nargs="+", type=Path, help="resampled frames (*.resamp.fits)")
    parser.add_argument("--grid", type=Path, required=True, help="the grid header (resampled/grid.head)")
    args = parser.parse_args(argv)
    grid = read_grid(args.grid)
    frames = [f for f in args.frames if not f.name.endswith(WEIGHT_SUFFIX)]
    moved = 0
    for frame in frames:
        try:
            moved += to_grid(frame, grid)
        except (KeyError, ValueError) as exc:
            logger.error(f"{frame.name}: {exc}")
            return 1
    print(f"~~~~~~~~~~ {len(frames)} resampled frames on the full grid, "
          f"{grid['NAXIS1']} x {grid['NAXIS2']} px ({moved} placed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
