"""Resampled frames on the full grid of the resampling.

SWarp's resampling without stacking (``-COMBINE N``, astromatic/resample.sh)
writes every frame cut to its own footprint: each ``<frame>.resamp.fits`` has
its own size and CRPIX, so the same pixel is a different place on the sky in
every frame. ``to_grid`` puts a frame (and its ``.resamp.weight.fits``) into
the whole grid of ``resampled/grid.head`` - the centre and image size of the
Resampling tab - as a single-frame coadd would be: all frames then have the
same size and WCS, and a pixel is the same sky position in all of them. The
pixel values are SWarp's; the rest of the grid gets value 0 and weight 0.

``apply_flux_scale`` multiplies a resampled frame by its FLXSCALE (SCAMP's
flux scale, relative to the run's median, see astroreduce.astrometry) and
divides its weights by FLXSCALE squared, as SWarp would when stacking - which
it does not when resampling (``-COMBINE N`` only copies FLXSCALE into the
header). Then FLXSCALE = 1 (FLXSCAPP keeps the factor applied): the median
reference, the background fit and the coadd all see the scaled frames, and
the coadd does not scale them again.

``renormalize_flux_scales`` is for frames of several runs (archived runs,
the Select Files tab): each run's FLXSCALE is relative to that run's own
median, so the runs would not match. SCAMP's raw scales (FLXSCRAW, copied by
SWarp) all refer to the same zero point (MAGZERO_OUT); their FLXSCALE becomes
FLXSCRAW over the median FLXSCRAW of all frames, before it is applied.

Command line (what resample.sh runs)::

    python -m astroreduce.resampling --grid resampled/grid.head [--renormalize-flux] resampled/*.resamp.fits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

__all__ = ["read_grid", "offset", "to_grid", "apply_flux_scale", "renormalize_flux_scales", "FLUX_APPLIED_KEY",
           "FLUX_RAW_KEY", "main"]

FLUX_APPLIED_KEY = "FLXSCAPP"  # the flux scale applied to the pixels
FLUX_RAW_KEY = "FLXSCRAW"  # SCAMP's own flux scale (astroreduce.astrometry)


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


def apply_flux_scale(frame) -> float | None:
    """A resampled frame times its FLXSCALE, its weight map divided by
    FLXSCALE squared, in place; FLXSCALE then 1 and FLXSCAPP the factor.
    Returns the factor, None if there was nothing to apply (1 or missing)."""
    frame = Path(frame)
    scale = fits.getheader(frame).get("FLXSCALE")
    if not isinstance(scale, (int, float)) or scale <= 0 or scale == 1:
        return None
    scale = float(scale)
    with fits.open(frame, mode="update") as hdul:
        hdul[0].data = (np.asarray(hdul[0].data, dtype=np.float32) * np.float32(scale)).astype(np.float32)
        _mark_scaled(hdul[0].header, scale)
    weight = weight_name(frame)
    if weight.exists():
        with fits.open(weight, mode="update") as hdul:
            hdul[0].data = (np.asarray(hdul[0].data, dtype=np.float32) / np.float32(scale ** 2)).astype(np.float32)
            _mark_scaled(hdul[0].header, scale)
    return scale


def renormalize_flux_scales(frames) -> dict:
    """FLXSCALE of resampled frames of several runs: their SCAMP raw scale
    (FLXSCRAW) over the median raw scale of all of them, in place (headers
    only; apply_flux_scale applies it). Frames without FLXSCRAW (SCAMP did not
    solve their photometry) are left alone. Returns name -> new FLXSCALE."""
    raws = {}
    for frame in frames:
        raw = fits.getheader(frame).get(FLUX_RAW_KEY)
        if isinstance(raw, (int, float)) and raw > 0:
            raws[Path(frame)] = float(raw)
    if not raws:
        return {}
    median = float(np.median(list(raws.values())))
    scales = {}
    for frame, raw in raws.items():
        scales[frame.name] = raw / median
        with fits.open(frame, mode="update") as hdul:
            hdul[0].header["FLXSCALE"] = (scales[frame.name], "SCAMP flux scale / median of all runs")
    return scales


def _mark_scaled(header, scale: float):
    header[FLUX_APPLIED_KEY] = (scale, "flux scale applied to the pixels (astroreduce)")
    header["FLXSCALE"] = (1.0, f"flux scale {scale:.5f} applied, see {FLUX_APPLIED_KEY}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.resampling", description=__doc__.split("\n\n")[0])
    parser.add_argument("frames", nargs="+", type=Path, help="resampled frames (*.resamp.fits)")
    parser.add_argument("--grid", type=Path, required=True, help="the grid header (resampled/grid.head)")
    parser.add_argument("--renormalize-flux", action="store_true",
                        help="frames of several runs: FLXSCALE = FLXSCRAW / the median of all frames")
    args = parser.parse_args(argv)
    grid = read_grid(args.grid)
    frames = [f for f in args.frames if not f.name.endswith(WEIGHT_SUFFIX)]
    if args.renormalize_flux:
        renormalized = renormalize_flux_scales(frames)
        print(f"~~~~~~~~~~ flux scales of {len(renormalized)} of {len(frames)} frames relative to the median "
              f"of all runs ({FLUX_RAW_KEY})")
    moved, scales = 0, []
    for frame in frames:
        try:
            moved += to_grid(frame, grid)
        except (KeyError, ValueError) as exc:
            logger.error(f"{frame.name}: {exc}")
            return 1
        scale = apply_flux_scale(frame)
        if scale is not None:
            scales.append(scale)
    print(f"~~~~~~~~~~ {len(frames)} resampled frames on the full grid, "
          f"{grid['NAXIS1']} x {grid['NAXIS2']} px ({moved} placed)")
    if scales:
        print(f"~~~~~~~~~~ flux scale (SCAMP) applied to {len(scales)} frames: "
              f"{min(scales):.3f} .. {max(scales):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
