"""Background models of the resampled frames, and their subtraction.

The Background step of the pipeline (between Resampling and Coadd), on
``resampled/*.resamp.fits``:

1. **source mask**: pipeline.sh opens maskfits on the first resampled frame,
   where the user masks the sources (drawn, or with maskfits' automask); the
   mask quick-exported there (``mask_<frame>.fits``, 1 = background,
   0 = source) is moved to ``background/source_mask.fits`` (``mask``
   command). All frames cover the whole grid of the resampling
   (astroreduce.resampling), so the mask fits every frame; frames of an
   older run, cut to their footprint, get it moved by their CRPIX offset.
2. **fit** (the window of astroreduce.background_window): every frame's
   background pixels (source mask 1 and resampled weight > 0) are reduced to
   medians of ``BLOCK`` x ``BLOCK`` blocks, and a polynomial in x and y of the
   chosen order is fitted to them with sigma clipping: order 0 a constant,
   order 1 a linear gradient. The accepted models go into
   ``background/models.yaml``.
3. **subtract**: each frame's model is subtracted from it (where its weight
   is > 0), in place; ``BKGSUB = T`` in the header keeps a rerun from
   subtracting it twice.

The model uses coordinates relative to the frame centre, scaled to -1..1 at
the edges: coefficient 0 is the level at the centre, coefficients 1 and 2 (a
linear gradient) the change from the centre to the right and the top edge.

Command line (what pipeline.sh runs)::

    python -m astroreduce.background mask --out background/source_mask.fits resampled/<first>.resamp.fits
    python -m astroreduce.background fit --models background/models.yaml \\
        [--mask background/source_mask.fits] [--auto] resampled/*.resamp.fits
    python -m astroreduce.background subtract --models background/models.yaml resampled/*.resamp.fits

``fit --auto`` (or ``ASTROREDUCE_BACKGROUND_AUTO=1``) accepts a model of
``--order`` for every frame without the window.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

from .masking import find_mask

__all__ = [
    "BLOCK", "ORDERS", "AUTO_ENV", "SUBTRACTED_KEY", "BackgroundModel", "Blocks", "source_mask_for",
    "coverage", "background_pixels", "binned", "block_medians", "fit", "evaluate", "load_models", "save_models", "subtract",
    "resampled_frames", "main",
]

BLOCK = 64  # side of the blocks whose medians are fitted, in pixels
KAPPA = 3.0  # sigma clipping of the block medians
ORDERS = {0: "Constant", 1: "Linear gradient"}  # the polynomial orders offered so far
DEFAULT_ORDER = 0
AUTO_ENV = "ASTROREDUCE_BACKGROUND_AUTO"  # 1: fit accepts every frame without the window
SUBTRACTED_KEY = "BKGSUB"  # header key: the background model is subtracted
RESAMPLED_SUFFIX = ".resamp.fits"


def terms(order: int) -> list[tuple[int, int]]:
    """The (x power, y power) of each coefficient: 1, x, y, x², xy, y², ..."""
    return [(degree - j, j) for degree in range(order + 1) for j in range(degree + 1)]


@dataclass
class BackgroundModel:
    """A polynomial background of one frame: sum of c * u^i * v^j over
    `terms(order)`, u and v the pixel coordinates relative to `center`,
    divided by `scale` (-1..1 from edge to edge)."""

    order: int
    coefficients: list[float]
    center: tuple[float, float]  # (x, y), 0-based pixels
    scale: tuple[float, float]
    rms: float = float("nan")  # clipped scatter of the block medians about the model
    nblocks: int = 0  # blocks the fit used

    @property
    def level(self) -> float:
        """The background at the frame centre."""
        return self.coefficients[0]

    def describe(self) -> str:
        text = f"{ORDERS.get(self.order, f'order {self.order}')}: level {self.level:.3f}"
        if self.order >= 1:
            text += f", gradient x {self.coefficients[1]:+.3f}, y {self.coefficients[2]:+.3f} (centre to edge)"
        return text

    def to_dict(self) -> dict:
        return {"order": self.order, "coefficients": [float(c) for c in self.coefficients],
                "center": [float(c) for c in self.center], "scale": [float(s) for s in self.scale],
                "rms": float(self.rms), "nblocks": int(self.nblocks)}

    @classmethod
    def from_dict(cls, data: dict) -> "BackgroundModel":
        return cls(int(data["order"]), [float(c) for c in data["coefficients"]], tuple(data["center"]),
                   tuple(data["scale"]), float(data.get("rms", "nan")), int(data.get("nblocks", 0)))


def _frame_geometry(shape: tuple) -> tuple[tuple[float, float], tuple[float, float]]:
    ny, nx = shape
    center = ((nx - 1) / 2, (ny - 1) / 2)
    scale = (max(center[0], 1.0), max(center[1], 1.0))
    return center, scale


def _design(x: np.ndarray, y: np.ndarray, order: int, center, scale) -> np.ndarray:
    u = (np.asarray(x, float) - center[0]) / scale[0]
    v = (np.asarray(y, float) - center[1]) / scale[1]
    return np.stack([u**i * v**j for i, j in terms(order)], axis=-1)


def evaluate(model: BackgroundModel, shape: tuple, step: int = 1) -> np.ndarray:
    """The model on a frame of `shape` (rows, cols); with `step` > 1 at the
    centres of step x step bins (for a binned display)."""
    ny, nx = shape
    x = np.arange(nx // step) * step + (step - 1) / 2
    y = np.arange(ny // step) * step + (step - 1) / 2
    u = (x - model.center[0]) / model.scale[0]
    v = (y - model.center[1]) / model.scale[1]
    out = np.zeros((len(y), len(x)), dtype=np.float32)
    for (i, j), c in zip(terms(model.order), model.coefficients):
        out += np.float32(c) * (v[:, None] ** j * u[None, :] ** i).astype(np.float32)
    return out


# ------------------------------------------------------------ source mask


def source_mask_for(mask: np.ndarray, mask_header, frame_header) -> np.ndarray:
    """
    The source mask (1 = background, 0 = source), drawn on one resampled
    frame, moved onto another frame of the same grid: True where the frame's
    pixel is background. The two differ by an integer CRPIX offset; pixels
    outside the masked frame are background.
    """
    shape = (int(frame_header["NAXIS2"]), int(frame_header["NAXIS1"]))
    for key in ("CRVAL1", "CRVAL2", "CD1_1", "CD2_2"):
        a, b = mask_header.get(key), frame_header.get(key)
        if a is not None and b is not None and not np.isclose(a, b, rtol=0, atol=1e-9):
            raise ValueError(f"the source mask is not on the frame's grid ({key} {a} != {b})")
    # same grid: frame pixel (x, y) is mask pixel (x - dx, y - dy)
    dx = int(round(float(frame_header.get("CRPIX1", 0)) - float(mask_header.get("CRPIX1", 0))))
    dy = int(round(float(frame_header.get("CRPIX2", 0)) - float(mask_header.get("CRPIX2", 0))))
    keep = np.ones(shape, dtype=bool)
    my, mx = mask.shape
    # overlap in frame pixels
    x0, x1 = max(0, dx), min(shape[1], mx + dx)
    y0, y1 = max(0, dy), min(shape[0], my + dy)
    if x1 > x0 and y1 > y0:
        keep[y0:y1, x0:x1] = mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx] > 0
    return keep


def coverage(frame, data: np.ndarray) -> np.ndarray:
    """The pixels of a resampled frame with data: finite and weight > 0."""
    covered = np.isfinite(data)
    weight = weight_name(frame)
    if weight.exists():
        covered &= fits.getdata(weight) > 0
    return covered


def background_pixels(frame, source_mask: Path | None = None) -> tuple[np.ndarray, np.ndarray, fits.Header]:
    """A resampled frame's data, the pixels to fit the background to (source
    mask 1, weight > 0, finite) and its header."""
    data, header = fits.getdata(frame, header=True)
    data = np.asarray(data, dtype=np.float32)
    keep = coverage(frame, data)
    if source_mask is not None:
        mask, mask_header = fits.getdata(source_mask, header=True)
        keep &= source_mask_for(mask, mask_header, header)
    return data, keep, header


def binned(data: np.ndarray, keep: np.ndarray, step: int) -> np.ndarray:
    """Mean of the kept pixels in step x step bins (NaN where less than half
    are kept): a small view of a frame with its sources masked."""
    ny, nx = data.shape
    by, bx = ny // step, nx // step
    cut = np.where(keep, data, np.nan)[: by * step, : bx * step].reshape(by, step, bx, step)
    counts = np.isfinite(cut).sum(axis=(1, 3))
    with np.errstate(invalid="ignore"):
        means = np.nansum(cut, axis=(1, 3)) / counts
    means[counts < step * step / 2] = np.nan
    return means.astype(np.float32)


# ------------------------------------------------------------------- fit


@dataclass
class Blocks:
    """Block medians of a frame's background pixels."""

    shape: tuple  # the frame's (rows, cols)
    x: np.ndarray  # block centres, 0-based pixels
    y: np.ndarray
    values: np.ndarray  # median of each block's background pixels
    used: np.ndarray = field(default=None)  # blocks the last fit kept (after clipping)


def block_medians(data: np.ndarray, keep: np.ndarray, block: int = BLOCK) -> Blocks:
    """Median of the background pixels in every block x block block; blocks
    with less than half of their pixels background are left out."""
    ny, nx = data.shape
    by, bx = ny // block, nx // block
    if by == 0 or bx == 0:  # smaller than a block: one block of everything
        block, by, bx = min(ny, nx), 1, 1
    cut = np.where(keep, data, np.nan)[: by * block, : bx * block]
    cubes = cut.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, block * block)
    counts = np.isfinite(cubes).sum(axis=2)
    good = counts >= block * block / 2
    values = np.full((by, bx), np.nan, dtype=np.float64)
    if good.any():
        values[good] = np.nanmedian(cubes[good], axis=1)
    yy, xx = np.mgrid[0:by, 0:bx]
    centres = lambda i: i * block + (block - 1) / 2  # noqa: E731
    return Blocks(data.shape, centres(xx[good]), centres(yy[good]), values[good])


def fit(blocks: Blocks, order: int, kappa: float = KAPPA, iterations: int = 10) -> BackgroundModel:
    """The polynomial of `order` through the block medians, with iterative
    kappa-sigma clipping about the median residual (sigma from the MAD)."""
    center, scale = _frame_geometry(blocks.shape)
    if len(blocks.values) < len(terms(order)):
        raise ValueError(f"only {len(blocks.values)} background blocks: too few for {ORDERS.get(order, order)}")
    design = _design(blocks.x, blocks.y, order, center, scale)
    used = np.ones(len(blocks.values), dtype=bool)
    coefficients = np.zeros(len(terms(order)))
    rms = float("nan")
    for _ in range(iterations):
        coefficients, *_ = np.linalg.lstsq(design[used], blocks.values[used], rcond=None)
        residual = blocks.values - design @ coefficients
        # about the median residual: bright sources pull a first least-squares fit up
        centre = float(np.median(residual[used]))
        rms = 1.4826 * float(np.median(np.abs(residual[used] - centre)))
        if not rms > 0:
            break
        new = np.abs(residual - centre) <= kappa * rms
        if new.sum() < len(terms(order)) or np.array_equal(new, used):
            break
        used = new
    blocks.used = used
    return BackgroundModel(order, [float(c) for c in coefficients], center, scale, rms, int(used.sum()))


# --------------------------------------------------------- models.yaml


def load_models(path) -> dict[str, BackgroundModel]:
    """frame name -> model, from models.yaml ({} if there is none)."""
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return {name: BackgroundModel.from_dict(model) for name, model in (data.get("frames") or {}).items()}


def save_models(path, models: dict[str, BackgroundModel], source_mask=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"source_mask": str(source_mask) if source_mask else None, "block": BLOCK,
            "frames": {name: model.to_dict() for name, model in sorted(models.items())}}
    path.write_text(yaml.safe_dump(data, sort_keys=False))


# --------------------------------------------------------------- subtract


def subtract(frames: list, models: dict[str, BackgroundModel]) -> int:
    """Every frame's model subtracted from it in place (where its weight is
    > 0); frames already subtracted or without a model are left as they are.
    Returns how many were subtracted."""
    done = 0
    for frame in map(Path, frames):
        model = models.get(frame.name)
        if model is None:
            logger.warning(f"background: no model for {frame.name}: left as it is")
            continue
        with fits.open(frame, mode="update") as hdul:
            header = hdul[0].header
            if header.get(SUBTRACTED_KEY):
                logger.warning(f"background: {frame.name} is subtracted already ({SUBTRACTED_KEY} = T): left as it is")
                continue
            data = np.asarray(hdul[0].data, dtype=np.float32)
            background = evaluate(model, data.shape)
            weight = weight_name(frame)
            covered = fits.getdata(weight) > 0 if weight.exists() else np.ones(data.shape, dtype=bool)
            data[covered] -= background[covered]
            hdul[0].data = data
            header[SUBTRACTED_KEY] = (True, "background model subtracted (astroreduce)")
            header["BKGORDER"] = (model.order, "background polynomial order (0 const, 1 linear)")
            for k, c in enumerate(model.coefficients):
                header[f"BKGC{k}"] = (c, "background polynomial coefficient")
            header["BKGRMS"] = (model.rms, "scatter of the block medians about the model")
            header["HISTORY"] = f"background subtracted: {model.describe()}"
        done += 1
        logger.info(f"background: {frame.name} - {model.describe()}")
    return done


# ------------------------------------------------------------ command line


def resampled_frames(paths: list) -> list[Path]:
    """The resampled frames among `paths` (no weight maps), sorted."""
    return sorted(Path(p) for p in paths if str(p).endswith(RESAMPLED_SUFFIX) and not str(p).endswith(WEIGHT_SUFFIX))


def _take_source_mask(frame: Path, out: Path) -> Path | None:
    """The maskfits mask of `frame` (next to it or in the current directory)
    moved to `out`."""
    found = find_mask(frame, [frame.parent, Path.cwd()])
    if found is None:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(found), out)
    return out


def fit_all(frames: list, order: int, source_mask=None) -> dict[str, BackgroundModel]:
    """A model of `order` for every frame, without the window."""
    models = {}
    for frame in frames:
        data, keep, _ = background_pixels(frame, source_mask)
        models[Path(frame).name] = model = fit(block_medians(data, keep), order)
        logger.info(f"background fit: {Path(frame).name} - {model.describe()}")
    return models


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.background", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    mask = commands.add_parser("mask", help="move the maskfits source mask of the first frame to --out")
    mask.add_argument("frame", type=Path)
    mask.add_argument("--out", type=Path, required=True)
    fitting = commands.add_parser("fit", help="fit a background model to every frame (window)")
    fitting.add_argument("frames", nargs="+", type=Path)
    fitting.add_argument("--models", type=Path, required=True, help="models.yaml to write")
    fitting.add_argument("--mask", type=Path, default=None, help="source mask (1 = background)")
    fitting.add_argument("--auto", action="store_true", help=f"no window: accept a model of --order for every frame")
    fitting.add_argument("--order", type=int, default=DEFAULT_ORDER, choices=sorted(ORDERS))
    sub = commands.add_parser("subtract", help="subtract the models of models.yaml from the frames")
    sub.add_argument("frames", nargs="+", type=Path)
    sub.add_argument("--models", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "mask":
        taken = _take_source_mask(args.frame, args.out)
        if taken is None:
            print(f"WARNING: no source mask exported for {args.frame.name}: fitting without one (sigma clipping only)")
        else:
            print(f"source mask -> {taken}")
        return 0

    frames = resampled_frames(args.frames)
    if not frames:
        print("background: no resampled frames (*.resamp.fits)")
        return 1
    if args.command == "fit":
        mask = args.mask if args.mask is not None and args.mask.exists() else None
        if args.auto or os.environ.get(AUTO_ENV) == "1":
            models = fit_all(frames, args.order, mask)
        else:
            from .background_window import run_window

            models = run_window(frames, mask, args.models)
        save_models(args.models, models, mask)
        missing = len(frames) - len(models)
        print(f"background models: {len(models)} of {len(frames)} frames -> {args.models}"
              + (f" ({missing} without a model keep their background)" if missing else ""))
        return 0
    models = load_models(args.models)
    done = subtract(frames, models)
    print(f"background subtracted from {done} of {len(frames)} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
