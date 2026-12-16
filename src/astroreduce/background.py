"""Background models of the resampled frames, and their subtraction.

The Background step of the pipeline (between Resampling and Coadd), on
``resampled/*.resamp.fits``, in one of two modes (``MODES``):

**Per frame** (``frame``), for fields with plenty of empty sky:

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
   order 1 a linear gradient (in any direction: c1 x + c2 y), orders 2 to
   ``MAX_ORDER`` all terms x^i y^j with i + j up to the order (curved
   backgrounds). The accepted models go into
   ``background/models.yaml``. **Refine Mask** there opens maskfits again
   on the masked image with the mask so far blanked (``refine_image``); what
   is masked then is added to the source mask (``merge_masks``) and the
   frames are fitted again.
3. **subtract**: each frame's model is subtracted from it (where its weight
   is > 0), in place; ``BKGSUB = T`` in the header keeps a rerun from
   subtracting it twice.

**Relative to a reference** (``relative``), also for a target that fills the
frame: the frames are matched to each other, not to empty sky.

1. **reference**: the median stack of all resampled frames
   (``background/reference.fits`` and its weight map; pipeline.sh stacks it
   with SWarp, ``coadd.sh --combine MEDIAN``; the ``reference`` command does
   the same median in Python). Or a reference file of another night on the
   same grid (its ``background/reference.fits``), so that the nights match
   each other.
2. **source mask** as above, but drawn on the reference: it only serves the
   reference's own background (step 4).
3. **fit**: a polynomial of the chosen order (the offset) fitted to the
   block medians of ``frame - reference``, over all covered pixels (no
   source mask). The target is in the frame and in the reference alike, so
   it cancels instead of spoiling the fit; there is no separate scale, the
   polynomial takes up whatever differs. Clipped blocks are what does not
   fit (satellites, variable stars).
4. **reference background**: one polynomial fitted to the reference's
   background pixels (source mask 1), once for all frames.
5. **subtract**: ``offset + reference background`` (still a polynomial)
   from each frame: every frame then holds ``target + what is left of the
   reference's background``, backgrounds matched.

The model uses coordinates relative to the frame centre, scaled to -1..1 at
the edges: coefficient 0 is the level at the centre, coefficients 1 and 2 (a
linear gradient) the change from the centre to the right and the top edge;
together a gradient of some strength towards an angle (``BackgroundModel.
slope``; for higher orders the slope at the centre).

Command line (what pipeline.sh runs)::

    python -m astroreduce.background reference --out background/reference.fits resampled/*.resamp.fits
    python -m astroreduce.background mask --out background/source_mask.fits background/reference.fits
    python -m astroreduce.background fit --models background/models.yaml \\
        [--mask background/source_mask.fits] [--reference background/reference.fits] [--auto] \\
        [--maskfits maskfits] resampled/*.resamp.fits
    python -m astroreduce.background subtract --models background/models.yaml resampled/*.resamp.fits

``fit`` without ``--reference`` fits per frame (the source mask then drawn
on the first frame). ``fit --auto`` (or ``ASTROREDUCE_BACKGROUND_AUTO=1``)
accepts a model of ``--order`` for every frame (and ``--ref-order`` for the
reference background) without the window.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

from astropype.hotpixel import WEIGHT_SUFFIX, weight_name
from astropype.logger import logger

from .masking import find_mask

__all__ = [
    "BLOCK", "ORDERS", "MAX_ORDER", "MODES", "AUTO_ENV", "SUBTRACTED_KEY", "BackgroundModel", "Blocks", "source_mask_for",
    "coverage", "background_pixels", "binned", "block_medians", "fit", "fit_relative", "combined", "evaluate",
    "build_reference", "check_grid", "load_reference", "sky_level", "applied_flux_scale", "SKY_KEY", "refine_image", "merge_masks", "relative_blocks", "load_models", "load_reference_background",
    "save_models", "subtract", "resampled_frames", "main",
]

BLOCK = 64  # side of the blocks whose medians are fitted, in pixels
KAPPA = 3.0  # sigma clipping of the block medians
MAX_ORDER = 5
ORDERS = {0: "Constant", 1: "Linear gradient", 2: "Degree 2 (quadratic)", 3: "Degree 3 (cubic)", 4: "Degree 4",
          5: "Degree 5"}  # polynomial order (total degree in x and y) -> its name
DEFAULT_ORDER = 0
MODES = {"relative": "Relative to a reference", "frame": "Per frame"}
DEFAULT_MODE = "relative"
REFERENCE_ROWS = 256  # rows of all frames read at once for the median reference
GRID_KEYS = ("NAXIS1", "NAXIS2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
AUTO_ENV = "ASTROREDUCE_BACKGROUND_AUTO"  # 1: fit accepts every frame without the window
SUBTRACTED_KEY = "BKGSUB"  # header key: the background model is subtracted
SKY_KEY = "BKGSKY"  # header key: the sky at the frame centre, in the raw frame's ADU
FLUX_APPLIED_KEY = "FLXSCAPP"  # the flux scale the resampling applied (astroreduce.resampling)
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
    # relative mode: frame = reference + this polynomial (its offset to the reference); ref_scale is 1
    # (runs before 0.9 also fitted a scale: frame = ref_scale * reference + polynomial)
    ref_scale: float | None = None

    @property
    def relative(self) -> bool:
        return self.ref_scale is not None

    @property
    def level(self) -> float:
        """The background at the frame centre."""
        return self.coefficients[0]

    def slope(self) -> tuple[float, float]:
        """The gradient at the frame centre, per pixel along x and y."""
        if self.order < 1:
            return 0.0, 0.0
        return self.coefficients[1] / self.scale[0], self.coefficients[2] / self.scale[1]

    def gradient(self) -> tuple[float, float]:
        """The gradient at the frame centre as (strength per 1000 px, angle in
        degrees: 0 = towards +x, 90 = towards +y, counterclockwise, 0..360)."""
        gx, gy = self.slope()
        return math.hypot(gx, gy) * 1000, math.degrees(math.atan2(gy, gx)) % 360

    def describe(self) -> str:
        text = f"{ORDERS.get(self.order, f'order {self.order}')}: level {self.level:.3f}"
        if self.order >= 1:
            strength, angle = self.gradient()
            text += (f", {'slope at the centre' if self.order >= 2 else 'gradient'} {strength:.3f} per 1000 px "
                     f"towards {angle:.0f} deg (0 = +x, counterclockwise)")  # ASCII: it goes into FITS HISTORY
        if self.order >= 2:
            text += f", {len(self.coefficients) - 3} higher terms"
        if self.relative:  # models of runs before 0.9 may have a scale
            text = ("reference" if self.ref_scale == 1 else f"scale {self.ref_scale:.4f} x reference") \
                + f" + offset {text}"
        return text

    def to_dict(self) -> dict:
        data = {"order": self.order, "coefficients": [float(c) for c in self.coefficients],
                "center": [float(c) for c in self.center], "scale": [float(s) for s in self.scale],
                "rms": float(self.rms), "nblocks": int(self.nblocks)}
        if self.relative:
            data["ref_scale"] = float(self.ref_scale)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "BackgroundModel":
        ref_scale = data.get("ref_scale")
        return cls(int(data["order"]), [float(c) for c in data["coefficients"]], tuple(data["center"]),
                   tuple(data["scale"]), float(data.get("rms", "nan")), int(data.get("nblocks", 0)),
                   None if ref_scale is None else float(ref_scale))


def _frame_geometry(shape: tuple) -> tuple[tuple[float, float], tuple[float, float]]:
    ny, nx = shape
    center = ((nx - 1) / 2, (ny - 1) / 2)
    scale = (max(center[0], 1.0), max(center[1], 1.0))
    return center, scale


def _design(x: np.ndarray, y: np.ndarray, order: int, center, scale) -> np.ndarray:
    u = (np.asarray(x, float) - center[0]) / scale[0]
    v = (np.asarray(y, float) - center[1]) / scale[1]
    return np.stack([u**i * v**j for i, j in terms(order)], axis=-1)


def evaluate(model: BackgroundModel, shape: tuple, step: int = 1, rows: tuple | None = None) -> np.ndarray:
    """The model on a frame of `shape` (rows, cols); with `step` > 1 at the
    centres of step x step bins (for a binned display); with `rows`
    (start, stop) only those rows (step 1)."""
    ny, nx = shape
    x = np.arange(nx // step) * step + (step - 1) / 2
    y = np.arange(ny // step) * step + (step - 1) / 2 if rows is None else np.arange(*rows, dtype=float)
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
    """Median of the kept pixels in step x step bins (NaN where less than
    half are kept): a small view of a frame with its sources masked. Medians,
    like the fit's block medians: a skewed sky (a bright tail of faint
    sources, low counts) pulls bin means above the sky the fit finds, so a
    right model would leave a residual of means off zero."""
    ny, nx = data.shape
    by, bx = ny // step, nx // step
    cut = np.where(keep, data, np.nan)[: by * step, : bx * step].astype(np.float32, copy=False)
    cut = np.sort(cut.reshape(by, step, bx, step).swapaxes(1, 2).reshape(by, bx, step * step), axis=2)  # NaNs last
    counts = np.isfinite(cut).sum(axis=2)
    low = np.take_along_axis(cut, np.maximum((counts - 1) // 2, 0)[..., None], 2)[..., 0]
    high = np.take_along_axis(cut, np.maximum(counts // 2, 0)[..., None], 2)[..., 0]
    medians = (low + high) / 2
    medians[counts < step * step / 2] = np.nan
    return medians.astype(np.float32)


SAMPLE_POINTS = 1_000_000  # pixels kept for the window's residual median
# maskfits options for drawing the source mask (pipeline.sh and Refine Mask): Gaussian smoothing of
# sigma 10 px and the coolwarm colormap, so faint extended light (halos, nebulae) stands out
SOURCE_MASK_MASKFITS_ARGS = ("-s", "10", "-c", "coolwarm")


def pixel_sample(values: np.ndarray, keep: np.ndarray, points: int = SAMPLE_POINTS) -> tuple:
    """(x, y, value) of an even sample (every n-th) of the kept pixels, at
    most `points`: enough for a residual median without the full frame."""
    index = np.flatnonzero(keep & np.isfinite(values))
    if index.size > points:
        index = index[:: math.ceil(index.size / points)]
    ny, nx = values.shape
    return (index % nx).astype(np.float32), (index // nx).astype(np.float32), values.ravel()[index].astype(np.float32)


def residual_median(model: BackgroundModel, sample: tuple) -> float:
    """Median of (pixel - model) over a pixel_sample: the same robust
    statistic the fit uses (block medians), unlike the mean of a display bin,
    which a skewed sky (faint sources, a bright tail) pulls up."""
    x, y, values = sample
    if values.size == 0:
        return float("nan")
    u = (x - np.float32(model.center[0])) / np.float32(model.scale[0])
    v = (y - np.float32(model.center[1])) / np.float32(model.scale[1])
    residual = values.astype(np.float32).copy()
    for (i, j), c in zip(terms(model.order), model.coefficients):  # term by term: no n x terms matrix
        residual -= np.float32(c) * u**i * v**j
    return float(np.median(residual))


# ------------------------------------------------------------------- fit


@dataclass
class Blocks:
    """Block medians of a frame's background pixels."""

    shape: tuple  # the frame's (rows, cols)
    x: np.ndarray  # block centres, 0-based pixels
    y: np.ndarray
    values: np.ndarray  # median of each block's background pixels
    used: np.ndarray = field(default=None)  # blocks the last fit kept (after clipping)
    reference: np.ndarray | None = None  # relative mode: the reference's median over the same pixels
    size: int = BLOCK  # side of the blocks, in pixels


def _block_cubes(data: np.ndarray, keep: np.ndarray, block: int, by: int, bx: int) -> np.ndarray:
    cut = np.where(keep, data, np.nan)[: by * block, : bx * block]
    return cut.reshape(by, block, bx, block).transpose(0, 2, 1, 3).reshape(by, bx, block * block)


def block_medians(data: np.ndarray, keep: np.ndarray, block: int = BLOCK, reference: np.ndarray | None = None) -> Blocks:
    """Median of the background pixels in every block x block block; blocks
    with less than half of their pixels background are left out. With a
    `reference` (frame of the same shape), also its median over the same
    pixels of each block."""
    ny, nx = data.shape
    by, bx = ny // block, nx // block
    if by == 0 or bx == 0:  # smaller than a block: one block of everything
        block, by, bx = min(ny, nx), 1, 1
    if reference is not None:  # the same pixels in both
        keep = keep & np.isfinite(reference) & np.isfinite(data)
    cubes = _block_cubes(data, keep, block, by, bx)
    counts = np.isfinite(cubes).sum(axis=2)
    good = counts >= block * block / 2
    values = np.full((by, bx), np.nan, dtype=np.float64)
    if good.any():
        values[good] = np.nanmedian(cubes[good], axis=1)
    paired = None
    if reference is not None:
        ref_cubes = _block_cubes(reference, keep, block, by, bx)
        paired = np.full((by, bx), np.nan, dtype=np.float64)
        if good.any():
            paired[good] = np.nanmedian(ref_cubes[good], axis=1)
        paired = paired[good]
    yy, xx = np.mgrid[0:by, 0:bx]
    centres = lambda i: i * block + (block - 1) / 2  # noqa: E731
    return Blocks(data.shape, centres(xx[good]), centres(yy[good]), values[good], reference=paired, size=block)


def _l1_fit(design: np.ndarray, values: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Least absolute deviations (iteratively reweighted least squares): a
    start that outlying blocks (satellite trails, ...) hardly move, unlike a
    least-squares fit, which they can tilt or rescale so far that clipping
    no longer tells them apart."""
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    scale = max(float(np.median(np.abs(values - np.median(values)))), 1e-12)
    for _ in range(iterations):
        weights = 1.0 / np.sqrt(np.maximum(np.abs(values - design @ coefficients), 1e-6 * scale))
        new, *_ = np.linalg.lstsq(design * weights[:, None], values * weights, rcond=None)
        if np.allclose(new, coefficients, rtol=1e-9, atol=1e-9 * scale):
            return new
        coefficients = new
    return coefficients


def _clipped_lstsq(design: np.ndarray, values: np.ndarray, kappa: float, iterations: int):
    """Least squares with iterative kappa-sigma clipping about the median
    residual (sigma from the MAD), the first clipping from a robust (L1)
    fit: coefficients, blocks used, scatter."""
    used = np.ones(len(values), dtype=bool)
    coefficients = np.zeros(design.shape[1])
    rms = float("nan")
    if len(values) > design.shape[1]:
        residual = values - design @ _l1_fit(design, values)
        centre = float(np.median(residual))
        spread = 1.4826 * float(np.median(np.abs(residual - centre)))
        if spread > 0:
            start = np.abs(residual - centre) <= kappa * spread
            if start.sum() >= design.shape[1]:
                used = start
    for _ in range(iterations):
        coefficients, *_ = np.linalg.lstsq(design[used], values[used], rcond=None)
        residual = values - design @ coefficients
        # about the median residual: bright sources pull a first least-squares fit up
        centre = float(np.median(residual[used]))
        rms = 1.4826 * float(np.median(np.abs(residual[used] - centre)))
        if not rms > 0:
            break
        new = np.abs(residual - centre) <= kappa * rms
        if new.sum() < design.shape[1] or np.array_equal(new, used):
            break
        used = new
    return coefficients, used, rms


def fit(blocks: Blocks, order: int, kappa: float = KAPPA, iterations: int = 10) -> BackgroundModel:
    """The polynomial of `order` through the block medians, with iterative
    kappa-sigma clipping about the median residual (sigma from the MAD)."""
    center, scale = _frame_geometry(blocks.shape)
    if len(blocks.values) < len(terms(order)):
        raise ValueError(f"only {len(blocks.values)} background blocks: too few for {ORDERS.get(order, order)}")
    design = _design(blocks.x, blocks.y, order, center, scale)
    coefficients, used, rms = _clipped_lstsq(design, blocks.values, kappa, iterations)
    blocks.used = used
    return BackgroundModel(order, [float(c) for c in coefficients], center, scale, rms, int(used.sum()))


def fit_relative(blocks: Blocks, order: int, kappa: float = KAPPA, iterations: int = 10) -> BackgroundModel:
    """
    A frame against the reference: the polynomial of `order` fitted to the
    block medians of ``frame - reference``, with the clipping of `fit`. The
    model is that offset (``ref_scale`` 1: no separate scale, whatever
    differs between frame and reference is the polynomial's to take up).
    """
    if blocks.reference is None:
        raise ValueError("the blocks have no reference medians")
    center, scale = _frame_geometry(blocks.shape)
    if len(blocks.values) < len(terms(order)):
        raise ValueError(f"only {len(blocks.values)} blocks: too few for {ORDERS.get(order, order)}")
    design = _design(blocks.x, blocks.y, order, center, scale)
    coefficients, used, rms = _clipped_lstsq(design, blocks.values - blocks.reference, kappa, iterations)
    blocks.used = used
    return BackgroundModel(order, [float(c) for c in coefficients], center, scale, rms, int(used.sum()), 1.0)


def applied_flux_scale(header) -> float:
    """The flux scale the resampling multiplied the frame by (1 if none)."""
    scale = header.get(FLUX_APPLIED_KEY, 1.0)
    return float(scale) if isinstance(scale, (int, float)) and scale > 0 else 1.0


def sky_level(model: BackgroundModel, reference_background: BackgroundModel | None = None,
              flux_scale: float = 1.0) -> float | None:
    """
    The sky at the frame centre in the raw frame's ADU: the level of what is
    subtracted (per frame the model; relative ``offset + reference
    background``) divided by the flux scale the resampling applied. With
    the flux scale s, the scaled frame is ``target + s * sky`` and the
    reference ``target + sky_ref``: the offset is ``s * sky - sky_ref``, so
    ``sky = (offset + sky_ref) / s``. None for a relative model without a
    reference background (the offset alone has no absolute level).
    """
    if model.relative and reference_background is None:
        return None
    return combined(model, reference_background).level / flux_scale


def combined(model: BackgroundModel, reference_background: BackgroundModel | None) -> BackgroundModel:
    """
    What is subtracted from a frame: a per-frame model as it is; a relative
    one as ``offset + scale * reference background``, a plain polynomial
    (without a reference background: the offset alone, which matches the
    frame's background to the reference's).
    """
    if not model.relative:
        return model
    if reference_background is None:
        return BackgroundModel(model.order, list(model.coefficients), model.center, model.scale, model.rms,
                               model.nblocks)
    if not (np.allclose(model.center, reference_background.center)
            and np.allclose(model.scale, reference_background.scale)):
        raise ValueError("the frame and the reference are not the same size: resample them again")
    order = max(model.order, reference_background.order)
    coefficients = np.zeros(len(terms(order)))
    coefficients[: len(model.coefficients)] += model.coefficients
    coefficients[: len(reference_background.coefficients)] += model.ref_scale * np.asarray(
        reference_background.coefficients)
    return BackgroundModel(order, [float(c) for c in coefficients], model.center, model.scale, model.rms,
                           model.nblocks)


# -------------------------------------------------------------- reference


def check_grid(reference_header, frame_header, name: str = "the reference"):
    """ValueError unless the reference and the frame share size and WCS (the
    same grid of the resampling)."""
    for key in GRID_KEYS:
        a, b = reference_header.get(key, 0.0), frame_header.get(key, 0.0)
        if not np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12):
            raise ValueError(f"{name} is not on the frames' grid ({key} {a} != {b}): resample with the same "
                             "centre, size and pixel scale")


def build_reference(frames: list, out, rows: int = REFERENCE_ROWS) -> Path:
    """
    The median of the resampled `frames`, pixel by pixel over the frames
    that cover the pixel (weight > 0); NaN where none does. Read a band of
    `rows` rows at a time, so a few frames' worth of memory is enough. All
    frames must cover the same grid (astroreduce.resampling). The pipeline
    stacks the reference with SWarp instead (coadd.sh --combine MEDIAN): the
    same median, faster; this one needs no SWarp.
    """
    frames, out = [Path(f) for f in frames], Path(out)
    headers = [fits.getheader(f) for f in frames]
    shape = (int(headers[0]["NAXIS2"]), int(headers[0]["NAXIS1"]))
    for frame, header in zip(frames, headers):
        if (int(header["NAXIS2"]), int(header["NAXIS1"])) != shape:
            raise ValueError(f"{frame.name} is not the size of {frames[0].name}: not on the full grid "
                             "(resampled before astroreduce 0.2.1?) - run the resampling again")
    reference = _median(frames, shape, rows)
    header = headers[0].copy()
    for key in (SUBTRACTED_KEY, "BKGORDER", "BKGRMS", "BKGMODE", "BKGSCALE", "BKGGRAD", "BKGANGLE", SKY_KEY, "BZERO",
                "BSCALE"):
        header.remove(key, ignore_missing=True, remove_all=True)
    header["NCOMBINE"] = (len(frames), "resampled frames in the median")
    header["HISTORY"] = f"astroreduce background reference: median of {len(frames)} resampled frames"
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(out, reference, header, overwrite=True)
    logger.info(f"background reference: median of {len(frames)} frames -> {out}")
    return out


def _median(frames: list, shape: tuple, rows: int) -> np.ndarray:
    """The pixel-by-pixel median of the covered frames."""
    reference = np.full(shape, np.nan, dtype=np.float32)
    images = [fits.open(f, memmap=True) for f in frames]
    weights = [fits.open(weight_name(f), memmap=True) if weight_name(f).exists() else None for f in frames]
    try:
        for start in range(0, shape[0], rows):
            stop = min(start + rows, shape[0])
            band = np.empty((len(frames), stop - start, shape[1]), dtype=np.float32)
            for k, (image, weight) in enumerate(zip(images, weights)):
                band[k] = image[0].data[start:stop]
                if weight is not None:
                    band[k][weight[0].data[start:stop] <= 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels: no frame covers them
                reference[start:stop] = np.nanmedian(band, axis=0)
    finally:
        for hdul in images + [w for w in weights if w is not None]:
            hdul.close()
    return reference


def load_reference(path, source_mask=None) -> tuple[np.ndarray, np.ndarray, fits.Header]:
    """The reference (NaN where no frame covers it: weight 0 in the weight
    map of a SWarp stack, next to the file a link points to), the pixels for
    its own background (covered, source mask 1) and its header."""
    data, header = fits.getdata(path, header=True)
    data = np.array(data, dtype=np.float32)
    weight = weight_name(Path(path).resolve())
    if weight.exists():
        data[~(fits.getdata(weight) > 0)] = np.nan
    keep = np.isfinite(data)
    if source_mask is not None:
        mask, mask_header = fits.getdata(source_mask, header=True)
        keep &= source_mask_for(mask, mask_header, header)
    return data, keep, header


def relative_blocks(frame, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, Blocks]:
    """A frame's data, its covered pixels and its block medians paired with
    the reference's (all covered pixels: no source mask)."""
    data = np.asarray(fits.getdata(frame), dtype=np.float32)
    if data.shape != reference.shape:
        raise ValueError(f"{Path(frame).name} is not the size of the reference: run the resampling again")
    covered = coverage(frame, data)
    return data, covered, block_medians(data, covered, reference=reference)


# --------------------------------------------------------- models.yaml


def load_models(path) -> dict[str, BackgroundModel]:
    """frame name -> model, from models.yaml ({} if there is none)."""
    path = Path(path)
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return {name: BackgroundModel.from_dict(model) for name, model in (data.get("frames") or {}).items()}


def load_reference_background(path) -> BackgroundModel | None:
    """The reference's background model from models.yaml (relative mode), or None."""
    path = Path(path)
    if not path.exists():
        return None
    model = (yaml.safe_load(path.read_text()) or {}).get("reference_background")
    return BackgroundModel.from_dict(model) if model else None


def save_models(path, models: dict[str, BackgroundModel], source_mask=None, reference=None,
                reference_background: BackgroundModel | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"mode": "relative" if reference else "frame",
            "source_mask": str(source_mask) if source_mask else None, "block": BLOCK}
    if reference:
        data["reference"] = str(reference)
        if Path(reference).is_symlink():  # a reference file of another night, linked
            data["reference_file"] = str(Path(reference).resolve())
        data["reference_background"] = reference_background.to_dict() if reference_background else None
    data["frames"] = {name: model.to_dict() for name, model in sorted(models.items())}
    path.write_text(yaml.safe_dump(data, sort_keys=False))


# --------------------------------------------------------------- subtract


def subtract(frames: list, models: dict[str, BackgroundModel],
             reference_background: BackgroundModel | None = None) -> int:
    """Every frame's model subtracted from it in place (where its weight is
    > 0); frames already subtracted or without a model are left as they are.
    Relative models: their offset plus `reference_background`
    (`combined`). Returns how many were subtracted."""
    done = 0
    for frame in map(Path, frames):
        fitted = models.get(frame.name)
        model = combined(fitted, reference_background) if fitted is not None else None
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
            header["BKGORDER"] = (model.order, "background polynomial degree (0 const, 1 lin.)")
            if model.order >= 1:
                strength, angle = model.gradient()
                header["BKGGRAD"] = (strength, "background gradient at the centre per 1000 px")
                header["BKGANGLE"] = (angle, "[deg] its direction, 0 = +x, counterclockwise")
            for k, c in enumerate(model.coefficients):
                header[f"BKGC{k}"] = (c, "background polynomial coefficient")
            header["BKGRMS"] = (model.rms, "scatter of the block medians about the model")
            sky = sky_level(fitted, reference_background, applied_flux_scale(header))
            if sky is not None:
                header[SKY_KEY] = (sky, "[ADU] sky at the centre, raw frame (/ FLXSCAPP)")
            header["BKGMODE"] = ("relative" if fitted.relative else "frame", "background fitted per frame or relative")
            if fitted.relative and fitted.ref_scale != 1:  # models of runs before 0.9
                header["BKGSCALE"] = (fitted.ref_scale, "frame / reference scale of the relative fit")
            header["HISTORY"] = f"background subtracted: {model.describe()}"
            if fitted.relative:
                header["HISTORY"] = f"relative fit: {fitted.describe()}"
        done += 1
        logger.info(f"background: {frame.name} - {model.describe()}"
                    + (f" (scale {fitted.ref_scale:.4f})" if fitted.relative and fitted.ref_scale != 1 else "")
                    + (f", sky {sky:.2f} ADU at the centre (raw frame)" if sky is not None else ""))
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


def refine_image(image, source_mask, out) -> Path:
    """For Refine Mask: the image the source mask was drawn on (reference or
    first frame) with the masked and uncovered pixels NaN, written to `out`.
    In maskfits only what is still unmasked then shows (and automask works
    on just that)."""
    data, keep, header = load_reference(image, source_mask)
    data[~keep] = np.nan
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = header.copy()
    header["HISTORY"] = "astroreduce Refine Mask: the source mask so far is NaN"
    fits.writeto(out, data, header, overwrite=True)
    return out


def merge_masks(image, source_mask, new_mask, out) -> int:
    """The source mask so far (None: nothing masked) and a mask drawn on
    top of it (maskfits export of `refine_image`, 1 = background) combined:
    a pixel is background only if both say so. Written to `out` on the grid
    of `image`; returns the number of pixels newly masked."""
    header = fits.getheader(image)
    shape = (int(header["NAXIS2"]), int(header["NAXIS1"]))
    old = np.ones(shape, bool)
    if source_mask is not None and Path(source_mask).exists():
        mask, mask_header = fits.getdata(source_mask, header=True)
        old = source_mask_for(mask, mask_header, header)
    new = fits.getdata(new_mask)
    if new.shape != shape:
        raise ValueError(f"the refined mask is {new.shape[1]} x {new.shape[0]} px, the image {shape[1]} x {shape[0]}")
    keep = old & (new > 0)
    grid = fits.Header()
    for key in GRID_KEYS + ("CTYPE1", "CTYPE2"):
        if key in header and not key.startswith("NAXIS"):
            grid[key] = header[key]
    grid["OBJECT"] = "MASK"
    grid["HISTORY"] = "astroreduce source mask (1 = background, 0 = source), refined"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(out, keep.astype(np.uint8), grid, overwrite=True)
    return int((old & ~keep).sum())


def fit_all(frames: list, order: int, source_mask=None) -> dict[str, BackgroundModel]:
    """A model of `order` for every frame, without the window."""
    models = {}
    for frame in frames:
        data, keep, _ = background_pixels(frame, source_mask)
        models[Path(frame).name] = model = fit(block_medians(data, keep), order)
        logger.info(f"background fit: {Path(frame).name} - {model.describe()}")
    return models


def fit_all_relative(frames: list, reference, order: int, ref_order: int,
                     source_mask=None) -> tuple[dict[str, BackgroundModel], BackgroundModel]:
    """Relative models of `order` for every frame and the reference's
    background of `ref_order`, without the window."""
    data, keep, header = load_reference(reference, source_mask)
    check_grid(header, fits.getheader(frames[0]), f"the reference {Path(reference).name}")
    try:
        reference_background = fit(block_medians(data, keep), ref_order)
        logger.info(f"background reference: {reference_background.describe()}")
    except ValueError as exc:
        reference_background = None
        logger.warning(f"background reference: no fit ({exc}) - the frames only get matched to the reference")
    models = {}
    for frame in frames:
        *_, blocks = relative_blocks(frame, data)
        models[Path(frame).name] = model = fit_relative(blocks, order)
        logger.info(f"background fit: {Path(frame).name} - {model.describe()}")
    return models, reference_background


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.background", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference", help="the median of the resampled frames (relative mode)")
    ref.add_argument("frames", nargs="+", type=Path)
    ref.add_argument("--out", type=Path, required=True)
    mask = commands.add_parser("mask", help="move the maskfits source mask of the frame (or reference) to --out")
    mask.add_argument("frame", type=Path)
    mask.add_argument("--out", type=Path, required=True)
    fitting = commands.add_parser("fit", help="fit a background model to every frame (window)")
    fitting.add_argument("frames", nargs="+", type=Path)
    fitting.add_argument("--models", type=Path, required=True, help="models.yaml to write")
    fitting.add_argument("--mask", type=Path, default=None, help="source mask (1 = background)")
    fitting.add_argument("--auto", action="store_true", help=f"no window: accept a model of --order for every frame")
    fitting.add_argument("--order", type=int, default=DEFAULT_ORDER, choices=sorted(ORDERS))
    fitting.add_argument("--reference", type=Path, default=None,
                         help="relative mode: fit every frame against this reference (median of the frames)")
    fitting.add_argument("--ref-order", type=int, default=DEFAULT_ORDER, choices=sorted(ORDERS),
                         help="--auto: order of the reference's background")
    fitting.add_argument("--maskfits", default="maskfits", help="maskfits command, for Refine Mask in the window")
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
    if args.command == "reference":
        try:
            build_reference(frames, args.out)
        except ValueError as exc:
            print(f"ERROR background: {exc}")
            return 1
        print(f"background reference: median of {len(frames)} frames -> {args.out}")
        return 0
    if args.command == "fit":
        mask = args.mask if args.mask is not None and args.mask.exists() else None
        reference_background = None
        try:
            if args.auto or os.environ.get(AUTO_ENV) == "1":
                if args.reference is not None:
                    models, reference_background = fit_all_relative(frames, args.reference, args.order,
                                                                    args.ref_order, mask)
                else:
                    models = fit_all(frames, args.order, mask)
            else:
                from .background_window import run_window

                models, reference_background, mask = run_window(frames, mask, args.models, args.reference,
                                                                 maskfits=args.maskfits)
        except ValueError as exc:
            print(f"ERROR background: {exc}")
            return 1
        save_models(args.models, models, mask, args.reference, reference_background)
        missing = len(frames) - len(models)
        print(f"background models: {len(models)} of {len(frames)} frames -> {args.models}"
              + (f" ({missing} without a model keep their background)" if missing else ""))
        return 0
    models = load_models(args.models)
    done = subtract(frames, models, load_reference_background(args.models))
    print(f"background subtracted from {done} of {len(frames)} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
