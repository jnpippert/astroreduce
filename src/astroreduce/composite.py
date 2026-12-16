"""Colour composites of three coadds with the asinh scheme of Lupton et al.
(2004, PASP 116, 133), as the surveys make theirs (SDSS; astropy's
make_lupton_rgb).

1. **One grid.** The three images (red, green, blue: the longest wavelength
   red) must cover the same pixels.
   - ``align=False`` (the dialog's Load): taken pixel for pixel, as they are -
     coadds resampled onto the same grid (Resampling: same RA, Dec and
     size). They must be the same size; how far their pixels are apart at
     most (from the WCS) is reported: runs differ by a hair in pixel scale
     (each run's is the median of its frames: e.g. 0.005 %, 0.25 px at the
     edges, 0 in the middle).
   - ``align=True`` (Load + Align): every image not exactly on the red
     image's grid (to 0.05 px) is put onto it with SWarp: its header as the
     output ``.head``, their weight maps as weights, no background
     subtraction. For coadds on other grids (other size or centre).
2. **Sky and noise.** Per channel, the sky (median, 3-sigma clipped) is
   subtracted and the noise sigma measured, on up to a million pixels with
   data (finite, weight > 0). Small holes in one channel (pixels of weight 0
   inside its coverage: hot pixels, masked trails) are filled with the mean
   of their 5 x 5 neighbours, so they do not turn into black or coloured
   dots - before regridding, where the resampling kernel would widen a
   1 px hole to about 6 px; pixels still without data in any of the three
   are black.
3. **Balance.** ``noise``: each channel divided by its sigma, so the sky noise
   is neutral grey and narrow-band channels of very different depth are
   comparable; ``none``: as they are (fluxes on one scale, e.g. calibrated).
   Times a weight per channel. Then everything is in units of the noise of
   the intensity I = (R + G + B) / 3, so the black point and the stretch are
   given in sigma.
4. **Lupton asinh.** I is stretched, f(I) = asinh(Q I / stretch) / Q (linear
   up to about stretch / Q, logarithmic above), and every channel multiplied
   by the same f(I) / I: a pixel's colour (the ratios R:G:B) stays as it is,
   at any brightness. Where a channel goes above 1, all three are divided by
   the largest, so bright stars keep their colour instead of burning white.
   White is where asinh(Q I / stretch) = Q, i.e. I = stretch sinh(Q) / Q.
5. **Files.** ``<name>.png`` (8 bit) and ``<name>.tif`` (16 bit RGB, ZIP
   compressed, for Photoshop); the settings are in the PNG's Description
   text and the TIFF's ImageDescription. FITS rows go from the bottom up:
   the images are flipped, so north is up as in DS9.

Command line::

    python -m astroreduce.composite R.fits G.fits B.fits -o m97_HOS.png [--black -1 --stretch 30 -q 8]
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from astropype.hotpixel import weight_name

__all__ = ["CompositeError", "Settings", "Channels", "grid_offset", "same_grid", "regrid", "load", "grid_note",
           "fill_holes",
           "sky_noise",
           "factors",
           "lupton", "render", "preview", "write_png", "write_tiff16", "make", "main"]

ASTROMATIC = Path(__file__).resolve().parent / "astromatic"
GRID_TOLERANCE = 0.05  # px: Load + Align leaves an image alone if no pixel is further off
SAMPLE_POINTS = 1_000_000  # pixels for the sky and noise of a channel
CHUNK_ROWS = 512  # rows rendered at a time (memory)
HOLE_SIZE = 5  # px: holes filled from this neighbourhood, if at least half of it has data
PREVIEW_SIZE = 1600  # the preview's longest side, at most
BALANCES = ("noise", "none")
CHANNELS = ("red", "green", "blue")


class CompositeError(RuntimeError):
    """Images that cannot be made into a colour composite."""


@dataclass
class Settings:
    black: float = -1.0  # black point, sigma of I (below the sky: the sky noise stays visible)
    stretch: float = 30.0  # sigma of I: linear up to about stretch / q
    q: float = 8.0  # asinh softening: how far the bright end is compressed
    balance: str = "noise"
    weights: tuple = (1.0, 1.0, 1.0)

    def describe(self) -> str:
        weights = ", ".join(f"{w:g}" for w in self.weights)
        return (f"Lupton asinh: black {self.black:g} sigma, stretch {self.stretch:g} sigma, Q {self.q:g}, "
                f"balance {self.balance}, weights {weights}")


@dataclass
class Channels:
    """The three images on one grid, sky subtracted (NaN where any has no data)."""
    paths: list
    data: list  # float32 arrays, sky subtracted
    valid: np.ndarray  # all three have data
    sky: list
    sigma: list
    names: list  # FILTER of each
    header: fits.Header  # the grid (the red image's)
    regridded: list = field(default_factory=list)  # the names of those put onto the grid
    offsets: list = field(default_factory=list)  # px: each image's largest offset to the red's grid (None: no WCS)

    @property
    def shape(self) -> tuple:
        return self.data[0].shape


# ------------------------------------------------------------------ grid

def _wcs(header) -> WCS:
    from astropy.wcs import FITSFixedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header).celestial


def grid_offset(header, reference) -> float | None:
    """How far (px) the pixels of the image of ``header`` are, at most, from
    the same pixels of ``reference`` (checked on a 9 x 9 lattice); None if
    the sizes differ or either has no usable WCS."""
    if (header.get("NAXIS1"), header.get("NAXIS2")) != (reference.get("NAXIS1"), reference.get("NAXIS2")):
        return None
    nx, ny = reference["NAXIS1"], reference["NAXIS2"]
    x, y = np.meshgrid(np.linspace(0, nx - 1, 9), np.linspace(0, ny - 1, 9))
    try:
        world = _wcs(reference).pixel_to_world_values(x.ravel(), y.ravel())
        back = _wcs(header).world_to_pixel_values(*world)
    except Exception:  # noqa: BLE001 - no usable WCS
        return None
    offset = float(np.max(np.hypot(back[0] - x.ravel(), back[1] - y.ravel())))
    return offset if np.isfinite(offset) else None


def same_grid(header, reference, tolerance: float = GRID_TOLERANCE) -> bool:
    """Is the image of ``header`` on the grid of ``reference``: same size and
    every pixel at most ``tolerance`` px off (taken pixel for pixel)?"""
    offset = grid_offset(header, reference)
    return offset is not None and offset <= tolerance


def grid_header(reference) -> fits.Header:
    """The output header SWarp reads (``<image>.head``): size and WCS of ``reference``."""
    head = fits.Header()
    head["NAXIS"] = 2
    head["NAXIS1"], head["NAXIS2"] = reference["NAXIS1"], reference["NAXIS2"]
    head.extend(_wcs(reference).to_header(relax=True), update=True)
    return head


def regrid(path, reference, workdir, swarp: str = "swarp", nthreads: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The image ``path`` on the grid of ``reference`` (a header) with SWarp,
    in ``workdir``: (data, valid). Its weight map (``<image>.weight.fits``)
    gives the weights."""
    path, workdir = Path(path).resolve(), Path(workdir).resolve()
    exe = shutil.which(swarp)
    if exe is None:
        raise CompositeError(f"SWarp not found ({swarp}): needed to put {path.name} onto the grid")
    name = f"{path.stem}.grid"
    grid_header(reference).totextfile(str(workdir / f"{name}.head"), endcard=True, overwrite=True)
    command = [exe, str(path), "-c", str(ASTROMATIC / "swarp.conf"),
               "-IMAGEOUT_NAME", f"{name}.fits", "-WEIGHTOUT_NAME", f"{name}.weight.fits",
               "-RESAMPLE", "Y", "-RESAMPLE_DIR", str(workdir), "-VMEM_DIR", str(workdir),
               "-SUBTRACT_BACK", "N", "-FSCALASTRO_TYPE", "NONE", "-COMBINE_TYPE", "WEIGHTED",
               "-DELETE_TMPFILES", "Y", "-WRITE_XML", "N", "-NTHREADS", str(nthreads),
               "-COPY_KEYWORDS", "OBJECT,FILTER"]
    weight = weight_name(path)
    if weight.exists():
        command += ["-WEIGHT_TYPE", "MAP_WEIGHT", "-WEIGHT_IMAGE", str(weight)]
    else:
        command += ["-WEIGHT_TYPE", "NONE"]
    result = subprocess.run(command, cwd=workdir, capture_output=True, text=True)
    out = workdir / f"{name}.fits"
    if result.returncode != 0 or not out.exists():
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-5:])
        raise CompositeError(f"SWarp could not put {path.name} onto the grid:\n{tail}")
    data = fits.getdata(out).astype(np.float32)
    if data.shape != (reference["NAXIS2"], reference["NAXIS1"]):
        raise CompositeError(f"SWarp put {path.name} onto a {data.shape[1]} x {data.shape[0]} grid, "
                             f"not {reference['NAXIS1']} x {reference['NAXIS2']}")
    valid = np.isfinite(data)
    out_weight = workdir / f"{name}.weight.fits"
    if out_weight.exists():
        valid &= fits.getdata(out_weight) > 0
    for leftover in (out, out_weight, workdir / f"{name}.head"):
        leftover.unlink(missing_ok=True)
    return data, valid


def _read(path) -> tuple[np.ndarray, np.ndarray, fits.Header]:
    """An image, where it has data (finite, weight > 0 if it has a weight map), its header."""
    data, header = fits.getdata(path, header=True)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise CompositeError(f"{Path(path).name}: not a 2-d image")
    valid = np.isfinite(data)
    weight = weight_name(path)
    if weight.exists():
        weights = fits.getdata(weight)
        if weights.shape == data.shape:
            valid &= weights > 0
    return data, valid, header


# ------------------------------------------------------------ statistics

def fill_holes(data: np.ndarray, valid: np.ndarray, size: int = HOLE_SIZE) -> np.ndarray:
    """Pixels without data whose size x size neighbourhood mostly has data
    get the mean of those, in place; returns where there is data now."""
    from scipy.ndimage import uniform_filter

    if valid.all():
        return valid
    weight = uniform_filter(valid.astype(np.float32), size, mode="constant")
    fill = ~valid & (weight >= 0.5)
    if fill.any():
        mean = uniform_filter(np.where(valid, data, 0).astype(np.float32), size, mode="constant")
        data[fill] = mean[fill] / weight[fill]
    return valid | fill


def sky_noise(data: np.ndarray, valid: np.ndarray, points: int = SAMPLE_POINTS) -> tuple[float, float]:
    """Sky (median) and noise (1.4826 MAD) of the pixels with data, 3-sigma clipped."""
    values = data[valid]
    if values.size == 0:
        raise CompositeError("an image without any data")
    values = values[:: max(1, values.size // points)].astype(np.float64)
    for _ in range(10):
        sky = float(np.median(values))
        sigma = 1.4826 * float(np.median(np.abs(values - sky)))
        if sigma <= 0:
            break
        kept = values[np.abs(values - sky) < 3 * sigma]
        if kept.size == values.size:
            break
        values = kept
    if not sigma > 0:
        sigma = float(np.std(values)) or 1.0
    return sky, sigma


def load(paths, align: bool = False, workdir=None, swarp: str = "swarp", log=print) -> Channels:
    """The three images (red, green, blue), sky subtracted: as they are
    (same size), or with ``align`` put onto the red one's grid with SWarp
    where they are not on it."""
    paths = [Path(p) for p in paths]
    if len(paths) != 3:
        raise CompositeError("three images: red, green, blue")
    data0, valid, header = _read(paths[0])
    valid = fill_holes(data0, valid)
    data, names, regridded, offsets = [data0], [header.get("FILTER") or paths[0].stem], [], [0.0]
    with tempfile.TemporaryDirectory(prefix="composite_", dir=workdir) as tmp:
        for path in paths[1:]:
            channel, channel_valid, channel_header = _read(path)
            names.append(channel_header.get("FILTER") or path.stem)
            channel_valid = fill_holes(channel, channel_valid)
            offset = grid_offset(channel_header, header)
            if not align:
                if channel.shape != data0.shape:
                    raise CompositeError(f"{path.name} is {channel.shape[1]} x {channel.shape[0]} px, "
                                         f"{paths[0].name} {data0.shape[1]} x {data0.shape[0]}: "
                                         f"not on one grid - use Load + Align")
                offsets.append(offset)
            elif offset is not None and offset <= GRID_TOLERANCE:
                offsets.append(offset)
            else:
                log(f"{path.name}: onto the grid of {paths[0].name} (SWarp) ...")
                # the filled image, with its coverage as weights, is what SWarp resamples
                filled = Path(tmp) / f"{path.stem}.fits"
                fits.writeto(filled, channel, channel_header, overwrite=True)
                fits.writeto(weight_name(filled), channel_valid.astype(np.float32), overwrite=True)
                del channel, channel_valid
                channel, channel_valid = regrid(filled, header, tmp, swarp=swarp)
                filled.unlink()
                weight_name(filled).unlink()
                regridded.append(path.name)
                offsets.append(0.0)
            data.append(channel)
            valid &= channel_valid
    if not valid.any():
        raise CompositeError("the three images do not overlap")
    skies, sigmas = [], []
    for channel in data:
        sky, sigma = sky_noise(channel, valid)
        channel -= np.float32(sky)
        channel[~valid] = np.nan
        skies.append(sky)
        sigmas.append(sigma)
    return Channels(paths, data, valid, skies, sigmas, names, header, regridded, offsets)


def grid_note(channels: Channels) -> str:
    """How the three images came onto one grid, in one line."""
    first = channels.paths[0].name
    if channels.regridded:
        return f"put onto the grid of {first} with SWarp: {', '.join(channels.regridded)}"
    known = [o for o in channels.offsets if o is not None]
    if len(known) < len(channels.offsets):
        return "taken pixel for pixel (no WCS to compare the grids)"
    return f"taken pixel for pixel: at most {max(known):.2f} px apart (WCS)"


def factors(sigmas, settings: Settings) -> np.ndarray:
    """The channels' multipliers: balance and weights, in units where the
    noise of I = (R + G + B) / 3 is 1."""
    if settings.balance not in BALANCES:
        raise CompositeError(f"balance {settings.balance!r}: one of {', '.join(BALANCES)}")
    sigmas = np.asarray(sigmas, dtype=np.float64)
    scale = np.asarray(settings.weights, dtype=np.float64)
    if settings.balance == "noise":
        scale = scale / sigmas
    noise = float(np.sqrt(np.sum((scale * sigmas) ** 2)) / 3)
    return scale / (noise if noise > 0 else 1.0)


# ----------------------------------------------------------------- stretch

def lupton(red, green, blue, black: float, stretch: float, q: float) -> np.ndarray:
    """RGB in 0..1 (rows x columns x 3, float32): the Lupton asinh stretch of
    the intensity, the same factor for all three channels (colours kept),
    scaled down together where one goes above 1. NaN: black."""
    rgb = np.stack([red, green, blue], axis=-1).astype(np.float32) - np.float32(black)
    rgb = np.nan_to_num(rgb, nan=0.0)
    intensity = rgb.sum(axis=-1) / 3
    q = max(float(q), 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(intensity > 0, np.arcsinh(q * intensity / stretch) / q / intensity, 0.0).astype(np.float32)
    rgb *= gain[..., None]
    np.clip(rgb, 0, None, out=rgb)
    peak = rgb.max(axis=-1)
    over = peak > 1
    rgb[over] /= peak[over][:, None]
    return rgb


def render(channels: Channels, settings: Settings) -> np.ndarray:
    """The full image as 16-bit levels (uint16, rows x columns x 3), top row
    first (FITS rows flipped); rendered a few rows at a time (memory)."""
    scale = factors(channels.sigma, settings)
    ny, nx = channels.shape
    out = np.empty((ny, nx, 3), dtype=np.uint16)
    for start in range(0, ny, CHUNK_ROWS):
        rows = slice(start, min(start + CHUNK_ROWS, ny))
        rgb = lupton(*(c[rows] * np.float32(s) for c, s in zip(channels.data, scale)),
                     settings.black, settings.stretch, settings.q)
        out[ny - rows.stop: ny - rows.start] = to_levels(rgb, 65535)[::-1]
    return out


def binned(channels: Channels, size: int = PREVIEW_SIZE) -> tuple[list, int]:
    """The channels as means of n x n blocks (longest side at most ``size``), and n."""
    ny, nx = channels.shape
    step = max(1, int(np.ceil(max(ny, nx) / size)))
    by, bx = ny // step, nx // step
    out = []
    for channel in channels.data:
        blocks = channel[: by * step, : bx * step].reshape(by, step, bx, step)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # blocks without data: NaN
            out.append(np.nanmean(blocks, axis=(1, 3)).astype(np.float32))
    return out, step


def preview(blocks: list, sigmas, settings: Settings) -> np.ndarray:
    """RGB 0..1 of binned channels (binned()), top row first: a quick look
    with the full image's sigma (binned, the noise looks smoother)."""
    scale = factors(sigmas, settings)
    rgb = lupton(*(b * np.float32(s) for b, s in zip(blocks, scale)), settings.black, settings.stretch, settings.q)
    return rgb[::-1]


def cutout(channels: Channels, settings: Settings, x0: int, y0: int, x1: int, y1: int,
           factor: int = 1) -> np.ndarray:
    """RGB 0..1 of a part of the full image, top row first, for zooming in:
    columns x0..x1 and rows y0..y1 counted from the top (as shown, north up),
    as means of factor x factor blocks (pixels without data left out; partial
    blocks at the right and bottom dropped)."""
    ny, nx = channels.shape
    x0, x1 = max(0, int(x0)), min(nx, int(x1))
    y0, y1 = max(0, int(y0)), min(ny, int(y1))
    factor = max(1, int(factor))
    h, w = (y1 - y0) // factor, (x1 - x0) // factor
    if h <= 0 or w <= 0:
        return np.zeros((0, 0, 3), dtype=np.float32)
    rows = slice(ny - y0 - h * factor, ny - y0)  # FITS rows: bottom first
    cols = slice(x0, x0 + w * factor)
    parts = []
    for channel, scale in zip(channels.data, factors(channels.sigma, settings)):
        crop = channel[rows, cols]
        if factor > 1:
            valid = np.isfinite(crop)
            total = np.where(valid, crop, np.float32(0)).reshape(h, factor, w, factor).sum(axis=(1, 3))
            count = valid.reshape(h, factor, w, factor).sum(axis=(1, 3))
            with np.errstate(divide="ignore", invalid="ignore"):
                crop = (total / count).astype(np.float32)  # no data in the block: NaN (black)
        parts.append(crop * np.float32(scale))
    return lupton(*parts, settings.black, settings.stretch, settings.q)[::-1]


# ------------------------------------------------------------------ files

def to_levels(rgb: np.ndarray, levels: int) -> np.ndarray:
    """RGB 0..1 as 8-bit (levels 255) or 16-bit (65535) integers; 16-bit
    integers as 8-bit (levels 255)."""
    if rgb.dtype == np.uint16:
        if levels == 65535:
            return rgb
        return ((rgb.astype(np.uint32) + 128) // 257).astype(np.uint8)
    dtype = np.uint8 if levels == 255 else np.uint16
    return np.clip(np.rint(rgb * np.float32(levels)), 0, levels).astype(dtype)


def write_png(rgb: np.ndarray, path, description: str = "") -> Path:
    """An 8-bit PNG of RGB 0..1 (float) or 16-bit levels (uint16)."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    if description:
        info.add_text("Description", description)
    image = np.empty(rgb.shape, dtype=np.uint8)
    for start in range(0, rgb.shape[0], CHUNK_ROWS):
        image[start: start + CHUNK_ROWS] = to_levels(rgb[start: start + CHUNK_ROWS], 255)
    Image.fromarray(image, mode="RGB").save(path, pnginfo=info)
    return Path(path)


def write_tiff16(rgb: np.ndarray, path, description: str = "", rows_per_strip: int = 64) -> Path:
    """A 16-bit RGB TIFF of RGB 0..1 (float) or 16-bit levels (uint16):
    baseline, little-endian, ZIP compressed strips with horizontal
    differencing, which Photoshop reads (Pillow cannot write one). The strips
    are written as they are compressed, the directory (IFD) after them."""
    height, width, _ = rgb.shape
    text = (description or "astroreduce colour composite").encode("ascii", "replace") + b"\0"
    software = b"astroreduce\0"
    path = Path(path)
    with open(path, "wb") as f:
        f.write(b"II*\0" + b"\0\0\0\0")  # the IFD's offset: filled in at the end
        strip_offsets, counts = [], []
        for start in range(0, height, rows_per_strip):
            block = to_levels(rgb[start: start + rows_per_strip], 65535).astype("<u2")
            diff = block.copy()  # predictor 2: each sample minus the one to its left (same channel), mod 2**16
            diff[:, 1:] = block[:, 1:] - block[:, :-1]
            strip = zlib.compress(diff.tobytes(), 6)
            strip_offsets.append(f.tell())
            counts.append(len(strip))
            f.write(strip)
        if f.tell() % 2:
            f.write(b"\0")
        nstrips = len(counts)
        SHORT, LONG, ASCII = 3, 4, 2
        entries = [(256, LONG, 1, width), (257, LONG, 1, height),
                   (258, SHORT, 3, struct.pack("<3H", 16, 16, 16)), (259, SHORT, 1, 8), (262, SHORT, 1, 2),
                   (270, ASCII, len(text), text), (273, LONG, nstrips, struct.pack(f"<{nstrips}I", *strip_offsets)),
                   (277, SHORT, 1, 3), (278, LONG, 1, rows_per_strip),
                   (279, LONG, nstrips, struct.pack(f"<{nstrips}I", *counts)), (284, SHORT, 1, 1),
                   (305, ASCII, len(software), software), (317, SHORT, 1, 2)]
        # values longer than 4 bytes go before the IFD, word aligned
        fields = []
        for tag, kind, count, value in entries:
            if isinstance(value, bytes) and len(value) > 4:
                offset = f.tell()
                f.write(value + (b"\0" if len(value) % 2 else b""))
                fields.append(struct.pack("<I", offset))
            elif isinstance(value, bytes):
                fields.append(value.ljust(4, b"\0"))
            elif kind == SHORT:
                fields.append(struct.pack("<HH", value, 0))
            else:
                fields.append(struct.pack("<I", value))
        ifd_offset = f.tell()
        if ifd_offset >= 2 ** 32:
            raise CompositeError("the image is too large for a TIFF (4 GB)")
        f.write(struct.pack("<H", len(entries)))
        for (tag, kind, count, _), value in zip(entries, fields):
            f.write(struct.pack("<HHI", tag, kind, count) + value)
        f.write(struct.pack("<I", 0))
        f.seek(4)
        f.write(struct.pack("<I", ifd_offset))
    return path


def make(channels: Channels, out, settings: Settings) -> tuple[Path, Path]:
    """``<out>.png`` and ``<out>.tif`` of the channels."""
    out = Path(out)
    rgb = render(channels, settings)
    names = " / ".join(f"{c}: {n} ({p.name})" for c, n, p in zip(CHANNELS, channels.names, channels.paths))
    description = f"astroreduce colour composite. {names}. {settings.describe()}"
    png = write_png(rgb, out.with_suffix(".png"), description)
    tif = write_tiff16(rgb, out.with_suffix(".tif"), description)
    return png, tif


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astroreduce.composite", description=__doc__.split("\n\n")[0])
    parser.add_argument("images", nargs=3, type=Path, help="red, green and blue image (e.g. coadds)")
    parser.add_argument("-o", "--out", type=Path, required=True, help="output name (.png and .tif are written)")
    defaults = Settings()
    parser.add_argument("--black", type=float, default=defaults.black, help="black point, sigma (default %(default)s)")
    parser.add_argument("--stretch", type=float, default=defaults.stretch, help="sigma (default %(default)s)")
    parser.add_argument("-q", type=float, default=defaults.q, help="asinh softening (default %(default)s)")
    parser.add_argument("--balance", choices=BALANCES, default=defaults.balance)
    parser.add_argument("--weights", type=float, nargs=3, default=list(defaults.weights), metavar=("R", "G", "B"))
    parser.add_argument("--align", action="store_true",
                        help="put images not on the red one's grid onto it with SWarp (default: pixel for pixel)")
    parser.add_argument("--swarp", default="swarp", help="SWarp, for --align")
    args = parser.parse_args(argv)
    settings = Settings(args.black, args.stretch, args.q, args.balance, tuple(args.weights))
    try:
        channels = load(args.images, align=args.align, workdir=args.out.resolve().parent, swarp=args.swarp)
        print(grid_note(channels))
        for color, name, sky, sigma in zip(CHANNELS, channels.names, channels.sky, channels.sigma):
            print(f"{color:5s} {name}: sky {sky:.4g}, noise {sigma:.4g}")
        png, tif = make(channels, args.out, settings)
    except (CompositeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"{png}\n{tif}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
