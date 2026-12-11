"""Loading FITS images and computing display stretch levels.

Ported from fitsedit's imagedata.py (toolkit-agnostic, no GUI dependency),
dropping the mask field astroreduce doesn't need.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.visualization import AsinhStretch, LinearStretch, LogStretch, ZScaleInterval
from astropy.wcs import WCS, FITSFixedWarning

# Display stretch functions (map cut-normalized [0, 1] values through a non-linear
# curve before colormapping), independent of the cut levels themselves. astropy's
# LogStretch default (a=1000) is tuned for raw high-dynamic-range data and badly
# washes out a zscale-normalized [0, 1] range (background ends up ~85% gray); a=2
# still compresses bright sources and lifts faint signal, without blowing out the
# background.
STRETCHES = {
    "linear": LinearStretch(),
    "log": LogStretch(a=2),
    "asinh": AsinhStretch(a=0.1),
}
# "stf" is N.I.N.A.'s auto-stretch midtones transfer function; it needs a
# per-image midtone balance, so it is applied via mtf() rather than STRETCHES.
STF = "stf"
STRETCH_NAMES = [STF, "linear", "log", "asinh"]
STRETCH_LABELS = {STF: "Auto", "linear": "Linear", "log": "Log", "asinh": "Asinh"}


@dataclass
class FitsImage:
    """data is in "working" orientation: transposed once at load time if the
    original was portrait (taller than wide), so the longer side displays
    horizontally. header/wcs always describe the ORIGINAL (untransposed) file -
    rotated tells callers a transpose is needed to translate between the two
    (WCS lookups).
    """

    path: str
    data: np.ndarray
    header: "fits.Header"
    wcs: WCS | None = None
    rotated: bool = False


def load_fits_image(path: str) -> FitsImage:
    with fits.open(path) as hdul:
        hdu = None
        for candidate in hdul:
            if candidate.data is not None and candidate.data.ndim >= 2:
                hdu = candidate
                break
        if hdu is None:
            raise ValueError(f"No 2D image data found in {path}")

        data = np.asarray(hdu.data)
        if data.ndim > 2:
            data = data[tuple([0] * (data.ndim - 2))]
        header = hdu.header.copy()

        wcs: WCS | None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FITSFixedWarning)
                candidate_wcs = WCS(header)
            wcs = candidate_wcs if candidate_wcs.has_celestial else None
        except Exception:
            wcs = None

    data = data.astype(np.float64)
    ny, nx = data.shape
    rotated = ny > nx
    if rotated:
        data = np.ascontiguousarray(data.T)

    return FitsImage(path=path, data=data, header=header, wcs=wcs, rotated=rotated)


def minmax_cuts(data: np.ndarray) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def zscale_cuts(data: np.ndarray) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = ZScaleInterval().get_limits(finite)
    lo, hi = float(lo), float(hi)
    return (lo, hi) if hi > lo else minmax_cuts(data)


# ds9-style percentile cut presets: e.g. "99.5%" shows the middle 99.5% of pixel
# values, symmetrically excluding (100-p)/2 from each tail.
PERCENTILE_PRESETS = [99.5, 99.0, 98.0, 95.0, 90.0]


def percentile_cuts(data: np.ndarray, percent: float) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return 0.0, 1.0
    tail = (100.0 - percent) / 2.0
    lo, hi = np.percentile(finite, [tail, 100.0 - tail])
    lo, hi = float(lo), float(hi)
    return (lo, hi) if hi > lo else minmax_cuts(data)


# ----------------------------------------------------- N.I.N.A. auto-stretch
#
# N.I.N.A.'s default preview stretch is the PixInsight-style screen transfer
# function (STF), with its defaults "Auto Stretch Factor" 0.2 and "Black
# Clipping" -2.8:
#   black point  = median + (-2.8) * 1.4826 * MAD     (shadows clipping)
#   white point  = top of the range
#   midtones m   = chosen so the median (sky background) lands at 20 % grey,
#                  applied through the midtones transfer function MTF(m, x).

STF_TARGET_BACKGROUND = 0.2  # N.I.N.A. "Auto Stretch Factor"
STF_SHADOWS_CLIPPING = -2.8  # N.I.N.A. "Black Clipping", in units of 1.4826 * MAD
MAD_TO_SIGMA = 1.4826
STATS_SAMPLES = 1_000_000


def mtf(m: float, x):
    """Midtones transfer function: 0 -> 0, m -> 0.5, 1 -> 1 (m = 0.5 is linear)."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (m - 1.0) * x / ((2.0 * m - 1.0) * x - m)
    y = np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, y))
    return y if y.ndim else float(y)


def robust_stats(data: np.ndarray, max_samples: int = STATS_SAMPLES) -> tuple[float, float]:
    """(median, MAD) of the finite pixels; large images are subsampled on
    a regular grid, which changes neither noticeably."""
    step = max(int(np.sqrt(data.size / max_samples)), 1)
    sample = data[::step, ::step]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 0.0
    median = float(np.median(sample))
    return median, float(np.median(np.abs(sample - median)))


def stf_cuts(data: np.ndarray, stats: tuple[float, float] | None = None) -> tuple[float, float]:
    """N.I.N.A. auto-stretch cut levels: shadows clipped at median - 2.8
    sigma (sigma = 1.4826 MAD, never below the data minimum), white point at
    the data maximum."""
    finite = data[np.isfinite(data)] if not np.isfinite(data).all() else data
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    median, mad = stats if stats is not None else robust_stats(data)
    low = max(median + STF_SHADOWS_CLIPPING * MAD_TO_SIGMA * mad, lo)
    if hi <= low:
        return minmax_cuts(data)
    return low, hi


def stf_midtone(median: float, lowcut: float, highcut: float, target: float = STF_TARGET_BACKGROUND) -> float:
    """Midtone balance that maps the median to `target` grey between the
    given cuts (MTF is its own inverse in this sense: MTF(MTF(t, d), d) = t)."""
    span = highcut - lowcut
    if span <= 0:
        return 0.5
    d = min(max((median - lowcut) / span, 0.0), 1.0)
    if d <= 0 or d >= 1:
        return 0.5
    return float(mtf(target, d))
