"""Display-side image processing ported from maskfits: block binning,
NaN-safe Gaussian smoothing, and the IsoPy surface-brightness cuts.

None of this touches the data on disk - it only changes what the viewer
shows. DisplayState composes smoothing and binning (smooth first, then bin)
and caches each combination, so toggling them back and forth is instant.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

# ------------------------------------------------------------------ binning


def binned_extent(shape: tuple, bin_factor: int) -> tuple:
    """The largest (rows, cols) of shape that divide evenly by bin_factor."""
    m, n = shape
    return m - (m % bin_factor), n - (n % bin_factor)


def bin_func(data: np.ndarray, bin_factor: int) -> np.ndarray:
    """NxN block-mean downsampling. Remainder rows/columns are trimmed. A
    block containing a NaN becomes NaN (one bad pixel taints the bin)."""
    if bin_factor <= 1:
        return data
    mcut, ncut = binned_extent(data.shape, bin_factor)
    cropped = data[:mcut, :ncut]
    return cropped.reshape(mcut // bin_factor, bin_factor, ncut // bin_factor, bin_factor).mean(axis=(1, 3))


# ---------------------------------------------------------------- smoothing


def gaussian_smooth(data: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that doesn't let NaN/inf pixels bleed into neighbours
    (normalised convolution: smooth data-with-holes-zeroed and a 0/1 weight
    map, divide)."""
    if sigma <= 0:
        return data
    finite = np.isfinite(data)
    if finite.all():
        return gaussian_filter(data, sigma=sigma)
    filled = np.where(finite, data, 0.0)
    weights = gaussian_filter(finite.astype(np.float64), sigma=sigma)
    smoothed = gaussian_filter(filled, sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = smoothed / weights
    result[weights == 0] = np.nan
    return result


@dataclass
class DisplayState:
    """Smoothing/binning of one image, with per-combination caches."""

    original: np.ndarray
    smooth_sigma: float | None = None  # None = smoothing off
    bin_factor: int = 1  # 1 = binning off
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def is_smoothed(self) -> bool:
        return self.smooth_sigma is not None and self.smooth_sigma > 0

    @property
    def is_binned(self) -> bool:
        return self.bin_factor > 1

    def data(self) -> np.ndarray:
        sigma = self.smooth_sigma if self.is_smoothed else None
        factor = self.bin_factor if self.is_binned else 1
        key = (sigma, factor)
        if key not in self._cache:
            base = self.original
            if sigma is not None:
                smooth_key = (sigma, 1)
                if smooth_key not in self._cache:
                    self._cache[smooth_key] = gaussian_smooth(self.original, sigma)
                base = self._cache[smooth_key]
            self._cache[key] = bin_func(base, factor) if factor > 1 else base
        return self._cache[key]

    def to_original(self, ix: float, iy: float) -> tuple[float, float]:
        """Displayed (possibly binned) pixel coords -> original pixel coords,
        at the centre of the bin."""
        f = self.bin_factor if self.is_binned else 1
        return ix * f + (f - 1) / 2, iy * f + (f - 1) / 2


# -------------------------------------------------------------------- IsoPy

ISOPY_MIN_SB = 22.0
ISOPY_MAX_SB = 27.0
ISOPY_DEFAULT_ZP = 30.0
ISOPY_DEFAULT_PXSCALE = 1.0

ZP_KEYWORDS = ("ZP", "ZEROPT", "ZEROPOINT", "ZPT", "MAGZP", "MAGZPT", "MAGZERO", "PHOTZP")
PXSCALE_KEYWORDS = ("PXSCALE", "PIXSCALE", "PIXSCAL", "PIXSCAL1", "PIXELSCL", "PIXELSCALE", "SECPIX", "SECPIX1")
BG_KEYWORDS = ("BG",)


def _header_float(header, keywords) -> float | None:
    for key in keywords:
        try:
            value = float(header[key])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value
    return None


def header_zeropoint(header) -> float | None:
    return _header_float(header, ZP_KEYWORDS)


def header_pixel_scale(header, wcs: WCS | None) -> float | None:
    """arcsec/pixel from the header, else from a celestial WCS, else None."""
    value = _header_float(header, PXSCALE_KEYWORDS)
    if value is not None and value != 0:
        return abs(value)
    if wcs is None or not wcs.has_celestial:
        return None
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales

        scale = abs(float(np.mean(proj_plane_pixel_scales(wcs.celestial)))) * 3600.0
    except Exception:
        return None
    return scale if np.isfinite(scale) and scale > 0 else None


def header_background(header) -> float:
    value = _header_float(header, BG_KEYWORDS)
    return 0.0 if value is None else value


def isopy_cuts_and_stops(header, wcs: WCS | None) -> tuple[float, float, list[float]]:
    """IsoPy cut levels (vmin, vmax in flux units) and its 8 colour stop
    positions in [0, 1]: the fixed 22-27 mag/arcsec² range of pysophotes'
    diagnostic plot, one colour per magnitude. ZP defaults to 30, pixel
    scale to 1"/px when the header doesn't give them; a BG keyword shifts
    the cuts by the background still in the data."""
    zp = header_zeropoint(header)
    zp = ISOPY_DEFAULT_ZP if zp is None else zp
    pxscale = header_pixel_scale(header, wcs) or ISOPY_DEFAULT_PXSCALE
    bg = header_background(header)

    minflux = 10 ** (-0.4 * (ISOPY_MAX_SB - zp)) * pxscale**2
    vmin = -minflux
    vmax = 10 ** (-0.4 * (ISOPY_MIN_SB - zp)) * pxscale**2
    span = max(vmax - vmin, 1e-30)

    levels = np.arange(ISOPY_MIN_SB, ISOPY_MAX_SB + 1, 1.0)
    ticks = 10 ** (-0.4 * (levels - zp)) * pxscale**2
    colorloc = (ticks - vmin) / span
    bg_frac = -vmin / span
    stops = [0.0, bg_frac, colorloc[5], colorloc[4], colorloc[3], colorloc[2], colorloc[1], 1.0]
    stops = [min(max(float(t), 0.0), 1.0) for t in stops]
    return float(vmin + bg), float(vmax + bg), stops
