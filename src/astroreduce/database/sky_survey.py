"""Sky-survey background for the Mollweide map, like Stellarium / Aladin:
images of a HiPS survey (DSS2 colour by default) from the CDS hips2fits
service, warped onto the hand-made Mollweide projection.

Two kinds of source image are used:

* an all-sky plate carrée (CAR) image, fetched once per survey, for wide
  views - it is coarse (~10'/px) but covers everything;
* a gnomonic (TAN) cutout of just the visible region for zoomed-in views,
  sharp enough to see how far an object extends beyond the footprints.

Images are cached on disk (~/.astroreduce/hips) so each one is only
downloaded once. Only sky coordinates and image sizes are sent. Nothing
here depends on Qt; the window runs fetch_* in a worker thread.
"""

from __future__ import annotations

import hashlib
import io
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from astroreduce.archive import gnomonic

from . import projection

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
CACHE_DIR = Path.home() / ".astroreduce" / "hips"
USER_AGENT = "astroreduce"

SURVEYS = {
    "DSS2 colour": "CDS/P/DSS2/color",
    "Mellinger (Milky Way)": "CDS/P/Mellinger/color",
    "2MASS colour": "CDS/P/2MASS/color",
}
DEFAULT_SURVEY = "DSS2 colour"

ALLSKY_WIDTH = 4096  # CAR all-sky: 4096 x 2048 px, ~5.3'/px
CUTOUT_SIZE = 1024  # TAN cutouts: 1024 x 1024 px
CUTOUT_MAX_FOV = 60.0  # deg; wider views use the all-sky image
BRIGHTNESS = 0.8  # dim the survey a little so overlays stay readable


@dataclass(frozen=True)
class SkyImage:
    """An RGB survey image (uint8, row 0 = north/top) and where it is.

    kind "CAR": all-sky plate carrée centred on RA 0, RA growing to the left.
    kind "TAN": gnomonic cutout centred on (ra, dec), `fov` degrees wide.
    """

    kind: str
    rgb: np.ndarray
    ra: float = 0.0
    dec: float = 0.0
    fov: float = 360.0


# ------------------------------------------------------------------ fetching


def _url(hips: str, projection_name: str, ra: float, dec: float, fov: float, width: int, height: int) -> str:
    params = {
        "hips": hips,
        "width": width,
        "height": height,
        "projection": projection_name,
        "fov": f"{fov:.6f}",
        "ra": f"{ra:.6f}",
        "dec": f"{dec:.6f}",
        "coordsys": "icrs",
        "rotation_angle": 0.0,
        "format": "jpg",
    }
    return f"{HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"


def _download(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _cached(url: str, cache_dir=None, download=None) -> np.ndarray:
    """The image at `url` as an RGB array, from the disk cache if present.
    cache_dir None means CACHE_DIR, False means no disk cache; download None
    means _download (both looked up at call time, so tests can swap them)."""
    from PIL import Image

    if cache_dir is None:
        cache_dir = CACHE_DIR
    download = download or _download
    path = None
    if cache_dir:
        path = Path(cache_dir) / f"{hashlib.sha1(url.encode()).hexdigest()}.jpg"
        if path.exists():
            return np.asarray(Image.open(path).convert("RGB"))
    data = download(url)
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return rgb


def fetch_allsky(survey: str = DEFAULT_SURVEY, cache_dir=None, download=None) -> SkyImage:
    url = _url(SURVEYS[survey], "CAR", 0.0, 0.0, 360.0, ALLSKY_WIDTH, ALLSKY_WIDTH // 2)
    return SkyImage("CAR", _cached(url, cache_dir, download))


def cutout_request(view_ra: float, view_dec: float, view_width_deg: float, view_height_deg: float):
    """Centre and field of view for the TAN cutout covering a view, rounded
    so small pans reuse the cached image."""
    fov = min(1.6 * max(view_width_deg, view_height_deg), CUTOUT_MAX_FOV)
    # round to ~1/8 of the field so a slightly moved view hits the cache
    step = fov / 8
    dec = float(np.clip(np.round(view_dec / step) * step, -90, 90))
    ra_step = step / max(np.cos(np.radians(dec)), 0.05)
    ra = float((np.round(view_ra / ra_step) * ra_step) % 360.0)
    fov = float(2 ** np.ceil(np.log2(fov)))  # power-of-two sizes: fewer distinct images
    return ra, dec, min(fov, CUTOUT_MAX_FOV)


def fetch_cutout(
    ra: float, dec: float, fov: float, survey: str = DEFAULT_SURVEY, cache_dir=None, download=None,
) -> SkyImage:
    url = _url(SURVEYS[survey], "TAN", ra, dec, fov, CUTOUT_SIZE, CUTOUT_SIZE)
    return SkyImage("TAN", _cached(url, cache_dir, download), ra, dec, fov)


# ---------------------------------------------------------------- resampling


def pixel_coords(image: SkyImage, ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) in `image` of the given sky positions (NaN where the image
    doesn't cover them)."""
    height, width = image.rgb.shape[:2]
    ra, dec = np.asarray(ra, dtype=float), np.asarray(dec, dtype=float)
    if image.kind == "CAR":
        scale = 360.0 / width  # deg / px
        wrapped = (ra + 180.0) % 360.0 - 180.0  # (-180, 180]
        col = (180.0 - wrapped) / scale - 0.5
        row = (90.0 - dec) / scale - 0.5
        return row, col
    scale = image.fov / width
    with np.errstate(invalid="ignore", divide="ignore"):
        xi, eta = gnomonic(ra, dec, image.ra, image.dec)
        # behind the tangent plane the projection folds over - drop it
        ra0, dec0, r, d = map(np.radians, (image.ra, image.dec, ra, dec))
        front = np.sin(dec0) * np.sin(d) + np.cos(dec0) * np.cos(d) * np.cos(r - ra0) > 0
    col = (width / 2 - 0.5) - xi / scale  # RA grows to the left
    row = (height / 2 - 0.5) - eta / scale  # north up
    inside = front & (col >= -0.5) & (col <= width - 0.5) & (row >= -0.5) & (row <= height - 0.5)
    return np.where(inside, row, np.nan), np.where(inside, col, np.nan)


def render(image: SkyImage, xlim, ylim, width_px: int, height_px: int) -> np.ndarray:
    """The survey resampled onto a Mollweide view: an RGBA float array of
    shape (height_px, width_px, 4), row 0 at the top (ylim[1]); alpha is 0
    off the sky and where the image has no data. Draw it with
    imshow(..., extent=(*xlim, *ylim), origin="upper")."""
    (x0, x1), (y0, y1) = xlim, ylim
    xs = x0 + (np.arange(width_px) + 0.5) * (x1 - x0) / width_px
    ys = y1 - (np.arange(height_px) + 0.5) * (y1 - y0) / height_px
    gx, gy = np.meshgrid(xs, ys)
    ra, dec = projection.unproject(gx, gy)
    row, col = pixel_coords(image, ra, dec)
    valid = np.isfinite(row) & np.isfinite(col)

    out = np.zeros((height_px, width_px, 4), dtype=np.float32)
    if valid.any():
        coords = np.vstack([row[valid], col[valid]])
        for channel in range(3):
            values = map_coordinates(image.rgb[..., channel], coords, order=1, mode="nearest", output=np.float32)
            out[..., channel][valid] = values / 255.0 * BRIGHTNESS
        out[..., 3][valid] = 1.0
    return out
