"""Sky footprints of archive frames.

Every frame gets its centre and four corner coordinates stored in the
database at ingest time, so sky-coverage plots never have to reopen the
FITS files. The helpers below compute those coordinates from a header, and
turn stored corners into exposure-depth maps on a local tangent plane.
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.io.fits import Header
from astropy.wcs import WCS, FITSFixedWarning

__all__ = [
    "FOOTPRINT_COLUMNS",
    "CORNER_RA",
    "CORNER_DEC",
    "compute_footprint",
    "gnomonic",
    "depth_map",
]

CORNER_RA = ["ra1", "ra2", "ra3", "ra4"]
CORNER_DEC = ["dec1", "dec2", "dec3", "dec4"]
FOOTPRINT_COLUMNS = ["ra", "dec", *CORNER_RA, *CORNER_DEC]


def _pixel_points(nx: int, ny: int) -> np.ndarray:
    # FITS (1-based) pixel centres run 1..n, so the outer edges sit at 0.5
    # and n + 0.5. Order: centre, then corners counter-clockwise from (1, 1).
    return np.array(
        [
            [(nx + 1) / 2, (ny + 1) / 2],
            [0.5, 0.5],
            [nx + 0.5, 0.5],
            [nx + 0.5, ny + 0.5],
            [0.5, ny + 0.5],
        ]
    )


def _from_wcs(header: Header, nx: int, ny: int) -> np.ndarray | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header, naxis=2)
    if not wcs.has_celestial:
        return None
    if np.all(wcs.wcs.crval[:2] == 0):
        return None  # RA = Dec = 0: no position was written, not a real pointing
    world = wcs.all_pix2world(_pixel_points(nx, ny), 1)
    if not np.all(np.isfinite(world)):
        return None
    return world


def _from_pointing(header: Header, nx: int, ny: int) -> np.ndarray | None:
    """Fallback for headers without a usable WCS: telescope pointing (RA in
    hours, DE in degrees) plus the plate scale, assuming the detector is
    aligned with RA/Dec."""
    try:
        ra0 = float(header["RA"]) * 15.0
        dec0 = float(header["DE"] if "DE" in header else header["DEC"])
        scale = float(header["PXSCALE"]) / 3600.0
    except (KeyError, TypeError, ValueError):
        return None
    if ra0 == 0 and dec0 == 0:
        return None  # no position was written, not a real pointing
    pix = _pixel_points(nx, ny)
    xi = -(pix[:, 0] - (nx + 1) / 2) * scale  # RA increases to the left (east)
    eta = (pix[:, 1] - (ny + 1) / 2) * scale
    ra, dec = _inverse_gnomonic(np.radians(xi), np.radians(eta), np.radians(ra0), np.radians(dec0))
    return np.column_stack([np.degrees(ra) % 360.0, np.degrees(dec)])


def compute_footprint(header: Header) -> dict | None:
    """Centre and corner coordinates (degrees) of a frame, or None when the
    header carries neither a celestial WCS nor a telescope pointing. A WCS
    or pointing of exactly RA = Dec = 0 counts as missing: the capture
    software writes that when it got no position from the mount.

    Returns a dict with keys ``ra``, ``dec`` (centre) and ``ra1..ra4``,
    ``dec1..dec4`` (corners, counter-clockwise starting at pixel (1, 1))."""
    try:
        nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
    except (KeyError, TypeError, ValueError):
        return None
    try:
        world = _from_wcs(header, nx, ny)
    except Exception:
        world = None
    if world is None:
        world = _from_pointing(header, nx, ny)
    if world is None:
        return None
    ra = world[:, 0] % 360.0
    dec = world[:, 1]
    result = {"ra": float(ra[0]), "dec": float(dec[0])}
    for i in range(4):
        result[CORNER_RA[i]] = float(ra[i + 1])
        result[CORNER_DEC[i]] = float(dec[i + 1])
    return result


# --------------------------------------------------------------- projections


def gnomonic(ra, dec, ra0: float, dec0: float):
    """Project RA/Dec (degrees) onto the tangent plane at (ra0, dec0).
    Returns standard coordinates (xi, eta) in degrees, xi growing east
    (i.e. with RA, so plot it with an inverted x axis)."""
    ra, dec = np.radians(ra), np.radians(dec)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    cos_c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cos_c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cos_c
    return np.degrees(xi), np.degrees(eta)


def _inverse_gnomonic(xi, eta, ra0, dec0):
    """Radians in, radians out. xi grows east."""
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(
            np.cos(c) * np.sin(dec0) + np.where(rho > 0, eta * np.sin(c) * np.cos(dec0) / rho, 0.0)
        )
        ra = ra0 + np.arctan2(
            xi * np.sin(c), rho * np.cos(dec0) * np.cos(c) - eta * np.sin(dec0) * np.sin(c)
        )
    return ra, dec


def depth_map(
    corners_ra: np.ndarray,
    corners_dec: np.ndarray,
    weights: np.ndarray,
    ra0: float,
    dec0: float,
    half_size: float,
    npix: int = 400,
):
    """Rasterise frame footprints into a summed-weight map on the tangent
    plane around (ra0, dec0).

    Parameters
    ----------
    corners_ra, corners_dec : (N, 4) arrays of corner coordinates in degrees.
    weights : (N,) array, typically exposure times; summed where frames overlap.
    half_size : half the map width in degrees.
    npix : map size in pixels along each axis.

    Returns
    -------
    depth : (npix, npix) array, row 0 at the bottom (eta = -half_size).
    xi_corners, eta_corners : the projected corners (degrees), for outlines.
    """
    xi, eta = gnomonic(corners_ra, corners_dec, ra0, dec0)
    edges = np.linspace(-half_size, half_size, npix + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    step = edges[1] - edges[0]
    depth = np.zeros((npix, npix), dtype=np.float64)

    for poly_x, poly_y, weight in zip(xi, eta, weights):
        if not (np.all(np.isfinite(poly_x)) and np.all(np.isfinite(poly_y))):
            continue
        # only test grid points inside the polygon's bounding box
        i0 = max(int(np.floor((poly_x.min() + half_size) / step)), 0)
        i1 = min(int(np.ceil((poly_x.max() + half_size) / step)), npix)
        j0 = max(int(np.floor((poly_y.min() + half_size) / step)), 0)
        j1 = min(int(np.ceil((poly_y.max() + half_size) / step)), npix)
        if i1 <= i0 or j1 <= j0:
            continue
        gx, gy = np.meshgrid(centres[i0:i1], centres[j0:j1])
        depth[j0:j1, i0:i1] += _inside_convex(poly_x, poly_y, gx, gy) * weight
    return depth, xi, eta


def _inside_convex(poly_x, poly_y, gx, gy) -> np.ndarray:
    """Points inside a convex polygon: on the same side of every edge.
    Frame footprints are always convex quadrilaterals."""
    sign = None
    inside = np.ones(gx.shape, dtype=bool)
    n = len(poly_x)
    for k in range(n):
        x0, y0 = poly_x[k], poly_y[k]
        x1, y1 = poly_x[(k + 1) % n], poly_y[(k + 1) % n]
        cross = (x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)
        if sign is None:
            # orientation from the polygon itself, not from the test points
            area = np.sum(poly_x * np.roll(poly_y, -1) - np.roll(poly_x, -1) * poly_y)
            sign = 1.0 if area >= 0 else -1.0
        inside &= cross * sign >= 0
    return inside
