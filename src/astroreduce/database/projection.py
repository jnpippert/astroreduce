"""Mollweide projection computed by hand, so the all-sky map can live on an
ordinary matplotlib Axes that supports zooming and panning (matplotlib's own
'mollweide' axes cannot zoom).

Map coordinates: x in [-2√2, 2√2], y in [-√2, √2]. RA 0h sits in the
centre and increases to the left, as on the sky.
"""

import numpy as np

SQRT2 = np.sqrt(2.0)
X_MAX = 2 * SQRT2
Y_MAX = SQRT2
DEG_PER_UNIT = 180.0 / X_MAX  # along the equator, near the centre


def ra_to_lon(ra_deg):
    """RA (deg) -> longitude (rad) in [-π, π], increasing to the left."""
    return -np.radians(((np.asarray(ra_deg, dtype=float) + 180.0) % 360.0) - 180.0)


def lon_to_ra(lon_rad):
    return (-np.degrees(lon_rad)) % 360.0


def _theta(lat):
    """Solve 2θ + sin 2θ = π sin φ (Newton, converges in a few steps)."""
    lat = np.asarray(lat, dtype=float)
    theta = lat.copy()
    target = np.pi * np.sin(lat)
    for _ in range(30):
        f = 2 * theta + np.sin(2 * theta) - target
        df = 2 + 2 * np.cos(2 * theta)
        step = np.where(df > 1e-12, f / np.where(df > 1e-12, df, 1.0), 0.0)
        theta = theta - step
        if np.all(np.abs(step) < 1e-12):
            break
    # the poles are a fixed point Newton approaches slowly
    return np.where(np.abs(lat) >= np.pi / 2 - 1e-12, np.sign(lat) * np.pi / 2, theta)


def project(ra_deg, dec_deg):
    """RA/Dec (deg) -> Mollweide map x, y."""
    lon = ra_to_lon(ra_deg)
    theta = _theta(np.radians(dec_deg))
    return 2 * SQRT2 / np.pi * lon * np.cos(theta), SQRT2 * np.sin(theta)


def unproject(x, y):
    """Map x, y -> RA/Dec (deg); NaN outside the ellipse."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.arcsin(np.clip(y / SQRT2, -1, 1))
        dec = np.arcsin(np.clip((2 * theta + np.sin(2 * theta)) / np.pi, -1, 1))
        lon = np.pi * x / (2 * SQRT2 * np.cos(theta))
    outside = (x / X_MAX) ** 2 + (y / Y_MAX) ** 2 > 1 + 1e-9
    ra = np.where(outside, np.nan, lon_to_ra(lon))
    dec = np.where(outside, np.nan, np.degrees(dec))
    return ra, dec


def great_circle(ra1, dec1, ra2, dec2, steps: int = 24):
    """Points along the great circle between two positions (deg)."""
    def vec(ra, dec):
        ra, dec = np.radians(ra), np.radians(dec)
        return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    a, b = vec(ra1, dec1), vec(ra2, dec2)
    omega = np.arccos(np.clip(np.dot(a, b), -1, 1))
    t = np.linspace(0, 1, steps)
    if omega < 1e-9:
        points = np.outer(np.ones_like(t), a)
    else:
        points = (np.sin((1 - t) * omega)[:, None] * a + np.sin(t * omega)[:, None] * b) / np.sin(omega)
    ra = np.degrees(np.arctan2(points[:, 1], points[:, 0])) % 360
    dec = np.degrees(np.arcsin(np.clip(points[:, 2], -1, 1)))
    return ra, dec


def project_curve(ra_deg, dec_deg):
    """Project a curve, breaking it (NaN) where it crosses the map's edge."""
    ra_deg, dec_deg = np.asarray(ra_deg, dtype=float), np.asarray(dec_deg, dtype=float)
    lon = ra_to_lon(ra_deg)
    jumps = np.where(np.abs(np.diff(lon)) > np.pi)[0] + 1
    ra_deg = np.insert(ra_deg, jumps, np.nan)
    dec_deg = np.insert(dec_deg, jumps, np.nan)
    x, y = project(ra_deg, dec_deg)
    return x, y


def outline(n: int = 361):
    t = np.linspace(0, 2 * np.pi, n)
    return X_MAX * np.cos(t), Y_MAX * np.sin(t)


NICE_STEPS = [60, 30, 15, 10, 5, 2, 1, 0.5, 0.25, 1 / 6, 1 / 12, 1 / 30, 1 / 60]


def grid_step(span_deg: float, target_lines: int = 6) -> float:
    """A 'nice' graticule spacing (deg) giving about target_lines lines."""
    for step in NICE_STEPS:
        if span_deg / step >= target_lines:
            return step
    return NICE_STEPS[-1]
