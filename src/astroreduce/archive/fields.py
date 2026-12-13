"""Per-target sky footprints: the outline of the union of all light frames
of an object (overall and per filter), with frame count and exposure.

They are built when the database is updated and kept in a sidecar file
next to it (``<database>_fields.pkl``), so a sky plot draws one outline per
target instead of every single frame, and never has to recompute them.

The union is traced on the tangent plane around the target: each frame is
a convex quadrilateral, so its signed distance to the frame edge (positive
inside) is the minimum over its four edges. The union's signed distance is
the maximum over all frames, and its zero contour is the union outline -
exact along straight edges and at corners, with holes where the frames
leave a gap.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from contourpy import FillType, contour_generator

from astropype.logger import logger
from .footprint import CORNER_DEC, CORNER_RA, FOOTPRINT_COLUMNS, _inverse_gnomonic, gnomonic

__all__ = [
    "ALL_FILTERS",
    "FIELD_COLUMNS",
    "mean_position",
    "near_target",
    "union_outline",
    "field_footprints",
    "fields_path",
    "save_fields",
    "load_fields",
    "fields_for_filter",
]

ALL_FILTERS = ""  # `filter` value of the all-filters row of each target
FIELD_COLUMNS = ["object", "filter", "frames", "exposure", "ra", "dec", "outline"]
MAX_HALF_SIZE = 40.0  # deg; beyond this the tangent plane is too distorted
# frames whose centre is further than this from the target's median position
# are left out of its outline (a wrong position in the header, e.g. RA/Dec 0),
# so one bad frame cannot stretch the outline past MAX_HALF_SIZE and lose it
MAX_OFFSET = 5.0  # deg
_VERSION = 2  # 2: outliers left out of the outlines


def mean_position(ra_deg, dec_deg) -> tuple[float, float]:
    """Mean direction of a set of positions (safe across RA = 0)."""
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    x = np.mean(np.cos(dec) * np.cos(ra))
    y = np.mean(np.cos(dec) * np.sin(ra))
    z = np.mean(np.sin(dec))
    return float(np.degrees(np.arctan2(y, x)) % 360.0), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


# ------------------------------------------------------------------ outline


def _signed_distance(poly_x, poly_y, gx, gy) -> np.ndarray:
    """Distance to the edge of a convex polygon, positive inside."""
    area = np.sum(poly_x * np.roll(poly_y, -1) - np.roll(poly_x, -1) * poly_y)
    sign = 1.0 if area >= 0 else -1.0
    dist = np.full(gx.shape, np.inf)
    n = len(poly_x)
    for k in range(n):
        x0, y0 = poly_x[k], poly_y[k]
        x1, y1 = poly_x[(k + 1) % n], poly_y[(k + 1) % n]
        length = np.hypot(x1 - x0, y1 - y0)
        if length == 0:
            continue
        edge = sign * ((x1 - x0) * (gy - y0) - (y1 - y0) * (gx - x0)) / length
        np.minimum(dist, edge, out=dist)
    return dist


def _simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Douglas-Peucker on an open polyline (iterative)."""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        a, b = points[i0], points[i1]
        seg = b - a
        norm = np.hypot(*seg)
        rel = points[i0 + 1 : i1] - a
        if norm == 0:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / norm
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            split = i0 + 1 + k
            keep[split] = True
            stack.extend([(i0, split), (split, i1)])
    return points[keep]


def _simplify_ring(ring: np.ndarray, tolerance: float) -> np.ndarray:
    """Simplify a closed ring (first point == last point)."""
    if len(ring) < 5:
        return ring
    # split at the point farthest from the start so both halves are proper
    far = int(np.argmax(np.hypot(*(ring - ring[0]).T)))
    first = _simplify(ring[: far + 1], tolerance)
    second = _simplify(ring[far:], tolerance)
    return np.vstack([first, second[1:]])


def union_outline(corners_ra, corners_dec, ra0=None, dec0=None, npix: int = 400) -> list[list[np.ndarray]]:
    """Outline of the union of frame footprints.

    Parameters
    ----------
    corners_ra, corners_dec : (N, 4) arrays of corner coordinates in degrees.
    ra0, dec0 : tangent point; defaults to the mean corner position.
    npix : grid size used to trace the outline.

    Returns
    -------
    polygons : list of polygons, each a list of closed rings given as (M, 2)
        arrays of (ra, dec) in degrees. Ring 0 is the outer boundary, any
        further rings are holes (opposite orientation, so a non-zero fill
        draws them correctly).
    """
    corners_ra = np.atleast_2d(np.asarray(corners_ra, dtype=float))
    corners_dec = np.atleast_2d(np.asarray(corners_dec, dtype=float))
    good = np.all(np.isfinite(corners_ra), axis=1) & np.all(np.isfinite(corners_dec), axis=1)
    corners_ra, corners_dec = corners_ra[good], corners_dec[good]
    if len(corners_ra) == 0:
        return []
    if ra0 is None or dec0 is None:
        ra0, dec0 = mean_position(corners_ra.ravel(), corners_dec.ravel())

    xi, eta = gnomonic(corners_ra, corners_dec, ra0, dec0)
    if not (np.all(np.isfinite(xi)) and np.all(np.isfinite(eta))):
        return []
    half = max(np.abs(xi).max(), np.abs(eta).max())
    if not 0 < half <= MAX_HALF_SIZE:
        return []
    step = 2 * half / npix
    half += 3 * step  # room for the zero crossing at the edge of the grid
    axis = np.arange(-half, half + step / 2, step)
    n = len(axis)
    sdf = np.full((n, n), -np.inf)

    for px, py in zip(xi, eta):
        # only evaluate around each frame; further out it can't be the maximum
        i0 = max(int(np.floor((px.min() + half) / step)) - 2, 0)
        i1 = min(int(np.ceil((px.max() + half) / step)) + 3, n)
        j0 = max(int(np.floor((py.min() + half) / step)) - 2, 0)
        j1 = min(int(np.ceil((py.max() + half) / step)) + 3, n)
        gx, gy = np.meshgrid(axis[i0:i1], axis[j0:j1])
        np.maximum(sdf[j0:j1, i0:i1], _signed_distance(px, py, gx, gy), out=sdf[j0:j1, i0:i1])

    sdf = np.where(np.isfinite(sdf), sdf, -half)
    generator = contour_generator(axis, axis, sdf, fill_type=FillType.OuterOffset)
    points_list, offsets_list = generator.filled(0.0, np.inf)

    polygons = []
    tolerance = step / 4
    for points, offsets in zip(points_list, offsets_list):
        rings = []
        for start, stop in zip(offsets[:-1], offsets[1:]):
            ring = _simplify_ring(points[start:stop], tolerance)
            if len(ring) < 4:
                continue
            ra, dec = _inverse_gnomonic(
                np.radians(ring[:, 0]), np.radians(ring[:, 1]), np.radians(ra0), np.radians(dec0)
            )
            rings.append(np.column_stack([np.degrees(ra) % 360.0, np.degrees(dec)]))
        if rings:
            polygons.append(rings)
    return polygons


# ------------------------------------------------------------------- fields


def _unit_vectors(ra_deg, dec_deg) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def near_target(group: pd.DataFrame, max_offset: float = MAX_OFFSET) -> pd.Series:
    """True for the frames within ``max_offset`` degrees of the group's
    median position (median of the unit vectors: robust to a few wrong
    positions, and safe across RA = 0)."""
    vectors = _unit_vectors(group["ra"].to_numpy(dtype=float), group["dec"].to_numpy(dtype=float))
    centre = np.median(vectors, axis=0)
    norm = np.linalg.norm(centre)
    if norm == 0:
        return pd.Series(True, index=group.index)
    cos_offset = vectors @ (centre / norm)
    return pd.Series(cos_offset >= np.cos(np.radians(max_offset)), index=group.index)


def _lights(dataframe: pd.DataFrame) -> pd.DataFrame:
    from .core import frame_types  # local import: core imports this module

    frames = dataframe[frame_types(dataframe) == "light"]
    return frames.dropna(subset=FOOTPRINT_COLUMNS)


def _field_row(name: str, filt: str, group: pd.DataFrame) -> dict:
    ra0, dec0 = mean_position(group["ra"].to_numpy(dtype=float), group["dec"].to_numpy(dtype=float))
    outline = union_outline(
        group[CORNER_RA].to_numpy(dtype=float), group[CORNER_DEC].to_numpy(dtype=float), ra0, dec0
    )
    return {
        "object": name,
        "filter": filt,
        "frames": len(group),
        "exposure": float(group["exptime"].sum()),
        "ra": ra0,
        "dec": dec0,
        "outline": outline,
    }


def field_footprints(dataframe: pd.DataFrame) -> pd.DataFrame:
    """One row per target with its union outline over all filters
    (``filter == ALL_FILTERS``), plus one row per target and filter."""
    frames = _lights(dataframe)
    rows = []
    for name, group in frames.groupby("object"):
        near = near_target(group)
        if not near.all():
            far = group.loc[~near, "filename"].tolist()
            logger.warning(
                f"database: {len(far)} {name} frames are more than {MAX_OFFSET:g} deg from the target"
                f" and left out of its footprint: {', '.join(far[:5])}{' ...' if len(far) > 5 else ''}"
            )
            group = group[near]
        rows.append(_field_row(name, ALL_FILTERS, group))
        if group["filter"].nunique() > 1:
            for filt, sub in group.groupby("filter"):
                rows.append(_field_row(name, filt, sub))
        else:
            # one filter only: same outline, no need to trace it twice
            rows.append({**rows[-1], "filter": str(group["filter"].iloc[0])})
    return pd.DataFrame(rows, columns=FIELD_COLUMNS)


def fields_for_filter(fields: pd.DataFrame, filter: str | None = None) -> pd.DataFrame:
    """The targets of a field_footprints() table for one filter (None or
    ALL_FILTERS: every filter), most exposed first, with an extra
    ``filters`` column listing all filters each target was observed in."""
    key = ALL_FILTERS if filter in (None, ALL_FILTERS) else filter
    per_filter = fields[fields["filter"] != ALL_FILTERS]
    filters = per_filter.groupby("object")["filter"].agg(lambda f: " ".join(sorted(f)))
    selected = fields[fields["filter"] == key].copy()
    selected["filters"] = selected["object"].map(filters).fillna(key)
    columns = ["object", "ra", "dec", "frames", "exposure", "filters", "outline"]
    return selected[columns].sort_values("exposure", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ sidecar


def fields_path(database: Path) -> Path:
    database = Path(database)
    return database.with_name(f"{database.stem}_fields.pkl")


def _stamp(database: Path) -> tuple[int, int]:
    stat = Path(database).stat()
    return stat.st_mtime_ns, stat.st_size


def save_fields(fields: pd.DataFrame, database: Path) -> Path:
    """Write the sidecar for `database` (atomically), tagged with the
    database file's modification time and size it was built from."""
    path = fields_path(database)
    payload = {"version": _VERSION, "stamp": _stamp(database), "fields": fields}
    tmp = path.with_name(path.name + ".tmp")
    pd.to_pickle(payload, tmp)
    os.replace(tmp, path)
    return path


def load_fields(database: Path, dataframe: pd.DataFrame | None = None, *, rebuild: bool = True) -> pd.DataFrame:
    """Target footprints of `database`, from the sidecar when it matches
    the database file, otherwise rebuilt (and the sidecar rewritten, when
    `rebuild` is true and the folder is writable)."""
    database = Path(database)
    path = fields_path(database)
    if path.exists() and database.exists():
        try:
            payload = pd.read_pickle(path)
            if payload.get("version") == _VERSION and tuple(payload.get("stamp", ())) == _stamp(database):
                return payload["fields"]
        except Exception:
            logger.warning(f"database: ignoring unreadable field footprints {path}")
    if dataframe is None:
        from .core import load

        dataframe = load(database)
    fields = field_footprints(dataframe)
    if rebuild and database.exists():
        try:
            save_fields(fields, database)
        except OSError as exc:
            logger.warning(f"database: could not write {path}: {exc}")
    return fields
