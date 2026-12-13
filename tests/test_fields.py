"""Per-target union footprints (astroreduce.archive.fields)."""

import os

import numpy as np
import pytest

from astroreduce import archive as database
from astroreduce.archive.fields import _simplify_ring


def _square(ra0, dec0, half):
    """Corners of a small RA/Dec-aligned square (degrees)."""
    dra = half / np.cos(np.radians(dec0))
    return (
        np.array([ra0 - dra, ra0 + dra, ra0 + dra, ra0 - dra]),
        np.array([dec0 - half, dec0 - half, dec0 + half, dec0 + half]),
    )


def _stack(*squares):
    return np.array([s[0] for s in squares]), np.array([s[1] for s in squares])


def _area(ring, ra0, dec0):
    xi, eta = database.gnomonic(ring[:, 0], ring[:, 1], ra0, dec0)
    return 0.5 * abs(np.sum(xi * np.roll(eta, -1) - np.roll(xi, -1) * eta))


def test_single_frame_outline_is_its_corners():
    ra, dec = _stack(_square(150.0, 20.0, 0.3))
    (polygon,) = database.union_outline(ra, dec)
    (ring,) = polygon
    # four corners (each cut by at most one grid cell) + closing point
    assert len(ring) <= 9
    assert np.allclose(ring[0], ring[-1])
    assert _area(ring, 150.0, 20.0) == pytest.approx(0.36, rel=2e-3)


def test_overlapping_frames_merge_into_one_ring():
    ra, dec = _stack(_square(150.0, 20.0, 0.3), _square(150.0, 20.3, 0.3))
    (polygon,) = database.union_outline(ra, dec)
    assert len(polygon) == 1
    # union of two 0.6 x 0.6 squares overlapping by half
    assert _area(polygon[0], 150.0, 20.15) == pytest.approx(0.54, rel=5e-3)


def test_disjoint_frames_give_separate_polygons():
    ra, dec = _stack(_square(150.0, 20.0, 0.2), _square(152.0, 20.0, 0.2))
    assert len(database.union_outline(ra, dec)) == 2


def test_ring_of_frames_keeps_its_hole():
    squares = [_square(150.0 + dx, 20.0 + dy, 0.1) for dx, dy in
               [(-0.2, -0.2), (0, -0.2), (0.2, -0.2), (-0.2, 0), (0.2, 0), (-0.2, 0.2), (0, 0.2), (0.2, 0.2)]]
    (polygon,) = database.union_outline(*_stack(*squares))
    assert len(polygon) == 2  # outer boundary + the empty centre


def test_outline_across_ra_zero():
    ra, dec = _stack(_square(359.9, 10.0, 0.3))
    (polygon,) = database.union_outline(ra, dec)
    ras = polygon[0][:, 0]
    assert ras.min() < 1 and ras.max() > 359  # wraps, not smeared over the sky


def test_unusable_input():
    assert database.union_outline(np.full((1, 4), np.nan), np.zeros((1, 4))) == []
    assert database.union_outline(np.empty((0, 4)), np.empty((0, 4))) == []


def test_simplify_drops_collinear_points():
    t = np.linspace(0, 1, 50)
    ring = np.vstack([np.column_stack([t, 0 * t]), np.column_stack([1 + 0 * t, t])[1:],
                      np.column_stack([1 - t, 1 + 0 * t])[1:], np.column_stack([0 * t, 1 - t])[1:]])
    assert len(_simplify_ring(ring, 1e-6)) == 5


# ------------------------------------------------------------------ fields


def test_field_footprints(populated_db):
    df = database.load(populated_db)
    fields = database.field_footprints(df)
    assert list(fields.columns) == database.FIELD_COLUMNS
    overall = fields[fields["filter"] == database.ALL_FILTERS].set_index("object")
    assert set(overall.index) == {"m33", "m15"}
    assert overall.loc["m33", "frames"] == 5
    per_filter = fields[(fields["object"] == "m33") & (fields["filter"] != database.ALL_FILTERS)]
    assert set(per_filter["filter"]) == {"r", "H"}
    assert per_filter["frames"].sum() == 5
    assert per_filter["exposure"].sum() == pytest.approx(overall.loc["m33", "exposure"])
    # m15 has a single filter: the same outline is reused for that filter
    m15 = fields[fields["object"] == "m15"]
    assert len(m15) == 2
    for row in fields.itertuples():
        assert row.outline and row.outline[0][0].shape[1] == 2


def test_update_writes_sidecar_and_reuses_it(archive, db_path):
    database.update(db_path, archive.root)
    sidecar = database.fields_path(db_path)
    assert sidecar.exists()
    stamp = sidecar.stat().st_mtime_ns
    database.update(db_path, archive.root)  # nothing new: sidecar untouched
    assert sidecar.stat().st_mtime_ns == stamp
    fields = database.load_fields(db_path)
    assert set(fields["object"]) == {"m33", "m15"}


def test_stale_sidecar_is_rebuilt(populated_db):
    database.load_fields(populated_db)
    df = database.load(populated_db)
    df = df[df["object"] != "m15"]
    database.save(df, populated_db)
    os.utime(populated_db, ns=(1, 1))  # different stamp, whatever the clock does
    fields = database.load_fields(populated_db)
    assert set(fields["object"]) == {"m33"}
    # and the rebuilt sidecar is used next time
    cached = database.load_fields(populated_db, rebuild=False)
    assert cached[["object", "filter", "frames"]].equals(fields[["object", "filter", "frames"]])


def test_far_off_frame_is_left_out_of_the_outline(populated_db):
    """One m33 frame with a wrong position (RA/Dec 0, 107 deg away) used to
    stretch the outline past MAX_HALF_SIZE, so m33 lost its footprint."""
    df = database.load(populated_db)
    lights = df[(df["object"] == "m33") & (df["filter"] == "r")].index
    bad = lights[0]
    shift = {"ra": 0.0, "dec": 0.0, **{f"ra{i}": [0.2, 359.8, 359.8, 0.2][i - 1] for i in range(1, 5)},
             **{f"dec{i}": [-0.1, -0.1, 0.1, 0.1][i - 1] for i in range(1, 5)}}
    for column, value in shift.items():
        df.at[bad, column] = value
    fields = database.field_footprints(df).set_index(["object", "filter"])
    for key in [("m33", database.ALL_FILTERS), ("m33", "r")]:
        assert fields.loc[key, "outline"], key  # still has an outline
        assert fields.loc[key, "dec"] == pytest.approx(30.66, abs=0.5)  # around m33, not pulled south
    assert fields.loc[("m33", database.ALL_FILTERS), "frames"] == 4
    assert fields.loc[("m33", "r"), "frames"] == 2


def test_update_clears_stored_zero_footprints(populated_db, archive):
    df = database.load(populated_db)
    bad = df.index[df["object"] == "m33"][0]
    df.loc[bad, ["ra", "dec"]] = [359.99996, 0.00004]  # as stored for the RA/Dec-0 frames
    database.save(df, populated_db)
    database.update(populated_db, archive.root)
    df = database.load(populated_db)
    # the header has a real position, so the footprint is filled in again
    assert df.at[bad, "dec"] == pytest.approx(30.66, abs=0.5)
    assert not ((df["dec"].abs() < 0.01) & ((df["ra"] < 0.01) | (df["ra"] > 359.99))).any()
