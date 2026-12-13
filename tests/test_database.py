from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from astroreduce import archive as database
from conftest import write_frame


# ---------------------------------------------------------------- create/load


def test_create_writes_empty_schema(db_path):
    path = database.create(db_path)
    df = database.load(path)
    assert df.empty
    assert list(df.columns) == list(database.SCHEMA)


def test_create_respects_existing_file(db_path):
    database.create(db_path)
    database.save(pd.DataFrame({"x": [1]}), db_path)
    database.create(db_path)  # omit=True: untouched
    assert "x" in pd.read_pickle(db_path).columns
    with pytest.raises(FileExistsError):
        database.create(db_path, omit=False)
    database.create(db_path, overwrite=True)
    assert "x" not in pd.read_pickle(db_path).columns


def test_load_adds_missing_columns(db_path):
    db_path.parent.mkdir(parents=True)
    pd.DataFrame({"date": [pd.Timestamp("20240101")], "filepath": ["a.fits"], "object": ["m1"]}).to_pickle(db_path)
    df = database.load(db_path)
    for column in database.SCHEMA:
        assert column in df.columns
    assert np.isnan(df.at[0, "ra"])


def test_save_is_atomic(db_path):
    db_path.parent.mkdir(parents=True)
    database.save(pd.DataFrame({"x": [1]}), db_path)
    assert not db_path.with_name(db_path.name + ".tmp").exists()


# ---------------------------------------------------------------------- update


def test_update_ingests_archive(archive, db_path):
    summary = database.update(db_path, archive.root)
    df = database.load(db_path)
    skipped = summary.pop("skipped")
    assert summary == {"nights": 3, "added": 22, "backfilled": 0, "medians": 0, "blank": 0, "stopped": False}
    # the five skipped qhy frames (TOI, focus, bias_manual, filter slot, test);
    # files that are not qhy*.fits are clutter and not reported
    assert sorted(Path(p).name for p in skipped) == [
        "qhy_20261202220000.fits",
        "qhy_20261202220100.fits",
        "qhy_20261202220200.fits",
        "qhy_20261202220300.fits",
        "qhy_20261204200000.fits",
    ]
    assert all(Path(p).exists() for p in skipped)  # the update itself deletes nothing
    assert len(df) == 23  # 22 frames + 1 placeholder for the empty night

    frames = database.observations(df)
    counts = frames.groupby("object").size().to_dict()
    assert counts == {"m33": 5, "m15": 4, "sky": 1, "bias_pipeline": 6, "dark_pipeline": 6}
    # skipped: TOI, focus, unknown bias name, filter slot, "test", non-qhy files
    assert not frames["object"].str.contains("toi|foc|test").any()
    assert (frames["object"] != "bias_manual").all()
    assert not frames["filename"].str.startswith("other").any()


def test_update_stores_footprints_and_metadata(populated_db):
    df = database.observations(database.load(populated_db))
    lights = df[df["object"] == "m33"]
    assert lights[database.FOOTPRINT_COLUMNS].notna().all().all()
    assert lights["ra"].to_numpy() == pytest.approx(23.46, abs=1e-6)
    assert (lights["airmass"] == 1.2).all()
    assert lights["dateobs"].min() == pd.Timestamp("2026-12-02T20:00:00")
    # sky flat has no WCS but a telescope pointing -> fallback footprint
    assert df.loc[df["object"] == "sky", "ra"].notna().all()


def test_update_measures_medians_of_all_frames(populated_db):
    df = database.load(populated_db)
    bias = df[df["object"] == "bias_pipeline"].sort_values("filename")
    assert bias["median"].tolist() == [500, 501, 502, 503, 504, 505]
    assert (df.loc[df["object"] == "m33", "median"] == 1000).all()  # lights too


def test_placeholder_for_empty_night(populated_db):
    df = database.load(populated_db)
    placeholder = df[df["filepath"] == "None"]
    assert len(placeholder) == 1
    assert placeholder["date"].iloc[0] == pd.Timestamp("20261204")
    assert np.isnan(placeholder["exptime"].iloc[0])
    assert df["exptime"].dtype == np.float64


def test_update_is_incremental(archive, populated_db):
    assert database.update(populated_db, archive.root)["added"] == 0
    archive.add("20261205", "200000", obj="M97", filt="H", exptime=300)
    summary = database.update(populated_db, archive.root)
    assert summary["nights"] == 1 and summary["added"] == 1
    assert len(database.load(populated_db)) == 24


def test_update_reports_progress(archive, db_path):
    calls = []
    database.update(db_path, archive.root, progress=lambda done, total, msg: calls.append((done, total, msg)))
    total = sum(len(files) for files in archive.nights.values())
    assert calls[-1] == (total, total, "done")
    assert [c[0] for c in calls[:-1]] == list(range(total))


def test_update_can_be_stopped(archive, db_path):
    seen = []

    def should_stop():
        seen.append(1)
        return len(seen) > 24  # first night has 22 files, stop inside the second (4)

    summary = database.update(db_path, archive.root, should_stop=should_stop)
    assert summary["stopped"]
    df = database.load(db_path)
    assert set(df["date"].dt.strftime("%Y%m%d")) == {"20261202"}  # partial night not saved
    # resuming picks up where it left off
    assert database.update(db_path, archive.root)["nights"] == 2


def test_update_backfills_old_databases(archive, populated_db):
    df = database.load(populated_db)
    old = df.drop(columns=[*database.FOOTPRINT_COLUMNS, "dateobs", "airmass"])
    old.to_pickle(populated_db)
    summary = database.update(populated_db, archive.root)
    assert summary["backfilled"] == 22
    refreshed = database.observations(database.load(populated_db))
    assert refreshed["ra"].notna().all()


def test_plain_and_pipeline_calibration_names(tmp_path, db_path):
    """Newer nights name calibrations plain "bias"/"dark", older ones
    "*_pipeline"; both must be ingested, measured and selectable."""
    arc = tmp_path / "arc"
    for i in range(3):
        write_frame(arc / "20261209" / f"qhy_2026120906000{i}.fits", obj="bias", filt="O", exptime=0, level=700)
        write_frame(arc / "20261209" / f"qhy_2026120906100{i}.fits", obj="bias_pipeline", filt="O", exptime=0, level=710)
        write_frame(arc / "20261209" / f"qhy_2026120907000{i}.fits", obj="dark", filt="O", exptime=120, level=800)
        write_frame(arc / "20261209" / f"qhy_2026120907100{i}.fits", obj="dark_pipeline", filt="O", exptime=120, level=810)
    write_frame(arc / "20261209" / "qhy_20261209080000.fits", obj="dark_manual", filt="O", exptime=120)
    database.update(db_path, arc)
    df = database.load(db_path)
    assert sorted(df["object"].unique()) == ["bias", "bias_pipeline", "dark", "dark_pipeline"]
    assert (df["median"] > 0).all()
    assert database.frame_types(df).value_counts().to_dict() == {"bias": 6, "dark": 6}
    assert len(database.select_bias(db_path)) == 6
    assert len(database.select_darks(db_path, 120)) == 6


def test_update_honours_blacklist(archive, db_path, monkeypatch):
    target = archive.nights["20261202"][0]
    monkeypatch.setattr(database.core, "BLACKLIST", [target.name])
    database.update(db_path, archive.root)
    assert target.name not in set(database.load(db_path)["filename"])


def test_update_skips_unreadable_files(archive, db_path):
    (archive.root / "20261202" / "qhy_20261202235959.fits").write_bytes(b"garbage")
    assert database.update(db_path, archive.root)["added"] == 22


def test_update_missing_archive(db_path, tmp_path):
    with pytest.raises(FileNotFoundError):
        database.update(db_path, tmp_path / "nope")


def test_frame_types(populated_db):
    df = database.load(populated_db)
    types = database.frame_types(df)
    assert types.value_counts().to_dict() == {"light": 9, "bias": 6, "dark": 6, "flat": 1, "none": 1}


# ---------------------------------------------------------------------- query


def test_select_operators():
    df = pd.DataFrame({"a": [1, 2, 3]})
    assert database.select(df, "a", 2, ">=")["a"].tolist() == [2, 3]
    with pytest.raises(ValueError):
        database.select(df, "a", 2, "~")


def test_select_bias_and_darks(populated_db):
    assert len(database.select_bias(populated_db)) == 6
    assert len(database.select_bias(populated_db, 5, 4)) == 4
    assert database.select_bias(populated_db, 10) == []
    assert len(database.select_darks(populated_db, 120)) == 6
    assert database.select_darks(populated_db, 300) == []


def test_select_lights(populated_db):
    files = database.select_lights(populated_db, "M33", "r", "20261202", 60)
    assert len(files) == 3
    assert all(f.endswith(".fits") for f in files)
    assert database.select_lights(populated_db, "M33", "r", "20261203", 60) == []


def test_get_observed_dates(populated_db):
    assert database.get_observed_dates(populated_db, "M15", "g", "120") == "20261203"


def test_show_observed_objects(populated_db):
    summary = database.show_observed_objects(populated_db, "m33")
    assert summary.set_index("filter")["count"].to_dict() == {"H": 2, "r": 3}


def test_select_flats_between_cutover_dates(tmp_path, db_path):
    """Dates inside the 2023-12-20 .. 2024-01-09 window must compare against
    real dates (this used to build Timestamps from integers = 1970)."""
    for night in ("20231222", "20231228", "20240115"):
        for i in range(5):
            write_frame(tmp_path / "arc" / night / f"qhy_{night}1700{i:02d}.fits", level=20000, obj="sky", filt="r", exptime=2 + i)
    database.update(db_path, tmp_path / "arc")
    files, date = database.select_flats(db_path, "r", "20231227")
    assert date == "20231228"
    assert len(files) == 5
    files, date = database.select_flats(db_path, "r", "20240120")
    assert date == "20240115"


def test_update_backfills_missing_light_medians(populated_db, archive):
    df = database.load(populated_db)
    lights = df["object"] == "m33"
    df.loc[lights, "median"] = 0.0  # as stored before every frame got a median
    df.loc[df["object"] == "bias_pipeline", "median"] = 0.0  # re-measured too
    database.save(df, populated_db)
    summary = database.update(populated_db, archive.root)
    assert summary["medians"] == lights.sum() + 6
    df = database.load(populated_db)
    assert (df.loc[df["object"] == "m33", "median"] == 1000).all()
    assert df.loc[df["object"] == "bias_pipeline", "median"].tolist() == [500, 501, 502, 503, 504, 505]
    assert database.update(populated_db, archive.root)["medians"] == 0  # nothing left to do


def test_frame_median_of_unreadable_file(tmp_path):
    (tmp_path / "broken.fits").write_text("not fits")
    assert np.isnan(database.frame_median(tmp_path / "broken.fits"))


def test_delete_frames_from_database(populated_db, archive):
    df = database.observations(database.load(populated_db))
    m15 = list(df.loc[df["object"] == "m15", "filepath"])  # all frames of night 20261203
    one_m33 = df.loc[df["object"] == "m33", "filepath"].iloc[0]
    result = database.delete_frames(populated_db, [*m15, one_m33])
    assert result == {"removed": 5, "files": 0, "errors": []}
    after = database.load(populated_db)
    real = database.observations(after)
    assert len(real) == len(df) - 5 and one_m33 not in set(real["filepath"])
    # the emptied night keeps a placeholder, so update() does not bring the frames back
    assert (after["date"] == pd.Timestamp("20261203")).sum() == 1
    assert database.update(populated_db, archive.root)["added"] == 0
    assert len(database.observations(database.load(populated_db))) == len(df) - 5
    assert all(Path(f).exists() for f in m15)  # archive untouched


def test_delete_frames_from_archive(populated_db):
    df = database.observations(database.load(populated_db))
    files = list(df.loc[df["object"] == "m33", "filepath"].iloc[:2])
    removed = []

    def remove(path):
        if path.name == Path(files[1]).name:
            raise OSError("read-only volume")
        path.unlink()
        removed.append(path)

    result = database.delete_frames(populated_db, files, remove_file=remove)
    assert result["removed"] == 2 and result["files"] == 1
    assert result["errors"] == [(files[1], "read-only volume")]
    assert not Path(files[0]).exists() and Path(files[1]).exists()


def _blank(path):
    write_frame(path, level=0.0)
    return path


def test_update_deletes_all_zero_frames(archive, db_path):
    blank_light = _blank(archive.root / "20261202" / "qhy_20261202230000.fits")
    blank_night = _blank(archive.root / "20261205" / "qhy_20261205200000.fits")
    summary = database.update(db_path, archive.root)
    assert summary["blank"] == 2 and summary["added"] == 22
    assert not blank_light.exists() and not blank_night.exists()
    df = database.load(db_path)
    assert blank_light.name not in set(df["filename"])
    # the night with only a blank frame is known now (placeholder), not rescanned
    assert (df["date"] == pd.Timestamp("20261205")).sum() == 1
    assert database.update(db_path, archive.root)["blank"] == 0


def test_update_deletes_all_zero_frames_already_in_the_database(populated_db, archive):
    df = database.load(populated_db)
    bias = df[df["object"] == "bias_pipeline"]
    path = Path(bias["filepath"].iloc[0])
    _blank(path)  # e.g. ingested before the check existed
    df.loc[bias.index[0], "median"] = 0.0
    database.save(df, populated_db)
    summary = database.update(populated_db, archive.root)
    assert summary["blank"] == 1 and not path.exists()
    assert path.name not in set(database.load(populated_db)["filename"])


def test_frames_with_a_dark_centre_are_kept(tmp_path):
    frame = write_frame(tmp_path / "f.fits", level=0.0)
    data = np.zeros((40, 60), dtype=np.float32)
    data[0, 0] = 5
    from astropy.io import fits

    fits.writeto(frame, data, fits.getheader(frame), overwrite=True)
    assert not database.is_blank(frame)
    assert database.is_blank(_blank(tmp_path / "g.fits"))


def _write_uint16(path, data, **header):
    """A frame stored like the QHY camera does: int16 with BZERO = 32768."""
    from astropy.io import fits

    from conftest import make_header

    path.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=data.astype(np.uint16), header=make_header(**header)).writeto(path, overwrite=True)
    assert fits.getheader(path)["BZERO"] == 32768
    return path


def test_median_and_blank_of_uint16_frames(tmp_path):
    data = np.full((40, 60), 348, dtype=np.uint16)
    data[0, :10] = 60000
    frame = _write_uint16(tmp_path / "raw.fits", data)
    assert database.frame_median(frame) == 348.0
    assert not database.is_blank(frame)
    assert database.is_blank(_write_uint16(tmp_path / "zero.fits", np.zeros((40, 60))))


def test_update_measures_uint16_frames_and_deletes_blank_ones(tmp_path):
    root = tmp_path / "archive"
    night = root / "20261202"
    _write_uint16(night / "qhy_20261202200000.fits", np.full((40, 60), 348), obj="M15")
    _write_uint16(night / "qhy_20261202200100.fits", np.full((40, 60), 1200), obj="sky", wcs=False)
    blank = _write_uint16(night / "qhy_20261202200200.fits", np.zeros((40, 60)), obj="M15")
    db = tmp_path / "db.pkl"
    summary = database.update(db, root)
    assert summary["added"] == 2 and summary["blank"] == 1 and not blank.exists()
    df = database.load(db).set_index("object")
    assert df.loc["m15", "median"] == 348 and df.loc["sky", "median"] == 1200


def test_update_remeasures_nan_medians(populated_db, archive):
    df = database.load(populated_db)
    df["median"] = np.nan  # e.g. written by a version that could not read them
    database.save(df, populated_db)
    summary = database.update(populated_db, archive.root)
    assert summary["medians"] == len(database.observations(df))
    assert database.observations(database.load(populated_db))["median"].notna().all()
