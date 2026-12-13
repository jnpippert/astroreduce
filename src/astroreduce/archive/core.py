"""Creating, loading and updating the archive database.

The archive is a directory of nightly folders ``YYYYMMDD`` holding frames
named ``qhy_YYYYMMDDHHMMSS.fits``. The database is a pandas DataFrame
pickled to disk with one row per ingested frame (plus one placeholder row
for a night that had no usable frames, so it is not rescanned).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from pandas import DataFrame

from astropype.logger import logger
from .footprint import FOOTPRINT_COLUMNS, compute_footprint

__all__ = [
    "SCHEMA",
    "BLACKLIST",
    "EXCLUDED_SUBSTRINGS",
    "BIAS_OBJECTS",
    "DARK_OBJECTS",
    "FLAT_OBJECTS",
    "CALIBRATION_OBJECTS",
    "create",
    "load",
    "save",
    "update",
    "observations",
    "frame_types",
    "frame_median",
    "is_blank",
    "delete_frames",
    "frames_under",
    "rename_frames",
]

BLACKLIST = ["qhy_20240312163001.fits"]

# Frames whose OBJECT contains any of these are never ingested (pointing
# models, tests, focus runs, bright-star and exoplanet targets).
EXCLUDED_SUBSTRINGS = ["pm", "test", "foc", "hd", "toi", "tic", "hip","bestfoc"]

# Only these OBJECT names count as bias / dark frames; any other object
# containing "bias" / "dark" (e.g. "bias_manual") is skipped. Older nights
# use the *_pipeline names, newer ones plain "bias" / "dark".
# Sky flats are named "sky".
BIAS_OBJECTS = ["bias_pipeline", "bias"]
DARK_OBJECTS = ["dark_pipeline", "dark"]
FLAT_OBJECTS = ["sky"]
CALIBRATION_OBJECTS = [*BIAS_OBJECTS, *DARK_OBJECTS, *FLAT_OBJECTS]


SCHEMA = {
    "date": "datetime64[ns]",
    "filename": "str",
    "filepath": "str",
    "object": "str",
    "filter": "str",
    "exptime": "float",
    "tempavg": "float",
    "tempmin": "float",
    "tempmax": "float",
    "median": "float",
    "dateobs": "datetime64[ns]",
    "airmass": "float",
    **{column: "float" for column in FOOTPRINT_COLUMNS},
}

_DATE_DIR = re.compile(r"^\d{8}$")

ProgressCallback = Callable[[int, int, str], None]


def _empty() -> DataFrame:
    return pd.DataFrame(columns=list(SCHEMA)).astype(SCHEMA)


def create(
    __name: Path = Path("database.pkl"), overwrite: bool = False, omit: bool = True
) -> Path:
    """Write an empty database to ``__name``.

    If the file exists it is left untouched (``omit=True``), or a
    FileExistsError is raised (``omit=False``), unless ``overwrite`` is set.
    """
    path = Path(__name)
    if path.exists() and not overwrite:
        if not omit:
            raise FileExistsError("File already exists. Use 'overwrite = true'.")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    save(_empty(), path)
    return path


def load(__database: Path) -> DataFrame:
    """Read a database, adding any columns introduced since it was written
    (as NaN) so older pickles keep working."""
    dataframe: DataFrame = pd.read_pickle(Path(__database))
    for column, dtype in SCHEMA.items():
        if column not in dataframe.columns:
            dataframe[column] = pd.Series(np.nan, index=dataframe.index).astype(dtype)
    return dataframe


def save(__dataframe: DataFrame, __database: Path) -> None:
    """Pickle atomically, so a reader never sees a half-written file."""
    path = Path(__database)
    tmp = path.with_name(path.name + ".tmp")
    __dataframe.to_pickle(tmp)
    os.replace(tmp, path)


def observations(__dataframe: DataFrame) -> DataFrame:
    """Rows that are real frames (drops the empty-night placeholders)."""
    return __dataframe[__dataframe["filepath"] != "None"]


def frame_types(__dataframe: DataFrame) -> pd.Series:
    """Per-row frame type: "bias", "dark", "flat", "light" (or "none" for
    empty-night placeholders)."""
    obj = __dataframe["object"].astype(str)
    types = pd.Series("light", index=__dataframe.index, dtype=object)
    types[obj.isin(FLAT_OBJECTS)] = "flat"
    types[obj.isin(BIAS_OBJECTS) | obj.str.startswith("bias")] = "bias"
    types[obj.isin(DARK_OBJECTS) | obj.str.startswith("dark")] = "dark"
    types[__dataframe["filepath"] == "None"] = "none"
    return types


def _header_extras(header: fits.Header) -> dict:
    footprint = compute_footprint(header) or {column: np.nan for column in FOOTPRINT_COLUMNS}
    dateobs = pd.to_datetime(header.get("DATE-OBS"), errors="coerce")
    try:
        airmass = float(header.get("AIRMASS", np.nan))
    except (TypeError, ValueError):
        airmass = np.nan
    return {"dateobs": dateobs, "airmass": airmass, **footprint}


def frame_median(file: Path) -> float:
    """Median of the whole frame (NaN if it cannot be read)."""
    try:
        return float(np.median(fits.getdata(file, memmap=False)))
    except Exception as exc:
        logger.warning(f"database: cannot measure the median of {Path(file).name}: {exc}")
        return np.nan


def is_blank(file: Path) -> bool:
    """True if every pixel of the frame is 0 (a failed readout)."""
    try:
        return not np.any(fits.getdata(file, memmap=False))
    except Exception:
        return False


def _remove_blank(file: Path):
    """All-zero frames are never ingested: they are deleted from the archive."""
    try:
        Path(file).unlink()
        logger.warning(f"database: {Path(file).name} is all zeros - deleted from the archive")
    except OSError as exc:
        logger.warning(f"database: {Path(file).name} is all zeros but could not be deleted: {exc}")


BLANK = "blank"  # _ingest(): the frame was all zeros and has been deleted


def _ingest(file: Path, date: pd.Timestamp) -> dict | str | None:
    """One database row for ``file``, None if the frame is skipped, or BLANK
    if it was all zeros (then it has been deleted from the archive)."""
    filename = file.name
    if filename in BLACKLIST:
        logger.info(f"database: omitting blacklisted {filename}")
        return None
    try:
        header = fits.getheader(file)
    except Exception as exc:
        logger.warning(f"database: cannot read {filename}: {exc}")
        return None

    try:
        obj = str(header["OBJECT"]).strip().lower()
        fil = str(header["FILTER"]).strip()
        exp = float(header["EXPTIME"])
        tempavg = float(header["TEMPAVG"])
        tempmax = float(header["TEMPMAX"])
        tempmin = float(header["TEMPMIN"])
    except (KeyError, TypeError, ValueError):
        return None

    if any(substring in obj for substring in EXCLUDED_SUBSTRINGS):
        return None
    if "bias" in obj and obj not in BIAS_OBJECTS:
        return None
    if "dark" in obj and obj not in DARK_OBJECTS:
        return None
    if "slot" in fil.lower():
        return None

    try:
        data = fits.getdata(file, memmap=False)
    except Exception as exc:
        logger.warning(f"database: cannot read the data of {filename}: {exc}")
        return None
    if not np.any(data):
        _remove_blank(file)
        return BLANK
    median = float(np.median(data))

    return {
        "date": date,
        "filename": filename,
        "filepath": str(file),
        "object": obj,
        "filter": fil,
        "exptime": exp,
        "tempavg": tempavg,
        "tempmin": tempmin,
        "tempmax": tempmax,
        "median": median,
        **_header_extras(header),
    }


def _placeholder(date: pd.Timestamp) -> dict:
    return {
        "date": date,
        "filename": "None",
        "filepath": "None",
        "object": "None",
        "filter": "None",
        "exptime": np.nan,
        "tempavg": -1.0,
        "tempmin": -1.0,
        "tempmax": -1.0,
        "median": 0.0,
    }


def _append_rows(dataframe: DataFrame, rows: list[dict]) -> DataFrame:
    new = pd.DataFrame(rows, columns=list(SCHEMA)).astype(SCHEMA)
    if dataframe.empty:
        return new
    return pd.concat([dataframe, new], ignore_index=True)


def _backfill(
    dataframe: DataFrame,
    progress: ProgressCallback | None,
    should_stop: Callable[[], bool] | None,
) -> int:
    """Fill footprint/dateobs/airmass for rows ingested before those columns
    existed. Reads headers only. Returns the number of rows filled."""
    missing = dataframe.index[(dataframe["filepath"] != "None") & dataframe["ra"].isna()]
    if not len(missing):
        return 0
    filled = 0
    for n, idx in enumerate(missing):
        if should_stop and should_stop():
            break
        filepath = Path(dataframe.at[idx, "filepath"])
        if progress:
            progress(n, len(missing), f"footprint {filepath.name}")
        try:
            header = fits.getheader(filepath)
        except Exception:
            continue
        extras = _header_extras(header)
        if np.isnan(extras["ra"]):
            continue
        for column, value in extras.items():
            dataframe.at[idx, column] = value
        filled += 1
    return filled


NULL_POSITION_TOLERANCE = 0.01  # deg


def _clear_null_footprints(dataframe: DataFrame) -> int:
    """Footprints stored at RA = Dec = 0 come from headers without a real
    position (see compute_footprint); set them back to NaN. Returns how many
    rows were cleared."""
    ra, dec = dataframe["ra"], dataframe["dec"]
    null = (dec.abs() < NULL_POSITION_TOLERANCE) & (
        (ra < NULL_POSITION_TOLERANCE) | (ra > 360.0 - NULL_POSITION_TOLERANCE)
    )
    if null.any():
        dataframe.loc[null, FOOTPRINT_COLUMNS] = np.nan
    return int(null.sum())


def _missing_medians(dataframe: DataFrame) -> pd.Index:
    """Rows whose median is missing (NaN) or 0: light frames ingested before
    every frame got a median, frames whose median could not be read, and
    frames that may be all zeros."""
    median = dataframe["median"]
    return dataframe.index[(dataframe["filepath"] != "None") & (median.isna() | (median == 0.0))]


def _backfill_medians(dataframe, rows, progress, should_stop) -> tuple[int, list]:
    """Measure the missing medians. Returns (filled, blank row labels); blank
    frames are deleted from the archive, their rows still need dropping."""
    filled, blank = 0, []
    for n, idx in enumerate(rows):
        if should_stop and should_stop():
            break
        filepath = Path(dataframe.at[idx, "filepath"])
        if progress:
            progress(n, len(rows), f"median {filepath.name}")
        try:
            data = fits.getdata(filepath, memmap=False)
        except Exception:
            continue  # unreadable: stays NaN, tried again next update
        if not np.any(data):
            _remove_blank(filepath)
            blank.append(idx)
            continue
        median = float(np.median(data))
        if median == 0 and dataframe.at[idx, "object"] in CALIBRATION_OBJECTS:
            continue  # a real 0 level, already known
        dataframe.at[idx, "median"] = median
        filled += 1
    return filled, blank


def _drop_rows(dataframe: DataFrame, drop: pd.Series) -> DataFrame:
    """Drop rows; a night that loses all its frames keeps a placeholder row,
    so update() does not ingest it again."""
    nights = set(dataframe.loc[drop, "date"])
    kept = dataframe[~drop]
    emptied = [n for n in nights if not (kept["date"] == n).any()]
    if emptied:
        kept = _append_rows(kept, [_placeholder(pd.Timestamp(n)) for n in sorted(emptied)])
    return kept.reset_index(drop=True)


def delete_frames(
    __database: Path, filepaths: list, remove_file: Callable[[Path], None] | None = None
) -> dict:
    """
    Remove frames from the database (and, with `remove_file`, from the archive).

    A night that loses all its frames keeps a placeholder row, so the next
    update() does not ingest the night again: deleted frames stay deleted.

    Parameters
    ----------
    filepaths : list
        The frames' ``filepath`` values.
    remove_file : callable, optional
        Called with each file's path to remove it from the archive (e.g. move
        it to the trash). Exceptions are collected, not raised.

    Returns
    -------
    result : dict
        ``removed`` (rows dropped), ``files`` (files removed from the
        archive) and ``errors`` (list of (path, message)).
    """
    database = Path(__database)
    dataframe = load(database)
    targets = {str(p) for p in filepaths}
    drop = dataframe["filepath"].isin(targets)
    save(_drop_rows(dataframe, drop), database)
    result = {"removed": int(drop.sum()), "files": 0, "errors": []}
    logger.info(f"database: removed {result['removed']} frames from {database.name}")

    if remove_file is not None:
        for path in sorted(targets):
            try:
                remove_file(Path(path))
                result["files"] += 1
            except Exception as exc:
                result["errors"].append((path, str(exc)))
                logger.warning(f"database: could not remove {path} from the archive: {exc}")
        logger.info(f"database: removed {result['files']} files from the archive")
    try:
        from .fields import load_fields

        load_fields(database)  # target outlines follow the smaller database
    except Exception:
        logger.exception("database: could not rebuild target footprints")
    return result


def _under(filepaths: pd.Series, path) -> pd.Series:
    """Rows whose file is `path` or lies inside the directory `path`."""
    path = str(Path(path))
    return (filepaths == path) | filepaths.str.startswith(path.rstrip("/") + "/")


def frames_under(__database: Path, paths: list) -> list[str]:
    """Database filepaths that are one of `paths` or inside one of them."""
    dataframe = load(__database)
    mask = pd.Series(False, index=dataframe.index)
    for path in paths:
        mask |= _under(dataframe["filepath"], path)
    return list(dataframe.loc[mask, "filepath"])


def rename_frames(__database: Path, old, new) -> int:
    """Follow a renamed/moved file or directory in the database. Returns the
    number of rows changed."""
    database = Path(__database)
    dataframe = load(database)
    old, new = str(Path(old)), str(Path(new))
    mask = _under(dataframe["filepath"], old)
    if not mask.any():
        return 0
    dataframe.loc[mask, "filepath"] = [new + p[len(old):] for p in dataframe.loc[mask, "filepath"]]
    dataframe.loc[mask, "filename"] = [Path(p).name for p in dataframe.loc[mask, "filepath"]]
    save(dataframe, database)
    logger.info(f"database: {int(mask.sum())} frames follow {Path(old).name} -> {Path(new).name}")
    return int(mask.sum())


def update(
    __database: Path,
    __archivepath: Path,
    *,
    backfill: bool = True,
    progress: ProgressCallback | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Ingest every night in the archive that is not in the database yet.

    The database is created if it does not exist and saved after every
    night, so an interrupted update loses at most the night in progress.

    Parameters
    ----------
    backfill : also compute footprints for existing rows that lack them.
    progress : called as ``progress(done, total, message)``.
    should_stop : polled between files; return True to stop early.

    Returns
    -------
    summary : dict with ``nights``, ``added``, ``backfilled``, ``medians``,
        ``blank``, ``skipped`` (paths of frames in the new nights that were not
        ingested) and ``stopped``.
    """
    database = Path(__database)
    summary = _update(database, Path(__archivepath), backfill=backfill, progress=progress, should_stop=should_stop)
    # per-target outlines for sky plots; skipped when the sidecar still
    # matches the database file (nothing changed)
    try:
        from .fields import load_fields

        fields = load_fields(database)
        logger.info(f"database: footprints of {fields['object'].nunique()} targets up to date")
    except Exception:
        logger.exception("database: could not build target footprints")
    return summary


def _update(database: Path, archive: Path, *, backfill, progress, should_stop) -> dict:
    if not archive.is_dir():
        raise FileNotFoundError(f"Archive path {archive} does not exist.")
    create(database)
    dataframe = load(database)
    # "skipped": paths of frames in the newly added nights that were not
    # ingested (excluded, unreadable, ...); the GUI offers to delete them
    summary = {"nights": 0, "added": 0, "backfilled": 0, "medians": 0, "blank": 0, "skipped": [], "stopped": False}

    def stopped() -> bool:
        if should_stop and should_stop():
            summary["stopped"] = True
            return True
        return False

    if backfill and len(missing_medians := _missing_medians(dataframe)):
        summary["medians"], blank = _backfill_medians(dataframe, missing_medians, progress, should_stop)
        if summary["medians"]:
            logger.info(f"database: measured the median of {summary['medians']} existing frames")
        if blank:
            dataframe = _drop_rows(dataframe, dataframe.index.isin(blank))
            summary["blank"] += len(blank)
        save(dataframe, database)
        if stopped():
            return summary

    if backfill and (cleared := _clear_null_footprints(dataframe)):
        logger.info(f"database: removed {cleared} footprints at RA = Dec = 0 (no position in the header)")
        save(dataframe, database)

    if backfill and dataframe["ra"].isna().any():
        summary["backfilled"] = _backfill(dataframe, progress, should_stop)
        if summary["backfilled"]:
            logger.info(f"database: added footprints to {summary['backfilled']} existing frames")
            save(dataframe, database)
        if stopped():
            return summary

    known = set(pd.to_datetime(dataframe["date"]).dt.normalize())
    nights = sorted(
        d.name
        for d in archive.iterdir()
        if d.is_dir() and _DATE_DIR.match(d.name) and pd.Timestamp(d.name) not in known
    )
    if not nights:
        logger.info("database: up to date, no new nights in the archive")
        return summary

    files_per_night = {
        night: sorted(
            f
            for f in archive.joinpath(night).iterdir()
            if f.is_file() and f.name.startswith("qhy") and f.name.endswith(".fits")
        )
        for night in nights
    }
    total = sum(len(files) for files in files_per_night.values())
    done = 0

    for night, files in files_per_night.items():
        date = pd.Timestamp(night)
        logger.info(f"database: adding observations from {night} ({len(files)} files)")
        rows, skipped = [], []
        for file in files:
            if stopped():
                logger.info(f"database: update stopped, {night} not saved")
                return summary
            if progress:
                progress(done, total, f"{night}/{file.name}")
            row = _ingest(file, date)
            done += 1
            if row is BLANK:
                summary["blank"] += 1
            elif row is None:
                skipped.append(str(file))
            else:
                rows.append(row)
        dataframe = _append_rows(dataframe, rows or [_placeholder(date)])
        save(dataframe, database)
        summary["nights"] += 1
        summary["added"] += len(rows)
        summary["skipped"] += skipped
        logger.info(f"database: {night} -> {len(rows)} frames added")

    if progress:
        progress(total, total, "done")
    logger.info(
        f"database: update finished, {summary['added']} frames from {summary['nights']} nights"
    )
    return summary
