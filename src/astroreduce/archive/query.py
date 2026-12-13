"""Queries on the archive database: picking calibration frames and lights,
and listing what was observed. The legacy functions take the database path
and read it fresh each call; the selection helpers at the bottom (used by
astroreduce's Selection tab) take an already loaded DataFrame, so a GUI can
narrow object -> filter -> exposure -> nights without re-reading the file."""

from __future__ import annotations

import operator as op
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pandas import DataFrame

from astropype.logger import logger
from .core import BIAS_OBJECTS, DARK_OBJECTS, frame_types, load, save

__all__ = [
    "select",
    "extract",
    "show",
    "select_bias",
    "select_darks",
    "select_flats",
    "select_lights",
    "sort",
    "show_observed_objects",
    "get_observed_dates",
    "night_string",
    "light_frames",
    "observed_objects",
    "observed_filters",
    "observed_exptimes",
    "observed_nights",
    "select_light_frames",
    "observation_summary",
    "FLAT_MEDIAN_RANGE",
    "bias_frames",
    "dark_frames",
    "flat_nights",
    "flat_frames",
]

# sky flats with a median outside this range are empty or saturated
FLAT_MEDIAN_RANGE = (1000.0, 60000.0)


def select(__dataframe: DataFrame, column: str, value: Any, operator: str) -> DataFrame:
    operators = {
        "==": op.eq,
        "!=": op.ne,
        ">": op.gt,
        "<": op.lt,
        ">=": op.ge,
        "<=": op.le,
    }
    if operator not in operators:
        raise ValueError("Invalid operator")
    return __dataframe[operators[operator](__dataframe[column], value)]


def extract(__dataframe: DataFrame, column: str, distinct: bool = True) -> list:
    if distinct:
        return list(__dataframe[column].drop_duplicates().values)
    return list(__dataframe[column].values)


def show(__database: Path, __date: str = None) -> DataFrame:
    pd.set_option("display.max_rows", None)
    database = load(__database)
    if __date is not None:
        database = select(database, "date", pd.Timestamp(__date), "==")
    print(database)
    return database


def select_flat_date_candidates(
    __database: Path,
    __filter: str,
    __date: str,
    __minnum: int = 5,
) -> DataFrame:
    dataframe = select(load(__database), "object", "sky", "==")
    if pd.Timestamp(__date) >= pd.Timestamp("20240110"):
        logger.info("database: considering dates only younger than 2024.01.10")
        dataframe = select(dataframe, "date", pd.Timestamp("20240110"), ">=")
    if pd.Timestamp(__date) <= pd.Timestamp("20231219"):
        logger.info("database: considering dates only older than 2023.12.19")
        dataframe = select(dataframe, "date", pd.Timestamp("20231219"), "<=")
    if pd.Timestamp(__date) > pd.Timestamp("20231219") and pd.Timestamp(
        __date
    ) < pd.Timestamp("20240110"):
        logger.info("database: considering dates between 2023.12.20 and 2024.01.09")
        dataframe = select(dataframe, "date", pd.Timestamp("20231219"), ">")
        dataframe = select(dataframe, "date", pd.Timestamp("20240110"), "<")
    dataframe = select(dataframe, "filter", __filter, "==")
    dataframe = select(dataframe, "median", 16500, ">=")
    dataframe = select(dataframe, "median", 23500, "<=")
    return dataframe.groupby("date").filter(lambda x: len(x) >= __minnum)


def collect_flat_frames(
    __dataframe: DataFrame, __date: str, __maxnum: int = 10
) -> tuple:
    date = pd.Timestamp(__date)
    dataframe = __dataframe["date"].drop_duplicates()
    date = __dataframe.loc[(abs((dataframe - date)).idxmin()), "date"]
    dataframe = select(__dataframe, "date", date, "==")
    dataframe = dataframe.sort_values("exptime", ascending=True)
    return list(dataframe["filepath"].values[:__maxnum]), datetime(
        date.year, date.month, date.day
    ).strftime("%Y%m%d")


def select_bias(__database: Path, __minnum: int = 5, __maxnum: int = 20):
    dataframe = load(__database)
    dataframe = dataframe[dataframe["object"].isin(BIAS_OBJECTS)]
    dataframe = select(dataframe, "exptime", 0.0, "==")
    dataframe = select(dataframe, "filter", "O", "==")
    dataframe = select(dataframe, "median", 0.0, "!=")
    dataframe = dataframe.sort_values("tempavg", ascending=True)
    if len(dataframe) > __maxnum:
        return list(dataframe["filepath"].values[:__maxnum])
    if len(dataframe) < __minnum:
        return []
    return list(dataframe["filepath"].values)


def select_darks(
    __database: Path,
    __exptime: float,
    __minnum: int = 5,
    __maxnum: int = 20,
):
    dataframe = load(__database)
    dataframe = dataframe[dataframe["object"].isin(DARK_OBJECTS)]
    dataframe = select(dataframe, "exptime", float(__exptime), "==")
    dataframe = select(dataframe, "median", 0.0, "!=")
    dataframe = select(dataframe, "filter", "O", "==")
    dataframe = dataframe.sort_values("tempavg", ascending=True)
    if len(dataframe) > __maxnum:
        return list(dataframe["filepath"].values[:__maxnum])
    if len(dataframe) < __minnum:
        return []
    return list(dataframe["filepath"].values)


def select_flats(__database: Path, __filter: str, __date: str, __minnum: int = 5):
    dataframe = select_flat_date_candidates(__database, __filter, __date, __minnum)
    return collect_flat_frames(dataframe, __date)


def select_lights(
    __database: Path, __object: str, __filter: str, __date: str, __exptime: float
):
    dataframe = select(load(__database), "object", __object.lower(), "==")
    dataframe = select(dataframe, "date", pd.Timestamp(__date), "==")
    dataframe = select(dataframe, "filter", __filter, "==")
    dataframe = select(dataframe, "exptime", float(__exptime), "==")
    return list(dataframe["filepath"].values)


def sort(__database: Path, __columns: list, __ascending: list):
    dataframe: DataFrame = load(__database)
    dataframe = dataframe.sort_values(__columns, ascending=__ascending)
    save(dataframe, __database)


def show_observed_objects(
    __database: Path, __object: str = None, __filter: str = None, __date: str = None
):
    pd.set_option("display.max_rows", None)
    df = load(__database)
    df = df[["date", "object", "exptime", "filter", "median"]]
    df = select(df, "object", "None", "!=")
    if isinstance(__date, str):
        df = select(df, "date", pd.Timestamp(__date), "==")
    if isinstance(__object, str):
        __object = __object.lower()
        __object = __object.split("_")[0]
        df = df[df["object"].str.contains(__object) == True]
    if isinstance(__filter, str):
        df = select(df, "filter", __filter, "==")
    df = (
        df.groupby(["object", "exptime", "filter"])["exptime"]
        .count()
        .reset_index(name="count")
    )
    df = df.sort_values(["object", "filter", "count"], ascending=[True, True, True])
    print(df)
    return df


def get_observed_dates(__database: Path, __object: str, __filter: str, __exptime: str):
    df = load(__database)
    df = df[["date", "object", "exptime", "filter"]]
    df = select(df, "object", __object.lower(), "==")
    df = select(df, "exptime", float(__exptime), "==")
    df = select(df, "filter", __filter, "==")
    dates = df["date"].drop_duplicates().values
    strdates = ""
    for date in dates:
        date = pd.Timestamp(date)
        strdates += datetime(date.year, date.month, date.day).strftime("%Y%m%d")
        strdates += ","
    strdates = strdates.removesuffix(",")
    print(strdates)
    return strdates


# ---------------------------------------------------------------- selection


def night_string(date) -> str:
    """Archive night folder name (YYYYMMDD) of a date."""
    return pd.Timestamp(date).strftime("%Y%m%d")


def light_frames(dataframe: DataFrame) -> DataFrame:
    """Science (light) frames only: no bias/dark/flat, no placeholder rows."""
    return dataframe[frame_types(dataframe) == "light"]


def _narrow(
    dataframe: DataFrame, object: str | None = None, filter: str | None = None, exptime: float | None = None
) -> DataFrame:
    df = light_frames(dataframe)
    if object is not None:
        df = df[df["object"] == str(object).lower()]
    if filter is not None:
        df = df[df["filter"] == filter]
    if exptime is not None:
        df = df[df["exptime"] == float(exptime)]
    return df


def _summary(df: DataFrame, by: str) -> DataFrame:
    summary = df.groupby(by).agg(frames=("filepath", "size"), exposure=("exptime", "sum"))
    return summary.reset_index()


def observed_objects(dataframe: DataFrame) -> DataFrame:
    """Observed targets with frame count and total exposure [s], most
    exposed first. Columns: object, frames, exposure."""
    summary = _summary(_narrow(dataframe), "object")
    return summary.sort_values(["exposure", "object"], ascending=[False, True]).reset_index(drop=True)


def observed_filters(dataframe: DataFrame, object: str) -> DataFrame:
    """Filters a target was observed in. Columns: filter, frames, exposure."""
    summary = _summary(_narrow(dataframe, object), "filter")
    return summary.sort_values(["exposure", "filter"], ascending=[False, True]).reset_index(drop=True)


def observed_exptimes(dataframe: DataFrame, object: str, filter: str) -> DataFrame:
    """Exposure times of a target in a filter. Columns: exptime, frames,
    exposure (most frames first)."""
    summary = _summary(_narrow(dataframe, object, filter), "exptime")
    return summary.sort_values(["frames", "exptime"], ascending=[False, False]).reset_index(drop=True)


def observed_nights(dataframe: DataFrame, object: str, filter: str, exptime: float) -> DataFrame:
    """Nights with lights of a target/filter/exposure time. Columns: night
    (YYYYMMDD), frames, exposure; oldest first."""
    df = _narrow(dataframe, object, filter, exptime).copy()
    df["night"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")
    return _summary(df, "night").sort_values("night").reset_index(drop=True)


def select_light_frames(
    dataframe: DataFrame, object: str, filter: str, exptime: float, nights: list[str] | None = None
) -> list[str]:
    """File paths of the matching lights, optionally limited to the given
    nights (YYYYMMDD), in observation order."""
    df = _narrow(dataframe, object, filter, exptime)
    if nights is not None:
        df = df[pd.to_datetime(df["date"]).dt.strftime("%Y%m%d").isin(list(nights))]
    if "dateobs" in df.columns:
        df = df.sort_values(["dateobs", "filepath"], na_position="last")
    return list(df["filepath"].values)


def observation_summary(dataframe: DataFrame) -> DataFrame:
    """One row per object / filter / exposure time with the number of
    frames, total time [h] and number of nights. Columns: object, filter,
    exptime, frames, total_h, nights."""
    columns = ["object", "filter", "exptime", "frames", "total_h", "nights"]
    if dataframe.empty:
        return pd.DataFrame(columns=columns)
    grouped = dataframe.groupby(["object", "filter", "exptime"], dropna=False)
    summary = grouped.agg(frames=("filepath", "size"), nights=("date", "nunique")).reset_index()
    summary["total_h"] = summary["frames"] * summary["exptime"] / 3600
    return summary[columns].sort_values(["object", "filter", "exptime"]).reset_index(drop=True)


# --- calibration frames for the pipeline (DataFrame in, file paths out) ---


def _usable(df: DataFrame, kind: str) -> DataFrame:
    df = df[frame_types(df) == kind]
    return df[df["median"].astype(float) != 0.0]


def bias_frames(dataframe: DataFrame, maxnum: int = 20, minnum: int = 3) -> list:
    """Up to `maxnum` bias frames, coldest sensor first; [] if fewer than `minnum`."""
    df = _usable(dataframe, "bias")
    df = df[df["exptime"].astype(float) == 0.0].sort_values("tempavg")
    if len(df) < minnum:
        return []
    return list(df["filepath"].values[:maxnum])


def dark_frames(dataframe: DataFrame, exptime: float, maxnum: int = 20, minnum: int = 3) -> list:
    """Up to `maxnum` darks of exactly `exptime` seconds, coldest first; [] if fewer than `minnum`."""
    df = _usable(dataframe, "dark")
    df = df[df["exptime"].astype(float) == float(exptime)].sort_values("tempavg")
    if len(df) < minnum:
        return []
    return list(df["filepath"].values[:maxnum])


def _flats(dataframe: DataFrame, filter: str, median_range=FLAT_MEDIAN_RANGE) -> DataFrame:
    df = _usable(dataframe, "flat")
    df = df[df["filter"] == filter]
    median = df["median"].astype(float)
    return df[(median >= median_range[0]) & (median <= median_range[1])]


def flat_nights(dataframe: DataFrame, filter: str, minnum: int = 3, median_range=FLAT_MEDIAN_RANGE) -> list[str]:
    """Nights (YYYYMMDD) with at least `minnum` usable sky flats in `filter`."""
    df = _flats(dataframe, filter, median_range)
    counts = df.groupby(df["date"].map(night_string)).size()
    return sorted(counts[counts >= minnum].index)


def flat_frames(
    dataframe: DataFrame,
    filter: str,
    night: str = None,
    near: str = None,
    minnum: int = 3,
    maxnum: int = 10,
    median_range=FLAT_MEDIAN_RANGE,
) -> tuple[list, str | None]:
    """
    Sky flats for one night: `night` exactly, or else the flat night closest
    to `near` (earlier night wins a tie). Shortest exposures first, at most
    `maxnum`.

    Returns
    -------
    files, night : list, str
        ([], None) when no night has at least `minnum` usable flats.
    """
    nights = flat_nights(dataframe, filter, minnum, median_range)
    if night is not None:
        night = night_string(night)
        if night not in nights:
            return [], None
    elif nights:
        if near is None:
            night = nights[-1]
        else:
            target = pd.Timestamp(night_string(near))
            night = min(nights, key=lambda n: (abs(pd.Timestamp(n) - target), n))
    else:
        return [], None
    df = _flats(dataframe, filter, median_range)
    df = df[df["date"].map(night_string) == night].sort_values("exptime")
    return list(df["filepath"].values[:maxnum]), night
