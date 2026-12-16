"""Archived runs: earlier runs in the pipeline location whose reduced frames a
new run resamples directly (the Select Files tab, "Use Archived").

A run (a work directory with its ``config.yaml``) is archived once it has
reduced frames (``reduced/*.fits`` without the ``*.weight.fits`` weight
maps). Those frames already carry everything the steps before the
resampling made: the basic reduction, the weight maps (hot pixels, maskfits)
and the SCAMP solution in their headers (astroreduce.astrometry). A run on
archived runs skips all that and resamples them as they are, read only: the
resampled copies are the new run's.

Of a run whose frames SCAMP solved, only those it solved are taken (as the
pipeline would resample them); a run without solved frames keeps all of
them, with the telescope's WCS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from astropype.hotpixel import WEIGHT_SUFFIX

__all__ = ["ArchivedRun", "ArchiveError", "find_runs", "read_run", "reduced_frames", "frames", "summary"]

CONFIG_NAME = "config.yaml"
REDUCED_DIR = "reduced"


class ArchiveError(ValueError):
    """Archived runs that cannot be resampled together."""


@dataclass
class ArchivedRun:
    path: Path
    object: str | None
    filter: str | None
    exptime: float | None
    nights: list
    frames: list  # its reduced frames, all of them

    @property
    def name(self) -> str:
        return self.path.name

    def label(self) -> str:
        """Two lines for the list: the name; target, filter, nights, frames."""
        what = " ".join(str(x) for x in (self.object, self.filter) if x) or "?"
        nights = f" · {len(self.nights)} night{'s' if len(self.nights) != 1 else ''}" if self.nights else ""
        return f"{self.name}\n{what}{nights} · {len(self.frames)} frames"


def reduced_frames(run) -> list[Path]:
    """The reduced frames of a run directory, without the weight maps."""
    folder = Path(run) / REDUCED_DIR
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.glob("*.fits") if not f.name.endswith(WEIGHT_SUFFIX))


def read_run(path) -> ArchivedRun | None:
    """The archived run in a directory, None if it is none (no config.yaml or no reduced frames)."""
    path = Path(path)
    config_path = path / CONFIG_NAME
    if not config_path.is_file():
        return None
    found = reduced_frames(path)
    if not found:
        return None
    try:
        config = yaml.safe_load(config_path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        config = {}
    if not isinstance(config, dict):
        config = {}
    nights = config.get("nights") or [n for n in str(config.get("date") or "").split(",") if n]
    return ArchivedRun(path, config.get("object"), config.get("filter"), config.get("exptime"), list(nights), found)


def find_runs(location) -> list[ArchivedRun]:
    """Every archived run in the pipeline location, by name."""
    location = Path(location) if location else None
    if location is None or not location.is_dir():
        return []
    runs = (read_run(d) for d in sorted(location.iterdir()) if d.is_dir() and not d.name.startswith("."))
    return [r for r in runs if r is not None]


def frames(runs) -> tuple[list[Path], list[str]]:
    """The frames to resample of archived runs (directories), and notes on
    what was left out. Of a run with SCAMP-solved frames only those; frames of
    the same name in two runs (one night reduced twice) cannot be resampled
    together (their resampled files would be the same): ArchiveError."""
    from .astrometry import is_solved

    selected, notes, seen = [], [], {}
    for path in runs:
        run = read_run(path)
        if run is None:
            raise ArchiveError(f"{Path(path).name}: no reduced frames ({Path(path) / REDUCED_DIR})")
        solved = [f for f in run.frames if is_solved(f)]
        if solved:
            if len(solved) < len(run.frames):
                notes.append(f"{run.name}: the {len(solved)} of {len(run.frames)} frames SCAMP solved")
            taken = solved
        else:
            notes.append(f"{run.name}: no frame solved by SCAMP - its {len(run.frames)} frames with the telescope's WCS")
            taken = run.frames
        for frame in taken:
            if frame.name in seen:
                raise ArchiveError(f"{frame.name} is in {seen[frame.name]} and in {run.name} "
                                   f"(the same night reduced twice?): select one of them")
            seen[frame.name] = run.name
        selected.extend(taken)
    if not selected:
        raise ArchiveError("no archived runs selected")
    return selected, notes


def summary(runs) -> dict:
    """Target, filter, exposure time and nights of archived runs, for the new
    run's config and name: those of the first run, the nights of all.
    Different filters cannot be stacked: ArchiveError."""
    read = [read_run(p) for p in runs]
    read = [r for r in read if r is not None]
    if not read:
        raise ArchiveError("no archived runs selected")
    filters = {r.filter for r in read}
    if len(filters) > 1:
        raise ArchiveError(f"archived runs of different filters ({', '.join(sorted(map(str, filters)))})")
    nights = sorted({n for r in read for n in r.nights})
    first = read[0]
    return {"object": first.object, "filter": first.filter, "exptime": first.exptime,
            "nights": nights, "date": ",".join(nights) or None}
