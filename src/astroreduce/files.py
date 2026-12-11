"""File operations of the app (file browser, database deletion). Deleting
always means moving to the Trash, so it can be undone from the Finder."""

from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import QFile

from astropype.utilities import archive_original


def move_to_trash(path) -> None:
    """Move a file (or directory) to the Trash; OSError if that fails."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if not QFile.moveToTrash(str(path)):
        raise OSError(f"could not move {path.name} to the Trash")


def copy_into(source, directory) -> Path:
    """Copy a file into `directory`; a name that exists there gets ' copy'
    (' copy 2', ...) appended, as in the Finder. Returns the new path."""
    source, directory = Path(source), Path(directory)
    target = directory / source.name
    n = 1
    while target.exists():
        suffix = " copy" if n == 1 else f" copy {n}"
        target = directory / f"{source.stem}{suffix}{source.suffix}"
        n += 1
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    return target


def rename(path, new_name: str) -> Path:
    """Rename within the same directory. ValueError for an invalid name,
    FileExistsError if the name is taken."""
    path = Path(path)
    new_name = new_name.strip()
    if not new_name or "/" in new_name or new_name in (".", ".."):
        raise ValueError(f"invalid name {new_name!r}")
    target = path.with_name(new_name)
    if target.exists():
        raise FileExistsError(f"{new_name} already exists")
    path.rename(target)
    return target


def archive_originals(paths) -> list[Path]:
    """Archive originals (ORIGPATH header) of pipeline files; directories are
    searched for .fits files. Each original once, in order."""
    found: dict = {}
    for path in map(Path, paths):
        candidates = sorted(path.rglob("*.fits")) if path.is_dir() else [path]
        for file in candidates:
            if file.suffix.lower() != ".fits":
                continue
            original = archive_original(file)
            if original is not None:
                found.setdefault(original, None)
    return list(found)
