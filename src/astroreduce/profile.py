from __future__ import annotations

import re
from pathlib import Path
import yaml

__all__ = ["load_profile", "file_prefix", "DEFAULT_FILE_PREFIX"]

_NULL_TOKENS = {"none", "null", "~"}
# prefix of the archive files of a camera (qhy_20261202183015.fits); every
# master file and the hot-pixel mask carry it too (qhy_masterbias.fits, ...)
from astropype.master import DEFAULT_FILE_PREFIX  # noqa: E402
_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*$")


def file_prefix(profile: dict | None) -> str:
    """
    The camera's archive file prefix (profile key ``file_prefix``), without
    the trailing underscore: 'qhy' for qhy_*.fits. DEFAULT_FILE_PREFIX if
    there is no profile at all.

    Raises
    ------
    ValueError
        The profile has no usable file_prefix.
    """
    if profile is None:
        return DEFAULT_FILE_PREFIX
    name = profile.get("name") or "camera profile"
    value = profile.get("file_prefix")
    prefix = str(value).strip().rstrip("_") if value is not None else ""
    if not prefix:
        raise ValueError(f"{name}: no file_prefix (the start of its archive files, e.g. 'qhy' for qhy_*.fits)")
    if not _PREFIX.match(prefix):
        raise ValueError(f"{name}: file_prefix {value!r} may only hold letters, digits and '-'")
    return prefix


def _normalize(value):
    if isinstance(value, dict):
        return {key: _normalize(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_normalize(val) for val in value]
    if isinstance(value, str) and value.lower() in _NULL_TOKENS:
        return None
    return value


def load_profile(path: Path | str) -> dict:
    """
    Loads a camera or telescope profile YAML file.

    Treats the strings 'None'/'null'/'~' (any case) the same as YAML's
    real null, since a profile hand-edited in a text editor may use
    either spelling.

    Parameters
    ----------
    path : Path, str
        Path to the profile YAML file.

    Returns
    -------
    profile : dict
        The parsed profile, with null-like strings normalized to None.
    """
    with open(path, "r") as file:
        data = yaml.safe_load(file)
    return _normalize(data)
