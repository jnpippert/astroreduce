"""Astrometric reference catalogues (Gaia) for SCAMP, kept in a local cache.

Where wcs.sh gets the reference stars of a field, in this order:

1. the cache (default ~/.astroreduce/refcat): a stored catalogue that covers
   the field -> SCAMP reads it (ASTREF_CATALOG FILE), no network;
2. SCAMP itself downloads them from VizieR: the selected server (default
   Strasbourg) first, then the other mirrors, each one only if it answers a
   test request (check_server); the stars SCAMP saved (SAVE_REFCATALOG) go
   into the cache for the next run.

SCAMP needs version 2.15.1 or later for the mirrors (it sends a User-Agent
since then; the IDIA mirror refuses requests without one).

Each cached catalogue has a JSON sidecar naming the reference catalogue
(GAIA-DR3, ...), the centre and the radius it covers.

Command line (used by wcs.sh)::

    python -m astroreduce.refcat find     --dir DIR --scamp-conf scamp.conf frames.fits ...
    python -m astroreduce.refcat servers  --server HOST          (HOST, then the other mirrors)
    python -m astroreduce.refcat scamp-ok --server HOST --scamp-conf scamp.conf
    python -m astroreduce.refcat store    --dir DIR --scamp-conf scamp.conf --from SAVED_DIR --server HOST frames.fits ...
    python -m astroreduce.refcat check    [--server HOST | --all]
"""

from __future__ import annotations

import json
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from astropype.logger import logger

__all__ = [
    "DEFAULT_REFCAT_DIR", "MIRRORS", "DEFAULT_SERVER", "VIZIER_TABLES", "field_of", "scamp_setting", "find",
    "store", "check_server", "servers_to_try", "SERVERS_ENV", "main",
]

DEFAULT_REFCAT_DIR = Path.home() / ".astroreduce" / "refcat"
# VizieR servers, by place; Strasbourg is the CDS main site and SCAMP's default,
# the others are its official mirrors
MIRRORS = {
    "Strasbourg (CDS)": "vizier.unistra.fr",
    "Cambridge, USA (CfA)": "vizier.cfa.harvard.edu",
    "Cape Town (IDIA)": "vizier.idia.ac.za",
    "Tokyo (NAOJ)": "vizier.nao.ac.jp",
    "Beijing (China-VO)": "vizier.china-vo.org",
}
DEFAULT_SERVER = MIRRORS["Strasbourg (CDS)"]

# SCAMP's ASTREF_CATALOG -> (VizieR table, epoch of its positions)
VIZIER_TABLES = {
    "GAIA-DR3": ("I/355/gaiadr3", 2016.0),
    "GAIA-EDR3": ("I/350/gaiaedr3", 2016.0),
    "GAIA-DR2": ("I/345/gaia2", 2015.5),
}

_SIDECAR = ".json"
# coverage margin (arcmin) for rounding and the few stars at the query's edge
_TOLERANCE = 0.2

# ------------------------------------------------------------------ the field

def field_of(files) -> tuple[SkyCoord, float]:
    """Centre and radius (arcmin) of the circle around all frames' footprints
    (from their current WCS)."""
    corners = []
    for file in files:
        header = fits.getheader(file)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. the deprecated RADECSYS of the telescope
            wcs = WCS(header, naxis=2)
            corners.append(wcs.calc_footprint(axes=(header["NAXIS1"], header["NAXIS2"])))
    corners = np.vstack(corners)
    points = SkyCoord(corners[:, 0] * u.deg, corners[:, 1] * u.deg)
    centre = SkyCoord(points.cartesian.mean(), frame="icrs", representation_type="cartesian")
    centre = SkyCoord(centre.spherical.lon, centre.spherical.lat, frame="icrs")
    radius = float(centre.separation(points).max().to(u.arcmin).value)
    return centre, radius


def scamp_setting(scamp_conf, key: str, default: str = "") -> str:
    """A value from a SCAMP config file (first word after the key)."""
    for line in Path(scamp_conf).read_text().splitlines():
        words = line.split("#", 1)[0].split()
        if len(words) >= 2 and words[0] == key:
            return words[1]
    return default


# ------------------------------------------------------------------ the cache

def _entries(directory: Path):
    for sidecar in sorted(Path(directory).glob(f"*{_SIDECAR}")):
        try:
            entry = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
        catalog = sidecar.with_suffix("")
        if catalog.exists():
            yield catalog, entry


def find(directory, files, catalog: str) -> Path | None:
    """A cached `catalog` (e.g. 'GAIA-DR3') that covers the field of `files`,
    or None."""
    if not Path(directory).is_dir():
        return None
    centre, radius = field_of(files)
    best = None
    for path, entry in _entries(Path(directory)):
        if entry.get("catalog") != catalog:
            continue
        cached = SkyCoord(entry["ra"] * u.deg, entry["dec"] * u.deg)
        reach = centre.separation(cached).to(u.arcmin).value + radius
        if reach <= entry["radius_arcmin"] + _TOLERANCE and (best is None or entry["radius_arcmin"] < best[1]):
            best = (path, entry["radius_arcmin"])
    return best[0] if best else None


def _extent(catalog: Path, centre: SkyCoord) -> float | None:
    """Radius (arcmin) around `centre` that the catalogue's stars fill."""
    try:
        with fits.open(catalog) as hdul:
            objects = hdul["LDAC_OBJECTS"].data
            stars = SkyCoord(objects["X_WORLD"] * u.deg, objects["Y_WORLD"] * u.deg)
    except Exception:
        return None
    if not len(stars):
        return None
    return float(centre.separation(stars).max().to(u.arcmin).value)


def _add_to_cache(directory: Path, catalog_file: Path, centre: SkyCoord, radius: float, catalog: str, **info) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    covered = _extent(catalog_file, centre) or radius
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    target = directory / f"{catalog}_{centre.ra.deg:08.4f}{centre.dec.deg:+08.4f}_r{covered:.0f}_{stamp}.ldac"
    shutil.move(str(catalog_file), target)
    entry = {
        "catalog": catalog,
        "ra": round(centre.ra.deg, 6),
        "dec": round(centre.dec.deg, 6),
        "radius_arcmin": round(covered, 4),
        "saved": datetime.now().isoformat(timespec="seconds"),
        **info,
    }
    target.with_name(target.name + _SIDECAR).write_text(json.dumps(entry, indent=1))
    logger.info(f"reference catalogue stored for later runs: {target}")
    return target


def store(directory, saved_dir, files, catalog: str, server: str = "") -> list[Path]:
    """Move the reference catalogue(s) SCAMP saved into `saved_dir` into the
    cache, described by the field of `files`. Returns the cached paths."""
    centre, radius = field_of(files)
    return [
        _add_to_cache(Path(directory), saved, centre, radius, catalog, source=f"SCAMP via {server}".strip(),
                      scamp_name=saved.name)
        for saved in sorted(p for p in Path(saved_dir).iterdir() if p.is_file())
    ]


# ------------------------------------------------ can SCAMP query a server?

# the request SCAMP sends (its URL template), for one Gaia star near M15
_CHECK_PATH = (
    "/viz-bin/asu-tsv?&-mime=csv&-source={table}&-out.max=1&-out.meta="
    "&-c=322.4925,+12.167&-c.rd=0.01&-out=RA_ICRS,DE_ICRS,Gmag"
)
_USER_AGENT = "SCAMP/2.15.1"


def _scamp_request(server: str, path: str, timeout: float) -> tuple[int, str]:
    """GET `path` from `server` like SCAMP (2.15.1+) does: http, with a
    User-Agent, following redirects. Returns (status, start of the body)."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"http://{server}{path}", headers={"User-Agent": _USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(65536).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def _has_rows(body: str) -> bool:
    """A VizieR answer with at least one data row: a line after the
    '-----;-----' separator (VizieR's errors come as '#INFO Error=...')."""
    lines = [line.strip() for line in body.splitlines() if line.strip() and not line.startswith("#")]
    for i, line in enumerate(lines):
        if line and set(line) <= set("-;\t "):
            return i + 1 < len(lines)
    return False


def _vizier_error(body: str) -> str:
    """The first error VizieR reports in its answer ('#INFO Error=...')."""
    for line in body.splitlines():
        if line.startswith("#INFO") and "Error=" in line:
            message = line.split("Error=", 1)[1].strip()
            if message:
                return message
    return ""


def check_server(server: str = DEFAULT_SERVER, catalog: str = "GAIA-DR3", timeout: float = 60) -> tuple[bool, str]:
    """Does `server` answer SCAMP's VizieR request with `catalog` stars?
    Returns (ok, message)."""
    table = VIZIER_TABLES.get(catalog, VIZIER_TABLES["GAIA-DR3"])[0]
    try:
        status, body = _scamp_request(server, _CHECK_PATH.format(table=table), timeout)
    except OSError as exc:
        reason = getattr(exc, "reason", None) or exc
        return False, f"{server}: {reason or type(exc).__name__}"
    if status != 200:
        return False, f"{server}: HTTP {status}"
    if not _has_rows(body):
        error = _vizier_error(body)
        return False, f"{server}: " + (f"VizieR error: {error}" if error else f"answers, but without {catalog} stars")
    return True, f"{server}: SCAMP can download {catalog} stars"


# comma-separated hosts that replace MIRRORS as the fallbacks (e.g. to stay offline)
SERVERS_ENV = "ASTROPYPE_VIZIER_SERVERS"


def servers_to_try(server: str = DEFAULT_SERVER) -> list:
    """`server` first, then the other VizieR mirrors (or those in
    $ASTROPYPE_VIZIER_SERVERS)."""
    import os

    others = os.environ.get(SERVERS_ENV)
    others = [h.strip() for h in others.split(",") if h.strip()] if others is not None else list(MIRRORS.values())
    return [server, *(host for host in others if host != server)]


# ---------------------------------------------------------------- command line

def _catalog(scamp_conf) -> str:
    return scamp_setting(scamp_conf, "ASTREF_CATALOG", "GAIA-DR3") if scamp_conf else "GAIA-DR3"


def main(argv: list | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m astroreduce.refcat", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("find", "store"):
        p = sub.add_parser(name)
        p.add_argument("files", nargs="+", type=Path)
        p.add_argument("--dir", type=Path, default=DEFAULT_REFCAT_DIR)
        p.add_argument("--scamp-conf", type=Path, required=True)
        p.add_argument("--server", default=DEFAULT_SERVER)
        if name == "store":
            p.add_argument("--from", dest="saved", type=Path, required=True)
    p = sub.add_parser("servers", help="--server, then the other mirrors: the order wcs.sh tries them in")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--scamp-conf", type=Path, default=None)
    p = sub.add_parser("scamp-ok", help="exit 0 if SCAMP can download stars from --server")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--scamp-conf", type=Path, default=None)
    p = sub.add_parser("check", help="how the pipeline would get reference stars from a server")
    p.add_argument("--server", default=DEFAULT_SERVER)
    p.add_argument("--all", action="store_true", help="check Strasbourg and all its mirrors")
    p.add_argument("--scamp-conf", type=Path, default=None)
    args = parser.parse_args(argv)
    catalog = _catalog(args.scamp_conf)

    if args.command == "check":
        servers = list(MIRRORS.items()) if args.all else [("", args.server)]
        results = [(place, *check_server(server, catalog)) for place, server in servers]
        for place, _, message in results:
            print(f"{place:<22} {message}" if place else message)
        return 0 if any(ok for _, ok, _ in results) else 1
    if args.command == "servers":
        print("\n".join(servers_to_try(args.server)))
        return 0
    if args.command == "scamp-ok":
        ok, message = check_server(args.server, catalog)
        print(message)
        return 0 if ok else 1
    if args.command == "find":
        path = find(args.dir, args.files, catalog)
        if path is not None:
            print(path)
        return 0
    return 0 if store(args.dir, args.saved, args.files, catalog, args.server) else 1


if __name__ == "__main__":
    sys.exit(main())
