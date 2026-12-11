"""Astrometric solution (WCS) results of SExtractor + SCAMP, see astromatic/wcs.sh.

``python -m astroreduce.astrometry --catalogs astrometry reduced/*.fits`` writes the
SCAMP solution (``astrometry/<name>.head``) into every frame's header and adds image
quality keywords measured on the stars of its SExtractor catalogue
(``astrometry/<name>.ldac``): SEEING, EPSILON and NSOURCES. A table of all frames
goes to ``astrometry/quality.txt``.

Replaces qhyreduce's update_header.py (+ ldactoasc, awk and gethead)."""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.logger import logger

__all__ = [
    "ASTROMATIC_DIR", "SOLVED_KEY", "is_solved", "read_scamp_head", "apply_wcs", "quality", "write_quality", "solve_headers", "main",
    "STAR_CLASS",
]

# configs (sex.conf, sex.param, default.nnw, scamp.conf, swarp.conf) and wcs.sh
ASTROMATIC_DIR = Path(__file__).parent / "astromatic"

# CLASS_STAR above which a source counts as a star for SEEING/EPSILON/NSOURCES
STAR_CLASS = 0.8

# WCS keywords of the telescope's initial solution, replaced by SCAMP's
_WCS_PREFIXES = ("CTYPE", "CUNIT", "CRVAL", "CRPIX", "CD1_", "CD2_", "CDELT", "CROTA", "PC1_", "PC2_", "PV1_", "PV2_")
_WCS_KEYS = ("EQUINOX", "RADESYS", "RADECSYS", "LONPOLE", "LATPOLE", "WCSAXES", "A_ORDER", "B_ORDER")
_PROGRESS = "##PROGRESS"
# header keyword marking a frame whose WCS SCAMP solved (swarp.sh stacks only those)
SOLVED_KEY = "WCSSCAMP"


def read_scamp_head(path) -> fits.Header:
    """A SCAMP .head file as a header (its comments may hold non-ASCII text)."""
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    lines = [line.rstrip("\r") for line in text.splitlines() if line.strip()]
    return fits.Header.fromstring("\n".join(lines), sep="\n")


def _is_wcs_key(key: str) -> bool:
    return key.startswith(_WCS_PREFIXES) or key in _WCS_KEYS


def apply_wcs(header: fits.Header, solution: fits.Header) -> fits.Header:
    """Replace the WCS of `header` by SCAMP's `solution` (all its keywords,
    without its COMMENT/HISTORY lines)."""
    for key in [k for k in header if _is_wcs_key(k)]:
        header.remove(key, remove_all=True)
    for card in solution.cards:
        if card.keyword in ("COMMENT", "HISTORY", "", "END"):
            continue
        header[card.keyword] = (card.value, card.comment)
    if header.get("FLXSCALE") == 0:  # SCAMP without SOLVE_PHOTOM: "not computed"
        header["FLXSCALE"] = (1.0, "Flux scale (not solved: SCAMP SOLVE_PHOTOM N)")
    header[SOLVED_KEY] = (True, "WCS solved by SExtractor + SCAMP")
    header.add_history("WCS solved by SExtractor + SCAMP (astropype)")
    return header


def is_solved(file) -> bool:
    """Did SCAMP solve the WCS of this frame (apply_wcs)?"""
    try:
        return bool(fits.getval(file, SOLVED_KEY))
    except (KeyError, OSError):
        return False


def quality(catalog) -> dict:
    """SEEING (median FWHM of the stars, arcsec), EPSILON (median ellipticity)
    and NSOURCES (number of stars, CLASS_STAR > STAR_CLASS) of a FITS_LDAC
    catalogue written by SExtractor."""
    with fits.open(catalog) as hdul:
        objects = hdul["LDAC_OBJECTS"].data
        stars = objects[(objects["CLASS_STAR"] > STAR_CLASS) & (objects["FWHM_WORLD"] > 0)]
        seeing = float(np.median(stars["FWHM_WORLD"]) * 3600) if len(stars) else np.nan
        epsilon = float(np.median(stars["ELLIPTICITY"])) if len(stars) else np.nan
        return {"SEEING": seeing, "EPSILON": epsilon, "NSOURCES": int(len(stars))}


def _card_value(value):
    return value if np.isfinite(value) else "NaN"


def write_quality(header: fits.Header, values: dict) -> fits.Header:
    header["SEEING"] = (_card_value(round(values["SEEING"], 3)), "Median seeing in arcseconds")
    header["EPSILON"] = (_card_value(round(values["EPSILON"], 4)), "Median ellipticity")
    header["NSOURCES"] = (values["NSOURCES"], f"Number of detected stars (CLASS_STAR>{STAR_CLASS})")
    return header


def solve_headers(files: list, catalog_dir, progress: bool = False) -> dict:
    """Write SCAMP's solution and the quality keywords into every frame.

    Returns
    -------
    summary : dict
        ``{"solved": [...], "unsolved": [...], "quality": {name: values}}``
    """
    catalog_dir = Path(catalog_dir)
    solved, unsolved, table = [], [], {}
    for i, file in enumerate(map(Path, files), start=1):
        if progress:
            print(f"{_PROGRESS} {i} {len(files)} WCS header {file.name}", flush=True)
        head = catalog_dir / f"{file.stem}.head"
        ldac = catalog_dir / f"{file.stem}.ldac"
        with fits.open(file, mode="update") as hdul:
            header = hdul[0].header
            if head.exists():
                solution = read_scamp_head(head)
                apply_wcs(header, solution)
                solved.append(file)
                rms = [solution.get(k) for k in ("ASTRRMS1", "ASTRRMS2")]
                rms = "" if None in rms else f", rms {rms[0] * 3600:.2f}\" x {rms[1] * 3600:.2f}\" vs. reference"
                logger.info(f"writing {head.name} into {file.name}{rms}")
            else:
                unsolved.append(file)
                logger.warning(f"no WCS solution for {file.name} ({head.name} missing)")
            if ldac.exists():
                values = quality(ldac)
                write_quality(header, values)
                table[file.name] = values
    _write_table(catalog_dir / "quality.txt", table)
    return {"solved": solved, "unsolved": unsolved, "quality": table}


def _write_table(path: Path, table: dict):
    if not table:
        return
    width = max(len(name) for name in table)
    lines = [f"{'FILE':<{width}}  {'SEEING':>7}  {'EPSILON':>7}  {'NSOURCES':>8}"]
    for name, v in table.items():
        lines.append(f"{name:<{width}}  {v['SEEING']:7.2f}  {v['EPSILON']:7.3f}  {v['NSOURCES']:8d}")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m astroreduce.astrometry", description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+", type=Path, help="the frames (reduced/*.fits)")
    parser.add_argument("--catalogs", type=Path, default=Path("astrometry"), help="directory with the .ldac and .head files")
    parser.add_argument("--list-solved", action="store_true", help="only print the frames SCAMP solved, change nothing")
    args = parser.parse_args(argv)
    if args.list_solved:
        for file in args.files:
            if is_solved(file):
                print(file)
        return 0

    summary = solve_headers(args.files, args.catalogs, progress=True)
    n, solved = len(args.files), len(summary["solved"])
    if summary["quality"]:
        seeing = np.nanmedian([v["SEEING"] for v in summary["quality"].values()])
        logger.info(f"median seeing {seeing:.2f}\" over {len(summary['quality'])} frames -> {args.catalogs / 'quality.txt'}")
    if solved == 0:
        logger.error(f"no frame got a WCS solution ({n} frames)")
        return 1
    if solved < n:
        logger.warning(f"WCS solved for {solved} of {n} frames")
    else:
        logger.info(f"WCS solved for all {n} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
