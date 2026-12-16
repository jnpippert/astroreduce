"""Astrometric solution (WCS) results of SExtractor + SCAMP, see astromatic/wcs.sh.

``python -m astroreduce.astrometry --catalogs astrometry reduced/*.fits`` writes the
SCAMP solution (``astrometry/<name>.head``) into every frame's header (and into its
weight map ``<name>.weight.fits``, if there is one) and adds image
quality keywords measured on the stars of its SExtractor catalogue
(``astrometry/<name>.ldac``): SEEING, EPSILON and NSOURCES. A table of all frames
goes to ``astrometry/quality.txt``.

Flux scale: SCAMP's photometric solution (scamp.conf ``SOLVE_PHOTOM Y``) gives
every frame a FLXSCALE, the factor that brings its fluxes onto one zero
point (transparency, airmass). SCAMP's values are relative to ``MAGZERO_OUT``
(e.g. ~0.017): they are divided by the median of the run's frames (per
photometric instrument, i.e. filter), so FLXSCALE is ~1 and the pixels stay
in ADU; SCAMP's own value is kept as FLXSCRAW. The resampling applies it to
the pixels (astroreduce.resampling).

Replaces qhyreduce's update_header.py (+ ldactoasc, awk and gethead)."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from astropy.io import fits

from astropype.hotpixel import weight_name
from astropype.logger import logger

__all__ = [
    "ASTROMATIC_DIR", "SOLVED_KEY", "is_solved", "read_scamp_head", "apply_wcs", "quality", "write_quality", "solve_headers", "main",
    "STAR_CLASS", "FLUX_RAW_KEY", "normalize_flux_scales",
]

# configs (sex.conf, sex.param, default.nnw, scamp.conf, swarp.conf) and wcs.sh
ASTROMATIC_DIR = Path(__file__).parent / "astromatic"

# CLASS_STAR above which a source counts as a star for SEEING/EPSILON/NSOURCES
STAR_CLASS = 0.8

# every WCS keyword of an earlier solution (the telescope's, another solver's
# or an earlier SCAMP run), all removed before SCAMP's solution is written:
# axis keys (also alternate WCS, e.g. CTYPE1A), CD/PC/PV/PS matrices and
# terms, SIP distortion (A_p_q, B_p_q, AP_p_q, BP_p_q, *_ORDER, *_DMAX)
_WCS_PATTERN = re.compile(
    r"(CTYPE|CUNIT|CRVAL|CRPIX|CDELT|CROTA|CRDER|CSYER)\d+[A-Z]?"
    r"|(CD|PC|PV|PS)\d+_\d+[A-Z]?"
    r"|(A|B|AP|BP)_(\d+_\d+|ORDER|DMAX)"
    r"|(WCSAXES|WCSNAME|LONPOLE|LATPOLE|RESTFRQ|RESTWAV)[A-Z]?"
)
_WCS_KEYS = ("EQUINOX", "EPOCH", "RADESYS", "RADECSYS")
# the other keywords SCAMP writes (astrometric/photometric fit), from an earlier run
_SCAMP_KEYS = (
    "FGROUPNO", "ASTIRMS1", "ASTIRMS2", "ASTRRMS1", "ASTRRMS2", "ASTINST",
    "FLXSCALE", "MAGZEROP", "PHOTIRMS", "PHOTINST", "PHOTLINK", "FLXSCRAW",
)
FLUX_RAW_KEY = "FLXSCRAW"  # SCAMP's own FLXSCALE, before normalising to the run's median
# keywords of a .head that do not belong into a frame's header
_SKIP_KEYS = ("COMMENT", "HISTORY", "", "END", "EXTNAME")
_PROGRESS = "##PROGRESS"
# header keyword marking a frame whose WCS SCAMP solved (only those are resampled and stacked)
SOLVED_KEY = "WCSSCAMP"


def read_scamp_head(path) -> fits.Header:
    """A SCAMP .head file as a header (its comments may hold non-ASCII text)."""
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    lines = [line.rstrip("\r") for line in text.splitlines() if line.strip()]
    return fits.Header.fromstring("\n".join(lines), sep="\n")


def _is_wcs_key(key: str) -> bool:
    return key in _WCS_KEYS or key in _SCAMP_KEYS or _WCS_PATTERN.fullmatch(key) is not None


def apply_wcs(header: fits.Header, solution: fits.Header) -> fits.Header:
    """Replace the WCS of `header` by SCAMP's `solution`: every keyword of an
    earlier WCS is removed first, then all of the solution's are written
    (without its COMMENT/HISTORY lines and its empty EXTNAME)."""
    for key in {k for k in header if _is_wcs_key(k)}:
        header.remove(key, remove_all=True)
    if header.get("EXTNAME", None) == "" and header.comments["EXTNAME"] == "TABLE NAME":
        header.remove("EXTNAME")  # SCAMP's, written by an earlier version of this
    for card in solution.cards:
        if card.keyword in _SKIP_KEYS:
            continue
        header[card.keyword] = (card.value, card.comment)
    if header.get("FLXSCALE") == 0:  # SCAMP without SOLVE_PHOTOM: "not computed"
        header["FLXSCALE"] = (1.0, "Flux scale (not solved by SCAMP)")
    header[SOLVED_KEY] = (True, "WCS solved by SExtractor + SCAMP")
    header.add_history("WCS solved by SExtractor + SCAMP (astroreduce)")
    return header


def normalize_flux_scales(solutions: dict) -> dict:
    """SCAMP's FLXSCALE of every solution (name -> .head header) divided by
    the median of the solutions of the same photometric instrument
    (PHOTINST): ~1, the frames' fluxes relative to each other. SCAMP's value
    goes to FLXSCRAW. Not solved (0 or missing, SOLVE_PHOTOM N): left alone
    (apply_wcs makes it 1). Changes the headers in place; returns name ->
    normalised scale of those it scaled."""
    groups: dict = {}
    for name, solution in solutions.items():
        raw = solution.get("FLXSCALE")
        if isinstance(raw, (int, float)) and raw > 0:
            groups.setdefault(solution.get("PHOTINST", 1), []).append(name)
    scales = {}
    for names in groups.values():
        median = float(np.median([solutions[n]["FLXSCALE"] for n in names]))
        for name in names:
            solution = solutions[name]
            raw = float(solution["FLXSCALE"])
            solution[FLUX_RAW_KEY] = (raw, "SCAMP flux scale (to MAGZERO_OUT)")
            scales[name] = raw / median
            solution["FLXSCALE"] = (scales[name], "SCAMP flux scale / the run's median")
    return scales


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
    """Write SCAMP's solution and the quality keywords into every frame, and
    the same solution into its weight map (``<frame>.weight.fits``), so that
    one has the frame's WCS too.

    Returns
    -------
    summary : dict
        ``{"solved": [...], "unsolved": [...], "quality": {name: values}}``
    """
    catalog_dir = Path(catalog_dir)
    files = [Path(f) for f in files]
    solutions = {f.name: read_scamp_head(catalog_dir / f"{f.stem}.head") for f in files
                 if (catalog_dir / f"{f.stem}.head").exists()}
    scales = normalize_flux_scales(solutions)
    if scales:
        values = np.array(list(scales.values()))
        logger.info(f"flux scale (SCAMP, relative to the median) of {len(values)} frames: "
                    f"{values.min():.3f} .. {values.max():.3f}")
    solved, unsolved, table = [], [], {}
    for i, file in enumerate(files, start=1):
        if progress:
            print(f"{_PROGRESS} {i} {len(files)} WCS header {file.name}", flush=True)
        head = catalog_dir / f"{file.stem}.head"
        ldac = catalog_dir / f"{file.stem}.ldac"
        with fits.open(file, mode="update") as hdul:
            header = hdul[0].header
            if file.name in solutions:
                solution = solutions[file.name]
                apply_wcs(header, solution)
                solved.append(file)
                rms = [solution.get(k) for k in ("ASTRRMS1", "ASTRRMS2")]
                rms = "" if None in rms else f", rms {rms[0] * 3600:.2f}\" x {rms[1] * 3600:.2f}\" vs. reference"
                weight = weight_name(file)
                if weight.exists():
                    with fits.open(weight, mode="update") as weight_hdul:
                        apply_wcs(weight_hdul[0].header, solution)
                logger.info(f"writing {head.name} into {file.name}{' (+ weight map)' if weight.exists() else ''}{rms}")
            else:
                unsolved.append(file)
                logger.warning(f"no WCS solution for {file.name} ({head.name} missing)")
            if ldac.exists():
                values = quality(ldac)
                write_quality(header, values)
                table[file.name] = {**values, "FLXSCALE": float(header.get("FLXSCALE", 1.0))}
    _write_table(catalog_dir / "quality.txt", table)
    return {"solved": solved, "unsolved": unsolved, "quality": table}


def _write_table(path: Path, table: dict):
    if not table:
        return
    width = max(len(name) for name in table)
    lines = [f"{'FILE':<{width}}  {'SEEING':>7}  {'EPSILON':>7}  {'NSOURCES':>8}  {'FLXSCALE':>8}"]
    for name, v in table.items():
        lines.append(f"{name:<{width}}  {v['SEEING']:7.2f}  {v['EPSILON']:7.3f}  {v['NSOURCES']:8d}"
                     f"  {v.get('FLXSCALE', 1.0):8.4f}")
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
