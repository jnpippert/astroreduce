"""The basic reduction (up to flat-field correction), after autoreduce.py.

A run is a work directory with a ``config.yaml`` (written by astroreduce)
on which the package's one pipeline script, ``pipeline.sh``, is run::

    bash <astroreduce>/pipeline.sh <work dir> --python <python>

(see command()). Its first step is this module::

    python -m astroreduce.pipeline config.yaml

which writes the reduced frames into the directory. Everything the script
prints goes into ``<directory name>.log`` there, e.g.
``m15_r_20261210_V1/m15_r_20261210_V1.log`` (run on its own, this module
writes that file itself). The
later steps (SExtractor, SCAMP, SWarp, ...) are external programs, which is
why the run is a shell script; they go below this call in the script.

The chain:

1. master bias   - bias frames from the database: overscan, crop, combine
2. master dark   - darks with the lights' exposure time: overscan, crop,
                   minus master bias, combine
3. master flat   - sky flats of the lights' filter from the flat night closest
                   to each light night (or the night set in the Flat tab):
                   overscan, crop, minus master bias, sky-model scaling,
                   normalisation, combine
4. light frames  - the lights chosen in Selection: overscan, crop, minus bias,
                   minus dark, divided by flat, 180 deg rotation of frames
                   taken after a meridian flip (TRACK = 1), EGAIN = the
                   camera profile's gain in e-/ADU (for SExtractor/SWarp).
                   With a hot-pixel mask, each light gets a copy of it as
                   its weight map right after staging (raw size); the copy
                   is cropped and rotated with the light ->
                   reduced/<frame>.weight.fits (1 = good, 0 = hot pixel).
                   Without one but with Mask Satellites, the weight maps
                   start as all 1; pipeline.sh then multiplies the masks
                   drawn in maskfits onto them (astroreduce.masking)

Masters are kept in a shared master directory (default: ``master/`` next to
the pipeline directory) and reused by later runs when they were made with
the same settings. Their names start with the camera's archive file prefix
(camera profile ``file_prefix``: ``qhy_masterbias.fits``, ...), as do the
names of the staged frames. Archive files are copied first and never modified. The
reduced lights end up in ``<pipeline_dir>/reduced``; intermediate files live
in ``<pipeline_dir>/tmp`` and are removed when ``delete_tmp`` is set.

Config keys used (all written by astroreduce): lights, exptime, filter,
database, pipeline_dir, delete_tmp, overscan/crop {enabled, rows, cols},
bias/dark/flat {enabled, method, kappa, iterations} and flat.date. Optional:
master_dir, nproc, camera_profile (its gain and file_prefix), hotpixel_mask,
mask {enabled, satellites, maskfits}.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import sys
from contextlib import nullcontext
from datetime import datetime
from collections import defaultdict
from pathlib import Path
from typing import Callable

from astropy.io import fits

from . import archive as database
from astropype.fitstools import cropfits, dividefits, rotatefits, subtract_overscan, subtractfits
from astropype.logger import logger
from astropype.hotpixel import WEIGHT_SUFFIX, weight_name, write_weights
from astropype.master import MasterBias, MasterDark, MasterFlat
from .profile import file_prefix, load_profile
from astropype.utilities import night_of, stage_files

__all__ = ["run", "PipelineError", "STEPS", "PIPELINE_SH", "command", "shell_settings", "main", "PROGRESS_MARK",
           "log_path"]

STEPS = ("master bias", "master dark", "master flat", "light frames")
# the pipeline script every run uses: reduction, astrometry, stack
PIPELINE_SH = Path(__file__).with_name("pipeline.sh")
CONFIG_NAME = "config.yaml"
# header key of the gain in e-/ADU in the reduced frames; sex.conf (GAIN_KEY)
# and swarp.conf (GAIN_KEYWORD) read it
GAIN_KEY = "EGAIN"


def log_path(pipeline_dir) -> Path:
    """The run's logfile, named after its directory: <dir>/<dir name>.log."""
    pipeline_dir = Path(pipeline_dir)
    return pipeline_dir / f"{pipeline_dir.resolve().name}.log"

# stdout lines '##PROGRESS <step> <total> <text>' let a GUI follow the run
PROGRESS_MARK = "##PROGRESS"
# combination of all masters unless the config says otherwise (as the GUI tabs)
DEFAULT_METHOD, DEFAULT_KAPPA, DEFAULT_ITERATIONS = "kappa", 3.0, 5

Progress = Callable[[int, int, str], None]


class PipelineError(RuntimeError):
    """The run cannot continue (nothing selected, shapes do not match, ...)."""


def _region(section: dict | None):
    """(rows, cols) of an enabled overscan/crop section, or (None, None)."""
    if not section or not section.get("enabled", True):
        return None, None
    rows = list(section.get("rows") or [None, None])
    cols = list(section.get("cols") or [None, None])
    if all(v is None for v in rows + cols):
        return None, None
    return rows, cols


def _combine_settings(section: dict | None) -> dict:
    section = section or {}
    method = section.get("method") or DEFAULT_METHOD
    return {
        "method": method,
        "kappa": float(section.get("kappa") or DEFAULT_KAPPA),
        "iterations": int(section.get("iterations") or DEFAULT_ITERATIONS),
    }


def _camera_profile(config: dict) -> dict | None:
    path = config.get("camera_profile")
    return (load_profile(path) or {}) if path else None


def camera_prefix(config: dict) -> str:
    """The archive file prefix of the run's camera ('qhy'): the start of the
    master files' and the staged frames' names. 'qhy' without a camera profile."""
    try:
        return file_prefix(_camera_profile(config))
    except ValueError as exc:
        raise PipelineError(f"camera profile {config.get('camera_profile')}: {exc}") from exc


def camera_gain(config: dict) -> float | None:
    """The gain in e-/ADU from the run's camera profile, or None if the
    config names no profile or the profile has no gain."""
    path = config.get("camera_profile")
    if not path:
        return None
    gain = (load_profile(path) or {}).get("gain")
    if gain is None:
        return None
    gain = float(gain)
    if gain <= 0:
        raise PipelineError(f"camera profile {path}: gain must be > 0 e-/ADU, not {gain}")
    return gain


def _hotpixel_mask(config: dict) -> Path | None:
    """The run's hot-pixel mask (config 'hotpixel_mask'), or None."""
    path = config.get("hotpixel_mask")
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f"hot-pixel mask {path} not found: create or set one in the Hot Pixel menu")
    return path


def saturation_level(config: dict) -> float | None:
    """Mask tab on with Saturated Pixels ticked: the level (raw ADU) at and
    above which a light's pixels get weight 0 - the tab's value, else the
    camera profile's ``saturation``. None when the option is off."""
    mask = config.get("mask") or {}
    if not (mask.get("enabled", True) and mask.get("saturated")):
        return None
    level = mask.get("saturation")
    if level is None and config.get("camera_profile"):
        level = (load_profile(config["camera_profile"]) or {}).get("saturation")
    if level is None:
        raise PipelineError(
            "Saturated Pixels needs a saturation level: set it in the Mask tab "
            "or as 'saturation' (ADU) in the camera profile"
        )
    level = float(level)
    if level <= 0:
        raise PipelineError(f"saturation level must be > 0 ADU, not {level:g}")
    return level


def mask_satellites(config: dict) -> bool:
    """Mask tab on with Mask Satellites ticked: maskfits opens after the
    reduction (pipeline.sh) and its masks go onto the weight maps."""
    mask = config.get("mask") or {}
    return bool(mask.get("enabled", True) and mask.get("satellites"))


def _signature(**parts) -> str:
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


class _Run:
    def __init__(self, config: dict, progress: Progress | None, nproc: int | None):
        self.config = config
        self.progress = progress or (lambda step, total, text: None)
        self.pipeline_dir = Path(config["pipeline_dir"])
        self.master_dir = Path(config.get("master_dir") or self.pipeline_dir.parent / "master")
        self.tmp_dir = self.pipeline_dir / "tmp"
        self.reduced_dir = self.pipeline_dir / "reduced"
        self.remove = bool(config.get("delete_tmp", True))
        self.nproc = int(nproc or config.get("nproc") or 1)
        self.overscan = _region(config.get("overscan"))
        self.crop = _region(config.get("crop"))
        self.lights = [Path(f) for f in config.get("lights") or []]
        self.filter = config.get("filter")
        self.exptime = config.get("exptime")
        self.gain = camera_gain(config)
        self.prefix = camera_prefix(config)
        self.hotpixel_mask = _hotpixel_mask(config)
        self.mask_satellites = mask_satellites(config)
        self.saturation = saturation_level(config)
        self._df = None

    # --- helpers ---

    @property
    def df(self):
        if self._df is None:
            self._df = database.load(Path(self.config["database"]))
        return self._df

    def enabled(self, step: str) -> bool:
        return bool((self.config.get(step) or {}).get("enabled", True))

    def _prep_signature(self) -> dict:
        return {"overscan": self.overscan, "crop": self.crop}

    def prepare(self, files: list, folder: str, night: str = None) -> list:
        """Copy archive frames into tmp/<folder>, subtract the overscan, crop."""
        return self._overscan_and_crop(stage_files(files, self.tmp_dir / folder, night=night, prefix=self.prefix))

    def _overscan_and_crop(self, staged: list) -> list:
        rows, cols = self.overscan
        if rows is not None:
            staged = subtract_overscan(staged, rows, cols, remove=self.remove, prefix="o.", nproc=self.nproc)
        rows, cols = self.crop
        if rows is not None:
            staged = cropfits(staged, rows, cols, remove=self.remove, prefix="c", nproc=self.nproc)
        return staged

    def _done_with(self, folder: str):
        if self.remove:
            shutil.rmtree(self.tmp_dir / folder, ignore_errors=True)

    # --- masters ---

    def master_bias(self) -> Path | None:
        if not self.enabled("bias"):
            logger.info("bias correction disabled")
            return None
        settings = _combine_settings(self.config.get("bias"))
        master = MasterBias(self.master_dir, _signature(type="bias", **settings, **self._prep_signature()), self.prefix)
        if master.exists:
            logger.info(f"using existing masterbias '{master.path}'")
            return master.path
        files = database.bias_frames(self.df)
        if not files:
            logger.warning("no bias frames in the database - bias correction skipped")
            return None
        files = self.prepare(files, "bias")
        master.create(files, **settings, nproc=self.nproc, remove=self.remove)
        self._done_with("bias")
        return master.path

    def master_dark(self, bias: Path | None) -> Path | None:
        if not self.enabled("dark"):
            logger.info("dark correction disabled")
            return None
        if self.exptime is None:
            logger.warning("no exposure time selected - dark correction skipped")
            return None
        settings = _combine_settings(self.config.get("dark"))
        signature = _signature(type="dark", bias=bias is not None, **settings, **self._prep_signature())
        master = MasterDark(self.master_dir, float(self.exptime), signature, self.prefix)
        if master.exists:
            logger.info(f"using existing masterdark '{master.path}'")
            return master.path
        files = database.dark_frames(self.df, self.exptime)
        if not files:
            logger.warning(f"no {float(self.exptime):g}s darks in the database - dark correction skipped")
            return None
        files = self.prepare(files, "dark")
        if bias is not None:
            # the lights get the bias subtracted separately: keep only the dark current here
            files = subtractfits(files, bias, remove=self.remove, prefix="b", nproc=self.nproc)
        master.create(files, **settings, nproc=self.nproc, remove=self.remove)
        self._done_with("dark")
        return master.path

    def master_flats(self, bias: Path | None) -> dict:
        """{light night: master flat path} (nights without flats are left out)."""
        if not self.enabled("flat"):
            logger.info("flat correction disabled")
            return {}
        if not self.filter:
            logger.warning("no filter selected - flat correction skipped")
            return {}
        flat_config = self.config.get("flat") or {}
        settings = _combine_settings(flat_config)
        signature = _signature(type="flat", bias=bias is not None, **settings, **self._prep_signature())
        fixed_night = flat_config.get("date") or None

        light_nights_of: dict = defaultdict(list)  # flat night -> light nights it serves
        flat_files: dict = {}
        for night in sorted({night_of(f) for f in self.lights}):
            files, flat_night = database.flat_frames(self.df, self.filter, night=fixed_night, near=night)
            if not files:
                which = f"night {fixed_night}" if fixed_night else f"any night near {night}"
                logger.warning(f"no usable {self.filter} sky flats for {which} - lights of {night} not flat-fielded")
                continue
            light_nights_of[flat_night].append(night)
            flat_files[flat_night] = files

        flats = {}
        for flat_night, light_nights in light_nights_of.items():
            master = MasterFlat(self.master_dir, self.filter, flat_night, signature, self.prefix)
            if master.exists:
                logger.info(f"using existing masterflat '{master.path}'")
            else:
                folder = f"flat_{self.filter}_{flat_night}"
                files = self.prepare(flat_files[flat_night], folder, night=flat_night)
                if bias is not None:
                    files = subtractfits(files, bias, remove=self.remove, prefix="b", nproc=self.nproc)
                master.create(files, **settings, nproc=self.nproc, remove=self.remove)
                self._done_with(folder)
            for night in light_nights:
                flats[night] = master.path
        return flats

    # --- lights ---

    def _hotpixel_weights(self, staged: list) -> list:
        """The weight map of every staged light (raw size, right after
        renaming), cropped like the lights: a copy of the hot-pixel mask, or
        all 1 when only maskfits masks come later (Mask Satellites); with
        Saturated Pixels the raw frame's saturated pixels weight 0 too; []
        with none of these."""
        if self.hotpixel_mask is None and not self.mask_satellites and self.saturation is None:
            return []
        try:
            weights = write_weights(staged, self.hotpixel_mask, self.tmp_dir / "weights", saturation=self.saturation)
        except ValueError as exc:
            raise PipelineError(str(exc)) from exc
        rows, cols = self.crop
        if rows is not None:
            weights = cropfits(weights, rows, cols, remove=self.remove, prefix="c", nproc=self.nproc)
        return weights

    def reduce_lights(self, bias, dark, flats: dict) -> list[Path]:
        staged = stage_files(self.lights, self.tmp_dir / "lights", prefix=self.prefix)
        # staged name -> light night; every later file name ends with its staged name
        nights = {f.name: night_of(src) for f, src in zip(staged, _sorted_sources(self.lights))}
        weights = self._hotpixel_weights(staged)
        files = self._overscan_and_crop(staged)

        def staged_name(path) -> str:
            name = Path(path).name
            return next(n for n in nights if name.endswith(n))
        shape = fits.getdata(files[0]).shape
        for name, master in (("masterbias", bias), ("masterdark", dark), *(("masterflat", f) for f in flats.values())):
            if master is not None and fits.getdata(master).shape != shape:
                raise PipelineError(
                    f"{name} '{master}' has shape {fits.getdata(master).shape}, the lights {shape} - "
                    "check the overscan/crop regions"
                )
        if bias is not None:
            files = subtractfits(files, bias, remove=self.remove, prefix="b", nproc=self.nproc)
        if dark is not None:
            files = subtractfits(files, dark, remove=self.remove, prefix="d", nproc=self.nproc)
        if flats:
            by_night = defaultdict(list)
            for f in files:
                by_night[nights[staged_name(f)]].append(f)
            divided = []
            for night, group in by_night.items():
                if night in flats:
                    group = dividefits(group, flats[night], remove=self.remove, prefix="f", nproc=self.nproc)
                divided.extend(group)
            files = divided
        files = rotatefits(files, remove=self.remove, prefix="r", nproc=self.nproc)
        if weights:  # turned exactly like their lights (same TRACK)
            weights = rotatefits(weights, remove=self.remove, prefix="r", nproc=self.nproc)

        self.reduced_dir.mkdir(parents=True, exist_ok=True)
        reduced = []
        for f in sorted(files):
            target = self.reduced_dir / staged_name(f)
            if self.remove:
                shutil.move(f, target)
            else:
                shutil.copy(f, target)
            reduced.append(target)
        for w in weights:  # reduced/<frame>.weight.fits
            target = weight_name(self.reduced_dir / staged_name(w))
            if self.remove:
                shutil.move(w, target)
            else:
                shutil.copy(w, target)
        if weights:
            logger.info(f"weight maps: {len(weights)} x <frame>{WEIGHT_SUFFIX} in {self.reduced_dir}")
        self._write_gain(reduced)
        self._done_with("lights")
        self._done_with("weights")
        if self.remove and self.tmp_dir.exists() and not any(self.tmp_dir.iterdir()):
            self.tmp_dir.rmdir()
        return reduced

    def _write_gain(self, files: list):
        """EGAIN (e-/ADU, from the camera profile) into the reduced frames, for
        SExtractor and SWarp. The camera's GAIN key is its gain setting, not
        e-/ADU, so it is left as it is."""
        if self.gain is None:
            logger.warning(
                f"the camera profile has no gain: no {GAIN_KEY} in the reduced frames, "
                "so SExtractor and SWarp leave out the photon noise"
            )
            return
        for f in files:
            fits.setval(f, GAIN_KEY, value=self.gain, comment="[e-/ADU] gain from the camera profile")
        logger.info(f"{GAIN_KEY} = {self.gain} e-/ADU written into {len(files)} reduced frames")

    def __call__(self) -> dict:
        if not self.lights:
            raise PipelineError("no light frames selected")
        missing = [str(f) for f in self.lights if not f.exists()]
        if missing:
            raise PipelineError(f"{len(missing)} light frames not found, e.g. {missing[0]}")
        logger.info(
            f"reducing {len(self.lights)} light frames ({self.config.get('object')}, {self.filter}, "
            f"{self.exptime}s) with {self.nproc} process(es)"
        )
        logger.info(f"master directory: {self.master_dir}")
        total = len(STEPS)
        self.progress(0, total, "Master bias ...")
        logger.info("########## MASTERBIAS ##########")
        bias = self.master_bias()
        self.progress(1, total, "Master dark ...")
        logger.info("########## MASTERDARK ##########")
        dark = self.master_dark(bias)
        self.progress(2, total, "Master flat ...")
        logger.info("########## MASTERFLAT ##########")
        flats = self.master_flats(bias)
        self.progress(3, total, "Light frames ...")
        logger.info("########## LIGHT FRAMES ##########")
        reduced = self.reduce_lights(bias, dark, flats)
        self.progress(total, total, "Done")
        logger.info(f"all {len(reduced)} light frames reduced -> {self.reduced_dir}")
        return {
            "masterbias": bias,
            "masterdark": dark,
            "masterflats": flats,
            "reduced": reduced,
        }


def _sorted_sources(files: list) -> list:
    """Archive files in the order stage_files copies them (observation order)."""
    from astropype.utilities import sort_files_by_obsdate

    return sort_files_by_obsdate([Path(f) for f in files])


def run(config: dict, progress: Progress | None = None, nproc: int | None = None) -> dict:
    """
    Run the reduction described by an astroreduce config.

    Parameters
    ----------
    config : dict
        The run config (see module docstring).
    progress : callable, optional
        Called as progress(step, total, text) at every step.
    nproc : int, optional
        Worker processes; default config['nproc'] or 1.

    Returns
    -------
    result : dict
        masterbias, masterdark (paths or None), masterflats ({night: path})
        and reduced (list of reduced light frames).
    """
    return _Run(config, progress, nproc)()


def default_nproc() -> int:
    """A sensible worker count: a full QHY600 frame is ~250 MB as float32."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def shell_settings(config: dict, python: str | None = None) -> str:
    """
    The run settings pipeline.sh needs, as bash assignments (it evals them):
    NPROC, SOLVE_WCS, REF_SERVER, REFCAT_DIR, RESAMPLE, RESAMPLE_ARGS (array),
    BACKGROUND, BACKGROUND_MODE, BACKGROUND_REFERENCE, BACKGROUND_REUSE_MASK, COADD, COADD_ARGS (array),
    KEEP_RESAMPLED,
    MASK_SATELLITES, MASKFITS, RUN_LABEL, ARCHIVED, ARCHIVED_FRAMES (array),
    ARCHIVED_NOTES (array) and RENORMALIZE_FLUX.

    Config keys: ``nproc``, ``wcs`` (the WCS tab: ``{"enabled", "server"}``
    or a bool; default off), ``refcat_dir``, ``resampling`` (the Resampling
    tab: ``{"enabled", "ra", "dec", "width", "height", "method"}`` or a bool;
    default off), ``background`` (the Background tab: ``{"enabled", "mode",
    "reference"}`` or a bool; default off; mode ``relative`` or ``frame``,
    missing: ``frame`` as before 0.3; reference: a reference file of another
    night for the relative mode, missing: the median of this run's frames;
    reuse_mask: take the source_mask.fits next to that file instead of
    maskfits, default true),
    ``coadd`` (the Coadd tab: ``{"enabled", "combine"}``
    or a bool; missing in configs from before 0.2, where ``resampling`` also
    meant the stack: then it follows ``resampling``), ``delete_tmp`` (False
    keeps the resampled frames after the coadd) and ``mask`` (the Mask tab:
    ``{"enabled", "satellites", "maskfits"}``; maskfits = the program to
    run, default ``maskfits``), ``files`` (the Select Files tab:
    ``{"source": "current"}``, or ``{"source": "archived", "runs": [...]}``:
    the reduced frames of those run directories are resampled, every step
    before is skipped; with frames of several runs, their flux scales are
    made relative to the median of them all, from SCAMP's raw FLXSCRAW).
    """
    from .refcat import DEFAULT_REFCAT_DIR, DEFAULT_SERVER

    wcs = config.get("wcs") or {}
    wcs = wcs if isinstance(wcs, dict) else {"enabled": bool(wcs)}
    resampling = _step(config, "resampling")
    background = _step(config, "background")
    if "coadd" in config:
        coadd = _step(config, "coadd")
    else:  # before 0.2 the Resampling tab also stacked, with its own combine type
        coadd = {"enabled": resampling.get("enabled"), "combine": resampling.get("combine")}
    exptime = f"{config.get('exptime')}s" if config.get("exptime") is not None else ""
    label = " ".join(str(x) for x in (config.get("object"), config.get("filter"), exptime) if x)
    runs = archived_runs(config)
    frames, notes = [], []
    if runs:
        from .archived import ArchiveError, frames as archived_frames

        try:
            frames, notes = archived_frames(runs)
        except ArchiveError as exc:
            raise PipelineError(f"archived runs: {exc}") from exc
    values = {
        "NPROC": int(config.get("nproc") or default_nproc()),
        "SOLVE_WCS": 1 if wcs.get("enabled") else 0,
        "REF_SERVER": wcs.get("server") or DEFAULT_SERVER,
        "REFCAT_DIR": str(config.get("refcat_dir") or DEFAULT_REFCAT_DIR),
        "RESAMPLE": 1 if resampling.get("enabled") else 0,
        "BACKGROUND": 1 if background.get("enabled") else 0,
        "BACKGROUND_MODE": background_mode(background),
        "BACKGROUND_REFERENCE": str(background.get("reference") or ""),
        "BACKGROUND_REUSE_MASK": 1 if background.get("reuse_mask", True) else 0,
        "COADD": 1 if coadd.get("enabled") else 0,
        "KEEP_RESAMPLED": 0 if config.get("delete_tmp", True) else 1,
        "MASK_SATELLITES": 1 if mask_satellites(config) else 0,
        "MASKFITS": (config.get("mask") or {}).get("maskfits") or "maskfits",
        "RUN_LABEL": label or "-",
        "ARCHIVED": 1 if runs else 0,
        "RENORMALIZE_FLUX": 1 if len(runs) > 1 else 0,
    }
    lines = [f"{key}={shlex.quote(str(value))}" for key, value in values.items()]
    lines.append(f"RESAMPLE_ARGS=({' '.join(shlex.quote(a) for a in _resample_args(resampling))})")
    lines.append(f"COADD_ARGS=({' '.join(shlex.quote(a) for a in _coadd_args(coadd))})")
    lines.append(f"ARCHIVED_FRAMES=({' '.join(shlex.quote(str(f)) for f in frames)})")
    lines.append(f"ARCHIVED_NOTES=({' '.join(shlex.quote(n) for n in notes)})")
    return "\n".join(lines)


def command(pipeline_dir, python: str | None = None) -> list:
    """The command line that runs the pipeline on a work directory (its config.yaml)."""
    return ["bash", str(PIPELINE_SH), str(Path(pipeline_dir)), "--python", python or sys.executable]


def background_mode(background: dict) -> str:
    """The Background step's mode: ``relative`` or ``frame`` (astroreduce.background.MODES)."""
    from .background import MODES

    mode = background.get("mode") or "frame"  # configs from before 0.3 fitted per frame
    if mode not in MODES:
        raise PipelineError(f"background mode {mode!r}: must be one of {', '.join(MODES)}")
    return mode


def archived_runs(config: dict) -> list:
    """The run directories whose reduced frames this run resamples (the
    Select Files tab, Use Archived); empty for a run on its own frames."""
    files = config.get("files") or {}
    if not isinstance(files, dict) or files.get("source") != "archived":
        return []
    return [Path(run).expanduser() for run in files.get("runs") or []]


def _step(config: dict, key: str) -> dict:
    """A step's settings in the config: a dict, or a bool for just on/off."""
    value = config.get(key) or {}
    return value if isinstance(value, dict) else {"enabled": bool(value)}


def _resample_args(resampling: dict) -> list:
    """resample.sh options from the Resampling tab's settings."""
    args = []
    if resampling.get("ra") and resampling.get("dec"):
        args += ["--center", f"{resampling['ra']},{resampling['dec']}"]
    width, height = resampling.get("width"), resampling.get("height")
    if width or height:
        args += ["--size", f"{width or height},{height or width}"]
    if resampling.get("method"):
        args += ["--resampling", str(resampling["method"]).upper()]
    return args


def _coadd_args(coadd: dict) -> list:
    """coadd.sh options from the Coadd tab's settings."""
    return ["--combine", str(coadd["combine"]).upper()] if coadd.get("combine") else []


def _print_progress(step: int, total: int, text: str):
    print(f"{PROGRESS_MARK} {step} {total} {text}", flush=True)


def main(argv: list | None = None) -> int:
    """``python -m astroreduce.pipeline config.yaml``: run the basic reduction
    of a config written by astroreduce, logging into its <directory>.log."""
    import argparse

    import yaml

    from astropype.logger import log_to_file

    parser = argparse.ArgumentParser(prog="python -m astroreduce.pipeline", description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="the run's config.yaml")
    parser.add_argument("-p", "--nproc", type=int, default=None, help="worker processes (default: from the config)")
    parser.add_argument(
        "--no-logfile", action="store_true",
        help="do not write the logfile (pipeline.sh already copies all output into it)",
    )
    parser.add_argument("--shell-settings", action="store_true", help="only print the settings pipeline.sh uses")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    if args.shell_settings:
        print(shell_settings(config))
        return 0
    # the config may have been moved along with its directory
    config.setdefault("pipeline_dir", str(args.config.resolve().parent))
    pipeline_dir = Path(config["pipeline_dir"])
    logfile = nullcontext() if args.no_logfile else log_to_file(log_path(pipeline_dir))
    with logfile:
        logger.info(f"astroreduce.pipeline: basic reduction -> {pipeline_dir}")
        try:
            run(config, progress=_print_progress, nproc=args.nproc)
        except PipelineError as exc:
            logger.error(f"astroreduce.pipeline: {exc}")
            return 1
        except Exception:
            logger.exception("astroreduce.pipeline: run failed")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
