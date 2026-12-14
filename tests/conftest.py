"""Shared fixtures: a small synthetic archive of tiny FITS frames that look
like the real qhy_*.fits files (same header keywords, a TAN WCS), so the
database tests run in milliseconds and never touch real data."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

NX, NY = 60, 40
PIXSCALE = 10.0  # arcsec / px -> 10' x 6.67' frames


def make_header(
    obj: str = "m33",
    filt: str = "r",
    exptime: float = 60.0,
    ra: float = 23.46,
    dec: float = 30.66,
    dateobs: str = "2026-12-02T20:00:00",
    wcs: bool = True,
    rotated: bool = False,
) -> fits.Header:
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = NX
    header["NAXIS2"] = NY
    if wcs:
        scale = PIXSCALE / 3600
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = (NX + 1) / 2
        header["CRPIX2"] = (NY + 1) / 2
        header["CRVAL1"] = ra
        header["CRVAL2"] = dec
        if rotated:  # detector x along Dec, like the real QHY headers
            header["CD1_1"], header["CD1_2"] = 0.0, -scale
            header["CD2_1"], header["CD2_2"] = scale, 0.0
        else:
            header["CD1_1"], header["CD1_2"] = -scale, 0.0
            header["CD2_1"], header["CD2_2"] = 0.0, scale
    header["DATE-OBS"] = dateobs
    header["OBJECT"] = obj
    header["EXPTIME"] = exptime
    header["FILTER"] = filt
    header["TEMPAVG"] = -20.0
    header["TEMPMIN"] = -20.5
    header["TEMPMAX"] = -19.5
    header["RA"] = ra / 15.0  # hours, as written by the telescope
    header["DE"] = dec
    header["PXSCALE"] = PIXSCALE
    header["AIRMASS"] = 1.2
    return header


def write_frame(path: Path, level: float = 1000.0, **header_kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((NY, NX), level, dtype=np.float32)
    fits.PrimaryHDU(data=data, header=make_header(**header_kwargs)).writeto(path, overwrite=True)
    return path


@dataclass
class Archive:
    root: Path
    nights: dict = field(default_factory=dict)  # night -> list of files

    def add(self, night: str, stamp: str, **kwargs) -> Path:
        path = write_frame(self.root / night / f"qhy_{night}{stamp}.fits", **kwargs)
        self.nights.setdefault(night, []).append(path)
        return path


@pytest.fixture
def archive(tmp_path) -> Archive:
    """Two nights with lights, calibrations and frames that must be skipped,
    one night without usable frames, and some clutter."""
    arc = Archive(tmp_path / "archive")
    n1, n2, n3 = "20261202", "20261203", "20261204"
    for i in range(3):
        arc.add(n1, f"2000{i:02d}", obj="M33", filt="r", exptime=60, dateobs=f"2026-12-02T20:00:{i:02d}")
    for i in range(2):
        arc.add(n1, f"2100{i:02d}", obj="M33", filt="H", exptime=150, dateobs=f"2026-12-02T21:00:{i:02d}")
    arc.add(n1, "180000", obj="sky", filt="r", exptime=2, wcs=False)
    for i in range(6):
        arc.add(n1, f"0600{i:02d}", obj="bias_pipeline", filt="O", exptime=0, level=500 + i)
    for i in range(6):
        arc.add(n1, f"0700{i:02d}", obj="dark_pipeline", filt="O", exptime=120, level=600 + i)
    # skipped: excluded substrings, non-pipeline calibrations, filter slots
    arc.add(n1, "220000", obj="TOI7525", filt="r", exptime=30)
    arc.add(n1, "220100", obj="focus_run", filt="r", exptime=5)
    arc.add(n1, "220200", obj="bias_manual", filt="O", exptime=0)
    arc.add(n1, "220300", obj="m15", filt="Slot5", exptime=30)
    for i in range(4):
        arc.add(n2, f"2000{i:02d}", obj="M15", filt="g", exptime=120, ra=322.49, dec=12.17, rotated=True)
    arc.add(n3, "200000", obj="test", filt="r", exptime=1)
    # clutter the update must ignore
    (arc.root / "comments").mkdir()
    (arc.root / "logfiles").mkdir()
    (arc.root / n1 / "notes.txt").write_text("not a frame")
    write_frame(arc.root / n1 / "other_20261202.fits")
    return arc


@pytest.fixture
def db_path(tmp_path) -> Path:
    return tmp_path / "db" / "database.pkl"


@pytest.fixture
def populated_db(archive, db_path) -> Path:
    from astroreduce import archive as database

    database.update(db_path, archive.root)
    return db_path


@pytest.fixture(autouse=True)
def tmp_master_dir(tmp_path, monkeypatch):
    """Runs started from the GUI in tests keep their master files in tmp,
    never in the real ~/.astroreduce/master."""
    from astroreduce import app_settings

    monkeypatch.setattr(app_settings, "DEFAULT_MASTER_DIR", tmp_path / "astroreduce" / "master")
    return app_settings.DEFAULT_MASTER_DIR


@pytest.fixture(autouse=True)
def tmp_refcat_dir(tmp_path, monkeypatch):
    """Reference catalogues stay in tmp, never the real ~/.astroreduce/refcat;
    GUI runs leave the WCS step off (it would query VizieR) unless a test
    switches it on."""
    from astroreduce import refcat
    from astroreduce import app_settings
    from astroreduce.tools import wcs_tab

    path = tmp_path / "astroreduce" / "refcat"
    monkeypatch.setattr(app_settings, "DEFAULT_REFCAT_DIR", path)
    monkeypatch.setattr(refcat, "DEFAULT_REFCAT_DIR", path)
    monkeypatch.setattr(wcs_tab, "WCS_DEFAULT_ENABLED", False)
    from astroreduce.tools import resampling_tab

    monkeypatch.setattr(resampling_tab, "RESAMPLING_DEFAULT_ENABLED", False)  # no SWarp in GUI test runs
    from astroreduce.tools import coadd_tab

    monkeypatch.setattr(coadd_tab, "COADD_DEFAULT_ENABLED", False)
    from astroreduce.tools import mask_tab

    monkeypatch.setattr(mask_tab, "HOTPIXEL_DEFAULT", False)  # GUI test runs have no hot-pixel mask
    monkeypatch.setattr(mask_tab, "SATURATED_DEFAULT", False)  # GUI test runs make no weight maps
    from astroreduce import refcat

    monkeypatch.setenv(refcat.SERVERS_ENV, "")  # wcs.sh never falls back to the real VizieR mirrors
    return path


@pytest.fixture(autouse=True)
def no_sky_survey_downloads(tmp_path, monkeypatch):
    """Tests never touch the network or the user's survey cache."""
    try:
        from astroreduce.database import sky_survey
    except ImportError:
        return

    def offline(url, timeout=30.0):
        raise OSError("network disabled in tests")

    monkeypatch.setattr(sky_survey, "_download", offline)
    monkeypatch.setattr(sky_survey, "CACHE_DIR", tmp_path / "hips")


@pytest.fixture(autouse=True)
def fake_trash(tmp_path, monkeypatch):
    """Files "moved to the Trash" in tests land in tmp_path/Trash, never in
    the real one."""
    from astroreduce import files

    trash = tmp_path / "Trash"

    def move(path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        trash.mkdir(exist_ok=True)
        path.rename(trash / path.name)

    monkeypatch.setattr(files, "move_to_trash", move)
    return trash
