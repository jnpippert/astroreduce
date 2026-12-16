"""Select Files: archived runs (astroreduce.archived), the tab, what the main
window does with them, and a pipeline run that starts at the resampling."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from astroreduce import archived
from astroreduce.astrometry import SOLVED_KEY
from astroreduce.pipeline import PipelineError, command, shell_settings
from astroreduce.resampling import renormalize_flux_scales
from conftest import write_frame
from test_masking import window  # noqa: F401 (fixture)
from test_wcs import fake_swarp, swarp_calls  # noqa: F401 (fixtures)


def make_run(location: Path, name: str, night: str = "20261202", count: int = 3, solved=None, filt: str = "r",
             obj: str = "M33", raw_scale: float | None = None, weights: bool = True) -> Path:
    """A finished run: config.yaml and reduced/ frames (weight maps next to them); `solved`: how many
    of them SCAMP solved (default all); raw_scale: their FLXSCRAW."""
    run = location / name
    solved = count if solved is None else solved
    for i in range(count):
        frame = write_frame(run / "reduced" / f"m33_{filt}_qhy_{night}_{i + 1:03d}.fits", obj=obj)
        with fits.open(frame, mode="update") as hdul:
            if i < solved:
                hdul[0].header[SOLVED_KEY] = True
            if raw_scale is not None:
                hdul[0].header["FLXSCRAW"] = raw_scale
                hdul[0].header["FLXSCALE"] = 1.0  # relative to its own run
        if weights:
            fits.writeto(run / "reduced" / f"{frame.stem}.weight.fits", np.ones_like(fits.getdata(frame)))
    (run / "config.yaml").write_text(yaml.safe_dump({"object": obj, "filter": filt, "exptime": 60,
                                                     "nights": [night], "date": night}))
    return run


@pytest.fixture
def location(tmp_path) -> Path:
    loc = tmp_path / "runs"
    make_run(loc, "M33_r_20261210_V1", night="20261202", solved=2)
    make_run(loc, "M33_r_20261211_V1", night="20261203", count=2)
    (loc / "M33_r_20261212_V1").mkdir()  # started, nothing reduced
    (loc / "M33_r_20261212_V1" / "config.yaml").write_text("object: M33\n")
    (loc / "notes").mkdir()
    return loc


# ------------------------------------------------------------------ module

def test_find_runs_lists_runs_with_reduced_frames(location):
    runs = archived.find_runs(location)
    assert [r.name for r in runs] == ["M33_r_20261210_V1", "M33_r_20261211_V1"]
    assert len(runs[0].frames) == 3  # without the weight maps
    assert runs[0].label() == "M33_r_20261210_V1\nM33 r · 1 night · 3 frames"
    assert archived.find_runs(None) == [] and archived.find_runs(location / "missing") == []


def test_frames_of_archived_runs(location, tmp_path):
    first, second = location / "M33_r_20261210_V1", location / "M33_r_20261211_V1"
    frames, notes = archived.frames([first, second])
    assert [f.name for f in frames] == ["m33_r_qhy_20261202_001.fits", "m33_r_qhy_20261202_002.fits",
                                        "m33_r_qhy_20261203_001.fits", "m33_r_qhy_20261203_002.fits"]
    assert notes == ["M33_r_20261210_V1: the 2 of 3 frames SCAMP solved"]
    unsolved = make_run(tmp_path / "other", "M33_r_20261213_V1", night="20261205", solved=0)
    frames, notes = archived.frames([unsolved])
    assert len(frames) == 3 and "no frame solved by SCAMP" in notes[0]
    # one night reduced twice: the resampled frames would have the same names
    again = make_run(tmp_path / "other", "M33_r_20261210_V2", night="20261202")
    with pytest.raises(archived.ArchiveError, match="m33_r_qhy_20261202_001.fits is in M33_r_20261210_V1 and in "
                                                    "M33_r_20261210_V2"):
        archived.frames([first, again])
    with pytest.raises(archived.ArchiveError, match="no reduced frames"):
        archived.frames([location / "M33_r_20261212_V1"])


def test_summary_of_archived_runs(location, tmp_path):
    runs = [location / "M33_r_20261210_V1", location / "M33_r_20261211_V1"]
    assert archived.summary(runs) == {"object": "M33", "filter": "r", "exptime": 60,
                                      "nights": ["20261202", "20261203"], "date": "20261202,20261203"}
    other = make_run(tmp_path / "other", "M33_g_20261210_V1", filt="g", night="20261206")
    with pytest.raises(archived.ArchiveError, match="different filters"):
        archived.summary([runs[0], other])


def test_shell_settings_of_archived_runs(location, tmp_path):
    runs = [str(location / "M33_r_20261210_V1"), str(location / "M33_r_20261211_V1")]
    settings = shell_settings({"files": {"source": "archived", "runs": runs}, "resampling": True})
    assert "ARCHIVED=1" in settings and "RENORMALIZE_FLUX=1" in settings
    frames_line = next(line for line in settings.splitlines() if line.startswith("ARCHIVED_FRAMES="))
    assert frames_line.count(".fits") == 4 and "reduced/m33_r_qhy_20261203_002.fits" in frames_line
    assert "ARCHIVED_NOTES=('M33_r_20261210_V1: the 2 of 3 frames SCAMP solved')" in settings
    one = shell_settings({"files": {"source": "archived", "runs": runs[:1]}})
    assert "ARCHIVED=1" in one and "RENORMALIZE_FLUX=0" in one
    current = shell_settings({"files": {"source": "current"}})
    assert "ARCHIVED=0" in current and "ARCHIVED_FRAMES=()" in current
    assert "ARCHIVED=0" in shell_settings({})  # configs from before
    with pytest.raises(PipelineError, match="archived runs: .*no reduced frames"):
        shell_settings({"files": {"source": "archived", "runs": [str(location / "M33_r_20261212_V1")]}})


def test_flux_scales_of_several_runs(tmp_path):
    frames = []
    for i, raw in enumerate((0.010, 0.011, 0.0125, None)):
        frame = write_frame(tmp_path / f"f{i}.resamp.fits")
        with fits.open(frame, mode="update") as hdul:
            hdul[0].header["FLXSCALE"] = 1.0
            if raw is not None:
                hdul[0].header["FLXSCRAW"] = raw
        frames.append(frame)
    scales = renormalize_flux_scales(frames)
    assert scales == pytest.approx({"f0.resamp.fits": 0.010 / 0.011, "f1.resamp.fits": 1.0,
                                    "f2.resamp.fits": 0.0125 / 0.011})
    assert fits.getval(frames[2], "FLXSCALE") == pytest.approx(0.0125 / 0.011)
    assert fits.getval(frames[3], "FLXSCALE") == 1.0  # SCAMP did not solve its photometry
    assert renormalize_flux_scales(frames[3:]) == {}


# --------------------------------------------------------------------- GUI

def test_select_files_tab_before_the_resampling(window, location):  # noqa: F811
    from PySide6.QtCore import Qt

    from astroreduce.tools import FilesTab, QualityTab, ResamplingTab

    kinds = [type(t) for t in window.tool_tabs]
    assert kinds.index(QualityTab) + 1 == kinds.index(FilesTab) == kinds.index(ResamplingTab) - 1
    tab = window.files_tab
    assert not tab.use_archived() and tab.settings() == {"source": "current"} and tab.enabled_check.isHidden()
    assert not tab.runs_list.isEnabled() and "current run" in tab.note.text()
    window.run_panel.set_pipeline_location(location)  # the tab follows the pipeline location
    assert tab.runs_list.count() == 2 and tab.archived_runs() == []
    tab.archived_check.setChecked(True)
    assert tab.runs_list.isEnabled() and "0 of 2 runs ticked" in tab.note.text()
    # a click anywhere on the row ticks it: on the name (row 1) or on the box (row 0, at the left edge),
    # once each (not twice); rows are never selected (the orange highlight hid the tick)
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    list_view = tab.runs_list
    for row, on_name in ((1, True), (0, False)):
        rect = list_view.visualItemRect(list_view.item(row))
        x = rect.center().x() if on_name else rect.left() + 8
        QTest.mouseClick(list_view.viewport(), Qt.LeftButton, pos=QPoint(x, rect.center().y()))
    assert tab.archived_runs() == [location / "M33_r_20261210_V1", location / "M33_r_20261211_V1"]
    assert list_view.selectedItems() == []
    tab._toggle(list_view.item(0))
    assert tab.archived_runs() == [location / "M33_r_20261211_V1"] and "1 of 2" in tab.note.text()
    assert tab.settings() == {"source": "archived", "runs": [str(location / "M33_r_20261211_V1")]}
    make_run(location, "M33_r_20261214_V1", night="20261207")
    tab.refresh()  # keeps the ticks
    assert tab.runs_list.count() == 3 and tab.archived_runs() == [location / "M33_r_20261211_V1"]


def test_use_archived_switches_the_steps_before_off(window, location):  # noqa: F811
    from PySide6.QtCore import QSettings

    steps = window._steps_before_resampling()
    assert len(steps) == 8 and window.mask_tab in steps and window.wcs_tab in steps
    window.wcs_tab.enabled_check.setChecked(True)
    before = {tab: tab.is_active() for tab in steps}
    remembered = QSettings().value("pipeline/wcs_enabled", type=bool)
    window.files_tab.archived_check.setChecked(True)
    assert not any(tab.is_active() for tab in steps) and not any(tab.isEnabled() for tab in steps)
    assert not window.selection_tab.isEnabled() and window.resampling_tab.isEnabled()
    assert QSettings().value("pipeline/wcs_enabled", type=bool) == remembered  # the saved choice stays
    window.files_tab.archived_check.setChecked(False)
    assert {tab: tab.is_active() for tab in steps} == before and all(tab.isEnabled() for tab in steps)
    assert window.selection_tab.isEnabled()


def test_run_on_archived_runs(window, location, monkeypatch):  # noqa: F811
    from PySide6.QtCore import Qt

    window.run_panel.set_pipeline_location(location)
    window.files_tab.archived_check.setChecked(True)
    window._on_run_clicked()
    assert "tick at least one run in Select Files" in window.statusBar().currentMessage()
    for i in (0, 1):
        window.files_tab.runs_list.item(i).setCheckState(Qt.Checked)
    window._on_run_clicked()
    assert "starts at the resampling - tick Resampling" in window.statusBar().currentMessage()
    window.resampling_tab.enabled_check.setChecked(True)
    started = []
    monkeypatch.setattr("astroreduce.main_window.PipelineProcess.start", lambda self: started.append(self))
    window._on_run_clicked()  # no Selection needed: target and filter come from the archived runs
    assert started and "archived: 4 frames of 2 runs" in window.statusBar().currentMessage()
    (run_dir,) = [d for d in location.glob("M33_r_*_V*") if d.name not in
                  {"M33_r_20261210_V1", "M33_r_20261211_V1", "M33_r_20261212_V1"}]
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["files"] == {"source": "archived", "runs": [str(location / "M33_r_20261210_V1"),
                                                              str(location / "M33_r_20261211_V1")]}
    assert config["object"] == "M33" and config["filter"] == "r" and config["nights"] == ["20261202", "20261203"]
    assert config["lights"] == [] and config["hotpixel_mask"] is None
    assert not config["wcs"]["enabled"] and not config["mask"]["enabled"] and not config["flat"]["enabled"]
    assert config["resampling"]["enabled"]


# ---------------------------------------------------------------- pipeline

def test_pipeline_resamples_archived_runs(tmp_path, fake_swarp):  # noqa: F811
    location = tmp_path / "runs"
    first = make_run(location, "M33_r_20261210_V1", night="20261202", count=2, raw_scale=0.010)
    second = make_run(location, "M33_r_20261211_V1", night="20261203", count=2, raw_scale=0.0125)
    originals = {f: f.read_bytes() for run in (first, second) for f in (run / "reduced").iterdir()}
    work = location / "M33_r_20261215_V1"
    work.mkdir()
    config = {"nproc": 1, "delete_tmp": False, "resampling": True, "coadd": True, "wcs": True,
              "mask": {"enabled": True, "satellites": True, "maskfits": "/nonexistent/maskfits"},
              "lights": [], "files": {"source": "archived", "runs": [str(first), str(second)]}}
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    env = {**os.environ, "PATH": f"{fake_swarp[0]}:{os.environ['PATH']}"}
    result = subprocess.run(command(work, python=sys.executable), cwd=tmp_path, env=env, capture_output=True,
                            text=True, timeout=120)
    out = result.stdout
    assert result.returncode == 0, out + result.stderr
    assert "archived runs (Select Files): 4 reduced frames - reduction, masks and WCS skipped" in out
    assert "Masking Satellites" not in out and "SExtractor" not in out and not (work / "reduced").exists()
    assert "resampling the 4 frames of the archived runs" in out
    _, args = swarp_calls(fake_swarp)[1]  # the resampling: the archived frames and their weight maps
    for run in (first, second):
        for frame in archived.reduced_frames(run):
            assert str(frame) in args and str(frame.with_name(f"{frame.stem}.weight.fits")) in args
    assert "flux scales of 4 of 4 frames relative to the median of all runs" in out
    resampled = sorted((work / "resampled").glob("*_00?.resamp.fits"))
    assert len(resampled) == 4
    # the median of 0.010, 0.010, 0.0125, 0.0125: 0.01125
    assert fits.getval(resampled[0], "FLXSCAPP") == pytest.approx(0.010 / 0.01125)
    assert fits.getval(resampled[3], "FLXSCAPP") == pytest.approx(0.0125 / 0.01125)
    assert (work / "coadd" / f"{work.name}.fits").exists()
    assert all(f.read_bytes() == data for f, data in originals.items())  # the archived runs: untouched
