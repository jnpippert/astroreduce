"""Masks drawn in maskfits onto the weight maps: finding each frame's mask,
multiplying it on, the all-1 weight maps of Mask Satellites, the maskfits
step of pipeline.sh (with a fake maskfits) and the Mask tab."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits
from PySide6.QtCore import QSettings

from astropype import hotpixel
from astroreduce import masking, pipeline
from astropype.hotpixel import weight_name

from conftest import NX, NY, write_frame
from test_pipeline import run_setup  # noqa: F401 (fixture)


def export_mask(frame: Path, rows=slice(5, 10), cols=slice(10, 30), directory=None) -> Path:
    """What maskfits' quick export writes: mask_<frame>.fits, the frame's
    header with OBJECT = MASK, uint8 1 = keep, 0 = masked."""
    data, header = fits.getdata(frame, header=True)
    header["OBJECT"] = "MASK"
    mask = np.ones(data.shape, dtype=np.uint8)
    mask[rows, cols] = 0
    path = Path(directory or frame.parent) / f"mask_{frame.name}"
    fits.writeto(path, mask, header, overwrite=True)
    return path


@pytest.fixture
def frames(tmp_path):
    work = tmp_path / "run"
    return [write_frame(work / "reduced" / f"m33_r_qhy_20261202_00{i}.fits", obj="M33",
                        dateobs=f"2026-12-02T20:00:0{i}") for i in (1, 2)]


def test_find_mask(frames, tmp_path):
    assert masking.find_mask(frames[0], [frames[0].parent]) is None
    mask = export_mask(frames[0])
    assert masking.find_mask(frames[0], [frames[0].parent]) == mask
    assert masking.find_mask(frames[1], [frames[0].parent]) is None  # another frame's mask
    # ..._001 must not take the mask of ..._0010
    other = write_frame(frames[0].parent / "m33_r_qhy_20261202_0010.fits", dateobs="2026-12-02T20:00:01")
    export_mask(other)
    assert masking.find_mask(frames[0], [frames[0].parent]) == mask
    # found in the working directory too (maskfits' other export folder)
    cwd_mask = export_mask(frames[1], directory=tmp_path)
    assert masking.find_mask(frames[1], [frames[1].parent, tmp_path]) == cwd_mask
    assert not masking.is_frame(mask) and masking.is_frame(frames[0])
    assert not masking.is_frame(weight_name(frames[0]))


def test_apply_masks_multiplies_onto_the_weight_maps(frames, tmp_path):
    weight = weight_name(frames[0])
    start = np.ones((NY, NX), dtype=np.uint8)
    start[0, 0] = 0  # a hot pixel
    fits.writeto(weight, start)
    export_mask(frames[0])
    export_mask(frames[1], rows=slice(20, 22), cols=slice(0, NX))  # no weight map yet: made from the mask
    masks_dir = tmp_path / "run" / "masks"
    applied = masking.apply_masks(frames, masks_dir)
    assert {f.name: n for f, (_, n) in applied.items()} == {frames[0].name: 100, frames[1].name: 2 * NX}
    data = fits.getdata(weight)
    assert data.dtype == np.uint8 and data[0, 0] == 0 and data[5:10, 10:30].max() == 0
    assert int((data == 0).sum()) == 101  # hot pixel and satellite
    assert fits.getval(weight, masking.MASK_KEY) == f"mask_{frames[0].name}"
    assert int((fits.getdata(weight_name(frames[1])) == 0).sum()) == 2 * NX
    assert sorted(p.name for p in masks_dir.iterdir()) == sorted(f"mask_{f.name}" for f in frames)
    assert not list(frames[0].parent.glob("mask_*"))  # out of reduced/
    # again: nothing left to apply, the weight maps stay
    assert masking.apply_masks(frames, masks_dir) == {}
    assert int((fits.getdata(weight) == 0).sum()) == 101


def test_satellites_alone_start_with_weight_one(run_setup):  # noqa: F811
    config, _ = run_setup
    result = pipeline.run({**config, "mask": {"enabled": True, "satellites": True}})
    for frame in result["reduced"]:
        data = fits.getdata(weight_name(frame))
        assert data.dtype == np.uint8 and data.shape == fits.getdata(frame).shape and data.min() == 1
    off = pipeline.run({**config, "pipeline_dir": config["pipeline_dir"] + "_off",
                        "mask": {"enabled": False, "satellites": True}})
    assert not any(weight_name(f).exists() for f in off["reduced"])


def test_shell_settings_for_masks():
    settings = pipeline.shell_settings({"mask": {"enabled": True, "satellites": True, "maskfits": "/x/maskfits"}})
    assert "MASK_SATELLITES=1" in settings and "MASKFITS=/x/maskfits" in settings
    assert "MASK_SATELLITES=0" in pipeline.shell_settings({"mask": {"enabled": False, "satellites": True}})
    assert "MASKFITS=maskfits" in pipeline.shell_settings({})


@pytest.fixture
def fake_maskfits(tmp_path):
    """Fake maskfits: logs its arguments and working directory, then quick-
    exports a mask for its first frame, as maskfits does."""
    script = tmp_path / "bin" / "maskfits"
    script.parent.mkdir()
    script.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$PWD :: $@" >> {tmp_path}/maskfits_calls.log
        shift 2  # -m s
        {sys.executable} -c "
        import sys, numpy as np
        from astropy.io import fits
        data, header = fits.getdata(sys.argv[1], header=True)
        header['OBJECT'] = 'MASK'
        mask = np.ones(data.shape, dtype=np.uint8); mask[3:6, :] = 0
        fits.writeto('mask_' + sys.argv[1], mask, header)
        " "$1"
        """))
    script.chmod(0o755)
    return script, tmp_path / "maskfits_calls.log"


def test_script_opens_maskfits_and_applies_its_masks(frames, tmp_path, fake_maskfits):
    work = frames[0].parent.parent
    for frame in frames:  # as the reduction leaves them with Mask Satellites
        fits.writeto(weight_name(frame), np.ones((NY, NX), dtype=np.uint8))
    script, calls = fake_maskfits
    config = {"nproc": 1, "mask": {"enabled": True, "satellites": True, "maskfits": str(script)}}
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*pipeline.command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    (call,) = calls.read_text().splitlines()
    cwd, args = call.split(" :: ")
    assert Path(cwd).resolve() == (work / "reduced").resolve()
    assert args.split() == ["-m", "s", *[f.name for f in frames]]  # frames only, no weight maps
    assert "Masking Satellites" in result.stdout and "applied to 1 of 2 frames" in result.stdout
    assert int((fits.getdata(weight_name(frames[0])) == 0).sum()) == 3 * NX
    assert fits.getdata(weight_name(frames[1])).min() == 1
    assert (work / "masks" / f"mask_{frames[0].name}").exists()
    assert sorted(p.name for p in (work / "reduced").iterdir()) == sorted(
        [f.name for f in frames] + [weight_name(f).name for f in frames])

    calls.unlink()
    skipped = subprocess.run([*pipeline.command(work, python=sys.executable), "--no-reduction", "--no-mask"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert skipped.returncode == 0 and not calls.exists()


def test_script_stops_without_maskfits(frames, tmp_path):
    work = frames[0].parent.parent
    config = {"nproc": 1, "mask": {"enabled": True, "satellites": True, "maskfits": str(tmp_path / "nope")}}
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*pipeline.command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 1 and "maskfits not found" in result.stdout


# ------------------------------------------------------------ GUI


@pytest.fixture
def window(qtbot, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    qapp.setOrganizationName("astroreduce-tests")
    qapp.setApplicationName("astroreduce-tests")
    from astroreduce.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    return win


def test_mask_tab(window, tmp_path):
    from astroreduce.tools import FlatTab, MaskTab, WCSTab

    kinds = [type(t) for t in window.tool_tabs]
    assert kinds.index(FlatTab) + 1 == kinds.index(MaskTab) == kinds.index(WCSTab) - 1
    tab = window.mask_tab
    assert tab.is_active() and not tab.use_hotpixels() and not tab.mask_satellites()  # tests: hot pixels off
    assert "no mask" in tab.hotpixel_label.text()
    mask = tmp_path / "qhy_hotpixel.fits"
    fits.writeto(mask, np.ones((NY, NX), dtype=np.uint8))
    window.set_hotpixel_mask(mask)
    assert tab.hotpixel_label.text() == "qhy_hotpixel.fits"
    tab.hotpixel_check.setChecked(True)
    tab.satellites_check.setChecked(True)
    assert tab.use_hotpixels() and tab.mask_satellites()
    assert tab.settings()["satellites"] is True and "maskfits" in tab.settings()
    tab.enabled_check.setChecked(False)
    assert not tab.use_hotpixels() and not tab.mask_satellites()


def test_find_maskfits(tmp_path, monkeypatch):
    from astroreduce.tools import mask_tab

    monkeypatch.setattr(mask_tab.shutil, "which", lambda name: None)
    monkeypatch.setattr(mask_tab.sys, "executable", str(tmp_path / "py" / "python"))  # none beside Python
    tool = tmp_path / "bin" / "maskfits"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setattr(mask_tab, "MASKFITS_PLACES", (str(tmp_path / "nothing"), str(tmp_path / "b*" / "maskfits")))
    assert mask_tab.find_maskfits() == str(tool)
    monkeypatch.setattr(mask_tab, "MASKFITS_PLACES", ())
    assert mask_tab.find_maskfits() is None
    beside = tmp_path / "py" / "maskfits"  # installed with astroreduce
    beside.parent.mkdir()
    beside.write_text("#!/bin/sh\n")
    beside.chmod(0o755)
    assert mask_tab.find_maskfits() == str(beside)


def test_run_needs_a_mask_and_maskfits(window, tmp_path):
    window.mask_tab.hotpixel_check.setChecked(True)
    window.run_panel.pipeline_location = lambda: tmp_path
    window.selection_tab.selection = lambda: {"object": "M33", "filter": "r", "exptime": 60, "date": None,
                                              "nights": [], "lights": ["x.fits"]}
    window._on_run_clicked()
    assert "No hot-pixel mask" in window.statusBar().currentMessage()
    window.mask_tab.hotpixel_check.setChecked(False)
    window.mask_tab.satellites_check.setChecked(True)
    window.mask_tab.maskfits = None
    window._on_run_clicked()
    assert "needs maskfits" in window.statusBar().currentMessage()
    assert not list(tmp_path.glob("M33_*"))  # no run directory made


def test_saturated_pixels_get_weight_zero(run_setup, tmp_path):  # noqa: F811
    from test_pipeline import OS_COLS

    config, lights = run_setup
    raw = fits.getdata(lights[0]).astype(float)
    level = float((np.median(raw) + raw.max()) / 2)  # the star is 'saturated'
    expected = int((raw[:, OS_COLS:] >= level).sum())  # inside the crop
    assert expected > 0
    result = pipeline.run({**config, "mask": {"enabled": True, "saturated": True, "saturation": level}})
    for frame in result["reduced"]:
        data, header = fits.getdata(weight_name(frame), header=True)
        assert data.dtype == np.uint8 and int((data == 0).sum()) == expected  # cropped and rotated with it
        assert header[hotpixel.SATURATION_KEY] == level and header[hotpixel.NSATURATED_KEY] == expected

    # the level from the camera profile; off: no weight maps
    profile = tmp_path / "camera.yaml"
    profile.write_text(f"name: test\nfile_prefix: qhy\ngain: 1.0\nsaturation: {level}\n")
    assert pipeline.saturation_level({"camera_profile": str(profile), "mask": {"saturated": True}}) == level
    assert pipeline.saturation_level({"camera_profile": str(profile),
                                      "mask": {"saturated": True, "saturation": 100}}) == 100
    assert pipeline.saturation_level({"camera_profile": str(profile),
                                      "mask": {"enabled": False, "saturated": True}}) is None
    assert pipeline.saturation_level({"mask": {"saturated": False, "saturation": 100}}) is None
    with pytest.raises(pipeline.PipelineError, match="needs a saturation level"):
        pipeline.saturation_level({"mask": {"saturated": True}})
    with pytest.raises(pipeline.PipelineError, match="must be > 0"):
        pipeline.saturation_level({"mask": {"saturated": True, "saturation": -1}})


def test_mask_tab_saturation(window):  # noqa: F811
    tab = window.mask_tab
    assert not tab.mask_saturated()  # tests: off (conftest)
    assert tab.saturation_spin.value() == 65534  # the QHY600 profile, loaded at start
    assert tab.saturation_label.text() == "from the camera profile" and tab.saturation_spin.isHidden()
    tab.saturated_check.setChecked(True)
    assert tab.mask_saturated() and tab.saturation() == 65534 and not tab.saturation_spin.isHidden()
    tab.saturation_spin.setValue(60000)
    assert tab.saturation() == 60000 and tab.saturation_label.text() == "camera profile: 65534 ADU"
    assert tab.settings()["saturated"] is True and tab.settings()["saturation"] == 60000
    window._on_camera_profile_changed({"saturation": None})  # a camera without a level
    assert tab.saturation() is None and "no saturation level in the camera profile - set one" in tab.saturation_label.text()
    tab.enabled_check.setChecked(False)
    assert tab.saturation() is None and not tab.mask_saturated()


def test_run_needs_a_saturation_level(window, tmp_path):  # noqa: F811
    window.mask_tab.saturated_check.setChecked(True)
    window.mask_tab.set_saturation_default(None)
    window.run_panel.pipeline_location = lambda: tmp_path
    window.selection_tab.selection = lambda: {"object": "M33", "filter": "r", "exptime": 60, "date": None,
                                              "nights": [], "lights": ["x.fits"]}
    window._on_run_clicked()
    assert "Saturated Pixels needs a saturation level" in window.statusBar().currentMessage()
    assert not list(tmp_path.glob("M33_*"))
