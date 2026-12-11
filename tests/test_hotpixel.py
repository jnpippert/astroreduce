"""Hot-pixel masks in astroreduce: the weight maps of a pipeline run
(cropped and rotated with the lights) and the Hot Pixel menu."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits
from PySide6.QtCore import QSettings

from astropype import hotpixel
from astroreduce import archive as database, pipeline

from conftest import NX, NY, make_header
from test_pipeline import NIGHT, OS_COLS, STAR, _write, run_setup  # noqa: F401 (fixture)

HOT = [(5, 30), (20, 50), (33, 7)]  # (y, x) on the raw sensor
COLD = (12, 12)


def _dark(level=600.0, seed=0, cosmic=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:NY, 0:NX]
    data = level + 0.5 * xx + rng.normal(0, 2, (NY, NX))  # gradient + read noise
    for y, x in HOT:
        data[y, x] += 400
    data[COLD] -= 300
    if cosmic is not None:
        data[cosmic] += 5000
    return data.astype(np.float32)


@pytest.fixture
def darks(tmp_path):
    files = []
    for i in range(5):
        path = tmp_path / "darks" / f"dark_{i}.fits"
        path.parent.mkdir(exist_ok=True)
        header = make_header(obj="dark_pipeline", filt="O", exptime=300, wcs=False,
                             dateobs=f"2026-12-0{2 + i % 2}T07:00:0{i}")
        header["READMODE"], header["GAIN"], header["OFFSET"] = "High Gain 16BIT", 56, 14
        fits.writeto(path, _dark(seed=i, cosmic=(30, 40) if i == 0 else None), header)
        files.append(path)
    return files


# ------------------------------------------------------------ pipeline


def _raw_mask(tmp_path) -> Path:
    mask = np.ones((NY, NX), dtype=np.uint8)
    mask[STAR] = 0  # the bright pixel of the lights, on the raw sensor
    mask[0, 0] = 0  # in the overscan columns: cropped away
    path = tmp_path / "mask.fits"
    fits.writeto(path, mask)
    return path


def test_pipeline_writes_cropped_and_rotated_weight_maps(run_setup, tmp_path):  # noqa: F811
    config, _ = run_setup
    result = pipeline.run({**config, "hotpixel_mask": str(_raw_mask(tmp_path))})
    reduced = result["reduced"]
    assert len(reduced) == 3 and not any(p.name.endswith(".weight.fits") for p in reduced)
    for i, frame in enumerate(reduced):
        weight = hotpixel.weight_name(frame)
        data = fits.getdata(weight)
        light = fits.getdata(frame)
        assert data.shape == light.shape == (NY, NX - OS_COLS)
        assert int((data == 0).sum()) == 1  # the overscan pixel is cropped away
        # the masked pixel sits exactly on the light's bright pixel, also in the rotated frame
        assert np.unravel_index(np.argmin(data), data.shape) == np.unravel_index(np.argmax(light), light.shape)
        assert fits.getval(weight, hotpixel.MASK_KEY) == "mask.fits"
    assert not (Path(config["pipeline_dir"]) / "tmp").exists()


def test_pipeline_without_a_mask_writes_no_weights(run_setup):  # noqa: F811
    config, _ = run_setup
    pipeline.run(config)
    assert not list((Path(config["pipeline_dir"]) / "reduced").glob("*.weight.fits"))


def test_pipeline_rejects_a_wrong_mask(run_setup, tmp_path):  # noqa: F811
    config, _ = run_setup
    with pytest.raises(pipeline.PipelineError, match="not found"):
        pipeline.run({**config, "hotpixel_mask": str(tmp_path / "missing.fits")})
    small = tmp_path / "small.fits"
    fits.writeto(small, np.ones((10, 10), dtype=np.uint8))
    with pytest.raises(pipeline.PipelineError, match="10 x 10 px"):
        pipeline.run({**config, "hotpixel_mask": str(small)})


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


@pytest.fixture
def dark_db(tmp_path, darks):
    """A database with the 300 s darks plus three shorter ones."""
    root = tmp_path / "archive"
    for i, dark in enumerate(darks):
        night = "2026120" + fits.getval(dark, "DATE-OBS")[9]
        target = root / night / f"qhy_{night}0700{i:02d}.fits"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(dark.read_bytes())
    for i in range(3):
        _write(root, f"0800{i:02d}", _dark(seed=10 + i) / 5, obj="dark_pipeline", filt="O", exptime=60, wcs=False)
    db = tmp_path / "db" / "qhy_database.pkl"
    database.update(db, root)
    return db


def test_dark_table_lists_the_longest_darks_first(dark_db):
    from astroreduce.hotpixel_dialog import dark_table

    table = dark_table(database.load(dark_db))
    assert list(table["exptime"]) == [300.0] * 5 + [60.0] * 3
    assert set(table["night"]) == {"20261202", "20261203"}


def test_create_dialog_selects_the_longest_darks_and_creates_a_mask(window, qtbot, dark_db, tmp_path):
    from astroreduce.hotpixel_dialog import CreateMaskDialog

    window.selection_tab.set_database_path(dark_db)
    window._on_create_hotpixel_mask()
    dialog = window._hotpixel_dialog
    assert isinstance(dialog, CreateMaskDialog)
    assert dialog.exptime_combo.currentText().startswith("300 s  (5 darks)")
    assert len(dialog.selected_files()) == 5 and all("0700" in f for f in dialog.selected_files())
    # one mask per camera, named with its archive file prefix, next to the master files
    assert dialog.output == window.app_settings.master_dir / "qhy_hotpixel.fits"
    dialog.exptime_combo.setCurrentIndex(1)
    assert len(dialog.selected_files()) == 3
    dialog.exptime_combo.setCurrentIndex(0)
    dialog.kappa_spin.setValue(6)
    dialog.cold_check.setChecked(True)
    args = dialog.command()
    assert args[:2] == ["-m", "astropype.hotpixel"] and "--cold" in args and args[args.index("--kappa") + 1] == "6"

    with qtbot.waitSignal(dialog.finished_run, timeout=60000) as done:
        dialog.start()
    assert done.args == [True], dialog.status_label.text()
    mask = window.app_settings.master_dir / "qhy_hotpixel.fits"
    assert mask.exists() and "3 hot and 1 cold pixels" in dialog.status_label.text()
    assert window.app_settings.hotpixel_mask == mask  # "use this mask" is on by default
    assert window.current_mask_action.text() == "Current: qhy_hotpixel.fits"
    assert "3 hot" in window.statusBar().currentMessage()


def test_failed_creation_is_reported(window, qtbot, dark_db, tmp_path):
    window.selection_tab.set_database_path(dark_db)
    window._on_create_hotpixel_mask()
    dialog = window._hotpixel_dialog
    dialog._set_all(True)  # 300 s and 60 s darks have the same shape: fine; make one unreadable instead
    Path(dialog.selected_files()[0]).write_text("not a fits file")
    with qtbot.waitSignal(dialog.finished_run, timeout=60000) as done:
        dialog.start()
    assert done.args == [False] and dialog.status_label.text().startswith("Failed:")
    assert window.app_settings.hotpixel_mask is None


def test_set_and_clear_the_mask(window, tmp_path):
    assert window.current_mask_action.text() == "Current: no mask"
    assert not window.no_mask_action.isEnabled() and not window.show_mask_action.isEnabled()
    mask = _raw_mask(tmp_path)
    window.set_hotpixel_mask(mask)
    assert window.app_settings.hotpixel_mask == mask
    assert window.no_mask_action.isEnabled() and window.show_mask_action.isEnabled()
    window._on_show_hotpixel_mask()
    assert window._image is not None
    mask.unlink()
    window._update_hotpixel_menu()
    assert window.current_mask_action.text().endswith("(missing!)")
    window.no_mask_action.trigger()
    assert window.app_settings.hotpixel_mask is None


def test_menu_exists(window):
    titles = [action.text() for action in window.menuBar().actions()]
    assert "Hot Pixel" in titles
    assert [a.text() for a in window.hotpixel_menu.actions() if a.text()][:4] == ["Create Mask…", "Set Mask…", "No Mask",
                                                                  "Show Current Mask"]
