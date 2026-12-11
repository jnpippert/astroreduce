"""Choosing the pipeline's light frames from the database: the query
functions in astroreduce.archive and astroreduce's Selection tab."""

import sys

import pytest
from PySide6.QtCore import QSettings, Qt

from astroreduce import archive as database
from astroreduce import pipeline as astropype_pipeline


@pytest.fixture
def selection_db(archive, db_path):
    # a second M33 r night, so night selection has something to choose
    for i in range(2):
        archive.add("20261203", f"2200{i:02d}", obj="M33", filt="r", exptime=60, dateobs=f"2026-12-03T22:00:{i:02d}")
    database.update(db_path, archive.root)
    return db_path


# ------------------------------------------------------------------ queries


def test_observed_objects_filters_exptimes(selection_db):
    df = database.load(selection_db)
    objects = database.observed_objects(df)
    assert list(objects["object"]) == ["m33", "m15"]  # 5x60 + 2x150 = 600 s > 480 s
    assert objects.set_index("object").loc["m33", "frames"] == 7
    filters = database.observed_filters(df, "M33")  # case-insensitive target
    assert set(filters["filter"]) == {"r", "H"}
    exptimes = database.observed_exptimes(df, "m33", "r")
    assert list(exptimes["exptime"]) == [60.0]
    assert exptimes["frames"].iloc[0] == 5


def test_observed_nights_and_lights(selection_db):
    df = database.load(selection_db)
    nights = database.observed_nights(df, "m33", "r", 60)
    assert list(nights["night"]) == ["20261202", "20261203"]
    assert list(nights["frames"]) == [3, 2]
    every = database.select_light_frames(df, "m33", "r", 60)
    assert len(every) == 5
    second = database.select_light_frames(df, "m33", "r", 60, ["20261203"])
    assert len(second) == 2 and all("/20261203/" in f for f in second)
    assert database.select_light_frames(df, "m33", "r", 60, []) == []


def test_calibrations_are_never_lights(selection_db):
    df = database.load(selection_db)
    assert not {"bias_pipeline", "dark_pipeline", "sky"} & set(database.observed_objects(df)["object"])
    assert database.night_string("2026-12-02 00:00:00") == "20261202"


# ---------------------------------------------------------------------- tab


@pytest.fixture
def tab(qtbot, selection_db, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce.tools import SelectionTab

    widget = SelectionTab()
    qtbot.addWidget(widget)
    widget.set_database_path(selection_db)
    return widget


def test_tab_offers_what_was_observed(tab):
    assert [tab.object_combo.itemData(i) for i in range(tab.object_combo.count())] == ["m33", "m15"]
    assert tab.filter_combo.currentData() in ("r", "H")
    tab.filter_combo.setCurrentIndex(tab.filter_combo.findData("r"))
    assert tab.exptime_combo.currentData() == 60.0
    assert tab.nights_list.count() == 2
    sel = tab.selection()
    assert sel["object"] == "m33" and sel["filter"] == "r" and sel["exptime"] == 60.0
    assert sel["nights"] == ["20261202", "20261203"]
    assert sel["date"] == "20261202,20261203"
    assert len(sel["lights"]) == 5
    assert "5 lights" in tab.summary_label.text()


def test_tab_night_checkboxes(tab, qtbot):
    tab.filter_combo.setCurrentIndex(tab.filter_combo.findData("r"))
    with qtbot.waitSignal(tab.selectionChanged):
        tab.nights_list.item(0).setCheckState(Qt.Unchecked)
    assert tab.selected_nights() == ["20261203"]
    assert len(tab.light_frames()) == 2
    tab._check_all(Qt.Unchecked)
    assert tab.light_frames() == []
    assert tab.summary_label.text() == "No lights selected"
    tab._check_all(Qt.Checked)
    assert len(tab.light_frames()) == 5


def test_tab_keeps_choice_on_reload(tab):
    tab.object_combo.setCurrentIndex(tab.object_combo.findData("m15"))
    tab.reload()
    assert tab.object_combo.currentData() == "m15"
    assert tab.filter_combo.currentData() == "g"
    assert len(tab.light_frames()) == 4


def test_tab_without_database(qtbot, tmp_path):
    from astroreduce.tools import SelectionTab

    widget = SelectionTab()
    qtbot.addWidget(widget)
    widget.set_database_path(tmp_path / "missing.pkl")
    assert widget.object_combo.count() == 0
    assert not widget.object_combo.isEnabled()
    assert widget.selection()["lights"] == []
    assert "Update" in widget.status_label.text()


def test_run_writes_script_and_reduces_selected_lights(qtbot, selection_db, tmp_path, qapp, monkeypatch, tmp_master_dir):
    import yaml

    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.run_panel.nproc_spin.setValue(1)
    win.selection_tab.set_database_path(selection_db)
    tab = win.selection_tab
    tab.object_combo.setCurrentIndex(tab.object_combo.findData("m33"))
    tab.filter_combo.setCurrentIndex(tab.filter_combo.findData("r"))
    tab.nights_list.item(0).setCheckState(Qt.Unchecked)
    location = tmp_path / "runs"
    location.mkdir()
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: location)
    progress = []

    win._on_run_clicked()
    assert not win.run_panel.run_btn.isEnabled()
    assert win.file_browser.current_dir == next(location.glob("m33_*")).resolve()
    win._pipeline_run.progressed.connect(lambda *args: progress.append(args))
    qtbot.waitUntil(lambda: not win._pipeline_run.is_running(), timeout=60_000)
    qtbot.waitUntil(lambda: win.run_panel.run_btn.isEnabled())

    (pipeline_dir,) = list(location.iterdir())
    config = yaml.safe_load((pipeline_dir / "config.yaml").read_text())
    assert config["object"] == "m33" and config["nights"] == ["20261203"]
    assert len(config["lights"]) == 2
    assert config["master_dir"] == str(tmp_master_dir)
    assert config["nproc"] == 1
    assert not (pipeline_dir / "run_pipeline.sh").exists() and not (pipeline_dir / "astromatic").exists()
    log = (pipeline_dir / f"{pipeline_dir.name}.log").read_text()
    assert "pipeline.sh started: m33" in log and f"rerun: bash {astropype_pipeline.PIPELINE_SH}" in log
    assert "astroreduce: pipeline run started" in log  # the GUI's lines
    assert "basic reduction ->" in log and "pipeline finished" in log  # the script's output
    assert "astroreduce: pipeline finished, 2 reduced frames" in log
    assert len(list((pipeline_dir / "reduced").glob("*.fits"))) == 2
    assert progress and progress[-1][:2] == (4, 4)
    assert "finished" in win.statusBar().currentMessage()
    assert (tmp_master_dir / "qhy_masterbias.fits").exists()
    assert not (location / "master").exists()
    listed = [win.file_browser.list_widget.item(i).text() for i in range(win.file_browser.list_widget.count())]
    assert "reduced/" in listed and "tmp/" not in listed

    browser = win.file_browser
    browser.master_btn.click()
    assert browser.current_dir == tmp_master_dir.resolve()
    assert "qhy_masterbias.fits" in [browser.list_widget.item(i).text() for i in range(browser.list_widget.count())]
    browser.work_btn.click()
    assert browser.current_dir == pipeline_dir.resolve()


def test_failed_run_is_reported(qtbot, selection_db, tmp_path, qapp, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.selection_tab.set_database_path(selection_db)
    win._pipeline_python = "false"  # the script's first step exits with 1
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: tmp_path)
    win._on_run_clicked()
    qtbot.waitUntil(lambda: win.run_panel.run_btn.isEnabled(), timeout=10_000)
    assert "failed" in win.statusBar().currentMessage()
    (pipeline_dir,) = list(tmp_path.glob("*_V1"))
    log = (pipeline_dir / f"{pipeline_dir.name}.log").read_text()
    assert "cannot read the settings" in log and "pipeline failed (exit code 1)" in log


def test_work_and_masters_buttons_before_any_run(qtbot, tmp_path, qapp, monkeypatch, tmp_master_dir):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    browser = win.file_browser
    start = browser.current_dir
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: None)
    browser.work_btn.click()
    assert browser.current_dir == start
    browser.master_btn.click()  # no run yet: no master directory
    assert "No master files yet" in win.statusBar().currentMessage()
    assert browser.current_dir == start
    tmp_master_dir.mkdir(parents=True)
    browser.master_btn.click()
    assert browser.current_dir == tmp_master_dir.resolve()

    location = tmp_path / "runs"
    location.mkdir()
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: location)
    browser.work_btn.click()  # no run yet: the pipeline location
    assert browser.current_dir == location.resolve()


def test_settings_change_master_dir(qtbot, tmp_path, qapp, tmp_master_dir):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce.app_settings import AppSettings, SettingsDialog

    settings = AppSettings()
    assert settings.master_dir == tmp_master_dir  # default
    dialog = SettingsDialog(settings)
    qtbot.addWidget(dialog)
    assert dialog.master_edit.text() == str(tmp_master_dir)
    other = tmp_path / "my_masters"
    dialog.master_edit.setText(str(other))
    dialog._accept()
    assert AppSettings().master_dir == other  # remembered

    dialog = SettingsDialog(settings)
    qtbot.addWidget(dialog)
    (tmp_path / "a_file").write_text("x")
    dialog.master_edit.setText(str(tmp_path / "a_file"))
    dialog._accept()
    assert "Not a directory" in dialog.error_label.text()
    assert AppSettings().master_dir == other
    dialog.master_edit.setText("")  # empty -> back to the default
    dialog._accept()
    assert AppSettings().master_dir == tmp_master_dir


def test_settings_change_refcat_dir(qtbot, tmp_path, qapp, tmp_refcat_dir):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce.app_settings import AppSettings, SettingsDialog

    settings = AppSettings()
    assert settings.refcat_dir == tmp_refcat_dir
    dialog = SettingsDialog(settings)
    qtbot.addWidget(dialog)
    assert dialog.refcat_edit.text() == str(tmp_refcat_dir)
    dialog.refcat_edit.setText(str(tmp_path / "gaia"))
    dialog._accept()
    assert AppSettings().refcat_dir == tmp_path / "gaia" and dialog.result() == SettingsDialog.Accepted


def test_run_uses_master_dir_from_settings(qtbot, selection_db, tmp_path, qapp, monkeypatch):
    import yaml

    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.selection_tab.set_database_path(selection_db)
    win.app_settings.master_dir = tmp_path / "elsewhere"
    win.app_settings.refcat_dir = tmp_path / "refs"
    assert not win.wcs_tab.is_active()  # off in tests (conftest)
    win.wcs_tab.enabled_check.setChecked(True)
    win.wcs_tab.server_combo.setCurrentIndex(win.wcs_tab.server_combo.findData("vizier.idia.ac.za"))
    win._pipeline_python = "true"  # only the written config matters here
    location = tmp_path / "runs"
    location.mkdir()
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: location)
    win._on_run_clicked()
    qtbot.waitUntil(lambda: win.run_panel.run_btn.isEnabled(), timeout=10_000)
    config = yaml.safe_load((next(location.iterdir()) / "config.yaml").read_text())
    assert config["master_dir"] == str(tmp_path / "elsewhere")
    assert config["wcs"]["enabled"] is True and config["wcs"]["server"] == "vizier.idia.ac.za"
    assert config["refcat_dir"] == str(tmp_path / "refs")
    settings = astropype_pipeline.shell_settings(config)
    assert "SOLVE_WCS=1" in settings and "REF_SERVER=vizier.idia.ac.za" in settings
    assert str(tmp_path / "refs") in settings
    from astroreduce.tools.wcs_tab import WCSTab

    tab = WCSTab()  # both remembered
    qtbot.addWidget(tab)
    assert tab.is_active() and tab.server() == "vizier.idia.ac.za"
    assert "Settings" in [a.text() for a in win.menuBar().actions()]


def test_run_needs_lights(qtbot, tmp_path, qapp, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.selection_tab.set_database_path(tmp_path / "missing.pkl")
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: tmp_path)
    win._on_run_clicked()
    assert win._pipeline_run is None
    assert "Selection" in win.statusBar().currentMessage()


def test_frame_counts_shown_as_hash(tab):
    tab.filter_combo.setCurrentIndex(tab.filter_combo.findData("r"))
    assert "#7" in tab.object_combo.itemText(0)  # m33: 5 r + 2 H
    assert "#5" in tab.exptime_combo.currentText()
    assert "#3" in tab.nights_list.item(0).text()
    assert " fr" not in tab.object_combo.itemText(0)


def test_observation_summary(selection_db):
    df = database.light_frames(database.load(selection_db))
    summary = database.observation_summary(df).set_index(["object", "filter", "exptime"])
    row = summary.loc[("m33", "r", 60.0)]
    assert row["frames"] == 5 and row["nights"] == 2
    assert row["total_h"] == pytest.approx(5 * 60 / 3600)
    assert database.observation_summary(df.iloc[0:0]).empty


def test_fields_for_filter(selection_db):
    fields = database.load_fields(selection_db)
    every = database.fields_for_filter(fields)
    assert list(every["object"]) == ["m33", "m15"]
    assert every.set_index("object").loc["m33", "filters"] == "H r"
    only_r = database.fields_for_filter(fields, "r")
    assert list(only_r["object"]) == ["m33"] and only_r["frames"].iloc[0] == 5
    assert database.mean_position([359.0, 1.0], [0.0, 0.0])[0] == pytest.approx(0.0, abs=1e-9) or \
        database.mean_position([359.0, 1.0], [0.0, 0.0])[0] == pytest.approx(360.0)


def test_pause_resume_and_status_lamp(qtbot, selection_db, tmp_path, qapp, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    assert win.banner.status == "standby"
    assert not win.run_panel.pause_btn.isEnabled()
    win.selection_tab.set_database_path(selection_db)
    # a "python" that prints, sleeps, prints: long enough to pause it
    fake = tmp_path / "fake_python"
    fake.write_text(f"#!/bin/sh\ncase \"$*\" in *--shell-settings*) exec {sys.executable} \"$@\" ;; esac\n"
                    "echo step-one\nsleep 1\necho step-two\n")
    fake.chmod(0o755)
    win._pipeline_python = str(fake)
    location = tmp_path / "runs"
    location.mkdir()
    monkeypatch.setattr(win.run_panel, "pipeline_location", lambda: location)
    win._on_run_clicked()
    run = win._pipeline_run
    assert win.banner.status == "running"
    qtbot.waitUntil(lambda: "step-one" in win.console_widget.toPlainText(), timeout=10_000)

    win.run_panel.pause_btn.click()
    assert run.paused and win.banner.status == "paused"
    assert win.run_panel.pause_btn.text() == "▶"
    qtbot.wait(1500)  # sleep 1 would have ended - but the whole group is stopped
    assert run.is_running() and "step-two" not in win.console_widget.toPlainText()

    win.run_panel.pause_btn.click()
    assert not run.paused and win.banner.status == "running"
    qtbot.waitUntil(lambda: not run.is_running(), timeout=10_000)
    assert "step-two" in win.console_widget.toPlainText()
    assert win.banner.status == "standby" and not win.run_panel.pause_btn.isEnabled()
    log = (run.pipeline_dir / f"{run.pipeline_dir.name}.log").read_text()
    assert "pipeline paused" in log and "pipeline resumed" in log


def test_remembers_location_and_last_work_dir(qtbot, selection_db, tmp_path, qapp, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    location = tmp_path / "runs"
    location.mkdir()
    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.run_panel.set_pipeline_location(location)
    win.selection_tab.set_database_path(selection_db)
    win._pipeline_python = "true"
    win._on_run_clicked()
    qtbot.waitUntil(lambda: win.run_panel.run_btn.isEnabled(), timeout=10_000)
    (run_dir,) = list(location.iterdir())

    again = main_window.MainWindow()  # a new session
    qtbot.addWidget(again)
    assert again.run_panel.pipeline_location() == location
    again.file_browser.set_directory(tmp_path)
    again.file_browser.work_btn.click()
    assert again.file_browser.current_dir == run_dir.resolve()


def test_menu_bar_is_native(qtbot, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    assert [a.text() for a in win.menuBar().actions()] == ["File", "Database", "Hot Pixel", "Cuts", "Scale", "Color", "Settings"]


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS menu bar name")
def test_macos_app_name():
    from astroreduce import macos

    assert macos.set_app_name("astroreduce")
    assert macos.bundle_name() == "astroreduce"


def test_wcs_tab_mirrors(qtbot, tmp_path, qapp, monkeypatch):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce.tools import wcs_tab

    tab = wcs_tab.WCSTab()
    qtbot.addWidget(tab)
    assert tab.server() == "vizier.unistra.fr"  # Strasbourg by default
    assert [tab.server_combo.itemText(i) for i in range(tab.server_combo.count())][0] == "Strasbourg (CDS)"
    assert tab.settings()["server"] == "vizier.unistra.fr"
    monkeypatch.setattr(wcs_tab, "check_server", lambda server: (server == "vizier.idia.ac.za", f"{server}: tested"))
    tab.check()
    qtbot.waitUntil(lambda: tab.check_btn.isEnabled(), timeout=5000)
    assert tab.status_label.text() == "✗ vizier.unistra.fr: tested"
    tab.server_combo.setCurrentIndex(tab.server_combo.findData("vizier.idia.ac.za"))
    tab.check()
    qtbot.waitUntil(lambda: tab.check_btn.isEnabled(), timeout=5000)
    assert tab.status_label.text() == "✓ vizier.idia.ac.za: tested"
