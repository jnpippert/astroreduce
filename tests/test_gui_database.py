"""GUI tests for the Database menu windows (offscreen, via pytest-qt)."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt

pytest.importorskip("pytestqt")

from astroreduce import archive as database
from astroreduce.database import DatabaseSettings, InspectWindow, LocationsDialog, SkyPlotWindow, UpdateDialog
from astroreduce.database.inspect_window import DataFrameModel, _format
from types import SimpleNamespace

from astroreduce.database import projection
from astroreduce.database.sky_plot import DETAIL_VIEW_DEG, FIELD_VIEW_DEG, FULL_XLIM, _ecliptic, _galactic_plane


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, qapp):
    """Keep QSettings away from the user's real preferences."""
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    qapp.setOrganizationName("astroreduce-tests")
    qapp.setApplicationName("astroreduce-tests")


# ------------------------------------------------------------------ settings


def test_settings_round_trip(tmp_path):
    settings = DatabaseSettings()
    assert settings.archive_path is None and not settings.is_configured()
    settings.archive_path = tmp_path
    settings.database_path = tmp_path / "db.pkl"
    again = DatabaseSettings()
    assert again.archive_path == tmp_path
    assert again.database_path == tmp_path / "db.pkl"
    assert again.is_configured()


def test_locations_dialog_validates(qtbot, tmp_path):
    settings = DatabaseSettings()
    dialog = LocationsDialog(settings)
    qtbot.addWidget(dialog)
    dialog.archive_edit.setText(str(tmp_path / "missing"))
    dialog._accept()
    assert "not found" in dialog.error_label.text()
    assert settings.archive_path is None
    dialog.archive_edit.setText(str(tmp_path))
    dialog.database_edit.setText(str(tmp_path / "x.pkl"))
    dialog._accept()
    assert settings.archive_path == tmp_path
    assert dialog.result() == LocationsDialog.Accepted


# -------------------------------------------------------------------- update


def test_update_dialog_runs_in_worker_thread(qtbot, archive, db_path):
    dialog = UpdateDialog(db_path, archive.root)
    qtbot.addWidget(dialog)
    with qtbot.waitSignal(dialog.databaseChanged, timeout=30000):
        dialog.start()
    assert db_path.exists()
    assert "22 frames" in dialog.current_label.text()
    assert dialog.close_btn.isEnabled()
    qtbot.waitUntil(lambda: not dialog.is_running())


def test_update_dialog_deletes_skipped_frames(qtbot, archive, db_path, fake_trash, monkeypatch):
    dialog = UpdateDialog(db_path, archive.root)
    qtbot.addWidget(dialog)
    with qtbot.waitSignal(dialog.databaseChanged, timeout=30000):
        dialog.start()
    qtbot.waitUntil(lambda: not dialog.is_running())
    assert "5 frames skipped" in dialog.current_label.text()
    assert not dialog.delete_skipped_btn.isHidden()
    skipped = list(dialog._skipped)

    monkeypatch.setattr(dialog, "_ask_delete_skipped", lambda: [])
    dialog.delete_skipped_btn.click()  # cancelled: nothing happens
    assert all(Path(p).exists() for p in skipped)

    keep, delete = skipped[0], skipped[1:]  # one frame unticked
    monkeypatch.setattr(dialog, "_ask_delete_skipped", lambda: delete)
    dialog.delete_skipped_btn.click()
    assert Path(keep).exists() and not any(Path(p).exists() for p in delete)
    assert sorted(f.name for f in fake_trash.iterdir()) == sorted(Path(p).name for p in delete)
    assert "4 skipped frames moved to the Trash" in dialog.current_label.text()
    # the unticked frame is still on offer
    assert dialog._skipped == [keep] and dialog.delete_skipped_btn.isEnabled()
    # frames in the database are untouched
    assert len(database.observations(database.load(db_path))) == 22


def test_delete_skipped_dialog_lists_headers_all_ticked(qtbot, archive, db_path):
    from astroreduce.database.delete_skipped_dialog import DeleteSkippedDialog

    skipped = database.update(db_path, archive.root)["skipped"]
    dialog = DeleteSkippedDialog(skipped)
    qtbot.addWidget(dialog)
    rows = {
        dialog.table.item(r, 0).text(): [dialog.table.item(r, c).text() for c in (1, 2, 3)]
        for r in range(dialog.table.rowCount())
    }
    assert rows["qhy_20261202220000.fits"] == ["TOI7525", "r", "30 s"]
    assert rows["qhy_20261202220300.fits"] == ["m15", "Slot5", "30 s"]
    assert dialog.selected_paths == skipped
    assert dialog.delete_btn.text() == "Delete 5 Frames" and dialog.delete_btn.isEnabled()

    dialog.set_checked(skipped[0], False)
    assert dialog.selected_paths == skipped[1:]
    assert dialog.count_label.text() == "4 of 5 ticked"

    dialog.untick_all_btn.click()
    assert dialog.selected_paths == [] and not dialog.delete_btn.isEnabled()
    dialog.tick_all_btn.click()
    assert dialog.selected_paths == skipped


def test_update_dialog_without_skipped_frames_offers_no_delete(qtbot, populated_db, archive):
    dialog = UpdateDialog(populated_db, archive.root)  # nothing new to ingest
    qtbot.addWidget(dialog)
    with qtbot.waitSignal(dialog.databaseChanged, timeout=30000):
        dialog.start()
    qtbot.waitUntil(lambda: not dialog.is_running())
    assert dialog.delete_skipped_btn.isHidden()


def test_update_dialog_abort(qtbot, archive, db_path):
    dialog = UpdateDialog(db_path, archive.root)
    qtbot.addWidget(dialog)
    dialog._worker.stop()  # abort before the first file
    with qtbot.waitSignal(dialog.databaseChanged, timeout=30000):
        dialog.start()
    assert "aborted" in dialog.current_label.text()
    dialog.stop_and_wait()


def test_update_dialog_reports_failure(qtbot, tmp_path, db_path):
    dialog = UpdateDialog(db_path, tmp_path / "missing")
    qtbot.addWidget(dialog)
    with qtbot.waitSignal(dialog.databaseChanged, timeout=30000):
        dialog.start()
    assert dialog.current_label.text().startswith("Failed")
    dialog.stop_and_wait()  # the thread may still be quitting: never delete a running QThread


# ------------------------------------------------------------------- inspect


def test_format_helpers():
    assert _format("exptime", np.nan) == "—"
    assert _format("type", "light") == "LIGHT"
    assert _format("ra", 12.345678) == "12.3457"
    assert _format("median", 0.0) == "—"


def test_inspect_window_filters(qtbot, populated_db):
    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    assert window.frames_model.rowCount() == 22
    assert window.tiles["frames"].value_label.text() == "22"
    assert window.tiles["targets"].value_label.text() == "2"
    assert window.tiles["nights"].value_label.text() == "2"

    window.type_combo.setCurrentText("light")
    assert window.frames_model.rowCount() == 9
    window.filter_combo.setCurrentText("r")
    assert window.frames_model.rowCount() == 3
    window._reset_filters()
    window.search_edit.setText("m15")
    assert window.frames_model.rowCount() == 4
    assert window.count_label.text() == "4 of 22 frames"

    summary = window.summary_model.frame()
    assert summary["frames"].tolist() == [4]
    assert summary["total_h"].iloc[0] == pytest.approx(4 * 120 / 3600)


def test_inspect_window_hides_footprint_corners(qtbot, populated_db):
    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    model = window.frames_model
    headers = [model.headerData(i, Qt.Horizontal, Qt.DisplayRole) for i in range(model.columnCount())]
    assert not any(str(h).lower().startswith(("ra1", "dec1", "ra4", "dec4")) for h in headers)
    assert not hasattr(window, "corners_check")


def test_inspect_window_sort_and_open(qtbot, populated_db):
    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    model = window.frames_model
    exp_col = [model.column_name(i) for i in range(model.columnCount())].index("exptime")
    model.sort(exp_col, Qt.DescendingOrder)
    assert model.frame()["exptime"].iloc[0] == 150
    index = model.index(0, 0)
    with qtbot.waitSignal(window.openImageRequested) as blocker:
        window._on_double_clicked(index)
    assert blocker.args[0].endswith(".fits")


def test_inspect_window_without_database(qtbot, tmp_path):
    window = InspectWindow(tmp_path / "none.pkl")
    qtbot.addWidget(window)
    assert window.frames_model.rowCount() == 0
    assert "Update" in window.count_label.text()


def test_dataframe_model_header_and_tooltip(qtbot, populated_db):
    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    model: DataFrameModel = window.frames_model
    assert model.headerData(0, Qt.Horizontal) == "Type"
    assert model.data(model.index(0, 0), Qt.ToolTipRole).endswith(".fits")


# ---------------------------------------------------------------------- plot


def test_reference_curves_stay_on_sky():
    for ra, dec in (_galactic_plane(), _ecliptic()):
        assert np.all((0 <= ra) & (ra <= 360))
        assert np.all(np.abs(dec) <= 90)
    _, dec = _ecliptic()
    assert dec.max() == pytest.approx(23.44, abs=0.01)


def test_target_map_leaves_out_far_off_frames(qtbot, populated_db):
    """A frame stored at RA/Dec 0 (no position in its header) must not show
    up in, or stretch, the target's exposure map."""
    df = database.load(populated_db)
    bad = df.index[df["object"] == "m33"][0]
    df.loc[bad, database.FOOTPRINT_COLUMNS] = [359.99996, 0.00004, 0.2, 359.8, 359.8, 0.2, -0.1, -0.1, 0.1, 0.1]
    database.save(df, populated_db)
    window = SkyPlotWindow(populated_db)
    qtbot.addWidget(window)
    window._draw_field("m33")
    ax = window.field_figure.axes[0]
    assert "4 FRAMES" in ax.texts[0].get_text()
    assert max(abs(v) for v in ax.get_ylim()) < 120  # arcmin: the m33 field, not 30 deg of sky


def test_sky_plot_fields_and_selection(qtbot, populated_db):
    window = SkyPlotWindow(populated_db)
    qtbot.addWidget(window)
    fields = window._fields.set_index("object")
    assert set(fields.index) == {"m33", "m15"}  # calibration frames excluded
    assert fields.at["m33", "frames"] == 5
    assert fields.at["m33", "exposure"] == 3 * 60 + 2 * 150
    assert fields.at["m15", "ra"] == pytest.approx(322.49, abs=1e-6)
    assert window.field_table.rowCount() == 2
    assert window._selected == window._fields["object"].iloc[0]  # deepest field selected first

    other = window._fields["object"].iloc[1]
    window.field_table.selectRow(1)
    assert window._selected == other
    assert window.field_figure.axes  # depth map drawn

    window.filter_combo.setCurrentText("g")
    assert list(window._fields["object"]) == ["m15"]


def test_sky_plot_without_database(qtbot, tmp_path):
    window = SkyPlotWindow(tmp_path / "none.pkl")
    qtbot.addWidget(window)
    assert window._fields.empty
    assert window._selected is None


# ------------------------------------------------------------ zoomable map


@pytest.fixture
def sky(qtbot, populated_db):
    window = SkyPlotWindow(populated_db)
    qtbot.addWidget(window)
    window.resize(1200, 700)
    window.show()
    qtbot.waitExposed(window)
    window.reset_view()
    return window


def _event(window, x, y, **kw):
    ax = window._sky_ax
    px, py = ax.transData.transform((x, y))
    return SimpleNamespace(inaxes=ax, xdata=x, ydata=y, x=px, y=py, button=kw.pop("button", 1), dblclick=False, **kw)


def test_full_view_shows_overview(sky):
    assert sky.view_width_deg() > 300
    assert all(a.get_visible() for a in sky._overview_artists)
    assert not any(a.get_visible() for a in sky._detail_artists)


def test_zoom_to_field_switches_to_detail(sky):
    sky.zoom_to_field("m15")
    assert sky.view_width_deg() == pytest.approx(FIELD_VIEW_DEG, rel=0.05)
    assert sky._selected == "m15"
    assert not any(a.get_visible() for a in sky._overview_artists)
    assert all(a.get_visible() for a in sky._detail_artists)
    cx = sum(sky._sky_ax.get_xlim()) / 2
    assert cx == pytest.approx(projection.project(322.49, 12.17)[0], abs=1e-3)
    sky.reset_view()
    assert sky._sky_ax.get_xlim() == pytest.approx(FULL_XLIM)


def test_view_keeps_equal_scale(sky):
    sky.zoom_to(30, 35, 20)
    ax = sky._sky_ax
    bbox = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert (x1 - x0) / bbox.width == pytest.approx((y1 - y0) / bbox.height, rel=1e-6)


def test_scroll_zooms_about_cursor(sky):
    x, y = projection.project(23.46, 30.66)
    width = sky.view_width_deg()
    for _ in range(6):
        sky._on_scroll(_event(sky, x, y, button="up"))
    assert sky.view_width_deg() == pytest.approx(width / 1.35**6, rel=1e-3)
    # the point under the cursor stays put
    px, _ = sky._sky_ax.transData.transform((x, y))
    assert px == pytest.approx(_event(sky, x, y).x, abs=1)
    for _ in range(30):  # never zooms out past the full sky
        sky._on_scroll(_event(sky, x, y, button="down"))
    assert sky._sky_ax.get_xlim() == pytest.approx(FULL_XLIM)


def test_scroll_zoom_is_clamped(sky):
    x, y = projection.project(23.46, 30.66)
    for _ in range(80):
        sky._on_scroll(_event(sky, x, y, button="up"))
    assert sky.view_width_deg() >= 0.2 - 1e-9


def test_drag_pans_without_selecting(sky):
    sky.zoom_to(30, 35, 20)
    xlim = sky._sky_ax.get_xlim()
    start = _event(sky, *projection.project(30, 35))
    sky._on_press(start)
    moved = SimpleNamespace(**{**vars(start), "x": start.x + 120, "y": start.y})
    sky._on_motion(moved)
    sky._on_release(moved)
    shift = sky._sky_ax.get_xlim()[0] - xlim[0]
    assert shift < 0  # dragged right -> view moves left
    assert sky._drag is None


def test_click_selects_field(sky):
    sky._select("m15")
    event = _event(sky, *projection.project(23.46, 30.66))
    sky._on_press(event)
    sky._on_release(event)
    assert sky._selected == "m33"


def test_double_click_zooms_to_field_or_resets(sky):
    event = _event(sky, *projection.project(23.46, 30.66))
    event.dblclick = True
    sky._on_press(event)
    assert sky.view_width_deg() < DETAIL_VIEW_DEG
    empty = _event(sky, *projection.project(23.46 + 0.5, 30.66 + 0.5))
    empty.dblclick = True
    sky._on_press(empty)
    assert sky._sky_ax.get_xlim() == pytest.approx(FULL_XLIM)


def test_cursor_readout(sky):
    sky._on_motion(_event(sky, *projection.project(15.0, -20.0)))
    assert sky.cursor_label.text().startswith("RA 01:00:00   DEC -20:00:00")
    sky._on_motion(_event(sky, projection.X_MAX, projection.Y_MAX))  # off the sky
    assert sky.cursor_label.text() == ""


def test_grid_adapts_to_zoom(sky):
    def labels():
        return {t.get_text() for t in sky._grid_artists if hasattr(t, "get_text")}

    assert "2h" in labels()
    sky.zoom_to(23.46, 30.66, 2)
    assert any("m" in text for text in labels())  # minutes of RA once zoomed in
    assert any("'" in text for text in labels())


def test_constellation_toggle(sky):
    assert sky._constellation_artists
    assert all(a.get_visible() for a in sky._constellation_artists)
    sky.constellations_check.setChecked(False)
    assert not any(a.get_visible() for a in sky._constellation_artists)
    sky.filter_combo.setCurrentText("g")  # redraw keeps the switch's state
    assert not any(a.get_visible() for a in sky._constellation_artists)
    sky.constellations_check.setChecked(True)
    assert all(a.get_visible() for a in sky._constellation_artists)


def test_filter_change_keeps_zoom(sky):
    sky.zoom_to_field("m33")
    xlim = sky._sky_ax.get_xlim()
    sky.filter_combo.setCurrentText("r")
    assert sky._sky_ax.get_xlim() == pytest.approx(xlim)


# ------------------------------------------------------------------- delete


def _select_object(window, obj):
    window.search_edit.setText(obj)
    window.frames_table.selectAll()
    return window.selected_filepaths()


def test_inspect_deletes_frames_from_database_only(qtbot, populated_db, fake_trash, monkeypatch):
    from pathlib import Path

    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    assert not window.delete_btn.isEnabled()
    paths = _select_object(window, "m15")
    assert len(paths) == 4 and window.delete_btn.isEnabled()
    asked = []
    monkeypatch.setattr(window, "_ask_delete", lambda p: (asked.append(p), (True, False))[1])
    with qtbot.waitSignal(window.databaseChanged):
        window.delete_btn.click()
    assert asked == [paths]
    assert "m15" not in set(database.load(populated_db)["object"])
    assert all(Path(p).exists() for p in paths)  # archive untouched
    assert not fake_trash.exists()
    assert "Deleted 4 frames" in window.count_label.text()


def test_inspect_deletes_frames_from_archive_into_trash(qtbot, populated_db, fake_trash, monkeypatch):
    from pathlib import Path

    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    paths = _select_object(window, "m15")
    monkeypatch.setattr(window, "_ask_delete", lambda p: (True, True))
    window._delete_selected()
    assert not any(Path(p).exists() for p in paths)
    assert sorted(f.name for f in fake_trash.iterdir()) == sorted(Path(p).name for p in paths)
    assert "moved 4 files to the Trash" in window.count_label.text()


def test_inspect_delete_cancelled_or_busy(qtbot, populated_db, monkeypatch):
    window = InspectWindow(populated_db)
    qtbot.addWidget(window)
    _select_object(window, "m15")
    monkeypatch.setattr(window, "_ask_delete", lambda p: (False, True))
    window._delete_selected()
    assert "m15" in set(database.load(populated_db)["object"])

    shown = []
    monkeypatch.setattr("astroreduce.database.inspect_window.QMessageBox.information", lambda *a: shown.append(a[2]))
    window.busy_reason = lambda: "updating"
    window._delete_selected()
    assert shown == ["updating"] and "m15" in set(database.load(populated_db)["object"])


def test_delete_dialog_archive_box_unticked_by_default(qtbot):
    from astroreduce.database.delete_dialog import DeleteFramesDialog

    dialog = DeleteFramesDialog(["/a/qhy_1.fits", "/a/qhy_2.fits"])
    qtbot.addWidget(dialog)
    assert not dialog.delete_from_archive
    assert dialog.delete_btn.text() == "Delete"
    dialog.archive_check.setChecked(True)
    assert dialog.delete_from_archive and "archive" in dialog.delete_btn.text()


def test_update_summary_is_shown_in_full(qtbot, tmp_path, db_path):
    dialog = UpdateDialog(db_path, tmp_path / "missing")
    qtbot.addWidget(dialog)
    dialog.show()
    summary = {"nights": 2, "added": 215, "backfilled": 12, "medians": 222, "blank": 3, "stopped": False}
    dialog._on_finished(summary)
    text = dialog.current_label.text()
    for part in ("215 frames from 2 new nights", "12 footprints added", "222 medians measured",
                 "3 all-zero frames deleted from the archive"):
        assert part in text
    assert text.count("\n") == 4 and dialog.current_label.wordWrap()
    qtbot.wait(10)
    label = dialog.current_label
    assert label.height() >= label.heightForWidth(label.width())  # nothing cut off
