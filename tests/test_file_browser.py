"""File browser right-click actions: delete (Trash), rename, copy/paste,
inspect header - and the database following deleted/renamed archive frames."""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from astroreduce import archive as database
from astroreduce.widgets.file_browser import FileBrowserWidget
from astroreduce.widgets.header_dialog import HeaderDialog, header_lines

from conftest import write_frame


@pytest.fixture
def browser(qtbot, tmp_path):
    folder = tmp_path / "data"
    write_frame(folder / "a.fits", obj="M15")
    write_frame(folder / "b.fits")
    (folder / "sub").mkdir()
    widget = FileBrowserWidget(folder)
    qtbot.addWidget(widget)
    return widget


def _names(widget):
    return [widget.list_widget.item(i).text() for i in range(widget.list_widget.count())]


def test_delete_moves_to_trash(browser, fake_trash, qtbot):
    messages = []
    browser.message.connect(messages.append)
    with qtbot.waitSignal(browser.filesDeleted) as signal:
        moved = browser.delete([browser.current_dir / "a.fits", browser.current_dir / "sub"])
    assert messages == ["Moved 2 items to the Trash"]
    assert len(moved) == 2 and signal.args[0] == [str(p) for p in moved]
    assert sorted(p.name for p in fake_trash.iterdir()) == ["a.fits", "sub"]
    assert _names(browser) == [".", "..", "b.fits"]


def test_delete_asks_first(browser, monkeypatch):
    monkeypatch.setattr(browser, "_ask_delete", lambda paths, originals: (False, False))
    browser._delete_interactive([browser.current_dir / "a.fits"])
    assert (browser.current_dir / "a.fits").exists()


def test_delete_dialog_archive_box(qtbot, tmp_path):
    from astroreduce.widgets.delete_dialog import DeleteDialog

    dialog = DeleteDialog([tmp_path / "x.fits"], "Move x.fits to the Trash?", archive_files=2)
    qtbot.addWidget(dialog)
    assert not dialog.archive_check.isChecked() and not dialog.delete_from_archive  # unticked by default
    assert "2 original frames" in dialog.archive_check.text()
    dialog.archive_check.setChecked(True)
    assert dialog.delete_from_archive and "archive" in dialog.delete_btn.text()
    none = DeleteDialog([tmp_path / "y.fits"], "?", archive_files=0)
    qtbot.addWidget(none)
    none.archive_check.setChecked(True)
    assert not none.archive_check.isEnabled() and not none.delete_from_archive


def _staged(tmp_path):
    """An archive night and two pipeline copies of its frames."""
    from astropype.utilities import stage_files

    night = tmp_path / "archive" / "20261203"
    originals = [write_frame(night / f"qhy_2026120321000{i}.fits", obj="M15") for i in range(2)]
    staged = stage_files(originals, tmp_path / "work" / "tmp")
    return originals, staged


def test_staged_files_name_their_original(tmp_path):
    from astropy.io import fits

    from astroreduce import files

    originals, staged = _staged(tmp_path)
    for original, copy in zip(originals, staged):
        header = fits.getheader(copy)
        assert header["ORIGFILE"] == original.name and header["ORIGPATH"] == str(original)
    assert files.archive_originals([staged[0]]) == [originals[0]]
    assert files.archive_originals([tmp_path / "work"]) == originals  # folders are searched
    assert files.archive_originals(originals) == []  # archive frames have no original


@pytest.mark.parametrize("from_archive", [False, True])
def test_browser_delete_from_archive(qtbot, tmp_path, monkeypatch, fake_trash, from_archive):
    originals, staged = _staged(tmp_path)
    widget = FileBrowserWidget(staged[0].parent)
    qtbot.addWidget(widget)
    asked = []
    monkeypatch.setattr(widget, "_ask_delete", lambda paths, found: (asked.append(found), (True, from_archive))[1])
    messages = []
    widget.message.connect(messages.append)
    with qtbot.waitSignal(widget.filesDeleted) as signal:
        widget._delete_interactive([staged[0]])
    assert messages == [f"Moved 2 items to the Trash (1 from the archive)" if from_archive
                        else f"Moved {staged[0].name} to the Trash"]
    assert asked == [[originals[0]]] and not staged[0].exists()
    assert originals[0].exists() != from_archive and originals[1].exists()
    assert (str(originals[0]) in signal.args[0]) == from_archive


def test_rename(browser, qtbot, monkeypatch):
    with qtbot.waitSignal(browser.fileRenamed) as signal:
        target = browser.rename(browser.current_dir / "a.fits", "m15_best.fits")
    assert target.exists() and "m15_best.fits" in _names(browser)
    assert signal.args == [str(browser.current_dir / "a.fits"), str(target)]
    warnings = []
    monkeypatch.setattr("astroreduce.widgets.file_browser.QMessageBox.warning", lambda *a: warnings.append(a[2]))
    assert browser.rename(target, "b.fits") is None  # taken
    assert browser.rename(target, "x/y.fits") is None  # invalid
    assert len(warnings) == 2 and target.exists()


def test_copy_and_paste(browser, qapp):
    source = browser.current_dir / "a.fits"
    browser.copy([source])
    assert browser.clipboard_paths() == [source]
    browser.set_directory(browser.current_dir / "sub")
    (copied,) = browser.paste()
    assert copied == browser.current_dir / "a.fits" and copied.read_bytes() == source.read_bytes()
    (again,) = browser.paste()
    assert again.name == "a copy.fits"  # Finder-style name when it exists


def test_inspect_header(browser, qtbot):
    lines = header_lines(browser.current_dir / "a.fits")
    assert any(line.startswith("OBJECT  = 'M15") for line in lines)
    dialog = browser.inspect_header(browser.current_dir / "a.fits")
    assert isinstance(dialog, HeaderDialog) and "OBJECT" in dialog.text.toPlainText()
    dialog.filter_edit.setText("exptime")
    assert dialog.text.toPlainText().startswith("EXPTIME")
    assert "1 of" in dialog.status_label.text()
    dialog.close()
    broken = browser.current_dir / "broken.fits"
    broken.write_text("nope")
    dialog = HeaderDialog(broken)
    qtbot.addWidget(dialog)
    assert "cannot read" in dialog.status_label.text()


def test_database_follows_browser(qtbot, populated_db, archive, tmp_path, qapp, fake_trash):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.db_settings.database_path = populated_db
    night = archive.root / "20261203"  # the four M15 frames
    df = database.observations(database.load(populated_db))
    one = Path(df.loc[df["object"] == "m33", "filepath"].iloc[0])

    win.file_browser.set_directory(one.parent)
    renamed = win.file_browser.rename(one, "renamed.fits")
    df = database.load(populated_db)
    assert str(renamed) in set(df["filepath"]) and "renamed.fits" in set(df["filename"])

    win.file_browser.set_directory(archive.root)
    win.file_browser.delete([night])
    assert "m15" not in set(database.load(populated_db)["object"])
    assert (fake_trash / "20261203").is_dir()


def test_browser_lists_and_shows_astrometry_files(qtbot, tmp_path, monkeypatch):
    import numpy as np
    from astropy.io import fits

    folder = tmp_path / "astrometry"
    folder.mkdir()
    (folder / "f_001.head").write_text("CRVAL1  =   322.49 / World coordinate on this axis\nEND\n")
    (folder / "quality.txt").write_text("FILE  SEEING\nf_001.fits  2.02\n")
    (folder / ".started").write_text("")
    table = fits.BinTableHDU.from_columns([fits.Column("X_WORLD", "1D", array=np.zeros(2))], name="LDAC_OBJECTS")
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(name="LDAC_IMHEAD"), table]).writeto(folder / "f_001.ldac")
    widget = FileBrowserWidget(folder)
    qtbot.addWidget(widget)
    assert _names(widget) == [".", "..", "f_001.head", "f_001.ldac", "quality.txt"]  # hidden files left out

    opened = []
    widget.fileActivated.connect(opened.append)
    for i in range(widget.list_widget.count()):
        widget._on_item_clicked(widget.list_widget.item(i)) if widget.list_widget.item(i).text() not in (".", "..") else None
    assert opened == []  # no images here: nothing goes to the viewer
    texts = [d for d in widget._header_dialogs if d.isVisible()]
    assert sorted(d.path.name for d in texts) == ["f_001.head", "quality.txt"]
    head = next(d for d in texts if d.path.name == "f_001.head")
    assert "CRVAL1" in head.text.toPlainText() and head.status_label.text() == "2 lines"
    head.filter_edit.setText("crval")
    assert head.status_label.text() == "1 of 2 lines"
    catalog = widget.inspect_header(folder / "f_001.ldac")
    assert "TTYPE1  = 'X_WORLD " in catalog.text.toPlainText()  # the objects table's header
    for dialog in widget._header_dialogs:
        dialog.close()


def test_browser_and_viewer_messages_go_to_the_status_bar(qtbot, tmp_path, qapp, fake_trash):
    """Loading an image and deleting files: shown in the status bar, not in
    the log console."""
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    from astroreduce import main_window

    folder = tmp_path / "data"
    write_frame(folder / "a.fits", obj="M15")
    write_frame(folder / "b.fits")
    win = main_window.MainWindow()
    qtbot.addWidget(win)
    win.file_browser.set_directory(folder)
    console_before = win.console_widget.toPlainText()
    win._load_image(str(folder / "a.fits"))
    assert win.statusBar().currentMessage().startswith("Loaded a.fits")
    win.file_browser.delete([folder / "b.fits"])
    assert win.statusBar().currentMessage() == "Moved b.fits to the Trash"
    win._load_image(str(folder / "missing.fits"))
    assert win.statusBar().currentMessage().startswith("Could not load missing.fits")
    win.file_browser.rename(folder / "a.fits", "c.fits")
    assert win.statusBar().currentMessage() == "Renamed a.fits -> c.fits"
    console = win.console_widget.toPlainText()[len(console_before):]
    assert "a.fits" not in console and "b.fits" not in console and "missing" not in console


def test_png_opens_in_a_preview_window(qtbot, tmp_path):
    from PySide6.QtGui import QColor, QImage

    folder = tmp_path / "astrometry"
    folder.mkdir()
    image = QImage(400, 200, QImage.Format_RGB32)
    image.fill(QColor("orange"))
    assert image.save(str(folder / "distort_1.png"))
    (folder / "broken.png").write_bytes(b"not a png")
    widget = FileBrowserWidget(folder)
    qtbot.addWidget(widget)
    opened = []
    widget.fileActivated.connect(opened.append)
    items = {widget.list_widget.item(i).text(): widget.list_widget.item(i) for i in range(widget.list_widget.count())}
    widget._on_item_clicked(items["distort_1.png"])
    assert opened == []  # not the FITS viewer
    (dialog,) = widget._image_dialogs
    qtbot.waitExposed(dialog)
    assert dialog.isVisible() and dialog.windowTitle() == "Image · distort_1.png"
    assert dialog.status_label.text() == "400 x 200 px"
    shown = dialog.image_label.pixmap()
    assert not shown.isNull() and abs(shown.width() / shown.height() - 2.0) < 0.05  # scaled, aspect kept
    dialog.resize(300, 400)
    qtbot.waitUntil(lambda: dialog.image_label.pixmap().width() <= dialog.image_label.width())
    assert abs(dialog.image_label.pixmap().width() / dialog.image_label.pixmap().height() - 2.0) < 0.05

    widget._on_item_clicked(items["broken.png"])
    broken = widget._image_dialogs[-1]
    assert broken.status_label.text() == "cannot read the image" and len(widget._image_dialogs) == 2
    for d in widget._image_dialogs:
        d.close()
