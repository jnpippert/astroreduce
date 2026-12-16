"""Single-level directory browser: shows only the current directory's entries
(not a recursive/expandable tree), with '.' and '..' at the top for navigation.
All files except hidden ones are listed; clicking a FITS image opens it in
the viewer, clicking a text file (.head, .txt, .log, .yaml, ...) shows it,
clicking an image file (.png, .jpg, ...; e.g. SCAMP's check plots) opens it in
a preview window, clicking '.' re-reads the directory. Right-click: Inspect header, Copy, Paste,
Rename, Delete (to the Trash); several entries can be selected (cmd/shift).
Copy also puts the files on the system clipboard, so they paste in the Finder. The Work and Master buttons ask the
window to show the run's work directory or the master-file directory (it
knows where those are, the browser does not)."""

from pathlib import Path

from PySide6.QtCore import QMimeData, Qt, QUrl, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .. import files
from .delete_dialog import DeleteDialog
from .header_dialog import FITS_SUFFIXES, TEXT_SUFFIXES, CATALOG_SUFFIXES, HeaderDialog
from .image_dialog import IMAGE_SUFFIXES, ImageDialog



class FileBrowserWidget(QFrame):
    fileActivated = Signal(str)  # emitted with the full path when a FITS image is clicked
    workRequested = Signal()  # the Work button was clicked
    masterRequested = Signal()  # the Master button was clicked
    filesDeleted = Signal(list)  # paths moved to the Trash
    fileRenamed = Signal(str, str)  # old path, new path
    # what copy/paste/rename/delete did, for the status bar (not the log console)
    message = Signal(str)

    def __init__(self, start_dir=None, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        # Defaults to the directory astroreduce was launched from (the process's
        # cwd at startup), not the home directory.
        self.current_dir = Path(start_dir or Path.cwd()).resolve()

        self.path_label = QLabel(str(self.current_dir))
        self.path_label.setObjectName("panelTitle")
        self.path_label.setWordWrap(True)

        self.work_btn = QPushButton("Work")
        self.work_btn.setToolTip("Go to the work directory of the current pipeline run")
        self.work_btn.setStyleSheet("padding: 3px 8px;")
        self.work_btn.clicked.connect(self.workRequested)

        self.master_btn = QPushButton("Master")
        self.master_btn.setToolTip("Go to the master-file directory of the pipeline location")
        self.master_btn.setStyleSheet("padding: 3px 8px;")
        self.master_btn.clicked.connect(self.masterRequested)

        header = QHBoxLayout()
        header.setSpacing(6)
        header.addWidget(self.path_label, 1)
        header.addWidget(self.work_btn)
        header.addWidget(self.master_btn)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._context_menu)
        self._header_dialogs = []
        self._image_dialogs = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        layout.addLayout(header)
        layout.addWidget(self.list_widget)

        self._refresh()

    def set_directory(self, path):
        path = Path(path).resolve()
        if not path.is_dir():
            return
        self.current_dir = path
        self._refresh()

    def refresh(self):
        """Re-read the current directory (it may have changed on disk)."""
        if not self.current_dir.is_dir():
            # e.g. tmp/ removed at the end of a run: go up to what still exists
            while not self.current_dir.is_dir() and self.current_dir != self.current_dir.parent:
                self.current_dir = self.current_dir.parent
        self._refresh()

    def _refresh(self):
        self.list_widget.clear()
        self.path_label.setText(str(self.current_dir))

        self.list_widget.addItem(".")
        self.list_widget.addItem("..")

        try:
            entries = sorted(
                self.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
            )
        except (PermissionError, FileNotFoundError, OSError) as exc:
            self.message.emit(f"Cannot list {self.current_dir}: {exc}")
            return

        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                self.list_widget.addItem(QListWidgetItem(entry.name + "/"))
            else:
                self.list_widget.addItem(QListWidgetItem(entry.name))

    def _on_item_clicked(self, item: QListWidgetItem):
        text = item.text()
        if text == ".":
            self.refresh()
            return
        if text == "..":
            self.set_directory(self.current_dir.parent)
            return
        if text.endswith("/"):
            self.set_directory(self.current_dir / text[:-1])
            return
        path = self.current_dir / text
        suffix = path.suffix.lower()
        if suffix in FITS_SUFFIXES and suffix not in CATALOG_SUFFIXES:
            self.fileActivated.emit(str(path))
        elif suffix in TEXT_SUFFIXES:
            self.show_text(path)
        elif suffix in IMAGE_SUFFIXES:
            self.show_image(path)

    # ----------------------------------------------------------- context menu

    def _path_of(self, item: QListWidgetItem) -> Path | None:
        text = item.text()
        if text in (".", ".."):
            return None
        return self.current_dir / (text[:-1] if text.endswith("/") else text)

    def selected_paths(self) -> list[Path]:
        paths = [self._path_of(item) for item in self.list_widget.selectedItems()]
        return [p for p in paths if p is not None]

    def _context_menu(self, pos):
        item = self.list_widget.itemAt(pos)
        if item is not None and not item.isSelected():
            self.list_widget.clearSelection()
            item.setSelected(True)
        paths = self.selected_paths() if item is not None else []
        menu = QMenu(self)
        header_action = menu.addAction("Inspect header")
        header_action.setEnabled(len(paths) == 1 and paths[0].suffix.lower() in FITS_SUFFIXES)
        menu.addSeparator()
        copy_action = menu.addAction("Copy")
        copy_action.setEnabled(bool(paths))
        paste_action = menu.addAction("Paste")
        paste_action.setEnabled(bool(self.clipboard_paths()))
        rename_action = menu.addAction("Rename…")
        rename_action.setEnabled(len(paths) == 1)
        menu.addSeparator()
        delete_action = menu.addAction("Delete…")
        delete_action.setEnabled(bool(paths))
        chosen = menu.exec(self.list_widget.viewport().mapToGlobal(pos))
        if chosen is header_action:
            self.inspect_header(paths[0])
        elif chosen is copy_action:
            self.copy(paths)
        elif chosen is paste_action:
            self.paste()
        elif chosen is rename_action:
            self._rename_interactive(paths[0])
        elif chosen is delete_action:
            self._delete_interactive(paths)

    def show_text(self, path: Path) -> HeaderDialog:
        return self.inspect_header(path, text=True)

    def show_image(self, path: Path) -> ImageDialog:
        """An image file (PNG, ...) in a preview window of its own."""
        dialog = ImageDialog(path, self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        self._image_dialogs = [d for d in self._image_dialogs if d.isVisible()] + [dialog]
        return dialog

    def inspect_header(self, path: Path, text: bool = False) -> HeaderDialog:
        dialog = HeaderDialog(path, self, text=text)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.show()
        self._header_dialogs = [d for d in self._header_dialogs if d.isVisible()] + [dialog]
        return dialog

    def copy(self, paths: list):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        mime.setText("\n".join(str(p) for p in paths))
        QApplication.clipboard().setMimeData(mime)

    def clipboard_paths(self) -> list[Path]:
        mime = QApplication.clipboard().mimeData()
        if mime is None or not mime.hasUrls():
            return []
        return [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile() and Path(u.toLocalFile()).exists()]

    def paste(self) -> list[Path]:
        """Copy the clipboard's files into the current directory."""
        copied, failed = [], []
        for source in self.clipboard_paths():
            try:
                copied.append(files.copy_into(source, self.current_dir))
            except OSError as exc:
                failed.append(f"cannot copy {source.name}: {exc}")
        if copied or failed:
            self.message.emit("; ".join([f"Copied {len(copied)} item(s) into {self.current_dir.name}/"] * bool(copied)
                                        + failed))
        self.refresh()
        return copied

    def _ask_new_name(self, path: Path) -> str | None:
        name, ok = QInputDialog.getText(self, "Rename", f"New name for {path.name}:", text=path.name)
        return name if ok else None

    def _rename_interactive(self, path: Path):
        name = self._ask_new_name(path)
        if name is None or name.strip() == path.name:
            return
        self.rename(path, name)

    def rename(self, path: Path, name: str) -> Path | None:
        try:
            target = files.rename(path, name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Rename", str(exc))
            return None
        self.message.emit(f"Renamed {path.name} -> {target.name}")
        self.refresh()
        self.fileRenamed.emit(str(path), str(target))
        return target

    def _ask_delete(self, paths: list, originals: list) -> tuple[bool, bool]:
        """Confirmation window; returns (delete?, also from the archive?)."""
        what = paths[0].name if len(paths) == 1 else f"{len(paths)} items"
        dialog = DeleteDialog(
            paths,
            question=f"Move {what} to the Trash?",
            hint="Pipeline files name their archive original in the header (ORIGPATH).",
            archive_files=len(originals),
            parent=self,
        )
        ok = dialog.exec() == DeleteDialog.Accepted
        return ok, ok and dialog.delete_from_archive

    def _delete_interactive(self, paths: list):
        if not paths:
            return
        originals = files.archive_originals(paths)
        ok, from_archive = self._ask_delete(paths, originals)
        if ok:
            self.delete(paths, originals if from_archive else ())

    def delete(self, paths: list, originals=()) -> list[Path]:
        """Move `paths` (and their archive `originals`) to the Trash; returns
        the ones that were moved. filesDeleted lets the database follow."""
        moved, failed = [], []
        for path in [*paths, *originals]:
            try:
                files.move_to_trash(path)
                moved.append(path)
            except OSError as exc:
                failed.append(f"cannot delete {Path(path).name}: {exc}")
        if moved:
            what = Path(moved[0]).name if len(moved) == 1 else f"{len(moved)} items"
            from_archive = sum(1 for p in moved if p in set(originals))
            note = f" ({from_archive} from the archive)" if from_archive else ""
            self.message.emit("; ".join([f"Moved {what} to the Trash{note}", *failed]))
            self.filesDeleted.emit([str(p) for p in moved])
        elif failed:
            self.message.emit("; ".join(failed))
        self.refresh()
        return moved
