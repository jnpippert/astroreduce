"""Database > Update: run astroreduce.archive.update in a worker thread with
a progress read-out, so the GUI stays responsive on large archives."""

import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from astroreduce import archive as database
from astroreduce import files
from astroreduce.database.delete_skipped_dialog import DeleteSkippedDialog
from astropype.logger import logger


class _UpdateWorker(QObject):
    progressed = Signal(int, int, str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, database_path: Path, archive_path: Path):
        super().__init__()
        self._database_path = database_path
        self._archive_path = archive_path
        self._stop = False
        self._last_emit = 0.0

    def stop(self):
        self._stop = True

    def _progress(self, done: int, total: int, message: str):
        # throttle: the GUI only needs ~20 refreshes a second
        now = time.monotonic()
        if now - self._last_emit > 0.05 or done >= total:
            self._last_emit = now
            self.progressed.emit(done, total, message)

    def run(self):
        try:
            summary = database.update(
                self._database_path,
                self._archive_path,
                progress=self._progress,
                should_stop=lambda: self._stop,
            )
        except Exception as exc:
            logger.exception("database: update failed")
            self.failed.emit(str(exc))
            return
        self.finished.emit(summary)


class UpdateDialog(QDialog):
    """Non-modal progress window; emits databaseChanged when it is done."""

    databaseChanged = Signal()

    def __init__(self, database_path: Path, archive_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Database Update")
        self.setMinimumWidth(560)

        heading = QLabel("DATABASE UPDATE")
        heading.setObjectName("heading")
        paths = QLabel(f"{archive_path}  →  {database_path}")
        paths.setObjectName("panelTitle")
        paths.setWordWrap(True)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # busy until the first progress report
        self.progress.setFormat("%v / %m")
        self.current_label = QLabel("Scanning archive…")
        self.current_label.setObjectName("fieldValue")
        # long summaries wrap (one result per line) instead of being cut off
        self.current_label.setWordWrap(True)
        self.current_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.stop_btn = QPushButton("Abort")
        self.stop_btn.clicked.connect(self._on_stop)
        # offered once the update is done, only if it skipped any frames
        self.delete_skipped_btn = QPushButton("Delete Skipped Frames…")
        self.delete_skipped_btn.setVisible(False)
        self.delete_skipped_btn.clicked.connect(self._on_delete_skipped)
        self._skipped: list[str] = []
        self.close_btn = QPushButton("Close")
        self.close_btn.setEnabled(False)
        self.close_btn.clicked.connect(self.accept)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.delete_skipped_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.close_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(paths)
        layout.addWidget(self.progress)
        layout.addWidget(self.current_label)
        layout.addLayout(buttons)

        self._thread = QThread(self)
        self._worker = _UpdateWorker(database_path, archive_path)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progressed.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)

    def start(self):
        logger.info("database: update started")
        self._thread.start()
        self.show()

    def is_running(self) -> bool:
        return self._thread.isRunning()

    def stop_and_wait(self):
        """Abort a running update and block until the worker has saved and exited."""
        if self._thread.isRunning():
            self._worker.stop()
            self._thread.wait()

    def _on_progress(self, done: int, total: int, message: str):
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.current_label.setText(message)

    def _on_stop(self):
        self._worker.stop()
        self.stop_btn.setEnabled(False)
        self.current_label.setText("Aborting after the current file…")

    def _done(self, text: str):
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.current_label.setText(text)
        self.stop_btn.setEnabled(False)
        self.close_btn.setEnabled(True)
        self.adjustSize()  # grow to the summary's height
        self.databaseChanged.emit()

    def _on_finished(self, summary: dict):
        parts = [f"{summary['added']} frames from {summary['nights']} new nights"]
        if summary["backfilled"]:
            parts.append(f"{summary['backfilled']} footprints added")
        if summary.get("medians"):
            parts.append(f"{summary['medians']} medians measured")
        if summary.get("blank"):
            parts.append(f"{summary['blank']} all-zero frames deleted from the archive")
        self._skipped = list(summary.get("skipped", []))
        if self._skipped:
            parts.append(f"{len(self._skipped)} frames skipped (not in the database)")
        if summary["stopped"]:
            parts.append("aborted")
        self._done("Complete:\n" + "\n".join(f"·  {part}" for part in parts))
        self.delete_skipped_btn.setVisible(bool(self._skipped))

    def _ask_delete_skipped(self) -> list[str]:
        """The frames ticked in the confirmation table; [] if cancelled."""
        dialog = DeleteSkippedDialog(self._skipped, self)
        if dialog.exec() != QDialog.Accepted:
            return []
        return dialog.selected_paths

    def _on_delete_skipped(self):
        if not self._skipped:
            return
        chosen = self._ask_delete_skipped()
        if not chosen:
            return
        moved, errors = [], []
        for path in chosen:
            try:
                files.move_to_trash(path)
                moved.append(path)
            except OSError as exc:
                errors.append(f"{Path(path).name}: {exc}")
        logger.info(f"database: moved {len(moved)} skipped frames from the archive to the Trash")
        for error in errors:
            logger.warning(f"database: could not delete skipped frame {error}")
        # unticked (and failed) frames stay on offer
        self._skipped = [p for p in self._skipped if p not in set(moved)]
        self.delete_skipped_btn.setEnabled(bool(self._skipped))
        text = self.current_label.text() + f"\n·  {len(moved)} skipped frames moved to the Trash"
        if errors:
            text += f" ({len(errors)} could not be moved, see the console)"
        self.current_label.setText(text)
        self.adjustSize()

    def _on_failed(self, message: str):
        self._done(f"Failed: {message}")

    def closeEvent(self, event):
        if self._thread.isRunning():
            # keep running in the background; just hide the window
            self.hide()
            event.ignore()
            return
        super().closeEvent(event)
