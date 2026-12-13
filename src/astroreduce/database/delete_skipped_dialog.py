"""Database ▸ Update ▸ Delete Skipped Frames: list the frames the update did
not ingest with their OBJECT / FILTER / EXPTIME, every one ticked, so each
can be checked (and unticked) before the ticked ones go to the Trash."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..theme import AMBER, BG_DEEP, BORDER_LIGHT, GO, PEACH

COLUMNS = ["File", "Object", "Filter", "Exptime"]


def header_summary(path) -> tuple[str, str, str]:
    """(object, filter, exptime) as shown in the table; "—" where unknown."""
    try:
        header = fits.getheader(path)
    except Exception:
        return "—", "—", "—"
    obj = str(header.get("OBJECT", "")).strip() or "—"
    fil = str(header.get("FILTER", "")).strip() or "—"
    try:
        exp = f"{float(header['EXPTIME']):g} s"
    except (KeyError, TypeError, ValueError):
        exp = "—"
    return obj, fil, exp


class DeleteSkippedDialog(QDialog):
    def __init__(self, paths: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Delete Skipped Frames")
        self.setMinimumSize(640, 420)
        self.paths = [str(p) for p in paths]

        heading = QLabel("DELETE SKIPPED FRAMES")
        heading.setObjectName("heading")
        text = QLabel(
            "These frames were not added to the database (excluded object or filter, "
            "non-pipeline calibration name, unreadable or incomplete header). "
            "Untick any you want to keep."
        )
        text.setWordWrap(True)

        self.table = QTableWidget(len(self.paths), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        # same tick boxes as the app's QCheckBox, so unticked rows stand out
        self.table.setStyleSheet(
            f"QTableWidget::indicator {{ width: 11px; height: 11px;"
            f" border: 1px solid {BORDER_LIGHT}; background: {BG_DEEP}; }}"
            f"QTableWidget::indicator:hover {{ border: 1px solid {AMBER}; }}"
            f"QTableWidget::indicator:checked {{ background: {GO}; border: 1px solid {GO}; }}"
        )
        for row, path in enumerate(self.paths):
            name = QTableWidgetItem(Path(path).name)
            name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
            name.setCheckState(Qt.Checked)
            name.setToolTip(path)
            self.table.setItem(row, 0, name)
            for column, value in enumerate(header_summary(path), start=1):
                item = QTableWidgetItem(value)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(row, column, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for column in range(1, len(COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._update_count)

        self.tick_all_btn = QPushButton("Tick All")
        self.tick_all_btn.clicked.connect(lambda: self._set_all(Qt.Checked))
        self.untick_all_btn = QPushButton("Untick All")
        self.untick_all_btn.clicked.connect(lambda: self._set_all(Qt.Unchecked))
        self.count_label = QLabel()
        self.count_label.setObjectName("panelTitle")
        ticks = QHBoxLayout()
        ticks.addWidget(self.tick_all_btn)
        ticks.addWidget(self.untick_all_btn)
        ticks.addStretch(1)
        ticks.addWidget(self.count_label)

        hint = QLabel("Ticked frames are moved from the archive to the Trash.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {PEACH};")

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.delete_btn = buttons.addButton("Delete", QDialogButtonBox.AcceptRole)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(text)
        layout.addWidget(self.table, 1)
        layout.addLayout(ticks)
        layout.addWidget(hint)
        layout.addWidget(buttons)
        self._update_count()

    def _set_all(self, state):
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            self.table.item(row, 0).setCheckState(state)
        self.table.blockSignals(False)
        self._update_count()

    def _update_count(self, *_):
        n = len(self.selected_paths)
        self.count_label.setText(f"{n} of {len(self.paths)} ticked")
        self.delete_btn.setText(f"Delete {n} Frame{'s' if n != 1 else ''}")
        self.delete_btn.setEnabled(n > 0)

    def set_checked(self, path, checked: bool):
        row = self.paths.index(str(path))
        self.table.item(row, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)

    @property
    def selected_paths(self) -> list[str]:
        return [
            path for row, path in enumerate(self.paths)
            if self.table.item(row, 0).checkState() == Qt.Checked
        ]
