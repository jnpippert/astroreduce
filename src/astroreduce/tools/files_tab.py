"""Select Files tab: which frames the resampling gets. By default those of the
current run (the nights picked in Selection, reduced by the steps above).
With Use Archived, the reduced frames of earlier runs in the pipeline
location (astroreduce.archived): the run then starts at the resampling, and
the steps before it are switched off (the main window does that on
archivedToggled)."""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QCheckBox, QLabel, QListWidget, QListWidgetItem, QPushButton

from .. import archived as archive
from ..theme import TEXT_DIM
from .base import CollapsibleSection

CURRENT_TEXT = "The current run: the nights picked in Selection, reduced by the steps above."
ARCHIVED_TEXT = ("Archived runs in the pipeline location: their reduced frames (WCS solved, weight maps) "
                 "are resampled directly - every step before the resampling is skipped.")


class FilesTab(CollapsibleSection):
    archivedToggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__("Select Files", parent=parent, expanded=False, pipeline_enabled=True)
        self.enabled_check.hide()  # not a step: always where the frames come from
        self._location: Path | None = None

        self.note = QLabel(CURRENT_TEXT)
        self.note.setStyleSheet(f"color: {TEXT_DIM};")
        self.note.setWordWrap(True)
        self.body_layout.addWidget(self.note)

        self.archived_check = QCheckBox("Use Archived")
        self.archived_check.setToolTip("Resample the reduced frames of earlier runs in the pipeline location")
        self.archived_check.toggled.connect(self._on_archived_toggled)
        self.body_layout.addWidget(self.archived_check)

        self.runs_list = QListWidget()
        self.runs_list.setToolTip("Tick the runs whose reduced frames to resample (and stack)")
        self.runs_list.setMinimumHeight(120)
        # a click anywhere on a row ticks it (no selection: it would mean nothing here)
        self.runs_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.runs_list.itemClicked.connect(self._toggle)
        self.runs_list.itemChanged.connect(lambda _item: self._update_note())
        self.body_layout.addWidget(self.runs_list)

        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("List the runs of the pipeline location again")
        self.refresh_btn.clicked.connect(self.refresh)
        self.body_layout.addWidget(self.refresh_btn)
        self._on_archived_toggled(False)

    # ---------------------------------------------------------------- state

    def set_location(self, location):
        """The pipeline location, whose runs are listed."""
        self._location = Path(location) if location else None
        self.refresh()

    def refresh(self):
        """List the archived runs of the pipeline location, keeping the ticks."""
        ticked = set(self.archived_runs())
        self.runs_list.blockSignals(True)
        self.runs_list.clear()
        for run in archive.find_runs(self._location):
            item = QListWidgetItem(run.label())
            item.setData(Qt.UserRole, str(run.path))
            item.setToolTip(str(run.path))
            # ticked by _toggle on any click (user-checkable as well, the box itself would toggle twice)
            item.setFlags((item.flags() | Qt.ItemIsEnabled) & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsSelectable)
            item.setCheckState(Qt.Checked if run.path in ticked else Qt.Unchecked)
            self.runs_list.addItem(item)
        self.runs_list.blockSignals(False)
        self._update_note()

    def use_archived(self) -> bool:
        return self.archived_check.isChecked()

    def archived_runs(self) -> list[Path]:
        """The ticked runs (directories)."""
        items = (self.runs_list.item(i) for i in range(self.runs_list.count()))
        return [Path(item.data(Qt.UserRole)) for item in items if item.checkState() == Qt.Checked]

    def settings(self) -> dict:
        if not self.use_archived():
            return {"source": "current"}
        return {"source": "archived", "runs": [str(p) for p in self.archived_runs()]}

    # ------------------------------------------------------------- handlers

    def _toggle(self, item: QListWidgetItem):
        item.setCheckState(Qt.Unchecked if item.checkState() == Qt.Checked else Qt.Checked)

    def _on_archived_toggled(self, on: bool):
        self.runs_list.setEnabled(on)
        self.refresh_btn.setEnabled(on)
        if on:
            self.refresh()
        self._update_note()
        self.archivedToggled.emit(on)

    def _update_note(self):
        if not self.use_archived():
            self.note.setText(CURRENT_TEXT)
        elif self._location is None:
            self.note.setText("Select a pipeline location first: its runs are listed here.")
        elif self.runs_list.count() == 0:
            self.note.setText(f"No run with reduced frames in {self._location}.")
        else:
            ticked = len(self.archived_runs())
            self.note.setText(f"{ARCHIVED_TEXT}\n{ticked} of {self.runs_list.count()} runs ticked.")
