"""Fixed pipeline-run panel pinned to the bottom of the right sidebar (not a
collapsible tool tab like the ones in AVAILABLE_TABS): the permanent run
options, the pipeline directory location, and the big Run button that kicks
the whole thing off."""

import os
from pathlib import Path

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from astroreduce.pipeline import default_nproc

from ..theme import BORDER, display_font

NPROC_KEY = "pipeline/nproc"
LOCATION_KEY = "pipeline/location"



class RunPanel(QFrame):
    runClicked = Signal()
    pauseClicked = Signal()  # pause / resume a running pipeline
    locationChanged = Signal(object)  # the pipeline location (Path)

    def __init__(self, parent=None):
        super().__init__(parent=parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(6)

        divider = QFrame()
        divider.setFrameShape(QFrame.HLine)
        divider.setStyleSheet(f"background-color: {BORDER};")
        divider.setFixedHeight(1)
        layout.addWidget(divider)

        self.delete_tmp_check = QCheckBox("Delete tmp files")
        self.delete_tmp_check.setChecked(True)
        layout.addWidget(self.delete_tmp_check)

        self.inspect_tmp_check = QCheckBox("Inspect tmp files")
        layout.addWidget(self.inspect_tmp_check)

        self._settings = QSettings()

        cores_row = QHBoxLayout()
        cores_label = QLabel("Cores")
        cores_label.setObjectName("panelTitle")
        cpus = os.cpu_count() or 1
        self.nproc_spin = QSpinBox()
        self.nproc_spin.setRange(1, cpus)
        self.nproc_spin.setSuffix(f" / {cpus}")
        self.nproc_spin.setToolTip(
            "Worker processes for the reduction. Each one holds a few full frames\n"
            "in memory (~250 MB each for the QHY600), so more is not always faster."
        )
        saved = self._settings.value(NPROC_KEY, default_nproc(), type=int)
        self.nproc_spin.setValue(min(max(saved, 1), cpus))
        self.nproc_spin.valueChanged.connect(lambda n: self._settings.setValue(NPROC_KEY, n))
        cores_row.addWidget(cores_label)
        cores_row.addStretch(1)
        cores_row.addWidget(self.nproc_spin)
        layout.addLayout(cores_row)

        location_label = QLabel("Pipeline Location")
        location_label.setObjectName("panelTitle")
        layout.addWidget(location_label)

        location_row = QHBoxLayout()
        self.location_edit = QLineEdit()
        self.location_edit.setReadOnly(True)
        self.location_edit.setPlaceholderText("No location selected")
        saved_location = self._settings.value(LOCATION_KEY, "")
        if saved_location and Path(saved_location).is_dir():
            self.location_edit.setText(saved_location)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse_clicked)
        location_row.addWidget(self.location_edit)
        location_row.addWidget(browse_btn)
        layout.addLayout(location_row)

        self.run_btn = QPushButton("▶  RUN PIPELINE")
        self.run_btn.setObjectName("primary")
        self.run_btn.setMinimumHeight(42)
        self.run_btn.setFont(display_font(12, bold=True, spacing=2.5))
        self.run_btn.clicked.connect(self.runClicked)

        self.pause_btn = QPushButton("❚❚")
        self.pause_btn.setToolTip("Pause / resume the running pipeline")
        self.pause_btn.setMinimumHeight(42)
        self.pause_btn.setFixedWidth(52)
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.pauseClicked)

        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        run_row.addWidget(self.run_btn, 1)
        run_row.addWidget(self.pause_btn)
        layout.addLayout(run_row)

    def _on_browse_clicked(self):
        start_dir = self.location_edit.text() or str(Path.cwd())
        path = QFileDialog.getExistingDirectory(self, "Select Pipeline Location", start_dir)
        if path:
            self.set_pipeline_location(path)

    def set_pipeline_location(self, path):
        """Show `path` and remember it for the next session."""
        self.location_edit.setText(str(path))
        self._settings.setValue(LOCATION_KEY, str(path))
        self.locationChanged.emit(Path(path))

    def pipeline_location(self) -> Path | None:
        text = self.location_edit.text().strip()
        return Path(text) if text else None

    def options(self) -> dict:
        return {
            "delete_tmp": self.delete_tmp_check.isChecked(),
            "inspect_tmp": self.inspect_tmp_check.isChecked(),
            "nproc": self.nproc_spin.value(),
        }
