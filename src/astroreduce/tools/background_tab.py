"""Background tab: the step between Resampling and Coadd, on the resampled
frames (resampled/*.resamp.fits). Ticked, the pipeline fits every frame's
background in a window (constant or linear gradient) and subtracts it from
the resampled frames (astroreduce.background), in one of two modes:

- Relative to a reference (default): every frame is fitted against the
  median of all frames, so a target that fills the frame cancels; maskfits
  opens on that median to mask the sources for its own background, once.
  Or against a reference file: another night's median
  (<run>/background/reference.fits) on the same grid, so the nights match;
  its night's source mask (source_mask.fits next to it) is reused then.
- Per frame: maskfits opens on the first resampled frame, and each frame's
  background is fitted to its pixels outside that source mask."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from ..background import DEFAULT_MODE, MODES
from ..theme import TEXT_DIM
from .base import CollapsibleSection

ENABLED_KEY = "pipeline/background_enabled"
MODE_KEY = "pipeline/background_mode"
REFERENCE_KEY = "pipeline/background_reference"
REUSE_MASK_KEY = "pipeline/background_reuse_mask"
BACKGROUND_DEFAULT_ENABLED = False

NOTES = {
    "relative": (
        "For a target that fills the frame. During the run: maskfits opens on the median of all resampled "
        "frames - mask the sources, quick export (Ctrl+S), close it; what is left sets the background level. "
        "Then a window fits a polynomial (constant, linear gradient or higher degree) to each frame minus "
        "that median, so the target cancels; accept each frame. Offset and background are subtracted from the "
        "resampled frames before the coadd."
    ),
    "frame": (
        "For fields with plenty of empty sky. During the run: maskfits opens on the first resampled frame - "
        "mask the sources, quick export (Ctrl+S), close it. Then a window shows each frame, its background "
        "model and the residual: pick Constant or Linear gradient and accept each frame. The models are "
        "subtracted from the resampled frames before the coadd."
    ),
}


class BackgroundTab(CollapsibleSection):
    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, BACKGROUND_DEFAULT_ENABLED, type=bool)
        super().__init__("Background", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip("Fit and subtract the background of the resampled frames before the coadd")
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        self.mode_combo = QComboBox()
        for mode, name in MODES.items():
            self.mode_combo.addItem(name, mode)
        saved = self._settings.value(MODE_KEY, DEFAULT_MODE, type=str)
        self.mode_combo.setCurrentIndex(max(self.mode_combo.findData(saved), 0))
        self.mode_combo.setToolTip(
            "Relative to a reference: each frame against the median of all frames (target cancels; also when "
            "it fills the frame).\nPer frame: each frame's own pixels outside the source mask (needs empty sky)."
        )
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.reference_edit = QLineEdit(self._settings.value(REFERENCE_KEY, "", type=str))
        self.reference_edit.setPlaceholderText("median of this run's frames")
        self.reference_edit.setToolTip(
            "Empty: the median of this run's resampled frames (kept as <run>/background/reference.fits).\n"
            "A file: e.g. that reference of another night - all nights then match it. It must be on the same "
            "grid: the same centre, size and pixel scale in Resampling.")
        self.reference_edit.textChanged.connect(lambda text: self._settings.setValue(REFERENCE_KEY, text.strip()))
        browse = QPushButton("…")
        browse.setFixedWidth(32)
        browse.setToolTip("Choose a reference file (another night's background/reference.fits)")
        browse.clicked.connect(self._browse_reference)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.reference_edit, 1)
        row.addWidget(browse)
        self.reference_row = QWidget()
        self.reference_row.setLayout(row)
        self.reuse_mask_check = QCheckBox("Reuse its source mask")
        self.reuse_mask_check.setChecked(self._settings.value(REUSE_MASK_KEY, True, type=bool))
        self.reuse_mask_check.setToolTip(
            "Take the source mask of the reference's night (source_mask.fits next to the reference file) "
            "instead of drawing one in maskfits.\nWithout one there, maskfits opens as usual.")
        self.reuse_mask_check.toggled.connect(lambda on: self._settings.setValue(REUSE_MASK_KEY, on))
        self.reference_edit.textChanged.connect(self._update_reuse)
        form = QFormLayout()
        form.addRow("Mode", self.mode_combo)
        form.addRow("Reference", self.reference_row)
        form.addRow("", self.reuse_mask_check)
        self._form = form
        self.body_layout.addLayout(form)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {TEXT_DIM};")
        self.body_layout.addWidget(self.note)
        self._on_mode_changed()

    def mode(self) -> str:
        return self.mode_combo.currentData()

    def reference(self) -> str | None:
        """The reference file of the relative mode, or None: the median of this run's frames."""
        text = self.reference_edit.text().strip()
        return text if text and self.mode() == "relative" else None

    def _browse_reference(self):
        start = self.reference_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(self, "Background reference", str(Path(start).parent) if start else "",
                                              "FITS (*.fits *.fit *.fts)")
        if path:
            self.reference_edit.setText(path)

    def _on_mode_changed(self, *_):
        self._settings.setValue(MODE_KEY, self.mode())
        self.note.setText(NOTES[self.mode()])
        self._form.setRowVisible(self.reference_row, self.mode() == "relative")
        self._update_reuse()

    def _update_reuse(self, *_):
        self._form.setRowVisible(self.reuse_mask_check, self.mode() == "relative")
        self.reuse_mask_check.setEnabled(bool(self.reference()))

    def settings(self) -> dict:
        out = {"mode": self.mode()}
        if self.reference():
            out["reference"] = self.reference()
            out["reuse_mask"] = self.reuse_mask_check.isChecked()
        return out
