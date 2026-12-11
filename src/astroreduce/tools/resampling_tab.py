"""Resampling tab: the SWarp step of the pipeline (astromatic/swarp.sh), which
resamples the reduced frames onto one grid and stacks them into
coadd/<work dir>.fits. Center and size are optional: empty, SWarp covers
everything the frames cover, centred on them."""

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox

from .base import CollapsibleSection

ENABLED_KEY = "pipeline/resampling_enabled"
METHOD_KEY = "pipeline/resampling_method"
COMBINE_KEY = "pipeline/combine_type"
RESAMPLING_DEFAULT_ENABLED = True

# SWarp's RESAMPLING_TYPE and COMBINE_TYPE choices (first = default)
METHODS = ["LANCZOS3", "LANCZOS2", "LANCZOS4", "BILINEAR", "NEAREST"]
COMBINE_TYPES = ["MEDIAN", "AVERAGE", "WEIGHTED", "CLIPPED", "MIN", "MAX", "SUM"]


class ResamplingTab(CollapsibleSection):
    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, RESAMPLING_DEFAULT_ENABLED, type=bool)
        super().__init__("Resampling", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip("Resample and stack the frames with SWarp -> coadd/<work dir>.fits")
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        self.body_layout.addWidget(self._label("RA"))
        self.ra_edit = QLineEdit()
        self.ra_edit.setPlaceholderText("centre of the frames, or e.g. 21:29:58.3")
        self.body_layout.addWidget(self.ra_edit)

        self.body_layout.addWidget(self._label("Dec"))
        self.dec_edit = QLineEdit()
        self.dec_edit.setPlaceholderText("centre of the frames, or e.g. +12:10:01")
        self.body_layout.addWidget(self.dec_edit)

        self.body_layout.addWidget(self._label("Image Size"))
        size_row = QHBoxLayout()
        self.width_spin = self._make_size_spin()
        self.height_spin = self._make_size_spin()
        cross = QLabel("×")
        cross.setAlignment(Qt.AlignCenter)
        size_row.addWidget(self.width_spin, 1)
        size_row.addWidget(cross, 0, Qt.AlignCenter)
        size_row.addWidget(self.height_spin, 1)
        self.body_layout.addLayout(size_row)

        self.body_layout.addWidget(self._label("Resampling Method"))
        self.method_combo = self._combo(METHODS, METHOD_KEY)
        self.method_combo.setToolTip("SWarp RESAMPLING_TYPE")
        self.body_layout.addWidget(self.method_combo)

        self.body_layout.addWidget(self._label("Combine"))
        self.combine_combo = self._combo(COMBINE_TYPES, COMBINE_KEY)
        self.combine_combo.setToolTip("SWarp COMBINE_TYPE: how the resampled frames are stacked")
        self.body_layout.addWidget(self.combine_combo)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _combo(self, items: list, key: str) -> QComboBox:
        combo = QComboBox()
        combo.addItems(items)
        saved = self._settings.value(key, items[0])
        combo.setCurrentIndex(max(combo.findText(saved), 0))
        combo.currentTextChanged.connect(lambda text: self._settings.setValue(key, text))
        return combo

    def _make_size_spin(self) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(0, 100_000)
        spin.setSpecialValueText("auto")
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def settings(self) -> dict:
        return {
            "ra": self.ra_edit.text().strip() or None,
            "dec": self.dec_edit.text().strip() or None,
            "width": self.width_spin.value() or None,
            "height": self.height_spin.value() or None,
            "method": self.method_combo.currentText(),
            "combine": self.combine_combo.currentText(),
        }
