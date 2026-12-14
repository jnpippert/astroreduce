"""Coadd tab: the last SWarp step of the pipeline (astromatic/coadd.sh), which
stacks the resampled frames (resampled/*.resamp.fits, after Background) onto
the grid of the resampling -> coadd/<work dir>.fits. Needs the Resampling
step in the same run."""

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QLabel

from .base import CollapsibleSection

ENABLED_KEY = "pipeline/coadd_enabled"
COMBINE_KEY = "pipeline/combine_type"
COADD_DEFAULT_ENABLED = True

# SWarp's COMBINE_TYPE choices (first = default)
COMBINE_TYPES = ["MEDIAN", "AVERAGE", "WEIGHTED", "CLIPPED", "MIN", "MAX", "SUM"]


class CoaddTab(CollapsibleSection):
    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, COADD_DEFAULT_ENABLED, type=bool)
        super().__init__("Coadd", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip("Stack the resampled frames with SWarp -> coadd/<work dir>.fits")
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        label = QLabel("Combine")
        label.setObjectName("panelTitle")
        self.body_layout.addWidget(label)
        self.combine_combo = QComboBox()
        self.combine_combo.addItems(COMBINE_TYPES)
        saved = self._settings.value(COMBINE_KEY, COMBINE_TYPES[0])
        self.combine_combo.setCurrentIndex(max(self.combine_combo.findText(saved), 0))
        self.combine_combo.currentTextChanged.connect(lambda text: self._settings.setValue(COMBINE_KEY, text))
        self.combine_combo.setToolTip("SWarp COMBINE_TYPE: how the resampled frames are stacked")
        self.body_layout.addWidget(self.combine_combo)

    def settings(self) -> dict:
        return {"combine": self.combine_combo.currentText()}
