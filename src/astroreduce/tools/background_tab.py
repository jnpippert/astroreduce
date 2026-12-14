"""Background tab: the step between Resampling and Coadd, on the resampled
frames (resampled/*.resamp.fits). Ticked, the pipeline opens maskfits on the
first resampled frame to mask its sources, then a window to fit and accept
every frame's background model (constant or linear gradient), and subtracts
the models from the resampled frames (astroreduce.background)."""

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLabel

from ..theme import TEXT_DIM
from .base import CollapsibleSection

ENABLED_KEY = "pipeline/background_enabled"
BACKGROUND_DEFAULT_ENABLED = False


class BackgroundTab(CollapsibleSection):
    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, BACKGROUND_DEFAULT_ENABLED, type=bool)
        super().__init__("Background", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip("Fit and subtract the background of the resampled frames before the coadd")
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        note = QLabel(
            "During the run: maskfits opens on the first resampled frame - mask the sources, "
            "quick export (Ctrl+S), close it. Then a window shows each frame, its background "
            "model and the residual: pick Constant or Linear gradient and accept each frame. "
            "The models are subtracted from the resampled frames before the coadd."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {TEXT_DIM};")
        self.body_layout.addWidget(note)

    def settings(self) -> dict:
        return {}
