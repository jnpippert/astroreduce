"""Mask tab: what goes into the weight maps (reduced/<frame>.weight.fits) that
SExtractor and SWarp use.

* Hot Pixel Mask: the mask chosen in the Hot Pixel menu, copied for every
  light right after renaming and cropped and rotated with it.
* Mask Satellites: after the reduction, maskfits opens on all reduced frames
  (satellite mode). Quick export (Ctrl+S) the mask of every frame with a
  satellite trail or anything else to leave out, then close maskfits: the
  masks are multiplied onto the weight maps (all 1 to start with when the hot
  pixels are off) and the run goes on."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QCheckBox, QLabel

from .base import CollapsibleSection

ENABLED_KEY = "pipeline/mask_enabled"
HOTPIXEL_KEY = "pipeline/mask_hotpixel"
SATELLITES_KEY = "pipeline/mask_satellites"
MASK_DEFAULT_ENABLED = True
HOTPIXEL_DEFAULT = True  # use the Hot Pixel menu's mask

# where a maskfits not on a GUI app's PATH usually lives
MASKFITS_PLACES = (
    "~/.local/bin/maskfits",
    "/opt/homebrew/bin/maskfits",
    "/usr/local/bin/maskfits",
    "/Library/Frameworks/Python.framework/Versions/*/bin/maskfits",
    "~/Library/Python/*/bin/maskfits",
)


def find_maskfits() -> str | None:
    """The maskfits program: next to this Python (installed with astroreduce),
    on the PATH, else in the usual install places."""
    beside = Path(sys.executable).parent / "maskfits"
    if beside.is_file() and os.access(beside, os.X_OK):
        return str(beside)
    found = shutil.which("maskfits")
    if found:
        return found
    for pattern in MASKFITS_PLACES:
        for path in sorted(glob.glob(os.path.expanduser(pattern)), reverse=True):
            if os.access(path, os.X_OK):
                return path
    return None


class MaskTab(CollapsibleSection):
    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, MASK_DEFAULT_ENABLED, type=bool)
        super().__init__("Mask", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip("Weight maps for SExtractor and SWarp: hot pixels and/or masks drawn in maskfits")
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        self.hotpixel_check = QCheckBox("Hot Pixel Mask")
        self.hotpixel_check.setChecked(self._settings.value(HOTPIXEL_KEY, HOTPIXEL_DEFAULT, type=bool))
        self.hotpixel_check.setToolTip("Use the mask of the Hot Pixel menu as every light's weight map")
        self.hotpixel_check.toggled.connect(lambda on: self._settings.setValue(HOTPIXEL_KEY, on))
        self.hotpixel_label = QLabel("")
        self.hotpixel_label.setObjectName("panelTitle")
        self.hotpixel_label.setWordWrap(True)

        self.satellites_check = QCheckBox("Mask Satellites")
        self.satellites_check.setChecked(self._settings.value(SATELLITES_KEY, False, type=bool))
        self.satellites_check.setToolTip(
            "After the reduction maskfits opens on all reduced frames: quick export (Ctrl+S) the mask "
            "of every frame with a satellite trail or anything else to leave out, then close maskfits. "
            "The masks are multiplied onto the weight maps."
        )
        self.satellites_check.toggled.connect(lambda on: self._settings.setValue(SATELLITES_KEY, on))
        self.satellites_check.toggled.connect(self._update_maskfits_label)
        self.maskfits_label = QLabel("")
        self.maskfits_label.setObjectName("panelTitle")
        self.maskfits_label.setWordWrap(True)

        self.body_layout.addWidget(self.hotpixel_check)
        self.body_layout.addWidget(self.hotpixel_label)
        self.body_layout.addWidget(self.satellites_check)
        self.body_layout.addWidget(self.maskfits_label)

        self.maskfits = find_maskfits()
        self.set_hotpixel_mask(None)
        self._update_maskfits_label()

    def set_hotpixel_mask(self, path):
        """Show the current mask of the Hot Pixel menu."""
        if path is None:
            self.hotpixel_label.setText("no mask - Hot Pixel ▸ Create Mask… or Set Mask…")
        elif not Path(path).is_file():
            self.hotpixel_label.setText(f"{Path(path).name} (missing!)")
        else:
            self.hotpixel_label.setText(Path(path).name)

    def _update_maskfits_label(self):
        if self.maskfits:
            self.maskfits_label.setText(f"maskfits: {self.maskfits}")
        else:
            self.maskfits_label.setText("maskfits not found - pip install maskfits")
        self.maskfits_label.setVisible(self.satellites_check.isChecked())

    def use_hotpixels(self) -> bool:
        return self.is_active() and self.hotpixel_check.isChecked()

    def mask_satellites(self) -> bool:
        return self.is_active() and self.satellites_check.isChecked()

    def settings(self) -> dict:
        return {
            "hotpixel": self.hotpixel_check.isChecked(),
            "satellites": self.satellites_check.isChecked(),
            "maskfits": self.maskfits,
        }
