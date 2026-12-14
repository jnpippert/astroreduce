"""Mask tab: what goes into the weight maps (reduced/<frame>.weight.fits) that
SExtractor and SWarp use.

* Hot Pixel Mask: the mask chosen in the Hot Pixel menu, copied for every
  light right after renaming and cropped and rotated with it.
* Mask Satellites: after the reduction, maskfits opens on all reduced frames
  (satellite mode). Quick export (Ctrl+S) the mask of every frame with a
  satellite trail or anything else to leave out, then close maskfits: the
  masks are multiplied onto the weight maps (all 1 to start with when the hot
  pixels are off) and the run goes on.
* Saturated Pixels: pixels of a raw light at or above the saturation level
  get weight 0 in its first weight map. The level defaults to the camera
  profile's ``saturation`` (ADU) and can be changed here."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QHBoxLayout, QLabel, QSpinBox

from .base import CollapsibleSection

ENABLED_KEY = "pipeline/mask_enabled"
HOTPIXEL_KEY = "pipeline/mask_hotpixel"
SATELLITES_KEY = "pipeline/mask_satellites"
SATURATED_KEY = "pipeline/mask_saturated"
SATURATED_DEFAULT = True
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

        self.saturated_check = QCheckBox("Saturated Pixels")
        self.saturated_check.setChecked(self._settings.value(SATURATED_KEY, SATURATED_DEFAULT, type=bool))
        self.saturated_check.setToolTip(
            "Pixels of a raw light at or above the saturation level get weight 0: their true value is "
            "unknown, so they never enter the catalogues or the stack"
        )
        self.saturated_check.toggled.connect(lambda on: self._settings.setValue(SATURATED_KEY, on))
        self.saturated_check.toggled.connect(self._update_saturation_row)
        self.saturation_spin = QSpinBox()
        self.saturation_spin.setRange(0, 2_000_000_000)
        self.saturation_spin.setSpecialValueText("not set")
        self.saturation_spin.setSuffix(" ADU")
        self.saturation_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.saturation_spin.setToolTip("Raw value at and above which a pixel counts as saturated")
        self.saturation_spin.valueChanged.connect(self._update_saturation_label)
        self.saturation_label = QLabel("")
        self.saturation_label.setObjectName("panelTitle")
        self.saturation_label.setWordWrap(True)
        self._saturation_row = QHBoxLayout()
        level = QLabel("Level")
        self._saturation_row.addWidget(level)
        self._saturation_row.addWidget(self.saturation_spin, 1)
        self._profile_saturation = None

        self.body_layout.addWidget(self.hotpixel_check)
        self.body_layout.addWidget(self.hotpixel_label)
        self.body_layout.addWidget(self.satellites_check)
        self.body_layout.addWidget(self.maskfits_label)
        self.body_layout.addWidget(self.saturated_check)
        self.body_layout.addLayout(self._saturation_row)
        self.body_layout.addWidget(self.saturation_label)
        self._saturation_level_label = level

        self.maskfits = find_maskfits()
        self.set_hotpixel_mask(None)
        self._update_maskfits_label()
        self.set_saturation_default(None)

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

    def set_saturation_default(self, level):
        """The camera profile's saturation level (ADU, or None): the level
        whenever a camera profile is loaded."""
        self._profile_saturation = int(level) if level else None
        self.saturation_spin.setValue(self._profile_saturation or 0)
        self._update_saturation_label()
        self._update_saturation_row()

    def _update_saturation_label(self):
        value = self.saturation_spin.value()
        if self._profile_saturation is None:
            text = "no saturation level in the camera profile" + ("" if value else " - set one")
        elif value == self._profile_saturation:
            text = "from the camera profile"
        else:
            text = f"camera profile: {self._profile_saturation} ADU"
        self.saturation_label.setText(text)

    def _update_saturation_row(self):
        on = self.saturated_check.isChecked()
        for widget in (self._saturation_level_label, self.saturation_spin, self.saturation_label):
            widget.setVisible(on)

    def saturation(self) -> int | None:
        """The saturation level of the run (ADU), None when Saturated Pixels
        is off or no level is set."""
        if not (self.is_active() and self.saturated_check.isChecked()):
            return None
        return self.saturation_spin.value() or None

    def mask_saturated(self) -> bool:
        return self.is_active() and self.saturated_check.isChecked()

    def use_hotpixels(self) -> bool:
        return self.is_active() and self.hotpixel_check.isChecked()

    def mask_satellites(self) -> bool:
        return self.is_active() and self.satellites_check.isChecked()

    def settings(self) -> dict:
        return {
            "hotpixel": self.hotpixel_check.isChecked(),
            "satellites": self.satellites_check.isChecked(),
            "saturated": self.saturated_check.isChecked(),
            "saturation": self.saturation_spin.value() or None,
            "maskfits": self.maskfits,
        }
