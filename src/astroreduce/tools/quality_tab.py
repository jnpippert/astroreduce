"""Quality selection tab: per-image quality criteria (FWHM, ellipticity,
airmass) used to reject images before they enter the stack."""

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QLabel

from .base import CollapsibleSection


class QualityTab(CollapsibleSection):
    def __init__(self, parent=None):
        super().__init__("Quality Selection", parent=parent, expanded=False)

        self.body_layout.addWidget(self._label("FWHM"))
        self.fwhm_spin = self._make_spin(0, 100)
        self.body_layout.addWidget(self.fwhm_spin)

        self.body_layout.addWidget(self._label("Ellipticity"))
        self.ellipticity_spin = self._make_spin(0, 1)
        self.body_layout.addWidget(self.ellipticity_spin)

        self.body_layout.addWidget(self._label("Airmass"))
        self.airmass_spin = self._make_spin(0, 10)
        self.body_layout.addWidget(self.airmass_spin)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _make_spin(self, minimum: float, maximum: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(2)
        spin.setSingleStep(0.1)
        spin.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def settings(self) -> dict:
        return {
            "fwhm": self.fwhm_spin.value(),
            "ellipticity": self.ellipticity_spin.value(),
            "airmass": self.airmass_spin.value(),
        }
