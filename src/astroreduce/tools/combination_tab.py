"""Shared base for the Bias, Dark, and Flat tabs: each just picks the frame
combination method used to build that master frame. The checkboxes are
mutually exclusive (only one method applies per master frame) via an
exclusive QButtonGroup. Kappa Sigma Clipping additionally exposes its
iterations/kappa parameters, enabled only while that method is selected."""

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
)

from .base import CollapsibleSection


class CombinationTab(CollapsibleSection):
    def __init__(self, title: str, parent=None, default_method: str = "mean"):
        super().__init__(title, parent=parent, expanded=False)

        label = QLabel("Combination Method")
        label.setObjectName("panelTitle")
        self.body_layout.addWidget(label)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._checks = {}

        top_row = QHBoxLayout()
        for text, key in [("Median", "median"), ("Mean", "mean")]:
            check = QCheckBox(text)
            check.setChecked(key == default_method)
            self._group.addButton(check)
            self._checks[key] = check
            top_row.addWidget(check)
        self.body_layout.addLayout(top_row)

        kappa_check = QCheckBox("Kappa Sigma Clipping")
        kappa_check.setChecked("kappa" == default_method)
        self._group.addButton(kappa_check)
        self._checks["kappa"] = kappa_check
        self.body_layout.addWidget(kappa_check)

        params_row = QHBoxLayout()
        params_row.addWidget(self._param_label("Iterations"))
        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 100)
        self.iterations_spin.setValue(5)
        self.iterations_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        params_row.addWidget(self.iterations_spin)

        params_row.addWidget(self._param_label("Kappa"))
        self.kappa_spin = QDoubleSpinBox()
        self.kappa_spin.setRange(0.1, 10.0)
        self.kappa_spin.setDecimals(1)
        self.kappa_spin.setSingleStep(0.1)
        self.kappa_spin.setValue(3.0)
        self.kappa_spin.setLocale(QLocale(QLocale.English, QLocale.UnitedStates))
        self.kappa_spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        params_row.addWidget(self.kappa_spin)
        self.body_layout.addLayout(params_row)

        kappa_check.toggled.connect(self._update_params_enabled)
        self._update_params_enabled()

    def _param_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _update_params_enabled(self):
        enabled = self.method() == "kappa"
        self.iterations_spin.setEnabled(enabled)
        self.kappa_spin.setEnabled(enabled)

    def method(self) -> str:
        for key, check in self._checks.items():
            if check.isChecked():
                return key
        return "mean"

    def settings(self) -> dict:
        method = self.method()
        return {
            "method": method,
            "iterations": self.iterations_spin.value() if method == "kappa" else None,
            "kappa": self.kappa_spin.value() if method == "kappa" else None,
        }
