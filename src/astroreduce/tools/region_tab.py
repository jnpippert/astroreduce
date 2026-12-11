"""Shared base for the Overscan and Crop tabs: both are just a [rows, cols]
pixel region, pre-filled from the loaded camera profile but editable by the
user. An endpoint left as "None" in the profile (open-ended, e.g. crop cols
[24, null]) is represented in the UI by the spin box's special -1 value."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractSpinBox, QHBoxLayout, QLabel, QSpinBox

from .base import CollapsibleSection

NONE_VALUE = -1


class RegionTab(CollapsibleSection):
    def __init__(self, title: str, parent=None):
        super().__init__(title, parent=parent, expanded=False)

        self.body_layout.addWidget(self._label("Rows"))
        self.row_start_spin, self.row_end_spin = self._axis_row()

        self.body_layout.addWidget(self._label("Cols"))
        self.col_start_spin, self.col_end_spin = self._axis_row()

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _make_spin(self) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(NONE_VALUE, 100_000)
        spin.setSpecialValueText("None")
        spin.setValue(NONE_VALUE)
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        return spin

    def _axis_row(self) -> tuple:
        row = QHBoxLayout()
        start_spin = self._make_spin()
        end_spin = self._make_spin()
        colon = QLabel(":")
        colon.setAlignment(Qt.AlignCenter)
        row.addWidget(start_spin, 1)
        row.addWidget(colon, 0, Qt.AlignCenter)
        row.addWidget(end_spin, 1)
        self.body_layout.addLayout(row)
        return start_spin, end_spin

    def set_region(self, rows, cols):
        self._set_pair(self.row_start_spin, self.row_end_spin, rows)
        self._set_pair(self.col_start_spin, self.col_end_spin, cols)

    def _set_pair(self, start_spin: QSpinBox, end_spin: QSpinBox, values):
        if not values:
            start_spin.setValue(NONE_VALUE)
            end_spin.setValue(NONE_VALUE)
            return
        start, end = values
        start_spin.setValue(start if start is not None else NONE_VALUE)
        end_spin.setValue(end if end is not None else NONE_VALUE)

    def region(self) -> dict:
        return {
            "rows": self._pair(self.row_start_spin, self.row_end_spin),
            "cols": self._pair(self.col_start_spin, self.col_end_spin),
        }

    def _pair(self, start_spin: QSpinBox, end_spin: QSpinBox) -> list:
        start = start_spin.value()
        end = end_spin.value()
        return [start if start != NONE_VALUE else None, end if end != NONE_VALUE else None]
