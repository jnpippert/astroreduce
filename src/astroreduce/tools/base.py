"""Base widget for the right-side tools panel: a collapsible section with a
small disclosure triangle in its header, plus a checkbox that marks whether
this step is part of the pipeline run. Subclass and populate
self.body_layout to add a new tool tab."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..theme import BG_SECONDARY, BORDER, BORDER_LIGHT, GO, TEXT_DIM, display_font


class CollapsibleSection(QFrame):
    def __init__(self, title: str, parent=None, expanded: bool = True, pipeline_enabled: bool = True):
        super().__init__(parent)
        self.setObjectName("panel")

        self.enabled_check = QCheckBox()
        self.enabled_check.setChecked(pipeline_enabled)
        self.enabled_check.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.enabled_check.setToolTip("Include this step in the pipeline run")
        self.enabled_check.toggled.connect(self._on_enabled_toggled)

        self._toggle_btn = QToolButton()
        self._toggle_btn.setText(title)
        self._toggle_btn.setFont(display_font(10.5, bold=True, spacing=1.8))
        self._toggle_btn.setCheckable(True)
        self._toggle_btn.setChecked(expanded)
        self._toggle_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._toggle_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._toggle_btn.clicked.connect(self._on_toggled)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)
        header.addWidget(self._toggle_btn, 1)
        header.addWidget(self.enabled_check)

        self.body = QWidget()
        self.body.setVisible(expanded)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 4, 4, 4)
        self.body_layout.setSpacing(6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)
        layout.addLayout(header)
        layout.addWidget(self.body)

        self._apply_title_color()

    def _on_toggled(self):
        expanded = self._toggle_btn.isChecked()
        self._toggle_btn.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.body.setVisible(expanded)

    def _on_enabled_toggled(self):
        self._apply_title_color()

    def _apply_title_color(self):
        # GO steps light up: mint title and a mint stripe down the panel's left edge.
        active = self.enabled_check.isChecked()
        color = GO if active else TEXT_DIM
        self._toggle_btn.setStyleSheet(
            f"QToolButton {{"
            f"  border: none;"
            f"  background: transparent;"
            f"  color: {color};"
            f"  padding: 4px 0px;"
            f"}}"
        )
        self.setStyleSheet(
            f"QFrame#panel {{"
            f"  background-color: {BG_SECONDARY};"
            f"  border: 1px solid {BORDER};"
            f"  border-left: 3px solid {GO if active else BORDER_LIGHT};"
            f"}}"
        )

    def is_active(self) -> bool:
        return self.enabled_check.isChecked()
