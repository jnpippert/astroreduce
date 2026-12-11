from PySide6.QtWidgets import QLabel, QLineEdit

from .combination_tab import CombinationTab


class FlatTab(CombinationTab):
    def __init__(self, parent=None):
        super().__init__("Flat", parent=parent, default_method="kappa")

        label = QLabel("Flat Date")
        label.setObjectName("panelTitle")
        self.body_layout.addWidget(label)

        self.date_edit = QLineEdit()
        self.date_edit.setPlaceholderText("YYYYMMDD (default: nearest)")
        self.body_layout.addWidget(self.date_edit)

    def settings(self) -> dict:
        settings = super().settings()
        settings["date"] = self.date_edit.text().strip() or None
        return settings
