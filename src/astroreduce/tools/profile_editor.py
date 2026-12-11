"""A plain-text YAML editor window for creating/editing camera and telescope
profiles, saved directly into the profiles/ directory."""

from pathlib import Path

import yaml
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from astropype.logger import logger

from ..theme import ACCENT_PINK


class ProfileEditorDialog(QDialog):
    """directory: where Save writes the file (e.g. profiles/cameras).
    initial_path: the file being edited, or None when creating a new profile -
    only affects the pre-filled filename, saving always targets `directory`."""

    def __init__(self, directory: Path, initial_path: Path | None, initial_text: str, parent=None):
        super().__init__(parent)
        self.directory = Path(directory)
        self.saved_path: Path | None = None

        self.setWindowTitle(f"Edit Profile — {self.directory.name}")
        self.resize(640, 520)

        self.filename_edit = QLineEdit(initial_path.name if initial_path else "")
        self.filename_edit.setPlaceholderText("filename.yaml")

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlainText(initial_text)
        self.text_edit.setFont(QFont("Menlo, Consolas, monospace", 12))

        self.status_label = QLabel("")
        self.status_label.setStyleSheet(f"color: {ACCENT_PINK};")

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._on_save)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)

        filename_row = QHBoxLayout()
        filename_row.addWidget(QLabel("Filename:"))
        filename_row.addWidget(self.filename_edit)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.addWidget(cancel_btn)
        button_row.addWidget(save_btn)

        layout = QVBoxLayout(self)
        layout.addLayout(filename_row)
        layout.addWidget(self.text_edit)
        layout.addWidget(self.status_label)
        layout.addLayout(button_row)

    def _on_save(self):
        filename = self.filename_edit.text().strip()
        if not filename:
            self.status_label.setText("Filename is required.")
            return
        if not filename.endswith((".yaml", ".yml")):
            filename += ".yaml"

        text = self.text_edit.toPlainText()
        try:
            yaml.safe_load(text)
        except yaml.YAMLError as exc:
            self.status_label.setText(f"Invalid YAML: {exc}")
            return

        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / filename
        path.write_text(text)
        logger.info(f"astroreduce: saved profile {path}")
        self.saved_path = path
        self.accept()
