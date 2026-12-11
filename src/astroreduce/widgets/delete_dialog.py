"""Delete confirmation with a 'Delete from archive' box (unticked by default),
shared by Database ▸ Inspect and the file browser."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QVBoxLayout,
)

from ..theme import PEACH

MAX_LISTED = 200


class DeleteDialog(QDialog):
    """
    Parameters
    ----------
    paths : list
        What is deleted (listed by name).
    question : str
        The question above the list.
    hint : str, optional
        A dim line under the list.
    archive_files : int, optional
        None: the items are archive frames themselves, 'Delete from archive'
        deletes them. A number: how many archive originals of the items were
        found (0 disables the box).
    """

    def __init__(self, paths: list, question: str, hint: str | None = None, archive_files: int | None = None,
                 title: str = "Delete", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(520)
        self.paths = [str(p) for p in paths]
        n = len(self.paths)

        heading = QLabel(title.upper())
        heading.setObjectName("heading")
        text = QLabel(question)
        text.setWordWrap(True)

        names = QListWidget()
        names.addItems([Path(p).name + ("/" if Path(p).is_dir() else "") for p in self.paths[:MAX_LISTED]])
        if n > MAX_LISTED:
            names.addItem(f"… and {n - MAX_LISTED} more")
        names.setMaximumHeight(180)

        label = "Delete from archive"
        if archive_files:
            label += f"  ({archive_files} original frame{'s' if archive_files != 1 else ''})"
        self.archive_check = QCheckBox(label)
        self.archive_check.setChecked(False)
        if archive_files == 0:
            self.archive_check.setEnabled(False)
            self.archive_check.setToolTip("No archive originals found for these files")
        self.archive_hint = QLabel(
            "The archive files are moved to the Trash and removed from the database."
            if archive_files is not None else "The files are moved to the Trash."
        )
        self.archive_hint.setWordWrap(True)
        self.archive_hint.setStyleSheet(f"color: {PEACH};")
        self.archive_hint.setVisible(False)

        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.delete_btn = buttons.addButton("Delete", QDialogButtonBox.AcceptRole)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.archive_check.toggled.connect(self._on_archive_toggled)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(text)
        layout.addWidget(names)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setObjectName("panelTitle")
            layout.addWidget(hint_label)
        layout.addWidget(self.archive_check)
        layout.addWidget(self.archive_hint)
        layout.addWidget(buttons)

    def _on_archive_toggled(self, checked: bool):
        self.archive_hint.setVisible(checked)
        self.delete_btn.setText("Delete, also from archive" if checked else "Delete")

    @property
    def delete_from_archive(self) -> bool:
        return self.archive_check.isEnabled() and self.archive_check.isChecked()
