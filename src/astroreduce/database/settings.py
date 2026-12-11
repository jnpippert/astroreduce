"""Where the archive and its database live, remembered between sessions."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

DEFAULT_DATABASE = Path.home() / ".astroreduce" / "qhy_database.pkl"


class DatabaseSettings:
    """Thin wrapper over QSettings for the two database paths."""

    def __init__(self):
        self._settings = QSettings()

    @property
    def archive_path(self) -> Path | None:
        value = self._settings.value("database/archive_path", "")
        return Path(value) if value else None

    @archive_path.setter
    def archive_path(self, path):
        self._settings.setValue("database/archive_path", str(path) if path else "")

    @property
    def database_path(self) -> Path:
        value = self._settings.value("database/database_path", "")
        return Path(value) if value else DEFAULT_DATABASE

    @database_path.setter
    def database_path(self, path):
        self._settings.setValue("database/database_path", str(path) if path else "")

    def is_configured(self) -> bool:
        return self.archive_path is not None and self.archive_path.is_dir()


class LocationsDialog(QDialog):
    """Pick the archive directory and the database file."""

    def __init__(self, settings: DatabaseSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Database Locations")
        self.setMinimumWidth(620)
        self._settings = settings

        heading = QLabel("DATABASE LOCATIONS")
        heading.setObjectName("heading")
        hint = QLabel(
            "The archive holds nightly folders YYYYMMDD with qhy_*.fits frames. "
            "The database is a single pickle file; it is created on the first update."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelTitle")

        archive = settings.archive_path
        if archive is None and Path.cwd().joinpath("archive").is_dir():
            archive = Path.cwd() / "archive"
        self.archive_edit = QLineEdit(str(archive) if archive else "")
        self.archive_edit.setPlaceholderText("/path/to/archive")
        self.database_edit = QLineEdit(str(settings.database_path))

        archive_btn = QPushButton("Browse…")
        archive_btn.clicked.connect(self._browse_archive)
        database_btn = QPushButton("Browse…")
        database_btn.clicked.connect(self._browse_database)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for row, (text, edit, btn) in enumerate(
            (("Archive", self.archive_edit, archive_btn), ("Database file", self.database_edit, database_btn))
        ):
            label = QLabel(text)
            label.setObjectName("panelTitle")
            grid.addWidget(label, row, 0)
            grid.addWidget(edit, row, 1)
            grid.addWidget(btn, row, 2)

        self.error_label = QLabel("")
        self.error_label.setObjectName("fieldValue")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(hint)
        layout.addLayout(grid)
        layout.addWidget(self.error_label)
        layout.addWidget(buttons)

    def _browse_archive(self):
        path = QFileDialog.getExistingDirectory(self, "Select Archive", self.archive_edit.text() or str(Path.home()))
        if path:
            self.archive_edit.setText(path)

    def _browse_database(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Database File",
            self.database_edit.text() or str(DEFAULT_DATABASE),
            "Pickle (*.pkl)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if path:
            self.database_edit.setText(path)

    def _accept(self):
        archive = Path(self.archive_edit.text().strip()).expanduser()
        database = Path(self.database_edit.text().strip()).expanduser()
        if not archive.is_dir():
            self.error_label.setText(f"Archive directory not found: {archive}")
            return
        if not database.name:
            self.error_label.setText("Choose a database file.")
            return
        self._settings.archive_path = archive
        self._settings.database_path = database
        self.accept()
