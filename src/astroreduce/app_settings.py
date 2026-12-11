"""astroreduce's own settings (Settings menu), remembered between sessions.

Where the master bias/dark/flat files are kept (default ~/.astroreduce/master)
and the SCAMP reference catalogues (default ~/.astroreduce/refcat), next to
the database and the sky-survey cache."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from astropype.hotpixel import mask_filename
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

DEFAULT_MASTER_DIR = Path.home() / ".astroreduce" / "master"
MASTER_DIR_KEY = "pipeline/master_dir"
DEFAULT_REFCAT_DIR = Path.home() / ".astroreduce" / "refcat"
REFCAT_DIR_KEY = "pipeline/refcat_dir"
HOTPIXEL_MASK_KEY = "pipeline/hotpixel_mask"


class AppSettings:
    """Thin wrapper over QSettings for the application settings."""

    def __init__(self):
        self._settings = QSettings()

    @property
    def master_dir(self) -> Path:
        value = self._settings.value(MASTER_DIR_KEY, "")
        # looked up at call time, so tests can point the default elsewhere
        return Path(value) if value else DEFAULT_MASTER_DIR

    @master_dir.setter
    def master_dir(self, path):
        default = path is None or Path(path) == DEFAULT_MASTER_DIR
        self._settings.setValue(MASTER_DIR_KEY, "" if default else str(path))

    def hotpixel_path(self, prefix: str) -> Path:
        """Where Hot Pixel ▸ Create Mask writes a camera's mask:
        <master dir>/<prefix>_hotpixel.fits (qhy_hotpixel.fits)."""
        return self.master_dir / mask_filename(prefix)

    @property
    def hotpixel_mask(self) -> Path | None:
        """The hot-pixel mask the pipeline uses (Hot Pixel menu), or None."""
        value = self._settings.value(HOTPIXEL_MASK_KEY, "")
        return Path(value) if value else None

    @hotpixel_mask.setter
    def hotpixel_mask(self, path):
        self._settings.setValue(HOTPIXEL_MASK_KEY, str(path) if path else "")

    @property
    def refcat_dir(self) -> Path:
        value = self._settings.value(REFCAT_DIR_KEY, "")
        return Path(value) if value else DEFAULT_REFCAT_DIR

    @refcat_dir.setter
    def refcat_dir(self, path):
        default = path is None or Path(path) == DEFAULT_REFCAT_DIR
        self._settings.setValue(REFCAT_DIR_KEY, "" if default else str(path))


class SettingsDialog(QDialog):
    """Settings ▸ Preferences: the master-file and reference-catalogue directories."""

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(620)
        self._settings = settings

        heading = QLabel("SETTINGS")
        heading.setObjectName("heading")
        hint = QLabel(
            "Master bias, dark and flat files are shared by all pipeline runs and reused "
            "when a run uses the same settings. Reference catalogues are the Gaia stars SCAMP "
            "downloaded for a field, kept so later runs of that field solve the WCS offline. "
            "The directories are created by the first run."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelTitle")

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.master_edit = self._dir_row(grid, 0, "Master files", settings.master_dir, DEFAULT_MASTER_DIR)
        self.refcat_edit = self._dir_row(grid, 1, "Reference catalogues", settings.refcat_dir, DEFAULT_REFCAT_DIR)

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

    def _dir_row(self, grid: QGridLayout, row: int, title: str, value: Path, default: Path) -> QLineEdit:
        edit = QLineEdit(str(value))
        edit.setPlaceholderText(str(default))
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(lambda: self._browse(edit, title, default))
        default_btn = QPushButton("Default")
        default_btn.setToolTip(str(default))
        default_btn.clicked.connect(lambda: edit.setText(str(default)))
        label = QLabel(title)
        label.setObjectName("panelTitle")
        grid.addWidget(label, row, 0)
        grid.addWidget(edit, row, 1)
        grid.addWidget(browse_btn, row, 2)
        grid.addWidget(default_btn, row, 3)
        return edit

    def _browse(self, edit: QLineEdit, title: str, default: Path):
        start = edit.text().strip() or str(default)
        while start and not Path(start).is_dir() and Path(start) != Path(start).parent:
            start = str(Path(start).parent)
        path = QFileDialog.getExistingDirectory(self, title, start)
        if path:
            edit.setText(path)

    def _accept(self):
        paths = {}
        for name, edit, default in (
            ("master_dir", self.master_edit, DEFAULT_MASTER_DIR),
            ("refcat_dir", self.refcat_edit, DEFAULT_REFCAT_DIR),
        ):
            text = edit.text().strip()
            path = Path(text).expanduser() if text else default
            if path.exists() and not path.is_dir():
                self.error_label.setText(f"Not a directory: {path}")
                return
            paths[name] = path
        for name, path in paths.items():
            setattr(self._settings, name, path)
        self.accept()
