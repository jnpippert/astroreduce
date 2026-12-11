"""Profiles tool tab: load, create, or edit camera/telescope YAML profiles."""

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton

from astropype.logger import logger
from astroreduce.profile import load_profile

from ..theme import ACCENT_PASTEL_GREEN, BORDER
from .base import CollapsibleSection
from .profile_editor import ProfileEditorDialog

REPO_PROFILES_DIR = Path(__file__).resolve().parents[1] / "profiles"
CAMERAS_DIR = REPO_PROFILES_DIR / "cameras"
TELESCOPES_DIR = REPO_PROFILES_DIR / "telescopes"

# Default templates live in a separate, hidden directory - not inside
# cameras/telescopes - so they never show up (and can't get overwritten) in
# the Load/Edit file dialogs, which only browse the real profile directories.
TEMPLATES_DIR = REPO_PROFILES_DIR / ".templates"

# Loaded at startup, so the usual setup is ready without clicking Load.
DEFAULT_CAMERA_PROFILE = CAMERAS_DIR / "qhy600m_pro.yaml"
DEFAULT_TELESCOPE_PROFILE = TELESCOPES_DIR / "cdk17.yaml"


class ProfilesTab(CollapsibleSection):
    cameraProfileChanged = Signal(dict)
    telescopeProfileChanged = Signal(dict)

    def __init__(self, parent=None):
        super().__init__("Profiles", parent=parent, expanded=True)

        self.camera_profile = None
        self.telescope_profile = None
        self.camera_profile_path = None
        self.telescope_profile_path = None

        self.body_layout.addWidget(self._section_label("Camera"))
        self.body_layout.addLayout(
            self._button_row(
                ("Load", self._load_camera),
                ("New", self._new_camera),
                ("Edit", self._edit_camera),
            )
        )
        self.camera_status = self._status_label("No camera profile loaded")
        self.body_layout.addWidget(self.camera_status)

        self.body_layout.addWidget(self._divider())

        self.body_layout.addWidget(self._section_label("Telescope"))
        self.body_layout.addLayout(
            self._button_row(
                ("Load", self._load_telescope),
                ("New", self._new_telescope),
                ("Edit", self._edit_telescope),
            )
        )
        self.telescope_status = self._status_label("No telescope profile loaded")
        self.body_layout.addWidget(self.telescope_status)

    # ------------------------------------------------------- small helpers

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _status_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("fieldValue")
        label.setWordWrap(True)
        return label

    def _divider(self) -> QFrame:
        frame = QFrame()
        frame.setFrameShape(QFrame.HLine)
        frame.setStyleSheet(f"background-color: {BORDER};")
        frame.setFixedHeight(1)
        return frame

    def _button_row(self, *buttons) -> QHBoxLayout:
        row = QHBoxLayout()
        for label, handler in buttons:
            btn = QPushButton(label)
            btn.clicked.connect(handler)
            row.addWidget(btn)
        return row

    # --------------------------------------------------------------- camera

    def _load_camera(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Camera Profile", str(CAMERAS_DIR), "YAML files (*.yaml *.yml)"
        )
        if not path:
            return
        self._set_camera_profile(Path(path))

    def _new_camera(self):
        default_text = (TEMPLATES_DIR / "default_camera.yaml").read_text()
        dialog = ProfileEditorDialog(CAMERAS_DIR, None, default_text, parent=self)
        if dialog.exec() == QDialog.Accepted and dialog.saved_path:
            self._set_camera_profile(dialog.saved_path)

    def _edit_camera(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Edit Camera Profile", str(CAMERAS_DIR), "YAML files (*.yaml *.yml)"
        )
        if not path:
            return
        dialog = ProfileEditorDialog(Path(path).parent, Path(path), Path(path).read_text(), parent=self)
        if dialog.exec() == QDialog.Accepted and dialog.saved_path:
            self._set_camera_profile(dialog.saved_path)

    def _set_camera_profile(self, path: Path):
        self.camera_profile = load_profile(path)
        self.camera_profile_path = path
        name = self.camera_profile.get("name") or path.stem
        self.camera_status.setText(f"Loaded: {name}")
        self.camera_status.setStyleSheet(f"color: {ACCENT_PASTEL_GREEN};")
        logger.info(f"astroreduce: camera profile set to {path}")
        self.cameraProfileChanged.emit(self.camera_profile)

    # ------------------------------------------------------------ telescope

    def _load_telescope(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Telescope Profile", str(TELESCOPES_DIR), "YAML files (*.yaml *.yml)"
        )
        if not path:
            return
        self._set_telescope_profile(Path(path))

    def _new_telescope(self):
        default_text = (TEMPLATES_DIR / "default_telescope.yaml").read_text()
        dialog = ProfileEditorDialog(TELESCOPES_DIR, None, default_text, parent=self)
        if dialog.exec() == QDialog.Accepted and dialog.saved_path:
            self._set_telescope_profile(dialog.saved_path)

    def _edit_telescope(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Edit Telescope Profile", str(TELESCOPES_DIR), "YAML files (*.yaml *.yml)"
        )
        if not path:
            return
        dialog = ProfileEditorDialog(Path(path).parent, Path(path), Path(path).read_text(), parent=self)
        if dialog.exec() == QDialog.Accepted and dialog.saved_path:
            self._set_telescope_profile(dialog.saved_path)

    def load_defaults(self, camera: Path = DEFAULT_CAMERA_PROFILE, telescope: Path = DEFAULT_TELESCOPE_PROFILE):
        """Load the default camera and telescope profiles; a missing or
        broken file is logged and left unloaded, never fatal."""
        for path, setter in ((camera, self._set_camera_profile), (telescope, self._set_telescope_profile)):
            if not Path(path).is_file():
                logger.warning(f"astroreduce: default profile {path} not found")
                continue
            try:
                setter(Path(path))
            except Exception as exc:
                logger.warning(f"astroreduce: could not load default profile {path}: {exc}")

    def _set_telescope_profile(self, path: Path):
        self.telescope_profile = load_profile(path)
        self.telescope_profile_path = path
        name = self.telescope_profile.get("name") or path.stem
        self.telescope_status.setText(f"Loaded: {name}")
        self.telescope_status.setStyleSheet(f"color: {ACCENT_PASTEL_GREEN};")
        logger.info(f"astroreduce: telescope profile set to {path}")
        self.telescopeProfileChanged.emit(self.telescope_profile)
