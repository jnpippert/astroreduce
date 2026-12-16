"""File browser: an image file (PNG, JPEG, ...; e.g. SCAMP's check plots in
astrometry/) in its own window, scaled to fit it (keeping its aspect ratio)
and scaled again when the window is resized."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".bmp")
SCREEN_FRACTION = 0.85  # the largest first size of the window, of the screen


class ImageDialog(QDialog):
    """An image file, scaled to the window."""

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(f"Image · {self.path.name}")
        self.pixmap = QPixmap(str(self.path))
        if self.pixmap.isNull():
            status = "cannot read the image"
        else:
            status = f"{self.pixmap.width()} x {self.pixmap.height()} px"

        heading = QLabel(self.path.name.upper())
        heading.setObjectName("heading")
        self.status_label = QLabel(status)
        self.status_label.setObjectName("panelTitle")
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(1, 1)
        # Ignored: the label follows the window instead of growing it to the pixmap's size
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        top = QHBoxLayout()
        top.addWidget(heading)
        top.addStretch(1)
        top.addWidget(self.status_label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addLayout(top)
        layout.addWidget(self.image_label, 1)
        self.resize(*self._first_size())

    def _first_size(self) -> tuple[int, int]:
        """The image at full size, but at most SCREEN_FRACTION of the screen
        (aspect ratio kept), plus room for the heading and margins."""
        if self.pixmap.isNull():
            return 480, 200
        width, height = self.pixmap.width(), self.pixmap.height()
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            factor = min(1.0, SCREEN_FRACTION * available.width() / width,
                         SCREEN_FRACTION * available.height() / height)
            width, height = int(width * factor), int(height * factor)
        return max(width + 28, 320), max(height + 60, 200)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()

    def showEvent(self, event):
        super().showEvent(event)
        self._rescale()

    def _rescale(self):
        if self.pixmap.isNull():
            return
        size = self.image_label.size()
        if size.width() < 2 or size.height() < 2:
            return
        self.image_label.setPixmap(self.pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))
