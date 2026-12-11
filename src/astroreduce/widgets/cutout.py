"""31x31 pixel magnifier, rendered through the same stretch+colormap pipeline
as the main image canvas so it stays visually consistent with it - ported
from fitsedit's render_magnifier()."""

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from ..colormaps import COLORMAP_LUTS
from ..imagedata import STF, STRETCHES, mtf
from ..theme import ACCENT_GREEN, BG_TERTIARY, BORDER

CUTOUT_SIZE = 31
BLOCK = 6
DISPLAY_SIZE = CUTOUT_SIZE * BLOCK


class CutoutWidget(QFrame):
    """Shows a zoomed-in 31x31 pixel cutout around the cursor/selection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")

        self.stretch_name = STF
        self.midtone = 0.5  # midtone balance for the STF stretch
        self.colormap_name = "Grayscale"
        self.lut = COLORMAP_LUTS["Grayscale"]  # active (possibly inverted / per-image) table

        self._image_label = QLabel()
        self._image_label.setFixedSize(DISPLAY_SIZE, DISPLAY_SIZE)
        self._image_label.setAlignment(Qt.AlignCenter)
        self._image_label.setStyleSheet(
            f"background-color: {BG_TERTIARY}; border: 1px solid {BORDER}; border-radius: 4px;"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(self._image_label, alignment=Qt.AlignCenter)

        self.clear()

    def clear(self):
        self._image_label.setText("no data")
        self._image_label.setPixmap(QPixmap())

    def _scale_and_color(self, norm: np.ndarray) -> np.ndarray:
        if self.stretch_name == STF:
            stretched = mtf(self.midtone, norm)
        else:
            stretched = np.clip(np.asarray(STRETCHES[self.stretch_name](norm)), 0.0, 1.0)
        gray = (stretched * 255).astype(np.uint8)
        return self.lut[gray]

    def set_cutout(self, data: np.ndarray, lowcut: float = None, highcut: float = None):
        """Displays a (31, 31) array. NaN entries (out-of-bounds edges near the
        image border) render as a dim gray rather than black, matching the
        magnifier convention this was ported from."""
        if data is None:
            self.clear()
            return
        if data.shape != (CUTOUT_SIZE, CUTOUT_SIZE):
            raise ValueError(f"expected a ({CUTOUT_SIZE}, {CUTOUT_SIZE}) cutout, got {data.shape}")

        if lowcut is None or highcut is None:
            finite = data[np.isfinite(data)]
            lowcut, highcut = (np.percentile(finite, [1, 99]) if finite.size else (0.0, 1.0))

        span = max(highcut - lowcut, 1e-12)
        norm = np.clip((data - lowcut) / span, 0, 1)
        norm = np.where(np.isnan(data), 0.12, norm)
        rgb = np.ascontiguousarray(self._scale_and_color(norm))

        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            DISPLAY_SIZE, DISPLAY_SIZE, Qt.KeepAspectRatio, Qt.FastTransformation
        )

        # Highlight the exact cursor pixel (the cutout's center cell).
        painter = QPainter(pixmap)
        pen = QPen(QColor(ACCENT_GREEN))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        center = CUTOUT_SIZE // 2
        painter.drawRect(center * BLOCK, center * BLOCK, BLOCK - 1, BLOCK - 1)
        painter.end()

        self._image_label.setPixmap(pixmap)
