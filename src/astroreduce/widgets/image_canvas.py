"""Main image display: pans/zooms like fitsedit's canvas.

Large-image performance trick: crop to the visible viewport and reduce
toward display resolution BEFORE the stretch/colormap work. When zoomed out
the image is reduced by N x N block averaging (not by keeping every Nth
pixel, which aliases column patterns and noise into stripes). The reduced
image is cached per factor, so panning at a given zoom costs nothing extra.
"""

import warnings

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import QWidget

from ..colormaps import COLORMAP_LUTS
from ..imagedata import STF, STRETCHES, mtf

ZOOM_STEP = 1.25
ZOOM_MULT_MIN = 1.0
ZOOM_MULT_MAX = 40.0


class ImageCanvas(QWidget):
    """Emits cursorMoved(ix, iy) in image pixel coordinates on hover, and
    cursorLeft() when the mouse leaves the widget."""

    cursorMoved = Signal(float, float)
    cursorLeft = Signal()
    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(200, 200)
        self.setStyleSheet("background-color: black;")

        self._data: np.ndarray | None = None
        self.lowcut = 0.0
        self.highcut = 1.0
        self.stretch_name = STF
        self.midtone = 0.5  # midtone balance for the STF stretch
        self.colormap_name = "Grayscale"
        self.lut = COLORMAP_LUTS["Grayscale"]  # active (possibly inverted / per-image) table

        self.fit_zoom = 1.0
        self.zoom_mult = 1.0
        self.view_cx = 0.0
        self.view_cy = 0.0

        self._pan_drag = None  # (start_wx, start_wy, orig_view_cx, orig_view_cy)
        self._backing_rgb = None  # keeps the last rendered array's memory alive
        self._reduced: dict[int, np.ndarray] = {}  # block-averaged copies by factor

    # ------------------------------------------------------------ data

    def set_data(self, data, lowcut: float = 0.0, highcut: float = 1.0):
        self._data = data
        self._reduced.clear()
        self.lowcut = lowcut
        self.highcut = highcut
        if data is not None:
            self.reset_view()
        else:
            self.update()

    def replace_data(self, data, scale: float = 1.0):
        """Swap in a re-sampled version of the same image (smoothed/binned)
        without losing the view: `scale` converts old pixel coordinates to
        new ones (1/3 when binning 3x3, 3 when unbinning), so the same part
        of the sky stays centred at the same on-screen size."""
        self._data = data
        self._reduced.clear()
        self.view_cx *= scale
        self.view_cy *= scale
        if data is not None:
            self.fit_zoom = self._compute_fit_zoom()
        self.update()

    def has_data(self) -> bool:
        return self._data is not None

    @property
    def zoom(self) -> float:
        return self.fit_zoom * self.zoom_mult

    def reset_view(self):
        if self._data is not None:
            ny, nx = self._data.shape
            self.view_cx, self.view_cy = nx / 2, ny / 2
            self.fit_zoom = self._compute_fit_zoom()
        self.zoom_mult = 1.0
        self.zoomChanged.emit(self.zoom_mult)
        self.update()

    def zoom_in(self):
        self._zoom_at(self.width() / 2, self.height() / 2, ZOOM_STEP)

    def zoom_out(self):
        self._zoom_at(self.width() / 2, self.height() / 2, 1 / ZOOM_STEP)

    def _compute_fit_zoom(self) -> float:
        if self._data is None or self.width() <= 1 or self.height() <= 1:
            return 1.0
        ny, nx = self._data.shape
        return min(self.width() / nx, self.height() / ny) or 1.0

    # ------------------------------------------------------- coordinate math

    def img_to_widget(self, ix: float, iy: float) -> tuple[float, float]:
        wx = self.width() / 2 + (ix - self.view_cx) * self.zoom
        wy = self.height() / 2 + (iy - self.view_cy) * self.zoom
        return wx, wy

    def widget_to_img(self, wx: float, wy: float) -> tuple[float, float]:
        ix = self.view_cx + (wx - self.width() / 2) / self.zoom
        iy = self.view_cy + (wy - self.height() / 2) / self.zoom
        return ix, iy

    # ------------------------------------------------------------ rendering

    def _scale_and_color(self, norm: np.ndarray) -> np.ndarray:
        if self.stretch_name == STF:
            stretched = mtf(self.midtone, norm)
        else:
            stretched = np.clip(np.asarray(STRETCHES[self.stretch_name](norm)), 0.0, 1.0)
        gray = (stretched * 255).astype(np.uint8)
        return self.lut[gray]

    def _reduced_data(self, factor: int) -> np.ndarray:
        """The image averaged over factor x factor blocks (NaN-aware, so a
        single bad pixel doesn't blank its block). Remainder rows/columns
        at the top/right are dropped - less than one screen pixel."""
        reduced = self._reduced.get(factor)
        if reduced is None:
            data = self._data
            ny, nx = data.shape
            my, mx = ny - ny % factor, nx - nx % factor
            blocks = data[:my, :mx].reshape(my // factor, factor, mx // factor, factor)
            if np.isfinite(data).all():
                reduced = blocks.mean(axis=(1, 3), dtype=np.float64)
            else:
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    reduced = np.nanmean(blocks, axis=(1, 3))
            if len(self._reduced) >= 4:  # zoom levels: keep a few, drop the oldest
                self._reduced.pop(next(iter(self._reduced)))
            self._reduced[factor] = reduced
        return reduced

    def resizeEvent(self, event):
        if self._data is not None:
            self.fit_zoom = self._compute_fit_zoom()
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self._data is None or self.width() <= 1:
            painter.end()
            return

        data = self._data
        ny, nx = data.shape
        ix0, iy0 = self.widget_to_img(0, 0)
        ix1, iy1 = self.widget_to_img(self.width(), self.height())
        x0 = max(int(np.floor(min(ix0, ix1))), 0)
        x1 = min(int(np.ceil(max(ix0, ix1))), nx)
        y0 = max(int(np.floor(min(iy0, iy1))), 0)
        y1 = min(int(np.ceil(max(iy0, iy1))), ny)
        if x1 <= x0 or y1 <= y0:
            painter.end()
            return

        # Reduction factor: the largest N that still leaves at least one
        # source pixel per screen pixel, so Qt only ever scales down by < 2x.
        factor = max(int(1.0 / self.zoom), 1) if self.zoom < 1 else 1
        if factor > 1:
            reduced = self._reduced_data(factor)
            rx0, ry0 = x0 // factor, y0 // factor
            rx1 = min(-(-x1 // factor), reduced.shape[1])
            ry1 = min(-(-y1 // factor), reduced.shape[0])
            if rx1 <= rx0 or ry1 <= ry0:
                painter.end()
                return
            crop = reduced[ry0:ry1, rx0:rx1]
            x0, y0 = rx0 * factor, ry0 * factor
            x1, y1 = rx1 * factor, ry1 * factor
        else:
            crop = data[y0:y1, x0:x1]

        disp_w = max(int(round((x1 - x0) * self.zoom)), 1)
        disp_h = max(int(round((y1 - y0) * self.zoom)), 1)

        span = max(self.highcut - self.lowcut, 1e-12)
        norm = np.clip((crop - self.lowcut) / span, 0, 1)
        norm = np.nan_to_num(norm, nan=0.0)
        rgb = np.ascontiguousarray(self._scale_and_color(norm))
        self._backing_rgb = rgb  # keep alive - QImage below doesn't copy the buffer

        h, w, _ = rgb.shape
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            disp_w,
            disp_h,
            Qt.IgnoreAspectRatio,
            Qt.FastTransformation if self.zoom >= 1 else Qt.SmoothTransformation,
        )

        wx0, wy0 = self.img_to_widget(x0, y0)
        painter.drawPixmap(int(round(wx0)), int(round(wy0)), pixmap)
        painter.end()

    # ---------------------------------------------------------------- input

    def mouseMoveEvent(self, event: QMouseEvent):
        pos = event.position()
        if self._pan_drag is not None:
            sx, sy, ocx, ocy = self._pan_drag
            self.view_cx = ocx - (pos.x() - sx) / self.zoom
            self.view_cy = ocy - (pos.y() - sy) / self.zoom
            self.update()
        if self._data is not None:
            ix, iy = self.widget_to_img(pos.x(), pos.y())
            self.cursorMoved.emit(ix, iy)

    def leaveEvent(self, event):
        self.cursorLeft.emit()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MiddleButton, Qt.LeftButton):
            pos = event.position()
            self._pan_drag = (pos.x(), pos.y(), self.view_cx, self.view_cy)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._pan_drag = None

    def mouseDoubleClickEvent(self, event: QMouseEvent):
        """Double left click: back to the fitted, centred view."""
        if event.button() == Qt.LeftButton and self._data is not None:
            self._pan_drag = None
            self.reset_view()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent):
        if self._data is None:
            return
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1 / ZOOM_STEP
        pos = event.position()
        self._zoom_at(pos.x(), pos.y(), factor)

    def _zoom_at(self, wx: float, wy: float, factor: float):
        new_mult = max(min(self.zoom_mult * factor, ZOOM_MULT_MAX), ZOOM_MULT_MIN)
        if new_mult == self.zoom_mult:
            return
        ix, iy = self.widget_to_img(wx, wy)
        self.zoom_mult = new_mult
        new_ix, new_iy = self.widget_to_img(wx, wy)
        self.view_cx += ix - new_ix
        self.view_cy += iy - new_iy
        self.zoomChanged.emit(self.zoom_mult)
        self.update()
