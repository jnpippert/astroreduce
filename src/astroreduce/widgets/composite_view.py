"""The Color Composite preview: zoom (scroll wheel), pan (drag) and fit
(double-click), like the main image canvas.

Zoomed out it shows the binned preview (composite.binned, up to 1600 px).
Once that would be blown up, the visible part (plus a margin, for small
pans) is rendered again from the full images (composite.cutout, through the
dialog's renderer) a moment after zooming or panning stops, down to single
image pixels. Until then the blown-up preview stands in."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

ZOOM_STEP = 1.25
ZOOM_MAX = 8.0  # screen pixels per image pixel
ZOOM_MULT_MIN_TOP = 4.0  # small images: still this far past fit
DETAIL_FROM = 1.25  # render from the full images once a preview pixel covers more screen pixels than this
DETAIL_DELAY = 150  # ms after the last zoom/pan
DETAIL_MARGIN = 0.2  # of the view, on each side


class CompositeView(QWidget):
    """Image coordinates: full-image pixels, x to the right, y down from the
    top row as shown (north up). zoomChanged(zoom): screen pixels per image pixel."""

    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.placeholder = "Load three images to see the composite."
        self._shape: tuple[int, int] | None = None  # (ny, nx) of the full image
        self._preview: QImage | None = None
        self._preview_rect: QRectF | None = None  # the part of the image the preview covers
        self._renderer = None  # (x0, y0, x1, y1, factor) -> QImage
        self.detail: tuple[QImage, QRectF, int] | None = None  # image, where, factor
        self.mult = 1.0  # zoom relative to fit
        self.cx = self.cy = 0.0  # view centre
        self._drag = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DETAIL_DELAY)
        self._timer.timeout.connect(self.render_detail)

    # ---------------------------------------------------------------- data

    def set_image(self, shape, preview: QImage, preview_rect: QRectF, renderer, reset: bool = False):
        """A new preview (settings changed: the view stays; reset or another
        image size: fitted)."""
        reset = reset or tuple(shape) != self._shape
        self._shape = tuple(shape)
        self._preview, self._preview_rect, self._renderer = preview, QRectF(preview_rect), renderer
        self.detail = None  # other colours now
        if reset:
            self.reset_view()
        elif self.needs_detail():
            self._timer.stop()
            self.render_detail()  # at once: no blown-up preview in between
        else:
            self.update()

    def clear(self, text: str | None = None):
        self._shape = self._preview = self._preview_rect = self._renderer = self.detail = None
        if text is not None:
            self.placeholder = text
        self._timer.stop()
        self.update()

    # ---------------------------------------------------------------- view

    @property
    def fit(self) -> float:
        if self._shape is None or self.width() <= 1 or self.height() <= 1:
            return 1.0
        ny, nx = self._shape
        return min(self.width() / nx, self.height() / ny) or 1.0

    @property
    def zoom(self) -> float:
        return self.fit * self.mult

    def reset_view(self):
        if self._shape is not None:
            ny, nx = self._shape
            self.cx, self.cy = nx / 2, ny / 2
        self.mult = 1.0
        self.zoomChanged.emit(self.zoom)
        self._schedule()
        self.update()

    def zoom_at(self, wx: float, wy: float, factor: float):
        top = max(ZOOM_MULT_MIN_TOP, ZOOM_MAX / self.fit)
        mult = min(max(self.mult * factor, 1.0), top)
        if mult == self.mult:
            return
        ix, iy = self.widget_to_img(wx, wy)
        self.mult = mult
        nx_, ny_ = self.widget_to_img(wx, wy)
        self.cx += ix - nx_
        self.cy += iy - ny_
        self.zoomChanged.emit(self.zoom)
        self._schedule()
        self.update()

    def widget_to_img(self, wx: float, wy: float) -> tuple[float, float]:
        return self.cx + (wx - self.width() / 2) / self.zoom, self.cy + (wy - self.height() / 2) / self.zoom

    def img_to_widget(self, ix: float, iy: float) -> tuple[float, float]:
        return self.width() / 2 + (ix - self.cx) * self.zoom, self.height() / 2 + (iy - self.cy) * self.zoom

    # -------------------------------------------------------------- detail

    def needs_detail(self) -> bool:
        if self._preview is None or self._renderer is None or self._preview.width() == 0:
            return False
        step = self._preview_rect.width() / self._preview.width()  # image pixels per preview pixel
        return self.zoom * step > DETAIL_FROM

    def _schedule(self):
        if self.needs_detail():
            self._timer.start()
        else:
            self._timer.stop()
            self.detail = None

    def render_detail(self):
        """The visible part (and a margin) from the full images, at the
        coarsest factor that still gives a pixel per screen pixel."""
        if not self.needs_detail():
            self.detail = None
            self.update()
            return
        ny, nx = self._shape
        factor = max(1, int(1 / self.zoom))
        ax, ay = self.widget_to_img(0, 0)
        bx, by = self.widget_to_img(self.width(), self.height())
        mx, my = (bx - ax) * DETAIL_MARGIN, (by - ay) * DETAIL_MARGIN
        x0 = max(0, math.floor((ax - mx) / factor) * factor)
        y0 = max(0, math.floor((ay - my) / factor) * factor)
        x1 = x0 + (min(nx, math.ceil(bx + mx)) - x0) // factor * factor
        y1 = y0 + (min(ny, math.ceil(by + my)) - y0) // factor * factor
        if x1 <= x0 or y1 <= y0:
            return
        image = self._renderer(x0, y0, x1, y1, factor)
        if image is None or image.isNull():
            return
        self.detail = (image, QRectF(x0, y0, x1 - x0, y1 - y0), factor)
        self.update()

    # ------------------------------------------------------------- painting

    def _draw(self, painter: QPainter, image: QImage, where: QRectF):
        """The visible part of an image that covers `where` (image coordinates)."""
        ax, ay = self.widget_to_img(0, 0)
        bx, by = self.widget_to_img(self.width(), self.height())
        visible = where.intersected(QRectF(ax, ay, bx - ax, by - ay))
        if visible.isEmpty():
            return
        sx, sy = image.width() / where.width(), image.height() / where.height()
        source = QRectF((visible.x() - where.x()) * sx, (visible.y() - where.y()) * sy,
                        visible.width() * sx, visible.height() * sy)
        wx0, wy0 = self.img_to_widget(visible.x(), visible.y())
        target = QRectF(wx0, wy0, visible.width() * self.zoom, visible.height() * self.zoom)
        painter.drawImage(target, image, source)

    def paintEvent(self, event):  # noqa: N802 (Qt)
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self._preview is None:
            painter.setPen(self.palette().text().color())
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.placeholder)
            painter.end()
            return
        # smooth when shrinking or slightly enlarging; single image pixels as squares from 2x on
        painter.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 2)
        self._draw(painter, self._preview, self._preview_rect)
        if self.detail is not None:
            image, where, _factor = self.detail
            self._draw(painter, image, where)
        painter.end()

    def resizeEvent(self, event):  # noqa: N802 (Qt)
        super().resizeEvent(event)
        if self._shape is not None:
            self.zoomChanged.emit(self.zoom)
            self._schedule()

    # ---------------------------------------------------------------- input

    def wheelEvent(self, event):  # noqa: N802 (Qt)
        if self._preview is None:
            return
        delta = event.angleDelta().y()
        if delta:
            pos = event.position()
            self.zoom_at(pos.x(), pos.y(), ZOOM_STEP if delta > 0 else 1 / ZOOM_STEP)

    def mousePressEvent(self, event):  # noqa: N802 (Qt)
        if event.button() in (Qt.LeftButton, Qt.MiddleButton) and self._preview is not None:
            pos = event.position()
            self._drag = (pos.x(), pos.y(), self.cx, self.cy)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):  # noqa: N802 (Qt)
        if self._drag is not None:
            sx, sy, cx, cy = self._drag
            pos = event.position()
            self.cx = cx - (pos.x() - sx) / self.zoom
            self.cy = cy - (pos.y() - sy) / self.zoom
            self._schedule()
            self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802 (Qt)
        if event.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._drag = None
            self.unsetCursor()

    def mouseDoubleClickEvent(self, event):  # noqa: N802 (Qt)
        if event.button() == Qt.LeftButton and self._preview is not None:
            self._drag = None
            self.reset_view()
            return
        super().mouseDoubleClickEvent(event)
