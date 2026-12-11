"""Small histogram with draggable lo/hi cut handles and numeric entry boxes -
ported from fitsedit's manual cuts dialog, but inline in the sidebar instead
of a separate window.

Two range modes, toggled by a button:
- "Full": bars are binned once over the whole image's value range and never
  re-binned afterward - only the handle positions move, so dragging never
  makes the bars themselves jump around underneath the cursor.
- "Current": bars re-bin to the active [lowcut, highcut] window (padded with
  a margin on each side - see _padded_range) whenever a drag ends or the cuts
  change another way, i.e. the histogram "zooms in" as you narrow the
  selection. This mode samples down to SAMPLE_TARGET points first (same
  trick fitsedit's own manual-cuts dialog uses) so re-binning stays fast on
  large images.

Dragging only commits (rebinning, if in "current" mode, and notifying
listeners via cutsChanged) on mouse release - the handle position itself
still moves live for visual feedback, but the underlying bars and coordinate
range don't change mid-drag. That's also why "current" mode pads its rebinned
range beyond the exact [lowcut, highcut] window: without slack, the very next
drag would start with both handles already pinned to the plot's edges, with
nowhere to move outward to widen the selection back out.
"""

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QDoubleSpinBox, QFrame, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from ..theme import ACCENT_BLUE, ACCENT_GREEN, ACCENT_PINK, BG_TERTIARY, BORDER, TEXT_SECONDARY

HEIGHT = 110
LEFT_MARGIN = 34
BOTTOM_MARGIN = 16
TOP_MARGIN = 6
RIGHT_MARGIN = 6
HANDLE_GRAB_PX = 8
SAMPLE_TARGET = 500_000


def _sci_label(value: float) -> str:
    """Scientific notation without zero-padding, e.g. 743 -> '7E+2', 0 -> '0'."""
    if value <= 0:
        return "0"
    mantissa, exp = f"{value:.0e}".split("e")
    return f"{mantissa}E{int(exp):+d}"


def _value_label(value: float) -> str:
    return f"{value:.3g}"


def _sample_finite(data: np.ndarray, target: int = SAMPLE_TARGET) -> np.ndarray:
    finite = data[np.isfinite(data)]
    if finite.size > target:
        idx = np.random.default_rng(0).choice(finite.size, size=target, replace=False)
        finite = finite[idx]
    return finite


def _padded_range(lowcut: float, highcut: float, pad_frac: float = 0.25) -> tuple[float, float]:
    """Widens [lowcut, highcut] by pad_frac on each side, so "current" mode's
    rebinned range always has slack for the handles to drag back outward."""
    span = highcut - lowcut
    if span <= 0:
        span = max(abs(highcut), abs(lowcut), 1.0) * 0.1
    pad = span * pad_frac
    return lowcut - pad, highcut + pad


class _HistogramCanvas(QWidget):
    cutsDragged = Signal(float, float)  # emitted once, on mouse release, with the final values

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(HEIGHT)
        self.setMouseTracking(True)
        self._counts = None
        self._edges = None
        self._range_lo = 0.0
        self._range_hi = 1.0
        self._lowcut = 0.0
        self._highcut = 1.0
        self._dragging = None  # "lo" | "hi" | None
        self._font = QFont()
        self._font.setPointSize(8)

    def set_data(self, counts, edges):
        self._counts = counts
        self._edges = edges
        if edges is not None and len(edges) >= 2:
            self._range_lo = float(edges[0])
            self._range_hi = float(edges[-1])
        self.update()

    def set_cuts(self, lowcut: float, highcut: float):
        self._lowcut = lowcut
        self._highcut = highcut
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(
            LEFT_MARGIN,
            TOP_MARGIN,
            self.width() - LEFT_MARGIN - RIGHT_MARGIN,
            self.height() - TOP_MARGIN - BOTTOM_MARGIN,
        )

    def _value_to_x(self, value: float, plot_rect: QRectF) -> float:
        span = self._range_hi - self._range_lo
        if span <= 0:
            return plot_rect.left()
        frac = min(max((value - self._range_lo) / span, 0.0), 1.0)
        return plot_rect.left() + frac * plot_rect.width()

    def _x_to_value(self, x: float, plot_rect: QRectF) -> float:
        span = self._range_hi - self._range_lo
        frac = min(max((x - plot_rect.left()) / max(plot_rect.width(), 1), 0.0), 1.0)
        return self._range_lo + frac * span

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setFont(self._font)

        plot_rect = self._plot_rect()
        painter.setPen(QPen(QColor(BORDER), 1))
        painter.setBrush(QColor(BG_TERTIARY))
        painter.drawRoundedRect(plot_rect.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)

        if self._counts is None or len(self._counts) == 0 or self._counts.max() <= 0:
            painter.end()
            return

        counts = self._counts
        edges = self._edges
        n = len(counts)
        max_count = int(counts.max())
        bar_w = plot_rect.width() / n

        lo_x = self._value_to_x(self._lowcut, plot_rect)
        hi_x = self._value_to_x(self._highcut, plot_rect)

        # Shade the currently selected [lowcut, highcut] region.
        shade = QColor(ACCENT_BLUE)
        shade.setAlpha(45)
        painter.setPen(Qt.NoPen)
        painter.setBrush(shade)
        painter.drawRect(QRectF(lo_x, plot_rect.top(), hi_x - lo_x, plot_rect.height()))

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(ACCENT_BLUE))
        for i, count in enumerate(counts):
            bar_h = (count / max_count) * plot_rect.height()
            x = plot_rect.left() + i * bar_w
            y = plot_rect.bottom() - bar_h
            painter.drawRect(QRectF(x, y, max(bar_w - 1, 1), bar_h))

        # Y-axis ticks/labels: 0, half, max - in scientific notation.
        painter.setPen(QColor(TEXT_SECONDARY))
        for frac in (0.0, 0.5, 1.0):
            value = frac * max_count
            y = plot_rect.bottom() - frac * plot_rect.height()
            painter.drawLine(plot_rect.left() - 3, y, plot_rect.left(), y)
            label = _sci_label(value)
            text_rect = QRectF(0, y - 7, LEFT_MARGIN - 6, 14)
            painter.drawText(text_rect, Qt.AlignRight | Qt.AlignVCenter, label)

        # X-axis ticks/labels: low edge, middle, high edge of the fixed bar range.
        if edges is not None and len(edges) >= 2:
            label_w = 64
            for frac, edge in ((0.0, edges[0]), (0.5, edges[len(edges) // 2]), (1.0, edges[-1])):
                x = plot_rect.left() + frac * plot_rect.width()
                painter.drawLine(x, plot_rect.bottom(), x, plot_rect.bottom() + 3)
                if frac == 0.0:
                    text_rect = QRectF(x, plot_rect.bottom() + 4, label_w, BOTTOM_MARGIN - 2)
                    align = Qt.AlignLeft
                elif frac == 1.0:
                    text_rect = QRectF(x - label_w, plot_rect.bottom() + 4, label_w, BOTTOM_MARGIN - 2)
                    align = Qt.AlignRight
                else:
                    text_rect = QRectF(x - label_w / 2, plot_rect.bottom() + 4, label_w, BOTTOM_MARGIN - 2)
                    align = Qt.AlignHCenter
                painter.drawText(text_rect, align | Qt.AlignTop, _value_label(edge))

        # Draggable lo/hi cut handles, drawn last so they stay on top.
        for x, color in ((lo_x, ACCENT_PINK), (hi_x, ACCENT_GREEN)):
            pen = QPen(QColor(color))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.drawLine(x, plot_rect.top(), x, plot_rect.bottom())

        painter.end()

    def _handle_at(self, x: float, plot_rect: QRectF):
        lo_x = self._value_to_x(self._lowcut, plot_rect)
        hi_x = self._value_to_x(self._highcut, plot_rect)
        if abs(x - lo_x) <= abs(x - hi_x):
            return "lo" if abs(x - lo_x) <= HANDLE_GRAB_PX else None
        return "hi" if abs(x - hi_x) <= HANDLE_GRAB_PX else None

    def mousePressEvent(self, event):
        handle = self._handle_at(event.position().x(), self._plot_rect())
        if handle is not None:
            self._dragging = handle

    def mouseMoveEvent(self, event):
        if self._dragging is None:
            return
        value = self._x_to_value(event.position().x(), self._plot_rect())
        if self._dragging == "lo":
            self._lowcut = min(value, self._highcut)
        else:
            self._highcut = max(value, self._lowcut)
        self.update()  # move the handle line live; bars/range only update on release

    def mouseReleaseEvent(self, event):
        if self._dragging is not None:
            self._dragging = None
            self.cutsDragged.emit(self._lowcut, self._highcut)


class HistogramWidget(QFrame):
    """Small histogram of the image's values, doubling as a manual-cuts
    control: draggable lo/hi handles, numeric entry boxes, and a reset button."""

    cutsChanged = Signal(float, float)  # emitted whenever the user drags or types new cuts
    resetRequested = Signal()

    def __init__(self, parent=None, bins: int = 24):
        super().__init__(parent)
        self.setObjectName("panel")
        self._bins = bins
        self._syncing = False  # guards against feedback loops while programmatically updating
        self._data = None
        self._full_range = None
        self._mode = "full"  # "full" | "current"

        self._canvas = _HistogramCanvas()
        self._canvas.cutsDragged.connect(self._on_canvas_dragged)

        self.low_spin = QDoubleSpinBox()
        self.low_spin.setRange(-1e12, 1e12)
        self.low_spin.setDecimals(4)
        self.low_spin.valueChanged.connect(self._on_spin_changed)

        self.high_spin = QDoubleSpinBox()
        self.high_spin.setRange(-1e12, 1e12)
        self.high_spin.setDecimals(4)
        self.high_spin.valueChanged.connect(self._on_spin_changed)

        self.mode_btn = QPushButton("Full Range")
        self.mode_btn.setCheckable(True)
        self.mode_btn.clicked.connect(self._on_mode_toggled)

        reset_btn = QPushButton("Reset Cuts")
        reset_btn.clicked.connect(self.resetRequested.emit)

        spin_row = QHBoxLayout()
        spin_row.addWidget(self.low_spin)
        spin_row.addWidget(self.high_spin)

        button_row = QHBoxLayout()
        button_row.addWidget(self.mode_btn)
        button_row.addWidget(reset_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        layout.addWidget(self._canvas)
        layout.addLayout(spin_row)
        layout.addLayout(button_row)

    def clear(self):
        self._data = None
        self._full_range = None
        self._canvas.set_data(None, None)

    def set_data(self, data: np.ndarray, value_range: tuple[float, float] | None = None):
        """Call once per image load. Stores the full data reference (needed
        to rebin on a mode toggle or Reset) and bins the initial bars
        according to the current mode, then initializes the cut handles to
        value_range."""
        if data is None:
            self.clear()
            return
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            self.clear()
            return
        self._data = data
        self._full_range = (float(finite.min()), float(finite.max()))
        self._rebin(self._full_range if self._mode == "full" else value_range)
        if value_range is not None:
            self._sync_cut_widgets(*value_range)

    def _rebin(self, value_range: tuple[float, float] | None):
        """Recomputes the histogram bars. In "current" mode this samples down
        to SAMPLE_TARGET points and pads the range beyond the exact cuts
        (see _padded_range) so there's room to drag the handles back out."""
        if self._data is None:
            self._canvas.set_data(None, None)
            return
        has_range = value_range is not None and value_range[1] > value_range[0]
        if self._mode == "current":
            finite = _sample_finite(self._data)
            bin_range = _padded_range(*value_range) if has_range else None
        else:
            finite = self._data[np.isfinite(self._data)]
            bin_range = value_range if has_range else None
        if finite.size == 0:
            self._canvas.set_data(None, None)
            return
        if bin_range is not None:
            counts, edges = np.histogram(finite, bins=self._bins, range=bin_range)
        else:
            counts, edges = np.histogram(finite, bins=self._bins)
        self._canvas.set_data(counts, edges)

    def set_cuts(self, lowcut: float, highcut: float):
        """Programmatic update of the handle/spinbox positions - does not
        emit cutsChanged, so callers can sync this widget without feedback
        loops. Re-bins the bars too when in "current" mode."""
        if self._mode == "current":
            self._rebin((lowcut, highcut))
        self._canvas.set_cuts(lowcut, highcut)
        self._sync_cut_widgets(lowcut, highcut)

    def _sync_cut_widgets(self, lowcut: float, highcut: float):
        self._syncing = True
        self._canvas.set_cuts(lowcut, highcut)
        self.low_spin.setValue(lowcut)
        self.high_spin.setValue(highcut)
        self._syncing = False

    def _on_mode_toggled(self):
        self._mode = "current" if self.mode_btn.isChecked() else "full"
        self.mode_btn.setText("Current Range" if self._mode == "current" else "Full Range")
        lowcut, highcut = self.low_spin.value(), self.high_spin.value()
        self._rebin(self._full_range if self._mode == "full" else (lowcut, highcut))
        self._canvas.set_cuts(lowcut, highcut)

    def _on_canvas_dragged(self, lowcut: float, highcut: float):
        self._syncing = True
        self.low_spin.setValue(lowcut)
        self.high_spin.setValue(highcut)
        self._syncing = False
        self.cutsChanged.emit(lowcut, highcut)

    def _on_spin_changed(self, _value: float):
        if self._syncing:
            return
        lowcut, highcut = self.low_spin.value(), self.high_spin.value()
        self._canvas.set_cuts(lowcut, highcut)
        self.cutsChanged.emit(lowcut, highcut)
