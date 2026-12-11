"""Console header strip: logotype, period racing stripes, a status lamp and
a UTC clock. The lamp: standby teal, running green (blinking), paused amber,
anything else (e.g. updating database) orange."""

from datetime import datetime, timezone

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import QWidget

from ..theme import AMBER, BG_DEEP, BORDER, CREAM, GO, ORANGE, TEAL, TEXT_DIM, app_icon, display_font, mono_font

STRIPES = [ORANGE, AMBER, CREAM]

STANDBY, RUNNING, PAUSED = "standby", "running", "paused"
LAMP_COLORS = {STANDBY: TEAL, RUNNING: GO, PAUSED: AMBER}


class Banner(QWidget):
    def __init__(self, title: str = "astroreduce", subtitle: str = "image reduction control", parent=None):
        super().__init__(parent)
        self.title = title
        self.subtitle = subtitle
        self.status = "standby"
        self.setFixedHeight(40)
        self._title_font = display_font(15, bold=True, spacing=5)
        self._sub_font = display_font(8.5, spacing=2.5)
        self._clock_font = mono_font(11)
        self._icon = app_icon()
        self._blink_on = True
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(500)

    def _tick(self):
        self._blink_on = not self._blink_on
        self.update()

    def lamp_color(self) -> str:
        return LAMP_COLORS.get(self.status.lower(), ORANGE)

    def set_status(self, text: str):
        self.status = text
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(BG_DEEP))
        p.setPen(QColor(BORDER))
        p.drawLine(0, h - 1, w, h - 1)

        # badge + logotype
        icon_size = h - 8
        self._icon.paint(p, 10, 4, icon_size, icon_size)
        left = 10 + icon_size + 10
        p.setFont(self._title_font)
        p.setPen(QColor(CREAM))
        title_rect = QRectF(left, 0, 400, h)
        p.drawText(title_rect, Qt.AlignVCenter | Qt.AlignLeft, self.title)
        title_w = p.fontMetrics().horizontalAdvance(self.title.upper()) + left

        # slanted stripes after the logotype
        x = title_w + 10
        for color in STRIPES:
            poly = QPolygonF(
                [QPointF(x + 10, 6), QPointF(x + 20, 6), QPointF(x + 10, h - 6), QPointF(x, h - 6)]
            )
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(color))
            p.drawPolygon(poly)
            x += 13

        p.setFont(self._sub_font)
        p.setPen(QColor(TEXT_DIM))
        p.drawText(QRectF(x + 14, 0, 320, h), Qt.AlignVCenter | Qt.AlignLeft, self.subtitle)

        # right: status lamp + UTC clock
        now = datetime.now(timezone.utc)
        clock = f"UTC {now:%Y-%m-%d  %H:%M:%S}"
        p.setFont(self._clock_font)
        clock_w = p.fontMetrics().horizontalAdvance(clock)
        p.setPen(QColor(AMBER))
        p.drawText(QRectF(w - clock_w - 16, 0, clock_w, h), Qt.AlignVCenter | Qt.AlignRight, clock)

        p.setFont(self._sub_font)
        status_w = p.fontMetrics().horizontalAdvance(self.status.upper()) + 6
        sx = w - clock_w - 16 - 28 - status_w
        lamp = QColor(self.lamp_color())
        p.setPen(lamp)
        p.drawText(QRectF(sx, 0, status_w, h), Qt.AlignVCenter | Qt.AlignLeft, self.status)
        p.setPen(Qt.NoPen)
        if self.status.lower() == RUNNING and not self._blink_on:
            lamp = lamp.darker(260)  # blinking while the pipeline runs
        p.setBrush(lamp)
        p.drawEllipse(QPointF(sx - 10, h / 2), 4, 4)
        p.end()
