from PySide6.QtWidgets import QFrame, QGridLayout, QLabel

PLACEHOLDER = "—"  # em dash


class PixelInfoWidget(QFrame):
    """Shows X/Y, RA/Dec (when a WCS is present), and the pixel value at the cursor."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")

        self._x_value = QLabel(PLACEHOLDER)
        self._y_value = QLabel(PLACEHOLDER)
        self._ra_value = QLabel(PLACEHOLDER)
        self._dec_value = QLabel(PLACEHOLDER)
        self._value_value = QLabel(PLACEHOLDER)
        for label in (self._x_value, self._y_value, self._ra_value, self._dec_value, self._value_value):
            label.setObjectName("fieldValue")

        grid = QGridLayout(self)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)

        def name_label(text):
            label = QLabel(text)
            label.setObjectName("panelTitle")
            return label

        # X above Y; RA above DEC, beside them - keeps the panel compact.
        grid.addWidget(name_label("X"), 0, 0)
        grid.addWidget(self._x_value, 0, 1)
        grid.addWidget(name_label("RA"), 0, 2)
        grid.addWidget(self._ra_value, 0, 3)

        grid.addWidget(name_label("Y"), 1, 0)
        grid.addWidget(self._y_value, 1, 1)
        grid.addWidget(name_label("Dec"), 1, 2)
        grid.addWidget(self._dec_value, 1, 3)

        grid.addWidget(name_label("Value"), 2, 0)
        grid.addWidget(self._value_value, 2, 1, 1, 3)

    def clear(self):
        self.update_info()

    def update_info(self, x=None, y=None, ra=None, dec=None, value=None):
        """x/y: pixel coordinates (int-ish). ra/dec: pre-formatted sexagesimal
        strings (or None if there's no WCS / the point is off-image). value:
        the raw pixel value, formatted to 4 significant figures."""
        self._x_value.setText(f"{x}" if x is not None else PLACEHOLDER)
        self._y_value.setText(f"{y}" if y is not None else PLACEHOLDER)
        self._ra_value.setText(ra if ra is not None else PLACEHOLDER)
        self._dec_value.setText(dec if dec is not None else PLACEHOLDER)
        self._value_value.setText(f"{value:.4g}" if value is not None else PLACEHOLDER)
