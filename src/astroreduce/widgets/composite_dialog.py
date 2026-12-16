"""File ▸ Color Composite: three coadds (red, green, blue) as one colour
image with the Lupton asinh stretch (astroreduce.composite), with a live
preview while the black point, stretch, Q, balance and weights are set, saved
as PNG (8 bit) and TIFF (16 bit, for Photoshop). Loading (and SWarp, for
images on another grid) and saving run in a thread."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from .. import composite
from .composite_view import CompositeView

KEY = "composite/"
COLORS = ("Red", "Green", "Blue")
BALANCE_LABELS = {"noise": "Noise (neutral sky)", "none": "None (as calibrated)"}


def _qimage(rgb: np.ndarray) -> QImage:
    """RGB 0..1 (rows x columns x 3, top row first) as an 8-bit QImage (its own copy)."""
    levels = np.ascontiguousarray(composite.to_levels(rgb, 255))
    height, width, _ = levels.shape
    return QImage(levels.data, width, height, 3 * width, QImage.Format_RGB888).copy()


class _Job(QThread):
    """A function in a thread: done(result) or failed(message); message(text) on the way."""
    done = Signal(object)
    failed = Signal(str)
    message = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self._function = function

    def run(self):
        try:
            self.done.emit(self._function(self.message.emit))
        except (composite.CompositeError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))


class CompositeDialog(QDialog):
    def __init__(self, start_dir=None, parent=None, swarp: str = "swarp"):
        super().__init__(parent)
        self.setWindowTitle("Color Composite")
        self._settings = QSettings()
        self._swarp = swarp
        self._start_dir = str(start_dir or "")
        self.channels: composite.Channels | None = None
        self._blocks: list | None = None
        self._step = 1  # image pixels per preview pixel
        self._new_image = False
        self._job: _Job | None = None
        self._image: QImage | None = None
        self._loaded_text = ""
        self.saved: tuple | None = None  # (png, tif) of the last save

        heading = QLabel("COLOR COMPOSITE")
        heading.setObjectName("heading")
        intro = QLabel("Three images, red the longest wavelength. Lupton asinh stretch: one factor for all "
                       "three channels, so colours stay as they are at any brightness.")
        intro.setWordWrap(True)
        intro.setObjectName("panelTitle")

        files = QGridLayout()
        self.path_edits, self.filter_labels = [], []
        for row, color in enumerate(COLORS):
            edit = QLineEdit(self._settings.value(KEY + color.lower(), ""))
            edit.setPlaceholderText("a coadd, e.g. <run>/coadd/<run>.fits")
            browse = QPushButton("…")
            browse.setFixedWidth(32)
            browse.clicked.connect(lambda _=False, e=edit, c=color: self._browse(e, c))
            name = QLabel("")
            name.setObjectName("fieldValue")
            name.setMinimumWidth(60)
            files.addWidget(QLabel(color), row, 0)
            files.addWidget(edit, row, 1)
            files.addWidget(browse, row, 2)
            files.addWidget(name, row, 3)
            self.path_edits.append(edit)
            self.filter_labels.append(name)
        self.load_btn = QPushButton("Load")
        self.load_btn.setToolTip("The images as they are, pixel for pixel (coadds resampled onto the same grid)")
        self.align_btn = QPushButton("Load + Align")
        self.align_btn.setToolTip("Images not on the red image's grid are put onto it with SWarp")
        self.align_btn.clicked.connect(lambda _checked=False: self.load(align=True))
        self.load_btn.clicked.connect(lambda _checked=False: self.load())

        defaults = composite.Settings()
        self.balance_combo = QComboBox()
        for key in composite.BALANCES:
            self.balance_combo.addItem(BALANCE_LABELS[key], key)
        self.balance_combo.setCurrentIndex(max(0, self.balance_combo.findData(
            self._settings.value(KEY + "balance", defaults.balance))))
        self.balance_combo.setToolTip("Noise: each channel divided by its noise, the sky noise is grey. "
                                      "None: the channels as they are.")
        self.weight_spins = [self._spin(KEY + f"weight_{c.lower()}", w, 0.01, 100, 0.05, 2)
                             for c, w in zip(COLORS, defaults.weights)]
        self.black_spin = self._spin(KEY + "black", defaults.black, -50, 50, 0.25, 2)
        self.black_spin.setToolTip("Black point, in sigma of the intensity (negative: the sky noise stays visible)")
        self.stretch_spin = self._spin(KEY + "stretch", defaults.stretch, 0.5, 100000, 5, 1)
        self.stretch_spin.setToolTip("Linear up to about stretch / Q (sigma), logarithmic above")
        self.q_spin = self._spin(KEY + "q", defaults.q, 0.1, 100, 0.5, 2)
        self.q_spin.setToolTip("asinh softening: higher compresses the bright end more")

        controls = QGridLayout()
        controls.addWidget(QLabel("Balance"), 0, 0)
        controls.addWidget(self.balance_combo, 0, 1, 1, 3)
        for column, (color, spin) in enumerate(zip(COLORS, self.weight_spins)):
            controls.addWidget(QLabel(f"{color} ×"), 1, 2 * column)
            controls.addWidget(spin, 1, 2 * column + 1)
        for column, (label, spin) in enumerate((("Black (σ)", self.black_spin), ("Stretch (σ)", self.stretch_spin),
                                                ("Q", self.q_spin))):
            controls.addWidget(QLabel(label), 2, 2 * column)
            controls.addWidget(spin, 2, 2 * column + 1)
        self.balance_combo.currentIndexChanged.connect(self._changed)
        for spin in (*self.weight_spins, self.black_spin, self.stretch_spin, self.q_spin):
            spin.valueChanged.connect(self._changed)

        self.view = CompositeView()
        self.view.zoomChanged.connect(self._zoom_changed)
        self.zoom_label = QLabel("")
        self.zoom_label.setObjectName("panelTitle")
        self.zoom_label.setAlignment(Qt.AlignRight)
        hint = QLabel("scroll: zoom · drag: pan · double-click: fit")
        hint.setObjectName("panelTitle")
        view_bar = QHBoxLayout()
        view_bar.addWidget(hint)
        view_bar.addStretch(1)
        view_bar.addWidget(self.zoom_label)
        self.status_label = QLabel("")
        self.status_label.setObjectName("panelTitle")
        self.status_label.setWordWrap(True)
        self.save_btn = QPushButton("Save PNG + TIFF…")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(lambda _checked=False: self.save())  # not clicked's bool as the file

        buttons = QHBoxLayout()
        buttons.addWidget(self.load_btn)
        buttons.addWidget(self.align_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.save_btn)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addWidget(heading)
        layout.addWidget(intro)
        layout.addLayout(files)
        layout.addLayout(controls)
        layout.addLayout(buttons)
        layout.addWidget(self.view, 1)
        layout.addLayout(view_bar)
        layout.addWidget(self.status_label)
        self.resize(760, 900)

    # ------------------------------------------------------------- widgets

    def _spin(self, key: str, default: float, low: float, high: float, step: float, decimals: int):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        spin.setValue(float(self._settings.value(key, default)))
        spin.valueChanged.connect(lambda value: self._settings.setValue(key, value))
        return spin

    def _browse(self, edit: QLineEdit, color: str):
        start = edit.text() or self._settings.value(KEY + "last_dir", self._start_dir)
        path, _ = QFileDialog.getOpenFileName(self, f"{color} image", str(start), "FITS (*.fits *.fit *.fts)")
        if path:
            edit.setText(path)
            self._settings.setValue(KEY + "last_dir", str(Path(path).parent))

    def settings(self) -> composite.Settings:
        return composite.Settings(black=self.black_spin.value(), stretch=self.stretch_spin.value(),
                                  q=self.q_spin.value(), balance=self.balance_combo.currentData(),
                                  weights=tuple(s.value() for s in self.weight_spins))

    def paths(self) -> list[Path]:
        return [Path(e.text().strip()).expanduser() for e in self.path_edits]

    def busy(self) -> bool:
        return self._job is not None and self._job.isRunning()

    # ------------------------------------------------------------- loading

    def load(self, align: bool = False):
        paths = self.paths()
        missing = [f"{c.lower()} ({p})" if str(p) != "." else c.lower()
                   for c, p in zip(COLORS, paths) if str(p) == "." or not p.is_file()]
        if missing:
            self.status_label.setText("No image for " + ", ".join(missing) + ".")
            return
        for color, path in zip(COLORS, paths):
            self._settings.setValue(KEY + color.lower(), str(path))
        self.channels, self._blocks = None, None
        self.save_btn.setEnabled(False)
        self.status_label.setText("Loading …")
        swarp = self._swarp

        def work(log):
            channels = composite.load(paths, align=align, swarp=swarp, log=log)
            blocks, step = composite.binned(channels)
            return channels, blocks, step

        self._start(work, self._loaded)

    def _loaded(self, result):
        self.channels, self._blocks, self._step = result
        self._new_image = True  # the view is fitted to it
        for label, name in zip(self.filter_labels, self.channels.names):
            label.setText(str(name))
        ny, nx = self.channels.shape
        lines = [f"{nx} x {ny} px, {composite.grid_note(self.channels)}"]
        lines.append("  ·  ".join(f"{c.lower()} {n}: sky {s:.4g}, noise {sg:.4g}" for c, n, s, sg in
                                  zip(COLORS, self.channels.names, self.channels.sky, self.channels.sigma)))
        self._loaded_text = "\n".join(lines)
        self.status_label.setText(self._loaded_text)
        self.save_btn.setEnabled(True)
        self._changed()

    # ------------------------------------------------------------- preview

    def _changed(self, *_):
        if self._blocks is None or self.channels is None:
            return
        rgb = composite.preview(self._blocks, self.channels.sigma, self.settings())
        self._image = _qimage(rgb)
        ny, nx = self.channels.shape
        height, width = self._blocks[0].shape
        # the binned preview drops the last rows (the top, shown north up) and columns
        covered = QRectF(0, ny - height * self._step, width * self._step, height * self._step)
        self.view.set_image((ny, nx), self._image, covered, self._render_detail, reset=self._new_image)
        self._new_image = False

    def _render_detail(self, x0, y0, x1, y1, factor):
        """A part of the full image, for the zoomed-in view."""
        if self.channels is None:
            return None
        return _qimage(composite.cutout(self.channels, self.settings(), x0, y0, x1, y1, factor))

    def _zoom_changed(self, zoom: float):
        self.zoom_label.setText(f"{zoom * 100:.3g} %" if zoom < 1 else f"{zoom * 100:.0f} %")

    # -------------------------------------------------------------- saving

    def default_name(self) -> Path:
        first = self.channels.paths[0]
        obj = first.stem.split("_")[0] if first.stem else "composite"
        names = "".join(str(n) for n in self.channels.names)
        folder = self._settings.value(KEY + "save_dir", str(first.parent))
        return Path(folder) / f"{obj}_{names}.png"

    def save(self, out=None):
        if self.channels is None or self.busy():
            return
        if out is None:
            out, _ = QFileDialog.getSaveFileName(self, "Save the composite (PNG + TIFF)", str(self.default_name()),
                                                 "PNG (*.png)")
            if not out:
                return
        out = Path(out)
        self._settings.setValue(KEY + "save_dir", str(out.parent))
        channels, settings = self.channels, self.settings()
        self.status_label.setText(f"Saving {out.with_suffix('.png').name} and {out.with_suffix('.tif').name} …")
        self._start(lambda log: composite.make(channels, out, settings), self._saved)

    def _saved(self, paths):
        png, tif = paths
        self.saved = (png, tif)
        self.status_label.setText(f"{self._loaded_text}\nSaved {png} and {tif.name}")

    # -------------------------------------------------------------- threads

    def _start(self, function, on_done):
        self.load_btn.setEnabled(False)
        self.align_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        job = _Job(function, self)
        job.done.connect(on_done)
        job.failed.connect(lambda message: self.status_label.setText(f"Error: {message}"))
        job.message.connect(self.status_label.setText)
        job.finished.connect(self._finished)
        self._job = job
        job.start()

    def _finished(self):
        self.load_btn.setEnabled(True)
        self.align_btn.setEnabled(True)
        self.save_btn.setEnabled(self.channels is not None)

    def closeEvent(self, event):  # noqa: N802 (Qt)
        if self.busy():
            self._job.wait()
        super().closeEvent(event)
