"""The background window of the pipeline's Background step: one resampled
frame after the other, its source-masked light at the top, the fitted
background model below and the residual (light - model) below that. Pick the
model (constant or linear gradient) and accept it to load the next frame.

Started by ``python -m astroreduce.background fit`` (pipeline.sh); see
astroreduce.background for the fit itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import background as bg
from .imagedata import zscale_cuts

DISPLAY_SIZE = 600  # longest side of the binned display, in bins
MASKED_COLOR = "#2c4f50"  # source-masked and uncovered pixels in the light panel


@dataclass
class _Frame:
    """What the window keeps of a loaded frame: no full-size arrays."""

    path: Path
    shape: tuple
    step: int
    light: np.ndarray  # binned, sources masked (NaN)
    unmasked: np.ndarray  # binned, sources shown (only uncovered pixels NaN)
    blocks: bg.Blocks


def load_frame(path: Path, source_mask: Path | None) -> _Frame:
    data, keep, _ = bg.background_pixels(path, source_mask)
    step = max(1, math.ceil(max(data.shape) / DISPLAY_SIZE))
    unmasked = bg.binned(data, bg.coverage(path, data), step)
    return _Frame(path, data.shape, step, bg.binned(data, keep, step), unmasked, bg.block_medians(data, keep))


class BackgroundWindow(QMainWindow):
    def __init__(self, frames: list, source_mask: Path | None = None, models_path: Path | None = None,
                 models: dict | None = None, parent=None):
        super().__init__(parent)
        import matplotlib

        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        from .theme import mpl_rc

        matplotlib.rcParams.update(mpl_rc())
        self.frames = [Path(f) for f in frames]
        self.source_mask = source_mask
        self.models_path = models_path
        self.models: dict[str, bg.BackgroundModel] = {}  # accepted ones
        self._earlier = dict(models or {})  # from an earlier run: their orders are the start
        self.index = 0
        self.frame: _Frame | None = None
        self.model: bg.BackgroundModel | None = None
        self.finished = False
        self.setWindowTitle("astroreduce - Background")

        self.figure = Figure(figsize=(9, 11), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = list(self.figure.subplots(3, 1, sharex=True, sharey=True))
        self._images = [None, None, None]  # one AxesImage per panel, updated in place
        self._colorbars = [None, None, None]

        self.counter = QLabel()
        self.counter.setObjectName("panelTitle")
        self.name_label = QLabel()
        self.name_label.setWordWrap(True)
        self.order_combo = QComboBox()
        for order, name in bg.ORDERS.items():
            self.order_combo.addItem(name, order)
        self.order_combo.setToolTip("Polynomial of the background: a constant level, or a level plus a linear gradient")
        self.order_combo.currentIndexChanged.connect(self._refit)
        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        self.residual_label = QLabel()
        self.residual_label.setWordWrap(True)
        self.mask_btn = QPushButton("Show Mask")
        self.mask_btn.setCheckable(True)
        self.mask_btn.setChecked(True)
        self.mask_btn.setToolTip("Show the source mask (M): masked pixels in the light and the residual")
        self.mask_btn.toggled.connect(lambda _: self._draw() if self.frame is not None else None)
        QShortcut(QKeySequence(Qt.Key_M), self, self.mask_btn.toggle)
        self.back_btn = QPushButton("◀ Back")
        self.back_btn.clicked.connect(self.back)
        self.accept_btn = QPushButton("Accept ▶")
        self.accept_btn.setDefault(True)
        self.accept_btn.clicked.connect(self.accept)
        QShortcut(QKeySequence(Qt.Key_Return), self, self.accept)
        QShortcut(QKeySequence(Qt.Key_Backspace), self, self.back)

        side = QVBoxLayout()
        side.addWidget(self.counter)
        side.addWidget(self.name_label)
        model_title = QLabel("Model")
        model_title.setObjectName("panelTitle")
        side.addSpacing(12)
        side.addWidget(model_title)
        side.addWidget(self.order_combo)
        side.addWidget(self.model_label)
        side.addSpacing(12)
        side.addWidget(self.residual_label)
        side.addSpacing(12)
        side.addWidget(self.mask_btn)
        side.addStretch(1)
        hint = QLabel("Return: accept and next frame\nBackspace: back\nM: show / hide the mask")
        hint.setObjectName("hint")
        side.addWidget(hint)
        buttons = QHBoxLayout()
        buttons.addWidget(self.back_btn)
        buttons.addWidget(self.accept_btn)
        side.addLayout(buttons)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(280)

        layout = QHBoxLayout()
        layout.addWidget(self.canvas, 1)
        layout.addWidget(panel)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        screen = QApplication.primaryScreen()
        if screen is not None:  # as big as the screen allows: three wide panels above each other
            available = screen.availableGeometry()
            height = int(available.height() * 0.92)
            self.resize(min(int(available.width() * 0.95), int(height * 0.62) + 320), height)
        else:
            self.resize(1000, 1000)
        self.load(0)

    # ------------------------------------------------------------ frames

    def load(self, index: int):
        self.index = index
        path = self.frames[index]
        self.counter.setText(f"Frame {index + 1} / {len(self.frames)}")
        self.name_label.setText(path.name)
        self.back_btn.setEnabled(index > 0)
        self.accept_btn.setText("Accept and finish" if index == len(self.frames) - 1 else "Accept ▶")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.frame = load_frame(path, self.source_mask)
        finally:
            QApplication.restoreOverrideCursor()
        earlier = self.models.get(path.name) or self._earlier.get(path.name)
        order = earlier.order if earlier is not None else self.order_combo.currentData()
        self.order_combo.blockSignals(True)
        self.order_combo.setCurrentIndex(max(self.order_combo.findData(order), 0))
        self.order_combo.blockSignals(False)
        self._refit()

    def _refit(self):
        order = self.order_combo.currentData()
        try:
            self.model = bg.fit(self.frame.blocks, order)
        except ValueError as exc:
            self.model = None
            self.model_label.setText(f"No fit: {exc}")
            self.accept_btn.setEnabled(False)
            self._draw()
            return
        self.accept_btn.setEnabled(True)
        m = self.model
        lines = [f"Level {m.level:.3f}"]
        if m.order >= 1:
            lines.append(f"Gradient x {m.coefficients[1]:+.3f}, y {m.coefficients[2]:+.3f}\n(frame axes, centre to edge)")
        lines.append(f"{m.nblocks} of {len(self.frame.blocks.values)} blocks of {bg.BLOCK} px used, "
                     f"scatter {m.rms:.3f}")
        self.model_label.setText("\n".join(lines))
        self._draw()

    def _draw(self):
        import matplotlib

        f = self.frame
        ny, nx = f.light.shape
        # tall frames are turned by 90 degrees: three wide panels fill the screen best
        turn = ny > nx
        shown_shape = (nx, ny) if turn else (ny, nx)
        cmap = matplotlib.colormaps["coolwarm"].with_extremes(bad=MASKED_COLOR)  # light and residual alike
        lo, hi = zscale_cuts(f.light)  # of the background: the same with the mask shown or not
        light = f.light if self.mask_btn.isChecked() else f.unmasked
        title = "Light (sources masked)" if self.mask_btn.isChecked() else "Light"
        panels = [(title, light, cmap, lo, hi)]
        if self.model is not None:
            model = bg.evaluate(self.model, f.shape, f.step)[:ny, :nx]
            residual = light - model
            background = (f.light - model)[np.isfinite(f.light)]  # its statistics: background pixels only
            finite = background[np.isfinite(background)]
            spread = 1.4826 * float(np.median(np.abs(finite - np.median(finite)))) if finite.size else 1.0
            spread = max(spread, 1e-3)
            mlo, mhi = float(model.min()), float(model.max())
            if mhi - mlo < 1e-6:
                mlo, mhi = mlo - 1, mhi + 1
            panels += [("Background model", model, matplotlib.colormaps["viridis"], mlo, mhi),
                       ("Residual (light - model)", residual, cmap, -3 * spread, 3 * spread)]
            median = float(np.median(finite)) if finite.size else float("nan")
            self.residual_label.setText(f"Residual: median {median:+.3f}, scatter {spread:.3f}\n"
                                        f"(background pixels, {f.step} x {f.step} bins)")
        else:
            self.residual_label.setText("")
        for i, ax in enumerate(self.axes):
            shown = i < len(panels)
            ax.set_visible(shown)
            if self._colorbars[i] is not None:
                self._colorbars[i].ax.set_visible(shown)
            if not shown:
                continue
            title, image, cmap, vmin, vmax = panels[i]
            if turn:
                image = np.rot90(image)
            if self._images[i] is None:
                self._images[i] = ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                                            interpolation="nearest")
                ax.grid(False)
                ax.set_xticks([])
                ax.set_yticks([])
                cax = ax.inset_axes([1.04, 0.0, 0.05, 1.0])  # beside the image, whatever its size
                self._colorbars[i] = self.figure.colorbar(self._images[i], cax=cax)
            else:
                im = self._images[i]
                im.set_data(image)
                im.set_extent((-0.5, shown_shape[1] - 0.5, -0.5, shown_shape[0] - 0.5))
                im.set_cmap(cmap)
                im.set_clim(vmin, vmax)
                self._colorbars[i].update_normal(im)
            ax.set_title(title + (" - turned 90°" if turn and i == 0 else ""))
        self.axes[0].set_xlim(-0.5, shown_shape[1] - 0.5)
        self.axes[0].set_ylim(-0.5, shown_shape[0] - 0.5)
        self.canvas.draw_idle()

    # ----------------------------------------------------------- actions

    def accept(self):
        if self.model is None or not self.accept_btn.isEnabled():
            return
        self.models[self.frames[self.index].name] = self.model
        if self.models_path is not None:  # kept after every frame
            bg.save_models(self.models_path, self.models, self.source_mask)
        if self.index + 1 < len(self.frames):
            self.load(self.index + 1)
        else:
            self.finished = True
            self.close()

    def back(self):
        if self.index > 0:
            self.load(self.index - 1)

    def closeEvent(self, event):
        missing = len(self.frames) - len(self.models)
        if not self.finished and missing:
            answer = QMessageBox.question(
                self, "Background",
                f"{missing} of {len(self.frames)} frames have no accepted background model yet.\n"
                "Stop here? Those frames keep their background.",
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        event.accept()


def run_window(frames: list, source_mask: Path | None, models_path: Path | None = None) -> dict:
    """Show the window until every frame is accepted (or it is closed);
    returns the accepted models."""
    app = QApplication.instance()
    if app is None:
        from .macos import set_app_name
        from .theme import apply_theme

        set_app_name("astroreduce")
        app = QApplication([])
        app.setApplicationName("astroreduce")
        app.setOrganizationName("astroreduce")
        apply_theme(app)
    earlier = bg.load_models(models_path) if models_path is not None else {}
    window = BackgroundWindow(frames, source_mask, models_path, earlier)
    window.show()
    window.raise_()
    window.activateWindow()
    app.exec()
    return window.models
