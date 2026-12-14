"""The background window of the pipeline's Background step: one resampled
frame after the other, its source-masked light at the top, the fitted
background model below and the residual (light - model) below that. Pick the
model (constant or linear gradient) and accept it to load the next frame.

Relative mode (a reference given): the light unmasked, the background that
will be subtracted (the frame's offset to the reference plus its scale times
the reference's background) and the residual of the relative fit (light -
scale x reference - offset), which is noise wherever the fit holds, on the
target too. The reference's background (its own model, fitted to its source-
masked pixels) is picked once, for all frames.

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


def display_step(shape) -> int:
    return max(1, math.ceil(max(shape) / DISPLAY_SIZE))


def load_frame(path: Path, source_mask: Path | None) -> _Frame:
    data, keep, _ = bg.background_pixels(path, source_mask)
    step = display_step(data.shape)
    unmasked = bg.binned(data, bg.coverage(path, data), step)
    return _Frame(path, data.shape, step, bg.binned(data, keep, step), unmasked, bg.block_medians(data, keep))


def load_relative_frame(path: Path, reference: np.ndarray) -> _Frame:
    """A frame for the relative fit: nothing masked, blocks paired with the reference's."""
    data, covered, blocks = bg.relative_blocks(path, reference)
    step = display_step(data.shape)
    light = bg.binned(data, covered, step)
    return _Frame(path, data.shape, step, light, light, blocks)


def gradient_lines(model: bg.BackgroundModel, shown: tuple) -> list[str]:
    """The model's gradient for the side panel: strength and direction, in
    the frame's axes and as shown (tall frames are shown turned: the frame's
    +x points down, so on screen the angle is 90° less)."""
    if model.order < 1:
        return []
    strength, angle = model.gradient()
    what = "Slope at the centre" if model.order >= 2 else "Gradient"
    lines = [f"{what} {strength:.3f} per 1000 px"]
    turned = shown[0] > shown[1]
    lines.append(f"towards {angle:.0f}° (frame: 0° = +x, counterclockwise)"
                 + (f"\non screen {(angle - 90) % 360:.0f}° (0° = right)" if turned else ""))
    if model.order >= 2:
        lines.append(f"+ {len(model.coefficients) - 3} higher terms (curvature)")
    return lines


def clipped_view(blocks: bg.Blocks, shape: tuple) -> np.ndarray:
    """The display bins (of `shape`) inside blocks the last fit clipped."""
    ny, nx = shape[:2]
    out = np.zeros(shape, dtype=bool)
    if blocks.used is None:
        return out
    step = max(blocks.shape[1] // nx, 1)
    half = (blocks.size - 1) / 2
    for x, y in zip(blocks.x[~blocks.used], blocks.y[~blocks.used]):
        x0, y0 = int(round(x - half)), int(round(y - half))
        out[y0 // step:(y0 + blocks.size - 1) // step + 1, x0 // step:(x0 + blocks.size - 1) // step + 1] = True
    return out


class BackgroundWindow(QMainWindow):
    def __init__(self, frames: list, source_mask: Path | None = None, models_path: Path | None = None,
                 models: dict | None = None, parent=None, reference: Path | None = None,
                 reference_background: bg.BackgroundModel | None = None):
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
        # relative mode: every frame against the reference (median of the frames)
        self.reference = Path(reference) if reference is not None else None
        self.relative = self.reference is not None
        self.reference_background: bg.BackgroundModel | None = None
        self.setWindowTitle("astroreduce - Background" + (" (relative to the reference)" if self.relative else ""))

        self.figure = Figure(figsize=(9, 11), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = list(self.figure.subplots(3, 1, sharex=True, sharey=True))
        self._images = [None, None, None]  # one AxesImage per panel, updated in place
        self._colorbars = [None, None, None]

        if self.relative:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._ref, ref_keep, ref_header = bg.load_reference(self.reference, source_mask)
                bg.check_grid(ref_header, bg.fits.getheader(self.frames[0]), f"the reference {self.reference.name}")
                self._ref_blocks = bg.block_medians(self._ref, ref_keep)
                self._ref_view = bg.binned(self._ref, np.isfinite(self._ref), display_step(self._ref.shape))
            finally:
                QApplication.restoreOverrideCursor()
            self.ref_combo = QComboBox()
            for order, name in bg.ORDERS.items():
                self.ref_combo.addItem(name, order)
            start = reference_background.order if reference_background is not None else bg.DEFAULT_ORDER
            self.ref_combo.setCurrentIndex(max(self.ref_combo.findData(start), 0))
            self.ref_combo.setToolTip("Background of the reference (median of all frames), fitted to its pixels "
                                      "outside the source mask - the level every frame ends up with, once for all")
            self.ref_combo.currentIndexChanged.connect(self._refit_reference)
            self.ref_label = QLabel()
            self.ref_label.setWordWrap(True)

        self.counter = QLabel()
        self.counter.setObjectName("panelTitle")
        self.name_label = QLabel()
        self.name_label.setWordWrap(True)
        self.order_combo = QComboBox()
        for order, name in bg.ORDERS.items():
            self.order_combo.addItem(name, order)
        self.order_combo.setToolTip(
            ("Frame minus scale x reference: a constant offset, a linear gradient (any direction) or a "
             "polynomial of higher degree" if self.relative else
             "Polynomial of the background: a constant level, a linear gradient (any direction) or a higher "
             "degree for curved backgrounds")
            + ".\nHigher degrees bend where there are few blocks (e.g. only the edges): check the residual.")
        self.order_combo.currentIndexChanged.connect(self._refit)
        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        self.residual_label = QLabel()
        self.residual_label.setWordWrap(True)
        self.mask_btn = QPushButton("Show Clipped Blocks" if self.relative else "Show Mask")
        self.mask_btn.setCheckable(True)
        self.mask_btn.setChecked(True)
        self.mask_btn.setToolTip(
            "Show the blocks the relative fit clipped (M): what differs from the reference (satellites, ...)"
            if self.relative else "Show the source mask (M): masked pixels in the light and the residual")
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
        if self.relative:
            ref_title = QLabel("Reference background")
            ref_title.setObjectName("panelTitle")
            side.addWidget(ref_title)
            side.addWidget(self.ref_combo)
            side.addWidget(self.ref_label)
            side.addSpacing(18)
        side.addWidget(self.counter)
        side.addWidget(self.name_label)
        model_title = QLabel("Offset to the reference" if self.relative else "Model")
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
        hint = QLabel("Return: accept and next frame\nBackspace: back\n"
                      + ("M: show / hide the clipped blocks" if self.relative else "M: show / hide the mask"))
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
        if self.relative:
            self._fit_reference_background()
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
            self.frame = load_relative_frame(path, self._ref) if self.relative else load_frame(path, self.source_mask)
        finally:
            QApplication.restoreOverrideCursor()
        earlier = self.models.get(path.name) or self._earlier.get(path.name)
        order = earlier.order if earlier is not None else self.order_combo.currentData()
        self.order_combo.blockSignals(True)
        self.order_combo.setCurrentIndex(max(self.order_combo.findData(order), 0))
        self.order_combo.blockSignals(False)
        self._refit()

    def _fit_reference_background(self):
        try:
            self.reference_background = bg.fit(self._ref_blocks, self.ref_combo.currentData())
        except ValueError as exc:
            self.reference_background = None
            self.ref_label.setText(f"No fit: {exc} - the frames only get matched to the reference")
            return
        m = self.reference_background
        lines = [f"Level {m.level:.3f}"]
        lines += gradient_lines(m, self._ref_view.shape)
        lines.append(f"{m.nblocks} of {len(self._ref_blocks.values)} blocks (source mask), scatter {m.rms:.3f}")
        self.ref_label.setText("\n".join(lines))

    def _refit_reference(self):
        self._fit_reference_background()
        if self.frame is not None:
            self._draw()

    def _refit(self):
        order = self.order_combo.currentData()
        try:
            self.model = bg.fit_relative(self.frame.blocks, order) if self.relative else bg.fit(self.frame.blocks, order)
        except ValueError as exc:
            self.model = None
            self.model_label.setText(f"No fit: {exc}")
            self.accept_btn.setEnabled(False)
            self._draw()
            return
        self.accept_btn.setEnabled(True)
        m = self.model
        lines = [f"Scale to the reference {m.ref_scale:.4f}", f"Offset {m.level:+.3f}"] if self.relative else [
            f"Level {m.level:.3f}"]
        lines += gradient_lines(m, self.frame.light.shape)
        lines.append(f"{m.nblocks} of {len(self.frame.blocks.values)} blocks of {bg.BLOCK} px used, "
                     f"scatter {m.rms:.3f}")
        self.model_label.setText("\n".join(lines))
        self._draw()

    def _draw(self):
        if self.relative:
            return self._draw_relative()
        import matplotlib

        f = self.frame
        ny, nx = f.light.shape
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
        self._show_panels(panels, f.light.shape)

    def _show_panels(self, panels: list, shape: tuple):
        """(title, image, cmap, vmin, vmax) in the axes from the top."""
        ny, nx = shape
        # tall frames are turned by 90 degrees: three wide panels fill the screen best
        turn = ny > nx
        shown_shape = (nx, ny) if turn else (ny, nx)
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

    def _draw_relative(self):
        import matplotlib

        f = self.frame
        ny, nx = f.light.shape
        cmap = matplotlib.colormaps["coolwarm"].with_extremes(bad=MASKED_COLOR)
        lo, hi = zscale_cuts(f.light)
        clipped = clipped_view(f.blocks, f.light.shape) if self.model is not None else np.zeros((ny, nx), bool)
        show = self.mask_btn.isChecked() and clipped.any()
        light = np.where(clipped, np.nan, f.light) if show else f.light
        panels = [("Light (clipped blocks masked)" if show else "Light", light, cmap, lo, hi)]
        if self.model is not None:
            subtracted = bg.evaluate(bg.combined(self.model, self.reference_background), f.shape, f.step)[:ny, :nx]
            offset = bg.evaluate(self.model, f.shape, f.step)[:ny, :nx]
            residual = light - self.model.ref_scale * self._ref_view[:ny, :nx] - offset
            values = (f.light - self.model.ref_scale * self._ref_view[:ny, :nx] - offset)[~clipped]
            finite = values[np.isfinite(values)]
            spread = 1.4826 * float(np.median(np.abs(finite - np.median(finite)))) if finite.size else 1.0
            spread = max(spread, 1e-3)
            mlo, mhi = float(np.nanmin(subtracted)), float(np.nanmax(subtracted))
            if mhi - mlo < 1e-6:
                mlo, mhi = mlo - 1, mhi + 1
            what = "offset + scale x reference background" if self.reference_background is not None else "offset"
            panels += [(f"Background, subtracted ({what})", subtracted, matplotlib.colormaps["viridis"], mlo, mhi),
                       ("Residual (light - scale x reference - offset)", residual, cmap, -3 * spread, 3 * spread)]
            median = float(np.median(finite)) if finite.size else float("nan")
            self.residual_label.setText(f"Residual: median {median:+.3f}, scatter {spread:.3f}\n"
                                        f"(all pixels but clipped blocks, {f.step} x {f.step} bins)")
        else:
            self.residual_label.setText("")
        self._show_panels(panels, f.light.shape)

    # ----------------------------------------------------------- actions

    def accept(self):
        if self.model is None or not self.accept_btn.isEnabled():
            return
        self.models[self.frames[self.index].name] = self.model
        if self.models_path is not None:  # kept after every frame
            bg.save_models(self.models_path, self.models, self.source_mask, self.reference, self.reference_background)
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


def run_window(frames: list, source_mask: Path | None, models_path: Path | None = None,
               reference: Path | None = None) -> tuple[dict, bg.BackgroundModel | None]:
    """Show the window until every frame is accepted (or it is closed);
    returns the accepted models and (relative mode) the reference's background."""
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
    earlier_reference = bg.load_reference_background(models_path) if models_path is not None else None
    window = BackgroundWindow(frames, source_mask, models_path, earlier, reference=reference,
                              reference_background=earlier_reference)
    window.show()
    window.raise_()
    window.activateWindow()
    app.exec()
    return window.models, window.reference_background
