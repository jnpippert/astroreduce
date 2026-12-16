import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import QSettings, Qt

from astropype.logger import log_to_file, logger
import astroreduce.pipeline as astropype_pipeline
from astroreduce import archive as database
from astroreduce import archived
from astropype.hotpixel import WEIGHT_SUFFIX, mask_summary
from astroreduce.profile import file_prefix

from .app_settings import AppSettings, SettingsDialog
from .hotpixel_dialog import CreateMaskDialog, dark_table
from .pipeline_process import PipelineProcess
from .widgets.banner import PAUSED, RUNNING, STANDBY
from .colormaps import COLORMAP_NAMES, ISOPY_NAME, active_lut, build_isopy_lut
from .display import DisplayState, isopy_cuts_and_stops
from .database import DatabaseSettings, InspectWindow, LocationsDialog, SkyPlotWindow, UpdateDialog
from .imagedata import (
    PERCENTILE_PRESETS,
    STF,
    STRETCH_LABELS,
    STRETCH_NAMES,
    robust_stats,
    stf_cuts,
    stf_midtone,
    load_fits_image,
    minmax_cuts,
    percentile_cuts,
    zscale_cuts,
)
from .tools import (
    AVAILABLE_TABS,
    BackgroundTab,
    BiasTab,
    CoaddTab,
    CropTab,
    DarkTab,
    FilesTab,
    FlatTab,
    MaskTab,
    OverscanTab,
    ProfilesTab,
    QualityTab,
    ResamplingTab,
    RunPanel,
    SelectionTab,
    WCSTab,
)
from .widgets import (
    Banner,
    ConsoleWidget,
    CutoutWidget,
    FileBrowserWidget,
    HistogramWidget,
    ImageCanvas,
    PixelInfoWidget,
    QtLogHandler,
    install_stdout_redirect,
)
from .widgets.cutout import CUTOUT_SIZE



DEFAULT_SMOOTH_SIGMA = 2.0  # Smooth: Gaussian sigma [px]
DEFAULT_BIN_FACTOR = 4  # Bin: N x N pixels

LAST_RUN_KEY = "pipeline/last_run_dir"  # work directory of the latest run

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("astroreduce")
        self.resize(1400, 850)

        self._image = None  # imagedata.FitsImage, once one is loaded
        self._display = None  # display.DisplayState: smoothing/binning of the shown image
        self._colormap = "Grayscale"
        self._invert = False
        self._isopy_lut = None  # per-image IsoPy table
        self._pre_isopy_cuts = None  # the user's cuts from before IsoPy took over
        self._stats = (0.0, 0.0)  # (median, MAD) of the displayed data, for the STF stretch
        self._last_cursor = None  # (ix, iy) in image coords, for refreshing the cutout on cuts/scale/color changes

        self.db_settings = DatabaseSettings()
        self.app_settings = AppSettings()
        self._update_dialog = None
        self._pipeline_run = None
        self._pipeline_python = sys.executable  # interpreter the run script calls
        self._inspect_window = None
        self._sky_window = None
        self._hotpixel_dialog = None

        self._build_layout()
        self._build_menu()
        self.selection_tab.set_database_path(self.db_settings.database_path)
        self._setup_logging()
        self.statusBar().showMessage("Ready")

    def _build_menu(self):
        # on macOS the menus live in the system menu bar at the top of the screen
        file_menu = self.menuBar().addMenu("File")

        open_action = QAction("Open Image...", self)
        open_action.triggered.connect(self._on_open_image)
        file_menu.addAction(open_action)

        composite_action = QAction("Color Composite...", self)
        composite_action.setToolTip("Three coadds as one colour image (Lupton asinh), PNG + 16-bit TIFF")
        composite_action.triggered.connect(self._on_color_composite)
        file_menu.addAction(composite_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setMenuRole(QAction.QuitRole)  # macOS: astroreduce ▸ Quit astroreduce (⌘Q)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        db_menu = self.menuBar().addMenu("Database")
        self.db_update_action = QAction("Update", self)
        self.db_update_action.setShortcut("Ctrl+U")
        self.db_update_action.triggered.connect(self._on_db_update)
        db_menu.addAction(self.db_update_action)
        inspect_action = QAction("Inspect", self)
        inspect_action.setShortcut("Ctrl+I")
        inspect_action.triggered.connect(self._on_db_inspect)
        db_menu.addAction(inspect_action)
        plot_action = QAction("Plot", self)
        plot_action.setShortcut("Ctrl+P")
        plot_action.triggered.connect(self._on_db_plot)
        db_menu.addAction(plot_action)
        db_menu.addSeparator()
        locations_action = QAction("Locations…", self)
        locations_action.triggered.connect(self._on_db_locations)
        db_menu.addAction(locations_action)

        self.hotpixel_menu = hotpixel_menu = self.menuBar().addMenu("Hot Pixel")
        create_mask_action = QAction("Create Mask…", self)
        create_mask_action.triggered.connect(self._on_create_hotpixel_mask)
        hotpixel_menu.addAction(create_mask_action)
        set_mask_action = QAction("Set Mask…", self)
        set_mask_action.triggered.connect(self._on_set_hotpixel_mask)
        hotpixel_menu.addAction(set_mask_action)
        self.no_mask_action = QAction("No Mask", self)
        self.no_mask_action.triggered.connect(lambda: self.set_hotpixel_mask(None))
        hotpixel_menu.addAction(self.no_mask_action)
        hotpixel_menu.addSeparator()
        self.show_mask_action = QAction("Show Current Mask", self)
        self.show_mask_action.triggered.connect(self._on_show_hotpixel_mask)
        hotpixel_menu.addAction(self.show_mask_action)
        self.current_mask_action = QAction("", self)
        self.current_mask_action.setEnabled(False)  # an information line
        hotpixel_menu.addAction(self.current_mask_action)
        self._update_hotpixel_menu()

        cuts_menu = self.menuBar().addMenu("Cuts")

        auto_action = QAction("Auto", self)
        auto_action.setShortcut("A")
        auto_action.setToolTip("black point at median - 2.8 σ, white point at the maximum")
        auto_action.triggered.connect(lambda: self._set_cuts_mode("auto"))
        cuts_menu.addAction(auto_action)

        minmax_action = QAction("Min/Max", self)
        minmax_action.triggered.connect(lambda: self._set_cuts_mode("minmax"))
        cuts_menu.addAction(minmax_action)

        zscale_action = QAction("ZScale", self)
        zscale_action.triggered.connect(lambda: self._set_cuts_mode("zscale"))
        cuts_menu.addAction(zscale_action)

        cuts_menu.addSeparator()
        for percent in PERCENTILE_PRESETS:
            action = QAction(f"{percent}%", self)
            action.triggered.connect(lambda checked=False, p=percent: self._set_cuts_mode(f"pct{p}"))
            cuts_menu.addAction(action)

        # Manual cuts now live inline in the sidebar histogram (draggable
        # handles + numeric entry boxes), not a separate dialog.

        scale_menu = self.menuBar().addMenu("Scale")
        scale_group = QActionGroup(self)
        scale_group.setExclusive(True)
        for name in STRETCH_NAMES:
            action = QAction(STRETCH_LABELS[name], self, checkable=True)
            action.setChecked(name == self.image_canvas.stretch_name)
            action.triggered.connect(lambda checked=False, n=name: self._set_stretch(n))
            scale_group.addAction(action)
            scale_menu.addAction(action)
        scale_menu.addSeparator()
        reset_scale_action = QAction("Reset", self)
        reset_scale_action.triggered.connect(lambda: self._set_stretch(STF))
        scale_menu.addAction(reset_scale_action)

        color_menu = self.menuBar().addMenu("Color")
        color_group = QActionGroup(self)
        color_group.setExclusive(True)
        self._colormap_actions = {}
        for name in COLORMAP_NAMES:
            action = QAction(name, self, checkable=True)
            action.setChecked(name == self._colormap)
            action.triggered.connect(lambda checked=False, n=name: self._set_colormap(n))
            color_group.addAction(action)
            color_menu.addAction(action)
            self._colormap_actions[name] = action
        color_menu.addSeparator()
        self.invert_action = QAction("Invert Colormap", self, checkable=True)
        self.invert_action.setShortcut("I")
        self.invert_action.triggered.connect(self._set_inverted)
        color_menu.addAction(self.invert_action)

        settings_menu = self.menuBar().addMenu("Settings")
        preferences_action = QAction("Preferences…", self)
        preferences_action.setShortcut("Ctrl+,")
        preferences_action.setMenuRole(QAction.NoRole)  # keep it in this menu on macOS
        preferences_action.triggered.connect(self._on_settings)
        settings_menu.addAction(preferences_action)

    def _build_layout(self):
        self.cutout_widget = CutoutWidget()
        self.pixel_info_widget = PixelInfoWidget()
        self.histogram_widget = HistogramWidget()
        self.histogram_widget.cutsChanged.connect(self._apply_cuts)
        self.histogram_widget.resetRequested.connect(lambda: self._set_cuts_mode("auto"))
        self.file_browser = FileBrowserWidget()
        self.file_browser.fileActivated.connect(self._load_image)
        self.file_browser.workRequested.connect(self._show_work_dir)
        self.file_browser.masterRequested.connect(self._show_master_dir)
        self.file_browser.filesDeleted.connect(self._on_browser_deleted)
        self.file_browser.fileRenamed.connect(self._on_browser_renamed)
        self.file_browser.message.connect(self.statusBar().showMessage)

        # Right: image inspection (cutout, pixel read-out, histogram, files).
        right_panel = QWidget()
        right_panel.setFixedWidth(300)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 8, 8, 8)
        right_layout.setSpacing(8)
        right_layout.addWidget(self.cutout_widget)
        right_layout.addWidget(self.pixel_info_widget)
        right_layout.addWidget(self.histogram_widget)
        right_layout.addWidget(self.file_browser, 1)

        self.image_canvas = ImageCanvas()
        self.image_canvas.cursorMoved.connect(self._on_cursor_moved)

        # Left: the pipeline steps. They scroll independently so the Run
        # panel below them stays pinned at the bottom of the sidebar.
        tabs_container = QWidget()
        steps_layout = QVBoxLayout(tabs_container)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(8)
        self.tool_tabs = [tab_cls() for tab_cls in AVAILABLE_TABS]
        for tab in self.tool_tabs:
            steps_layout.addWidget(tab)
        steps_layout.addStretch(1)
        self.profiles_tab = next(t for t in self.tool_tabs if isinstance(t, ProfilesTab))
        self.selection_tab = next(t for t in self.tool_tabs if isinstance(t, SelectionTab))
        self.overscan_tab = next(t for t in self.tool_tabs if isinstance(t, OverscanTab))
        self.crop_tab = next(t for t in self.tool_tabs if isinstance(t, CropTab))
        self.bias_tab = next(t for t in self.tool_tabs if isinstance(t, BiasTab))
        self.dark_tab = next(t for t in self.tool_tabs if isinstance(t, DarkTab))
        self.flat_tab = next(t for t in self.tool_tabs if isinstance(t, FlatTab))
        self.mask_tab = next(t for t in self.tool_tabs if isinstance(t, MaskTab))
        self.wcs_tab = next(t for t in self.tool_tabs if isinstance(t, WCSTab))
        self.quality_tab = next(t for t in self.tool_tabs if isinstance(t, QualityTab))
        self.files_tab = next(t for t in self.tool_tabs if isinstance(t, FilesTab))
        self.resampling_tab = next(t for t in self.tool_tabs if isinstance(t, ResamplingTab))
        self.background_tab = next(t for t in self.tool_tabs if isinstance(t, BackgroundTab))
        self.coadd_tab = next(t for t in self.tool_tabs if isinstance(t, CoaddTab))
        self.profiles_tab.cameraProfileChanged.connect(self._on_camera_profile_changed)
        self.profiles_tab.load_defaults()  # CDK17 + QHY600M Pro

        tabs_scroll = QScrollArea()
        tabs_scroll.setWidgetResizable(True)
        tabs_scroll.setFrameShape(QFrame.NoFrame)
        tabs_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tabs_scroll.setWidget(tabs_container)

        self.run_panel = RunPanel()
        self.run_panel.runClicked.connect(self._on_run_clicked)
        self.run_panel.pauseClicked.connect(self._on_pause_clicked)
        # Select Files: the archived runs of the pipeline location; Use Archived switches the steps before off
        self._steps_before_archived: dict = {}
        self.files_tab.archivedToggled.connect(self._on_archived_toggled)
        self.run_panel.locationChanged.connect(self.files_tab.set_location)
        self.files_tab.set_location(self.run_panel.pipeline_location())

        steps_title = QLabel("PIPELINE")
        steps_title.setObjectName("panelTitle")

        left_panel = QWidget()
        left_panel.setFixedWidth(300)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(8, 8, 4, 8)
        left_layout.setSpacing(8)
        left_layout.addWidget(steps_title)
        left_layout.addWidget(tabs_scroll, 1)
        left_layout.addWidget(self.run_panel)

        # image canvas + console share the middle column, with the zoom
        # controls in a slim row above the image.
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(0)
        viewer_layout.addWidget(self._build_zoom_row())
        viewer_layout.addWidget(self.image_canvas, 1)

        self.console_widget = ConsoleWidget()
        middle_splitter = QSplitter(Qt.Vertical)
        middle_splitter.addWidget(viewer)
        middle_splitter.addWidget(self.console_widget)
        middle_splitter.setStretchFactor(0, 1)
        middle_splitter.setStretchFactor(1, 0)
        middle_splitter.setSizes([600, 200])

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.addWidget(left_panel)
        main_splitter.addWidget(middle_splitter)
        main_splitter.addWidget(right_panel)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        main_splitter.setStretchFactor(2, 0)
        main_splitter.setSizes([300, 800, 300])

        self.banner = Banner()
        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.banner)
        central_layout.addWidget(main_splitter, 1)
        self.setCentralWidget(central)

    def _setup_logging(self):
        handler = QtLogHandler(self.console_widget)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s : %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        install_stdout_redirect(self.console_widget)

    def _build_zoom_row(self) -> QWidget:
        row = QFrame()
        row.setObjectName("zoomRow")
        layout = QHBoxLayout(row)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)

        zoom_label = QLabel("Zoom")
        zoom_label.setObjectName("panelTitle")
        layout.addWidget(zoom_label)

        zoom_out_btn = QPushButton("−")
        zoom_out_btn.setFixedWidth(32)
        zoom_out_btn.setStyleSheet("padding: 3px 6px;")
        zoom_out_btn.clicked.connect(self.image_canvas.zoom_out)
        layout.addWidget(zoom_out_btn)

        self.zoom_label = QLabel("1")
        self.zoom_label.setObjectName("fieldValue")
        self.zoom_label.setFixedWidth(40)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.zoom_label)

        zoom_in_btn = QPushButton("+")
        zoom_in_btn.setFixedWidth(32)
        zoom_in_btn.setStyleSheet("padding: 3px 6px;")
        zoom_in_btn.clicked.connect(self.image_canvas.zoom_in)
        layout.addWidget(zoom_in_btn)

        reset_btn = QPushButton("Reset")
        reset_btn.setStyleSheet("padding: 3px 10px;")
        reset_btn.clicked.connect(self.image_canvas.reset_view)
        reset_btn.setToolTip("Reset zoom and pan (or double-click the image)")
        layout.addWidget(reset_btn)

        layout.addSpacing(14)
        self.smooth_button = QPushButton("Smooth")
        self.smooth_button.setCheckable(True)
        self.smooth_button.setStyleSheet("padding: 3px 10px;")
        self.smooth_button.setToolTip("Gaussian smoothing of the display (NaN-safe)")
        self.smooth_button.clicked.connect(self._on_smooth_toggled)
        self.smooth_sigma_edit = QLineEdit(f"{DEFAULT_SMOOTH_SIGMA:g}")
        self.smooth_sigma_edit.setFixedWidth(44)
        self.smooth_sigma_edit.setAlignment(Qt.AlignCenter)
        self.smooth_sigma_edit.setToolTip("Gaussian sigma [px]")
        self.smooth_sigma_edit.editingFinished.connect(self._on_sigma_edited)
        layout.addWidget(self.smooth_button)
        layout.addWidget(self.smooth_sigma_edit)

        layout.addSpacing(8)
        self.bin_button = QPushButton("Bin")
        self.bin_button.setCheckable(True)
        self.bin_button.setStyleSheet("padding: 3px 10px;")
        self.bin_button.setToolTip("NxN block-mean binning of the display")
        self.bin_button.clicked.connect(self._on_bin_toggled)
        self.bin_factor_edit = QLineEdit(str(DEFAULT_BIN_FACTOR))
        self.bin_factor_edit.setFixedWidth(44)
        self.bin_factor_edit.setAlignment(Qt.AlignCenter)
        self.bin_factor_edit.setToolTip("Bin factor N (N×N pixels)")
        self.bin_factor_edit.editingFinished.connect(self._on_bin_factor_edited)
        layout.addWidget(self.bin_button)
        layout.addWidget(self.bin_factor_edit)
        layout.addStretch(1)

        # name of the shown target, from the header's OBJECT keyword
        self.object_label = QLabel("")
        self.object_label.setObjectName("heading")
        self.object_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.object_label)

        self.image_canvas.zoomChanged.connect(self._update_zoom_label)
        return row

    def _update_zoom_label(self, zoom_mult: float):
        text = f"{zoom_mult:.2f}".rstrip("0").rstrip(".")
        self.zoom_label.setText(text or "1")

    def _on_open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open FITS Image", str(Path.home()), "FITS files (*.fits *.fit *.fts)"
        )
        if not path:
            return
        self._load_image(path)

    def _load_image(self, path: str):
        try:
            image = load_fits_image(path)
        except Exception as exc:  # status bar only, not the log console
            self.statusBar().showMessage(f"Could not load {Path(path).name}: {exc}")
            return

        self._image = image
        self._show_object_name(image.header, path)
        # smoothing/binning stay switched on while browsing from frame to frame
        self._display = DisplayState(
            image.data,
            smooth_sigma=self._read_sigma() if self.smooth_button.isChecked() else None,
            bin_factor=self._read_bin_factor() if self.bin_button.isChecked() else 1,
        )
        data = self._display.data()
        self._pre_isopy_cuts = None
        self._isopy_lut = None
        self._stats = robust_stats(data)
        if self._colormap == ISOPY_NAME:
            lowcut, highcut = self._enter_isopy()
        else:
            lowcut, highcut = stf_cuts(data, self._stats)  # N.I.N.A.-style by default
        self.image_canvas.set_data(data, lowcut, highcut)
        self._update_midtone()
        self.histogram_widget.set_data(data, value_range=(lowcut, highcut))
        self._apply_lut()

        ny, nx = image.data.shape
        self.statusBar().showMessage(f"Loaded {Path(path).name}  ({nx} × {ny})")

    def _show_object_name(self, header, path: str):
        """OBJECT in the bar above the image (the file name if there is none),
        with file, filter and exposure in the tooltip."""
        name = str(header.get("OBJECT", "")).strip()
        self.object_label.setText(name.upper() if name else Path(path).name)
        details = [Path(path).name]
        if str(header.get("FILTER", "")).strip():
            details.append(f"filter {str(header['FILTER']).strip()}")
        if header.get("EXPTIME") is not None:
            details.append(f"{header['EXPTIME']:g} s")
        self.object_label.setToolTip("  ·  ".join(details))

    # -------------------------------------------------------- smooth / bin

    def _display_data(self):
        return self._display.data() if self._display is not None else None

    def _read_sigma(self) -> float:
        try:
            sigma = max(float(self.smooth_sigma_edit.text()), 0.0)
        except ValueError:
            sigma = DEFAULT_SMOOTH_SIGMA
        self.smooth_sigma_edit.setText(f"{sigma:g}")
        return sigma

    def _read_bin_factor(self) -> int:
        try:
            factor = max(int(round(float(self.bin_factor_edit.text()))), 1)
        except ValueError:
            factor = DEFAULT_BIN_FACTOR
        if self._image is not None:
            factor = min(factor, max(min(self._image.data.shape), 1))
        self.bin_factor_edit.setText(str(factor))
        return factor

    def _refresh_display(self, scale: float = 1.0, message: str = ""):
        """Push the current smoothed/binned data to every view, keeping the
        cuts (smoothing and block means preserve flux per pixel)."""
        data = self._display_data()
        self._stats = robust_stats(data)
        self.image_canvas.replace_data(data, scale)
        self._update_midtone()
        self._update_zoom_label(self.image_canvas.zoom_mult)
        self.histogram_widget.set_data(data, value_range=(self.image_canvas.lowcut, self.image_canvas.highcut))
        self.histogram_widget.set_cuts(self.image_canvas.lowcut, self.image_canvas.highcut)
        if self._last_cursor is not None:
            cx, cy = self._last_cursor
            self._last_cursor = (cx * scale, cy * scale)
            self._on_cursor_moved(*self._last_cursor)
        if message:
            self.statusBar().showMessage(message)

    def _on_smooth_toggled(self):
        if self._display is None:
            self.smooth_button.setChecked(False)
            return
        if not self.smooth_button.isChecked():
            self._display.smooth_sigma = None
            self._refresh_display(message="smoothing removed")
            return
        sigma = self._read_sigma()
        if sigma <= 0:
            self.smooth_button.setChecked(False)
            return
        self._display.smooth_sigma = sigma
        self._refresh_display(message=f"smoothed (sigma = {sigma:g} px)")

    def _on_sigma_edited(self):
        sigma = self._read_sigma()
        if self._display is None or not self.smooth_button.isChecked():
            return
        if sigma <= 0:
            self.smooth_button.setChecked(False)
            self._display.smooth_sigma = None
            self._refresh_display(message="smoothing removed")
            return
        if sigma != self._display.smooth_sigma:
            self._display.smooth_sigma = sigma
            self._refresh_display(message=f"smoothed (sigma = {sigma:g} px)")

    def _set_bin_factor(self, factor: int):
        old = self._display.bin_factor if self._display.is_binned else 1
        self._display.bin_factor = factor
        message = f"binned {factor}×{factor}" if factor > 1 else "binning removed"
        self._refresh_display(scale=old / factor, message=message)

    def _on_bin_toggled(self):
        if self._display is None:
            self.bin_button.setChecked(False)
            return
        if not self.bin_button.isChecked():
            self._set_bin_factor(1)
            return
        factor = self._read_bin_factor()
        if factor <= 1:
            self.bin_button.setChecked(False)
            return
        self._set_bin_factor(factor)

    def _on_bin_factor_edited(self):
        factor = self._read_bin_factor()
        if self._display is None or not self.bin_button.isChecked():
            return
        if factor <= 1:
            self.bin_button.setChecked(False)
        if factor != self._display.bin_factor:
            self._set_bin_factor(factor)

    def _on_cursor_moved(self, ix: float, iy: float):
        if self._image is None:
            return
        self._last_cursor = (ix, iy)
        data = self._display_data()
        ny, nx = data.shape
        ix_i, iy_i = int(round(ix)), int(round(iy))

        half = CUTOUT_SIZE // 2
        x0, y0 = ix_i - half, iy_i - half
        crop = np.full((CUTOUT_SIZE, CUTOUT_SIZE), np.nan, dtype=np.float64)
        sx0, sx1 = max(x0, 0), min(x0 + CUTOUT_SIZE, nx)
        sy0, sy1 = max(y0, 0), min(y0 + CUTOUT_SIZE, ny)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = data[sy0:sy1, sx0:sx1]

        self.cutout_widget.stretch_name = self.image_canvas.stretch_name
        self.cutout_widget.midtone = self.image_canvas.midtone
        self.cutout_widget.lut = self.image_canvas.lut
        self.cutout_widget.set_cutout(crop, self.image_canvas.lowcut, self.image_canvas.highcut)

        value = float(data[iy_i, ix_i]) if 0 <= iy_i < ny and 0 <= ix_i < nx else None
        # read-outs are in ORIGINAL pixel coordinates, also while binned
        ox, oy = self._display.to_original(ix, iy)

        ra_str = dec_str = None
        if self._image.wcs is not None:
            try:
                # wcs describes the ORIGINAL (untransposed) file; ix/iy are in
                # working (possibly load-time-transposed) space, so swap back.
                wcs_ix, wcs_iy = (oy, ox) if self._image.rotated else (ox, oy)
                sky = self._image.wcs.pixel_to_world(wcs_ix, wcs_iy)
                ra_str = sky.ra.to_string(unit="hourangle", sep=":", precision=2)
                dec_str = sky.dec.to_string(sep=":", precision=1, alwayssign=True)
            except Exception:
                ra_str = dec_str = None

        self.pixel_info_widget.update_info(
            x=int(round(ox)), y=int(round(oy)), ra=ra_str, dec=dec_str, value=value
        )

    # ------------------------------------------------------------ database

    def _ensure_db_locations(self) -> bool:
        if self.db_settings.is_configured():
            return True
        return LocationsDialog(self.db_settings, self).exec() == LocationsDialog.Accepted

    def _on_db_locations(self):
        if LocationsDialog(self.db_settings, self).exec() == LocationsDialog.Accepted:
            self._on_database_changed()

    def _on_db_update(self):
        if self._update_dialog is not None and self._update_dialog.is_running():
            self._update_dialog.show()
            self._update_dialog.raise_()
            return
        if not self._ensure_db_locations():
            return
        self._update_dialog = UpdateDialog(self.db_settings.database_path, self.db_settings.archive_path, self)
        self._update_dialog.databaseChanged.connect(self._on_database_changed)
        self._update_dialog.finished.connect(lambda _: self._update_lamp())
        self.banner.set_status("updating database")
        self._update_dialog.start()

    def _require_database(self) -> bool:
        if not self._ensure_db_locations():
            return False
        if not self.db_settings.database_path.exists():
            QMessageBox.information(
                self, "No database", "There is no database file yet. Run Database ▸ Update first."
            )
            return False
        return True

    def _on_db_inspect(self):
        if not self._require_database():
            return
        if self._inspect_window is None:
            self._inspect_window = InspectWindow(self.db_settings.database_path)
            self._inspect_window.openImageRequested.connect(self._load_image)
            self._inspect_window.databaseChanged.connect(self._on_database_changed)
            self._inspect_window.busy_reason = self._database_busy_reason
        self._inspect_window.show()
        self._inspect_window.raise_()

    def _on_db_plot(self):
        if not self._require_database():
            return
        if self._sky_window is None:
            self._sky_window = SkyPlotWindow(self.db_settings.database_path)
        self._sky_window.show()
        self._sky_window.raise_()

    def _on_browser_deleted(self, paths: list):
        """Files trashed in the file browser leave the database too."""
        db = self.db_settings.database_path
        if not db.exists() or self._database_busy_reason():
            return
        gone = database.frames_under(db, paths)
        if gone:
            database.delete_frames(db, gone)
            self._on_database_changed()

    def _on_browser_renamed(self, old: str, new: str):
        db = self.db_settings.database_path
        if db.exists() and not self._database_busy_reason() and database.rename_frames(db, old, new):
            self._on_database_changed()

    def _database_busy_reason(self) -> str | None:
        if self._update_dialog is not None and self._update_dialog.is_running():
            return "The database is being updated - delete frames when the update has finished."
        return None

    def _on_database_changed(self):
        self._update_lamp()
        path = self.db_settings.database_path
        self.selection_tab.set_database_path(path)
        for window in (self._inspect_window, self._sky_window):
            if window is not None:
                window.set_database_path(path)

    def closeEvent(self, event):
        if self._pipeline_run is not None and self._pipeline_run.is_running():
            self.statusBar().showMessage("The pipeline is still running - wait for it to finish before closing.")
            event.ignore()
            return
        if self._update_dialog is not None:
            self._update_dialog.stop_and_wait()
        for window in (self._inspect_window, self._sky_window, self._hotpixel_dialog):
            if window is not None:
                window.close()  # the mask dialog stops its process
        super().closeEvent(event)

    # ------------------------------------------------------- cuts/scale/color

    def _set_cuts_mode(self, mode: str):
        if self._image is None:
            return
        data = self._display_data()
        if mode == "auto":
            lowcut, highcut = stf_cuts(data, self._stats)
        elif mode == "minmax":
            lowcut, highcut = minmax_cuts(data)
        elif mode == "zscale":
            lowcut, highcut = zscale_cuts(data)
        elif mode.startswith("pct"):
            lowcut, highcut = percentile_cuts(data, float(mode[3:]))
        else:
            return
        self._apply_cuts(lowcut, highcut)

    def _apply_cuts(self, lowcut: float, highcut: float):
        self.image_canvas.lowcut = lowcut
        self.image_canvas.highcut = highcut
        self._update_midtone()
        self.image_canvas.update()
        self.histogram_widget.set_cuts(lowcut, highcut)
        if self._last_cursor is not None:
            self._on_cursor_moved(*self._last_cursor)

    def _update_midtone(self):
        """STF stretch: put the sky background (median) at N.I.N.A.'s 20 %
        grey for whatever cuts are active."""
        if self._colormap == ISOPY_NAME:
            midtone = 0.5  # IsoPy's colour stops sit at linear flux levels
        else:
            midtone = stf_midtone(self._stats[0], self.image_canvas.lowcut, self.image_canvas.highcut)
        self.image_canvas.midtone = midtone
        self.cutout_widget.midtone = midtone

    def _set_stretch(self, name: str):
        self.image_canvas.stretch_name = name
        self.image_canvas.update()
        self.cutout_widget.stretch_name = name
        if self._last_cursor is not None:
            self._on_cursor_moved(*self._last_cursor)

    def _apply_lut(self):
        lut = active_lut(self._colormap, self._invert, self._isopy_lut)
        self.image_canvas.colormap_name = self._colormap
        self.image_canvas.lut = lut
        self.cutout_widget.colormap_name = self._colormap
        self.cutout_widget.lut = lut
        self.image_canvas.update()
        if self._last_cursor is not None:
            self._on_cursor_moved(*self._last_cursor)

    def _enter_isopy(self) -> tuple[float, float]:
        """IsoPy's per-image table and its surface-brightness cuts (22-27
        mag/arcsec² from the header's ZP and pixel scale)."""
        vmin, vmax, stops = isopy_cuts_and_stops(self._image.header, self._image.wcs)
        self._isopy_lut = build_isopy_lut(stops)
        return vmin, vmax

    def _set_colormap(self, name: str):
        previous = self._colormap
        self._colormap = name
        if name in self._colormap_actions:
            self._colormap_actions[name].setChecked(True)
        if self._image is not None and name != previous:
            if name == ISOPY_NAME:
                self._pre_isopy_cuts = (self.image_canvas.lowcut, self.image_canvas.highcut)
                self._apply_cuts(*self._enter_isopy())
            elif previous == ISOPY_NAME and self._pre_isopy_cuts is not None:
                # leaving IsoPy brings the user's own cuts back
                self._apply_cuts(*self._pre_isopy_cuts)
                self._pre_isopy_cuts = None
        self._update_midtone()
        self._apply_lut()

    def _set_inverted(self, inverted: bool):
        self._invert = bool(inverted)
        self.invert_action.setChecked(self._invert)
        self._apply_lut()

    def _on_camera_profile_changed(self, profile: dict):
        overscan = profile.get("overscan") or {}
        self.overscan_tab.set_region(overscan.get("rows"), overscan.get("cols"))
        crop = profile.get("crop") or {}
        self.crop_tab.set_region(crop.get("rows"), crop.get("cols"))
        self.mask_tab.set_saturation_default(profile.get("saturation"))

    # --------------------------------------------------------------- run

    def _on_color_composite(self):
        """File ▸ Color Composite: one dialog, kept open alongside the main window."""
        from .widgets.composite_dialog import CompositeDialog

        if getattr(self, "_composite_dialog", None) is None:
            self._composite_dialog = CompositeDialog(self.run_panel.pipeline_location(), parent=self)
        self._composite_dialog.show()
        self._composite_dialog.raise_()
        self._composite_dialog.activateWindow()

    def _steps_before_resampling(self) -> list:
        """The tabs of the steps an archived run skips (its frames went through them already)."""
        return [self.overscan_tab, self.crop_tab, self.bias_tab, self.dark_tab, self.flat_tab,
                self.mask_tab, self.wcs_tab, self.quality_tab]

    def _on_archived_toggled(self, on: bool):
        """Use Archived: the steps before the resampling unticked and greyed out (and Selection,
        whose nights are not used), as they were again without it. Their remembered choice
        (QSettings) stays: the next session starts with the current run."""
        for tab in self._steps_before_resampling():
            check = tab.enabled_check
            check.blockSignals(True)  # not into QSettings
            if on:
                self._steps_before_archived.setdefault(tab, check.isChecked())
                check.setChecked(False)
            elif tab in self._steps_before_archived:
                check.setChecked(self._steps_before_archived.pop(tab))
            check.blockSignals(False)
            tab._apply_title_color()
            tab.setEnabled(not on)
        self.selection_tab.setEnabled(not on)

    def _archived_selection(self) -> dict | None:
        """Selection's part of the config for a run on archived runs: their target, filter and
        nights, and the frames to resample. None (with a status message) if that cannot run."""
        runs = self.files_tab.archived_runs()
        if not runs:
            self.statusBar().showMessage("Use Archived: tick at least one run in Select Files (or untick Use Archived).")
            return None
        if not self.resampling_tab.is_active():
            self.statusBar().showMessage("Use Archived starts at the resampling - tick Resampling too.")
            return None
        try:
            selection = archived.summary(runs)
            frames, _notes = archived.frames(runs)
        except archived.ArchiveError as exc:
            self.statusBar().showMessage(f"Use Archived: {exc}")
            return None
        if not selection["object"]:
            self.statusBar().showMessage(f"Use Archived: no target in {runs[0] / archived.CONFIG_NAME}")
            return None
        selection["lights"] = []  # nothing to reduce
        selection["archived"] = [str(run) for run in runs]
        selection["archived_frames"] = len(frames)
        return selection

    def _on_run_clicked(self):
        if self._pipeline_run is not None and self._pipeline_run.is_running():
            self.statusBar().showMessage("The pipeline is already running.")
            return
        location = self.run_panel.pipeline_location()
        if location is None:
            self.statusBar().showMessage("Select a pipeline location before running.")
            return

        use_archived = self.files_tab.use_archived()
        if use_archived:
            selection = self._archived_selection()
            if selection is None:
                return
        else:
            selection = self.selection_tab.selection()
        object_name = selection["object"]
        if not use_archived and (not object_name or not selection["lights"]):
            self.statusBar().showMessage("Select a target and at least one night in Selection before running.")
            return
        filter_name = selection["filter"] or "NOFILTER"
        # (an archived run's frames have their weight maps already: Use Archived turns the Mask tab off)
        hotpixel_mask = self.app_settings.hotpixel_mask if self.mask_tab.use_hotpixels() else None
        if self.mask_tab.use_hotpixels():
            if hotpixel_mask is None:
                self.statusBar().showMessage(
                    "No hot-pixel mask - Hot Pixel ▸ Create Mask… or Set Mask…, or untick Hot Pixel Mask in Mask."
                )
                return
            if not hotpixel_mask.is_file():
                self.statusBar().showMessage(
                    f"Hot-pixel mask {hotpixel_mask} not found - set another one or untick Hot Pixel Mask in Mask."
                )
                return
        if self.mask_tab.mask_saturated() and self.mask_tab.saturation() is None:
            self.statusBar().showMessage(
                "Saturated Pixels needs a saturation level - set it in Mask (or as saturation in the camera profile)."
            )
            return
        if self.mask_tab.mask_satellites() and not self.mask_tab.maskfits:
            self.statusBar().showMessage("Mask Satellites needs maskfits (pip install maskfits) - not found.")
            return
        if self.coadd_tab.is_active() and not self.resampling_tab.is_active():
            self.statusBar().showMessage("Coadd stacks the resampled frames - tick Resampling too, or untick Coadd.")
            return
        if self.background_tab.is_active():
            if not self.resampling_tab.is_active():
                self.statusBar().showMessage(
                    "Background works on the resampled frames - tick Resampling too, or untick Background."
                )
                return
            if not self.mask_tab.maskfits:
                self.statusBar().showMessage("Background needs maskfits for the source mask (pip install maskfits) - not found.")
                return
            reference = self.background_tab.reference()
            if reference and not Path(reference).expanduser().is_file():
                self.statusBar().showMessage(f"Background reference not found: {reference}")
                return

        date_str = datetime.now().strftime("%Y%m%d")
        base_name = f"{_slug(object_name)}_{_slug(filter_name)}_{date_str}"
        version = 1
        while (location / f"{base_name}_V{version}").exists():
            version += 1
        pipeline_dir = location / f"{base_name}_V{version}"
        pipeline_dir.mkdir(parents=True)

        options = self.run_panel.options()
        config = {
            "object": selection["object"],
            "filter": selection["filter"],
            "exptime": selection["exptime"],
            "date": selection["date"],
            "nights": selection["nights"],
            "database": str(self.selection_tab.database_path or self.db_settings.database_path),
            "lights": selection["lights"],  # the files this run loads
            # Select Files: the current run (reduced here) or archived runs, whose reduced frames are resampled
            "files": {"source": "archived", "runs": selection["archived"]} if use_archived else {"source": "current"},
            "camera_profile": str(self.profiles_tab.camera_profile_path)
            if self.profiles_tab.camera_profile_path
            else None,
            "telescope_profile": str(self.profiles_tab.telescope_profile_path)
            if self.profiles_tab.telescope_profile_path
            else None,
            # copied as <frame>.weight.fits for every light (Hot Pixel menu)
            "hotpixel_mask": str(hotpixel_mask) if hotpixel_mask else None,
            # Mask Satellites: maskfits after the reduction, its masks onto the weight maps
            "mask": {"enabled": self.mask_tab.is_active(), **self.mask_tab.settings()},
            "delete_tmp": options["delete_tmp"],
            "inspect_tmp": options["inspect_tmp"],
            "overscan": {"enabled": self.overscan_tab.is_active(), **self.overscan_tab.region()},
            "crop": {"enabled": self.crop_tab.is_active(), **self.crop_tab.region()},
            "bias": {"enabled": self.bias_tab.is_active(), **self.bias_tab.settings()},
            "dark": {"enabled": self.dark_tab.is_active(), **self.dark_tab.settings()},
            "flat": {"enabled": self.flat_tab.is_active(), **self.flat_tab.settings()},
            "wcs": {"enabled": self.wcs_tab.is_active(), **self.wcs_tab.settings()},
            "quality": {"enabled": self.quality_tab.is_active(), **self.quality_tab.settings()},
            "resampling": {"enabled": self.resampling_tab.is_active(), **self.resampling_tab.settings()},
            "background": {"enabled": self.background_tab.is_active(), **self.background_tab.settings()},
            "coadd": {"enabled": self.coadd_tab.is_active(), **self.coadd_tab.settings()},
            "pipeline_dir": str(pipeline_dir),
            # masters are shared by all runs in this location and reused when the settings match
            "master_dir": str(self.app_settings.master_dir),
            "nproc": options["nproc"],
            "refcat_dir": str(self.app_settings.refcat_dir),
        }
        with open(pipeline_dir / "config.yaml", "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        # pipeline.sh on this directory: the basic reduction first,
        # then SExtractor + SCAMP, SWarp resampling, background and coadd, as config.yaml says
        command = astropype_pipeline.command(pipeline_dir, python=self._pipeline_python)
        with log_to_file(astropype_pipeline.log_path(pipeline_dir)):  # the script appends to it
            logger.info(f"astroreduce: pipeline run started -> {pipeline_dir}")
            logger.info(f"astroreduce: running {' '.join(command)}")
        run = PipelineProcess(pipeline_dir, command, parent=self)
        run.output.connect(self.console_widget.append_line)
        run.progressed.connect(self._on_pipeline_progress)
        run.finished.connect(self._on_pipeline_finished)
        run.pausedChanged.connect(self._on_pipeline_paused)
        self._pipeline_run = run
        QSettings().setValue(LAST_RUN_KEY, str(pipeline_dir))
        self.file_browser.set_directory(pipeline_dir)
        self._set_running(True)
        source = f" (archived: {selection['archived_frames']} frames of {len(selection['archived'])} runs)" if use_archived else ""
        self.statusBar().showMessage(f"Pipeline running -> {pipeline_dir}{source}")
        run.start()
        self._update_lamp()

    # --------------------------------------------------------- hot pixels

    def _update_hotpixel_menu(self):
        mask = self.app_settings.hotpixel_mask
        if mask is None:
            self.current_mask_action.setText("Current: no mask")
        elif not mask.is_file():
            self.current_mask_action.setText(f"Current: {mask.name} (missing!)")
        else:
            self.current_mask_action.setText(f"Current: {mask.name}")
        self.no_mask_action.setEnabled(mask is not None)
        self.show_mask_action.setEnabled(mask is not None and mask.is_file())
        self.mask_tab.set_hotpixel_mask(mask)

    def set_hotpixel_mask(self, path):
        """The mask the pipeline uses from now on (None: no hot-pixel weights)."""
        self.app_settings.hotpixel_mask = Path(path) if path else None
        self._update_hotpixel_menu()
        if path:
            try:
                summary = mask_summary(path)
            except OSError:
                summary = Path(path).name
            self.statusBar().showMessage(f"Hot-pixel mask: {summary}")
        else:
            self.statusBar().showMessage("No hot-pixel mask: the pipeline writes no weight maps")

    def _on_create_hotpixel_mask(self):
        if self._hotpixel_dialog is not None and self._hotpixel_dialog.is_running():
            self._hotpixel_dialog.show()
            self._hotpixel_dialog.raise_()
            return
        db_path = self.selection_tab.database_path or self.db_settings.database_path
        if not db_path or not Path(db_path).exists():
            self.statusBar().showMessage("No database yet - run Database ▸ Update first.")
            return
        try:
            darks = dark_table(database.load(Path(db_path)))
        except Exception as exc:
            self.statusBar().showMessage(f"Cannot read the database {db_path}: {exc}")
            return
        try:  # the mask is named after the camera: <master dir>/qhy_hotpixel.fits
            prefix = file_prefix(self.profiles_tab.camera_profile)
        except ValueError as exc:
            self.statusBar().showMessage(f"Cannot name the hot-pixel mask: {exc}")
            return
        dialog = CreateMaskDialog(darks, self.app_settings.hotpixel_path(prefix), self._pipeline_python, self)
        dialog.maskCreated.connect(self._on_hotpixel_mask_created)
        self._hotpixel_dialog = dialog
        dialog.show()

    def _on_hotpixel_mask_created(self, path: str, use: bool):
        self._refresh_browser_in(Path(path).parent)
        if use:
            self.set_hotpixel_mask(path)
        else:
            self.statusBar().showMessage(f"Hot-pixel mask saved: {path}")

    def _on_set_hotpixel_mask(self):
        current = self.app_settings.hotpixel_mask
        start = current.parent if current and current.parent.is_dir() else self.app_settings.master_dir
        if not start.is_dir():
            start = Path.home()
        path, _ = QFileDialog.getOpenFileName(
            self, "Set Hot-Pixel Mask", str(start), "FITS files (*.fits *.fit *.fts)"
        )
        if path:
            self.set_hotpixel_mask(path)

    def _on_show_hotpixel_mask(self):
        mask = self.app_settings.hotpixel_mask
        if mask is not None and mask.is_file():
            self._load_image(str(mask))

    def _on_settings(self):
        if SettingsDialog(self.app_settings, self).exec() == SettingsDialog.Accepted:
            self.statusBar().showMessage(f"Master files: {self.app_settings.master_dir}")

    def _show_work_dir(self):
        """File browser -> the work directory of the latest run, also from an
        earlier session (else the pipeline location)."""
        last = QSettings().value(LAST_RUN_KEY, "")
        if last and Path(last).is_dir():
            self.file_browser.set_directory(last)
            return
        location = self.run_panel.pipeline_location()
        if location is None or not location.is_dir():
            self.statusBar().showMessage("No run yet - select a pipeline location and run the pipeline first.")
            return
        self.file_browser.set_directory(location)

    def _show_master_dir(self):
        """File browser -> the master files shared by all runs (Settings, default ~/.astroreduce/master)."""
        masters = self.app_settings.master_dir
        if not masters.is_dir():
            self.statusBar().showMessage(f"No master files yet - the first run creates {masters}")
            return
        self.file_browser.set_directory(masters)

    def _set_running(self, running: bool):
        button = self.run_panel.run_btn
        button.setEnabled(not running)
        button.setText("RUNNING …" if running else "▶  RUN PIPELINE")
        self.run_panel.pause_btn.setEnabled(running)
        self.run_panel.pause_btn.setText("❚❚")
        self._update_lamp()

    def _update_lamp(self):
        """Banner lamp: paused / running pipeline, database update, else standby."""
        run = self._pipeline_run
        if run is not None and run.is_running():
            self.banner.set_status(PAUSED if run.paused else RUNNING)
        elif self._update_dialog is not None and self._update_dialog.is_running():
            self.banner.set_status("updating database")
        else:
            self.banner.set_status(STANDBY)

    def _on_pause_clicked(self):
        run = self._pipeline_run
        if run is None or not run.is_running():
            return
        if run.paused:
            run.resume()
        else:
            run.pause()

    def _on_pipeline_paused(self, paused: bool):
        self.run_panel.pause_btn.setText("▶" if paused else "❚❚")
        self.run_panel.run_btn.setText("PAUSED" if paused else "RUNNING …")
        self.statusBar().showMessage("Pipeline paused - press ▶ to continue" if paused else "Pipeline continues")
        with log_to_file(astropype_pipeline.log_path(self._pipeline_run.pipeline_dir)):
            logger.info("astroreduce: pipeline paused" if paused else "astroreduce: pipeline resumed")
        self._update_lamp()

    def _on_pipeline_progress(self, step: int, total: int, text: str):
        self.statusBar().showMessage(f"Pipeline [{step}/{total}] {text}")
        self._refresh_browser_in(self._pipeline_run.pipeline_dir)

    def _refresh_browser_in(self, directory: Path):
        """Refresh the file browser if it is showing `directory` or a folder in it."""
        directory = Path(directory).resolve()
        current = self.file_browser.current_dir
        if current == directory or directory in current.parents:
            self.file_browser.refresh()

    def _on_pipeline_finished(self, exit_code: int):
        self._set_running(False)
        pipeline_dir = self._pipeline_run.pipeline_dir
        self._refresh_browser_in(pipeline_dir)
        logfile = astropype_pipeline.log_path(pipeline_dir)
        if exit_code != 0:
            with log_to_file(logfile):
                logger.error(f"astroreduce: pipeline failed (exit code {exit_code}), see {logfile}")
            self.statusBar().showMessage(f"Pipeline failed (exit code {exit_code}) - see {logfile}")
            return
        reduced = sorted(f for f in (pipeline_dir / "reduced").glob("*.fits") if not f.name.endswith(WEIGHT_SUFFIX))
        with log_to_file(logfile):
            logger.info(f"astroreduce: pipeline finished, {len(reduced)} reduced frames in {pipeline_dir / 'reduced'}")
        stack = pipeline_dir / "coadd" / f"{pipeline_dir.name}.fits"
        if stack.exists():
            with log_to_file(logfile):
                logger.info(f"astroreduce: stack {stack}")
            self._load_image(str(stack))
            self.statusBar().showMessage(f"Pipeline finished: stack of {len(reduced)} frames -> {stack}")
        elif reduced:
            self._load_image(str(reduced[0]))
            self.statusBar().showMessage(f"Pipeline finished: {len(reduced)} reduced frames in {reduced[0].parent}")
        else:
            self.statusBar().showMessage(f"Pipeline finished -> {pipeline_dir}")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", text) or "NA"
