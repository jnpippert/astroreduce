"""Database > Plot: every observed target on a zoomable Mollweide all-sky
map, coloured by total exposure, with one footprint outline per target
(the union of its frames, precomputed at database update - see
astroreduce.archive.fields), constellation figures and an exposure-depth
map of the selected field.

The map is projected by hand (see projection.py) onto an ordinary Axes, so
it can be zoomed (scroll wheel) and panned (drag) down to single footprints.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from astroreduce import archive as database

from astropype.logger import logger

from . import constellations, projection, sky_survey
from ..theme import AMBER, BG_DEEP, BORDER_LIGHT, CREAM, MUSTARD, ORANGE, TEAL, TEXT_DIM, TEXT_SECONDARY, heat_cmap, mpl_rc

ALL = "All filters"
OBLIQUITY = np.radians(23.4392911)

ZOOM_STEP = 1.35
MIN_VIEW_DEG = 0.2  # narrowest view width
DETAIL_VIEW_DEG = 12.0  # below this the map switches to footprint detail
FIELD_VIEW_DEG = 3.0  # width when zooming onto a field
FULL_XLIM = (-projection.X_MAX * 1.02, projection.X_MAX * 1.02)
FULL_YLIM = (-projection.Y_MAX * 1.04, projection.Y_MAX * 1.04)
RA_STEPS = [30, 15, 7.5, 3.75, 2.5, 1.25, 0.5, 0.25, 0.125, 1 / 24, 1 / 48]  # deg; 2h .. 5s
CLICK_PX = 4


# ------------------------------------------------------------------ geometry


def _galactic_plane():
    gal = SkyCoord(l=np.linspace(0, 360, 1441) * u.deg, b=np.zeros(1441) * u.deg, frame="galactic").icrs
    return gal.ra.deg, gal.dec.deg


def _ecliptic():
    lam = np.radians(np.linspace(0, 360, 1441))
    ra = np.degrees(np.arctan2(np.sin(lam) * np.cos(OBLIQUITY), np.cos(lam))) % 360
    dec = np.degrees(np.arcsin(np.sin(OBLIQUITY) * np.sin(lam)))
    return ra, dec


def _sexagesimal(ra, dec) -> tuple[str, str]:
    return (
        Angle(ra, u.deg).to_string(unit=u.hourangle, sep=":", precision=0, pad=True),
        Angle(dec, u.deg).to_string(sep=":", precision=0, alwayssign=True, pad=True),
    )


def _ra_label(ra_deg: float, step: float) -> str:
    total = round(ra_deg / 15 * 3600) % (24 * 3600)  # seconds of time
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    if step >= 15:
        return f"{h}h"
    if step >= 0.25:
        return f"{h}h{m:02d}m"
    return f"{h}h{m:02d}m{s:02d}s"


def _dec_label(dec_deg: float, step: float) -> str:
    sign = "−" if dec_deg < -1e-9 else "+" if dec_deg > 1e-9 else ""
    d, m = divmod(round(abs(dec_deg) * 60), 60)
    return f"{sign}{d}°" if step >= 1 else f"{sign}{d}°{m:02d}'"


def _exposure_unit(seconds_max: float) -> tuple[float, str]:
    if seconds_max >= 2 * 3600:
        return 3600.0, "h"
    if seconds_max >= 120:
        return 60.0, "min"
    return 1.0, "s"


def _constellation_lines():
    """Great-circle constellation segments projected to map coords, split at
    the map edge. Returns (segments, star_xy, labels)."""
    segments = []
    for _, ra1, dec1, ra2, dec2 in constellations.segments():
        ra, dec = projection.great_circle(ra1, dec1, ra2, dec2, steps=24)
        x, y = projection.project_curve(ra, dec)
        breaks = np.where(np.isnan(x))[0]
        for part_x, part_y in zip(np.split(x, breaks), np.split(y, breaks)):
            keep = ~np.isnan(part_x)
            if keep.sum() >= 2:
                segments.append(np.column_stack([part_x[keep], part_y[keep]]))
    stars = np.array(list(constellations.STARS.values()))
    star_xy = np.column_stack(projection.project(stars[:, 0], stars[:, 1]))
    labels = []
    for name in constellations.FIGURES:
        ra, dec = constellations.label_position(name)
        labels.append((name, *projection.project(ra, dec)))
    return segments, star_xy, labels


# ------------------------------------------------------------------- window


class _SurveyRelay(QObject):
    """Carries finished survey downloads from the worker thread to the GUI."""

    done = Signal(object, object)  # (key, Future)



class SkyPlotWindow(QMainWindow):
    def __init__(self, database_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Database · Sky Coverage")
        self.resize(1500, 840)
        self._database_path = Path(database_path)
        self._frames = pd.DataFrame()
        self._target_footprints = pd.DataFrame(columns=database.FIELD_COLUMNS)
        self._fields = pd.DataFrame()
        self._field_xy = np.empty((0, 2))
        self._selected: str | None = None
        self._sky_ax = None
        self._highlight = None
        self._overview_artists: list = []  # halos + filled markers
        self._detail_artists: list = []  # hollow rings
        self._constellation_artists: list = []
        self._grid_artists: list = []
        self._drag = None  # (x_px, y_px, xlim, ylim) while the mouse is down
        self._dragged = False

        # sky-survey background (HiPS via CDS hips2fits), fetched in the background
        self._settings = QSettings()
        self._survey_images: dict = {}  # key -> sky_survey.SkyImage
        self._survey_pending: set = set()
        self._survey_artist = None
        self._survey_error = None
        self._executor = None  # created on first download
        self._survey_relay = _SurveyRelay()
        self._survey_relay.done.connect(self._on_survey_done)
        self._survey_timer = QTimer(self)
        self._survey_timer.setSingleShot(True)
        self._survey_timer.setInterval(200)  # wait until zooming/panning pauses
        self._survey_timer.timeout.connect(self._update_survey)
        self._fetch_allsky = sky_survey.fetch_allsky  # replaceable in tests
        self._fetch_cutout = sky_survey.fetch_cutout

        matplotlib.rcParams.update(mpl_rc())
        self._cmap = heat_cmap()
        self._constellation_geometry = _constellation_lines()

        heading = QLabel("SKY COVERAGE")
        heading.setObjectName("heading")
        self.filter_combo = QComboBox()
        self.filter_combo.setMinimumWidth(120)
        self.filter_combo.currentIndexChanged.connect(self._redraw)
        self.constellations_check = QCheckBox("Constellations")
        self.constellations_check.setChecked(True)
        self.constellations_check.toggled.connect(self._on_constellations_toggled)
        self.survey_check = QCheckBox("Sky survey")
        self.survey_check.setToolTip("Survey image under the map (HiPS from CDS, cached in ~/.astroreduce/hips)")
        self.survey_check.setChecked(self._settings.value("skyplot/survey_enabled", True, type=bool))
        self.survey_check.toggled.connect(self._on_survey_settings_changed)
        self.survey_combo = QComboBox()
        self.survey_combo.addItems(list(sky_survey.SURVEYS))
        saved = self._settings.value("skyplot/survey", sky_survey.DEFAULT_SURVEY, type=str)
        self.survey_combo.setCurrentText(saved if saved in sky_survey.SURVEYS else sky_survey.DEFAULT_SURVEY)
        self.survey_combo.currentTextChanged.connect(self._on_survey_settings_changed)
        self.cursor_label = QLabel("")
        self.cursor_label.setObjectName("fieldValue")
        self.cursor_label.setMinimumWidth(260)
        hint = QLabel("scroll: zoom · drag: pan · double-click: zoom to field / reset")
        hint.setObjectName("panelTitle")
        self.survey_label = QLabel("")
        self.survey_label.setObjectName("panelTitle")
        reset_btn = QPushButton("Reset View")
        reset_btn.clicked.connect(self.reset_view)
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.reload)
        save_btn = QPushButton("Save Image…")
        save_btn.clicked.connect(self._save)

        top = QHBoxLayout()
        top.addWidget(heading)
        top.addSpacing(16)
        filter_label = QLabel("Filter")
        filter_label.setObjectName("panelTitle")
        top.addWidget(filter_label)
        top.addWidget(self.filter_combo)
        top.addSpacing(12)
        top.addWidget(self.constellations_check)
        top.addSpacing(12)
        top.addWidget(self.survey_check)
        top.addWidget(self.survey_combo)
        top.addStretch(1)
        top.addWidget(self.cursor_label)
        top.addSpacing(12)
        top.addWidget(reset_btn)
        top.addWidget(reload_btn)
        top.addWidget(save_btn)

        # all-sky map
        self.sky_figure = Figure(figsize=(10, 5.6))
        self.sky_canvas = FigureCanvasQTAgg(self.sky_figure)
        self.sky_canvas.setFocusPolicy(Qt.StrongFocus)
        self.sky_canvas.mpl_connect("scroll_event", self._on_scroll)
        self.sky_canvas.mpl_connect("button_press_event", self._on_press)
        self.sky_canvas.mpl_connect("button_release_event", self._on_release)
        self.sky_canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.sky_canvas.mpl_connect("resize_event", lambda _e: self._sky_ax and self._set_view(
            self._sky_ax.get_xlim(), self._sky_ax.get_ylim()))

        sky_panel = QWidget()
        sky_layout = QVBoxLayout(sky_panel)
        sky_layout.setContentsMargins(0, 0, 0, 0)
        sky_layout.setSpacing(2)
        sky_layout.addWidget(self.sky_canvas, 1)
        footer = QHBoxLayout()
        footer.addWidget(self.survey_label)
        footer.addStretch(1)
        footer.addWidget(hint)
        sky_layout.addLayout(footer)

        # field list + depth map
        self.field_table = QTableWidget(0, 4)
        self.field_table.setHorizontalHeaderLabels(["Target", "Frames", "Σ Exp", "Filters"])
        self.field_table.verticalHeader().setVisible(False)
        self.field_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.field_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.field_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.field_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.field_table.verticalHeader().setDefaultSectionSize(22)
        self.field_table.setToolTip("double-click to zoom the map onto a field")
        self.field_table.itemSelectionChanged.connect(self._on_table_selection)
        self.field_table.cellDoubleClicked.connect(lambda row, _col: self.zoom_to_field(self._fields.iloc[row]["object"]))

        self.field_figure = Figure(figsize=(5, 5))
        self.field_canvas = FigureCanvasQTAgg(self.field_figure)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        fields_label = QLabel("FIELDS")
        fields_label.setObjectName("panelTitle")
        right_layout.addWidget(fields_label)
        right_layout.addWidget(self.field_table, 2)
        right_layout.addWidget(self.field_canvas, 5)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(sky_panel)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([980, 520])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        self.setCentralWidget(central)

        self.reload()

    # ----------------------------------------------------------------- data

    def set_database_path(self, path: Path):
        self._database_path = Path(path)
        self.reload()

    def reload(self):
        if not self._database_path.exists():
            self._frames = pd.DataFrame(columns=list(database.SCHEMA))
            self._target_footprints = pd.DataFrame(columns=database.FIELD_COLUMNS)
        else:
            df = database.load(self._database_path)
            # cached per-target outlines (rebuilt here only if the database
            # changed without an update, e.g. edited by hand)
            self._target_footprints = database.load_fields(self._database_path, df)
            self._frames = database.light_frames(df).dropna(subset=database.FOOTPRINT_COLUMNS)
        current = self.filter_combo.currentText()
        self.filter_combo.blockSignals(True)
        self.filter_combo.clear()
        self.filter_combo.addItem(ALL)
        self.filter_combo.addItems(sorted(self._frames["filter"].dropna().unique()))
        index = self.filter_combo.findText(current)
        self.filter_combo.setCurrentIndex(max(index, 0))
        self.filter_combo.blockSignals(False)
        self._redraw()

    def _current_frames(self) -> pd.DataFrame:
        if self.filter_combo.currentText() in ("", ALL):
            return self._frames
        return self._frames[self._frames["filter"] == self.filter_combo.currentText()]

    def _build_fields(self) -> pd.DataFrame:
        """Targets for the current filter, from the precomputed footprints."""
        current = self.filter_combo.currentText()
        return database.fields_for_filter(self._target_footprints, None if current in ("", ALL) else current)

    # -------------------------------------------------------------- drawing

    def _redraw(self):
        view = None
        if self._sky_ax is not None:
            view = (self._sky_ax.get_xlim(), self._sky_ax.get_ylim())
        frames = self._current_frames()
        self._fields = self._build_fields()
        self._fill_table()
        self._draw_sky(frames)
        if view is not None:
            self._set_view(*view)
        if self._selected not in set(self._fields["object"]):
            self._selected = self._fields["object"].iloc[0] if len(self._fields) else None
        self._select(self._selected)

    def _fill_table(self):
        scale, unit = _exposure_unit(self._fields["exposure"].max() if len(self._fields) else 0)
        self.field_table.blockSignals(True)
        self.field_table.setRowCount(len(self._fields))
        self.field_table.setHorizontalHeaderLabels(["Target", "Frames", f"Σ Exp [{unit}]", "Filters"])
        for row, field in self._fields.iterrows():
            values = [field["object"].upper(), str(field["frames"]), f"{field['exposure'] / scale:.1f}", field["filters"]]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (1, 2):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.field_table.setItem(row, col, item)
        self.field_table.blockSignals(False)

    def _norm(self, values: np.ndarray):
        lo, hi = float(np.min(values)), float(np.max(values))
        if lo <= 0 or hi / lo < 8:
            return Normalize(vmin=0, vmax=hi if hi > 0 else 1)
        return LogNorm(vmin=lo, vmax=hi)

    def _draw_sky(self, frames: pd.DataFrame):
        fig = self.sky_figure
        fig.clear()
        ax = fig.add_axes([0.01, 0.15, 0.98, 0.78])
        self._sky_ax = ax
        ax.set_axis_off()
        ax.set_autoscale_on(False)  # limits are only ever set by _set_view
        self._overview_artists, self._detail_artists, self._grid_artists = [], [], []
        self._highlight = None
        self._survey_artist = None  # fig.clear() removed it

        # sky disc
        ox, oy = projection.outline()
        ax.add_patch(Polygon(np.column_stack([ox, oy]), closed=True, facecolor=BG_DEEP, edgecolor=BORDER_LIGHT, lw=1.0, zorder=0))

        x, y = projection.project_curve(*_galactic_plane())
        ax.plot(x, y, color=TEAL, lw=0.9, ls=(0, (5, 3)), alpha=0.7, label="Galactic plane", zorder=2)
        x, y = projection.project_curve(*_ecliptic())
        ax.plot(x, y, color=MUSTARD, lw=0.9, ls=(0, (1, 2)), alpha=0.8, label="Ecliptic", zorder=2)
        self._draw_constellations(ax)

        title = f"{len(self._fields)} TARGETS  ·  {int(self._fields['frames'].sum())} FRAMES"
        if self.filter_combo.currentText() not in ("", ALL):
            title += f"  ·  FILTER {self.filter_combo.currentText()}"
        ax.text(0.0, 1.03, title, transform=ax.transAxes, color=ORANGE, fontsize=10, fontweight="bold")

        if len(self._fields) == 0:
            self._field_xy = np.empty((0, 2))
            ax.text(0, 0, "NO FOOTPRINTS IN DATABASE", ha="center", va="center", color=TEXT_DIM, fontsize=12)
        else:
            scale, _unit = _exposure_unit(self._fields["exposure"].max())
            norm = self._norm(self._fields["exposure"].to_numpy() / scale)
            self._draw_footprints(ax, norm, scale)
            self._draw_fields(ax, fig)

        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.07), ncol=3, frameon=False)
        self._set_view(FULL_XLIM, FULL_YLIM)

    def _draw_constellations(self, ax):
        segments, star_xy, labels = self._constellation_geometry
        visible = self.constellations_check.isChecked()
        lines = LineCollection(segments, colors=TEXT_SECONDARY, linewidths=0.6, alpha=0.45, zorder=1)
        stars = ax.scatter(star_xy[:, 0], star_xy[:, 1], s=4, color=CREAM, alpha=0.7, linewidths=0, zorder=1)
        ax.add_collection(lines)
        artists = [lines, stars]
        for name, lx, ly in labels:
            artists.append(
                ax.text(lx, ly, name.upper(), color=TEXT_SECONDARY, alpha=0.75, fontsize=6.5,
                        ha="center", va="center", zorder=1, clip_on=True)
            )
        for artist in artists:
            artist.set_visible(visible)
        self._constellation_artists = artists

    def _draw_footprints(self, ax, norm, scale: float):
        """One patch per target: the union outline of all its frames,
        filled in its exposure colour (holes stay open)."""
        patches, colours = [], []
        for outline, exposure in zip(self._fields["outline"], self._fields["exposure"]):
            vertices, codes = [], []
            for polygon in outline:
                for ring in polygon:
                    lon = projection.ra_to_lon(ring[:, 0])
                    if np.ptp(lon) > np.pi:  # straddles the map edge
                        continue
                    px, py = projection.project(ring[:, 0], ring[:, 1])
                    vertices.append(np.column_stack([px, py]))
                    ring_codes = np.full(len(px), MplPath.LINETO, dtype=np.uint8)
                    ring_codes[0], ring_codes[-1] = MplPath.MOVETO, MplPath.CLOSEPOLY
                    codes.append(ring_codes)
            if not vertices:
                continue
            patches.append(PathPatch(MplPath(np.vstack(vertices), np.concatenate(codes))))
            colours.append(self._cmap(norm(exposure / scale)))
        if not patches:
            return
        colours = np.array(colours)
        faces = colours.copy()
        faces[:, 3] = 0.35
        ax.add_collection(
            PatchCollection(patches, match_original=False, facecolors=faces, edgecolors=colours,
                            linewidths=1.1, zorder=3)
        )

    def _draw_fields(self, ax, fig):
        scale, unit = _exposure_unit(self._fields["exposure"].max())
        exposure = self._fields["exposure"].to_numpy() / scale
        norm = self._norm(exposure)
        x, y = projection.project(self._fields["ra"].to_numpy(), self._fields["dec"].to_numpy())
        self._field_xy = np.column_stack([x, y])

        for size, alpha in ((900, 0.08), (380, 0.16)):
            self._overview_artists.append(
                ax.scatter(x, y, s=size, c=exposure, cmap=self._cmap, norm=norm, alpha=alpha, linewidths=0, zorder=4)
            )
        markers = ax.scatter(x, y, s=46, c=exposure, cmap=self._cmap, norm=norm, edgecolors=CREAM, linewidths=0.7, zorder=5)
        self._overview_artists.append(markers)
        # zoomed in: small hollow rings, so the footprints underneath stay visible
        rings = ax.scatter(x, y, s=30, facecolors="none", edgecolors=self._cmap(norm(exposure)), linewidths=1.2, zorder=5)
        self._detail_artists.append(rings)
        for fx, fy, name in zip(x, y, self._fields["object"]):
            ax.annotate(name.upper(), (fx, fy), xytext=(7, 5), textcoords="offset points",
                        color=CREAM, fontsize=7, zorder=6, annotation_clip=True)

        cax = fig.add_axes([0.30, 0.06, 0.40, 0.022])
        cbar = fig.colorbar(markers, cax=cax, orientation="horizontal")
        cbar.set_label(f"TOTAL EXPOSURE [{unit.upper()}]", color=AMBER, fontsize=8)
        cbar.outline.set_edgecolor(TEXT_DIM)
        cbar.ax.tick_params(labelsize=7)

    # ---------------------------------------------------------- view / grid

    def view_width_deg(self) -> float:
        x0, x1 = self._sky_ax.get_xlim()
        return abs(x1 - x0) * projection.DEG_PER_UNIT

    def _set_view(self, xlim, ylim):
        """Show at least xlim x ylim with equal scale on both axes (the box
        aspect decides which range gets widened), then refresh the grid and
        level of detail."""
        ax = self._sky_ax
        bbox = ax.get_window_extent()
        box_aspect = bbox.height / max(bbox.width, 1)
        (x0, x1), (y0, y1) = xlim, ylim
        w, h = x1 - x0, y1 - y0
        if h / w < box_aspect:
            cy, h = (y0 + y1) / 2, w * box_aspect
            y0, y1 = cy - h / 2, cy + h / 2
        else:
            cx, w = (x0 + x1) / 2, h / box_aspect
            x0, x1 = cx - w / 2, cx + w / 2
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        self._update_view()
        self.sky_canvas.draw_idle()
        self._survey_timer.start()

    # ---------------------------------------------------------- sky survey

    def _on_survey_settings_changed(self, *_):
        self._settings.setValue("skyplot/survey_enabled", self.survey_check.isChecked())
        self._settings.setValue("skyplot/survey", self.survey_combo.currentText())
        self.survey_combo.setEnabled(self.survey_check.isChecked())
        self._survey_error = None
        self._update_survey()

    def _survey_target(self):
        """(key, fetch function, args) of the best image for the current
        view: a TAN cutout when zoomed in, else the all-sky image."""
        survey = self.survey_combo.currentText()
        allsky = (("CAR", survey), self._fetch_allsky, (survey,))
        ax = self._sky_ax
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        width = self.view_width_deg()
        height = width * (y1 - y0) / max(x1 - x0, 1e-12)
        if 1.6 * max(width, height) > sky_survey.CUTOUT_MAX_FOV:
            return allsky
        ra, dec = projection.unproject((x0 + x1) / 2, (y0 + y1) / 2)
        if not (np.isfinite(ra) and np.isfinite(dec)):
            return allsky
        ra, dec, fov = sky_survey.cutout_request(float(ra), float(dec), width, height)
        return ("TAN", survey, ra, dec, fov), self._fetch_cutout, (ra, dec, fov, survey)

    def _update_survey(self):
        if self._sky_ax is None:
            return
        if not self.survey_check.isChecked():
            if self._survey_artist is not None:
                self._survey_artist.remove()
                self._survey_artist = None
                self.sky_canvas.draw_idle()
            self.survey_label.setText("")
            return
        key, fetch, args = self._survey_target()
        image = self._survey_images.get(key)
        if image is None:
            self._request_survey(key, fetch, args)
            # meanwhile show the coarse all-sky image, if we have it
            image = self._survey_images.get(("CAR", self.survey_combo.currentText()))
            if image is None and key[0] == "TAN":
                self._request_survey(*self._survey_target_allsky())
        if image is not None:
            self._show_survey(image)
        self._update_survey_label(loading=bool(self._survey_pending))

    def _survey_target_allsky(self):
        survey = self.survey_combo.currentText()
        return ("CAR", survey), self._fetch_allsky, (survey,)

    def _request_survey(self, key, fetch, args):
        if key in self._survey_pending:
            return
        self._survey_pending.add(key)
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sky-survey")
        future = self._executor.submit(fetch, *args)
        future.add_done_callback(lambda f, k=key: self._survey_relay.done.emit(k, f))

    def _on_survey_done(self, key, future):
        self._survey_pending.discard(key)
        try:
            image = future.result()
        except Exception as exc:  # offline, service down, ...
            if self._survey_error is None:
                logger.warning(f"astroreduce: sky survey unavailable: {exc}")
            self._survey_error = str(exc)
            self._update_survey_label(loading=bool(self._survey_pending))
            return
        self._survey_error = None
        self._survey_images[key] = image
        cutouts = [k for k in self._survey_images if k[0] == "TAN"]
        for old in cutouts[:-12]:  # keep the 12 most recent cutouts in memory
            del self._survey_images[old]
        self._update_survey()

    def _show_survey(self, image):
        ax = self._sky_ax
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        bbox = ax.get_window_extent()
        width_px = int(min(max(bbox.width, 64), 1400))
        height_px = int(max(width_px * bbox.height / max(bbox.width, 1), 32))
        rgba = sky_survey.render(image, xlim, ylim, width_px, height_px)
        extent = (*xlim, *ylim)
        if self._survey_artist is None:
            self._survey_artist = ax.imshow(
                rgba, extent=extent, origin="upper", aspect="auto", interpolation="bilinear", zorder=0.5
            )
        else:
            self._survey_artist.set_data(rgba)
            self._survey_artist.set_extent(extent)
        ax.set_xlim(xlim)  # imshow must not move the view
        ax.set_ylim(ylim)
        self.sky_canvas.draw_idle()

    def _update_survey_label(self, loading: bool):
        name = self.survey_combo.currentText()
        if self._survey_error:
            text = f"sky survey unavailable ({self._survey_error[:60]})"
        elif loading:
            text = f"{name} · loading…"
        else:
            text = f"{name} · CDS hips2fits"
        self.survey_label.setText(text)

    def closeEvent(self, event):
        self._survey_timer.stop()
        if self._executor is not None:  # drop queued downloads; reopening starts a new pool
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
            self._survey_pending.clear()
        super().closeEvent(event)

    def reset_view(self):
        if self._sky_ax is not None:
            self._set_view(FULL_XLIM, FULL_YLIM)

    def zoom_to(self, ra: float, dec: float, width_deg: float):
        cx, cy = projection.project(ra, dec)
        half_w = width_deg / projection.DEG_PER_UNIT / 2
        self._set_view((cx - half_w, cx + half_w), (cy - 1e-9, cy + 1e-9))

    def zoom_to_field(self, name: str):
        match = self._fields[self._fields["object"] == name]
        if len(match):
            self._select(name)
            self.zoom_to(float(match["ra"].iloc[0]), float(match["dec"].iloc[0]), FIELD_VIEW_DEG)

    def _update_view(self):
        """Level of detail and graticule for the current zoom."""
        if self._sky_ax is None:
            return
        detail = self.view_width_deg() < DETAIL_VIEW_DEG
        for artist in self._overview_artists:
            artist.set_visible(not detail)
        for artist in self._detail_artists:
            artist.set_visible(detail)
        self._draw_grid()

    def _draw_grid(self):
        ax = self._sky_ax
        for artist in self._grid_artists:
            artist.remove()
        self._grid_artists = []
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        width_deg = abs(x1 - x0) * projection.DEG_PER_UNIT
        grid_style = dict(color="#3a3328", lw=0.6, ls=(0, (2, 3)), zorder=1)
        label_style = dict(color=TEXT_DIM, fontsize=7, zorder=7, clip_on=True)

        if width_deg > 150:
            ra_step, dec_step = 30.0, 15.0
            lon_range, dec_range = (-180.0, 180.0), (-90.0, 90.0)
        else:
            gx, gy = np.meshgrid(np.linspace(x0, x1, 40), np.linspace(y0, y1, 40))
            ra, dec = projection.unproject(gx, gy)
            if np.all(np.isnan(dec)):
                self.sky_canvas.draw_idle()
                return
            lon = np.degrees(projection.ra_to_lon(ra))
            lon_range = (np.nanmin(lon), np.nanmax(lon))
            dec_range = (np.nanmin(dec), np.nanmax(dec))
            # widen the RA range towards the poles, where meridians converge
            cos_dec = max(np.cos(np.radians(max(abs(dec_range[0]), abs(dec_range[1])))), 0.05)
            ra_span = min((lon_range[1] - lon_range[0]), 360)
            ra_step = next((s for s in RA_STEPS if ra_span / s >= 5), RA_STEPS[-1])
            dec_step = projection.grid_step(dec_range[1] - dec_range[0], target_lines=5)
            if cos_dec < 0.3:
                ra_step = max(ra_step, 15.0)

        # meridians (constant RA)
        dec_line = np.linspace(max(dec_range[0] - dec_step, -90), min(dec_range[1] + dec_step, 90), 120)
        for lon_deg in np.arange(np.floor(lon_range[0] / ra_step) * ra_step, lon_range[1] + ra_step, ra_step):
            ra = (-lon_deg) % 360
            if width_deg > 150 and abs(lon_deg) >= 180:
                continue
            mx, my = projection.project(np.full_like(dec_line, ra), dec_line)
            if width_deg > 150:
                # avoid the antimeridian wrap: draw on the right side for lon ~ +180
                mx = np.sign(lon_deg) * np.abs(mx) if lon_deg else mx
            (line,) = ax.plot(mx, my, **grid_style)
            self._grid_artists.append(line)
            if width_deg > 150:
                lx, ly = projection.project(ra, 0.0)
                lx = np.sign(lon_deg) * abs(lx) if lon_deg else lx
                text = ax.text(lx, ly - 0.03, _ra_label(ra, ra_step), ha="center", va="top", **label_style)
            else:
                ly = y0 + 0.03 * (y1 - y0)
                theta = np.arcsin(np.clip(ly / projection.SQRT2, -1, 1))
                ldec = np.degrees(np.arcsin(np.clip((2 * theta + np.sin(2 * theta)) / np.pi, -1, 1)))
                lx, _ = projection.project(ra, ldec)
                if not x0 <= lx <= x1:
                    continue
                text = ax.text(lx, ly, _ra_label(ra, ra_step), ha="center", va="bottom", **label_style)
            self._grid_artists.append(text)

        # parallels (constant Dec) are horizontal lines in Mollweide
        lon_line = np.linspace(max(lon_range[0] - ra_step, -180), min(lon_range[1] + ra_step, 180), 240)
        for dec in np.arange(np.ceil(dec_range[0] / dec_step) * dec_step, dec_range[1] + 1e-9, dec_step):
            if abs(dec) >= 90:
                continue
            px, py = projection.project((-lon_line) % 360, np.full_like(lon_line, dec))
            order = np.argsort(px)
            (line,) = ax.plot(px[order], py[order], **grid_style)
            self._grid_artists.append(line)
            y = py[0]
            edge_x = -projection.X_MAX * np.sqrt(max(1 - (y / projection.Y_MAX) ** 2, 0))
            lx = max(x0 + 0.01 * (x1 - x0), edge_x + 0.02 * (x1 - x0))
            if y0 <= y <= y1:
                self._grid_artists.append(
                    ax.text(lx, y, _dec_label(dec, dec_step), ha="left", va="bottom", **label_style)
                )
        self.sky_canvas.draw_idle()

    def _on_constellations_toggled(self, visible: bool):
        for artist in self._constellation_artists:
            artist.set_visible(visible)
        self.sky_canvas.draw_idle()

    # ------------------------------------------------------- mouse handling

    def _on_scroll(self, event):
        if event.inaxes is not self._sky_ax or event.xdata is None:
            return
        factor = 1 / ZOOM_STEP if event.button == "up" else ZOOM_STEP
        (x0, x1), (y0, y1) = self._sky_ax.get_xlim(), self._sky_ax.get_ylim()
        full_w = FULL_XLIM[1] - FULL_XLIM[0]
        min_w = MIN_VIEW_DEG / projection.DEG_PER_UNIT
        new_w = np.clip((x1 - x0) * factor, min_w, full_w)
        factor = new_w / (x1 - x0)
        cx, cy = event.xdata, event.ydata
        xlim = (cx - (cx - x0) * factor, cx + (x1 - cx) * factor)
        ylim = (cy - (cy - y0) * factor, cy + (y1 - cy) * factor)
        if new_w >= full_w:
            xlim, ylim = FULL_XLIM, FULL_YLIM
        self._set_view(xlim, ylim)

    def _on_press(self, event):
        if event.inaxes is not self._sky_ax or event.button != 1:
            return
        if event.dblclick:
            row = self._field_at(event.x, event.y)
            if row is not None:
                self.zoom_to_field(self._fields.iloc[row]["object"])
            else:
                self.reset_view()
            self._drag = None
            return
        self._drag = (event.x, event.y, self._sky_ax.get_xlim(), self._sky_ax.get_ylim())
        self._dragged = False

    def _on_release(self, event):
        if self._drag is None:
            return
        x_px, y_px = self._drag[0], self._drag[1]
        self._drag = None
        if self._dragged or event.x is None:
            return
        if abs(event.x - x_px) <= CLICK_PX and abs(event.y - y_px) <= CLICK_PX:
            row = self._field_at(event.x, event.y)
            if row is not None:
                self._select(self._fields.iloc[row]["object"])

    def _field_at(self, x_px: float, y_px: float, radius_px: float = 10.0):
        if not len(self._field_xy):
            return None
        disp = self._sky_ax.transData.transform(self._field_xy)
        dist = np.hypot(disp[:, 0] - x_px, disp[:, 1] - y_px)
        row = int(np.argmin(dist))
        return row if dist[row] <= radius_px else None

    def _on_motion(self, event):
        if self._drag is not None and event.x is not None:
            x_px, y_px, (x0, x1), (y0, y1) = self._drag
            if abs(event.x - x_px) > CLICK_PX or abs(event.y - y_px) > CLICK_PX:
                self._dragged = True
            if self._dragged:
                bbox = self._sky_ax.get_window_extent()
                dx = (event.x - x_px) * (x1 - x0) / bbox.width
                dy = (event.y - y_px) * (y1 - y0) / bbox.height
                self._sky_ax.set_xlim(x0 - dx, x1 - dx)
                self._sky_ax.set_ylim(y0 - dy, y1 - dy)
                self._update_view()
            return
        if event.inaxes is not self._sky_ax or event.xdata is None:
            self.cursor_label.setText("")
            return
        ra, dec = projection.unproject(event.xdata, event.ydata)
        if np.isnan(ra):
            self.cursor_label.setText("")
            return
        ra_str, dec_str = _sexagesimal(float(ra), float(dec))
        self.cursor_label.setText(f"RA {ra_str}   DEC {dec_str}   ·   FOV {self.view_width_deg():.2f}°")

    def _draw_field(self, name: str | None):
        fig = self.field_figure
        fig.clear()
        frames = self._current_frames()
        frames = frames[frames["object"] == name] if name else frames.iloc[0:0]
        # frames without a position, or with one far from the target (a wrong
        # header), are left out like in the target's outline
        frames = frames.dropna(subset=database.FOOTPRINT_COLUMNS)
        if not frames.empty:
            frames = frames[database.near_target(frames)]
        if frames.empty:
            ax = fig.add_subplot(111)
            ax.set_axis_off()
            ax.text(0.5, 0.5, "SELECT A FIELD", ha="center", va="center", color=TEXT_DIM, transform=ax.transAxes)
            self.field_canvas.draw_idle()
            return

        ra0, dec0 = database.mean_position(frames["ra"].to_numpy(), frames["dec"].to_numpy())
        corners_ra = frames[database.CORNER_RA].to_numpy()
        corners_dec = frames[database.CORNER_DEC].to_numpy()
        xi, eta = database.gnomonic(corners_ra, corners_dec, ra0, dec0)
        half = 1.08 * max(np.nanmax(np.abs(xi)), np.nanmax(np.abs(eta)))
        scale, unit = _exposure_unit(frames["exptime"].sum())
        depth, xi, eta = database.depth_map(
            corners_ra, corners_dec, frames["exptime"].to_numpy() / scale, ra0, dec0, half, npix=360
        )
        depth = np.ma.masked_less_equal(depth, 0)

        ax = fig.add_axes([0.15, 0.20, 0.72, 0.68])
        arcmin = half * 60
        image = ax.imshow(
            depth, origin="lower", extent=[arcmin, -arcmin, -arcmin, arcmin],
            cmap=self._cmap, interpolation="nearest", vmin=0,
        )
        for px, py in zip(xi, eta):
            ax.plot(np.append(px, px[0]) * 60, np.append(py, py[0]) * 60, color=CREAM, lw=0.35, alpha=0.35)
        ax.set_xlim(arcmin, -arcmin)
        ax.set_ylim(-arcmin, arcmin)
        ax.set_aspect("equal")
        ax.set_xlabel("ΔRA [ARCMIN]")
        ax.set_ylabel("ΔDEC [ARCMIN]")
        ax.grid(True, alpha=0.5)

        ra_str, dec_str = _sexagesimal(ra0, dec0)
        filters = " ".join(sorted(frames["filter"].unique()))
        ax.set_title(f"{name.upper()}", loc="left", fontsize=12, pad=20)
        ax.text(
            0.0, 1.015, f"{ra_str}  {dec_str}  ·  {len(frames)} FRAMES  ·  {filters}",
            transform=ax.transAxes, color=AMBER, fontsize=7.5, va="bottom",
        )

        cax = fig.add_axes([0.15, 0.075, 0.72, 0.022])
        cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        cbar.set_label(f"EXPOSURE DEPTH [{unit.upper()}]", color=AMBER, fontsize=8)
        cbar.outline.set_edgecolor(TEXT_DIM)
        cbar.ax.tick_params(labelsize=7)
        self.field_canvas.draw_idle()

    # ------------------------------------------------------------ selection

    def _select(self, name: str | None):
        self._selected = name
        if name is not None and len(self._fields):
            matches = self._fields.index[self._fields["object"] == name]
            if len(matches):
                row = int(matches[0])
                self.field_table.blockSignals(True)
                self.field_table.selectRow(row)
                self.field_table.blockSignals(False)
                self._highlight_field(row)
        self._draw_field(name)

    def _highlight_field(self, row: int):
        if self._highlight is not None:
            self._highlight.remove()
            self._highlight = None
        x, y = self._field_xy[row]
        self._highlight = self._sky_ax.scatter(
            [x], [y], s=260, facecolors="none", edgecolors=ORANGE, linewidths=1.6, zorder=6
        )
        self.sky_canvas.draw_idle()

    def _on_table_selection(self):
        rows = self.field_table.selectionModel().selectedRows()
        if rows:
            self._select(self._fields.iloc[rows[0].row()]["object"])

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Sky Map", str(Path.home() / "sky_coverage.png"), "PNG (*.png);;PDF (*.pdf)"
        )
        if path:
            self.sky_figure.savefig(path, dpi=200)
