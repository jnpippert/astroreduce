"""Database > Inspect: browse the archive database as a filterable table,
with read-out tiles and a per-target summary. Selected frames can be deleted
from the database (and optionally from the archive, via the Trash)."""

from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from astroreduce import archive as database

from .. import files
from .delete_dialog import DeleteFramesDialog
from ..theme import ACCENT_PURPLE, AMBER, CREAM, TEAL, TEXT_DIM, display_font, mono_font

TYPE_COLORS = {"light": CREAM, "flat": AMBER, "bias": TEAL, "dark": ACCENT_PURPLE}

ALL = "All"

FRAME_COLUMNS = [
    "type",
    "date",
    "dateobs",
    "filename",
    "object",
    "filter",
    "exptime",
    "airmass",
    "tempavg",
    "tempmin",
    "tempmax",
    "median",
    "ra",
    "dec",
]
HEADERS = {
    "type": "Type",
    "filename": "File",
    "object": "Object",
    "filter": "Filter",
    "airmass": "Airmass",
    "median": "Median",
    "dateobs": "Date-Obs (UT)",
    "date": "Night",
    "exptime": "Exp [s]",
    "tempavg": "T avg",
    "tempmin": "T min",
    "tempmax": "T max",
    "ra": "RA [°]",
    "dec": "Dec [°]",
    "total_h": "Σ Exp [h]",
    "nights": "Nights",
    "frames": "Frames",
}


def _format(column: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return "—"
    if column == "date":
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    if column == "dateobs":
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    if column == "type":
        return str(value).upper()
    if column in ("ra", "dec"):
        return f"{value:.4f}"
    if column == "airmass":
        return f"{value:.3f}"
    if column in ("tempavg", "tempmin", "tempmax"):
        return f"{value:.1f}"
    if column == "median":
        return f"{value:.0f}" if value else "—"
    if column == "total_h":
        return f"{value:.2f}"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


class DataFrameModel(QAbstractTableModel):
    """Read-only table model over a DataFrame, sortable by any column."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._df = pd.DataFrame()
        self._columns: list[str] = []

    def set_frame(self, df: pd.DataFrame, columns: list[str]):
        self.beginResetModel()
        self._df = df.reset_index(drop=True)
        self._columns = [c for c in columns if c in df.columns]
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        return self._df

    def column_name(self, section: int) -> str:
        return self._columns[section]

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        column = self._columns[index.column()]
        value = self._df.iat[index.row(), self._df.columns.get_loc(column)]
        if role == Qt.DisplayRole:
            return _format(column, value)
        if role == Qt.ForegroundRole:
            if column == "type":
                return QColor(TYPE_COLORS.get(str(value), CREAM))
            if _format(column, value) == "—":
                return QColor(TEXT_DIM)
        if role == Qt.TextAlignmentRole:
            if pd.api.types.is_numeric_dtype(self._df[column]) and column != "type":
                return int(Qt.AlignRight | Qt.AlignVCenter)
            return int(Qt.AlignLeft | Qt.AlignVCenter)
        if role == Qt.ToolTipRole and "filepath" in self._df.columns:
            return self._df.at[index.row(), "filepath"]
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            column = self._columns[section]
            return HEADERS.get(column, column)
        return str(section + 1)

    def sort(self, column: int, order=Qt.AscendingOrder):
        if not self._columns:
            return
        name = self._columns[column]
        self.layoutAboutToBeChanged.emit()
        self._df = self._df.sort_values(
            name, ascending=order == Qt.AscendingOrder, kind="mergesort", na_position="last"
        ).reset_index(drop=True)
        self.layoutChanged.emit()


class StatTile(QFrame):
    """A small read-out: big amber number over a spaced-caps caption."""

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.value_label = QLabel("—")
        self.value_label.setFont(mono_font(20))
        self.value_label.setStyleSheet(f"color: {AMBER};")
        caption_label = QLabel(caption)
        caption_label.setFont(display_font(8.5, spacing=2))
        caption_label.setObjectName("panelTitle")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 10)
        layout.setSpacing(0)
        layout.addWidget(self.value_label)
        layout.addWidget(caption_label)

    def set_value(self, text: str):
        self.value_label.setText(text)


def _table() -> QTableView:
    table = QTableView()
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.ExtendedSelection)
    table.setSortingEnabled(True)
    table.setWordWrap(False)
    table.verticalHeader().setDefaultSectionSize(22)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    table.horizontalHeader().setStretchLastSection(True)
    table.horizontalHeader().setHighlightSections(False)
    return table


class InspectWindow(QMainWindow):
    openImageRequested = Signal(str)
    databaseChanged = Signal()  # frames were deleted

    def __init__(self, database_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Database · Inspect")
        self.resize(1300, 780)
        self._database_path = Path(database_path)
        self._df = pd.DataFrame()
        # returns a reason why the database may not be changed now, else None
        self.busy_reason = lambda: None

        heading = QLabel("ARCHIVE DATABASE")
        heading.setObjectName("heading")
        self.path_label = QLabel(str(self._database_path))
        self.path_label.setObjectName("panelTitle")
        reload_btn = QPushButton("Reload")
        reload_btn.clicked.connect(self.reload)
        export_btn = QPushButton("Export CSV…")
        export_btn.clicked.connect(self._export_csv)

        title_row = QHBoxLayout()
        title_row.addWidget(heading)
        title_row.addSpacing(12)
        title_row.addWidget(self.path_label, 1)
        self.delete_btn = QPushButton("Delete…")
        self.delete_btn.setToolTip("Delete the selected frames from the database (Del)")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._delete_selected)
        title_row.addWidget(self.delete_btn)
        title_row.addWidget(reload_btn)
        title_row.addWidget(export_btn)

        self.tiles = {
            key: StatTile(caption)
            for key, caption in (
                ("frames", "Frames"),
                ("nights", "Nights"),
                ("targets", "Targets"),
                ("light", "Light exposure [h]"),
                ("calib", "Calibration frames"),
                ("span", "Archive span"),
            )
        }
        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(8)
        for tile in self.tiles.values():
            tiles_row.addWidget(tile)

        # filter bar
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("search object / filename…")
        self.search_edit.setClearButtonEnabled(True)
        self.type_combo = QComboBox()
        self.object_combo = QComboBox()
        self.filter_combo = QComboBox()
        self.night_combo = QComboBox()
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset_filters)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_row.addWidget(self.search_edit, 2)
        for caption, combo in (
            ("Type", self.type_combo),
            ("Target", self.object_combo),
            ("Filter", self.filter_combo),
            ("Night", self.night_combo),
        ):
            label = QLabel(caption)
            label.setObjectName("panelTitle")
            filter_row.addWidget(label)
            combo.setMinimumWidth(110)
            filter_row.addWidget(combo, 1)
        filter_row.addWidget(reset_btn)

        # frames table
        self.frames_model = DataFrameModel(self)
        self.frames_table = _table()
        self.frames_table.setModel(self.frames_model)
        self.frames_table.doubleClicked.connect(self._on_double_clicked)
        self.frames_table.selectionModel().selectionChanged.connect(self._on_selection_changed)
        self.frames_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.frames_table.customContextMenuRequested.connect(self._frames_menu)
        for key in (QKeySequence.Delete, QKeySequence(Qt.Key_Backspace)):
            QShortcut(key, self.frames_table, self._delete_selected, context=Qt.WidgetShortcut)

        # per-target summary
        self.summary_model = DataFrameModel(self)
        self.summary_table = _table()
        self.summary_table.setModel(self.summary_model)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.frames_table, "Frames")
        self.tabs.addTab(self.summary_table, "Targets")

        self.count_label = QLabel("")
        self.count_label.setObjectName("fieldValue")
        hint = QLabel("double-click a frame to open it · right-click or Del to delete")
        hint.setObjectName("panelTitle")
        footer = QHBoxLayout()
        footer.addWidget(self.count_label)
        footer.addStretch(1)
        footer.addWidget(hint)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(10)
        layout.addLayout(title_row)
        layout.addLayout(tiles_row)
        layout.addLayout(filter_row)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(footer)
        self.setCentralWidget(central)

        self.search_edit.textChanged.connect(self._apply_filters)
        for combo in (self.type_combo, self.object_combo, self.filter_combo, self.night_combo):
            combo.currentIndexChanged.connect(self._apply_filters)

        self.reload()

    # ----------------------------------------------------------------- data

    def set_database_path(self, path: Path):
        self._database_path = Path(path)
        self.path_label.setText(str(path))
        self.reload()

    def reload(self):
        if not self._database_path.exists():
            self._df = pd.DataFrame(columns=list(database.SCHEMA))
        else:
            df = database.load(self._database_path)
            df["type"] = database.frame_types(df)
            self._df = database.observations(df)
        self._update_tiles()
        self._fill_combos()
        self._apply_filters()

    def _update_tiles(self):
        df = self._df
        lights = df[df["type"] == "light"] if "type" in df else df.iloc[0:0]
        self.tiles["frames"].set_value(f"{len(df)}")
        self.tiles["nights"].set_value(f"{df['date'].nunique()}")
        self.tiles["targets"].set_value(f"{lights['object'].nunique()}")
        self.tiles["light"].set_value(f"{lights['exptime'].sum() / 3600:.2f}")
        self.tiles["calib"].set_value(f"{len(df) - len(lights)}")
        if len(df):
            first, last = df["date"].min(), df["date"].max()
            self.tiles["span"].set_value(f"{first:%y%m%d}–{last:%y%m%d}" if first != last else f"{first:%Y%m%d}")
        else:
            self.tiles["span"].set_value("—")

    def _fill_combos(self):
        df = self._df

        def fill(combo: QComboBox, values):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(ALL)
            combo.addItems([str(v) for v in values])
            index = combo.findText(current)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.blockSignals(False)

        fill(self.type_combo, [t for t in ("light", "flat", "bias", "dark") if t in set(df.get("type", []))])
        fill(self.object_combo, sorted(df["object"].dropna().unique()))
        fill(self.filter_combo, sorted(df["filter"].dropna().unique()))
        fill(self.night_combo, [d.strftime("%Y%m%d") for d in sorted(df["date"].dropna().unique(), reverse=True)])

    def _filtered(self) -> pd.DataFrame:
        df = self._df
        if df.empty:
            return df
        text = self.search_edit.text().strip().lower()
        if text:
            df = df[
                df["object"].str.lower().str.contains(text, regex=False)
                | df["filename"].str.lower().str.contains(text, regex=False)
            ]
        if self.type_combo.currentText() != ALL:
            df = df[df["type"] == self.type_combo.currentText()]
        if self.object_combo.currentText() != ALL:
            df = df[df["object"] == self.object_combo.currentText()]
        if self.filter_combo.currentText() != ALL:
            df = df[df["filter"] == self.filter_combo.currentText()]
        if self.night_combo.currentText() != ALL:
            df = df[df["date"] == pd.Timestamp(self.night_combo.currentText())]
        return df

    def _apply_filters(self):
        df = self._filtered()
        self.frames_model.set_frame(df, FRAME_COLUMNS)
        self.summary_model.set_frame(database.observation_summary(df), ["object", "filter", "exptime", "frames", "total_h", "nights"])
        for table in (self.frames_table, self.summary_table):
            table.resizeColumnsToContents()
            table.horizontalHeader().setSortIndicatorShown(False)
        if not self._database_path.exists():
            self.count_label.setText("No database yet. Run Database ▸ Update first.")
        else:
            self.count_label.setText(f"{len(df)} of {len(self._df)} frames")

    def _reset_filters(self):
        self.search_edit.clear()
        for combo in (self.type_combo, self.object_combo, self.filter_combo, self.night_combo):
            combo.setCurrentIndex(0)

    # -------------------------------------------------------------- actions

    def _on_double_clicked(self, index):
        filepath = self.frames_model.frame().at[index.row(), "filepath"]
        if filepath and filepath != "None":
            self.openImageRequested.emit(str(filepath))

    def _on_selection_changed(self, *_):
        self.delete_btn.setEnabled(bool(self.selected_filepaths()))

    def selected_filepaths(self) -> list[str]:
        frame = self.frames_model.frame()
        rows = sorted({index.row() for index in self.frames_table.selectionModel().selectedRows()})
        paths = [frame.at[row, "filepath"] for row in rows if row < len(frame)]
        return [str(p) for p in paths if p and p != "None"]

    def _frames_menu(self, pos):
        index = self.frames_table.indexAt(pos)
        if not index.isValid():
            return
        if not self.frames_table.selectionModel().isRowSelected(index.row(), QModelIndex()):
            self.frames_table.selectRow(index.row())
        n = len(self.selected_filepaths())
        menu = QMenu(self)
        open_action = menu.addAction("Open in viewer")
        open_action.setEnabled(n == 1)
        delete_action = menu.addAction(f"Delete {n} frame{'s' if n != 1 else ''}…")
        chosen = menu.exec(self.frames_table.viewport().mapToGlobal(pos))
        if chosen is open_action:
            self._on_double_clicked(index)
        elif chosen is delete_action:
            self._delete_selected()

    def _ask_delete(self, paths: list) -> tuple[bool, bool]:
        """(confirmed, also from the archive)"""
        dialog = DeleteFramesDialog(paths, self)
        ok = dialog.exec() == QDialog.Accepted
        return ok, dialog.delete_from_archive

    def _delete_selected(self):
        paths = self.selected_filepaths()
        if not paths:
            return
        reason = self.busy_reason()
        if reason:
            QMessageBox.information(self, "Delete Frames", reason)
            return
        ok, from_archive = self._ask_delete(paths)
        if not ok:
            return
        result = database.delete_frames(
            self._database_path, paths, remove_file=files.move_to_trash if from_archive else None
        )
        self.reload()
        self.databaseChanged.emit()
        message = f"Deleted {result['removed']} frames from the database"
        if from_archive:
            message += f", moved {result['files']} files to the Trash"
        self.count_label.setText(message)
        if result["errors"]:
            listed = "\n".join(f"{Path(p).name}: {e}" for p, e in result["errors"][:10])
            QMessageBox.warning(
                self, "Delete Frames",
                f"{len(result['errors'])} files could not be moved to the Trash "
                f"(they are no longer in the database):\n\n{listed}",
            )

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", str(Path.home() / "database.csv"), "CSV (*.csv)")
        if path:
            self._filtered().drop(columns=["type"]).to_csv(path, index=False)
