"""Selection tool tab: decides which light frames are loaded into the
pipeline, picked straight from the archive database - target, filter and
exposure time from what was actually observed, then the nights to include.
(Calibration frames are the business of the Bias/Dark/Flat steps.)

All queries live in astroreduce.archive (observed_objects, observed_filters,
observed_exptimes, observed_nights, select_light_frames); this tab only
displays them.
"""

from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton

from astroreduce import archive as database
from astropype.logger import logger

from ..theme import TEXT_DIM
from .base import CollapsibleSection


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h" if seconds >= 360 else f"{seconds / 60:.0f} min"


class SelectionTab(CollapsibleSection):
    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__("Selection", parent=parent, expanded=False)
        self._database_path: Path | None = None
        self._df = pd.DataFrame(columns=list(database.SCHEMA))

        self.status_label = QLabel("No database - set Database ▸ Locations")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")
        self.body_layout.addWidget(self.status_label)

        self.object_combo = self._combo("Target")
        self.filter_combo = self._combo("Filter")
        self.exptime_combo = self._combo("Exposure Time")
        self.object_combo.currentIndexChanged.connect(self._fill_filters)
        self.filter_combo.currentIndexChanged.connect(self._fill_exptimes)
        self.exptime_combo.currentIndexChanged.connect(self._fill_nights)

        nights_row = QHBoxLayout()
        nights_row.addWidget(self._label("Nights"), 1)
        for text, state in (("All", Qt.Checked), ("None", Qt.Unchecked)):
            button = QPushButton(text)
            button.setStyleSheet("padding: 2px 8px;")
            button.clicked.connect(lambda _=False, s=state: self._check_all(s))
            nights_row.addWidget(button)
        self.body_layout.addLayout(nights_row)
        self.nights_list = QListWidget()
        self.nights_list.setFixedHeight(110)
        self.nights_list.itemChanged.connect(self._update_summary)
        self.body_layout.addWidget(self.nights_list)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("fieldValue")
        self.summary_label.setWordWrap(True)
        self.body_layout.addWidget(self.summary_label)

        reload_btn = QPushButton("Reload Database")
        reload_btn.clicked.connect(self.reload)
        self.body_layout.addWidget(reload_btn)
        self._set_enabled(False)

    # ------------------------------------------------------------- widgets

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def _combo(self, caption: str) -> QComboBox:
        self.body_layout.addWidget(self._label(caption))
        combo = QComboBox()
        self.body_layout.addWidget(combo)
        return combo

    def _set_enabled(self, enabled: bool):
        for widget in (self.object_combo, self.filter_combo, self.exptime_combo, self.nights_list):
            widget.setEnabled(enabled)

    @staticmethod
    def _refill(combo: QComboBox, items: list[tuple[str, object]]):
        """Replace the entries, keeping the current choice when it still exists."""
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for text, data in items:
            combo.addItem(text, data)
        index = combo.findData(current) if current is not None else -1
        combo.setCurrentIndex(index if index >= 0 else (0 if items else -1))
        combo.blockSignals(False)

    # ---------------------------------------------------------------- data

    @property
    def database_path(self) -> Path | None:
        """The database the current selection comes from."""
        return self._database_path

    def set_database_path(self, path: Path | None):
        self._database_path = Path(path) if path else None
        self.reload()

    def reload(self):
        path = self._database_path
        if path is None or not path.exists():
            self._df = pd.DataFrame(columns=list(database.SCHEMA))
            self.status_label.setText("No database - run Database ▸ Update first")
        else:
            try:
                self._df = database.load(path)
            except Exception as exc:
                logger.warning(f"astroreduce: could not read database {path}: {exc}")
                self._df = pd.DataFrame(columns=list(database.SCHEMA))
                self.status_label.setText(f"Could not read {path.name}")
        objects = database.observed_objects(self._df)
        if path is not None and path.exists() and len(self._df):
            self.status_label.setText(f"{len(objects)} targets in {path.name}")
        self._set_enabled(len(objects) > 0)
        self._refill(
            self.object_combo,
            [(f"{row.object.upper()}  ·  #{row.frames}  ·  {_hours(row.exposure)}", row.object)
             for row in objects.itertuples()],
        )
        self._fill_filters()

    def _fill_filters(self):
        name = self.object_combo.currentData()
        rows = database.observed_filters(self._df, name) if name else pd.DataFrame(columns=["filter"])
        self._refill(
            self.filter_combo,
            [(f"{row.filter}  ·  #{row.frames}  ·  {_hours(row.exposure)}", row.filter) for row in rows.itertuples()],
        )
        self._fill_exptimes()

    def _fill_exptimes(self):
        name, filt = self.object_combo.currentData(), self.filter_combo.currentData()
        rows = (
            database.observed_exptimes(self._df, name, filt) if name and filt else pd.DataFrame(columns=["exptime"])
        )
        self._refill(
            self.exptime_combo,
            [(f"{row.exptime:g} s  ·  #{row.frames}", float(row.exptime)) for row in rows.itertuples()],
        )
        self._fill_nights()

    def _fill_nights(self):
        name, filt, exptime = (c.currentData() for c in (self.object_combo, self.filter_combo, self.exptime_combo))
        previous = {
            self.nights_list.item(i).data(Qt.UserRole): self.nights_list.item(i).checkState()
            for i in range(self.nights_list.count())
        }
        self.nights_list.blockSignals(True)
        self.nights_list.clear()
        if name and filt and exptime is not None:
            for row in database.observed_nights(self._df, name, filt, exptime).itertuples():
                stamp = pd.Timestamp(row.night)
                item = QListWidgetItem(f"{stamp:%Y-%m-%d}  ·  #{row.frames}  ·  {_hours(row.exposure)}")
                item.setData(Qt.UserRole, row.night)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(previous.get(row.night, Qt.Checked))  # new nights start included
                self.nights_list.addItem(item)
        self.nights_list.blockSignals(False)
        self._update_summary()

    def _check_all(self, state):
        self.nights_list.blockSignals(True)
        for i in range(self.nights_list.count()):
            self.nights_list.item(i).setCheckState(state)
        self.nights_list.blockSignals(False)
        self._update_summary()

    def selected_nights(self) -> list[str]:
        return [
            self.nights_list.item(i).data(Qt.UserRole)
            for i in range(self.nights_list.count())
            if self.nights_list.item(i).checkState() == Qt.Checked
        ]

    def _update_summary(self, *_):
        lights = self.light_frames()
        nights = self.selected_nights()
        if not lights:
            self.summary_label.setText("No lights selected" if self.object_combo.count() else "")
            self.selectionChanged.emit()
            return
        exposure = len(lights) * float(self.exptime_combo.currentData())
        self.summary_label.setText(
            f"{len(lights)} lights  ·  {_hours(exposure)}  ·  {len(nights)} night{'s' if len(nights) != 1 else ''}"
        )
        self.selectionChanged.emit()

    # -------------------------------------------------------------- result

    def light_frames(self) -> list[str]:
        name, filt, exptime = (c.currentData() for c in (self.object_combo, self.filter_combo, self.exptime_combo))
        nights = self.selected_nights()
        if not (name and filt and exptime is not None and nights):
            return []
        return database.select_light_frames(self._df, name, filt, exptime, nights)

    def selection(self) -> dict:
        """The current selection for the pipeline config: target, filter,
        exposure time, nights (``date`` is them comma-separated) and the
        light files to load."""
        nights = self.selected_nights()
        return {
            "object": self.object_combo.currentData(),
            "filter": self.filter_combo.currentData(),
            "exptime": self.exptime_combo.currentData(),
            "date": ",".join(nights) or None,
            "nights": nights,
            "lights": self.light_frames(),
        }
