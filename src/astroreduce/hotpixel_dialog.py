"""Hot Pixel ▸ Create Mask: pick darks from the database, set the detection
options, and run ``python -m astropype.hotpixel`` in the background.

The darks are combined into a temporary master (median by default) and every
pixel more than kappa robust sigma above its local median is a hot pixel (see
astropype.hotpixel). By default the longest darks in the database are
selected: hot pixels stand out most in them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from astroreduce import archive as database
from astropype.hotpixel import DEFAULT_BOX, DEFAULT_KAPPA, DEFAULT_METHOD
from astropype.logger import logger
from astropype.master import COMBINE_METHODS

COLUMNS = ("", "File", "Night", "Exp. time [s]", "Temp. [°C]")
METHOD_LABELS = {"median": "Median", "kappa": "Kappa-sigma clipped mean", "mean": "Mean"}
PROGRESS_MARK, RESULT_MARK = "##PROGRESS", "##RESULT"


def dark_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    """The usable darks of a database: longest first, then by night and file."""
    df = database.observations(dataframe)
    df = df[database.frame_types(df) == "dark"]
    df = df[df["median"].astype(float) != 0.0]
    df = df.assign(
        night=[database.night_string(d) for d in df["date"]],
        exptime=df["exptime"].astype(float),
    )
    return df.sort_values(["exptime", "night", "filename"], ascending=[False, True, True]).reset_index(drop=True)


class CreateMaskDialog(QDialog):
    """Emits maskCreated(path, use) when a mask was written; `use` is the
    "use this mask in the pipeline" choice."""

    maskCreated = Signal(str, bool)
    finished_run = Signal(bool)  # True: mask written

    def __init__(self, darks: pd.DataFrame, output: Path, python: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Create Hot-Pixel Mask")
        self.resize(760, 640)
        self.darks = darks
        self.output = Path(output)  # <master dir>/<prefix>_hotpixel.fits
        self._python = python
        self._process: QProcess | None = None
        self._buffer = ""
        self._result_path: Path | None = None
        self._result_text = ""
        self._error = ""

        heading = QLabel("HOT-PIXEL MASK")
        heading.setObjectName("heading")
        hint = QLabel(
            "The selected darks are combined into a temporary master; every pixel more than "
            "kappa robust sigma above its local median is marked as hot (weight 0). "
            "Hot pixels stand out most in the longest darks. The mask has the full raw "
            "frame size: the pipeline crops and rotates it with each light."
        )
        hint.setWordWrap(True)
        hint.setObjectName("panelTitle")

        # --- darks ---
        self.exptime_combo = QComboBox()
        exptimes = sorted(set(darks["exptime"]), reverse=True) if len(darks) else []
        for exptime in exptimes:
            count = int((darks["exptime"] == exptime).sum())
            self.exptime_combo.addItem(f"{exptime:g} s  ({count} darks)", exptime)
        self.exptime_combo.currentIndexChanged.connect(self._select_exptime)
        all_btn = QPushButton("All")
        all_btn.clicked.connect(lambda: self._set_all(True))
        none_btn = QPushButton("None")
        none_btn.clicked.connect(lambda: self._set_all(False))
        self.count_label = QLabel("")
        self.count_label.setObjectName("fieldValue")
        select_row = QHBoxLayout()
        select_row.addWidget(QLabel("Select darks of"))
        select_row.addWidget(self.exptime_combo)
        select_row.addWidget(all_btn)
        select_row.addWidget(none_btn)
        select_row.addStretch(1)
        select_row.addWidget(self.count_label)

        self.table = QTableWidget(len(darks), len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for row, dark in enumerate(darks.itertuples()):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check.setCheckState(Qt.Unchecked)
            self.table.setItem(row, 0, check)
            temp = "" if pd.isna(dark.tempavg) else f"{float(dark.tempavg):.1f}"
            for col, text in enumerate((dark.filename, dark.night, f"{dark.exptime:g}", temp), start=1):
                item = QTableWidgetItem(str(text))
                item.setToolTip(str(dark.filepath))
                self.table.setItem(row, col, item)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.itemChanged.connect(self._on_item_changed)

        # --- options ---
        self.method_combo = QComboBox()
        for method in COMBINE_METHODS:
            self.method_combo.addItem(METHOD_LABELS.get(method, method), method)
        self.method_combo.setCurrentIndex(self.method_combo.findData(DEFAULT_METHOD))
        self.kappa_spin = QDoubleSpinBox()
        self.kappa_spin.setRange(1.0, 100.0)
        self.kappa_spin.setSingleStep(0.5)
        self.kappa_spin.setValue(DEFAULT_KAPPA)
        self.kappa_spin.setToolTip("A pixel is hot when it is more than kappa robust sigma above its local median.")
        self.box_spin = QSpinBox()
        self.box_spin.setRange(3, 25)
        self.box_spin.setSingleStep(2)
        self.box_spin.setValue(DEFAULT_BOX)
        self.box_spin.setSuffix(" px")
        self.box_spin.setToolTip("Size of the median filter that gives each pixel's local level (odd).")
        self.cold_check = QCheckBox("Also mask cold pixels (kappa sigma below the local median)")
        self.use_check = QCheckBox("Use this mask in the pipeline")
        self.use_check.setChecked(True)

        options = QGridLayout()
        options.setHorizontalSpacing(8)
        for row, (title, widget) in enumerate((
            ("Combination", self.method_combo),
            ("Kappa", self.kappa_spin),
            ("Local median box", self.box_spin),
        )):
            label = QLabel(title)
            label.setObjectName("panelTitle")
            options.addWidget(label, row, 0)
            options.addWidget(widget, row, 1)
        replaces = " - replaces the existing mask" if self.output.exists() else ""
        self.output_label = QLabel(f"Saved as {self.output}{replaces}")
        self.output_label.setObjectName("panelTitle")
        self.output_label.setWordWrap(True)
        options.addWidget(self.cold_check, 3, 0, 1, 3)
        options.addWidget(self.use_check, 4, 0, 1, 3)
        options.addWidget(self.output_label, 5, 0, 1, 3)
        options.setColumnStretch(1, 1)

        # --- run ---
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status_label = QLabel("" if len(darks) else "No darks in the database.")
        self.status_label.setObjectName("fieldValue")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.create_btn = QPushButton("Create")
        self.create_btn.setDefault(True)
        self.create_btn.clicked.connect(self.start)
        self.abort_btn = QPushButton("Abort")
        self.abort_btn.setEnabled(False)
        self.abort_btn.clicked.connect(self.abort)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.create_btn)
        buttons.addWidget(self.abort_btn)
        buttons.addWidget(self.close_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        layout.addWidget(heading)
        layout.addWidget(hint)
        layout.addLayout(select_row)
        layout.addWidget(self.table, 1)
        layout.addLayout(options)
        layout.addWidget(self.progress)
        layout.addWidget(self.status_label)
        layout.addLayout(buttons)

        if exptimes:
            self._select_exptime(0)  # the longest darks
        else:
            self.create_btn.setEnabled(False)
        self._update_count()

    # ------------------------------------------------------------ selection

    def _set_all(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        self.table.blockSignals(True)
        for row in range(self.table.rowCount()):
            self.table.item(row, 0).setCheckState(state)
        self.table.blockSignals(False)
        self._update_count()

    def _select_exptime(self, index: int):
        exptime = self.exptime_combo.itemData(index)
        if exptime is None:
            return
        self.table.blockSignals(True)
        for row, value in enumerate(self.darks["exptime"]):
            self.table.item(row, 0).setCheckState(Qt.Checked if value == exptime else Qt.Unchecked)
        self.table.blockSignals(False)
        self._update_count()

    def _on_item_changed(self, item: QTableWidgetItem):
        if item.column() == 0:
            self._update_count()

    def selected_rows(self) -> list[int]:
        return [r for r in range(self.table.rowCount()) if self.table.item(r, 0).checkState() == Qt.Checked]

    def selected_files(self) -> list[str]:
        return [str(self.darks["filepath"].iloc[r]) for r in self.selected_rows()]

    def _update_count(self):
        rows = self.selected_rows()
        self.count_label.setText(f"{len(rows)} of {self.table.rowCount()} selected")
        if self._process is None:
            self.create_btn.setEnabled(bool(rows))

    def options(self) -> dict:
        return {
            "method": self.method_combo.currentData(),
            "kappa": self.kappa_spin.value(),
            "box": self.box_spin.value() | 1,  # odd
            "cold": self.cold_check.isChecked(),
        }

    def command(self) -> list[str]:
        """The arguments of ``python -m astropype.hotpixel``."""
        opts = self.options()
        args = ["-m", "astropype.hotpixel", "--out", str(self.output),
                "--method", opts["method"], "--kappa", f"{opts['kappa']:g}", "--box", str(opts["box"])]
        if opts["cold"]:
            args.append("--cold")
        return args + self.selected_files()

    # ------------------------------------------------------------ run

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.NotRunning

    def start(self):
        files = self.selected_files()
        if not files:
            self.status_label.setText("Select at least one dark.")
            return
        if len(files) < 3:
            self.status_label.setText(
                f"Only {len(files)} dark(s): cosmic rays cannot be rejected well - consider more."
            )
        self._result_path = None
        self._error = ""
        self._buffer = ""
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("TQDM_DISABLE", "1")
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(self._on_output)
        process.finished.connect(self._on_finished)
        self._process = process
        self.create_btn.setEnabled(False)
        self.abort_btn.setEnabled(True)
        self.table.setEnabled(False)
        self.progress.setRange(0, 0)
        self.status_label.setText(f"Combining {len(files)} darks …")
        logger.info(f"astroreduce: hot-pixel mask from {len(files)} darks -> {self.output}")
        process.start(self._python, self.command())

    def abort(self):
        if self.is_running():
            self._error = "aborted"
            self._process.kill()

    def _on_output(self):
        self._buffer += bytes(self._process.readAllStandardOutput()).decode(errors="replace")
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._handle_line(line.rstrip())

    def _handle_line(self, line: str):
        if line.startswith(PROGRESS_MARK):
            parts = line.split(maxsplit=3)
            if len(parts) >= 3:
                step, total = int(parts[1]), int(parts[2])
                self.progress.setRange(0, max(total, 1))
                self.progress.setValue(step)
                self.status_label.setText(parts[3] if len(parts) > 3 else "")
        elif line.startswith(RESULT_MARK):
            # ##RESULT <nhot> <ncold> <fraction> <sigma> <path>
            _, nhot, ncold, fraction, sigma, path = line.split(maxsplit=5)
            self._result_path = Path(path)
            text = f"{int(nhot):,} hot"
            if self.options()["cold"]:
                text += f" and {int(ncold):,} cold"
            text += f" pixels ({100 * float(fraction):.4f} % of the frame), sigma {float(sigma):.3g} ADU"
            self._result_text = text
        elif line.startswith("ERROR"):
            self._error = line.split(":", 1)[-1].strip()
        elif line.strip():
            logger.info(f"hotpixel: {line}")

    def _on_finished(self, exit_code: int, exit_status=None):
        if self._buffer:
            self._handle_line(self._buffer.rstrip())
            self._buffer = ""
        self._process = None
        self.abort_btn.setEnabled(False)
        self.table.setEnabled(True)
        self.create_btn.setEnabled(bool(self.selected_rows()))
        self.progress.setRange(0, 1)
        ok = exit_code == 0 and self._result_path is not None and self._result_path.exists()
        self.progress.setValue(1 if ok else 0)
        if ok:
            self.status_label.setText(f"Saved {self._result_path.name}: {self._result_text}")
            self.maskCreated.emit(str(self._result_path), self.use_check.isChecked())
        else:
            reason = self._error or f"exit code {exit_code}"
            self.status_label.setText(f"Failed: {reason}")
            logger.error(f"astroreduce: hot-pixel mask failed: {reason}")
        self.finished_run.emit(ok)

    def closeEvent(self, event):
        if self.is_running():
            self._error = "aborted"
            self._process.kill()
            self._process.waitForFinished(3000)
        super().closeEvent(event)
