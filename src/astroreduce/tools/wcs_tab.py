"""WCS tab: the astrometric solution step of the pipeline (SExtractor + SCAMP,
astromatic/wcs.sh): on/off, and the VizieR server SCAMP downloads Gaia
reference stars from for fields not in the local reference-catalogue cache.

Catalog / Filter / Remove failed images are not used by the pipeline yet."""

import threading

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton

from astroreduce.refcat import DEFAULT_SERVER, MIRRORS, check_server

from ..theme import ALERT, GO, TEXT_DIM
from .base import CollapsibleSection

ENABLED_KEY = "pipeline/wcs_enabled"
SERVER_KEY = "pipeline/vizier_server"
WCS_DEFAULT_ENABLED = True


class WCSTab(CollapsibleSection):
    _checked = Signal(str, bool, str)  # server, ok, message (from the check thread)

    def __init__(self, parent=None):
        self._settings = QSettings()
        enabled = self._settings.value(ENABLED_KEY, WCS_DEFAULT_ENABLED, type=bool)
        super().__init__("WCS", parent=parent, expanded=False, pipeline_enabled=enabled)
        self.enabled_check.setToolTip(
            "Solve the WCS of the reduced frames (SExtractor + SCAMP against Gaia)\n"
            "and write SEEING, EPSILON and NSOURCES into their headers"
        )
        self.enabled_check.toggled.connect(lambda on: self._settings.setValue(ENABLED_KEY, on))

        self.body_layout.addWidget(self._label("VizieR server"))
        self.server_combo = QComboBox()
        for place, host in MIRRORS.items():
            self.server_combo.addItem(place, host)
            self.server_combo.setItemData(self.server_combo.count() - 1, host, 3)  # tooltip: the host
        saved = self._settings.value(SERVER_KEY, DEFAULT_SERVER)
        index = self.server_combo.findData(saved)
        self.server_combo.setCurrentIndex(index if index >= 0 else self.server_combo.findData(DEFAULT_SERVER))
        self.server_combo.setToolTip(
            "Where SCAMP downloads Gaia reference stars for fields that are not in\n"
            "the local reference-catalogue cache (Settings ▸ Preferences).\n"
            "Strasbourg is the CDS main site; the others are its mirrors."
        )
        self.server_combo.currentIndexChanged.connect(self._on_server_changed)

        self.check_btn = QPushButton("Check")
        self.check_btn.setToolTip("Does this server answer SCAMP's queries? (one tiny query)")
        self.check_btn.clicked.connect(self.check)
        server_row = QHBoxLayout()
        server_row.setSpacing(6)
        server_row.addWidget(self.server_combo, 1)
        server_row.addWidget(self.check_btn)
        self.body_layout.addLayout(server_row)

        self.status_label = QLabel(self.server())
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")
        self.body_layout.addWidget(self.status_label)
        self._checked.connect(self._on_checked)

        self.body_layout.addWidget(self._label("Catalog"))
        self.catalog_edit = QLineEdit()
        self.catalog_edit.setPlaceholderText("e.g. gaiadr3")
        self.body_layout.addWidget(self.catalog_edit)

        self.body_layout.addWidget(self._label("Filter"))
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("e.g. g")
        self.body_layout.addWidget(self.filter_edit)

        self.remove_failed_check = QCheckBox("Remove failed images")
        self.body_layout.addWidget(self.remove_failed_check)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("panelTitle")
        return label

    def server(self) -> str:
        """The selected VizieR host."""
        return self.server_combo.currentData()

    def _on_server_changed(self):
        self._settings.setValue(SERVER_KEY, self.server())
        self.status_label.setText(self.server())
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")

    def check(self):
        """Test the selected server in the background; the result shows below."""
        server = self.server()
        self.check_btn.setEnabled(False)
        self.status_label.setText(f"checking {server} …")
        self.status_label.setStyleSheet(f"color: {TEXT_DIM};")

        def work():
            ok, message = check_server(server)
            self._checked.emit(server, ok, message)

        threading.Thread(target=work, daemon=True).start()

    def _on_checked(self, server: str, ok: bool, message: str):
        self.check_btn.setEnabled(True)
        if server != self.server():  # the selection changed meanwhile
            return
        self.status_label.setText(("✓ " if ok else "✗ ") + message)
        self.status_label.setStyleSheet(f"color: {GO if ok else ALERT};")

    def settings(self) -> dict:
        return {
            "server": self.server(),
            "catalog": self.catalog_edit.text().strip() or None,
            "filter": self.filter_edit.text().strip() or None,
            "remove_failed": self.remove_failed_check.isChecked(),
        }
