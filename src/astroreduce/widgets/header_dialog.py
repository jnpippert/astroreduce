"""File browser: a FITS header (Inspect header) or a text file (.head, .txt,
.log, ...) as read-only text, with a filter box."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QVBoxLayout

from ..theme import mono_font


# FITS tables of catalogues: their header is that of the objects table
CATALOG_SUFFIXES = (".ldac", ".cat")
FITS_SUFFIXES = (".fits", ".fit", ".fts", ".fz") + CATALOG_SUFFIXES
TEXT_SUFFIXES = (".head", ".ahead", ".txt", ".log", ".yaml", ".yml", ".sh", ".conf", ".param", ".json", ".csv")
MAX_TEXT_BYTES = 5_000_000


def header_lines(path, hdu=None) -> list[str]:
    """The header cards of `path`, one 80-char card per line: the image's
    (HDU 0), or for an LDAC catalogue its LDAC_OBJECTS table."""
    if hdu is None:
        hdu = "LDAC_OBJECTS" if Path(path).suffix.lower() in CATALOG_SUFFIXES else 0
    header = fits.getheader(path, hdu)
    return [card.image.rstrip() for card in header.cards]


def text_lines(path) -> list[str]:
    """The lines of a text file (at most MAX_TEXT_BYTES)."""
    with open(path, "rb") as f:
        data = f.read(MAX_TEXT_BYTES)
    lines = data.decode("utf-8", errors="replace").splitlines()
    if Path(path).stat().st_size > MAX_TEXT_BYTES:
        lines.append(f"… (first {MAX_TEXT_BYTES // 1_000_000} MB shown)")
    return lines


class HeaderDialog(QDialog):
    """A FITS header (`text=False`) or a text file (`text=True`)."""

    def __init__(self, path, parent=None, text: bool = False):
        super().__init__(parent)
        self.path = Path(path)
        self._unit = "lines" if text else "cards"
        self.setWindowTitle(f"{'Text' if text else 'Header'} · {self.path.name}")
        self.resize(760, 640)
        try:
            self._lines = text_lines(self.path) if text else header_lines(self.path)
            status = f"{len(self._lines)} {self._unit}"
        except Exception as exc:
            self._lines = []
            status = f"cannot read the {'file' if text else 'header'}: {exc}"

        heading = QLabel(self.path.name.upper())
        heading.setObjectName("heading")
        self.status_label = QLabel(status)
        self.status_label.setObjectName("panelTitle")
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("filter lines…" if text else "filter keywords / values…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._apply_filter)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setFont(mono_font(11))
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)

        top = QHBoxLayout()
        top.addWidget(heading)
        top.addStretch(1)
        top.addWidget(self.status_label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addLayout(top)
        layout.addWidget(self.filter_edit)
        layout.addWidget(self.text, 1)
        self._apply_filter("")

    def _apply_filter(self, text: str):
        text = text.strip().lower()
        lines = [line for line in self._lines if text in line.lower()] if text else self._lines
        self.text.setPlainText("\n".join(lines))
        if self._lines:
            total = len(self._lines)
            self.status_label.setText(f"{len(lines)} of {total} {self._unit}" if text else f"{total} {self._unit}")
