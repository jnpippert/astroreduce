"""Live console panel: shows logger output (including from multiprocessing
pool workers, relayed through astropype's QueueListener) and, via
install_stdout_redirect(), stdout/stderr from any Python code run later.

Lines are coloured by level, read from the '[LEVEL] time : message' prefix
(logger records, the pipeline script's output): INFO cream, WARNING pastel orange,
ERROR red, and finished/successful messages mint green. Lines without a
prefix are cream (or green), except traceback lines after an error (red)
and indented lines after a warning.
"""

import logging
import re
import sys

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit

from ..theme import ALERT, AMBER, BG_DEEP, BORDER, CREAM, GO, ORANGE, PEACH, mono_font

MAX_BLOCKS = 5000  # cap so a long-running session doesn't grow the widget unbounded

INFO, WARNING, ERROR, SUCCESS = "info", "warning", "error", "success"
LEVEL_COLORS = {INFO: CREAM, WARNING: PEACH, ERROR: ALERT, SUCCESS: GO}

_PREFIX = re.compile(r"^\[\s*(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s*\]")
_FINISHED = re.compile(r"\b(finished|successfully|completed?|done)\b", re.IGNORECASE)
_EXCEPTION = re.compile(r"^[\w.]*(Error|Exception|Interrupt|Exit|Warning)\b")
_FAILED = re.compile(r"\b(fail(ed|ure)?|abort(ed)?|error)\b", re.IGNORECASE)


def line_level(text: str, previous: str = INFO) -> str:
    """Colour class of one console line (see module docstring)."""
    match = _PREFIX.match(text)
    if match is None:
        if text.startswith("Traceback") or previous == ERROR and (text[:1] in (" ", "\t") or _EXCEPTION.match(text)):
            return ERROR  # a traceback: its indented lines and the exception line
        if previous == WARNING and text[:1] in (" ", "\t"):
            return WARNING  # indented continuation of a warning
        level = INFO
    else:
        level = {"WARNING": WARNING, "ERROR": ERROR, "CRITICAL": ERROR}.get(match.group(1), INFO)
    if level == INFO and _FINISHED.search(text) and not _FAILED.search(text):
        return SUCCESS
    return level


class ConsoleWidget(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("console")
        self.setReadOnly(True)
        self.setMaximumBlockCount(MAX_BLOCKS)
        self.setFont(mono_font(11))
        self.setStyleSheet(
            f"QPlainTextEdit#console {{"
            f"  background-color: {BG_DEEP};"
            f"  color: {AMBER};"
            f"  border: 1px solid {BORDER};"
            f"  border-top: 2px solid {ORANGE};"
            f"  padding: 4px;"
            f"  selection-background-color: {AMBER};"
            f"  selection-color: {BG_DEEP};"
            f"}}"
        )

        self._last_level = INFO
        self._formats = {}
        for level, color in LEVEL_COLORS.items():
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self._formats[level] = fmt

    def append_line(self, text: str):
        first, *rest = text.split("\n")
        level = line_level(first, self._last_level)
        self._append(first, level)
        for line in rest:  # a multi-line record, e.g. logger.exception's traceback
            self._append(line, line_level(line, level))
        self._last_level = level

    def _append(self, line: str, level: str):
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.End)
        if not self.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(line, self._formats[level])
        self.moveCursor(QTextCursor.End)


class _EmitterProxy(QObject):
    """Signals are thread-safe (queued automatically across threads); a plain
    logging.Handler.emit() call is not, and pool log records arrive on
    astropype.pool's QueueListener thread, not the GUI thread."""

    messageLogged = Signal(str)


class QtLogHandler(logging.Handler):
    """A logging.Handler that forwards formatted records to a ConsoleWidget."""

    def __init__(self, console: ConsoleWidget):
        super().__init__()
        self._proxy = _EmitterProxy()
        self._proxy.messageLogged.connect(console.append_line)

    def emit(self, record: logging.LogRecord):
        try:
            message = self.format(record)
        except Exception:
            message = record.getMessage()
        self._proxy.messageLogged.emit(message)


class _StreamRedirect:
    """Minimal file-like object redirecting .write() calls to the console."""

    def __init__(self, console: ConsoleWidget, original):
        self._proxy = _EmitterProxy()
        self._proxy.messageLogged.connect(console.append_line)
        self._original = original

    def write(self, text: str):
        if self._original is not None:
            self._original.write(text)
        text = text.rstrip("\n")
        if text:
            self._proxy.messageLogged.emit(text)

    def flush(self):
        if self._original is not None:
            self._original.flush()


def install_stdout_redirect(console: ConsoleWidget):
    """Mirrors sys.stdout/stderr into the console (in addition to their
    original destination), so plain print() from any future code shows up
    live too, not just logger output."""
    sys.stdout = _StreamRedirect(console, sys.stdout)
    sys.stderr = _StreamRedirect(console, sys.stderr)
