"""Console colours: info cream, warning orange, error red, finished green."""

from PySide6.QtGui import QColor

from astroreduce.theme import ALERT, CREAM, GO, PEACH
from astroreduce.widgets.console import ERROR, INFO, SUCCESS, WARNING, ConsoleWidget, line_level


def test_line_levels():
    assert line_level("[INFO   ] 12/10/2026 13:48:40 : staged 5 files") == INFO
    assert line_level("[WARNING] 12/10/2026 13:48:40 : no 30s darks - dark correction skipped") == WARNING
    assert line_level("[ERROR  ] 12/10/2026 13:48:40 : astroreduce.pipeline: run failed") == ERROR
    assert line_level("[CRITICAL] x") == ERROR
    assert line_level("[INFO   ] 12/10/2026 : \tfinished after 0.02 seconds") == SUCCESS
    assert line_level("[INFO   ] 12/10/2026 : All files processed successfully.") == SUCCESS
    assert line_level("pipeline finished") == SUCCESS
    assert line_level("[INFO   ] x : pipeline finished with 2 failed frames") == INFO
    assert line_level("[INFO   ] x : refinished") == INFO  # whole words only
    # traceback lines follow the error before them, then plain lines are info again
    assert line_level("Traceback (most recent call last):", INFO) == ERROR
    assert line_level('  File "pipeline.py", line 4', ERROR) == ERROR
    assert line_level("BrokenPipeError: [Errno 32] Broken pipe", ERROR) == ERROR
    assert line_level("[INFO   ] x : next step", ERROR) == INFO
    assert line_level("pipeline finished", ERROR) == SUCCESS
    assert line_level("astropy.io.fits.VerifyError: card", ERROR) == ERROR
    assert line_level("  indented", WARNING) == WARNING
    assert line_level("plain", WARNING) == INFO


def _colors(console: ConsoleWidget) -> list:
    doc = console.document()
    return [doc.findBlockByNumber(i).charFormat().foreground().color().name() for i in range(doc.blockCount())]


def test_console_colours_lines(qtbot):
    console = ConsoleWidget()
    qtbot.addWidget(console)
    console.append_line("[INFO   ] t : staged 5 files")
    console.append_line("[WARNING] t : no flats")
    console.append_line("[ERROR  ] t : run failed\nTraceback (most recent call last):\n  File \"x\", line 1\nValueError: bad")
    console.append_line("[INFO   ] t : finished after 1 seconds")
    first = console.document().firstBlock()
    texts, colors = [], []
    block = first
    while block.isValid():
        texts.append(block.text())
        it = block.begin()
        colors.append(it.fragment().charFormat().foreground().color().name())
        block = block.next()
    assert texts[0] == "[INFO   ] t : staged 5 files" and len(texts) == 7
    expected = [CREAM, PEACH, ALERT, ALERT, ALERT, ALERT, GO]
    assert colors == [QColor(c).name() for c in expected]
    assert console.toPlainText().endswith("finished after 1 seconds")
