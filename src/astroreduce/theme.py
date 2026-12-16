"""'Mission Control' theme: a late-60s / early-70s space-programme console.

Charcoal consoles, cream panel lettering, amber phosphor read-outs and the
burnt orange / mustard / teal of period mission graphics. Labels are set in
a geometric sans (Futura where available) in spaced capitals; numbers use a
monospace "teletype" face.

The constant names below (BG_PRIMARY, ACCENT_BLUE, ...) are kept from the
previous theme so widgets that import them keep working; the semantic
aliases (AMBER, GO, ALERT, ...) are what new code should use.
"""

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette

ICON_PATH = Path(__file__).resolve().parent / "resources" / "icon.svg"


def app_icon() -> QIcon:
    return QIcon(str(ICON_PATH))

# ---------------------------------------------------------------- palette

BG_PRIMARY = "#15171a"  # console body
BG_SECONDARY = "#1d2024"  # panel face
BG_TERTIARY = "#25292e"  # recessed wells (inputs, lists)
BG_DEEP = "#0e0f11"  # CRT glass
BORDER = "#3a3f46"
BORDER_LIGHT = "#555b63"

TEXT_PRIMARY = "#ece3cf"  # cream panel lettering
TEXT_SECONDARY = "#aaa18d"
TEXT_DIM = "#6f6a5f"

ORANGE = "#e8702a"  # burnt orange, primary accent
AMBER = "#f4b13e"  # phosphor read-outs
MUSTARD = "#c99a2e"
TEAL = "#4fa3a5"
GO = "#7cc4a0"  # mint "go" lamp
ALERT = "#d9472b"  # master-alarm red
PEACH = "#f2a65e"  # pastel orange (log warnings)
CREAM = TEXT_PRIMARY

# legacy names
ACCENT_PINK = ALERT
ACCENT_GREEN = GO
ACCENT_ORANGE = ORANGE
ACCENT_BLUE = TEAL
ACCENT_PURPLE = "#a77fa0"
ACCENT_YELLOW = AMBER
ACCENT_PASTEL_GREEN = GO

RADIUS = "2px"

# Colour ramp for depth / exposure maps: glass black -> deep red -> orange
# -> amber -> cream, like an over-driven phosphor.
HEAT_STOPS = [
    (0.00, "#1a0f0b"),
    (0.22, "#5a1d12"),
    (0.45, "#b8401c"),
    (0.68, ORANGE),
    (0.86, AMBER),
    (1.00, "#fbf1d6"),
]

# Category colours for plots, in order.
SERIES = [ORANGE, TEAL, AMBER, GO, ACCENT_PURPLE, ALERT, CREAM, MUSTARD]

# ------------------------------------------------------------------ fonts

DISPLAY_FAMILIES = ["Futura", "Century Gothic", "Avenir Next", "Avenir", "Helvetica Neue", "Arial"]
MONO_FAMILIES = ["Andale Mono", "Menlo", "DejaVu Sans Mono", "Consolas", "Courier New"]


def _css_families(families: list[str], generic: str) -> str:
    return ", ".join(f'"{f}"' for f in families) + f", {generic}"


DISPLAY_CSS = _css_families(DISPLAY_FAMILIES, "sans-serif")
MONO_CSS = _css_families(MONO_FAMILIES, "monospace")


def _first_available(families: list[str]) -> str:
    available = set(QFontDatabase.families())
    return next((f for f in families if f in available), families[-1])


def display_font(point_size: float = 11, bold: bool = False, spacing: float = 1.5) -> QFont:
    """Geometric sans in spaced capitals, for titles and labels."""
    font = QFont(_first_available(DISPLAY_FAMILIES))
    font.setPointSizeF(point_size)
    font.setBold(bold)
    font.setCapitalization(QFont.AllUppercase)
    font.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return font


def mono_font(point_size: float = 11) -> QFont:
    font = QFont(_first_available(MONO_FAMILIES))
    font.setPointSizeF(point_size)
    font.setStyleHint(QFont.Monospace)
    return font


# ------------------------------------------------------------- stylesheet

STYLESHEET = f"""
QWidget {{
    background-color: {BG_PRIMARY};
    color: {TEXT_PRIMARY};
    font-family: {DISPLAY_CSS};
    font-size: 12px;
}}

QMainWindow, QDialog {{
    background-color: {BG_PRIMARY};
}}

QToolTip {{
    background-color: {BG_DEEP};
    color: {AMBER};
    border: 1px solid {AMBER};
    padding: 4px 6px;
    font-family: {MONO_CSS};
}}

/* ---- menus ---------------------------------------------------------- */

QMenuBar {{
    background-color: {BG_SECONDARY};
    color: {TEXT_PRIMARY};
    border-bottom: 2px solid {ORANGE};
    padding: 2px 4px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 5px 12px;
}}
QMenuBar::item:selected, QMenuBar::item:pressed {{
    background-color: {ORANGE};
    color: {BG_DEEP};
}}

QMenu {{
    background-color: {BG_SECONDARY};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_LIGHT};
    border-top: 2px solid {ORANGE};
    padding: 4px 0px;
}}
QMenu::item {{
    padding: 6px 28px 6px 18px;
}}
QMenu::item:selected {{
    background-color: {ORANGE};
    color: {BG_DEEP};
}}
QMenu::item:disabled {{
    color: {TEXT_DIM};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 10px;
}}
QMenu::indicator {{
    width: 8px;
    height: 8px;
    margin-left: 6px;
    border: 1px solid {BORDER_LIGHT};
}}
QMenu::indicator:checked {{
    background: {AMBER};
    border: 1px solid {AMBER};
}}

/* ---- bars ----------------------------------------------------------- */

QToolBar {{
    background-color: {BG_SECONDARY};
    border: none;
    border-bottom: 1px solid {BORDER};
    spacing: 6px;
    padding: 4px 6px;
}}
QToolBar QToolButton {{
    background-color: transparent;
    padding: 4px 8px;
    color: {TEXT_PRIMARY};
}}
QToolBar QToolButton:hover {{
    background-color: {BG_TERTIARY};
}}
QToolBar QToolButton:pressed {{
    background-color: {ORANGE};
    color: {BG_DEEP};
}}

QStatusBar {{
    background-color: {BG_DEEP};
    border-top: 1px solid {BORDER};
    color: {AMBER};
    font-family: {MONO_CSS};
    font-size: 11px;
}}
QStatusBar QLabel {{
    color: {AMBER};
    font-family: {MONO_CSS};
}}

QSplitter::handle {{
    background-color: {BG_DEEP};
}}
QSplitter::handle:horizontal {{
    width: 3px;
}}
QSplitter::handle:vertical {{
    height: 3px;
}}
QSplitter::handle:hover {{
    background-color: {ORANGE};
}}

QFrame#zoomRow {{
    background-color: {BG_SECONDARY};
    border-bottom: 1px solid {BORDER};
}}

/* ---- panels --------------------------------------------------------- */

QFrame#panel {{
    background-color: {BG_SECONDARY};
    border: 1px solid {BORDER};
    border-left: 3px solid {BORDER_LIGHT};
    border-radius: {RADIUS};
}}

QLabel {{
    background: transparent;
}}
QLabel#panelTitle {{
    color: {TEXT_SECONDARY};
    font-size: 10px;
    font-weight: 600;
}}
QLabel#fieldValue {{
    color: {AMBER};
    font-family: {MONO_CSS};
}}
QLabel#heading {{
    color: {ORANGE};
    font-size: 15px;
    font-weight: 700;
}}

/* ---- inputs --------------------------------------------------------- */

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QDateEdit {{
    background-color: {BG_DEEP};
    color: {AMBER};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    padding: 4px 8px;
    font-family: {MONO_CSS};
    selection-background-color: {ORANGE};
    selection-color: {BG_DEEP};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QDateEdit:focus {{
    border: 1px solid {AMBER};
}}
QLineEdit:disabled, QComboBox:disabled {{
    color: {TEXT_DIM};
}}
QLineEdit[readOnly="true"] {{
    color: {TEXT_SECONDARY};
}}

QComboBox::drop-down {{
    border: none;
    border-left: 1px solid {BORDER};
    width: 18px;
}}
QComboBox::down-arrow {{
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {AMBER};
}}
QComboBox QAbstractItemView {{
    background-color: {BG_SECONDARY};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_LIGHT};
    selection-background-color: {ORANGE};
    selection-color: {BG_DEEP};
    outline: none;
}}

QCheckBox {{
    spacing: 8px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 11px;
    height: 11px;
    border: 1px solid {BORDER_LIGHT};
    background: {BG_DEEP};
}}
QCheckBox::indicator:hover {{
    border: 1px solid {AMBER};
}}
QCheckBox::indicator:checked {{
    background: {GO};
    border: 1px solid {GO};
}}

/* ---- buttons -------------------------------------------------------- */

QPushButton {{
    background-color: {BG_TERTIARY};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_LIGHT};
    border-bottom: 2px solid {BG_DEEP};
    border-radius: {RADIUS};
    padding: 5px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    border: 1px solid {AMBER};
    border-bottom: 2px solid {AMBER};
    color: {AMBER};
}}
QPushButton:pressed, QPushButton:checked {{
    background-color: {AMBER};
    color: {BG_DEEP};
    border: 1px solid {AMBER};
}}
QPushButton:disabled {{
    color: {TEXT_DIM};
    border-color: {BORDER};
}}
QPushButton#primary {{
    background-color: {ORANGE};
    color: {BG_DEEP};
    border: 1px solid {ORANGE};
    border-bottom: 2px solid #9c4615;
}}
QPushButton#primary:hover {{
    background-color: {AMBER};
    border-color: {AMBER};
}}

QToolButton {{
    background: transparent;
    border: none;
}}

/* ---- lists & tables ------------------------------------------------- */

QListWidget, QTreeView, QListView {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER};
    border-radius: {RADIUS};
    outline: none;
}}
QListWidget::item {{
    padding: 3px 6px;
}}
QListWidget::item:hover, QTreeView::item:hover {{
    background-color: {BG_TERTIARY};
}}
QListWidget::item:selected, QTreeView::item:selected {{
    background-color: {ORANGE};
    color: {BG_DEEP};
}}
/* tick boxes of list rows: drawn like QCheckBox, also on a selected (orange) row */
QListWidget::indicator, QListView::indicator {{
    width: 11px;
    height: 11px;
    border: 1px solid {BORDER_LIGHT};
    background: {BG_DEEP};
}}
QListWidget::indicator:checked, QListView::indicator:checked {{
    background: {GO};
    border: 1px solid {GO};
}}
QListWidget::indicator:selected, QListView::indicator:selected {{
    border: 1px solid {BG_DEEP};
}}

QTableView {{
    background-color: {BG_DEEP};
    alternate-background-color: #14161a;
    color: {TEXT_PRIMARY};
    gridline-color: #24272c;
    border: 1px solid {BORDER};
    font-family: {MONO_CSS};
    font-size: 11px;
    selection-background-color: {ORANGE};
    selection-color: {BG_DEEP};
    outline: none;
}}
QHeaderView {{
    background-color: {BG_SECONDARY};
}}
QHeaderView::section {{
    background-color: {BG_SECONDARY};
    color: {ORANGE};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 2px solid {ORANGE};
    padding: 5px 8px;
    font-family: {DISPLAY_CSS};
    font-size: 10px;
    font-weight: 700;
}}
QHeaderView::section:vertical {{
    color: {TEXT_DIM};
    border-bottom: 1px solid #24272c;
    font-family: {MONO_CSS};
    font-weight: 400;
}}
QTableCornerButton::section {{
    background-color: {BG_SECONDARY};
    border: none;
    border-bottom: 2px solid {ORANGE};
}}

/* ---- tabs ----------------------------------------------------------- */

QTabWidget::pane {{
    border: 1px solid {BORDER};
    top: -1px;
}}
QTabBar::tab {{
    background: {BG_SECONDARY};
    color: {TEXT_SECONDARY};
    padding: 6px 16px;
    border: 1px solid {BORDER};
    border-bottom: none;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    color: {BG_DEEP};
    background: {AMBER};
}}

/* ---- progress ------------------------------------------------------- */

QProgressBar {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER_LIGHT};
    border-radius: {RADIUS};
    color: {CREAM};
    text-align: center;
    font-family: {MONO_CSS};
    height: 16px;
}}
QProgressBar::chunk {{
    background-color: {ORANGE};
    width: 8px;
    margin: 1px;
}}

/* ---- scrollbars ----------------------------------------------------- */

QScrollBar:vertical, QScrollBar:horizontal {{
    background: {BG_PRIMARY};
    border: none;
}}
QScrollBar:vertical {{
    width: 10px;
}}
QScrollBar:horizontal {{
    height: 10px;
}}
QScrollBar::handle {{
    background: {BORDER_LIGHT};
    min-height: 24px;
    min-width: 24px;
    margin: 2px;
}}
QScrollBar::handle:hover {{
    background: {AMBER};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    height: 0px;
    width: 0px;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
}}
"""


def apply_theme(app) -> None:
    """Install the stylesheet, palette and default font on a QApplication."""
    app.setStyle("Fusion")
    app.setWindowIcon(app_icon())  # consistent base for the stylesheet across platforms
    palette = QPalette()
    for role, color in (
        (QPalette.Window, BG_PRIMARY),
        (QPalette.WindowText, TEXT_PRIMARY),
        (QPalette.Base, BG_DEEP),
        (QPalette.AlternateBase, BG_SECONDARY),
        (QPalette.Text, TEXT_PRIMARY),
        (QPalette.Button, BG_TERTIARY),
        (QPalette.ButtonText, TEXT_PRIMARY),
        (QPalette.Highlight, ORANGE),
        (QPalette.HighlightedText, BG_DEEP),
        (QPalette.ToolTipBase, BG_DEEP),
        (QPalette.ToolTipText, AMBER),
        (QPalette.PlaceholderText, TEXT_DIM),
    ):
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    font = QFont(_first_available(DISPLAY_FAMILIES))
    font.setPointSizeF(12)
    app.setFont(font)
    # name only installed families, so Qt doesn't spend time resolving aliases
    stylesheet = STYLESHEET.replace(DISPLAY_CSS, f'"{_first_available(DISPLAY_FAMILIES)}"')
    stylesheet = stylesheet.replace(MONO_CSS, f'"{_first_available(MONO_FAMILIES)}"')
    app.setStyleSheet(stylesheet)


# --------------------------------------------------------------- matplotlib


def mpl_rc() -> dict:
    """rcParams that dress a matplotlib figure in the console palette."""
    display = _first_available(DISPLAY_FAMILIES)
    return {
        "figure.facecolor": BG_PRIMARY,
        "axes.facecolor": BG_DEEP,
        "savefig.facecolor": BG_PRIMARY,
        "axes.edgecolor": BORDER_LIGHT,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": ORANGE,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": "#3a3328",
        "grid.linestyle": (0, (2, 3)),
        "grid.linewidth": 0.6,
        "text.color": TEXT_PRIMARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.family": "sans-serif",
        "font.sans-serif": [display, *DISPLAY_FAMILIES, "DejaVu Sans"],
        # macOS ships Futura only as Medium (500) / Bold / ExtraBold; asking
        # for "normal" (400) makes matplotlib warn on every text it draws.
        "font.weight": "medium",
        "axes.labelweight": "medium",
        "figure.titleweight": "medium",
        "figure.labelweight": "medium",
        "legend.facecolor": BG_SECONDARY,
        "legend.edgecolor": BORDER,
        "legend.labelcolor": TEXT_PRIMARY,
        "legend.fontsize": 8,
    }


def heat_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("mission_heat", HEAT_STOPS)
    return cmap.with_extremes(bad=(0, 0, 0, 0), under=(0, 0, 0, 0))
