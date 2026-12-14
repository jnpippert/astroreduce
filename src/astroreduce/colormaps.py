"""Display colormaps, ported from maskfits: 256-entry RGB lookup tables.

Grayscale / Viridis / Inferno are smooth ramps, Coolwarm is the diverging
blue-grey-red map of the background window (astroreduce.background_window),
for residuals and backgrounds around a level; Midas Rainbow is a stepped
(banded) table that makes isophotes stand out, and IsoPy is the pysophotes
surface-brightness colormap whose stop positions depend on each image's
zero point and pixel scale (see display.isopy_cuts_and_stops), so it is
built per image with build_isopy_lut() rather than stored here.
"""

import numpy as np

# (t, r, g, b) control points, t and colors in [0, 1]. Viridis/Inferno are close
# perceptual approximations (a handful of anchor points interpolated), not exact
# reproductions of the matplotlib tables. Coolwarm is matplotlib's own anchor
# list (its 'coolwarm' segment data): the same 256 colours as the background
# window, without importing matplotlib at start-up.
_STOPS: dict[str, list[tuple[float, float, float, float]]] = {
    "Grayscale": [
        (0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0, 1.0),
    ],
    "Viridis": [
        (0.00, 0.267, 0.005, 0.329),
        (0.13, 0.283, 0.141, 0.458),
        (0.25, 0.254, 0.265, 0.530),
        (0.38, 0.207, 0.372, 0.553),
        (0.50, 0.164, 0.471, 0.558),
        (0.63, 0.128, 0.567, 0.551),
        (0.75, 0.135, 0.659, 0.518),
        (0.88, 0.267, 0.749, 0.441),
        (1.00, 0.993, 0.906, 0.144),
    ],
    "Inferno": [
        (0.00, 0.001, 0.000, 0.014),
        (0.20, 0.259, 0.038, 0.408),
        (0.40, 0.578, 0.148, 0.404),
        (0.60, 0.865, 0.317, 0.226),
        (0.80, 0.988, 0.645, 0.039),
        (1.00, 0.988, 0.998, 0.645),
    ],
    "Coolwarm": [
        (0.00000, 0.22981, 0.29872, 0.75368),
        (0.03125, 0.26623, 0.35309, 0.80147),
        (0.06250, 0.30387, 0.40654, 0.84496),
        (0.09375, 0.34280, 0.45876, 0.88373),
        (0.12500, 0.38301, 0.50942, 0.91739),
        (0.15625, 0.42437, 0.55815, 0.94562),
        (0.18750, 0.46667, 0.60456, 0.96815),
        (0.21875, 0.50964, 0.64828, 0.98479),
        (0.25000, 0.55295, 0.68893, 0.99538),
        (0.28125, 0.59626, 0.72615, 0.99984),
        (0.31250, 0.63918, 0.75960, 0.99815),
        (0.34375, 0.68129, 0.78896, 0.99036),
        (0.37500, 0.72219, 0.81395, 0.97657),
        (0.40625, 0.76146, 0.83430, 0.95695),
        (0.43750, 0.79869, 0.84979, 0.93169),
        (0.46875, 0.83347, 0.86021, 0.90107),
        (0.50000, 0.86540, 0.86541, 0.86540),
        (0.53125, 0.89779, 0.84894, 0.82088),
        (0.56250, 0.92413, 0.82738, 0.77451),
        (0.59375, 0.94447, 0.80093, 0.72674),
        (0.62500, 0.95885, 0.76977, 0.67801),
        (0.65625, 0.96733, 0.73413, 0.62875),
        (0.68750, 0.96995, 0.69427, 0.57938),
        (0.71875, 0.96681, 0.65042, 0.53026),
        (0.75000, 0.95800, 0.60284, 0.48178),
        (0.78125, 0.94366, 0.55175, 0.43424),
        (0.81250, 0.92394, 0.49731, 0.38797),
        (0.84375, 0.89905, 0.43956, 0.34323),
        (0.87500, 0.86919, 0.37831, 0.30027),
        (0.90625, 0.83462, 0.31287, 0.25930),
        (0.93750, 0.79563, 0.24128, 0.22053),
        (0.96875, 0.75253, 0.15725, 0.18412),
        (1.00000, 0.70567, 0.01556, 0.15023),
    ],
}

# MIDAS-style colormap (originally midascmap.py's ListedColormap +
# BoundaryNorm): each colour is a flat band between two boundaries.
_MIDAS_COLORS = [
    "#000000", "#1500e6", "#fd02ff", "#ffb500", "#fcff0e", "#00ffaa", "#58caff",
    "#ffadff", "#fffeff", "#fedbf9", "#ffaefd", "#d370fe", "#a19dfe", "#5bc9fe",
    "#00ffff", "#00ffad", "#00fd0c", "#99fe00", "#feff01", "#ffd800", "#ffc500",
    "#ffb600", "#ff6e01", "#ff4e00", "#fe0000", "#ff00b6", "#ff00fe", "#c500ee",
    "#9800e8", "#8500e5", "#1500e5", "#1301d3", "#0f00bb", "#000124", "#000000",
]
_MIDAS_BOUNDARIES_PCT = [
    0.0, 0.25157233, 0.62893082, 1.00628931, 1.3836478, 1.88679245, 2.26415094,
    2.64150943, 3.01886792, 3.39622642, 4.1509434, 5.40880503, 6.5408805,
    8.17610063, 9.3081761, 11.32075472, 13.20754717, 15.59748428, 17.61006289,
    20.75471698, 24.27672956, 24.65408805, 28.17610063, 32.0754717,
    33.33333333, 37.61006289, 43.52201258, 50.56603774, 57.98742138,
    59.24528302, 65.91194969, 76.10062893, 77.35849057, 87.54716981,
    89.05660377, 100.0,
]

MIDAS_NAME = "Midas Rainbow"

ISOPY_NAME = "IsoPy"
ISOPY_COLOR_NAMES = ["black", "lightgray", "blue", "green", "yellow", "orange", "red", "purple"]
_ISOPY_COLOR_RGB: dict[str, tuple[float, float, float]] = {
    "black": (0.0, 0.0, 0.0),
    "lightgray": (0.827, 0.827, 0.827),
    "blue": (0.0, 0.0, 1.0),
    "green": (0.0, 0.502, 0.0),
    "yellow": (1.0, 1.0, 0.0),
    "orange": (1.0, 0.647, 0.0),
    "red": (1.0, 0.0, 0.0),
    "purple": (0.502, 0.0, 0.502),
}

COLORMAP_NAMES = [*_STOPS.keys(), MIDAS_NAME, ISOPY_NAME]


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def _build_lut(stops: list[tuple[float, float, float, float]]) -> np.ndarray:
    ts = [s[0] for s in stops]
    x = np.linspace(0.0, 1.0, 256)
    r = np.interp(x, ts, [s[1] for s in stops])
    g = np.interp(x, ts, [s[2] for s in stops])
    b = np.interp(x, ts, [s[3] for s in stops])
    return (np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0) * 255).astype(np.uint8)


def _build_stepped_lut(colors_hex: list[str], boundaries_pct: list[float]) -> np.ndarray:
    """colors_hex[i] fills the band [boundaries_pct[i], boundaries_pct[i+1])."""
    colors_rgb = np.array([_hex_to_rgb(c) for c in colors_hex], dtype=np.uint8)
    boundaries = np.array(boundaries_pct, dtype=np.float64)
    x_pct = np.linspace(0.0, 100.0, 256)
    idx = np.searchsorted(boundaries, x_pct, side="right") - 1
    idx = np.clip(idx, 0, len(colors_hex) - 1)
    return colors_rgb[idx]


COLORMAP_LUTS: dict[str, np.ndarray] = {name: _build_lut(stops) for name, stops in _STOPS.items()}
COLORMAP_LUTS[MIDAS_NAME] = _build_stepped_lut(_MIDAS_COLORS, _MIDAS_BOUNDARIES_PCT)
# No COLORMAP_LUTS[ISOPY_NAME]: its stops are per image, see build_isopy_lut().


def build_isopy_lut(stops_t: list[float]) -> np.ndarray:
    """256-entry RGB LUT for IsoPy from its 8 fractional stop positions,
    matching ISOPY_COLOR_NAMES in order (sorted defensively, since np.interp
    needs increasing x even for a pathological header)."""
    stops = [(t, *_ISOPY_COLOR_RGB[name]) for t, name in sorted(zip(stops_t, ISOPY_COLOR_NAMES))]
    return _build_lut(stops)


def active_lut(name: str, inverted: bool = False, isopy_lut: np.ndarray | None = None) -> np.ndarray:
    """The LUT to render with: the named one (IsoPy needs its per-image
    table passed in), reversed when inverted."""
    if name == ISOPY_NAME:
        lut = isopy_lut if isopy_lut is not None else COLORMAP_LUTS["Grayscale"]
    else:
        lut = COLORMAP_LUTS[name]
    return np.ascontiguousarray(lut[::-1]) if inverted else lut
