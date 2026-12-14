"""Display processing ported from maskfits (binning, smoothing, colormaps),
and how the main window and preview canvas use it."""

import numpy as np
import pytest
from astropy.io import fits
from PySide6.QtCore import QPoint, QSettings, Qt

from astroreduce.colormaps import (
    COLORMAP_LUTS,
    COLORMAP_NAMES,
    ISOPY_NAME,
    MIDAS_NAME,
    active_lut,
    build_isopy_lut,
)
from astroreduce.display import DisplayState, bin_func, gaussian_smooth, isopy_cuts_and_stops

# ------------------------------------------------------------------ binning


def test_bin_func_block_mean_and_trim():
    data = np.arange(7 * 5, dtype=float).reshape(7, 5)
    binned = bin_func(data, 2)
    assert binned.shape == (3, 2)  # remainder row/column trimmed
    assert binned[0, 0] == pytest.approx(data[:2, :2].mean())
    assert binned[2, 1] == pytest.approx(data[4:6, 2:4].mean())
    assert bin_func(data, 1) is data


def test_bin_func_nan_taints_block():
    data = np.ones((4, 4))
    data[0, 0] = np.nan
    binned = bin_func(data, 2)
    assert np.isnan(binned[0, 0])
    assert np.isfinite(binned[1:, 1:]).all()


# ---------------------------------------------------------------- smoothing


def test_gaussian_smooth_preserves_flat_level_around_nans():
    data = np.full((30, 30), 5.0)
    data[10:13, 10:13] = np.nan
    smoothed = gaussian_smooth(data, 2.0)
    finite = np.isfinite(smoothed)
    # NaNs don't bleed: the surroundings stay exactly at the flat level
    assert np.allclose(smoothed[finite], 5.0)
    assert gaussian_smooth(data, 0) is data


def test_gaussian_smooth_spreads_a_point_source():
    data = np.zeros((21, 21))
    data[10, 10] = 1.0
    smoothed = gaussian_smooth(data, 2.0)
    assert smoothed[10, 10] < 1.0
    assert smoothed.sum() == pytest.approx(1.0, rel=1e-6)


def test_display_state_composes_and_caches():
    rng = np.random.default_rng(1)
    original = rng.normal(size=(40, 60))
    state = DisplayState(original)
    assert state.data() is original

    state.smooth_sigma = 1.5
    smoothed = state.data()
    assert state.data() is smoothed  # cached

    state.bin_factor = 4
    both = state.data()
    assert both.shape == (10, 15)
    assert np.allclose(both, bin_func(gaussian_smooth(original, 1.5), 4))

    state.smooth_sigma = None
    assert np.allclose(state.data(), bin_func(original, 4))
    state.bin_factor = 1
    assert state.data() is original


def test_display_state_original_coordinates():
    state = DisplayState(np.zeros((30, 30)), bin_factor=3)
    assert state.to_original(0, 0) == (1.0, 1.0)  # centre of the first 3x3 block
    assert state.to_original(2, 5) == (7.0, 16.0)
    state.bin_factor = 1
    assert state.to_original(4.5, 2) == (4.5, 2)


# ---------------------------------------------------------------- colormaps


def test_colormap_luts():
    assert COLORMAP_NAMES[-2:] == [MIDAS_NAME, ISOPY_NAME]
    for lut in COLORMAP_LUTS.values():
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
    midas = COLORMAP_LUTS[MIDAS_NAME]
    assert len({tuple(c) for c in midas}) > 20  # banded, many colours
    assert ISOPY_NAME not in COLORMAP_LUTS


def test_coolwarm_is_the_background_windows_colormap():
    """The preview's Coolwarm: the same table as matplotlib's coolwarm (the background window's)."""
    import matplotlib

    assert COLORMAP_NAMES[:4] == ["Grayscale", "Viridis", "Inferno", "Coolwarm"]
    expected = (matplotlib.colormaps["coolwarm"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    # its anchors rounded to 5 decimals: at most one level off
    assert np.abs(COLORMAP_LUTS["Coolwarm"].astype(int) - expected).max() <= 1
    lut = COLORMAP_LUTS["Coolwarm"]
    assert lut[0, 2] > lut[0, 0] and lut[-1, 0] > lut[-1, 2]  # blue low, red high
    assert abs(int(lut[128, 0]) - int(lut[128, 2])) < 10  # grey in the middle


def test_active_lut_inverts_and_falls_back():
    gray = COLORMAP_LUTS["Grayscale"]
    inverted = active_lut("Grayscale", inverted=True)
    assert tuple(inverted[0]) == (255, 255, 255) and tuple(inverted[-1]) == (0, 0, 0)
    assert active_lut(ISOPY_NAME) is gray  # no per-image table yet
    table = build_isopy_lut([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0])
    assert active_lut(ISOPY_NAME, isopy_lut=table) is table


def test_isopy_cuts_follow_zeropoint_and_pixel_scale():
    header = fits.Header({"ZP": 25.0, "PXSCALE": 2.0})
    vmin, vmax, stops = isopy_cuts_and_stops(header, None)
    assert vmax == pytest.approx(10 ** (-0.4 * (22 - 25)) * 4)
    assert vmin == pytest.approx(-(10 ** (-0.4 * (27 - 25))) * 4)
    assert len(stops) == 8 and stops[0] == 0 and stops[-1] == 1
    assert stops == sorted(stops)

    header["BG"] = 100.0
    vmin_bg, vmax_bg, stops_bg = isopy_cuts_and_stops(header, None)
    assert vmin_bg == pytest.approx(vmin + 100) and vmax_bg == pytest.approx(vmax + 100)
    assert stops_bg == stops

    lut = build_isopy_lut(stops)
    assert tuple(lut[0]) == (0, 0, 0)
    assert tuple(lut[-1]) == (128, 0, 128)  # purple at the bright end


# ----------------------------------------------------------- GUI behaviour


@pytest.fixture
def window(qtbot, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    qapp.setOrganizationName("astroreduce-tests")
    qapp.setApplicationName("astroreduce-tests")
    from astroreduce.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    rng = np.random.default_rng(3)
    data = rng.normal(1000, 10, size=(90, 120)).astype(np.float32)
    data[40:50, 60:70] += 500
    header = fits.Header({"ZP": 25.0, "PXSCALE": 1.5})
    path = tmp_path / "frame.fits"
    fits.PrimaryHDU(data=data, header=header).writeto(path)
    win._load_image(str(path))
    return win


def test_double_click_resets_zoom_and_pan(window, qtbot):
    canvas = window.image_canvas
    canvas.zoom_in()
    canvas.zoom_in()
    canvas.view_cx += 17
    canvas.view_cy -= 9
    assert canvas.zoom_mult > 1
    qtbot.mouseDClick(canvas, Qt.LeftButton, pos=QPoint(30, 30))
    assert canvas.zoom_mult == 1.0
    assert (canvas.view_cx, canvas.view_cy) == (60, 45)
    assert window.zoom_label.text() == "1"


def test_bin_and_unbin_keeps_view(window):
    canvas = window.image_canvas
    canvas.view_cx, canvas.view_cy = 30.0, 60.0
    window.bin_factor_edit.setText("3")
    window.bin_button.setChecked(True)
    window._on_bin_toggled()
    assert canvas._data.shape == (30, 40)
    assert (canvas.view_cx, canvas.view_cy) == pytest.approx((10.0, 20.0))

    window.bin_factor_edit.setText("5")
    window._on_bin_factor_edited()
    assert canvas._data.shape == (18, 24)
    assert (canvas.view_cx, canvas.view_cy) == pytest.approx((6.0, 12.0))

    window.bin_button.setChecked(False)
    window._on_bin_toggled()
    assert canvas._data.shape == (90, 120)
    assert (canvas.view_cx, canvas.view_cy) == pytest.approx((30.0, 60.0))


def test_smoothing_toggle_and_sigma(window):
    original = window.image_canvas._data
    window.smooth_sigma_edit.setText("2")
    window.smooth_button.setChecked(True)
    window._on_smooth_toggled()
    smoothed = window.image_canvas._data
    assert smoothed.shape == original.shape
    assert smoothed.std() < original.std()

    window.smooth_sigma_edit.setText("0")
    window._on_sigma_edited()
    assert not window.smooth_button.isChecked()
    assert window.image_canvas._data is original


def test_settings_persist_to_next_image(window, tmp_path):
    window.bin_factor_edit.setText("2")
    window.bin_button.setChecked(True)
    window._on_bin_toggled()
    path = tmp_path / "second.fits"
    fits.PrimaryHDU(data=np.ones((40, 60), dtype=np.float32)).writeto(path)
    window._load_image(str(path))
    assert window.image_canvas._data.shape == (20, 30)


def test_cursor_readout_uses_original_pixels(window):
    window.bin_factor_edit.setText("3")
    window.bin_button.setChecked(True)
    window._on_bin_toggled()
    seen = {}
    window.pixel_info_widget.update_info = lambda **kw: seen.update(kw)
    window._on_cursor_moved(5, 4)
    assert (seen["x"], seen["y"]) == (16, 13)
    assert seen["value"] == pytest.approx(window._display.data()[4, 5])


def test_invert_and_isopy_restore_cuts(window):
    canvas = window.image_canvas
    window._set_inverted(True)
    assert tuple(canvas.lut[0]) == (255, 255, 255)
    assert window.cutout_widget.lut is canvas.lut
    window._set_inverted(False)

    user_cuts = (canvas.lowcut, canvas.highcut)
    window._set_colormap(ISOPY_NAME)
    vmin, vmax, _ = isopy_cuts_and_stops(window._image.header, window._image.wcs)
    assert (canvas.lowcut, canvas.highcut) == pytest.approx((vmin, vmax))
    assert tuple(canvas.lut[-1]) == (128, 0, 128)

    window._set_colormap(MIDAS_NAME)
    assert (canvas.lowcut, canvas.highcut) == pytest.approx(user_cuts)
    assert canvas.lut is COLORMAP_LUTS[MIDAS_NAME]


def test_object_name_shown_above_preview(window, tmp_path):
    assert window.object_label.text() == "frame.fits"  # no OBJECT keyword
    header = fits.Header({"OBJECT": "m33", "FILTER": "r", "EXPTIME": 60.0})
    path = tmp_path / "named.fits"
    fits.PrimaryHDU(data=np.ones((40, 60), dtype=np.float32), header=header).writeto(path)
    window._load_image(str(path))
    assert window.object_label.text() == "M33"
    assert "filter r" in window.object_label.toolTip() and "60 s" in window.object_label.toolTip()


def test_zoomed_out_preview_has_no_stripes(qtbot):
    """Alternating columns (worst case for every-Nth-pixel decimation)
    must render as an even grey when zoomed out, not as stripes."""
    from astroreduce.widgets.image_canvas import ImageCanvas

    canvas = ImageCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(300, 200)
    canvas.show()
    data = np.zeros((2000, 3000))
    data[:, ::2] = 1.0
    data[5, 7] = np.nan  # a bad pixel doesn't blank its block
    canvas.stretch_name = "linear"
    canvas.set_data(data, 0.0, 1.0)
    assert canvas.zoom < 0.2

    image = canvas.grab().toImage()
    x0, y0 = canvas.img_to_widget(0, 0)
    x1, y1 = canvas.img_to_widget(3000, 2000)
    values = np.array([
        image.pixelColor(x, y).red()
        for x in range(int(x0) + 3, int(x1) - 3, 3)
        for y in range(int(y0) + 3, int(y1) - 3, 7)
    ])
    assert values.std() < 3 and abs(values.mean() - 128) < 6

    reduced = canvas._reduced_data(10)
    assert np.isfinite(reduced).all()
    assert np.allclose(reduced.ravel()[1:], 0.5)  # block (0, 0) holds the NaN
    canvas.set_data(data * 2, 0.0, 1.0)  # new data drops the cached reductions
    assert all(not np.allclose(r.ravel()[1:], 0.5) for r in canvas._reduced.values())


# ----------------------------------------------------- N.I.N.A. auto-stretch


def test_mtf_properties():
    from astroreduce.imagedata import mtf

    assert mtf(0.3, 0.0) == 0.0 and mtf(0.3, 1.0) == 1.0
    assert mtf(0.3, 0.3) == pytest.approx(0.5)  # m maps to mid grey
    assert mtf(0.5, 0.37) == pytest.approx(0.37)  # 0.5 is linear
    x = np.linspace(0, 1, 11)
    assert np.all(np.diff(mtf(0.05, x)) > 0)


def test_stf_cuts_and_midtone_follow_nina():
    from astroreduce.imagedata import STF_TARGET_BACKGROUND, mtf, robust_stats, stf_cuts, stf_midtone

    rng = np.random.default_rng(7)
    data = rng.normal(1000, 10, size=(400, 600))
    data[200, 300] = 60000  # a saturated star sets the white point
    median, mad = robust_stats(data)
    assert median == pytest.approx(1000, abs=1)
    assert 1.4826 * mad == pytest.approx(10, rel=0.05)
    low, high = stf_cuts(data, (median, mad))
    assert low == pytest.approx(median - 2.8 * 1.4826 * mad)
    assert high == 60000
    m = stf_midtone(median, low, high)
    assert mtf(m, (median - low) / (high - low)) == pytest.approx(STF_TARGET_BACKGROUND)


def test_images_open_with_nina_stretch(window):
    from astroreduce.imagedata import STF, mtf

    canvas = window.image_canvas
    assert canvas.stretch_name == STF
    median = window._stats[0]
    level = mtf(canvas.midtone, (median - canvas.lowcut) / (canvas.highcut - canvas.lowcut))
    assert level == pytest.approx(0.2)
    # other cuts keep the background at 20 % grey too
    window._set_cuts_mode("zscale")
    level = mtf(canvas.midtone, (median - canvas.lowcut) / (canvas.highcut - canvas.lowcut))
    assert level == pytest.approx(0.2)
    window._set_stretch("linear")
    assert canvas.stretch_name == "linear"


def test_default_profiles_loaded_at_startup(window):
    from astroreduce.tools.profiles_tab import DEFAULT_CAMERA_PROFILE, DEFAULT_TELESCOPE_PROFILE

    tab = window.profiles_tab
    assert tab.camera_profile_path == DEFAULT_CAMERA_PROFILE
    assert tab.telescope_profile_path == DEFAULT_TELESCOPE_PROFILE
    assert tab.camera_status.text().startswith("Loaded")
    assert tab.telescope_status.text().startswith("Loaded")


def test_missing_default_profile_is_not_fatal(window, tmp_path):
    tab = window.profiles_tab
    tab.camera_profile_path = None
    tab.load_defaults(camera=tmp_path / "nope.yaml", telescope=tmp_path / "nope2.yaml")
    assert tab.camera_profile_path is None


def test_smooth_and_bin_defaults(window):
    assert window.smooth_sigma_edit.text() == "2"
    assert window.bin_factor_edit.text() == "4"
    window.bin_factor_edit.setText("x")
    assert window._read_bin_factor() == 4
    window.smooth_sigma_edit.setText("x")
    assert window._read_sigma() == 2.0
