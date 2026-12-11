"""Sky-survey background of the sky map, with synthetic images (the
conftest switches the network off for every test)."""

import io
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from PySide6.QtCore import QSettings

pytest.importorskip("pytestqt")

from astroreduce.database import SkyPlotWindow, projection, sky_survey
from astroreduce.database.sky_survey import SkyImage


def _halves_allsky(width=360):
    """CAR all-sky that is red east of RA 0 (0 < RA < 180), blue west."""
    rgb = np.zeros((width // 2, width, 3), dtype=np.uint8)
    rgb[:, : width // 2, 0] = 255  # left half = RA 180..0 (RA grows to the left)
    rgb[:, width // 2 :, 2] = 255
    return SkyImage("CAR", rgb)


# ---------------------------------------------------------------- geometry


def test_car_pixel_coordinates():
    image = SkyImage("CAR", np.zeros((180, 360, 3), dtype=np.uint8))
    row, col = sky_survey.pixel_coords(image, [0.0, 90.0, 270.0, 0.0], [0.0, 0.0, 0.0, 45.0])
    assert col[0] == pytest.approx(179.5) and row[0] == pytest.approx(89.5)
    assert col[1] == pytest.approx(89.5)  # east is left
    assert col[2] == pytest.approx(269.5)
    assert row[3] == pytest.approx(44.5)  # north is up


def test_tan_pixel_coordinates():
    image = SkyImage("TAN", np.zeros((100, 100, 3), dtype=np.uint8), ra=150.0, dec=20.0, fov=1.0)
    row, col = sky_survey.pixel_coords(image, [150.0, 150.2, 150.0, 330.0], [20.0, 20.0, 20.2, -20.0])
    assert (row[0], col[0]) == pytest.approx((49.5, 49.5))
    assert col[1] < 49.5 and row[1] == pytest.approx(49.5, abs=0.5)  # east -> left
    assert row[2] < 49.5 and col[2] == pytest.approx(49.5)  # north -> up
    assert np.isnan(row[3]) and np.isnan(col[3])  # opposite side of the sky


def test_render_places_sky_on_the_map():
    image = _halves_allsky()
    xlim, ylim = (-projection.X_MAX, projection.X_MAX), (-projection.Y_MAX, projection.Y_MAX)
    rgba = sky_survey.render(image, xlim, ylim, 400, 200)
    assert rgba.shape == (200, 400, 4)

    def pixel(ra, dec):
        x, y = projection.project(ra, dec)
        col = int((x - xlim[0]) / (xlim[1] - xlim[0]) * 400)
        row = int((ylim[1] - y) / (ylim[1] - ylim[0]) * 200)
        return rgba[row, col]

    east, west = pixel(90.0, 10.0), pixel(270.0, -10.0)
    assert east[0] > 0.5 and east[2] == 0 and east[3] == 1
    assert west[2] > 0.5 and west[0] == 0
    assert rgba[0, 0, 3] == 0  # corner is off the sky: transparent


# ------------------------------------------------------------------- fetching


def _jpeg(width, height, colour=(200, 100, 50)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_fetch_allsky_builds_request_and_caches(tmp_path):
    calls = []

    def download(url, timeout=30.0):
        calls.append(url)
        return _jpeg(64, 32)

    image = sky_survey.fetch_allsky("DSS2 colour", cache_dir=tmp_path, download=download)
    assert image.kind == "CAR" and image.rgb.shape == (32, 64, 3)
    query = parse_qs(urlparse(calls[0]).query)
    assert query["hips"] == ["CDS/P/DSS2/color"] and query["projection"] == ["CAR"]
    assert float(query["fov"][0]) == 360 and query["format"] == ["jpg"]
    assert query["width"] == [str(sky_survey.ALLSKY_WIDTH)]
    again = sky_survey.fetch_allsky("DSS2 colour", cache_dir=tmp_path, download=download)
    assert len(calls) == 1 and np.array_equal(again.rgb, image.rgb)  # from disk


def test_fetch_cutout_request(tmp_path):
    calls = []
    image = sky_survey.fetch_cutout(
        23.46, 30.66, 2.0, "2MASS colour", cache_dir=False,
        download=lambda url, timeout=30.0: calls.append(url) or _jpeg(32, 32),
    )
    query = parse_qs(urlparse(calls[0]).query)
    assert query["projection"] == ["TAN"] and query["hips"] == ["CDS/P/2MASS/color"]
    assert float(query["ra"][0]) == pytest.approx(23.46) and float(query["fov"][0]) == 2.0
    assert (image.kind, image.fov) == ("TAN", 2.0)


def test_cutout_request_is_stable_under_small_pans():
    a = sky_survey.cutout_request(23.40, 30.60, 1.5, 1.0)
    b = sky_survey.cutout_request(23.45, 30.63, 1.5, 1.0)
    assert a == b
    ra, dec, fov = a
    assert fov == 4.0  # 1.6 x 1.5 deg, rounded up to a power of two
    assert sky_survey.cutout_request(0.0, 0.0, 200.0, 100.0)[2] == sky_survey.CUTOUT_MAX_FOV


# --------------------------------------------------------------------- window


@pytest.fixture
def sky(qtbot, populated_db, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    qapp.setOrganizationName("astroreduce-tests")
    qapp.setApplicationName("astroreduce-tests")
    window = SkyPlotWindow(populated_db)
    qtbot.addWidget(window)
    window.resize(1200, 700)
    window.show()
    requests = []

    def allsky(survey):
        requests.append(("CAR", survey))
        return _halves_allsky()

    def cutout(ra, dec, fov, survey):
        requests.append(("TAN", ra, dec, fov))
        return SkyImage("TAN", np.full((64, 64, 3), 128, dtype=np.uint8), ra, dec, fov)

    window._fetch_allsky, window._fetch_cutout = allsky, cutout
    window.requests = requests
    return window


def test_survey_drawn_under_full_view(sky, qtbot):
    assert sky.survey_check.isChecked()  # on by default
    sky._update_survey()
    qtbot.waitUntil(lambda: sky._survey_artist is not None, timeout=3000)
    assert sky.requests == [("CAR", sky_survey.DEFAULT_SURVEY)]
    assert sky._survey_artist.get_zorder() < 1  # below constellations and footprints
    assert "CDS" in sky.survey_label.text()


def test_zoomed_view_fetches_cutout(sky, qtbot):
    sky._update_survey()
    qtbot.waitUntil(lambda: sky._survey_artist is not None, timeout=3000)
    sky.zoom_to_field("m33")
    sky._update_survey()
    qtbot.waitUntil(lambda: any(k[0] == "TAN" for k in sky._survey_images), timeout=3000)
    (key,) = [k for k in sky._survey_images if k[0] == "TAN"]
    assert key[-1] <= 8  # a small field, not the whole sky
    xlim = sky._sky_ax.get_xlim()
    assert tuple(sky._survey_artist.get_extent()[:2]) == pytest.approx(xlim)


def test_survey_toggle_and_setting(sky, qtbot):
    sky._update_survey()
    qtbot.waitUntil(lambda: sky._survey_artist is not None, timeout=3000)
    sky.survey_check.setChecked(False)
    assert sky._survey_artist is None and sky.survey_label.text() == ""
    assert QSettings().value("skyplot/survey_enabled", type=bool) is False
    sky.survey_combo.setCurrentText("Mellinger (Milky Way)")
    sky.survey_check.setChecked(True)
    qtbot.waitUntil(lambda: ("CAR", "Mellinger (Milky Way)") in sky.requests, timeout=3000)


def test_survey_offline_is_harmless(qtbot, populated_db, tmp_path, qapp):
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "settings"))
    window = SkyPlotWindow(populated_db)  # real fetchers; the network is off in tests
    qtbot.addWidget(window)
    window._update_survey()
    qtbot.waitUntil(lambda: "unavailable" in window.survey_label.text(), timeout=5000)
    assert window._survey_artist is None
    window.close()  # also stops the download pool
    window._update_survey()  # reopening/using again starts a new one
