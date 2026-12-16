"""Colour composites (astroreduce.composite) and File ▸ Color Composite."""

import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from PIL import Image
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent

from astroreduce import composite
from conftest import NX, NY, PIXSCALE, make_header
from test_masking import window  # noqa: F401 (fixture)
from test_wcs import fake_swarp  # noqa: F401 (fixture)

SCALE = PIXSCALE / 3600


def sky_image(path: Path, level: float, sigma: float, filt: str, seed: int, star: float = 0.0,
              weight: np.ndarray | None = None, **header_kwargs) -> Path:
    """Sky of `level` and noise `sigma`, a star of peak `star` in the middle; its weight map next to it."""
    rng = np.random.default_rng(seed)
    data = rng.normal(level, sigma, (NY, NX)).astype(np.float32)
    yy, xx = np.mgrid[:NY, :NX]
    data += np.float32(star) * np.exp(-((xx - NX // 2) ** 2 + (yy - NY // 2) ** 2) / 8).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, data, make_header(filt=filt, **header_kwargs), overwrite=True)
    fits.writeto(path.with_name(f"{path.stem}.weight.fits"),
                 np.ones((NY, NX), np.float32) if weight is None else weight, overwrite=True)
    return path


def read_tiff16(path) -> tuple[np.ndarray, dict]:
    """A TIFF as write_tiff16 writes it (16-bit RGB, deflate, predictor 2): exact levels and tags."""
    raw = Path(path).read_bytes()
    assert raw[:4] == b"II*\0"
    (ifd,) = struct.unpack_from("<I", raw, 4)
    (count,) = struct.unpack_from("<H", raw, ifd)
    tags = {}
    for i in range(count):
        tag, kind, n, value = struct.unpack_from("<HHI4s", raw, ifd + 2 + 12 * i)
        size = {2: 1, 3: 2, 4: 4}[kind] * n
        data = value[:size] if size <= 4 else raw[struct.unpack("<I", value)[0]:][:size]
        fmt = {2: f"{n}s", 3: f"<{n}H", 4: f"<{n}I"}[kind]
        tags[tag] = struct.unpack(fmt, data)
    width, height = tags[256][0], tags[257][0]
    rows = b"".join(zlib.decompress(raw[o: o + c]) for o, c in zip(tags[273], tags[279]))
    diff = np.frombuffer(rows, "<u2").reshape(height, width, 3)
    return np.cumsum(diff, axis=1, dtype=np.uint16), tags


# ------------------------------------------------------------------ grid

def test_same_grid():
    reference = make_header()
    assert composite.same_grid(make_header(), reference) and composite.grid_offset(make_header(), reference) < 1e-6
    shifted = make_header(ra=23.46 + 0.3 * SCALE / np.cos(np.radians(30.66)))  # 0.3 px
    assert composite.grid_offset(shifted, reference) == pytest.approx(0.3, abs=0.01)
    assert not composite.same_grid(shifted, reference)  # Load + Align: onto the grid
    assert composite.same_grid(shifted, reference, tolerance=0.5)
    tiny = make_header(ra=23.46 + 0.02 * SCALE / np.cos(np.radians(30.66)))  # 0.02 px: left alone
    assert composite.same_grid(tiny, reference)
    other_scale = make_header()  # same grid, another run: the pixel scale differs by a hair
    other_scale["CD2_2"] *= 1.02  # 2 % of the 19.5 px from the middle to the edge: 0.39 px
    assert composite.grid_offset(other_scale, reference) == pytest.approx(0.39, abs=0.01)
    bigger = make_header()
    bigger["NAXIS1"] += 2
    assert not composite.same_grid(bigger, reference) and composite.grid_offset(bigger, reference) is None
    assert not composite.same_grid(make_header(wcs=False), reference)


# ------------------------------------------------------------- statistics

def test_sky_noise_and_hole_filling():
    rng = np.random.default_rng(1)
    data = rng.normal(5.0, 2.0, (300, 300)).astype(np.float32)
    data[100:110, 100:110] += 5000  # a bright star: clipped
    valid = np.ones(data.shape, bool)
    valid[:, :20] = False  # no coverage
    data[:, :20] = -1000
    sky, sigma = composite.sky_noise(data, valid)
    assert sky == pytest.approx(5.0, abs=0.05) and sigma == pytest.approx(2.0, rel=0.03)
    with pytest.raises(composite.CompositeError):
        composite.sky_noise(data, np.zeros(data.shape, bool))

    flat = np.full((40, 40), 7.0, np.float32)
    valid = np.ones(flat.shape, bool)
    flat[20, 20], valid[20, 20] = 0.0, False  # a hot pixel of weight 0: filled from its neighbours
    valid[:, :10] = False  # no coverage: stays without data (but the column next to it is filled)
    filled = composite.fill_holes(flat, valid)
    assert filled[20, 20] and flat[20, 20] == pytest.approx(7.0)
    assert not filled[:, :9].any() and filled[:, 10:].all()


def test_factors_balance_the_noise():
    settings = composite.Settings(balance="noise")
    scale = composite.factors([1.0, 2.0, 4.0], settings)
    noise = np.array([1.0, 2.0, 4.0]) * scale
    assert noise == pytest.approx([noise[0]] * 3)  # the sky noise is grey
    assert np.sqrt(np.sum(noise ** 2)) / 3 == pytest.approx(1.0)  # in sigma of I
    weighted = composite.factors([1.0, 2.0, 4.0], composite.Settings(balance="noise", weights=(2.0, 1.0, 1.0)))
    assert weighted[0] / weighted[1] == pytest.approx(2 * scale[0] / scale[1])
    plain = composite.factors([1.0, 2.0, 4.0], composite.Settings(balance="none"))
    assert plain[0] == plain[1] == plain[2]
    with pytest.raises(composite.CompositeError):
        composite.factors([1, 1, 1], composite.Settings(balance="grey"))


# ---------------------------------------------------------------- stretch

def test_lupton_keeps_the_colours():
    red = np.array([[1.0, 10.0, 100.0, 1e5, np.nan, -5.0]], np.float32)
    green, blue = 0.5 * red, 0.25 * red
    rgb = composite.lupton(red, green, blue, black=0.0, stretch=30.0, q=8.0)
    assert rgb.shape == (1, 6, 3) and rgb.dtype == np.float32
    for column in range(4):  # at any brightness the same colour (2 : 1 : 0.5), even above white
        r, g, b = rgb[0, column]
        assert g / r == pytest.approx(0.5, rel=1e-5) and b / r == pytest.approx(0.25, rel=1e-5)
    assert np.all(np.diff(rgb[0, :4, 0]) > 0)  # brighter is brighter
    assert rgb[0, 3, 0] == pytest.approx(1.0)  # a bright star: scaled down to white's level, not clipped per channel
    assert (rgb[0, 4] == 0).all() and (rgb[0, 5] == 0).all()  # no data, below the black point: black
    # faint: about linear, I / stretch
    faint = composite.lupton(*(np.full((1, 1), 0.3, np.float32),) * 3, black=0.0, stretch=30.0, q=8.0)
    assert faint[0, 0, 0] == pytest.approx(0.3 / 30, rel=0.01)
    lifted = composite.lupton(*(np.zeros((1, 1), np.float32),) * 3, black=-1.0, stretch=30.0, q=8.0)
    assert lifted[0, 0, 0] == pytest.approx(np.arcsinh(8 / 30) / 8)  # the sky, 1 sigma above the black point


# ------------------------------------------------------------------ files

def test_png_and_tiff16(tmp_path):
    rgb = np.random.default_rng(3).random((150, 70, 3)).astype(np.float32)
    rgb[0, 0] = (0.0, 0.5, 1.0)
    tif = composite.write_tiff16(rgb, tmp_path / "x.tif", "settings here", rows_per_strip=64)
    levels, tags = read_tiff16(tif)
    np.testing.assert_array_equal(levels, composite.to_levels(rgb, 65535))
    assert tags[258] == (16, 16, 16) and tags[259] == (8,) and tags[262] == (2,) and tags[317] == (2,)
    assert len(tags[273]) == 3 and tags[270][0] == b"settings here\0"
    single = composite.write_tiff16(rgb[:10], tmp_path / "one.tif", rows_per_strip=64)  # one strip
    np.testing.assert_array_equal(read_tiff16(single)[0], composite.to_levels(rgb[:10], 65535))
    with Image.open(tif) as image:  # Pillow (as others) can read it
        assert image.size == (70, 150)
        assert np.abs(np.asarray(image.convert("RGB")).astype(int) - composite.to_levels(rgb, 255)).max() <= 1
    png = composite.write_png(composite.to_levels(rgb, 65535), tmp_path / "x.png", "settings here")
    with Image.open(png) as image:
        assert image.info["Description"] == "settings here"
        np.testing.assert_array_equal(np.asarray(image), composite.to_levels(rgb, 255))


# ------------------------------------------------------------------- load

def test_load_and_make(tmp_path):
    hole = np.ones((NY, NX), np.float32)
    hole[NY // 2 + 6, NX // 2 + 6] = 0  # a masked pixel of the green coadd
    paths = [sky_image(tmp_path / "r.fits", 10.0, 1.0, "S", 1, star=900),
             sky_image(tmp_path / "g.fits", 20.0, 2.0, "H", 2, star=600, weight=hole),
             sky_image(tmp_path / "b.fits", 30.0, 4.0, "O", 3, star=300)]
    channels = composite.load(paths, log=lambda text: pytest.fail(f"no SWarp needed: {text}"))
    assert channels.names == ["S", "H", "O"] and channels.regridded == [] and channels.shape == (NY, NX)
    assert channels.offsets == pytest.approx([0, 0, 0], abs=1e-6)
    assert composite.grid_note(channels) == "taken pixel for pixel: at most 0.00 px apart (WCS)"
    assert channels.sky == pytest.approx([10, 20, 30], abs=0.4)
    assert channels.sigma == pytest.approx([1, 2, 4], rel=0.15)
    assert channels.valid.all()  # the hole is filled
    assert abs(float(np.median(channels.data[1]))) < 0.2  # sky subtracted

    settings = composite.Settings(stretch=20)
    png, tif = composite.make(channels, tmp_path / "m97_SHO", settings)
    assert png.name == "m97_SHO.png" and tif.name == "m97_SHO.tif"
    levels, tags = read_tiff16(tif)
    assert levels.shape == (NY, NX, 3) and b"red: S (r.fits)" in tags[270][0] and b"Q 8" in tags[270][0]
    # the star (the middle; rows flipped) is red-ish: per sigma, red is the strongest
    r, g, b = levels[NY - 1 - NY // 2, NX // 2].astype(float)
    assert r > g > b
    # the preview: the same stretch on the binned channels
    blocks, step = composite.binned(channels, size=40)
    assert step == 2 and blocks[0].shape == (NY // 2, NX // 2)
    small = composite.preview(blocks, channels.sigma, settings)
    assert small.shape == (NY // 2, NX // 2, 3) and small.max() <= 1
    # zooming in: a part of the full image, as saved (rows from the top, north up)
    full = composite.cutout(channels, settings, 0, 0, NX, NY)
    assert np.array_equal(composite.to_levels(full, 65535), levels)
    part = composite.cutout(channels, settings, 10, 4, 30, 20)
    assert part.shape == (16, 20, 3) and np.array_equal(part, full[4:20, 10:30])
    # binned 2 x 2: the preview's blocks
    assert composite.cutout(channels, settings, 0, 0, NX, NY, 2) == pytest.approx(small, abs=1e-5)
    assert composite.cutout(channels, settings, 0, 0, 3, 3, 2).shape == (1, 1, 3)  # partial blocks dropped
    assert composite.cutout(channels, settings, -5, -5, NX + 5, NY + 5).shape == (NY, NX, 3)  # clipped
    assert composite.cutout(channels, settings, 5, 5, 5, 9).shape == (0, 0, 3)


def test_load_regrids_with_swarp(tmp_path, fake_swarp):  # noqa: F811
    bindir, calls = fake_swarp
    off = 23.46 + 2.0 * SCALE / np.cos(np.radians(30.66))  # 2 px off: put onto the grid
    paths = [sky_image(tmp_path / "r.fits", 10.0, 1.0, "S", 1),
             sky_image(tmp_path / "g.fits", 20.0, 2.0, "H", 2, ra=off),
             sky_image(tmp_path / "b.fits", 30.0, 4.0, "O", 3)]
    # Load: pixel for pixel, no SWarp; the offset is reported
    as_they_are = composite.load(paths, swarp=str(bindir / "swarp"), log=pytest.fail)
    assert as_they_are.regridded == [] and as_they_are.offsets[1] == pytest.approx(2.0, abs=0.01)
    assert not calls.exists()
    # Load + Align: onto the red image's grid with SWarp
    logged = []
    channels = composite.load(paths, align=True, workdir=tmp_path, swarp=str(bindir / "swarp"), log=logged.append)
    assert channels.regridded == ["g.fits"] and logged == ["g.fits: onto the grid of r.fits (SWarp) ..."]
    assert composite.grid_note(channels) == "put onto the grid of r.fits with SWarp: g.fits"
    (call,) = calls.read_text().splitlines()
    assert "-WEIGHT_IMAGE" in call and "-SUBTRACT_BACK N" in call and "-RESAMPLE Y" in call
    head = (tmp_path / "swarp_heads.log").read_text()  # the red image's grid as the output header
    assert f"NAXIS1  = {NX:>20}" in head and "CRVAL1  =" in head
    assert not [f for f in tmp_path.iterdir() if f.name.startswith("composite_")]  # its work dir is gone
    with pytest.raises(composite.CompositeError, match="SWarp not found"):
        composite.load(paths, align=True, swarp=str(tmp_path / "no-swarp"))
    # another size: only Load + Align
    bigger = tmp_path / "big.fits"
    fits.writeto(bigger, np.zeros((NY + 2, NX), np.float32), make_header(filt="O"))
    with pytest.raises(composite.CompositeError, match="not on one grid - use Load \\+ Align"):
        composite.load([paths[0], paths[1], bigger])


def test_command_line(tmp_path, capsys):
    paths = [sky_image(tmp_path / f"{c}.fits", 10.0, 1.0, c, i) for i, c in enumerate("rgb")]
    assert composite.main([*map(str, paths), "-o", str(tmp_path / "rgb"), "--stretch", "40", "-q", "5"]) == 0
    out = capsys.readouterr().out
    assert "taken pixel for pixel: at most 0.00 px apart (WCS)" in out
    assert "red   r: sky" in out and (tmp_path / "rgb.png").exists() and (tmp_path / "rgb.tif").exists()
    assert b"stretch 40 sigma, Q 5" in read_tiff16(tmp_path / "rgb.tif")[1][270][0]
    assert composite.main([str(paths[0]), str(paths[1]), str(tmp_path / "missing.fits"), "-o",
                           str(tmp_path / "x")]) == 1  # a missing file: an error, not a composite
    assert "ERROR" in capsys.readouterr().err and not (tmp_path / "x.png").exists()


# ------------------------------------------------------------------ dialog

def test_composite_dialog(window, qtbot, tmp_path):  # noqa: F811
    from astroreduce.widgets.composite_dialog import CompositeDialog

    window._on_color_composite()  # File ▸ Color Composite
    dialog = window._composite_dialog
    assert isinstance(dialog, CompositeDialog) and dialog.isVisible()
    window._on_color_composite()
    assert window._composite_dialog is dialog  # one dialog
    dialog.load()
    assert dialog.status_label.text().startswith("No image for red") and not dialog.save_btn.isEnabled()

    paths = [sky_image(tmp_path / "S.fits", 10.0, 1.0, "S", 1, star=900),
             sky_image(tmp_path / "H.fits", 20.0, 2.0, "H", 2, star=600),
             sky_image(tmp_path / "O.fits", 30.0, 4.0, "O", 3, star=300)]
    for edit, path in zip(dialog.path_edits, paths):
        edit.setText(str(path))
    dialog.load_btn.click()
    qtbot.waitUntil(lambda: dialog.channels is not None and not dialog.busy(), timeout=20000)
    assert [label.text() for label in dialog.filter_labels] == ["S", "H", "O"]
    assert "sky" in dialog.status_label.text() and dialog.save_btn.isEnabled()
    assert "taken pixel for pixel" in dialog.status_label.text()
    first = dialog._image.copy()
    view = dialog.view
    assert view.mult == 1.0 and view.detail is None and dialog.zoom_label.text().endswith("%")
    dialog.stretch_spin.setValue(5.0)  # the preview follows
    assert dialog._image != first
    # zoomed in: the visible part again from the full image, down to single pixels
    top = max(8.0, 4 * view.fit)  # 8 screen pixels per image pixel; small images: 4 x fit
    view.zoom_at(view.width() / 2, view.height() / 2, 1000)
    assert view.zoom == pytest.approx(top) and view.needs_detail()
    view.render_detail()
    image, where, factor = view.detail
    assert factor == 1 and (image.width(), image.height()) == (where.width(), where.height())
    assert where.width() < dialog.channels.shape[1]
    stretched = view.detail[0]
    dialog.q_spin.setValue(4.0)  # new colours: rendered again at once, the view stays
    assert view.detail is not None and view.detail[0] != stretched and view.zoom == pytest.approx(top)
    view.mouseDoubleClickEvent(QMouseEvent(QEvent.MouseButtonDblClick, QPointF(5, 5), QPointF(5, 5),
                                           Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert view.mult == 1.0 and view.zoom == pytest.approx(view.fit)  # fitted again
    assert dialog.settings().stretch == 5.0 and QSettings().value("composite/stretch", type=float) == 5.0
    assert dialog.default_name() == tmp_path / "S_SHO.png"
    # the Save button: its file dialog (patched) gives the name
    from unittest import mock

    from PySide6.QtWidgets import QFileDialog

    with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(tmp_path / "S_SHO.png"), "PNG (*.png)")):
        dialog.save_btn.click()
    qtbot.waitUntil(lambda: dialog.saved is not None and not dialog.busy(), timeout=20000)
    assert (tmp_path / "S_SHO.png").exists() and (tmp_path / "S_SHO.tif").exists()
    assert "Saved" in dialog.status_label.text()
    dialog.align_btn.click()  # Load + Align: these are on one grid already, SWarp is not needed
    qtbot.waitUntil(lambda: not dialog.busy() and dialog.channels is not None, timeout=20000)
    assert dialog.channels.regridded == [] and "taken pixel for pixel" in dialog.status_label.text()
    again = CompositeDialog()  # the files and settings are remembered
    qtbot.addWidget(again)
    assert again.paths() == paths and again.stretch_spin.value() == 5.0
