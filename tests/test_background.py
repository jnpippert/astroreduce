"""Background step: source mask on the common grid, block medians, the
polynomial fit, models.yaml, the subtraction, the window and pipeline.sh."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from astroreduce import background as bg
from astroreduce.pipeline import command, shell_settings
from test_wcs import fake_swarp, frames, swarp_calls  # noqa: F401 (fixtures)

NY, NX = 300, 200  # tall, like the QHY600 frames once rotated


def grid_header(crpix1=100.5, crpix2=150.5, shape=(NY, NX)) -> fits.Header:
    header = fits.Header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, shape[1], shape[0]
    header["CTYPE1"], header["CTYPE2"] = "RA---TAN", "DEC--TAN"
    header["CRVAL1"], header["CRVAL2"] = 322.49, 12.16
    header["CRPIX1"], header["CRPIX2"] = crpix1, crpix2
    header["CD1_1"], header["CD2_2"] = -7.37e-5, 7.37e-5
    header["DATE-OBS"] = "2026-12-02T20:00:00"
    return header


def plane(level=100.0, gx=4.0, gy=-2.0, shape=(NY, NX)) -> np.ndarray:
    """level at the centre, +gx / +gy from the centre to the right / top edge."""
    ny, nx = shape
    y, x = np.indices(shape, dtype=float)
    return (level + gx * (x - (nx - 1) / 2) / ((nx - 1) / 2) + gy * (y - (ny - 1) / 2) / ((ny - 1) / 2)).astype(
        np.float32)


def write_resampled(path: Path, data: np.ndarray, header=None, weight=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(path, data.astype(np.float32), header or grid_header(shape=data.shape), overwrite=True)
    if weight is not None:
        fits.writeto(path.with_name(path.name.replace(".resamp.fits", ".resamp.weight.fits")),
                     weight.astype(np.float32), overwrite=True)
    return path


# ------------------------------------------------------------------ model


def test_terms_and_model_coordinates():
    assert bg.terms(0) == [(0, 0)] and bg.terms(1) == [(0, 0), (1, 0), (0, 1)]
    assert bg.terms(2)[3:] == [(2, 0), (1, 1), (0, 2)]
    model = bg.BackgroundModel(1, [100.0, 4.0, -2.0], *bg._frame_geometry((NY, NX)), rms=0.5, nblocks=7)
    full = bg.evaluate(model, (NY, NX))
    np.testing.assert_allclose(full, plane(), atol=1e-4)
    assert full[:, -1].mean() == pytest.approx(104.0, abs=1e-3)  # right edge: level + gx
    binned = bg.evaluate(model, (NY, NX), step=10)
    assert binned.shape == (30, 20)
    assert binned[0, 0] == pytest.approx(full[4:6, 4:6].mean(), abs=1e-3)  # bin centre (4.5, 4.5)
    assert "Linear gradient: level 100.000, gradient x +4.000, y -2.000" in model.describe()
    assert bg.BackgroundModel.from_dict(model.to_dict()) == model


@pytest.mark.parametrize("order", [0, 1])
def test_fit_recovers_the_background_despite_sources(order):
    rng = np.random.default_rng(1)
    truth = plane(gx=4.0 * order, gy=-2.0 * order)
    data = truth + rng.normal(0, 2, truth.shape).astype(np.float32)
    data[100:140, 60:120] += 500  # a bright source, not masked: clipped away
    keep = np.ones(data.shape, dtype=bool)
    keep[:, :12] = False  # uncovered edge
    blocks = bg.block_medians(data, keep, block=20)
    assert len(blocks.values) == 15 * 10 - 15  # the first column of blocks is mostly uncovered
    assert len(bg.block_medians(data, keep | (np.indices(keep.shape)[1] >= 5), block=20).values) == 150
    model = bg.fit(blocks, order)
    assert model.order == order and model.level == pytest.approx(100.0, abs=0.3)
    if order:
        assert model.coefficients[1] == pytest.approx(4.0, abs=0.4)
        assert model.coefficients[2] == pytest.approx(-2.0, abs=0.4)
    assert model.nblocks < len(blocks.values)  # the source's blocks clipped
    assert not blocks.used[(blocks.y > 100) & (blocks.y < 140) & (blocks.x > 60) & (blocks.x < 120)].any()


def test_fit_needs_background_blocks():
    keep = np.zeros((NY, NX), dtype=bool)
    keep[:20, :20] = True
    blocks = bg.block_medians(plane(), keep, block=20)
    assert len(blocks.values) == 1
    assert bg.fit(blocks, 0).level == pytest.approx(plane()[:20, :20].mean(), abs=0.5)
    with pytest.raises(ValueError, match="too few"):
        bg.fit(blocks, 1)


def test_binned_masks_mostly_masked_bins():
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    keep = np.ones((4, 4), dtype=bool)
    keep[0, :] = False
    keep[1, 0] = False
    out = bg.binned(data, keep, 2)
    assert np.isnan(out[0, 0]) and out[0, 1] == pytest.approx(6.5)  # 1 of 4 kept / 2 of 4 kept
    assert out[1, 0] == pytest.approx(data[2:4, 0:2].mean())


# ------------------------------------------------------------ source mask


def test_source_mask_moves_onto_other_frames_of_the_grid():
    mask = np.ones((NY, NX), dtype=np.uint8)
    mask[10:20, 30:40] = 0  # a source
    mask_header = grid_header(crpix1=100.5, crpix2=150.5)
    # another frame of the grid, shifted: its pixel (x, y) is the mask's (x - 5, y + 3)
    other = grid_header(crpix1=105.5, crpix2=147.5, shape=(NY + 4, NX + 2))
    keep = bg.source_mask_for(mask, mask_header, other)
    assert keep.shape == (NY + 4, NX + 2)
    assert not keep[7:17, 35:45].all() and (~keep).sum() == 100
    assert keep[:, :5].all()  # outside the masked frame: background
    assert bg.source_mask_for(mask, mask_header, mask_header).sum() == mask.sum()
    with pytest.raises(ValueError, match="not on the frame's grid"):
        other_grid = grid_header()
        other_grid["CRVAL1"] = 10.0
        bg.source_mask_for(mask, mask_header, other_grid)


def test_background_pixels_use_weight_and_source_mask(tmp_path):
    weight = np.ones((NY, NX))
    weight[:, :10] = 0
    frame = write_resampled(tmp_path / "a.resamp.fits", plane(), weight=weight)
    mask = np.ones((NY, NX), dtype=np.uint8)
    mask[50:60, 50:60] = 0
    fits.writeto(tmp_path / "source_mask.fits", mask, grid_header())
    data, keep, _ = bg.background_pixels(frame, tmp_path / "source_mask.fits")
    assert data.dtype == np.float32 and (~keep).sum() == NY * 10 + 100


# --------------------------------------------------------------- subtract


def test_subtract_in_place_once(tmp_path):
    weight = np.ones((NY, NX))
    weight[:, -10:] = 0
    first = write_resampled(tmp_path / "a.resamp.fits", plane(), weight=weight)
    second = write_resampled(tmp_path / "b.resamp.fits", plane(level=50))
    model = bg.BackgroundModel(1, [100.0, 4.0, -2.0], *bg._frame_geometry((NY, NX)), rms=0.5, nblocks=10)
    path = tmp_path / "background" / "models.yaml"
    bg.save_models(path, {first.name: model}, tmp_path / "mask.fits")
    assert bg.load_models(path) == {first.name: model} and bg.load_models(tmp_path / "none.yaml") == {}
    assert yaml.safe_load(path.read_text())["source_mask"] == str(tmp_path / "mask.fits")

    assert bg.subtract([first, second], bg.load_models(path)) == 1
    data, header = fits.getdata(first, header=True)
    np.testing.assert_allclose(data[:, :-10], 0, atol=1e-3)
    np.testing.assert_allclose(data[:, -10:], plane()[:, -10:])  # weight 0: untouched
    assert header[bg.SUBTRACTED_KEY] is True and header["BKGORDER"] == 1 and header["BKGC0"] == 100.0
    assert "background subtracted" in str(header["HISTORY"])
    np.testing.assert_allclose(fits.getdata(second), plane(level=50))  # no model: untouched
    assert bg.subtract([first], bg.load_models(path)) == 0  # never twice
    np.testing.assert_allclose(fits.getdata(first)[:, :-10], 0, atol=1e-3)


# ----------------------------------------------------------- command line


def test_cli_mask_fit_and_subtract(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    resampled = tmp_path / "resampled"
    frames = [write_resampled(resampled / f"m15_00{i}.resamp.fits", plane(level=100 + i)) for i in (1, 2)]
    # nothing exported in maskfits: no source mask, a warning
    run = lambda *args: subprocess.run([sys.executable, "-m", "astroreduce.background", *map(str, args)],  # noqa: E731
                                       capture_output=True, text=True, cwd=tmp_path)
    result = run("mask", "--out", "background/source_mask.fits", frames[0])
    assert result.returncode == 0 and "no source mask exported" in result.stdout
    # a maskfits quick export of the first frame (into its working directory)
    header = grid_header()
    header["OBJECT"] = "MASK"
    fits.writeto(tmp_path / "mask_m15_001.resamp.fits", np.ones((NY, NX), dtype=np.uint8), header)
    result = run("mask", "--out", "background/source_mask.fits", frames[0])
    assert result.returncode == 0 and (tmp_path / "background" / "source_mask.fits").exists()
    assert not (tmp_path / "mask_m15_001.resamp.fits").exists()

    result = run("fit", "--auto", "--order", "1", "--models", "background/models.yaml", "--mask",
                 "background/source_mask.fits", *frames, *[f.with_name(f.name.replace(".fits", ".weight.fits"))
                                                           for f in frames])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "background models: 2 of 2 frames" in result.stdout
    models = bg.load_models(tmp_path / "background" / "models.yaml")
    assert sorted(models) == [f.name for f in frames]
    assert models[frames[1].name].level == pytest.approx(102.0, abs=1e-3)
    result = run("subtract", "--models", "background/models.yaml", *frames)
    assert result.returncode == 0 and "subtracted from 2 of 2 frames" in result.stdout
    np.testing.assert_allclose(fits.getdata(frames[1]), 0, atol=1e-3)
    assert run("fit", "--auto", "--models", "x.yaml", tmp_path / "other.fits").returncode == 1  # no frames


# ----------------------------------------------------------------- window


def test_window_steps_through_the_frames(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow

    # a real 'Stop here?' dialog would wait for a click (also when qtbot closes the window)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frames = [write_resampled(tmp_path / f"f{i}.resamp.fits", plane(level=100 + i)) for i in range(3)]
    models_path = tmp_path / "background" / "models.yaml"
    earlier = {frames[1].name: bg.BackgroundModel(1, [0.0, 0.0, 0.0], (0, 0), (1, 1))}
    window = BackgroundWindow(frames, None, models_path, earlier)
    qtbot.addWidget(window)
    assert window.counter.text() == "Frame 1 / 3" and not window.back_btn.isEnabled()
    assert window.order_combo.currentData() == 0 and window.model_label.text().startswith("Level 100.")
    assert "Gradient" not in window.model_label.text()
    assert "turned 90°" in window.axes[0].get_title()  # tall frames are shown wide
    assert window._images[0].get_array().shape == (NX, NY)  # 300 rows x 200 columns, shown turned
    window.order_combo.setCurrentIndex(1)
    assert "Gradient x +4.000, y -2.000" in window.model_label.text()
    # Show Mask off: sources visible, the same cuts
    clim = window._images[0].get_clim()
    window.mask_btn.setChecked(False)
    assert window.axes[0].get_title().startswith("Light - ") and window._images[0].get_clim() == clim
    window.mask_btn.setChecked(True)
    assert window.axes[0].get_title().startswith("Light (sources masked)")
    window.accept()
    assert window.index == 1 and bg.load_models(models_path)[frames[0].name].order == 1  # saved at once
    assert window.order_combo.currentData() == 1  # the earlier run's order for this frame
    window.order_combo.setCurrentIndex(0)
    window.back()
    assert window.index == 0 and window.order_combo.currentData() == 1  # what was accepted
    window.accept()
    window.accept()
    assert window.accept_btn.text() == "Accept and finish"

    # closing before the last frame asks; No keeps the window open
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
    window.show()
    window.close()
    assert window.isVisible()
    window.accept()  # the last frame
    assert window.finished and not window.isVisible()
    assert sorted(bg.load_models(models_path)) == [f.name for f in frames]
    assert bg.load_models(models_path)[frames[1].name].order == 1  # the earlier run's order, kept


# --------------------------------------------------------------- pipeline


@pytest.fixture
def fake_maskfits(tmp_path):
    """Fake maskfits: 'quick exports' a mask of the frame it is opened on
    (into its working directory), masking a 2 x 2 source."""
    tool = tmp_path / "maskbin" / "maskfits"
    tool.parent.mkdir()
    tool.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$PWD :: $@" >> {tmp_path}/maskfits_calls.log
        {sys.executable} - "$1" <<'EOF'
        import sys
        import numpy as np
        from astropy.io import fits
        data, header = fits.getdata(sys.argv[1], header=True)
        header["OBJECT"] = "MASK"
        mask = np.ones(data.shape, dtype=np.uint8)
        mask[:2, :2] = 0
        fits.writeto("mask_" + sys.argv[1], mask, header)
        EOF
        """))
    tool.chmod(0o755)
    return tool


def test_pipeline_runs_the_background_step(frames, tmp_path, fake_swarp, fake_maskfits):  # noqa: F811
    work = frames[0].parent.parent
    config = {"nproc": 1, "delete_tmp": False, "resampling": True, "background": True, "coadd": True,
              "mask": {"enabled": False, "maskfits": str(fake_maskfits)}}
    assert "BACKGROUND=1" in shell_settings(config)
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    env = {**os.environ, "PATH": f"{fake_swarp[0]}:{os.environ['PATH']}", bg.AUTO_ENV: "1"}
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert out.index("Resampling ###") < out.index("Background ###") < out.index("Coadd ###")
    (call,) = (tmp_path / "maskfits_calls.log").read_text().splitlines()
    cwd, args = call.split(" :: ")
    assert Path(cwd).resolve() == (work / "resampled").resolve() and args == f"{frames[0].stem}.resamp.fits"
    assert (work / "background" / "source_mask.fits").exists()
    assert "background models: 2 of 2 frames" in out and "subtracted from 2 of 2 frames" in out
    models = yaml.safe_load((work / "background" / "models.yaml").read_text())
    assert models["source_mask"] == "background/source_mask.fits" and len(models["frames"]) == 2
    for frame in frames:
        resampled = work / "resampled" / f"{frame.stem}.resamp.fits"
        assert fits.getheader(resampled)[bg.SUBTRACTED_KEY] is True
        np.testing.assert_allclose(fits.getdata(resampled), 0, atol=1e-3)  # flat 1000: all background
    assert len(swarp_calls(fake_swarp)) == 3 and (work / "coadd" / f"{work.name}.fits").exists()

    # without maskfits the step stops the run
    config["mask"]["maskfits"] = str(tmp_path / "nowhere" / "maskfits")
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode != 0 and "maskfits not found" in result.stdout
