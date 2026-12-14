"""Background step: source mask on the common grid, block medians, the
polynomial fit, the relative mode (median reference, frames fitted against
it), models.yaml, the subtraction, the window and pipeline.sh."""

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
from astroreduce.pipeline import PipelineError, command, shell_settings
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
    # 4 / 99.5 px along x, -2 / 149.5 px along y
    assert model.slope() == pytest.approx((4 / 99.5, -2 / 149.5))
    assert "Linear gradient: level 100.000, gradient 42.368 per 1000 px towards 342 deg" in model.describe()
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


@pytest.mark.parametrize("angle", [0, 30, 135, 250])
def test_linear_gradient_in_any_direction(angle):
    """A linear gradient is c1 x + c2 y: it points wherever the background rises."""
    y, x = np.indices((NY, NX), dtype=float)
    per_px = 0.05
    data = (100 + per_px * (np.cos(np.radians(angle)) * x + np.sin(np.radians(angle)) * y)).astype(np.float32)
    model = bg.fit(bg.block_medians(data, np.ones(data.shape, bool), block=20), 1)
    strength, found = model.gradient()
    assert strength == pytest.approx(50.0, abs=0.01)
    assert (found - angle + 180) % 360 - 180 == pytest.approx(0, abs=0.01)
    np.testing.assert_allclose(bg.evaluate(model, data.shape), data, atol=1e-3)


@pytest.mark.parametrize("order", [2, 3, 5])
def test_higher_orders_follow_curved_backgrounds(order):
    rng = np.random.default_rng(order)
    u = (np.indices((NY, NX))[1] - (NX - 1) / 2) / ((NX - 1) / 2)
    v = (np.indices((NY, NX))[0] - (NY - 1) / 2) / ((NY - 1) / 2)
    truth = (100 + 3 * u - 2 * v + 6 * u * u - 4 * u * v + (2 * v**3 if order >= 3 else 0)).astype(np.float32)
    data = truth + rng.normal(0, 1, truth.shape).astype(np.float32)
    blocks = bg.block_medians(data, np.ones(data.shape, bool), block=20)
    model = bg.fit(blocks, order)
    assert len(model.coefficients) == len(bg.terms(order)) == (order + 1) * (order + 2) // 2
    np.testing.assert_allclose(bg.evaluate(model, data.shape), truth, atol=0.5)
    linear = bg.fit(blocks, 1)
    assert np.abs(bg.evaluate(linear, data.shape) - truth).max() > 3  # a plane cannot follow it
    assert f"{len(model.coefficients) - 3} higher terms" in model.describe()
    assert bg.BackgroundModel.from_dict(model.to_dict()) == model
    with pytest.raises(ValueError, match="too few"):
        bg.fit(bg.block_medians(data, np.ones(data.shape, bool), block=150), order)  # 2 blocks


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
    assert header["BKGGRAD"] == pytest.approx(42.368, abs=1e-3) and header["BKGANGLE"] == pytest.approx(341.6, abs=0.1)
    assert "background subtracted" in str(header["HISTORY"])
    np.testing.assert_allclose(fits.getdata(second), plane(level=50))  # no model: untouched
    assert bg.subtract([first], bg.load_models(path)) == 0  # never twice
    np.testing.assert_allclose(fits.getdata(first)[:, :-10], 0, atol=1e-3)


# ------------------------------------------------------------- relative

RS = (640, 448)  # relative mode: room for 64 px blocks around a big target


def galaxy(shape=RS) -> np.ndarray:
    """A target that fills most of the frame: 400 at the centre, ~3 in the corners."""
    ny, nx = shape
    y, x = np.indices(shape, dtype=float)
    r2 = ((x - (nx - 1) / 2) / (nx * 0.35)) ** 2 + ((y - (ny - 1) / 2) / (ny * 0.35)) ** 2
    return (400 * np.exp(-r2 * 1.1)).astype(np.float32)


# (scale = transparency, sky level, x gradient, y gradient) of three frames
SKIES = [(1.00, 100.0, 4.0, -2.0), (0.90, 130.0, -3.0, 1.0), (1.05, 90.0, 0.0, 5.0)]


def relative_frames(tmp_path, noise=1.0, skies=SKIES, folder="resampled") -> list:
    rng = np.random.default_rng(3)
    frames = []
    for i, (scale, level, gx, gy) in enumerate(skies):
        data = scale * galaxy() + plane(level, gx, gy, shape=RS) + rng.normal(0, noise, RS).astype(np.float32)
        weight = np.ones(RS)
        weight[:, : 10 * i] = 0  # not every frame covers all of the grid
        frames.append(write_resampled(tmp_path / folder / f"g{i}.resamp.fits", data, weight=weight))
    return frames


def corner_mask(tmp_path) -> Path:
    """The source mask drawn on the reference: the galaxy masked, the corners left."""
    keep = (galaxy() < 25).astype(np.uint8)
    path = tmp_path / "source_mask.fits"
    fits.writeto(path, keep, grid_header(shape=RS), overwrite=True)
    return path


def left_over(frame_sky, model, reference_background) -> np.ndarray:
    """(true sky - subtracted background) / scale: what the frame keeps of its sky, in reference units."""
    return (plane(*frame_sky[1:], shape=RS) - bg.evaluate(bg.combined(model, reference_background), RS)) / frame_sky[0]


def test_reference_is_the_median_over_covering_frames(tmp_path):
    frames = relative_frames(tmp_path, noise=0)
    reference = bg.build_reference(frames, tmp_path / "background" / "reference.fits", rows=50)
    data, header = fits.getdata(reference, header=True)
    expected = np.median([fits.getdata(f) for f in frames], axis=0)
    np.testing.assert_allclose(data[:, 20:], expected[:, 20:], atol=1e-3)
    # columns 0-9: only frame 0 covers them, 10-19: frames 0 and 1
    np.testing.assert_allclose(data[:, :10], fits.getdata(frames[0])[:, :10], atol=1e-3)
    np.testing.assert_allclose(data[:, 10:20], np.mean([fits.getdata(f)[:, 10:20] for f in frames[:2]], axis=0),
                               atol=1e-3)
    assert header["NCOMBINE"] == 3 and header["CRPIX1"] == grid_header()["CRPIX1"]
    cut = write_resampled(tmp_path / "small.resamp.fits", plane(shape=(RS[0] - 10, RS[1])))
    with pytest.raises(ValueError, match="run the resampling again"):
        bg.build_reference([frames[0], cut], tmp_path / "r.fits")


def test_reference_from_a_swarp_stack_is_nan_where_uncovered(tmp_path):
    """A SWarp median stack has 0 where no frame covers the grid, weight 0 in
    its weight map: no data, also through a link to another night's file."""
    data = galaxy() + 50
    data[:, :30] = 0
    weight = np.ones(RS, dtype=np.float32)
    weight[:, :30] = 0
    night = tmp_path / "night1"
    night.mkdir()
    fits.writeto(night / "reference.fits", data, grid_header(shape=RS))
    fits.writeto(night / "reference.weight.fits", weight, grid_header(shape=RS))
    (tmp_path / "external_reference.fits").symlink_to(night / "reference.fits")
    for path in (night / "reference.fits", tmp_path / "external_reference.fits"):
        ref, keep, _ = bg.load_reference(path)
        assert np.isnan(ref[:, :30]).all() and not keep[:, :30].any() and keep[:, 30:].all()
    (night / "reference.weight.fits").unlink()  # a reference without weight map: as it is
    assert np.isfinite(bg.load_reference(night / "reference.fits")[0]).all()


@pytest.mark.parametrize("order", [0, 1])
def test_relative_fit_cancels_a_target_that_fills_the_frame(tmp_path, order):
    frames = relative_frames(tmp_path)
    reference = bg.build_reference(frames, tmp_path / "reference.fits")
    ref, keep, _ = bg.load_reference(reference, corner_mask(tmp_path))
    reference_background = bg.fit(bg.block_medians(ref, keep), 1)
    assert 3 <= reference_background.nblocks < 30  # the corners only
    kept = []
    for frame, sky in zip(frames, SKIES):
        *_, blocks = bg.relative_blocks(frame, ref)
        model = bg.fit_relative(blocks, order)
        # the scale relative to the reference's (frame 0's scale 1.0 is the median)
        assert model.relative and model.ref_scale == pytest.approx(sky[0], abs=0.01)
        kept.append(left_over(sky, model, reference_background))
    if order == 1:  # the skies are planes: every frame keeps the same sky, the frames match
        for other in kept[1:]:
            np.testing.assert_allclose(other, kept[0], atol=0.5)
        # absolute: off by what the galaxy puts into the corners the mask leaves, at most
        assert np.abs(kept[0]).max() < 25
    else:  # a constant offset cannot follow the planes' differences
        assert np.abs(kept[1] - kept[0]).max() > 3


def test_relative_fit_of_a_flat_reference_keeps_scale_one():
    data = plane(120.0, 3.0, 0.0)
    blocks = bg.block_medians(data, np.ones(data.shape, bool), block=20, reference=np.full(data.shape, 100.0))
    model = bg.fit_relative(blocks, 1)
    assert model.ref_scale == 1.0 and model.level == pytest.approx(20.0, abs=1e-3)
    assert model.coefficients[1] == pytest.approx(3.0, abs=1e-3)
    one = bg.block_medians(data, np.ones(data.shape, bool), block=400, reference=galaxy(data.shape))
    assert len(one.values) == 1 and bg.fit_relative(one, 0).ref_scale == 1.0  # no block to spare for a scale
    with pytest.raises(ValueError, match="no reference"):
        bg.fit_relative(bg.block_medians(data, np.ones(data.shape, bool), block=20), 0)


def test_reference_must_be_on_the_frames_grid():
    bg.check_grid(grid_header(), grid_header())
    other = grid_header()
    other["CRVAL1"] += 0.01
    with pytest.raises(ValueError, match="not on the frames' grid .CRVAL1"):
        bg.check_grid(other, grid_header())
    with pytest.raises(ValueError, match="NAXIS1"):
        bg.check_grid(grid_header(shape=(NY, NX + 2)), grid_header())


def test_combined_and_models_yaml_of_the_relative_mode(tmp_path):
    geometry = bg._frame_geometry((NY, NX))
    model = bg.BackgroundModel(0, [-5.0], *geometry, rms=0.4, nblocks=9, ref_scale=0.9)
    reference_background = bg.BackgroundModel(1, [100.0, 2.0, -1.0], *geometry, rms=0.3, nblocks=5)
    total = bg.combined(model, reference_background)
    assert total.order == 1 and total.coefficients == pytest.approx([85.0, 1.8, -0.9]) and not total.relative
    assert bg.combined(model, None).coefficients == [-5.0]  # matched to the reference only
    assert "scale 0.9000 x reference + offset Constant: level -5.000" in model.describe()
    other = bg.BackgroundModel(0, [1.0], *bg._frame_geometry((NY + 2, NX)))
    with pytest.raises(ValueError, match="not the same size"):
        bg.combined(model, other)

    path = tmp_path / "models.yaml"
    (tmp_path / "night1").mkdir()
    (tmp_path / "night1" / "reference.fits").write_text("x")
    (tmp_path / "external_reference.fits").symlink_to(tmp_path / "night1" / "reference.fits")
    bg.save_models(path, {"a.resamp.fits": model}, tmp_path / "mask.fits", tmp_path / "external_reference.fits",
                   reference_background)
    data = yaml.safe_load(path.read_text())
    assert data["mode"] == "relative" and data["reference"] == str(tmp_path / "external_reference.fits")
    assert data["reference_file"] == str((tmp_path / "night1" / "reference.fits").resolve())
    assert bg.load_models(path) == {"a.resamp.fits": model}
    assert bg.load_reference_background(path) == reference_background
    bg.save_models(path, {"a.resamp.fits": model})
    assert yaml.safe_load(path.read_text())["mode"] == "frame" and bg.load_reference_background(path) is None

    frame = write_resampled(tmp_path / "a.resamp.fits", plane(level=85.0, gx=1.8, gy=-0.9))
    assert bg.subtract([frame], {frame.name: model}, reference_background) == 1
    data, header = fits.getdata(frame, header=True)
    np.testing.assert_allclose(data, 0, atol=1e-3)
    assert header["BKGMODE"] == "relative" and header["BKGSCALE"] == pytest.approx(0.9)
    assert header["BKGORDER"] == 1 and "relative fit: scale 0.9000" in str(header["HISTORY"])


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


def test_cli_relative_mode(tmp_path):
    frames = relative_frames(tmp_path)
    run = lambda *args: subprocess.run([sys.executable, "-m", "astroreduce.background", *map(str, args)],  # noqa: E731
                                       capture_output=True, text=True, cwd=tmp_path)
    result = run("reference", "--out", "background/reference.fits", *frames)
    assert result.returncode == 0 and "median of 3 frames" in result.stdout
    mask = corner_mask(tmp_path)
    result = run("fit", "--auto", "--order", "1", "--ref-order", "1", "--models", "background/models.yaml",
                 "--mask", mask, "--reference", "background/reference.fits", *frames)
    assert result.returncode == 0, result.stdout + result.stderr
    models = bg.load_models(tmp_path / "background" / "models.yaml")
    assert [m.ref_scale for m in models.values()] == pytest.approx([s[0] for s in SKIES], abs=0.02)
    reference_background = bg.load_reference_background(tmp_path / "background" / "models.yaml")
    assert reference_background.order == 1
    result = run("subtract", "--models", "background/models.yaml", *frames)
    assert result.returncode == 0 and "subtracted from 3 of 3 frames" in result.stdout
    cleaned = [fits.getdata(f)[:, 20:] / sky[0] for f, sky in zip(frames, SKIES)]
    for other in cleaned[1:]:  # matched: the same up to the noise
        assert abs(float(np.median(other - cleaned[0]))) < 0.5

    # another night against this night's reference: its frames match this night's
    night2 = relative_frames(tmp_path, skies=[(0.8, 300.0, 10.0, 0.0), (0.85, 280.0, 8.0, -3.0)], folder="night2")
    result = run("fit", "--auto", "--order", "1", "--ref-order", "1", "--models", "night2/models.yaml",
                 "--mask", mask, "--reference", "background/reference.fits", *night2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert run("subtract", "--models", "night2/models.yaml", *night2).returncode == 0
    for frame, scale in zip(night2, (0.8, 0.85)):
        assert abs(float(np.median(fits.getdata(frame)[:, 20:] / scale - cleaned[0]))) < 0.5

    # a reference of another grid, frames of different sizes: errors, not tracebacks
    shifted = tmp_path / "shifted.fits"
    header = fits.getheader(tmp_path / "background" / "reference.fits")
    header["CRPIX1"] += 3
    fits.writeto(shifted, fits.getdata(tmp_path / "background" / "reference.fits"), header)
    result = run("fit", "--auto", "--models", "m.yaml", "--reference", shifted, *frames)
    assert result.returncode == 1 and "not on the frames' grid (CRPIX1" in result.stdout
    cut = write_resampled(tmp_path / "resampled" / "small.resamp.fits", plane(shape=(RS[0] - 10, RS[1])))
    result = run("reference", "--out", "background/r2.fits", frames[0], cut)
    assert result.returncode == 1 and "run the resampling again" in result.stdout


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
    assert {im.get_cmap().name for im in window._images} == {"coolwarm"}  # light, model and residual alike
    window.order_combo.setCurrentIndex(1)
    # tall frame, shown turned: the frame's +x points down on screen
    assert "Gradient 42.368 per 1000 px\ntowards 342° (frame" in window.model_label.text()
    assert "on screen 252°" in window.model_label.text()
    window.order_combo.setCurrentIndex(window.order_combo.findData(3))
    assert "Slope at the centre" in window.model_label.text() and "+ 7 higher terms" in window.model_label.text()
    window.order_combo.setCurrentIndex(1)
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


def test_window_in_relative_mode(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow, clipped_view

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frames = relative_frames(tmp_path)
    data = fits.getdata(frames[2])
    data[100:300, 40:240] += 300  # a satellite trail's worth of difference to the reference
    fits.writeto(frames[2], data, fits.getheader(frames[2]), overwrite=True)
    reference = bg.build_reference(frames, tmp_path / "background" / "reference.fits")
    models_path = tmp_path / "background" / "models.yaml"
    earlier = bg.BackgroundModel(1, [0.0, 0.0, 0.0], *bg._frame_geometry(RS))
    window = BackgroundWindow(frames, corner_mask(tmp_path), models_path, reference=reference,
                              reference_background=earlier)
    qtbot.addWidget(window)
    assert window.relative and "relative" in window.windowTitle()
    assert window.ref_combo.currentData() == 1  # the earlier run's reference background order
    assert window.reference_background.order == 1 and window.ref_label.text().startswith("Level ")
    assert window.model_label.text().startswith("Scale to the reference 1.0")
    assert window.mask_btn.text() == "Show Clipped Blocks"
    assert {im.get_cmap().name for im in window._images} == {"coolwarm"}
    titles = [ax.get_title() for ax in window.axes]
    assert titles[1].startswith("Background, subtracted (offset + scale x reference background)")
    assert titles[2].startswith("Residual (light - scale x reference - offset)")
    window.ref_combo.setCurrentIndex(0)
    assert window.reference_background.order == 0
    window.order_combo.setCurrentIndex(1)
    assert "Gradient " in window.model_label.text()
    window.accept()
    window.accept()
    # the frame with the trail: its blocks clipped, shown masked
    assert window.index == 2 and window.model.nblocks < len(window.frame.blocks.values)
    assert clipped_view(window.frame.blocks, window.frame.light.shape).any()
    assert window.axes[0].get_title().startswith("Light (clipped blocks masked)")
    window.mask_btn.setChecked(False)
    assert window.axes[0].get_title().startswith("Light - ")
    assert window.model.ref_scale == pytest.approx(1.05, abs=0.02)
    window.accept()
    assert window.finished
    saved = yaml.safe_load(models_path.read_text())
    assert saved["mode"] == "relative" and saved["reference_background"]["order"] == 0
    assert len(saved["frames"]) == 3 and all("ref_scale" in m for m in saved["frames"].values())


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
    assert "BACKGROUND=1" in shell_settings(config) and "BACKGROUND_MODE=frame" in shell_settings(config)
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

    # relative mode: the median reference, maskfits on it, the frames fitted against it
    for frame in frames:  # a fresh resampling for the second run
        (work / "resampled" / f"{frame.stem}.resamp.fits").unlink()
    (tmp_path / "maskfits_calls.log").unlink()
    config["background"] = {"enabled": True, "mode": "relative"}
    assert "BACKGROUND_MODE=relative" in shell_settings(config)
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "########## Background reference ##########" in result.stdout  # SWarp median stack
    assert any("-COMBINE_TYPE MEDIAN" in args and "-IMAGEOUT_NAME reference.fits" in args
               for _, args in swarp_calls(fake_swarp))
    assert (work / "background" / "reference.weight.fits").exists()
    (call,) = (tmp_path / "maskfits_calls.log").read_text().splitlines()
    cwd, args = call.split(" :: ")
    assert Path(cwd).resolve() == (work / "background").resolve() and args == "reference.fits"
    models = yaml.safe_load((work / "background" / "models.yaml").read_text())
    assert models["mode"] == "relative" and models["reference"] == "background/reference.fits"
    for frame in frames:
        resampled = work / "resampled" / f"{frame.stem}.resamp.fits"
        assert fits.getheader(resampled)["BKGMODE"] == "relative"
        np.testing.assert_allclose(fits.getdata(resampled), 0, atol=1e-3)  # flat 1000: all background

    assert (work / "background" / "reference.fits").exists()  # kept for other nights

    # a reference file (another night's): linked, maskfits on it, not built
    night1 = tmp_path / "night1_reference.fits"
    (work / "background" / "reference.fits").rename(night1)
    for frame in frames:
        (work / "resampled" / f"{frame.stem}.resamp.fits").unlink()
    (tmp_path / "maskfits_calls.log").unlink()
    config["background"] = {"enabled": True, "mode": "relative", "reference": str(night1)}
    assert f"BACKGROUND_REFERENCE={night1}" in shell_settings(config)
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "median of" not in result.stdout and f"relative to the reference file {night1}" in result.stdout
    linked = work / "background" / "external_reference.fits"
    assert linked.is_symlink() and linked.resolve() == night1.resolve()
    (call,) = (tmp_path / "maskfits_calls.log").read_text().splitlines()
    assert call.endswith(" :: external_reference.fits")
    models = yaml.safe_load((work / "background" / "models.yaml").read_text())
    assert models["reference_file"] == str(night1.resolve())

    # the reference night's source mask next to the file: reused, no maskfits
    night_mask = tmp_path / "source_mask.fits"
    mask_header = fits.getheader(night1)
    mask_header["OBJECT"] = "MASK"
    fits.writeto(night_mask, np.ones(fits.getdata(night1).shape, dtype=np.uint8), mask_header)
    for frame in frames:
        (work / "resampled" / f"{frame.stem}.resamp.fits").unlink()
    (tmp_path / "maskfits_calls.log").unlink()
    assert "BACKGROUND_REUSE_MASK=1" in shell_settings(config)
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"source mask of the reference night: {night_mask}" in result.stdout
    assert not (tmp_path / "maskfits_calls.log").exists()
    assert (work / "background" / "source_mask.fits").read_bytes() == night_mask.read_bytes()
    assert "subtracted from 2 of 2 frames" in result.stdout
    config["background"]["reuse_mask"] = False  # unticked: maskfits after all
    assert "BACKGROUND_REUSE_MASK=0" in shell_settings(config)
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    for frame in frames:
        (work / "resampled" / f"{frame.stem}.resamp.fits").unlink()
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and "source mask of the reference night" not in result.stdout
    assert (tmp_path / "maskfits_calls.log").read_text().strip().endswith(" :: external_reference.fits")
    config["background"]["reference"] = str(tmp_path / "missing.fits")
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode != 0 and "background reference not found" in result.stdout
    config["background"] = {"enabled": True}

    # without maskfits the step stops the run
    config["mask"]["maskfits"] = str(tmp_path / "nowhere" / "maskfits")
    (work / "config.yaml").write_text(yaml.safe_dump(config))
    result = subprocess.run([*command(work, python=sys.executable), "--no-reduction"], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode != 0 and "maskfits not found" in result.stdout


def test_background_mode_setting():
    assert "BACKGROUND_MODE=frame" in shell_settings({"background": {"enabled": True}})  # before 0.3
    assert "BACKGROUND_MODE=relative" in shell_settings({"background": {"enabled": True, "mode": "relative"}})
    with pytest.raises(PipelineError, match="background mode 'sky'"):
        shell_settings({"background": {"enabled": True, "mode": "sky"}})
