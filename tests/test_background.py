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
    # medians, not means: one bright pixel (a faint star) does not lift its bin
    skewed = np.array([[0, 0], [0, 10]], dtype=np.float32)
    assert bg.binned(skewed, np.ones((2, 2), bool), 2)[0, 0] == 0.0
    assert bg.binned(np.arange(9, dtype=np.float32).reshape(3, 3), np.ones((3, 3), bool), 3)[0, 0] == 4.0  # odd count
    # a skewed sky in 18 x 18 px bins (as a 73 Mpx frame is shown): the bins sit on the pixel median, not the mean
    sky = np.random.default_rng(2).gamma(2.0, 3.0, (360, 360)).astype(np.float32)
    bins = bg.binned(sky, np.ones(sky.shape, bool), 18)
    assert abs(float(np.median(bins)) - float(np.median(sky))) < 0.1 < float(sky.mean() - np.median(sky)) - 0.8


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


# (scale = transparency, sky level, x gradient, y gradient) of three frames; the relative fit has no
# scale of its own (frame - reference = polynomial), so the frames share the transparency
SKIES = [(1.00, 100.0, 4.0, -2.0), (1.00, 130.0, -3.0, 1.0), (1.00, 90.0, 0.0, 5.0)]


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
        assert model.relative and model.ref_scale == 1.0  # frame - reference: no scale
        kept.append(left_over(sky, model, reference_background))
    if order == 1:  # the skies are planes: every frame keeps the same sky, the frames match
        for other in kept[1:]:
            np.testing.assert_allclose(other, kept[0], atol=0.5)
        # absolute: off by what the galaxy puts into the corners the mask leaves, at most
        assert np.abs(kept[0]).max() < 25
    else:  # a constant offset cannot follow the planes' differences
        assert np.abs(kept[1] - kept[0]).max() > 3


def test_relative_fit_is_a_polynomial_of_frame_minus_reference():
    target = 5 * galaxy((NY, NX))
    data = plane(120.0, 3.0, 0.0) + target
    blocks = bg.block_medians(data, np.ones(data.shape, bool), block=20, reference=100.0 + target)
    model = bg.fit_relative(blocks, 1)  # the target cancels: frame - reference = 20 + 3 x
    # (up to the block medians: frame and reference medians fall on other pixels where the target is steep)
    assert model.ref_scale == 1.0 and model.level == pytest.approx(20.0, abs=0.02)
    assert model.coefficients[1] == pytest.approx(3.0, abs=0.02) and model.coefficients[2] == pytest.approx(0, abs=0.02)
    assert model.describe().startswith("reference + offset Linear gradient: level 20.0")
    one = bg.block_medians(data, np.ones(data.shape, bool), block=400, reference=galaxy(data.shape))
    assert len(one.values) == 1 and bg.fit_relative(one, 0).nblocks == 1
    with pytest.raises(ValueError, match="no reference"):
        bg.fit_relative(bg.block_medians(data, np.ones(data.shape, bool), block=20), 0)


def test_sky_level_of_each_frame_in_raw_adu(tmp_path):
    """Raw frame = T x target + sky. The resampling scales it by FLXSCALE s = 1 / T (relative to the median):
    s x frame = target + s x sky, and frame - reference is target-free. The relative offset plus the
    reference background, divided by s, is the frame's own raw sky."""
    rng = np.random.default_rng(5)
    target = np.zeros(RS, np.float32)
    target[200:440, 120:330] = 400.0  # masked in the reference: its background comes from the rest
    keep = np.ones(RS, np.uint8)
    keep[190:450, 110:340] = 0
    mask = tmp_path / "source_mask.fits"
    fits.writeto(mask, keep, grid_header(shape=RS))
    skies = {"a": (1.0, 100.0), "b": (0.8, 130.0), "c": (1.1, 90.0)}  # transparency, raw sky (flat)
    frames = []
    for name, (transparency, sky) in skies.items():
        scale = 1 / transparency
        raw = transparency * target + sky + rng.normal(0, 1.0, RS).astype(np.float32)
        header = grid_header(shape=RS)
        header["FLXSCAPP"], header["FLXSCALE"] = scale, 1.0
        frames.append(write_resampled(tmp_path / "resampled" / f"{name}.resamp.fits", scale * raw, header))
    reference = bg.build_reference(frames, tmp_path / "reference.fits")
    ref, ref_keep, _ = bg.load_reference(reference, mask)
    reference_background = bg.fit(bg.block_medians(ref, ref_keep), 0)
    for frame, (_, sky) in zip(frames, skies.values()):
        *_, blocks = bg.relative_blocks(frame, ref)
        model = bg.fit_relative(blocks, 0)
        assert abs(model.nblocks - len(blocks.values)) <= 1  # the target cancels: nothing to clip
        flux = bg.applied_flux_scale(fits.getheader(frame))
        assert bg.sky_level(model, reference_background, flux) == pytest.approx(sky, abs=0.3)
    assert bg.sky_level(model, None, 1.0) is None  # the offset alone has no absolute level
    per_frame = bg.BackgroundModel(0, [125.0], *bg._frame_geometry(RS))
    assert bg.sky_level(per_frame, None, 1.25) == pytest.approx(100.0)
    assert bg.applied_flux_scale(fits.Header()) == 1.0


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
    assert header["BKGSKY"] == pytest.approx(85.0)  # the level subtracted, no flux scale applied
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
    assert [m.ref_scale for m in models.values()] == [1.0, 1.0, 1.0]
    reference_background = bg.load_reference_background(tmp_path / "background" / "models.yaml")
    assert reference_background.order == 1
    result = run("subtract", "--models", "background/models.yaml", *frames)
    assert result.returncode == 0 and "subtracted from 3 of 3 frames" in result.stdout
    cleaned = [fits.getdata(f)[:, 20:] / sky[0] for f, sky in zip(frames, SKIES)]
    for other in cleaned[1:]:  # matched: the same up to the noise
        assert abs(float(np.median(other - cleaned[0]))) < 0.5

    # another night against this night's reference: its frames match this night's
    night2 = relative_frames(tmp_path, skies=[(1.0, 300.0, 10.0, 0.0), (1.0, 280.0, 8.0, -3.0)], folder="night2")
    result = run("fit", "--auto", "--order", "1", "--ref-order", "1", "--models", "night2/models.yaml",
                 "--mask", mask, "--reference", "background/reference.fits", *night2)
    assert result.returncode == 0, result.stdout + result.stderr
    assert run("subtract", "--models", "night2/models.yaml", *night2).returncode == 0
    for frame in night2:
        assert abs(float(np.median(fits.getdata(frame)[:, 20:] - cleaned[0]))) < 0.5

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
    assert window.name_label.text() == f"{frames[0].name}\nFlux scale: none (not solved by SCAMP)"
    assert window.sky_label.text() == f"Sky at the centre {window.model.level:.2f} ADU (raw frame)"  # no flux scale
    assert window.order_combo.currentData() == 0 and window.model_label.text().startswith("Level 100.")
    assert "Gradient" not in window.model_label.text()
    assert "turned 90°" in window.axes[0].get_title()  # tall frames are shown wide
    assert window._images[0].get_array().shape == (NX, NY)  # 300 rows x 200 columns, shown turned
    assert {im.get_cmap().name for im in window._images} == {"coolwarm"}  # light, model and residual alike
    window.order_combo.setCurrentIndex(1)
    assert window._images[1].get_clim() == window._images[0].get_clim()  # model in the light's cuts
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


def test_window_residual_median_of_a_skewed_sky(qtbot, tmp_path, monkeypatch):
    """A sky with a bright tail (faint sources, low counts): its pixel median is ~1 below its mean. The fit
    (block medians) finds the median; the residual (label and panel) must be centred on it too: bins of
    means would sit ~1 above the fitted level although the level is right, so the display bins are medians."""
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    rng = np.random.default_rng(9)
    sky = 8.0 + rng.gamma(2.0, 3.0, RS).astype(np.float32) - 6.0  # mean 8, median ~7.03
    frame = write_resampled(tmp_path / "skew.resamp.fits", sky)
    window = BackgroundWindow([frame], None, None)
    qtbot.addWidget(window)
    median = float(np.median(sky))
    assert window.model.level == pytest.approx(median, abs=0.05) and abs(float(sky.mean()) - median) > 0.9
    assert abs(window._residual_median) < 0.03
    assert window.residual_label.text().startswith(f"Residual: median {window._residual_median:+.3f} (background")
    # the residual panel: centred on 0 (bins of 2 x 2 px here still lean a little to the tail; bin means: +0.7)
    residual = window._images[2].get_array().filled(np.nan)
    assert abs(float(np.nanmedian(residual))) < 0.2
    window.order_combo.setCurrentIndex(window.order_combo.findData(5))  # the sample follows any degree
    assert abs(window._residual_median) < 0.05
    window.accept()


def test_residual_median_of_a_pixel_sample():
    data = plane(100.0, 4.0, -2.0)
    keep = np.ones(data.shape, bool)
    keep[:, :50] = False
    sample = bg.pixel_sample(data, keep, points=5000)
    assert 5000 / 2 < sample[0].size <= 5000 and sample[0].min() >= 50  # every n-th kept pixel only
    model = bg.fit(bg.block_medians(data, keep, block=20), 1)
    assert bg.residual_median(model, sample) == pytest.approx(0.0, abs=1e-3)
    flat = bg.BackgroundModel(0, [99.0], *bg._frame_geometry(data.shape))
    assert bg.residual_median(flat, bg.pixel_sample(data, np.ones(data.shape, bool))) == pytest.approx(1.0, abs=0.01)
    assert np.isnan(bg.residual_median(flat, bg.pixel_sample(data, np.zeros(data.shape, bool))))


def test_window_in_relative_mode(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow, clipped_view

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frames = relative_frames(tmp_path)
    with fits.open(frames[0], mode="update") as hdul:  # as the resampling leaves it (astroreduce.resampling)
        hdul[0].header["FLXSCAPP"], hdul[0].header["FLXSCALE"] = 1.05, 1.0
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
    assert window.name_label.text().endswith("Flux scale 1.050 (SCAMP, applied)")  # frame 0: see above
    assert window.sky_label.text().startswith("Sky at the centre ") and "/ flux scale 1.050)" in window.sky_label.text()
    sky = bg.sky_level(window.model, window.reference_background, 1.05)
    assert f"{sky:.2f} ADU" in window.sky_label.text()
    assert window.ref_combo.currentData() == 1  # the earlier run's reference background order
    assert window.reference_background.order == 1 and window.ref_label.text().startswith("Level ")
    assert window.model_label.text().startswith("Offset ") and "Scale" not in window.model_label.text()
    assert window.mask_btn.text() == "Show Mask"
    # the source mask drawn on the reference, applied to the frame: the galaxy masked, the corners shown
    view_mask = ~np.isfinite(window.frame.light) & np.isfinite(window.frame.unmasked)
    assert view_mask.any() and view_mask[view_mask.shape[0] // 2, view_mask.shape[1] // 2]
    centre = (view_mask.shape[1] // 2, view_mask.shape[0] // 2)  # shown turned
    assert all(np.ma.getmaskarray(window._images[i].get_array())[centre] for i in (0, 2))  # top and bottom
    assert {im.get_cmap().name for im in window._images} == {"coolwarm"}
    assert window._images[1].get_clim() == window._images[0].get_clim()  # subtracted in the light's cuts
    titles = [ax.get_title() for ax in window.axes]
    assert titles[0].startswith("Light - reference (sources masked)")
    assert titles[1].startswith("Background model (offset to the reference)")
    assert titles[2].startswith("Light - background (offset + reference background) (sources masked)")
    assert window.residual_label.text().startswith("Fit residual (light - reference - model)")
    # the top panel is light - reference, the bottom one the frame as it will be: light - (offset + ref. background)
    f = window.frame
    expected = np.rot90(f.light - window._ref_view[:f.light.shape[0], :f.light.shape[1]])
    assert np.allclose(window._images[0].get_array().filled(np.nan), expected, equal_nan=True)
    f, m = window.frame, window.model
    subtracted = bg.evaluate(bg.combined(m, window.reference_background), f.shape, f.step)
    expected = np.rot90(f.light - subtracted[:f.light.shape[0], :f.light.shape[1]])
    assert np.allclose(window._images[2].get_array().filled(np.nan), expected, equal_nan=True)
    window.ref_combo.setCurrentIndex(0)
    assert window.reference_background.order == 0
    window.order_combo.setCurrentIndex(1)
    assert "Gradient " in window.model_label.text()
    window.accept()
    window.accept()
    # the frame with the trail: its blocks clipped from the fit (the display shows the source mask)
    assert window.index == 2 and window.model.nblocks < len(window.frame.blocks.values)
    assert clipped_view(window.frame.blocks, window.frame.light.shape).any()
    assert window.axes[0].get_title().startswith("Light - reference (sources masked)")
    window.mask_btn.setChecked(False)
    assert window.axes[0].get_title() == "Light - reference - turned 90°"
    assert window.model.ref_scale == 1.0
    window.accept()
    assert window.finished
    saved = yaml.safe_load(models_path.read_text())
    assert saved["mode"] == "relative" and saved["reference_background"]["order"] == 0
    assert len(saved["frames"]) == 3 and all("ref_scale" in m for m in saved["frames"].values())


# ------------------------------------------------------------ refine mask


@pytest.fixture
def refining_maskfits(tmp_path):
    """Fake maskfits for Refine Mask: logs how many pixels of the image it
    is opened on are NaN (the mask so far), then 'quick exports' a mask with
    the box FAKE_MASK_BOX (y0,y1,x0,x1) masked - nothing with
    FAKE_MASKFITS_NO_EXPORT."""
    tool = tmp_path / "refinebin" / "maskfits"
    tool.parent.mkdir()
    tool.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import os, sys
        import numpy as np
        from astropy.io import fits
        data, header = fits.getdata(sys.argv[-1], header=True)
        with open({str(tmp_path / "refine_calls.log")!r}, "a") as log:
            log.write(f"{{os.getcwd()}} :: {{sys.argv[-1]}} :: {{int(np.isnan(data).sum())}} :: {{' '.join(sys.argv[1:-1])}}\\n")
        if os.environ.get("FAKE_MASKFITS_NO_EXPORT"):
            sys.exit(0)
        y0, y1, x0, x1 = (int(v) for v in os.environ.get("FAKE_MASK_BOX", "0,10,0,10").split(","))
        mask = np.ones(data.shape, dtype=np.uint8)
        mask[y0:y1, x0:x1] = 0
        header["OBJECT"] = "MASK"
        fits.writeto("mask_" + sys.argv[-1], mask, header)
        """))
    tool.chmod(0o755)
    return tool


def refine_calls(tmp_path) -> list:
    """(working directory, image, NaN pixels) of every fake maskfits call."""
    return [tuple(line.split(" :: ")[:3]) for line in (tmp_path / "refine_calls.log").read_text().splitlines()]


def refine_options(tmp_path) -> list:
    """The maskfits options of every fake maskfits call."""
    return [line.split(" :: ")[3] for line in (tmp_path / "refine_calls.log").read_text().splitlines()]


def test_refine_image_and_merge_masks(tmp_path):
    weight = np.ones((NY, NX))
    weight[:, :20] = 0  # uncovered
    frame = write_resampled(tmp_path / "resampled" / "f0.resamp.fits", plane(), weight=weight)
    old = np.ones((NY, NX), np.uint8)
    old[100:120, 50:80] = 0  # 600 px masked so far
    mask = tmp_path / "background" / "source_mask.fits"
    mask.parent.mkdir()
    fits.writeto(mask, old, grid_header())
    image = bg.refine_image(frame, mask, tmp_path / "refine" / frame.name)
    data = fits.getdata(image)
    assert np.isnan(data[100:120, 50:80]).all() and np.isnan(data[:, :20]).all()
    assert np.isfinite(data).sum() == NY * (NX - 20) - 600 and fits.getval(image, "DATE-OBS") == "2026-12-02T20:00:00"

    new = np.ones((NY, NX), np.uint8)
    new[110:130, 50:80] = 0  # half of it masked already
    fits.writeto(tmp_path / "new.fits", new)
    assert bg.merge_masks(frame, mask, tmp_path / "new.fits", mask) == 300  # the mask so far, replaced
    merged = fits.getdata(mask)
    assert (merged[100:130, 50:80] == 0).all() and merged.sum() == NY * NX - 900
    keep = bg.source_mask_for(merged, fits.getheader(mask), fits.getheader(frame))  # still on the grid
    assert keep.sum() == NY * NX - 900

    # no mask so far: just the new one
    assert bg.merge_masks(frame, None, tmp_path / "new.fits", tmp_path / "first.fits") == 600
    fits.writeto(tmp_path / "small.fits", np.ones((10, 10), np.uint8))
    with pytest.raises(ValueError, match="the refined mask is 10 x 10 px"):
        bg.merge_masks(frame, None, tmp_path / "small.fits", tmp_path / "x.fits")


def test_window_refine_mask_per_frame(qtbot, tmp_path, monkeypatch, refining_maskfits):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frames = []
    for i in range(2):
        data = plane(level=100 + i)
        data[150:250, 0:130] += 50  # a source nobody masked
        frames.append(write_resampled(tmp_path / "resampled" / f"f{i}.resamp.fits", data))
    models_path = tmp_path / "background" / "models.yaml"
    window = BackgroundWindow(frames, None, models_path, maskfits=str(refining_maskfits))
    qtbot.addWidget(window)
    window.order_combo.setCurrentIndex(1)
    window.accept()  # frame 1 accepted with the source in its fit
    before = bg.load_models(models_path)[frames[0].name]
    assert window.index == 1 and window.refine_btn.isEnabled()

    monkeypatch.setenv("FAKE_MASK_BOX", "150,250,0,130")
    window.refine_btn.click()
    assert not window.accept_btn.isEnabled() and "maskfits is open" in window.mask_status.text()
    qtbot.waitUntil(lambda: window._maskfits_process is None, timeout=30000)
    assert window.mask_status.text() == "Mask refined: 13000 px more masked"
    (cwd, image, nans), = refine_calls(tmp_path)
    assert image == "f0.resamp_masked.fits" and nans == "0" and Path(cwd) == tmp_path / "background" / "refine"
    mask = tmp_path / "background" / "source_mask.fits"
    assert window.source_mask == mask and fits.getdata(mask).sum() == NY * NX - 13000
    assert not (tmp_path / "background" / "refine").exists()
    assert window.accept_btn.isEnabled() and window.order_combo.currentData() == 1
    # the accepted frame fitted again with the new mask, same order; the source no longer pulls the fit
    after = bg.load_models(models_path)[frames[0].name]
    assert after.order == 1 and after.nblocks < before.nblocks
    assert abs(after.level - 100) < abs(before.level - 100) and abs(after.level - 100) < 0.5
    assert yaml.safe_load(models_path.read_text())["source_mask"] == str(mask)

    # again: the mask so far is blanked in maskfits, only the new box is added
    monkeypatch.setenv("FAKE_MASK_BOX", "0,10,0,10")
    window.refine_btn.click()
    qtbot.waitUntil(lambda: window._maskfits_process is None, timeout=30000)
    assert refine_calls(tmp_path)[1][2] == "13000" and window.mask_status.text().endswith("100 px more masked")
    assert set(refine_options(tmp_path)) == {"-s 10 -c coolwarm"}  # smoothed, coolwarm

    # nothing exported: the mask stays
    monkeypatch.setenv("FAKE_MASKFITS_NO_EXPORT", "1")
    window.refine_btn.click()
    qtbot.waitUntil(lambda: window._maskfits_process is None, timeout=30000)
    assert "no mask exported" in window.mask_status.text() and fits.getdata(mask).sum() == NY * NX - 13100
    window.accept()
    assert window.finished


def test_window_refine_mask_relative(qtbot, tmp_path, monkeypatch, refining_maskfits):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frames = relative_frames(tmp_path)
    reference = bg.build_reference(frames, tmp_path / "background" / "reference.fits")
    mask = tmp_path / "background" / "source_mask.fits"
    corner_mask(tmp_path).rename(mask)
    models_path = tmp_path / "background" / "models.yaml"
    window = BackgroundWindow(frames, mask, models_path, reference=reference, maskfits=str(refining_maskfits))
    qtbot.addWidget(window)
    blocks = window.reference_background.nblocks
    offset = window.model.level
    monkeypatch.setenv("FAKE_MASK_BOX", "0,128,0,448")  # the bottom corners too
    masked_before = int(np.isnan(window.frame.light).sum())
    window.refine_btn.click()
    qtbot.waitUntil(lambda: window._maskfits_process is None, timeout=30000)
    assert np.isnan(window.frame.light).sum() > masked_before  # the light shows the refined mask
    (_, image, nans), = refine_calls(tmp_path)
    assert image == "reference_masked.fits" and int(nans) == int((fits.getdata(corner_mask(tmp_path)) == 0).sum())
    assert window.mask_status.text().startswith("Mask refined: ")
    assert window.reference_background.nblocks < blocks  # the reference's background fitted again
    assert window.model.level == offset  # the frames' relative fits do not use the mask
    window.accept()
    saved = yaml.safe_load(models_path.read_text())
    assert saved["source_mask"] == str(mask) and saved["reference_background"]["nblocks"] < blocks


def test_window_refine_mask_without_maskfits(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from astroreduce.background_window import BackgroundWindow

    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    frame = write_resampled(tmp_path / "f0.resamp.fits", plane())
    window = BackgroundWindow([frame], None, None, maskfits=str(tmp_path / "no-maskfits"))
    qtbot.addWidget(window)
    assert not window.refine_btn.isEnabled() and "maskfits not found" in window.refine_btn.toolTip()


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
        {sys.executable} - "${{@: -1}}" <<'EOF'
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
    assert Path(cwd).resolve() == (work / "resampled").resolve()
    assert args == f"-s 10 -c coolwarm {frames[0].stem}.resamp.fits"  # smoothed, coolwarm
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
    assert Path(cwd).resolve() == (work / "background").resolve() and args == "-s 10 -c coolwarm reference.fits"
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
    assert call.endswith(" :: -s 10 -c coolwarm external_reference.fits")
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
    assert (tmp_path / "maskfits_calls.log").read_text().strip().endswith(" :: -s 10 -c coolwarm external_reference.fits")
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
