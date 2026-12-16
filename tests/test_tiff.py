import numpy as np
import pytest
from astropy.io import fits
from PIL import Image

from astroreduce import tiff


def stack(tmp_path, name="run"):
    data = np.linspace(-50.0, 1000.0, 30 * 20).reshape(30, 20)  # 30 rows, 20 columns
    data[0, 0] = np.nan
    weight = np.full(data.shape, 2.0)
    weight[:, :3] = 0  # no data
    path = tmp_path / f"{name}.fits"
    fits.writeto(path, data)
    fits.writeto(tmp_path / f"{name}.weight.fits", weight)
    return path, data, weight


def test_levels_are_linear_and_invalid_pixels_black():
    data = np.array([[np.nan, 10.0, 20.0], [30.0, 40.0, 50.0]])
    levels, lo, hi = tiff.levels(data, valid=np.array([[True, False, True], [True, True, True]]))
    assert (lo, hi) == (20.0, 50.0) and levels.dtype == np.uint16
    assert levels.tolist() == [[0, 0, 0], [21845, 43690, 65535]]
    assert tiff.levels(np.zeros((2, 2)))[0].tolist() == [[0, 0], [0, 0]]  # flat: no division by zero
    assert tiff.levels(np.full((2, 2), np.nan))[1:] == (0.0, 0.0)


def test_stack_and_weight_as_16_bit_tiffs(tmp_path):
    path, data, weight = stack(tmp_path)
    assert tiff.main([str(path), str(tmp_path / "run.weight.fits")]) == 0
    image = Image.open(tmp_path / "run.tif")
    assert image.mode == "I;16" and image.size == (20, 30)
    levels = np.array(image)[::-1]  # TIFF rows from the top: flipped back
    good = (weight > 0) & np.isfinite(data)
    lo, hi = data[good].min(), data[good].max()
    assert np.abs(lo + levels * (hi - lo) / tiff.LEVELS - data)[good].max() <= (hi - lo) / tiff.LEVELS
    assert (levels[~good] == 0).all() and levels[-1, -1] == tiff.LEVELS  # the top right pixel is the brightest
    assert f"level 0 = value {lo:.6g}" in image.tag_v2[270]

    weights = np.array(Image.open(tmp_path / "run.weight.tif"))[::-1]
    assert (weights[:, :3] == 0).all() and (weights[:, 3:] == tiff.LEVELS).all()  # 0 .. the highest weight
    assert "level 0 = weight 0" in Image.open(tmp_path / "run.weight.tif").tag_v2[270]


def test_without_a_weight_map_and_bad_input(tmp_path):
    path, _, _ = stack(tmp_path)
    (tmp_path / "run.weight.fits").unlink()
    assert tiff.to_tiff(path) == tmp_path / "run.tif" and (tmp_path / "run.tif").exists()
    fits.writeto(tmp_path / "cube.fits", np.zeros((2, 3, 4)))
    assert tiff.main([str(tmp_path / "cube.fits"), str(tmp_path / "missing.fits")]) == 1
    with pytest.raises(ValueError, match="not a 2-D image"):
        tiff.to_tiff(tmp_path / "cube.fits")
