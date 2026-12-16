"""Resampled frames put onto the whole grid of the resampling."""

import subprocess
import sys

import numpy as np
import pytest
from astropy.io import fits

from astroreduce import resampling


def header(nx, ny, crpix1, crpix2) -> fits.Header:
    h = fits.Header()
    h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = 2, nx, ny
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CRVAL1"], h["CRVAL2"] = 322.49, 12.16
    h["CRPIX1"], h["CRPIX2"] = crpix1, crpix2
    h["CD1_1"], h["CD2_2"] = -7.37e-5, 7.37e-5
    return h


@pytest.fixture
def grid(tmp_path):
    path = tmp_path / "grid.head"
    path.write_text(header(50, 40, 25.5, 20.5).tostring(sep="\n", endcard=True, padding=False))
    return resampling.read_grid(path)


def test_offset(grid):
    assert resampling.offset(header(20, 10, 10.5, 5.5), grid) == (15, 15)
    assert resampling.offset(header(20, 10, 30.5, 25.5), grid) == (-5, -5)
    with pytest.raises(ValueError, match="not a whole pixel"):
        resampling.offset(header(20, 10, 10.0, 5.5), grid)
    off = header(20, 10, 10.5, 5.5)
    off["CRVAL1"] = 10.0
    with pytest.raises(ValueError, match="not on the grid"):
        resampling.offset(off, grid)


def test_to_grid_places_frame_and_weight(tmp_path, grid):
    data = np.arange(200, dtype=np.float32).reshape(10, 20) + 1
    frame = tmp_path / "a.resamp.fits"
    fits.writeto(frame, data, header(20, 10, 10.5, 5.5))
    fits.writeto(tmp_path / "a.resamp.weight.fits", np.ones((10, 20), dtype=np.float32), header(20, 10, 10.5, 5.5))
    assert resampling.to_grid(frame, grid)
    full, h = fits.getdata(frame, header=True)
    assert full.shape == (40, 50) and (h["CRPIX1"], h["CRPIX2"]) == (25.5, 20.5)
    np.testing.assert_array_equal(full[15:25, 15:35], data)
    assert full.sum() == data.sum()  # nothing else
    weight = fits.getdata(tmp_path / "a.resamp.weight.fits")
    assert weight.shape == (40, 50) and weight.sum() == 200 and weight[15:25, 15:35].all()
    assert not resampling.to_grid(frame, grid)  # on it already: left alone
    np.testing.assert_array_equal(fits.getdata(frame), full)


def test_to_grid_cuts_what_lies_outside(tmp_path, grid):
    data = np.ones((10, 20), dtype=np.float32)
    frame = tmp_path / "b.resamp.fits"
    fits.writeto(frame, data, header(20, 10, 40.5, 5.5))  # dx = -15: only its last 5 columns are inside
    resampling.to_grid(frame, grid)
    full = fits.getdata(frame)
    assert full.shape == (40, 50) and full.sum() == 50 and full[15:25, 0:5].all()


def test_command_line(tmp_path, grid):
    frame = tmp_path / "c.resamp.fits"
    fits.writeto(frame, np.ones((10, 20), dtype=np.float32), header(20, 10, 10.5, 5.5))
    (tmp_path / "grid.head").write_text(grid.tostring(sep="\n", endcard=True, padding=False))
    run = lambda *args: subprocess.run([sys.executable, "-m", "astroreduce.resampling", *map(str, args)],  # noqa: E731
                                       capture_output=True, text=True)
    result = run("--grid", tmp_path / "grid.head", frame, tmp_path / "c.resamp.weight.fits")
    assert result.returncode == 0 and "1 resampled frames on the full grid, 50 x 40 px (1 placed)" in result.stdout
    bad = tmp_path / "d.resamp.fits"
    fits.writeto(bad, np.ones((10, 20), dtype=np.float32), header(20, 10, 10.2, 5.5))
    assert run("--grid", tmp_path / "grid.head", bad).returncode == 1


def test_flux_scale_applied_to_pixels_and_weights(tmp_path, grid):
    """SWarp only copies FLXSCALE when resampling (-COMBINE N): the pixels get it here, the weights 1 / scale^2,
    as SWarp would when stacking; FLXSCALE is then 1, so the coadd does not scale again."""
    frame = tmp_path / "s.resamp.fits"
    h = header(50, 40, 25.5, 20.5)
    h["FLXSCALE"], h["FLXSCRAW"] = 1.25, 0.0207
    fits.writeto(frame, np.full((40, 50), 100.0, dtype=np.float32), h)
    fits.writeto(tmp_path / "s.resamp.weight.fits", np.full((40, 50), 2.0, dtype=np.float32), h)
    assert resampling.apply_flux_scale(frame) == 1.25
    data, out = fits.getdata(frame, header=True)
    weight, wout = fits.getdata(tmp_path / "s.resamp.weight.fits", header=True)
    assert np.allclose(data, 125.0) and np.allclose(weight, 2.0 / 1.25 ** 2)
    assert out["FLXSCALE"] == 1.0 and out["FLXSCAPP"] == 1.25 and wout["FLXSCALE"] == 1.0
    assert resampling.apply_flux_scale(frame) is None and np.allclose(fits.getdata(frame), 125.0)  # once only

    plain = tmp_path / "p.resamp.fits"
    fits.writeto(plain, np.ones((40, 50), dtype=np.float32), header(50, 40, 25.5, 20.5))
    assert resampling.apply_flux_scale(plain) is None and "FLXSCAPP" not in fits.getheader(plain)


def test_command_line_applies_the_flux_scale(tmp_path, grid):
    (tmp_path / "grid.head").write_text(grid.tostring(sep="\n", endcard=True, padding=False))
    for name, scale in (("a", 0.98), ("b", 1.02)):
        h = header(20, 10, 10.5, 5.5)
        h["FLXSCALE"] = scale
        fits.writeto(tmp_path / f"{name}.resamp.fits", np.ones((10, 20), dtype=np.float32), h)
    result = subprocess.run([sys.executable, "-m", "astroreduce.resampling", "--grid", str(tmp_path / "grid.head"),
                             str(tmp_path / "a.resamp.fits"), str(tmp_path / "b.resamp.fits")],
                            capture_output=True, text=True)
    assert result.returncode == 0 and "flux scale (SCAMP) applied to 2 frames: 0.980 .. 1.020" in result.stdout
    assert fits.getdata(tmp_path / "b.resamp.fits").max() == pytest.approx(1.02)
