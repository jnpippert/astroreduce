import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from astroreduce.archive import compute_footprint, depth_map, gnomonic
from astroreduce.archive.footprint import _inside_convex, _inverse_gnomonic
from conftest import NX, NY, PIXSCALE, make_header

WIDTH = NX * PIXSCALE / 60  # arcmin
HEIGHT = NY * PIXSCALE / 60


def _edges(fp):
    c = [SkyCoord(fp[f"ra{i}"], fp[f"dec{i}"], unit="deg") for i in range(1, 5)]
    return [c[i].separation(c[(i + 1) % 4]).arcmin for i in range(4)]


@pytest.mark.parametrize("ra, dec", [(23.46, 30.66), (322.49, 12.17), (0.05, -45.0), (180.0, 85.0)])
def test_wcs_footprint_centre_and_size(ra, dec):
    fp = compute_footprint(make_header(ra=ra, dec=dec))
    centre = SkyCoord(fp["ra"], fp["dec"], unit="deg")
    assert centre.separation(SkyCoord(ra, dec, unit="deg")).arcsec < 0.1
    edges = _edges(fp)
    assert edges[0] == pytest.approx(WIDTH, rel=1e-3)
    assert edges[1] == pytest.approx(HEIGHT, rel=1e-3)
    assert all(0 <= fp[f"ra{i}"] < 360 for i in range(1, 5))


def test_rotated_wcs_swaps_footprint_axes():
    fp = compute_footprint(make_header(rotated=True))
    # x now runs along Dec: the pixel-x edge is the long one and lies N-S
    assert _edges(fp)[0] == pytest.approx(WIDTH, rel=1e-3)
    assert abs(fp["ra1"] - fp["ra2"]) < 1e-3


def test_pointing_fallback_without_wcs():
    fp = compute_footprint(make_header(wcs=False, ra=50.0, dec=35.0))
    assert fp["ra"] == pytest.approx(50.0, abs=1e-6)
    assert fp["dec"] == pytest.approx(35.0, abs=1e-6)
    assert _edges(fp)[0] == pytest.approx(WIDTH, rel=1e-3)
    # RA grows to the east = towards lower pixel x
    assert fp["ra1"] > fp["ra2"]


def test_footprint_none_without_geometry():
    header = make_header(wcs=False)
    del header["PXSCALE"]
    assert compute_footprint(header) is None
    header = make_header()
    del header["NAXIS1"]
    assert compute_footprint(header) is None


def test_gnomonic_round_trip():
    rng = np.random.default_rng(1)
    ra0, dec0 = 120.0, -30.0
    ra = ra0 + rng.uniform(-2, 2, 50)
    dec = dec0 + rng.uniform(-2, 2, 50)
    xi, eta = gnomonic(ra, dec, ra0, dec0)
    ra_back, dec_back = _inverse_gnomonic(np.radians(xi), np.radians(eta), np.radians(ra0), np.radians(dec0))
    assert np.allclose(np.degrees(ra_back) % 360, ra % 360, atol=1e-9)
    assert np.allclose(np.degrees(dec_back), dec, atol=1e-9)


@pytest.mark.parametrize("clockwise", [False, True])
def test_inside_convex_either_orientation(clockwise):
    x = np.array([0.0, 1.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    if clockwise:
        x, y = x[::-1], y[::-1]
    gx = np.array([0.5, 1.5, -0.1, 0.99])
    gy = np.array([0.5, 0.5, 0.5, 0.01])
    assert _inside_convex(x, y, gx, gy).tolist() == [True, False, False, True]


def test_depth_map_sums_overlaps():
    a = compute_footprint(make_header(ra=10.0, dec=0.0))
    b = compute_footprint(make_header(ra=10.0 + 3 / 60, dec=0.0))  # shifted 3' east
    corners_ra = np.array([[f[f"ra{i}"] for i in range(1, 5)] for f in (a, b)])
    corners_dec = np.array([[f[f"dec{i}"] for i in range(1, 5)] for f in (a, b)])
    depth, xi, eta = depth_map(corners_ra, corners_dec, np.array([60.0, 120.0]), 10.0, 0.0, half_size=0.15, npix=300)
    assert xi.shape == (2, 4)
    assert set(np.unique(depth)) == {0.0, 60.0, 120.0, 180.0}
    pix_area = (0.3 * 60 / 300) ** 2  # arcmin^2
    overlap = (WIDTH - 3) * HEIGHT
    assert (depth == 180).sum() * pix_area == pytest.approx(overlap, rel=0.05)
    assert ((depth == 60) | (depth == 180)).sum() * pix_area == pytest.approx(WIDTH * HEIGHT, rel=0.05)


def test_depth_map_skips_nan_corners():
    corners = np.full((1, 4), np.nan)
    depth, _, _ = depth_map(corners, corners, np.array([1.0]), 0.0, 0.0, half_size=1.0, npix=20)
    assert not depth.any()


def test_zero_position_counts_as_missing():
    # the capture software writes RA = Dec = 0 when the mount gave no position
    assert compute_footprint(make_header(ra=0.0, dec=0.0)) is None
    assert compute_footprint(make_header(ra=0.0, dec=0.0, wcs=False)) is None
    # a zero WCS still falls back to a real telescope pointing
    header = make_header(ra=0.0, dec=0.0)
    header["RA"], header["DE"] = 50.0 / 15.0, 35.0
    assert compute_footprint(header)["dec"] == pytest.approx(35.0, abs=1e-6)
    # only exactly 0/0 is treated as missing
    assert compute_footprint(make_header(ra=0.0, dec=0.5)) is not None
