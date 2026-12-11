import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from astroreduce.database import constellations, projection


def test_project_unproject_round_trip():
    rng = np.random.default_rng(3)
    ra = rng.uniform(0, 360, 500)
    dec = np.degrees(np.arcsin(rng.uniform(-0.999, 0.999, 500)))
    x, y = projection.project(ra, dec)
    ra_back, dec_back = projection.unproject(x, y)
    assert np.allclose(dec_back, dec, atol=1e-7)
    diff = (ra_back - ra + 180) % 360 - 180
    assert np.allclose(diff, 0, atol=1e-6)


def test_projection_geometry():
    x, y = projection.project([0, 90, 270, 0, 0], [0, 0, 0, 90, -90])
    assert x[0] == pytest.approx(0) and y[0] == pytest.approx(0)
    assert x[1] < 0 < x[2]  # RA grows to the left
    assert y[3] == pytest.approx(projection.Y_MAX) and y[4] == pytest.approx(-projection.Y_MAX)
    # the RA 180 edge lies on the ellipse
    ex, ey = projection.project(179.999, 30.0)
    assert (ex / projection.X_MAX) ** 2 + (ey / projection.Y_MAX) ** 2 == pytest.approx(1, abs=1e-4)


def test_unproject_outside_is_nan():
    ra, dec = projection.unproject(projection.X_MAX, projection.Y_MAX)
    assert np.isnan(ra) and np.isnan(dec)


def test_equal_area():
    """Mollweide is equal-area: a 1°x1° box covers the same map area at the
    equator and at high declination."""
    def area(dec0):
        ra = [10, 11, 11, 10]
        dec = [dec0, dec0, dec0 + 1, dec0 + 1]
        x, y = projection.project(ra, dec)
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    sky_ratio = (np.sin(np.radians(61)) - np.sin(np.radians(60))) / np.sin(np.radians(1))
    assert area(60) / area(0) == pytest.approx(sky_ratio, rel=1e-3)


def test_great_circle_and_wrap_breaks():
    ra, dec = projection.great_circle(170, 10, 190, 10, steps=21)
    assert (ra[0], dec[0]) == pytest.approx((170, 10))
    assert (ra[-1], dec[-1]) == pytest.approx((190, 10))
    mid = SkyCoord(ra[10], dec[10], unit="deg")
    assert mid.separation(SkyCoord(170, 10, unit="deg")).deg == pytest.approx(
        mid.separation(SkyCoord(190, 10, unit="deg")).deg
    )
    x, _ = projection.project_curve(ra, dec)
    assert np.isnan(x).sum() == 1  # broken once, where it crosses RA 12h


@pytest.mark.parametrize("span, step", [(360, 60), (40, 5), (3, 0.5), (0.5, 1 / 12)])
def test_grid_step(span, step):
    assert projection.grid_step(span) == pytest.approx(step)


def test_constellation_figures_reference_known_stars():
    for name, lines in constellations.FIGURES.items():
        for line in lines:
            assert len(line) >= 2, name
            for key in line:
                assert key in constellations.STARS, (name, key)


def test_constellation_segments_are_plausible():
    for name, ra1, dec1, ra2, dec2 in constellations.segments():
        sep = SkyCoord(ra1, dec1, unit="deg").separation(SkyCoord(ra2, dec2, unit="deg")).deg
        assert 0.3 < sep < 30, name


def test_landmark_stars():
    polaris = constellations.STARS["umi_a"]
    assert polaris[1] > 89
    sirius = SkyCoord(*constellations.STARS["cma_a"], unit="deg")
    assert sirius.separation(SkyCoord("06h45m08.9s", "-16d42m58s")).arcmin < 1
    ra, dec = constellations.label_position("Orion")
    assert 75 < ra < 90 and -5 < dec < 5
