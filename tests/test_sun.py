"""The sun of ``sun.py`` against what is known of the sun. ``test_the_sun_is_that_of_dhsvm`` in
``test_dhsvm_forcing.py`` compares it with DHSVM's own code."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wader.models.dhsvm.sun import SOLAR_CONSTANT, hours_between, middle, on_clock, sun


def day(date, hours=1.0, latitude=45.0, longitude=0.0, meridian=0.0):
    start = np.datetime64(date) + np.arange(round(24 / hours)) * np.timedelta64(
        round(hours * 3600), "s")
    return sun(start, hours, latitude, longitude, meridian)


def fao56(day_of_year, latitude):
    """Radiation above the atmosphere in MJ/m2 a day: equations 21 to 25 of FAO Irrigation and
    Drainage Paper 56 (Allen et al., 1998)."""
    lat = math.radians(latitude)
    distance = 1 + 0.033 * math.cos(2 * math.pi * day_of_year / 365)
    declination = 0.409 * math.sin(2 * math.pi * day_of_year / 365 - 1.39)
    half = math.acos(-math.tan(lat) * math.tan(declination))
    return 24 * 60 / math.pi * 0.0820 * distance * (
        half * math.sin(lat) * math.sin(declination)
        + math.cos(lat) * math.cos(declination) * math.sin(half))


@pytest.mark.parametrize("latitude", [-45, -20, 0, 20, 45, 60])
def test_the_radiation_of_a_day(latitude):
    assert fao56(246, -20) == pytest.approx(32.2, abs=0.05)  # example 8 of the paper
    for number in range(15, 366, 30):
        date = str(np.datetime64("2001-01-01") + np.timedelta64(number - 1, "D"))
        mean = day(date, latitude=latitude).top.mean()
        assert mean * 0.0864 == pytest.approx(fao56(number, latitude), rel=0.02, abs=0.1), date
        for hours in (0.25, 3, 6):  # the time step does not change the sum
            assert day(date, hours, latitude).top.mean() == pytest.approx(mean, rel=1e-6)


def test_noon():
    """The sun is highest at 12 h solar time: four minutes earlier on the clock for each degree
    east of the meridian, and earlier by the equation of time."""
    for date, longitude, noon in (("2001-02-11", 0.0, 12 + 14.2 / 60),
                                  ("2001-11-03", 0.0, 12 - 16.4 / 60),
                                  ("2001-04-15", 7.5, 11.5), ("2001-04-15", -7.5, 12.5)):
        s = day(date, 0.25, longitude=longitude)
        clock = (np.arange(96) + 0.5) / 4
        hour, _ = middle(s.top, clock)
        assert hour == pytest.approx(noon, abs=0.03), (date, longitude)
        hour, _ = middle(s.top, s.hour)
        assert hour == pytest.approx(12, abs=1e-4)


def test_dhsvm_has_the_equation_of_time_backwards():
    s = day("2001-11-03", 0.25)
    clock = (np.arange(96) + 0.5) / 4
    true, dhsvm = middle(s.top, clock)[0], middle(s.dhsvm, clock)[0]
    assert (dhsvm - true) * 60 == pytest.approx(2 * 16.4, abs=1)  # minutes late
    s = day("2001-02-11", 0.25)
    true, dhsvm = middle(s.top, clock)[0], middle(s.dhsvm, clock)[0]
    assert (dhsvm - true) * 60 == pytest.approx(-2 * 14.2, abs=1)


def test_days_without_sunrise_or_sunset():
    night, bright = day("2001-12-21", latitude=80), day("2001-06-21", latitude=80)
    assert night.top.max() == 0 and bright.top.min() > 0
    # DHSVM has no sun in either: what it computes for a day without sunset is not a number
    assert not (night.dhsvm > 0).any() and not (bright.dhsvm > 0).any()
    height = math.sin(math.radians(80)) * math.sin(math.radians(23.45))
    assert bright.top.mean() == pytest.approx(SOLAR_CONSTANT * 0.967 * height, rel=0.01)


def test_a_clock_face():
    assert middle(np.array([1.0, 1.0]), np.array([23.0, 1.0])) == (pytest.approx(0, abs=1e-9),
                                                                   pytest.approx(0.966, abs=1e-3))
    hour, together = middle(np.ones(24), np.arange(24))
    assert together == pytest.approx(0, abs=1e-12)
    assert math.isnan(middle(np.zeros(3), np.arange(3))[0])
    assert on_clock(-1j) == 18 and on_clock(-1 + 0j) == 12
    assert hours_between(1, 23) == 2 and hours_between(23, 1) == -2
    assert hours_between(12, 0) == hours_between(0, 12) == -12
