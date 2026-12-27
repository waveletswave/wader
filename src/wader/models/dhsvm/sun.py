"""DHSVM's sun (CalcSolar.c), and how it compares with the light of a forcing file.

At the start of each day ``SolarDay`` (CalcSolar.c:52-101) sets the declination, the times of
sunrise and sunset in solar time, and the hours that turn the model's clock into solar time:
four minutes for each degree between ``Center Longitude`` and ``Time Zone Meridian``, and the
equation of time. DHSVM subtracts the second where it has to be added (:76), so its noon is up
to 33 minutes late in early November and up to 29 minutes early in February. In each step
``SolarHour`` (:136-217) computes ``SunMax``, the radiation above the atmosphere on level ground
as a mean over the part of the step with the sun up. Where that is 0, ``GetMetData`` sets the
shortwave of every station to 0 (GetMetData.c:46-58).

A step begins at the model's time and ends ``Time Step`` later (InitNewMonth.c:271-272), so DHSVM
takes the stamp of a record for the start of its interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SOLAR_CONSTANT = 1360.0  # W/m2, SOLARCON (constants.h:51)


@dataclass(frozen=True)
class Sun:
    """The sun in each time step of a run."""

    dhsvm: np.ndarray  # SunMax of DHSVM, W/m2; not above 0 in a step without its sun
    top: np.ndarray  # W/m2 above the atmosphere, the mean of the whole step, by the true sun
    hour: np.ndarray  # solar time at the middle of the step by the true sun, 0 to 24 h
    endless: np.ndarray  # whether the sun does not set on that day, on which DHSVM has none
    wrapped: np.ndarray  # whether the step ends after midnight by DHSVM's sun


def _minutes_ahead(day: np.ndarray) -> np.ndarray:
    """The equation of time: the minutes by which the sun is ahead of a clock
    (CalcSolar.c:69-70)."""
    b = 2 * math.pi * (day - 81) / 364
    return 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)


def _declination(day: np.ndarray) -> np.ndarray:
    return 0.4098 * np.sin(2 * math.pi * (284 + day) / 365)


def _of_light(day: np.ndarray, first: np.ndarray, last: np.ndarray,
              latitude: float) -> np.ndarray:
    """Radiation above the atmosphere between two solar times with the sun up, summed over the
    hours: W/m2 times h (CalcSolar.c:100, 170-187, 215)."""
    lat, declination = math.radians(latitude), _declination(day)
    distance = 1 + 0.033 * np.cos(np.radians(360 * day / 365))
    a, b = np.radians(15 * (first - 12)), np.radians(15 * (last - 12))
    return SOLAR_CONSTANT * distance * 12 / math.pi * (
        math.sin(lat) * np.sin(declination) * (b - a)
        + math.cos(lat) * np.cos(declination) * (np.sin(b) - np.sin(a)))


def _half_day(day: np.ndarray, latitude: float) -> np.ndarray:
    """The cosine of half the day as an angle: below -1 if the sun does not set, and from 1 if
    it does not rise (CalcSolar.c:85)."""
    return -math.tan(math.radians(latitude)) * np.tan(_declination(day))


def _true(day: np.ndarray, end: np.ndarray, hours: float, latitude: float) -> np.ndarray:
    """The mean over a step of ``hours`` that ends at the solar time ``end``."""
    half = np.arccos(np.clip(_half_day(day, latitude), -1, 1)) * 12 / math.pi
    total = np.zeros(len(day))
    for midnight in (-24, 0, 24):  # the light of the days before and after may reach into it
        first = np.maximum(end - hours, midnight + 12 - half)
        last = np.maximum(first, np.minimum(end, midnight + 12 + half))
        total += _of_light(day, first, last, latitude)
    return total / hours


def _dhsvm(day: np.ndarray, end: np.ndarray, hours: float, latitude: float) -> np.ndarray:
    """``SunMax``: the mean over the part of the step in which DHSVM's sun is up. A step that
    ends after midnight counts as one of the morning, so evening light in it is lost (:158-165):
    with a time step of a day that is all the light. A polar night has 24 hours of day, and in a
    polar day the sun is not a number and never up (:85-97)."""
    cosine = _half_day(day, latitude)
    half = np.where(cosine >= 1, 12, np.arccos(np.clip(cosine, -1, 1)) * 12 / math.pi)
    half = np.where(cosine < -1, np.nan, half)
    end = np.where(end < 0, end + 24, end)
    end = np.where(end > 24, end - 24, end)
    light = (end > 12 - half) & (end - hours < 12 + half)
    first = np.where(light, np.maximum(end - hours, 12 - half), 0)
    last = np.where(light, np.minimum(end, 12 + half), 1)
    return np.where(light, _of_light(day, first, last, latitude) / (last - first), 0)


def sun(start: np.ndarray, hours: float, latitude: float, longitude: float,
        meridian: float) -> Sun:
    """The sun in steps of ``hours`` that begin at the times ``start`` (datetime64) of a clock
    that runs by ``meridian``; angles in degrees, west negative."""
    midnight = start.astype("datetime64[D]")
    day = (midnight - midnight.astype("datetime64[Y]")).astype(float) + 1
    end = (start - midnight) / np.timedelta64(1, "h") + hours
    place, ahead = 4 * (longitude - meridian), _minutes_ahead(day)
    solar = end + (place + ahead) / 60
    turned = np.where(solar < 0, solar + 24, np.where(solar > 24, solar - 24, solar))
    dhsvm = end + (place - ahead) / 60
    return Sun(_dhsvm(day, dhsvm, hours, latitude), _true(day, turned, hours, latitude),
               (solar - hours / 2) % 24, _half_day(day, latitude) < -1, dhsvm > 24)


def on_clock(point: complex) -> float:
    """The hour, 0 to 24, to which a point on a clock face of 24 hours belongs."""
    return (math.atan2(point.imag, point.real) * 12 / math.pi + 24) % 24


def middle(weights: np.ndarray, hour: np.ndarray) -> tuple[float, float]:
    """The hour of the day around which ``weights`` lie, and how closely: 1 if they are all at
    that hour, 0 if they are even over the day. The mean is that of points on a clock face."""
    total = float(weights.sum())
    if not total > 0:
        return math.nan, 0.0
    point = complex((weights * np.exp(2j * math.pi * hour / 24)).sum()) / total
    return on_clock(point), abs(point)


def hours_between(later: float, earlier: float) -> float:
    """``later`` minus ``earlier`` on a clock of 24 hours, from -12 to 12."""
    return (later - earlier + 12) % 24 - 12
