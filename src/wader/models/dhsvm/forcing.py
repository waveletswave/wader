"""The weather that DHSVM gets: which stations it uses, and what it reads from their files.

DHSVM takes its weather from text files, one for each station. The INPUT either lists the
stations (``InitStations``, InitMetSources.c:120-222) or names a folder with a file for each
point of a grid (``Gridded Met data = TRUE``; ``InitGridMet``, :230-398, see ``met``). Either way
a station becomes a cell of the grid, and with ``Outside = FALSE`` one that lies beside the grid is
left out without a warning (:194-202). DHSVM opens the file of every station, those left out
included, and keeps it open.

A file holds one record after another: a date and then numbers in a fixed order, read with
``fscanf`` (``ReadMetRecord``, ReadMetRecord.c:30-152). In each time step DHSVM reads on until it
finds the record with the time at which the step begins. It never looks back, and it passes over
the records in between without a word. A file that ends first stops it.

``Forcing`` reads the files one at a time and keeps a summary of each (``Series``), because a
gridded forcing of many years does not fit into memory.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from wader.core.rules import InputProblem, NotApplicable
from wader.models.dhsvm.config import c_float, c_int, scan_seconds
from wader.models.dhsvm.met import (
    MetPoint,
    c_round,
    dhsvm_file_name,
    locate_met_files,
    read_name,
)
from wader.models.dhsvm.sun import Sun, sun

if TYPE_CHECKING:
    from wader.models.dhsvm.case import DhsvmCase

MET = "METEOROLOGY"
TEMPERATURE, WIND, HUMIDITY = "air temperature", "wind speed", "relative humidity"
SHORTWAVE, LONGWAVE, RAIN = "shortwave", "longwave", "precipitation"
EXIT_51 = "DHSVM stops ('Key not found or invalid entry', exit 51)"
STEFAN_BOLTZMANN = 5.6696e-8  # W/m2/K4, constants.h:52
# The place of DHSVM's sun: entries of [AREA], and how many degrees from 0 there can be
FARTHEST = {"Center Latitude": 90, "Center Longitude": 360, "Time Zone Meridian": 360}
_EPOCH = datetime(1970, 1, 1)
_SPACE = rb"[ \t\n\v\f\r]*"
_WORD = re.compile(_SPACE + rb"([^ \t\n\v\f\r]+)")
# What fscanf("%f") of the GNU C library takes. It does without the digits of an exponent, so "1e+"
# is 1, but "0x" and "infi" are the beginning of something and no numbers.
_NUMBER = re.compile(
    _SPACE + rb"([+-]?(?:0x(?:[0-9a-f]+\.?[0-9a-f]*|\.[0-9a-f]+)(?:p[+-]?[0-9]*)?"
             rb"|(?!0x)(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]*)?"
             rb"|inf(?:inity|(?!i))|nan))", re.IGNORECASE)


def _number(text: bytes) -> float:
    """The value of a match of ``_NUMBER``."""
    if b"x" in text or b"X" in text:
        return float.fromhex(re.sub(rb"(?i)p[+-]?$", b"", text).decode())
    return float(re.sub(rb"(?i)e[+-]?$", b"", text))


@dataclass(frozen=True)
class Station:
    """A station with its place on the grid."""

    number: int  # as in the INPUT, from 1; for gridded forcing the place in the folder
    name: str
    row: int  # Loc.N (InitMetSources.c:182, 334)
    col: int  # Loc.E (:183, 335)
    elevation: float  # m; for gridded forcing that of the DEM (InitInterpolationWeights.c:36-38)
    path: Path
    listed: bool = True  # by the INPUT, and not found in a folder

    def __str__(self) -> str:
        return f"{self.number} ({self.name})" if self.listed else self.name


@dataclass(frozen=True)
class Entry:
    """Something in the INPUT on which DHSVM stops."""

    entry: str
    problem: str
    station: int = 0


@dataclass
class Steps:
    """The time steps of a run: the times at which they begin."""

    start: datetime
    seconds: int
    count: int

    @property
    def hours(self) -> float:
        return self.seconds / 3600

    def time(self, k: int) -> datetime:
        return self.start + timedelta(seconds=k * self.seconds)

    @cached_property
    def clock(self) -> np.ndarray:
        """Seconds since 1970 at which each step begins."""
        return _seconds(self.start) + self.seconds * np.arange(self.count, dtype=np.int64)


@dataclass
class Series:
    """What DHSVM reads from the file of a station, in the steps of the run."""

    station: Station
    records: int = 0  # in the file, up to the first that cannot be read
    first: datetime | None = None  # time of the first record and of the last
    last: datetime | None = None
    used: int = 0  # steps that get a record
    stop: str = ""  # why DHSVM stops, "" if every step gets a record
    kind: str = ""  # that in a word: file, date, numbers, cut, empty, order, end, begin or gap
    skipped: int = 0  # records passed over between the first step and the last
    skipped_rain: float = 0.0  # m
    spacing: float = 0.0  # hours between two records, the most frequent
    low: dict[str, float] = field(default_factory=dict)  # of the records used, by column
    high: dict[str, float] = field(default_factory=dict)
    total: dict[str, float] = field(default_factory=dict)
    when: dict[tuple[str, str], int] = field(default_factory=dict)  # step of "low" and "high"
    broken: dict[str, int] = field(default_factory=dict)  # numbers that are not finite
    warmth: float = 0.0  # sum of the longwave a black body has at the air temperature, W/m2
    bright: float = 0.0  # sum of the shortwave within DHSVM's limits, W/m2
    dark: float = 0.0  # the part of it in steps without DHSVM's sun
    endless: float = 0.0  # the part of "dark" on days on which the sun does not set
    light: complex = 0j  # the same sum as points on a clock face, by the true sun
    monthly: np.ndarray = field(  # "light" and "bright" in each calendar month, (2, 12)
        default_factory=lambda: np.zeros((2, 12), dtype=complex))
    heat: complex = 0j  # the sum of the air temperature above its mean, in the same way


_FAR = ("more than 2,147,483,647 cells from the grid; DHSVM stops ('Absolute value of number "
        "larger than MAX_INT', exit 16)")  # Round (Round.c:30-33)


def _cell(place: float) -> int:
    """``Round`` (Round.c). For a coordinate of nan, which DHSVM takes, it gives the smallest
    integer on the usual processors, so that station lies beside the grid."""
    return -2**31 if math.isnan(place) else c_round(place)


def _seconds(when: datetime) -> int:
    return int((when - _EPOCH).total_seconds())


@lru_cache(maxsize=1 << 20)
def _date(word: bytes) -> int | None:
    """Seconds since 1970 of a date as DHSVM reads it, or None if it rejects it. A zero byte ends
    the text for DHSVM."""
    return scan_seconds(word.split(b"\0")[0].decode("latin-1"))


def _time(seconds: int) -> datetime:
    """The time in the files of a forcing; a year that Python does not have becomes its first
    or last."""
    try:
        return _EPOCH + timedelta(seconds=int(seconds))
    except OverflowError:
        return datetime.min if seconds < 0 else datetime.max


def show(when: datetime) -> str:
    return f"{when:%m/%d/%Y-%H}" + (f":{when:%M}" if when.minute else "")


class Forcing:
    """The stations of a setup and their files, as DHSVM uses them."""

    def __init__(self, case: DhsvmCase) -> None:
        self.case = case

    # ------------------------------------------------------------- options
    @cached_property
    def gridded(self) -> bool:
        return self.case.flag("Gridded Met data")

    @cached_property
    def outside(self) -> bool:
        """Whether DHSVM uses stations beside the grid."""
        return self.case.flag("Outside")

    def require_stations(self) -> None:
        if self.case.flag("MM5"):
            raise NotApplicable("DHSVM takes its weather from MM5 maps here, which wader does "
                                "not read")
        if self.case.option("Wind Source")[:5] == "MODEL":
            raise NotApplicable("DHSVM takes the wind from a wind model here, which wader does "
                                "not read")

    @cached_property
    def columns(self) -> tuple[str, ...]:
        """The numbers of a record after its date, in order (ReadMetRecord.c:38-59, 84-151)."""
        names = [TEMPERATURE, WIND, HUMIDITY, SHORTWAVE, LONGWAVE]
        if self.case.flag("Sensible Heat Flux"):
            names += [f"soil temperature {i + 1}" for i in range(max(self.case.soil_layers))]
        if self.case.option("Precipitation Source")[:7] != "RADAR":
            names.append(RAIN)
        if self.case.flag("Precipitation Separation"):
            names += ["rain", "snow"]
        if self.case.option("Precipitation lapse rate")[:8] == "VARIABLE":
            names.append("precipitation lapse rate")
        if self.case.option("Temperature lapse rate")[:8] == "VARIABLE":
            names.append("temperature lapse rate")
        return tuple(names)

    @cached_property
    def steps(self) -> Steps:
        """The steps from Model Start to Model End, that at Model End included
        (MainDHSVM.c:266-267)."""
        try:
            start, end = self.case.period
            seconds = 86400 // self.case.steps_per_day
        except InputProblem as exc:
            raise NotApplicable("the run has no time steps (see DHSVM-CFG-002)") from exc
        if end < start:
            raise NotApplicable("Model End lies before Model Start (see DHSVM-CFG-002)")
        if (_seconds(start) - _seconds(datetime(start.year, start.month, start.day))) % seconds:
            raise NotApplicable("Model Start is not the start of a step (see DHSVM-CFG-002)")
        return Steps(start, seconds, int((end - start).total_seconds()) // seconds + 1)

    @cached_property
    def place(self) -> dict[str, float | None]:
        """Where the sun of DHSVM shines: entries of [AREA], None for one that is not a number,
        on which DHSVM stops (InitConstants.c:466-477)."""
        return {key: c_float(self.case.config.get("AREA", key, "") or "") for key in FARTHEST}

    @cached_property
    def sun(self) -> Sun | None:
        """The sun in every step, or None if its place is not one on the earth."""
        place, s = self.place, self.steps
        if any(v is None or not abs(v) <= FARTHEST[key] for key, v in place.items()):
            return None
        return sun(np.datetime64(s.start, "s") + s.seconds * np.arange(s.count), s.hours,
                   *place.values())

    @cached_property
    def months(self) -> np.ndarray:
        """The calendar month of every step, 0 to 11."""
        months = self.steps.clock.astype("datetime64[s]").astype("datetime64[M]")
        return months.astype(np.int64) % 12

    @cached_property
    def daily(self) -> np.ndarray:
        """The light of all stations on each day of the run, as points on a clock face by the true
        sun. Filled while the files are read."""
        return np.zeros(self.steps.clock[-1] // 86400 - self.steps.clock[0] // 86400 + 1,
                        dtype=complex)

    def by_day(self, light: np.ndarray) -> np.ndarray:
        """The sums of some light in the first steps for each day of the run, in the same way."""
        days = self.steps.clock[: len(light)] // 86400 - self.steps.clock[0] // 86400
        point = light * np.exp(2j * math.pi * self.sun.hour[: len(light)] / 24)
        x, y = (np.bincount(days, v, len(self.daily)) for v in (point.real, point.imag))
        return x + 1j * y

    def in_months(self, light: np.ndarray) -> np.ndarray:
        """The sums of some light in the first steps, by calendar month: as points on a clock face
        by the true sun, and below them the plain sums."""
        months = self.months[: len(light)]
        point = light * np.exp(2j * math.pi * self.sun.hour[: len(light)] / 24)
        x, y, plain = (np.bincount(months, v, 12) for v in (point.real, point.imag, light))
        return np.array([x + 1j * y, plain])

    # ------------------------------------------------------------ stations
    def _numbers(self, key: str, convert, kind: str) -> tuple[float | None, list[Entry]]:
        text = self.case.config.get(MET, key, "") or ""
        value = convert(text)
        if value is None:
            what = f"= {text!r} is not {kind}" if text else "is missing or empty"
            return None, [Entry(key, f"{what}; {EXIT_51}")]
        return value, []

    @cached_property
    def _listed(self) -> tuple[list[Station], list[Entry]]:
        """The stations of the INPUT, and the entries on which DHSVM stops."""
        count, problems = self._numbers("Number of Stations", c_int, "an integer")
        if count is None:
            return [], problems
        if count <= 0:
            return [], [Entry("Number of Stations", f"is {count}; DHSVM stops ('No met locations "
                              "specified in file', exit 6)")]
        g, out = self.case.grid, []
        for i in range(1, int(count) + 1):
            name = self.case.config.get(MET, f"Station Name {i}", "") or ""
            file = self.case.config.get(MET, f"Station File {i}", "") or ""
            place, wrong = [], [(key, f"is missing or empty; {EXIT_51}") for key, text in
                                (("Station Name", name), ("Station File", file)) if not text]
            for key in ("North Coordinate", "East Coordinate", "Elevation"):
                value, problem = self._numbers(f"{key} {i}", c_float, "a number")
                wrong += [(key, p.problem) for p in problem]
                place.append(math.nan if value is None else float(np.float32(value)))
            north, east, elevation = place
            row, col = ((g.north - 0.5 * g.cellsize - north) / g.cellsize,
                        (east - (g.west + 0.5 * g.cellsize)) / g.cellsize)
            wrong += [(key, f"= {self.case.config.get(MET, f'{key} {i}')!r}, {_FAR}")
                      for key, cell in (("North Coordinate", row), ("East Coordinate", col))
                      if abs(cell) > 2**31 - 1]
            problems += [Entry(key, problem, i) for key, problem in wrong]
            if not wrong:
                out.append(Station(i, name, _cell(row), _cell(col), elevation,
                                   self.case.start_path(file)))
        return out, problems

    @cached_property
    def problems(self) -> list[Entry]:
        """What makes DHSVM stop before it has its stations, apart from their files."""
        if not self.gridded:
            return self._listed[1]
        keys = [("Number of Grids", c_int, "an integer"), ("GRID_DECIMAL", c_int, "an integer"),
                ("UTM Zone", c_int, "an integer")]
        if self.outside:
            keys += [(f"Extreme {side}", c_float, "a number")
                     for side in ("North Lat", "South Lat", "East Lon", "West Lon")]
        out = [p for key in keys for p in self._numbers(*key)[1]]
        return out + [Entry(key, f"is missing or empty; {EXIT_51}")
                      for key in ("Met File Path", "File Prefix")
                      if not self.case.config.get(MET, key, "")]

    @cached_property
    def folder(self) -> tuple[str, str, int]:
        """Gridded forcing: the path and the prefix, which DHSVM puts in front of the
        coordinates as they are written, and the digits after the decimal point."""
        c = self.case.config
        return (c.get(MET, "Met File Path", "") or "", c.get(MET, "File Prefix", "") or "",
                c_int(c.get(MET, "GRID_DECIMAL", "") or "") or 0)

    @cached_property
    def names(self) -> list[str]:
        """Gridded forcing: what the folder holds (InitMetSources.c:320-325)."""
        path = self.case.start_path(self.folder[0])
        return sorted(p.name for p in path.iterdir()) if path.is_dir() else []

    @cached_property
    def points(self) -> list[MetPoint]:
        """Gridded forcing: the files of the folder whose names hold coordinates."""
        g = self.case.grid
        zone, _ = self._numbers("UTM Zone", c_int, "an integer")
        return locate_met_files(self.names, self.folder[1], int(zone or 0), g.north, g.west,
                                g.cellsize, g.nrows, g.ncols, self.case.mask)

    @cached_property
    def strangers(self) -> list[str]:
        """Gridded forcing: entries of the folder whose names hold no coordinates."""
        return [n for n in self.names if read_name(n, self.folder[1]) is None]

    @cached_property
    def missing(self) -> list[MetPoint]:
        """Gridded forcing: points in the basin whose file DHSVM looks for in vain, because it
        makes the name anew from the coordinates (InitMetSources.c:350-355)."""
        return [p for p in self.points if p.in_basin and not self._file(p).is_file()]

    def _file(self, p: MetPoint) -> Path:
        path, prefix, decimals = self.folder
        return self.case.start_path(path + dhsvm_file_name(prefix, p.lat, p.lon, decimals))

    @cached_property
    def stations(self) -> list[Station]:
        """The stations that DHSVM considers: those of the INPUT, or the points of the folder
        that lie in the basin and have a file."""
        self.require_stations()
        if not self.gridded:
            return self._listed[0]
        if self.outside:
            return []  # this branch of InitGridMet finds no file (InitMetSources.c:361-368)
        dem, lost = self.case.dem, set(self.missing)
        return [Station(k, p.name, p.row, p.col, float(np.float32(dem[p.row, p.col])),
                        self._file(p), listed=False)
                for k, p in enumerate((p for p in self.points if p.in_basin and p not in lost), 1)]

    def on_grid(self, s: Station) -> bool:
        return 0 <= s.row < self.case.grid.nrows and 0 <= s.col < self.case.grid.ncols

    @cached_property
    def used(self) -> list[Station]:
        """The stations whose weather DHSVM uses."""
        return [s for s in self.stations if self.outside or self.on_grid(s)]

    def require_used(self) -> list[Station]:
        """The stations in use, for the rules on what their files hold."""
        self.require_stations()
        if self.problems or not self.used:
            raise NotApplicable("DHSVM gets no weather from a station (see DHSVM-MET-001)")
        return self.used

    def require_records(self) -> list[Series]:
        """The stations whose numbers DHSVM reads as they are meant, for the rules on these."""
        self.require_used()
        opened = [s for s in self.series if s.kind != "file"]
        if not opened:
            raise NotApplicable("DHSVM cannot open the files of the stations (see "
                                "DHSVM-MET-001)")
        # with a number too few or too many in a record, the others stand for something else
        good = [s for s in opened if s.used and s.kind not in ("date", "numbers")]
        if not good:
            raise NotApplicable("DHSVM cannot read the files of the stations (see "
                                "DHSVM-MET-004)")
        return good

    @cached_property
    def warmth(self) -> tuple[float, float]:
        """The lowest and the highest air temperature that DHSVM reads, or 0 and 0."""
        try:
            known = [s for s in self.series if TEMPERATURE in s.low]
        except NotApplicable:  # without time steps no record is read
            known = []
        return (min((s.low[TEMPERATURE] for s in known), default=0.0),
                max((s.high[TEMPERATURE] for s in known), default=0.0))

    # ------------------------------------------------------------- records
    @cached_property
    def series(self) -> list[Series]:
        """What DHSVM reads for each station in use."""
        return [self._read(s) for s in self.require_used()]

    def _read(self, station: Station) -> Series:
        out = Series(station)
        try:
            data = station.path.read_bytes()
        except OSError as exc:
            out.stop, out.kind = f"cannot be opened ({exc.strerror})", "file"
            return out
        times, numbers, stop, kind = parse_records(data, len(self.columns))
        out.records = len(times)
        if len(times):
            out.first, out.last = _time(times[0]), _time(times[-1])
        wanted = self.steps.clock
        places = _follow(times, wanted)
        out.used = len(places)
        if len(places) < len(wanted):
            out.stop, out.kind = (stop, kind) if stop else self._no_record(out, times)
            if kind == "cut" and _date(data.split()[-1]) == wanted[len(places)]:
                out.kind = "numbers"  # DHSVM has the date that it wants, and misses its numbers
        if len(places) > 1:
            between = np.ones(places[-1] - places[0] + 1, dtype=bool)
            between[places - places[0]] = False
            out.skipped = int(between.sum())
            if out.skipped and RAIN in self.columns:
                rain = numbers[places[0]:places[-1] + 1, self.columns.index(RAIN)]
                out.skipped_rain = float(np.nansum(rain[between], dtype=np.float64))
        if len(times) > 1:
            gaps = Counter(np.diff(times).tolist())
            out.spacing = gaps.most_common(1)[0][0] / 3600
        self._measure(out, numbers[places])
        return out

    def _no_record(self, out: Series, times: np.ndarray) -> tuple[str, str]:
        """Why a step has no record: the file ends, begins later or leaves a time out."""
        wanted = self.steps.time(out.used)
        if not len(times):
            return "holds no record", "empty"
        if (times == _seconds(wanted)).any():
            return f"has its record of {show(wanted)} before that of an earlier time", "order"
        if wanted > out.last:
            return f"ends on {show(out.last)}, before the step of {show(wanted)}", "end"
        if wanted < out.first:
            return f"begins on {show(out.first)}, after the first step, {show(wanted)}", "begin"
        return f"has no record for {show(wanted)}", "gap"

    def _measure(self, out: Series, numbers: np.ndarray) -> None:
        """The summary of the records that DHSVM uses."""
        if not len(numbers):
            return
        for k, name in enumerate(self.columns):
            column = numbers[:, k].astype(np.float64)
            finite = np.isfinite(column)
            if not finite.all():
                out.broken[name] = int((~finite).sum())
                out.when[name, "broken"] = int(np.flatnonzero(~finite)[0])
                column = np.where(finite, column, np.nan)
            if finite.any():
                low, high = int(np.nanargmin(column)), int(np.nanargmax(column))
                out.low[name], out.high[name] = float(column[low]), float(column[high])
                out.when[name, "low"], out.when[name, "high"] = low, high
                out.total[name] = float(np.nansum(column))
        n = len(numbers)
        with np.errstate(over="ignore", invalid="ignore"):
            kelvin = numbers[:, 0].astype(np.float64) + 273.15
            out.warmth = float(np.nansum(STEFAN_BOLTZMANN * kelvin ** 4))
            light = np.nan_to_num(numbers[:, 3].astype(np.float64), posinf=0, neginf=0)
        light = np.clip(light, 0, 1380)  # ReadMetRecord.c:95-103
        out.bright = float(light.sum())
        if self.sun is None:
            return
        face = np.exp(2j * math.pi * self.sun.hour[:n] / 24)
        out.light = complex((light * face).sum())
        out.monthly = self.in_months(light)
        self.daily += self.by_day(light)
        dark = self.sun.dhsvm[:n] <= 0
        out.dark = float(light[dark].sum())
        out.endless = float(light[dark & self.sun.endless[:n]].sum())
        if TEMPERATURE in out.total and TEMPERATURE not in out.broken:
            warm = numbers[:, 0].astype(np.float64)
            out.heat = complex(((warm - warm.mean()) * face).sum())


def _follow(times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """The record that each step gets, for the steps up to the first that gets none. DHSVM
    reads on from the record of the step before (ReadMetRecord.c:64-69)."""
    if not len(times):
        return np.zeros(0, dtype=np.int64)
    if (np.diff(times) > 0).all():
        places = np.minimum(np.searchsorted(times, wanted), len(times) - 1)
        wrong = np.flatnonzero(times[places] != wanted)
        return places[: wrong[0]] if len(wrong) else places
    out, k = [], 0
    listed = times.tolist()
    for when in wanted.tolist():
        while k < len(listed) and listed[k] != when:
            k += 1
        if k == len(listed):
            break
        out.append(k)
        k += 1
    return np.array(out, dtype=np.int64)


def parse_records(data: bytes, width: int) -> tuple[np.ndarray, np.ndarray, str, str]:
    """The records of a station file with ``width`` numbers after each date: their times in
    seconds since 1970 and their numbers as C floats; and, if DHSVM cannot read the record after
    them, what is wrong with it, and whether its ``date`` or its ``numbers``, or that the file is
    ``cut`` off after a date."""
    words = data.split()
    count, rest = divmod(len(words), width + 1)
    # numpy would take 1_000 for a number, and pass over a zero byte
    if count and not rest and b"_" not in data and b"\0" not in data:
        table = np.array(words).reshape(count, width + 1)
        times = [_date(w) for w in table[:, 0].tolist()]
        if None not in times:
            try:
                with np.errstate(over="ignore"):
                    numbers = table[:, 1:].astype(np.float64).astype(np.float32)
                return np.array(times, dtype=np.int64), numbers, "", ""
            except ValueError:
                pass
    return _scan_records(data, width)


def _scan_records(data: bytes, width: int) -> tuple[np.ndarray, np.ndarray, str, str]:
    """``parse_records`` one number after another, as ``fscanf`` does it."""
    times: list[int] = []
    rows: list[list[float]] = []
    stop, kind, pos, last = "", "", 0, 0  # last: where the last good record begins
    while m := _WORD.match(data, pos):
        when = _date(m[1])
        if when is None:
            stop, kind = _fault(data, last, m.start(1), width, "a date (MM/DD/YYYY-HH)"), "date"
            break
        begin, pos, row = m.start(1), m.end(), []
        while len(row) < width and (m := _NUMBER.match(data, pos)):
            row.append(_number(m[1]))
            pos = m.end()
        if len(row) < width:
            if pos == len(data) and not row:  # DHSVM meets the end of the file with the date
                stop, kind = f"is cut off after a date in line {_line(data, begin)}", "cut"
            else:
                stop, kind = _fault(data, last, pos, width, "a number"), "numbers"
            break
        times.append(when)
        rows.append(row)
        last = begin
    with np.errstate(over="ignore"):
        numbers = np.array(rows, dtype=np.float64).reshape(-1, width).astype(np.float32)
    return np.array(times, dtype=np.int64), numbers, stop, kind


def _line(data: bytes, pos: int) -> int:
    return data.count(b"\n", 0, pos) + 1


def _fault(data: bytes, last: int, pos: int, width: int, wanted: str) -> str:
    """What DHSVM cannot read at ``pos``, after a good record that begins at ``last``. DHSVM does
    not look at the ends of lines, so a line with too few or too many numbers makes it fail in
    the next one. If there is such a line, it is the reason."""
    begin, end = data.rfind(b"\n", 0, last) + 1, data.find(b"\n", pos)
    lines = data[begin:end if end >= 0 else None].split(b"\n")
    for number, text in enumerate(lines, _line(data, begin)):
        words = text.split()
        if words and len(words) != width + 1 and _date(words[0]) is not None:
            there = len(words) - 1
            return (f"has {there} number{'s' * (there != 1)} after the date in line {number}, and "
                    f"DHSVM reads {width}")
    m = _WORD.match(data, pos)
    if m is None:
        return f"ends in line {_line(data, pos)} where DHSVM reads {wanted}"
    return (f"has {m[1].decode('latin-1')[:40]!r} in line {_line(data, m.start(1))} where DHSVM "
            f"reads {wanted}")
