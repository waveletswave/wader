"""EF5's control file, read as EF5 reads it.

``Config::ParseConfig`` (Config.cpp:42-304) takes the text apart, one character after another, and
the class of each section takes its entries (the ``*ConfigSection.cpp`` files). Both stop at the
first thing that they do not know, and EF5 ends with exit status 1 (EF5.cpp:21-23). Whatever goes
wrong after that, EF5 ends with exit status 0 (EF5.cpp:25, 52).

Some of it is not what one expects:

* A value ends at the first space, so a path cannot have one. It does not end at a tab or at a
  ``#`` (Config.cpp:252-276).
* A name in a section has to stand further up in the file: a task comes after its basin, a basin
  after its gauges (e.g. BasinConfigSection.cpp:15-20).
* Text that is no number is read as 0 (atof), and a time as far as it looks like one:
  ``2017-04-01`` becomes 00:01 on 4 December 2016 (TimeVar.cpp:31-52).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

LONGEST = 255  # characters of a name or a value: CONFIG_MAX_LEN less the closing zero (Defines.h:6)

# Models.tbl: the parameters of each model, in the order in which EF5 keeps them
WATER = {
    "hp": ("precip", "split"),
    "crest": ("wm", "b", "im", "ke", "fc", "iwu"),
    "crestphys": ("wm", "b", "im", "ke", "fc", "ksoil", "iwu", "igw", "hmaxaq", "gwc", "gwe"),
    "hymod": ("huz", "b", "alp", "nq", "kq", "ks", "xcuz", "xq", "xs", "precip"),
    "sac": ("uztwm", "uzfwm", "uzk", "pctim", "adimp", "riva", "zperc", "rexp", "lztwm", "lzfsm",
            "lzfpm", "lzsk", "lzpk", "pfree", "side", "rserv", "uztwc", "uzfwc", "adimc", "lztwc",
            "lzfsc", "lzfpc"),
}
ROUTING = {
    "lr": ("coem", "river", "under", "leako", "leaki", "th", "iso", "isu"),
    "kw": ("under", "leaki", "th", "isu", "alpha", "beta", "alpha0"),
}
SNOW = {"snow17": ("uadj", "mbase", "mfmax", "mfmin", "tipm", "nmf", "plwhc", "scf")}
INUNDATION = {"simpleinundation": ("alpha", "beta"), "vcinundation": ("alpha", "beta")}
PARAMETERS = {**WATER, **ROUTING, **SNOW, **INUNDATION}

STYLES = ("simu", "simu_rp", "cali_ars", "cali_dream", "clip_basin", "clip_gauge", "make_basic",
          "basin_avg")  # Model.cpp:3-6
OBJECTIVES = ("nsce", "lognsce", "cc", "sse", "kge")  # ObjectiveFunc.cpp:6
PRECIP_TYPES = ("asc", "mrms", "trmmrt", "trmmv7", "bif", "tif")  # PrecipType.cpp:4-6
PET_TYPES = ("asc", "bif", "tif")  # PETType.cpp:4-8
TEMP_TYPES = ("asc", "tif")  # TempType.cpp:4-7
OUTPUT_GRIDS = (  # GriddedOutput.cpp:6-29
    "none", "streamflow", "soilmoisture", "returnperiod", "precip", "pet", "maxstreamflow",
    "maxsoilmoisture", "maxreturnperiod", "snowwater", "maxsnowwater", "temperature", "inundation",
    "unitstreamflow", "maxunitstreamflow", "thresholdexceedance", "maxthresholdexceedance",
    "maxthresholdexceedancep", "precipaccum", "runoff", "groundwater", "subrunoff")


class Rejected(Exception):
    """EF5 stops while it reads the control file, with exit status 1."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line, self.message = line, message


# ------------------------------------------------------------------------------- C
_SPACE = r"[ \t\n\v\f\r]*"
_FLOAT = re.compile(
    _SPACE + r"([+-]?(?:0x(?:[0-9a-f]+\.?[0-9a-f]*|\.[0-9a-f]+)(?:p[+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?|inf(?:inity)?|nan))", re.IGNORECASE)
_INT = re.compile(_SPACE + r"([+-]?[0-9]+)")


def atof(text: str) -> float:
    """The number at the start of a text, and 0 if there is none (atof)."""
    m = _FLOAT.match(text)
    if not m:
        return 0.0
    return float.fromhex(m[1]) if "x" in m[1].lower() else float(m[1])


def atoi(text: str) -> int:
    """``(int)strtol(text, NULL, 10)``, which is atoi."""
    m = _INT.match(text)
    long = min(max(int(m[1]), -(2**63)), 2**63 - 1) if m else 0
    return (long + 2**31) % 2**32 - 2**31


def single(number: float) -> np.float32:
    with np.errstate(over="ignore"):
        return np.float32(number)


def lower(text: str) -> str:
    """tolower on each byte, which leaves all but the letters of ASCII alone."""
    return text.encode("latin-1").lower().decode("latin-1")


# ---------------------------------------------------------------------------- time
_SECONDS = {"y": 31_536_000, "m": 2_592_000, "d": 86_400, "h": 3_600, "u": 60, "s": 1}
_WORDS = {"y": "year", "m": "month", "d": "day", "h": "hour", "u": "minute", "s": "second"}
_ERA = 146_097  # days in 400 years, after which the calendar repeats


@dataclass(frozen=True)
class Step:
    """A length of time (TimeUnit.cpp): ``u`` is a minute, and ``m`` a month."""

    count: int
    unit: str

    @classmethod
    def read(cls, text: str) -> Step | None:
        """``ParseUnit`` (TimeUnit.cpp:22-63). A letter alone stands for one."""
        m = re.fullmatch(r"([0-9]*)([ymdhus])", text, re.IGNORECASE)
        return cls(atoi(m[1]) if m[1] else 1, m[2].lower()) if m else None

    @property
    def seconds(self) -> int:
        """What EF5 computes with: 30 days for a month (TimeUnit.cpp:12-14)."""
        return self.count * _SECONDS[self.unit]

    def after(self, when: int) -> int:
        """``TimeVar::Increment`` (TimeVar.cpp:224-255): by the calendar for months and years."""
        if self.unit not in "ym":
            return when + self.seconds
        year, month, day = civil(when // 86_400)
        years, months = (self.count, 0) if self.unit == "y" else (0, self.count)
        return days(year + years, month + months, day) * 86_400 + when % 86_400

    def __str__(self) -> str:
        return f"{self.count} {_WORDS[self.unit]}{'s' * (self.count != 1)}"


def days(year: int, month: int, day: int) -> int:
    """Days since 1970-01-01. Like timegm it takes a month 0 or 13, or a day 31 in April."""
    year, month = year + (month - 1) // 12, (month - 1) % 12 + 1
    eras = year // 400 - 1
    return date(year - 400 * eras, month, 1).toordinal() + eras * _ERA - 719_163 + day - 1


def civil(day: int) -> tuple[int, int, int]:
    """Year, month and day of a day since 1970-01-01."""
    eras, rest = divmod(day + 719_163 - 1, _ERA)
    d = date.fromordinal(rest + 1)
    return d.year + 400 * eras, d.month, d.day


def scan_time(text: str) -> int | None:
    """``TimeVar::LoadTime`` (TimeVar.cpp:18-59): what sscanf finds of a year in four characters
    and of month, day, hour, minute and second in two each, as seconds since 1970 (UTC)."""
    found, at = [], 0
    for width in (4, 2, 2, 2, 2, 2):
        m = re.compile(_SPACE + rf"([+-][0-9]{{1,{width - 1}}}|[0-9]{{1,{width}}})").match(text, at)
        if not m:
            break
        found.append(int(m[1]))
        at = m.end()
    if not found:
        return None
    year, month, day, hour, minute, second = found + [1, 1, 0, 0, 0][len(found) - 1:]
    return days(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second


def say_time(when: int) -> str:
    """As in EF5's log: ``2017-04-01 05:00``."""
    (year, month, day), rest = civil(when // 86_400), when % 86_400
    said = f"{year:04d}-{month:02d}-{day:02d} {rest // 3_600:02d}:{rest // 60 % 60:02d}"
    return said + (f":{rest % 60:02d}" if rest % 60 else "")


_PARTS = (("YYYY", 4), ("MM", 2), ("DD", 2), ("HH", 2), ("UU", 2), ("SS", 2))


@dataclass(frozen=True)
class DatedName:
    """A file name with the time in it (DatedName.cpp). EF5 looks for each part once, from the
    start of the name, and writes the time over it."""

    text: str
    places: tuple[int, ...]  # of year, month, day, hour, minute and second; -1: not written

    @classmethod
    def read(cls, text: str, needed: str | None = None) -> DatedName | None:
        """``ProcessName`` with the unit of ``FREQ``, which needs all parts down to that unit and
        leaves the smaller ones as they stand, or ``ProcessNameLoose`` without it, which takes
        those that it finds (DatedName.cpp:19-51)."""
        places = [text.find(part) for part, _ in _PARTS]
        if needed is not None:
            last = "ymdhus".index(needed)
            if min(places[: last + 1]) < 0:
                return None
            places[last + 1:] = [-1] * (5 - last)
        return cls(text, tuple(places))

    def at(self, when: int) -> str:
        """``UpdateName`` (DatedName.cpp:53-69)."""
        (year, month, day), rest = civil(when // 86_400), when % 86_400
        numbers = (year, month, day, rest // 3_600, rest // 60 % 60, rest % 60)
        name = self.text
        for place, number, (_, width) in zip(self.places, numbers, _PARTS, strict=True):
            if place >= 0:
                name = name[:place] + f"{number:0{width}d}"[:width] + name[place + width:]
        return name


# ---------------------------------------------------------------------------- text
@dataclass(frozen=True)
class Header:
    kind: str
    name: str
    line: int
    end: int  # where the text after it begins


@dataclass(frozen=True)
class Entry:
    key: str
    value: str
    line: int
    start: int  # of the value in the text
    end: int


def _c_text(text: str) -> str:
    return text.partition("\0")[0]


def scan(text: str) -> Iterator[Header | Entry]:
    """The section headers and entries of a control file in their order, as
    ``Config::ParseConfig`` finds them (Config.cpp:85-294)."""
    i, n, line, inside = 0, len(text), 1, False
    while i < n:
        ch = text[i]
        if ch == "#" or text.startswith("//", i):
            i = text.find("\n", i)
            if i < 0:
                return
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:  # EF5 takes the rest of the file for a comment
                return
            line, i = line + text.count("\n", i, end), end + 2
        elif ch in "\n \t\r":
            line, i = line + (ch == "\n"), i + 1
        elif ch == "[":
            header = _header(text, i + 1, line)
            if header is None:  # the file ends before the bracket is closed
                return
            yield header
            i, inside = header.end, True
        elif not inside:
            raise Rejected(line, "there is a key outside of a section")
        else:
            entry = _entry(text, i, line)
            if entry is None:  # a last line without "=" and without a line break is ignored
                return
            yield entry
            i = entry.end + 1
            line += text[entry.end: i] == "\n"


def _header(text: str, i: int, line: int) -> Header | None:
    parts = ["", ""]
    for k, stops in enumerate((" ]", "]")):
        while True:
            if i == len(text):
                return None
            ch = text[i]
            i += 1
            if ch in stops:
                break
            if ch == "\n":
                raise Rejected(line, "a line ends inside the header of a section")
            if k == 1 and ch == "\r":
                continue
            parts[k] += ch
            if len(parts[k]) > LONGEST:
                raise Rejected(line, f"the header of a section is longer than {LONGEST} characters")
        if ch == "]":
            break
    return Header(_c_text(parts[0]), _c_text(parts[1]), line, i)


def _entry(text: str, i: int, line: int) -> Entry | None:
    ends = re.compile("[=\n]").search(text, i + 1)  # the first character is always of the key
    key = text[i: ends.start() if ends else len(text)]
    if len(key) > LONGEST:
        raise Rejected(line, f"a key is longer than {LONGEST} characters")
    if ends is None:
        return None
    if ends[0] == "\n":
        raise Rejected(line, f"there is no '=' after {key.strip()!r}")
    start = ends.end()
    stop = re.compile("[ \n\r]").search(text, start)
    end = stop.start() if stop else len(text)
    if end - start > LONGEST:
        raise Rejected(line, f"the value of {key!r} is longer than {LONGEST} characters")
    return Entry(_c_text(key), _c_text(text[start:end]), line, start, end)


# ------------------------------------------------------------------- what it says
@dataclass
class Basic:
    dem: str
    ddm: str  # drainage directions
    fam: str  # flow accumulation
    projection: str  # "geographic" or "laea"
    esri: bool  # ESRIDDM
    counts_itself: bool  # SELFFAM


@dataclass
class Forcing:
    kind: str  # "precip", "pet" or "temp"
    name: str
    line: int
    type: str = ""
    length: str = ""  # of UNIT, which EF5 never looks at again
    per: Step | None = None
    every: Step | None = None  # FREQ
    folder: str = ""  # LOC
    file: DatedName | None = None  # NAME
    temperature: bool = False  # PET from degC


@dataclass(eq=False)
class Gauge:
    name: str
    line: int
    lat: np.float32 | None = None
    lon: np.float32 | None = None
    column: int | None = None
    row: int | None = None
    area: np.float32 | None = None  # BASINAREA, km2
    upstream: bool = True  # CONTINUEUPSTREAM


@dataclass
class Basin:
    name: str
    line: int
    gauges: list[Gauge] = field(default_factory=list)


@dataclass(frozen=True)
class Number:
    value: np.float32
    text: str
    line: int


@dataclass
class ParameterSet:
    model: str  # one of PARAMETERS
    name: str
    line: int
    numbers: dict[Gauge, dict[str, Number]] = field(default_factory=dict)
    grids: dict[str, Entry] = field(default_factory=dict)


@dataclass
class Task:
    name: str
    line: int
    style: str = ""
    water: str = ""  # MODEL
    routing: str = ""
    snow: str = ""
    inundation: str = ""
    basin: Basin | None = None
    default: Gauge | None = None  # DEFAULTPARAMSGAUGE
    forcing: dict[str, Forcing] = field(default_factory=dict)  # by the key that names it
    sets: dict[str, ParameterSet] = field(default_factory=dict)  # by "water", "routing", ...
    step: Step | None = None
    step_long: Step | None = None  # TIMESTEP_LR
    begin: int | None = None
    begin_long: int | None = None
    warm_end: int | None = None
    end: int | None = None
    state_time: int | None = None
    paths: dict[str, str] = field(default_factory=dict)  # output, states, preload_file, ...

    @property
    def calibrates(self) -> bool:
        return self.style in ("cali_ars", "cali_dream")


# -------------------------------------------------------------------- the sections
class _Section:
    """Takes the entries of one section and says at its end whether something is missing."""

    def __init__(self, control: Control, header: Header) -> None:
        self.control, self.header, self.found = control, header, set()

    def take(self, entry: Entry, key: str) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        pass

    def need(self, *keys: str) -> None:
        for key in keys:
            if key not in self.found:
                raise Rejected(self.header.line,
                               f"[{self.header.kind} {self.header.name}] lacks {key.upper()}")

    def choose(self, entry: Entry, allowed: Iterable[str]) -> str:
        value = lower(entry.value)
        if value not in allowed:
            raise Rejected(entry.line, f"{entry.key}={entry.value} is not one of "
                                       f"{', '.join(allowed)}")
        self.found.add(lower(entry.key))
        return value

    def read(self, entry: Entry, how: Callable):
        value = how(entry.value)
        if value is None:
            raise Rejected(entry.line, f"EF5 cannot read {entry.key}={entry.value}")
        self.found.add(lower(entry.key))
        return value

    def look_up(self, entry: Entry, known: dict, what: str):
        value = known.get(lower(entry.value))
        if value is None:
            raise Rejected(entry.line, f"{entry.key}={entry.value}: there is no {what} of this "
                                       "name further up")
        self.found.add(lower(entry.key))
        return value

    def unknown(self, entry: Entry) -> None:
        raise Rejected(entry.line, f"[{self.header.kind} {self.header.name}] has no entry "
                                   f"{entry.key!r}")

    def choose_switch(self, entry: Entry) -> bool:
        return self.choose(entry, ("true", "false")) == "true"

    def choose_yes(self, entry: Entry) -> bool:
        return self.choose(entry, ("true", "yes", "false", "no")) in ("true", "yes")


class _Basic(_Section):  # BasicConfigSection.cpp:33-123
    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        self.values: dict = {}

    def take(self, entry: Entry, key: str) -> None:
        if key in ("dem", "ddm", "fam"):
            self.values[key] = entry.value
            self.found.add(key)
        elif key == "proj":
            self.values["projection"] = self.choose(entry, ("geographic", "laea"))
        elif key == "esriddm":
            self.values["esri"] = self.choose_switch(entry)
        elif key == "selffam":
            self.values["counts_itself"] = self.choose_switch(entry)
        elif key not in ("author", "copyright"):
            self.unknown(entry)

    def finish(self) -> None:
        self.need("dem", "ddm", "fam", "proj", "esriddm", "selffam")
        self.control.basic = Basic(**self.values)


def _unit(text: str) -> tuple[str, Step] | None:  # DistancePerTimeUnits.cpp:5-32
    length, _, per = lower(text).partition("/")
    step = Step.read(per)
    return (length, step) if length in ("m", "mm", "cm") and step else None


class _Forcing(_Section):  # Precip-, PET- and TempConfigSection.cpp
    KIND, TYPES = "", ()

    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        self.forcing = Forcing(self.KIND, header.name, header.line)
        control.forcing[self.KIND][header.name] = self.forcing

    def take(self, entry: Entry, key: str) -> None:
        f = self.forcing
        if key == "type":
            f.type = self.choose(entry, self.TYPES)
        elif key == "unit":
            self.take_unit(entry)
        elif key == "freq":
            f.every = self.read(entry, Step.read)
        elif key == "loc":
            f.folder = self.read(entry, str)
        elif key == "name":
            f.file = DatedName.read(self.read(entry, str))
        # an entry of another name is ignored

    def take_unit(self, entry: Entry) -> None:
        self.forcing.length, self.forcing.per = self.read(entry, _unit)

    def finish(self) -> None:
        self.need("type", "unit", "freq", "loc", "name")


class _Precip(_Forcing):
    KIND, TYPES = "precip", PRECIP_TYPES

    def finish(self) -> None:
        super().finish()
        f = self.forcing
        f.file = DatedName.read(f.file.text, f.every.unit)
        if f.file is None:
            raise Rejected(self.header.line, f"the NAME of [{self.header.kind} {f.name}] lacks a "
                                             f"part of the time down to the {_WORDS[f.every.unit]}")


class _Pet(_Forcing):
    KIND, TYPES = "pet", PET_TYPES

    def take_unit(self, entry: Entry) -> None:  # PETConfigSection.cpp:32-44
        if lower(entry.value) == "c":
            self.forcing.temperature = True
            self.found.add("unit")
        else:
            super().take_unit(entry)


class _Temp(_Forcing):
    KIND, TYPES = "temp", TEMP_TYPES

    def take_unit(self, entry: Entry) -> None:
        self.choose(entry, ("c",))


class _Gauge(_Section):  # GaugeConfigSection.cpp:53-132
    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        self.gauge = control.gauges[header.name] = Gauge(header.name, header.line)

    def take(self, entry: Entry, key: str) -> None:
        g = self.gauge
        if key in ("lat", "lon"):
            setattr(g, key, single(atof(entry.value)))
        elif key == "cellx":
            g.column = atoi(entry.value)
        elif key == "celly":
            g.row = atoi(entry.value)
        elif key == "basinarea":
            g.area = single(atof(entry.value))
        elif key in ("outputts", "wantda", "wantco"):
            self.choose_yes(entry)
        elif key == "continueupstream":
            g.upstream = self.choose_yes(entry)
        elif key != "obs":
            self.unknown(entry)

    def finish(self) -> None:
        g = self.gauge
        if g.lat is None and g.row is None:
            self.need("lat")
        if g.lon is None and g.column is None:
            self.need("lon")


class _Basin(_Section):  # BasinConfigSection.cpp:12-43
    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        self.basin = control.basins[header.name] = Basin(header.name, header.line)

    def take(self, entry: Entry, key: str) -> None:
        if key != "gauge":
            self.unknown(entry)
        gauge = self.look_up(entry, self.control.gauges, "gauge")
        if gauge in self.basin.gauges:
            raise Rejected(entry.line, f"gauge {gauge.name} is in the basin twice")
        self.basin.gauges.append(gauge)

    def finish(self) -> None:
        self.need("gauge")


class _Parameters(_Section):  # ParamSetConfigSection.cpp:22-119, and those for the other models
    def __init__(self, control: Control, header: Header, model: str) -> None:
        super().__init__(control, header)
        self.set = control.sets[model, header.name] = ParameterSet(model, header.name, header.line)
        self.gauge: Gauge | None = None
        self.numbers: dict[str, Number] = {}

    def take(self, entry: Entry, key: str) -> None:
        names = PARAMETERS[self.set.model]
        if key == "gauge":
            gauge = self.look_up(entry, self.control.gauges, "gauge")
            self.close()
            if gauge in self.set.numbers:
                raise Rejected(entry.line, f"gauge {gauge.name} has its parameters twice")
            self.gauge, self.numbers = gauge, {}
        elif key.endswith("_grid") and key[:-5] in names:
            self.set.grids[key[:-5]] = entry
        elif self.gauge is None:
            raise Rejected(entry.line, f"{entry.key} comes before the gauge that it is for")
        elif key not in names:
            self.unknown(entry)
        elif key in self.numbers:
            raise Rejected(entry.line, f"{entry.key} is given twice for gauge {self.gauge.name}")
        else:
            self.numbers[key] = Number(single(atof(entry.value)), entry.value, entry.line)

    def close(self) -> None:
        if self.gauge is None:
            return
        for name in PARAMETERS[self.set.model]:
            if name not in self.numbers:
                raise Rejected(self.header.line, f"[{self.header.kind} {self.header.name}] lacks "
                                                 f"{name.upper()} for gauge {self.gauge.name}")
        self.set.numbers[self.gauge] = self.numbers

    def finish(self) -> None:
        self.close()


class _Calibration(_Section):  # CaliParamConfigSection.cpp:42-145, and those of the other models
    SETTINGS = ("ars_topnum", "ars_critobjscore", "ars_convcriteria", "ars_burninnum",
                "dream_ndraw")

    def __init__(self, control: Control, header: Header, model: str) -> None:
        super().__init__(control, header)
        self.model, self.gauge, self.given = model, None, set()
        control.calibrations[model, header.name] = self

    def take(self, entry: Entry, key: str) -> None:
        if key == "gauge":
            self.gauge = self.look_up(entry, self.control.gauges, "gauge")
        elif self.model in WATER and key == "objective":
            self.choose(entry, OBJECTIVES)
        elif self.model in WATER and key in self.SETTINGS:
            pass
        elif self.gauge is None:
            raise Rejected(entry.line, f"{entry.key} comes before the gauge that it is for")
        elif key not in PARAMETERS[self.model]:
            self.unknown(entry)
        elif key in self.given:
            raise Rejected(entry.line, f"{entry.key} is given twice")
        elif not re.match(_FLOAT.pattern + "," + _FLOAT.pattern, entry.value, re.IGNORECASE):
            raise Rejected(entry.line, f"{entry.key} lacks its least and its greatest value")
        else:
            self.given.add(key)

    def finish(self) -> None:
        self.need("gauge", *["objective"] * (self.model in WATER))
        self.found |= self.given
        self.need(*PARAMETERS[self.model])


class _Task(_Section):  # TaskConfigSection.cpp:187-678
    SETS = {"param_set": ("water", "model"), "routing_param_set": ("routing", "routing"),
            "snow_param_set": ("snow", "snow"),
            "inundation_param_set": ("inundation", "inundation")}
    CALIBRATIONS = {"cali_param": ("water", "model"), "routing_cali_param": ("routing", "routing"),
                    "snow_cali_param": ("snow", "snow"),
                    "inundation_cali_param": ("inundation", "inundation")}
    FORCING = {"precip": "precip", "precipforecast": "precip", "pet": "pet", "temp": "temp",
               "tempforecast": "temp"}
    MODELS = {"model": ("water", WATER), "routing": ("routing", ROUTING), "snow": ("snow", SNOW),
              "inundation": ("inundation", INUNDATION)}
    STEPS = {"timestep": "step", "timestep_lr": "step_long"}
    TIMES = {"time_state": "state_time", "time_begin_lr": "begin_long", "time_warmend": "warm_end"}
    PERIODS = {"time_begin": "begin", "time_end": "end"}
    PATHS = ("output", "preload_file", "da_file", "co_file", "states", "rp_stdgrid", "rp_avggrid",
             "rp_csgrid", "action_grid", "minor_grid", "moderate_grid", "major_grid",
             "action_sd_grid", "minor_sd_grid", "moderate_sd_grid", "major_sd_grid")

    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        self.task = control.tasks[header.name] = Task(header.name, header.line)
        self.calibrations: dict[str, _Calibration] = {}

    def take(self, entry: Entry, key: str) -> None:
        t, c = self.task, self.control
        if key == "style":
            t.style = self.choose(entry, STYLES)
        elif key in self.MODELS:
            attribute, models = self.MODELS[key]
            setattr(t, attribute, self.choose(entry, models))
        elif key == "basin":
            t.basin = self.look_up(entry, c.basins, "basin")
        elif key == "defaultparamsgauge":
            t.default = self.look_up(entry, c.gauges, "gauge")
        elif key in self.FORCING:
            t.forcing[key] = self.look_up(entry, c.forcing[self.FORCING[key]], "forcing")
        elif key in self.SETS or key in self.CALIBRATIONS:
            attribute, first = (self.SETS | self.CALIBRATIONS)[key]
            if not getattr(t, attribute):
                raise Rejected(entry.line, f"{entry.key} comes before {first.upper()}")
            known = c.sets if key in self.SETS else c.calibrations
            found = self.look_up(entry, {n: s for (m, n), s in known.items()
                                         if m == getattr(t, attribute)}, "parameter set")
            (t.sets if key in self.SETS else self.calibrations)[attribute] = found
        elif key in self.PATHS:
            t.paths[key] = self.read(entry, str)
        elif key == "output_grids":
            for part in filter(None, lower(entry.value).split("|")):
                if part not in OUTPUT_GRIDS:
                    raise Rejected(entry.line, f"{part} is not one of {', '.join(OUTPUT_GRIDS)}")
        elif key in self.STEPS:
            setattr(t, self.STEPS[key], self.read(entry, Step.read))
        elif key in self.TIMES:
            setattr(t, self.TIMES[key], self.read(entry, scan_time))
        elif key in self.PERIODS:
            # several periods can stand here, and EF5 keeps the last (TaskConfigSection.cpp:438-453)
            for part in filter(None, entry.value.split("|")):
                when = scan_time(part)
                if when is None:
                    raise Rejected(entry.line, f"EF5 cannot read {entry.key}={entry.value}")
                setattr(t, self.PERIODS[key], when)
            self.found.add(key)
        else:
            self.unknown(entry)

    def finish(self) -> None:  # TaskConfigSection.cpp:574-678
        t = self.task
        self.need("style", "model", "basin", "precip", "pet", "output", "param_set")
        self.need(*["routing_param_set"] * bool(t.routing))
        self.need("timestep", "time_begin", "time_end")
        self.need(*["snow_param_set", "temp"] * bool(t.snow))
        self.need(*["inundation_param_set"] * bool(t.inundation))
        if t.calibrates:
            self.need("cali_param", "routing_cali_param", *["snow_cali_param"] * bool(t.snow))
            for calibration in self.calibrations.values():
                if calibration.model not in INUNDATION and (
                        calibration.gauge not in t.basin.gauges):
                    raise Rejected(self.header.line, f"gauge {calibration.gauge.name}, on which "
                                                     f"task {t.name} calibrates, is not in its "
                                                     "basin")
        if "time_warmend" not in self.found:
            t.warm_end = t.begin


class _Ensemble(_Section):  # EnsTaskConfigSection.cpp:19-54
    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        control.ensembles[header.name] = []

    def take(self, entry: Entry, key: str) -> None:
        if key == "style":
            self.choose(entry, STYLES)
        elif key == "task":
            task = self.look_up(entry, self.control.tasks, "task")
            self.control.ensembles[self.header.name].append(task)
        else:
            self.unknown(entry)

    def finish(self) -> None:
        self.need("task")


class _Execute(_Section):  # ExecuteConfigSection.cpp:12-45
    def __init__(self, control: Control, header: Header) -> None:
        super().__init__(control, header)
        control.runs = []  # a second [Execute] takes the place of the first

    def take(self, entry: Entry, key: str) -> None:
        if key == "task":
            self.control.runs.append(self.look_up(entry, self.control.tasks, "task"))
        elif key == "ensembletask":
            self.look_up(entry, self.control.ensembles, "ensemble task")
        else:
            self.unknown(entry)

    def finish(self) -> None:
        self.need("task")


_KINDS: dict[str, type[_Section]] = {
    "basic": _Basic, "precipforcing": _Precip, "petforcing": _Pet, "tempforcing": _Temp,
    "gauge": _Gauge, "basin": _Basin, "task": _Task, "ensembletask": _Ensemble,
    "execute": _Execute,
}


@dataclass
class Control:
    """A control file that EF5 accepts. ``Control.read`` raises ``Rejected`` for any other."""

    text: str
    basic: Basic | None = None
    forcing: dict[str, dict[str, Forcing]] = field(
        default_factory=lambda: {"precip": {}, "pet": {}, "temp": {}})
    gauges: dict[str, Gauge] = field(default_factory=dict)
    basins: dict[str, Basin] = field(default_factory=dict)
    sets: dict[tuple[str, str], ParameterSet] = field(default_factory=dict)
    calibrations: dict[tuple[str, str], _Calibration] = field(default_factory=dict)
    tasks: dict[str, Task] = field(default_factory=dict)
    ensembles: dict[str, list[Task]] = field(default_factory=dict)
    runs: list[Task] | None = None  # the tasks of [Execute]; None: there is no such section
    sections: list[tuple[Header, list[Entry]]] = field(default_factory=list)

    @classmethod
    def read(cls, text: str) -> Control:
        control, section = cls(text), None
        for found in scan(text):
            if isinstance(found, Entry):
                control.sections[-1][1].append(found)
                section.take(found, lower(found.key))
                continue
            if section is not None:
                section.finish()
            section = control._open(found)
            control.sections.append((section.header, []))
        if section is not None:
            section.finish()
        return control

    def _open(self, header: Header) -> _Section:
        """``Config::GetConfigSection`` (Config.cpp:306-509). Names are kept in small letters."""
        kind, name = lower(header.kind), lower(header.name)
        header = Header(header.kind, name, header.line, header.end)
        taken: dict = {
            "precipforcing": self.forcing["precip"], "petforcing": self.forcing["pet"],
            "tempforcing": self.forcing["temp"], "gauge": self.gauges, "basin": self.basins,
            "task": self.tasks, "ensembletask": self.ensembles}
        if kind in _KINDS:
            if name in taken.get(kind, ()):
                raise Rejected(header.line, f"there is a second section [{header.kind} {name}]")
            return _KINDS[kind](self, header)
        for suffix, make, known in (("paramset", _Parameters, self.sets),
                                    ("caliparams", _Calibration, self.calibrations)):
            model = kind.removesuffix(suffix)
            if model != kind and model in PARAMETERS:
                if (model, name) in known:
                    raise Rejected(header.line, f"there is a second section [{header.kind} {name}]")
                return make(self, header, model)
        raise Rejected(header.line, f"EF5 knows no section {header.kind!r}")

    # -------------------------------------------------------------------- editing
    def find(self, kind: str, name: str, key: str) -> list[Entry]:
        """The entries of this key in a section."""
        return [e for h, entries in self.sections for e in entries
                if (lower(h.kind), h.name, lower(e.key)) == (kind, name, key)]

    def with_values(self, changes: dict[Entry, str]) -> str:
        """The text with other values. All else stays, comments included."""
        text = self.text
        for entry, value in sorted(changes.items(), key=lambda c: -c[0].start):
            text = text[: entry.start] + value + text[entry.end:]
        return text


def file_name(text: str) -> Path:
    """The file that a value names: EF5 hands its bytes to the system as they stand."""
    return Path(os.fsdecode(text.encode("latin-1")))
