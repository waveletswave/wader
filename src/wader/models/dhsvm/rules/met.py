"""Rules on the weather that DHSVM gets from its stations (DHSVM-MET-*).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/). Percentages are the
change of the flow at the outlet of Chiwawa against PNNL's forcing given as 13 stations, over
the year from October 1970 without its first five days; the second number of a pair is that of
November to March.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable

import numpy as np

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    NotApplicable,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_float, c_int
from wader.models.dhsvm.forcing import (
    EXIT_51,
    HUMIDITY,
    LONGWAVE,
    RAIN,
    SHORTWAVE,
    TEMPERATURE,
    WIND,
    Entry,
    Forcing,
    Series,
    Station,
    show,
)
from wader.models.dhsvm.maps import constant_in_basin

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_forcing.py::"
CAP = 10  # stations in Finding.where
SHOWN = 3  # stations named in a message
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"


def _named(stations: Iterable[Station], of: int = 0) -> str:
    """``station 5 (s5)``, ``stations 1 (a), 2 (b), 3 (c) and 4 more``, or ``all 13 stations`` if
    the setup has no others."""
    listed = list(stations)
    if len(listed) == of > 1:
        return f"all {of} stations"
    if len(listed) > SHOWN + 1:
        return f"stations {', '.join(map(str, listed[:SHOWN]))} and {len(listed) - SHOWN} more"
    names = [str(s) for s in listed]
    return f"station {names[0]}" if len(names) == 1 else (
        f"stations {', '.join(names[:-1])} and {names[-1]}")


def _count(n: int, one: str, many: str = "") -> str:
    """``1 file``, ``3 files``."""
    return f"{n} {one if n == 1 else many or one + 's'}"


def _long(hours: float) -> str:
    return f"{hours:g} hour{'s' * (hours != 1)}"


def _where(stations: Iterable[Station]) -> dict:
    return {"stations": [s.name for s in stations][:CAP]}


# ------------------------------------------------------------------ MET-001
MET_001 = RuleInfo(
    id="DHSVM-MET-001",
    title="DHSVM finds its weather stations and uses all of them",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM turns the place of each station into a cell of the grid. With Outside = FALSE it "
        "leaves out a station beside the grid, and the only trace is a count in its log. If all "
        "of them lie beside it, as with north and east swapped or with coordinates in degrees, "
        "it runs to the end without any weather: no rain, no radiation and 0 degC in every "
        "step (L1). Gridded forcing is looked up in a folder. Another file in that folder makes "
        "DHSVM use the station before it once more, and `Number of Grids` below the number of "
        "files in use lets it write beyond its memory (L1). DHSVM stops if an entry or a file "
        "is missing, or if no file of the folder lies in the basin (L0)."
    ),
    evidence=(
        Evidence(
            "InitStations reads name, coordinates, elevation and file of each station (error "
            "51), opens the file (error 3) and leaves the station out if its cell is not on the "
            "grid and Outside is FALSE. The warning for that is commented out. Nothing tests "
            "whether a station is left; without one all weather stays at the 0 that "
            "MakeLocalMetData begins with. Round stops if the number of the cell is too large for "
            "an integer (error 16).",
            Status.VERIFIED_SOURCE,
            SRC + "InitMetSources.c:142-208; MakeLocalMetData.c:82-89, 125-148, 230-252; "
            "Round.c:30-33",
        ),
        Evidence(
            "Chiwawa with its forcing as 13 stations and their north and east coordinates "
            "swapped runs to the end with exit status 0 and the same warnings. In four days it "
            "has 0 mm of rain and evaporates 0 mm; with the right coordinates it has 1.4 and 5.7 "
            "mm.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_stations_beside_the_grid_give_no_weather (2026-12-27)",
        ),
        Evidence(
            "With Outside = TRUE a station whose cell lies in the row just south of the grid "
            "makes DHSVM read a row that its mask does not have when it lists the stations: the "
            "test asks for more than, not for at least, the number of rows. It crashes "
            "(SIGSEGV).",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitInterpolationWeights.c:67-80; " + RUNS
            + "test_a_station_just_south_of_the_grid_crashes (2026-12-27)",
        ),
        Evidence(
            "With INVDIST a weight is a whole number from 0 to 255. Where more than 510 stations "
            "are about equally far away all weights are 0, and DHSVM divides by their sum: 509 "
            "stations at one place run to the end, 510 stop with exit status 47 at a "
            "temperature of NaN.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CalcWeights.c:114-138; MakeLocalMetData.c:125-148; " + BY_HAND,
        ),
        Evidence(
            "InitGridMet takes the coordinates from the names of the files in the folder. It "
            "does not test whether a name has any, and then uses those of the entry before. A "
            "README in the folder of the 13 Chiwawa files gives 14 stations, one of them twice, "
            "and other rain; so do a hidden file, a folder and a copy with another ending. "
            "DHSVM ends with exit status 0.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitMetSources.c:320-358; " + RUNS
            + "test_dhsvm_runs_the_mutant[stray-forcing-file] (2026-12-27)",
        ),
        Evidence(
            "`Number of Grids` sets the size of the table of stations, which InitGridMet fills "
            "without a test. With 12, 5 or 1 for the 13 files of Chiwawa DHSVM had not left its "
            "start after a minute, and with 0 it crashed.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitMetSources.c:309-310, 331-357; " + BY_HAND,
        ),
        Evidence(
            "DHSVM makes the name of a file anew from its coordinates, with GRID_DECIMAL digits, "
            "and passes over a file that it does not find so. It stops if none is left, exit "
            "status 69: with GRID_DECIMAL 4 for names with 5 digits, with a path without a "
            "slash at its end, or with another UTM Zone. With Outside = TRUE it never finds one, "
            "because it compares the longitude with the western limit twice.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitMetSources.c:313-315, 345-369, 380-382; " + RUNS
            + "test_dhsvm_stops_on_gridded_forcing (2026-12-27)",
        ),
        Evidence(
            "DHSVM keeps the files of all stations open. With 1,024 files allowed, the usual "
            "limit, 1,100 stations stop it with exit status 3 at a station file, and 1,020 at "
            "an output file.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("stations-beside-the-grid", "stray-forcing-file"),
    params={"max_distance_km": 100.0, "max_files": 1000},
)


def _stop(message: str, **where: object) -> Finding:
    return Finding(MET_001.id, Severity.ERROR, message, where=dict(where), level="L0")


@register(MODEL, MET_001)
def check_met_001(case: DhsvmCase, params: dict) -> CheckOutput:
    f = case.forcing
    f.require_stations()
    if f.problems:
        return CheckOutput("DHSVM stops before it has its stations",
                           _entries(f.problems) + ([] if f.gridded else _files(case, f)))
    findings = _gridded(case, f) if f.gridded else _listed(case, f, params) + _files(case, f)
    used = f.used
    if used:
        findings += _weights(case, f, params)
    if len(used) > params["max_files"]:
        findings.append(Finding(
            MET_001.id, Severity.WARNING,
            f"DHSVM keeps the files of all {len(used):,} stations open, beside its own. Most "
            "systems allow 1,024 open files; beyond them DHSVM stops ('Cannot open file', exit 3)",
            values={"stations": len(used)}, level="L0"))
    kind = ("point of a grid", "points of a grid") if f.gridded else ("station",)
    left = len(f.stations) - len(used)
    return CheckOutput(
        f"DHSVM uses {_count(len(used), *kind)}" + (f" and leaves out {left}" if left else ""),
        findings,
        {"stations": len(used), "left_out": left,
         "interpolation": case.option("Interpolation")})


def _entries(problems: list[Entry]) -> list[Finding]:
    """One finding for each thing that is wrong with entries of [METEOROLOGY]."""
    stations: dict[tuple[str, str], list[int]] = defaultdict(list)
    for p in problems:
        stations[p.problem, p.entry].append(p.station)
    keys: dict[tuple[str, tuple[int, ...]], list[str]] = defaultdict(list)
    for (problem, key), numbers in stations.items():
        keys[problem, tuple(numbers)].append(key)
    out = []
    for (problem, numbers), entries in keys.items():
        several = len(entries) > 1
        which = f"{', '.join(entries[:-1])} and {entries[-1]}" if several else entries[0]
        if numbers[0]:
            shown = ", ".join(map(str, numbers[:CAP])) + " and more" * (len(numbers) > CAP)
            which += f" of station{'s' * (len(numbers) > 1)} {shown}"
        out.append(_stop(
            f"[METEOROLOGY] {which} " + (problem.replace("is ", "are ", 1) if several else problem),
            entries=entries, stations=[n for n in numbers[:CAP] if n]))
    return out


def _files(case: DhsvmCase, f: Forcing) -> list[Finding]:
    """Findings on station files that DHSVM cannot open."""
    findings = []
    for problem, bad in (
        ("does not exist", [s for s in f.stations if not s.path.exists()]),
        ("is a folder", [s for s in f.stations if s.path.is_dir()]),
        ("cannot be read", [s for s in f.stations
                            if s.path.exists() and not os.access(s.path, os.R_OK)])):
        if bad:
            # fopen() opens a folder, and then there is nothing to read
            stops = "'Invalid date specified in', exit 23" if problem == "is a folder" else (
                "'Cannot open file', exit 3")
            findings.append(_stop(
                f"the file of {_named(bad)} {problem} (Station File = "
                f"{case.config.get('METEOROLOGY', f'Station File {bad[0].number}', '')!r}); DHSVM "
                f"stops ({stops})", **_where(bad)))
    return findings


def _listed(case: DhsvmCase, f: Forcing, params: dict) -> list[Finding]:
    """Findings on the places of the stations that the INPUT lists."""
    g, used = case.grid, f.used
    left = [s for s in f.stations if not f.on_grid(s)]
    if not left:
        return []
    config = case.config

    def coordinates(s: Station) -> list[float]:
        return [c_float(config.get("METEOROLOGY", f"{key} Coordinate {s.number}", "") or "")
                or 0.0 for key in ("North", "East")]

    def swapped(s: Station) -> bool:
        east, north = coordinates(s)
        return (g.north - g.nrows * g.cellsize < north < g.north
                and g.west < east < g.west + g.ncols * g.cellsize)

    hint = ""
    if any(s.row == -2**31 or s.col == -2**31 for s in left):
        hint = " A coordinate is nan, which DHSVM takes for a number."
    elif all(map(swapped, left)):
        hint = " Their north and east coordinates look swapped."
    elif all(abs(n) <= 90 and abs(e) <= 360 for n, e in map(coordinates, left)):
        hint = " Their coordinates look like degrees; DHSVM wants those of the grid, in metres."
    if not used:
        none = (f"none of the {len(left)} stations lies" if len(left) > 1 else
                f"{_named(left)}, the only one, does not lie")
        return [Finding(
            MET_001.id, Severity.ERROR,
            f"{none} on the grid, and with Outside = FALSE DHSVM leaves "
            f"{'them all' if len(left) > 1 else 'it'} out without a warning. It then runs without "
            f"any weather: no rain, no radiation, 0 degC.{hint}", where=_where(left), level="L1")]
    if not f.outside:
        return [Finding(
            MET_001.id, Severity.WARNING,
            f"{_named(left)} of {len(f.stations)} lie{'s' * (len(left) == 1)} beside the "
            "grid, and with Outside = FALSE DHSVM leaves "
            f"{'it' if len(left) == 1 else 'them'} out without a warning.{hint}",
            where=_where(left), level="L1")]
    findings = []
    south = [s for s in left if s.row == g.nrows and 0 <= s.col <= g.ncols]
    if south:
        findings.append(Finding(
            MET_001.id, Severity.ERROR,
            f"{_named(south)} lie{'s' * (len(south) == 1)} in the row of cells just south "
            "of the grid. DHSVM reads that row of its mask, which does not exist, and crashes; "
            "one cell further south it does not", where=_where(south), level="L1"))
    away = {s: g.cellsize / 1000 * math.hypot(max(0, -s.row, s.row - g.nrows + 1),
                                              max(0, -s.col, s.col - g.ncols + 1)) for s in left}
    far = [s for s in left if away[s] > params["max_distance_km"]]
    if far:
        findings.append(Finding(
            MET_001.id, Severity.WARNING,
            f"{_named(far)} lie{'s' * (len(far) == 1)} up to {max(away.values()):,.0f} km "
            f"from the grid.{hint}", where=_where(far),
            values={"distance_km": max(away.values())}, level="L2"))
    return findings


def _gridded(case: DhsvmCase, f: Forcing) -> list[Finding]:
    """Findings on the folder of a gridded forcing."""
    path, prefix, decimals = f.folder
    if not case.start_path(path).is_dir():
        return [_stop(f"[METEOROLOGY] Met File Path = {path!r} is no folder; DHSVM stops ('Cannot "
                      "open file', exit 3)", entry="Met File Path")]
    stop = "DHSVM stops ('No gridded met file is found within the basin boundary', exit 69)"
    if f.outside:
        return [_stop("with Gridded Met data = TRUE and Outside = TRUE DHSVM finds no file, "
                      "whatever the folder holds: it compares the longitude with Extreme West "
                      f"Lon twice; {stop}", entry="Outside")]
    basin = [p for p in f.points if p.in_basin]
    if not f.used:
        zone = case.config.get("METEOROLOGY", "UTM Zone", "")
        if basin:
            why = (f"{_count(len(basin), 'file lies', 'files lie')} in the basin, but DHSVM looks "
                   "for names that it makes from Met File Path, File Prefix and GRID_DECIMAL = "
                   f"{decimals}, such as {f._file(basin[0]).name!r} for {basin[0].name!r}, in "
                   f"{path!r}")
        elif f.points:
            on = sum(p.in_grid for p in f.points)
            why = (f"no file lies in the basin with UTM Zone = {zone} ({on} of "
                   f"{_count(len(f.points), 'file')} on the grid)")
        else:
            why = f"no name in it has the form {prefix}_<latitude>_<longitude>"
        return [_stop(f"in {path!r} {why}; {stop}", entry="Met File Path")]
    findings = []
    size = c_int(case.config.get("METEOROLOGY", "Number of Grids", "") or "") or 0
    others = len(f.names) - len(f.used)
    if size < len(f.used) + (others > 0):
        need = _count(len(f.used), "file") + (" and one place more" if others else "")
        findings.append(Finding(
            MET_001.id, Severity.ERROR,
            f"Number of Grids = {size} is too small for the {need} that DHSVM needs. It writes "
            "beyond its memory without a test, and can hang or crash",
            where={"entry": "Number of Grids"}, level="L1"))
    copies = [p.name for p in basin if p not in f.missing and p.name != f._file(p).name]
    odd = f.strangers + copies
    if odd:
        findings.append(Finding(
            MET_001.id, Severity.WARNING,
            f"the folder of the forcing also holds {', '.join(map(repr, odd[:CAP]))}"
            + (f" and {len(odd) - CAP} more" if len(odd) > CAP else "")
            + ". For a name without coordinates DHSVM takes the station before it once more, and "
              "for a copy the same station again, so one station can count twice",
            where={"files": odd[:CAP]}, level="L1"))
    if f.missing:
        findings.append(Finding(
            MET_001.id, Severity.WARNING,
            f"DHSVM passes over {_count(len(f.missing), 'file that lies', 'files that lie')} in "
            "the basin, because it looks for another name, such as "
            f"{f._file(f.missing[0]).name!r} for "
            f"{f.missing[0].name!r}", where={"files": [p.name for p in f.missing][:CAP]},
            level="L1"))
    return findings


def _weights(case: DhsvmCase, f: Forcing, params: dict) -> list[Finding]:
    """Findings on the weights of the stations in the cells (CalcWeights.c)."""
    how = case.option("Interpolation")
    if how[:8] == "VARCRESS":
        numbers = {key: c_int(case.option(key)) for key in ("Cressman radius",
                                                            "Cressman stations")}
        none = [key for key, n in numbers.items() if n is None]
        small = [key for key, n in numbers.items() if n is not None and n < 2]
        if none:
            return [_stop(f"with Interpolation = VARCRESS [OPTIONS] {' and '.join(none)} must be "
                          f"an integer; {EXIT_51}", entry=none[0])]
        return [_stop(f"with Interpolation = VARCRESS [OPTIONS] {' and '.join(small)} must be 2 "
                      "or more; DHSVM stops ('Bad met interpolation combination', exit 42)",
                      entry=small[0])] if small else []
    if how[:7] != "INVDIST" or len(f.used) < 510:  # one of fewer has over 0.5 / 255 of the sum
        return []
    places = np.array([(s.row, s.col) for s in f.used], dtype=np.float64)
    cells = np.argwhere(case.mask)
    empty = 0
    for part in np.array_split(cells, max(1, len(cells) // 2000)):
        away = ((part[:, None, :] - places[None]) ** 2).sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):  # a station in the cell: NaN
            share = (1 / away).max(axis=1) / (1 / away).sum(axis=1)
        empty += int((share * 255 < 0.5 + 1e-9).sum())
    if not empty:
        return []
    return [Finding(
        MET_001.id, Severity.ERROR,
        f"in {empty} basin cells every one of the {len(f.used)} stations has a weight of 0: with "
        "INVDIST a weight is a whole number from 0 to 255, and the stations are about equally far "
        "away. DHSVM divides by the sum of the weights and gets NaN. Interpolation = NEAREST does "
        "not have this", where={"n_cells": empty}, level="L1")]


# ------------------------------------------------------------------ MET-002
# What a number can be in DHSVM's unit, and what DHSVM does with one that cannot be.
_LIMITS = {
    TEMPERATURE: (-60.0, 60.0, "degC", "takes it as it is"),
    WIND: (0.0, 75.0, "m/s", "takes it as it is"),
    HUMIDITY: (-1.0, 110.0, "%", "sets it to 0 or 100"),
    SHORTWAVE: (-50.0, 1500.0, "W/m2", "sets it to 0 or 1380"),
    LONGWAVE: (40.0, 800.0, "W/m2", "takes it as it is"),
    RAIN: (-1e-4, math.inf, "m", "sets it to 0"),
    "rain": (0.0, math.inf, "m", "takes it as it is"),
    "snow": (0.0, math.inf, "m", "takes it as it is"),
}
# Metres in one hour. Times the square root of the hours it lies above every amount in NOAA's table
# of the world's greatest point rainfalls (weather.gov/owp/hdsc_world_record); the closest is 4.94 m
# in 96 hours.
RECORD_RAIN = 0.51

MET_002 = RuleInfo(
    id="DHSVM-MET-002",
    title="The numbers of the forcing are in DHSVM's units, without marks for missing data",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM reads air temperature in degC, wind in m/s, relative humidity in percent, "
        "shortwave and longwave in W/m2 and precipitation in metres per time step. It tests "
        "almost nothing. Humidity, shortwave and precipitation that cannot be it sets to the "
        "nearest limit and prints a line for it. The rest it computes with: rain in millimetres "
        "gives a thousand times the water, and a wind of -999 or a temperature in kelvin goes "
        "through (L1). A temperature beyond 300 degC either way, such as -999, stops it (L0). "
        "The rule looks at the records that the run uses: at single numbers that cannot be, and "
        "at what only shows in the mean of a station (L2): shortwave against the radiation above "
        "the atmosphere, longwave against that of a black body at the air temperature, and rain "
        "against the largest amounts ever measured."
    ),
    evidence=(
        Evidence(
            "ReadMetRecord sets humidity outside 0 to 100, shortwave outside 0 to 1380 and "
            "negative precipitation to the limit and prints a warning each time. For longwave "
            "outside 0 to 1800 it prints the warning and keeps the number. Temperature and wind "
            "are not tested.",
            Status.VERIFIED_SOURCE,
            SRC + "ReadMetRecord.c:84-119",
        ),
        Evidence(
            "Chiwawa with its precipitation in millimetres runs to the end with exit status 0 "
            "and the same warnings, and has 1,000 times the rain.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[rain-in-mm] (2026-12-27)",
        ),
        Evidence(
            "With its temperature in kelvin it runs too, because the table for the vapour "
            "pressure reaches from -300 to 300 degC: the snow melts, and next to nothing "
            "evaporates. It stops with exit status 47 at the first step in which a cell is warmer "
            "than 300 K, 26.85 degC.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "SatVaporPressure.c:42; LookupTable.c:75-83; " + RUNS
            + "test_dhsvm_runs_the_mutant[temperature-in-kelvin], "
              "::test_the_warmest_that_dhsvm_takes (2026-12-27)",
        ),
        Evidence(
            "One record of -999 in every file: as the temperature it stops DHSVM with exit "
            "status 47, 'Table index out of bounds'; as the wind it goes through without a "
            "word, and as humidity, shortwave, longwave or precipitation with a line in the "
            "log. A temperature of -9999 in the file of one of the 13 stations gave exit status "
            "34, 'Root not bracketed in RootBrent()', by hand.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_mark_for_missing_data (2026-12-27)",
        ),
        Evidence(
            "`nan` is a number to DHSVM. As the temperature it stops DHSVM with exit status 47. "
            "As wind, humidity, longwave or precipitation it gives a water balance of NaN with "
            "exit status 0, or a temperature without sense and exit status 47. Which of the two "
            "can change from one run to the next: if the energy balance is NaN at the bounds, "
            "RootBrent computes with c, d and e before anything has set them. Clang's "
            "MemorySanitizer reports that use, and none in a year of Chiwawa as it is, by hand.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "RootBrent.c:140-171; " + RUNS + "test_nan_is_a_number_to_dhsvm (2026-12-27)",
        ),
        Evidence(
            "A year with the humidity as a share from 0 to 1 gives the outlet -5.0% / -12.9%, "
            "with the wind in km/h -2.1% / +6.7%. Both runs have the same warnings as the right "
            "one.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("rain-in-mm", "temperature-in-kelvin"),
    params={"max_wind_mean": 15.0, "min_clearness": 0.1, "max_clearness": 0.9,
            "min_emissivity": 0.45, "max_emissivity": 1.15, "max_yearly_rain_m": 12.0,
            "min_yearly_rain_m": 0.01, "min_wettest_step_mm": 0.02, "min_days": 5},
)


def _span(numbers: list[float]) -> str:
    low, high = (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.4g}"  # + 0.0: no "-0"
                 for v in (min(numbers) + 0.0, max(numbers) + 0.0))
    return low if low == high else f"{low} to {high}"


@register(MODEL, MET_002)
def check_met_002(case: DhsvmCase, params: dict) -> CheckOutput:
    f = case.forcing
    series = f.require_records()
    findings = _impossible(f, series)
    seen = {x.where["variable"] for x in findings}
    means = {name: [s.total[name] / s.used for s in series if name in s.total]
             for name in f.columns}
    findings += [x for x in _implausible(f, series, means, seen, params)
                 if x.where["variable"] not in seen]
    hours = f.steps.hours
    shown = {TEMPERATURE: ("{} degC", 1), WIND: ("{} m/s", 1), HUMIDITY: ("{} %", 1),
             SHORTWAVE: ("{} W/m2", 1), LONGWAVE: ("{} W/m2", 1),
             RAIN: ("{} mm a year", 1000 * 8766 / hours)}
    text = ", ".join(f"{name} {form.format(_span([v * factor for v in means[name]]))}"
                     for name, (form, factor) in shown.items() if means.get(name))
    return CheckOutput(f"means of the stations: {text}", findings,
                       {"means": {k: [min(v), max(v)] for k, v in means.items() if v}})


def _finding(severity: Severity, level: str, name: str, series: list[Series],
             message: str, **values: object) -> Finding:
    return Finding(MET_002.id, severity, message,
                   where={"variable": name, **_where(s.station for s in series)},
                   values=dict(values), level=level)


def _beyond_table(degrees: float) -> str:
    """What more a temperature this far from all weather can do."""
    return f", or stops where a surface leaves its table ({TABLE})" if degrees > FAR else ""


def _impossible(f: Forcing, series: list[Series]) -> list[Finding]:
    """Single numbers that cannot be, or are not finite."""
    out = []
    most = RECORD_RAIN * math.sqrt(f.steps.hours)
    for name in f.columns:
        broken = [s for s in series if s.broken.get(name)]
        if broken:
            first = min(broken, key=lambda s: s.when[name, "broken"])
            count = _count(sum(s.broken[name] for s in broken), "record")
            stops = name == TEMPERATURE
            out.append(_finding(
                Severity.ERROR, "L0" if stops else "L1", name, broken,
                f"{name} is not a finite number in {count} of "
                f"{_named((s.station for s in broken), len(series))}, first on "
                f"{show(f.steps.time(first.when[name, 'broken']))}. DHSVM reads nan and inf as "
                "numbers and " + (
                    f"stops where a cell gets them ({TABLE})" if stops else
                    f"computes with them. Its water balance becomes NaN, or it stops ({TABLE})")))
        if name not in _LIMITS:
            continue
        low, high, unit, does = _LIMITS[name]
        high = min(high, most) if unit == "m" else high
        for side, bad in (("low", [s for s in series if s.low.get(name, low) < low]),
                          ("high", [s for s in series if s.high.get(name, high) > high])):
            if not bad:
                continue
            values = [getattr(s, side)[name] for s in bad]
            value = min(values) if side == "low" else max(values)
            worst = bad[values.index(value)]
            when = show(f.steps.time(worst.when[name, side]))
            limit = low if side == "low" else high
            stops = name == TEMPERATURE and abs(value) >= 300
            if name == TEMPERATURE and not stops:
                does += _beyond_table(abs(value))
            what = (f"{most:.2g} m, more than ever fell in {f.steps.hours:g} hours; DHSVM takes "
                    "it" if unit == "m" and side == "high" else f"{limit:g}; DHSVM " + (
                        f"stops where a cell is beyond 300 degC ({TABLE})" if stops else does))
            out.append(_finding(
                Severity.ERROR, "L0" if stops else "L1", name, bad,
                f"{name} of {_named((s.station for s in bad), len(series))} is "
                f"{'down' if side == 'low' else 'up'} to {value:.6g} {unit} ({when}), "
                f"{'below' if side == 'low' else 'above'} {what}.{_unit(name, side, series, f)}",
                value=value))
    return out


def _unit(name: str, side: str, series: list[Series], f: Forcing) -> str:
    """Which other unit, or which mark for missing data, the numbers point to."""
    low = min(s.low[name] for s in series if name in s.low)
    mean = sum(s.total.get(name, 0) for s in series) / sum(s.used for s in series)
    if side == "low" and low <= -99:
        return " A mark for missing data?"
    if name == TEMPERATURE and side == "high":
        return " Kelvin?" if mean > 150 else " Degrees Fahrenheit?" if mean > 25 else ""
    if name in (RAIN, "rain", "snow") and side == "high":
        return " DHSVM wants metres, not millimetres."
    return ""


def _implausible(f: Forcing, series: list[Series], means: dict[str, list[float]],
                 seen: set[str], params: dict) -> list[Finding]:
    """What only the mean of a station shows. ``seen`` has the variables with numbers that
    cannot be."""
    out, warn = [], Severity.WARNING

    def add(name: str, bad: list[Series], message: str, severity: Severity = warn,
            level: str = "L2", **values: object) -> None:
        if bad:
            out.append(_finding(severity, level, name, bad,
                                f"{name} of {_named((s.station for s in bad), len(series))} "
                                f"{message}",
                                **values))

    add(HUMIDITY, [s for s in series if s.high.get(HUMIDITY, 100) <= 1.5],
        "never exceeds 1.5 %: a share from 0 to 1? DHSVM wants percent and takes the air for "
        "dry", Severity.ERROR, "L1")
    add(WIND, [s for s in series if s.total.get(WIND, 1) == 0], "is 0 in every record")
    add(WIND, [s for s in series
               if s.total.get(WIND, 0) / s.used > params["max_wind_mean"]],
        f"is {max(means[WIND], default=0):.3g} m/s on average. Another unit, or the humidity?")
    share = {}
    if f.sun is not None:  # otherwise DHSVM-CFG-001 reports its place
        top = np.cumsum(f.sun.top)
        share = {s.station: s.total.get(SHORTWAVE, 0) / float(top[s.used - 1]) for s in series
                 if top[s.used - 1] > 0 and s.used * f.steps.hours >= 24 * params["min_days"]}
    for bad, what in (
        ([s for s in series if share.get(s.station, 1) < params["min_clearness"]], "too little"),
        ([s for s in series if share.get(s.station, 0) > params["max_clearness"]], "too much")):
        if bad:
            values = [share[s.station] for s in bad]
            add(SHORTWAVE, bad,
                f"adds up to {_span([100 * v for v in values])}% of the radiation above the "
                f"atmosphere, {what} for W/m2", Severity.ERROR, "L1", share=max(values))
    ratio = {s.station: s.total[LONGWAVE] / s.warmth for s in series
             if LONGWAVE in s.total and s.warmth > 0 and TEMPERATURE not in seen}
    bad = [s for s in series if not params["min_emissivity"]
           <= ratio.get(s.station, 1) <= params["max_emissivity"]]
    add(LONGWAVE, bad, "is " + _span([100 * ratio[s.station] for s in bad] or [0])
        + "% of what a black body at the air temperature radiates; the sky gives 55 to 100%")
    if RAIN in f.columns:
        out += _rain(f, series, params)
    return out


def _rain(f: Forcing, series: list[Series], params: dict) -> list[Finding]:
    """The sum of the precipitation: beyond every measurement, or odd for a year."""
    hours = {s.station: s.used * f.steps.hours for s in series}
    total = {s.station: s.total.get(RAIN, 0.0) for s in series}
    out = []
    wet = [s for s in series
           if total[s.station] > RECORD_RAIN * math.sqrt(hours[s.station])]
    if wet:
        most = max(wet, key=lambda s: total[s.station])
        out.append(_finding(
            Severity.ERROR, "L1", RAIN, wet,
            f"{RAIN} of {_named((s.station for s in wet), len(series))} adds up to as much as "
            f"{total[most.station]:.4g} m in {hours[most.station] / 24:.0f} days, more than ever "
            "fell. DHSVM wants metres per time step, not millimetres", total_m=total[
                most.station]))
        return out
    faint = [s for s in series if hours[s.station] >= 24 * 30
             and 0 < 1000 * s.high.get(RAIN, 0) < params["min_wettest_step_mm"]]
    if faint:
        out.append(_finding(
            Severity.WARNING, "L2", RAIN, faint,
            f"{RAIN} of {_named((s.station for s in faint), len(series))} never exceeds "
            f"{1000 * max(s.high[RAIN] for s in faint):.2g} mm in a step of "
            f"{_long(f.steps.hours)}, in {max(hours.values()) / 24:.0f} days. DHSVM wants metres "
            "per time step"))
        return out
    long = [s for s in series if hours[s.station] >= 24 * 180]
    yearly = {s.station: total[s.station] * 8766 / hours[s.station] for s in long}
    for bad, what in (([s for s in long if yearly[s.station] > params["max_yearly_rain_m"]],
                       "more than almost anywhere on Earth"),
                      ([s for s in long if yearly[s.station] < params["min_yearly_rain_m"]],
                       "next to nothing")):
        if bad:
            out.append(_finding(
                Severity.WARNING, "L2", RAIN, bad,
                f"{RAIN} of {_named((s.station for s in bad), len(series))} adds up to "
                f"{_span([1000 * yearly[s.station] for s in bad])} mm a year, {what}. DHSVM "
                "wants metres per time step"))
    return out


# ------------------------------------------------------------------ MET-003
MET_003 = RuleInfo(
    id="DHSVM-MET-003",
    title="Elevation turns the forcing into plausible weather in every basin cell",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM moves the temperature of a station to the elevation of each cell with "
        "`Temperature Lapse Rate`, in degC per metre and negative where it gets colder with "
        "height, and computes the air pressure with the same rate. It multiplies the "
        "precipitation of a station by 1 plus `Precipitation Lapse Rate` times the difference in "
        "elevation, with the rate as a share per metre. A number in "
        "`Precipitation Multiplier Map` does the same with the height above the lowest cell, so "
        "0 and not 1 leaves the precipitation as it is. DHSVM then divides precipitation into "
        "snow at or below `Rain Threshold` and rain at or above `Snow Threshold`, in degC. These "
        "three can be maps, and then count cell by cell. DHSVM tests none of the numbers. A lapse "
        "rate without its sign, a station elevation of 0 or in feet, thresholds in another unit "
        "and -9999 in the DEM or in another map give other weather and no message (L1). A lapse "
        "rate per kilometre takes the temperature beyond DHSVM's table and stops it, and so does "
        "nan in the DEM (L0)."
    ),
    evidence=(
        Evidence(
            "LapseT adds the lapse rate times the difference in elevation. LapsePrecip "
            "multiplies by 1 plus the rate times that difference, and by 1 plus the multiplier "
            "times the height above the lowest basin cell, and sets a result below 0 to 0. With "
            "gridded forcing a station has the elevation of the DEM in its cell.",
            Status.VERIFIED_SOURCE,
            SRC + "LapseT.c:42-82; MakeLocalMetData.c:133-137, 235-243; "
                  "InitInterpolationWeights.c:36-38",
        ),
        Evidence(
            "With nan in one basin cell of the DEM DHSVM stops at its first time step, exit status "
            "47, 'Table index out of bounds', which names no map. With -9999 in one of the 55,046 "
            "cells of Chiwawa it runs five days with exit status 0 and the same warnings. The air "
            "over that cell is 72 degC warmer, and the outlet does not show it.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[nodata-in-dem]; "
            "tests/test_dhsvm_input.py::test_a_basin_cell_without_an_elevation (2026-12-27)",
        ),
        Evidence(
            "MakeLocalMetData computes the air pressure of a cell from its elevation z and the "
            "temperature lapse rate, as 101,300 Pa x ((288 - rate x z) / 288)^(9.8067 / (287 x "
            "rate)), or as 101,300 Pa for a rate of 0. In PNNL's Lawler case, where no cell lies "
            "above its station, a rate of 0 gives the opening 5% less snow water at 1,000 m. With "
            "a rate above 0.288 the pressure there is NaN: DHSVM stops with exit status 47 or ends "
            "with NaN in its output.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MakeLocalMetData.c:158-169; "
            "tests/test_lawler.py::test_the_lapse_rate_makes_the_air_pressure_too (2026-12-27)",
        ),
        Evidence(
            "MakeLocalMetData calls precipitation snow if it is colder than Snow Threshold and "
            "not warmer than Rain Threshold, and shares it between the two. With the two "
            "swapped the lower one alone divides snow from rain.",
            Status.VERIFIED_SOURCE,
            SRC + "MakeLocalMetData.c:285-298",
        ),
        Evidence(
            "Text that is not a number is the name of a map. PNNL's Lawler case has its Snow "
            "Threshold as one. With -9999 or nan in it DHSVM runs to the end with exit status 0 "
            "and the same warnings, and the winter has no snow. With a Rain Threshold of -9999 "
            "the snow water reaches 124 instead of 142 mm. Only the cells that have such a number "
            "change.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:618-649; InitParameterMaps.c:43-135; "
            "tests/test_lawler.py::test_a_threshold_that_is_a_map, "
            "tests/test_dhsvm_input.py::test_a_threshold_map_counts_in_each_cell (2026-12-27)",
        ),
        Evidence(
            "Chiwawa with a lapse rate of +0.0065 instead of -0.0065 runs to the end with exit "
            "status 0 and the same warnings; over a year its outlet has -0.9% / -5.9%. With -6.5 "
            "it stops with exit status 47, 'Table index out of bounds'. By hand: with 0.1 and "
            "-0.1, up to 120 degC between a station and a cell, four days run to the end; with "
            "0.15 and -0.15, up to 180 degC, DHSVM stops.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[lapse-rate-sign], ::test_a_lapse_rate_per_km; "
                   "the year by hand (2026-12-27)",
        ),
        Evidence(
            "With Precipitation Multiplier Map = 1 four days on Chiwawa have 1.1 m of rain "
            "instead of 1.4 mm, with exit status 0 and the same warnings.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:730-742; InitTerrainMaps.c:158-168; " + RUNS
            + "test_a_precipitation_multiplier_of_1 (2026-12-27)",
        ),
        Evidence(
            "-9999 is DHSVM's own mark for a multiplier that is a map. It stops with exit status "
            "88, 'No valid input of precipitation multiplier', at any number that is not above it, "
            "nan included. In a map -9999 leaves its cell without precipitation.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:737-741; InitMetMaps.c:461-486; settings.h:100; "
            "tests/test_dhsvm_input.py::test_a_multiplier_that_dhsvm_takes_for_none, "
            "::test_a_multiplier_map_counts_in_each_cell (2026-12-27)",
        ),
        Evidence(
            "The 13 stations at elevation 0 instead of 739 to 2,120 m give the outlet -22.2% / "
            "-30.7% over a year. Their elevations in feet make it so warm that the flow from "
            "November to March is 20 times as large. Thresholds in kelvin, with which all "
            "precipitation is snow, give -5.5% / -26.2%, the two swapped +0.4% / +10.0%, and a "
            "precipitation lapse rate of 0.0006 instead of 0.000003 -7.9% / -11.9%. All with "
            "exit status 0 and the same warnings.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("lapse-rate-sign", "nodata-in-dem"),
    params={"steepest_lapse_rate": -0.012, "max_rain_factor": 5.0,
            "max_elevation_offset_m": 300.0, "max_elevation_difference_m": 1000.0},
)
_PAIRS = 20_000_000  # of a basin cell and a station; beyond that only every so many cells count
TABLE = "'Table index out of bounds', exit 47, or 'Root not bracketed', exit 34"
# The table of the vapour pressure reaches from -300 to 300 degC, and DHSVM looks for the new
# temperature of a snow surface from 50 degC below the old one (SnowMelt.c:232, constants.h:24).
IN_TABLE = (-250.0, 300.0)
FAR = 100.0  # degC; from here on a surface can leave the table although the air does not
SEA_LEVEL_K = 288.0  # DHSVM's temperature at sea level, for the air pressure
LAND_M = (-500.0, 9000.0)  # elevations on land


@register(MODEL, MET_003)
def check_met_003(case: DhsvmCase, params: dict) -> CheckOutput:
    f = case.forcing
    used = f.require_used()
    if not case.mask.any():
        raise NotApplicable("the mask has no basin cell (see DHSVM-CFG-005)")
    land = _on_land(case.dem)
    cells = case.mask & land
    metrics: dict[str, object] = {}
    findings = _no_elevation(case, case.mask & ~land)
    if not cells.any():
        return CheckOutput("no basin cell has an elevation such as there is on land", findings)
    wrong = [] if f.gridded else _elevations(case, used, land, params)
    findings += wrong
    height = np.array([s.elevation for s in used])
    if wrong or f.gridded:  # judge the entries below without wrong elevations
        usual = float(case.dem[cells].mean())
        height = np.array([case.dem[s.row, s.col] if f.on_grid(s) and land[s.row, s.col] else usual
                           for s in used])
    rise = _above_station(case, used, height, cells)
    summary = [f"cells lie {_span([round(float(z)) for z in (rise.min(), rise.max())])} m above "
               "their nearest station"]
    air = f.warmth
    for what, check in (("Temperature", _temperature), ("Precipitation", _precipitation)):
        if case.option(f"{what} lapse rate")[:8] != "CONSTANT":
            continue
        text = case.config.get("CONSTANTS", f"{what} Lapse Rate", "") or ""
        rate = c_float(text)
        if rate is None:
            findings.append(Finding(
                MET_003.id, Severity.ERROR, f"[CONSTANTS] {what} Lapse Rate = {text!r} is not a "
                f"number; {EXIT_51}", where={"entry": f"{what} Lapse Rate"}, level="L0"))
            continue
        found, said = check(rate, rise, params, air, float(case.dem[cells].max()))
        findings += found
        summary.append(said)
        metrics[f"{what.lower()}_lapse_rate"] = rate
    found, said = _multiplier(case, cells, params)
    findings += found + _thresholds(case)
    return CheckOutput("; ".join([*summary, *said]), findings, metrics)


def _on_land(z: np.ndarray) -> np.ndarray:
    """Whether elevations are such as there are on land; nan is not."""
    with np.errstate(invalid="ignore"):
        return (z >= LAND_M[0]) & (z <= LAND_M[1])


def _no_elevation(case: DhsvmCase, cells: np.ndarray) -> list[Finding]:
    """Marks for missing data, or other numbers that are no elevation, in basin cells."""
    if not cells.any():
        return []
    places, z = np.argwhere(cells), case.dem[cells]
    broken = z[~np.isfinite(z)]
    worst = float(broken[0] if broken.size else z[np.abs(z).argmax()])
    if broken.size:
        does = f"DHSVM gets no temperature for them, and stops in its first time step ({TABLE})"
    else:
        does = ("DHSVM takes it as it is, and moves the temperature of the stations to that height"
                + ("; the water of the cells around runs there" if worst < 0 else ""))
    return [Finding(
        MET_003.id, Severity.ERROR,
        f"{len(places)} of {_count(int(case.mask.sum()), 'basin cell')} "
        f"{'has' if len(places) == 1 else 'have'} no elevation: the DEM holds {worst:,.6g} there, "
        f"first at row {places[0][0]}, column {places[0][1]}. {does}",
        where={"entry": "DEM File", "cells": places[:CAP].tolist()},
        values={"n_cells": len(places), "elevation_m": worst}, level="L0" if broken.size else "L1")]


def _above_station(case: DhsvmCase, used: list[Station], height: np.ndarray,
                   basin: np.ndarray) -> np.ndarray:
    """How far basin cells lie above their nearest station, whose elevation is in ``height``."""
    cells = np.argwhere(basin)
    cells = cells[:: max(1, len(cells) * len(used) // _PAIRS)]
    places = np.array([(s.row, s.col) for s in used], dtype=np.float32)
    nearest = np.concatenate([
        ((part[:, None, :].astype(np.float32) - places[None]) ** 2).sum(axis=2).argmin(axis=1)
        for part in np.array_split(cells, max(1, len(cells) // 2000))])
    return case.dem[cells[:, 0], cells[:, 1]] - height[nearest]


def _elevations(case: DhsvmCase, used: list[Station], land: np.ndarray,
                params: dict) -> list[Finding]:
    """Listed stations against the DEM in their cells, where it has an elevation."""
    here = [s for s in used if case.forcing.on_grid(s) and land[s.row, s.col]]
    ground = np.array([case.dem[s.row, s.col] for s in here])
    listed = np.array([s.elevation for s in here])
    wrong = [s for s in used if not LAND_M[0] <= s.elevation <= LAND_M[1]]
    if wrong:
        z = max((s.elevation for s in wrong), key=lambda z: abs(z) if z == z else math.inf)
        rate = c_float(case.config.get("CONSTANTS", "Temperature Lapse Rate", "") or "") or 0.0
        stops = case.option("Temperature lapse rate")[:8] == "CONSTANT" and (
            not math.isfinite(z) or _leaves_table(case.forcing.warmth,
                                                  rate * (case.dem[case.mask & land] - z)))
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"{_named(wrong, len(used))}: an elevation of {z:,.6g} m, which no place on land has. "
            "DHSVM takes it as it is and moves the temperature to the cells with it"
            + (f", beyond its table: it stops ({TABLE})" if stops else ""), where=_where(wrong),
            values={"elevation_m": z}, level="L0" if stops else "L1")]
    if not here:
        return []
    offset, hint = listed - ground, ""
    typical = float(np.median(offset))
    if len(here) >= 3 and abs(typical) > params["max_elevation_offset_m"]:
        if (ground > 100).all() and np.allclose(listed / ground, 3.2808, rtol=0.1):
            hint = " They look like feet."
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"the stations lie {abs(typical):,.0f} m {'above' if typical > 0 else 'below'} the "
            f"DEM in their cells (the median of {len(here)}).{hint} DHSVM takes their elevations "
            "as they are and moves the temperature to the cells with them",
            where=_where(here), values={"offset_m": typical}, level="L1")]
    bad = [k for k in range(len(here)) if abs(offset[k]) > params["max_elevation_difference_m"]]
    if not bad:
        return []
    worst = max(bad, key=lambda k: abs(offset[k]))
    return [Finding(
        MET_003.id, Severity.WARNING,
        f"{_named(here[k] for k in bad)}: an elevation of {listed[worst]:,.0f} m where the "
        f"DEM has {ground[worst]:,.0f} m. DHSVM takes it as it is",
        where=_where(here[k] for k in bad), values={"offset_m": float(offset[worst])},
        level="L2")]


def _leaves_table(air: tuple[float, float], change: np.ndarray) -> bool:
    """Whether air temperatures between these two leave DHSVM's table with this change."""
    low, high = air[0] + float(change.min()), air[1] + float(change.max())
    return not (IN_TABLE[0] < low and high < IN_TABLE[1])


def _temperature(rate: float, rise: np.ndarray, params: dict, air: tuple[float, float],
                 top: float) -> tuple[list[Finding], str]:
    where = {"entry": "Temperature Lapse Rate"}
    if not math.isfinite(rate):
        return [Finding(
            MET_003.id, Severity.ERROR, f"Temperature Lapse Rate = {rate:g} is not finite, and so "
            f"are the temperatures of the cells; DHSVM stops ({TABLE})", where=where,
            level="L0")], f"a temperature lapse rate of {rate:g}"
    said = f"{rate:g} degC per metre make that {_span([rate * rise.min(), rate * rise.max()])} degC"
    change = float(np.abs(rate * rise).max())
    if rate < params["steepest_lapse_rate"] or rate > 0.012:
        stops = _leaves_table(air, rate * rise)
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"Temperature Lapse Rate = {rate:g} degC per metre changes the temperature by up to "
            f"{change:,.0f} degC between a station and a cell; dry air has -0.0098. DHSVM wants "
            "degC per metre, not per kilometre" + (
                f", and stops where the result leaves its table ({TABLE})" if stops else
                f". The air pressure of a cell, which DHSVM computes with the same number, is NaN "
                f"at {top:,.0f} m. It stops ({TABLE}), or ends with NaN in its output"
                if rate * top >= SEA_LEVEL_K else
                f". It takes the number without a message{_beyond_table(change)}"),
            where=where, values={"rate": rate}, level="L0" if stops else "L1")], said
    if rate > 0:
        return [Finding(
            MET_003.id, Severity.WARNING,
            f"Temperature Lapse Rate = {rate:g}: it gets warmer with height, by up to "
            f"{change:.1f} degC between a station and a cell. A rate for air that gets colder "
            "with height is negative", where=where, values={"rate": rate}, level="L2")], said
    if rate == 0 and (more := (1 - 0.0065 * top / SEA_LEVEL_K) ** -5.26 - 1) > 0.05:
        return [Finding(
            MET_003.id, Severity.INFO,
            "Temperature Lapse Rate = 0: DHSVM also computes the air pressure of each cell with "
            f"this number, and takes that of sea level now. At {top:,.0f} m, the highest basin "
            f"cell, that is {more:.0%} too much", where=where, level="L2")], said
    return [], said


def _precipitation(rate: float, rise: np.ndarray, params: dict, air: tuple[float, float],
                   top: float) -> tuple[list[Finding], str]:
    return _factor("Precipitation Lapse Rate", rate, rise, params,
                   "DHSVM wants the share by which precipitation grows for each metre")


def _multiplier(case: DhsvmCase, cells: np.ndarray,
                params: dict) -> tuple[list[Finding], list[str]]:
    """Precipitation Multiplier Map, a number or a map; none is 0 (InitConstants.c:730-742)."""
    key = "Precipitation Multiplier Map"
    rate = constant_in_basin(case, key)
    if rate is None or not rate.any():
        return [], []
    is_map = c_float(case.config.get("CONSTANTS", key) or "") is None
    if not is_map and not rate[0] > -9999:  # InitMetMaps.c:461-486; settings.h:100
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"{key} = {rate[0]:g}: DHSVM takes a number that is not above -9999 for none and stops "
            "('No valid input of precipitation multiplier', exit 88). It is 0 for no change",
            where={"entry": key}, level="L0")], []
    if is_map:
        rate = rate[cells[case.mask]]
    height = case.dem[cells]
    if case.option("Precipitation lapse rate")[:3] == "MAP":  # MakeLocalMetData.c:237-239
        above = np.array([1 - height.min()])
    else:
        above = height - height.min()  # LapseT.c:73-74
    findings, said = _factor(
        key, rate, above, params, "DHSVM wants the share by which precipitation grows for each "
        "metre above the lowest cell, and 0 for no change")
    return findings, [said]


def _factor(key: str, rate: float | np.ndarray, metres: np.ndarray, params: dict,
            unit: str) -> tuple[list[Finding], str]:
    """Whether 1 + ``rate`` times ``metres`` can be a factor for precipitation. The rate is one
    number or an array with that of each cell."""
    rates = np.asarray(rate, dtype=float)
    low, high = float(rates.min()), float(rates.max())
    span = f"{low:g} to {high:g}" if low < high else f"{high:g}"
    entry = f"{key}, a map with {span} in the basin," if rates.size > 1 else f"{key} = {span}"
    where = {"entry": key}
    if not np.isfinite(rates).all():
        return [Finding(
            MET_003.id, Severity.ERROR, f"{entry} is not finite, and so is the "
            "precipitation of the cells", where=where, level="L1")], entry.rstrip(",")
    factor = 1 + rates * metres
    least, most = float(factor.min()), float(factor.max())
    said = f"{span} per metre multiplies precipitation by {_span([max(least, 0), max(most, 0)])}"
    if most > params["max_rain_factor"]:
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"{entry} multiplies precipitation by up to {most:,.4g} in a basin cell. "
            f"{unit}", where=where, values={"factor": most}, level="L1")], said
    dry = float((factor <= 0).mean())
    if dry:
        return [Finding(
            MET_003.id, Severity.ERROR,
            f"{entry} leaves {dry:.1%} of the basin without any precipitation: DHSVM "
            f"sets a result below 0 to 0. {unit}", where=where, values={"share": dry},
            level="L1")], said
    return [], said


def _thresholds(case: DhsvmCase) -> list[Finding]:
    """Rain Threshold and Snow Threshold, as numbers or as maps (InitConstants.c:618-649). Of the
    problems in the cells of the basin the first in this list counts."""
    keys = ("Rain Threshold", "Snow Threshold")
    rain, snow = (constant_in_basin(case, key) for key in keys)
    if rain is None or snow is None or case.flag("Precipitation Separation"):
        return []
    rain, snow = np.broadcast_arrays(rain, snow)
    maps = any(c_float(case.config.get("CONSTANTS", key) or "") is None for key in keys)

    def finding(bad: np.ndarray, key: str, does: Callable[[float, float], str],
                severity: Severity = Severity.ERROR) -> list[Finding]:
        r, s, n = float(rain[bad][0]), float(snow[bad][0]), int(bad.sum())
        here = f"in {n} of {_count(len(bad), 'basin cell')}, " if maps else ""
        return [Finding(
            MET_003.id, severity, f"{here}Rain Threshold = {r:g}, Snow Threshold = {s:g}: "
            f"{does(r, s)}", where={"entry": key}, values={"n_cells": n} if maps else {},
            level="L1")]

    for key, cells in zip(keys, (rain, snow), strict=True):
        if (bad := ~np.isfinite(cells)).any():
            return finding(bad, key, lambda r, s: "DHSVM takes them, but no temperature can be "
                           "compared with a number that is not finite")
    if (bad := snow > 10).any():
        return finding(bad, keys[1], lambda r, s: "DHSVM wants degC. Even at 10 degC "
                       f"{_percent((s - 10) / (s - r) if r < 10 else 1)} of the precipitation is "
                       "snow")
    if (bad := snow < -10).any():
        return finding(bad, keys[1], lambda r, s: "DHSVM wants degC. Precipitation stays rain down "
                       f"to {s:g} degC")
    if (bad := rain < -10).any():
        return finding(bad, keys[0], lambda r, s: "DHSVM wants degC. At -10 degC only "
                       f"{_percent((s + 10) / (s - r))} of the precipitation is snow")
    if (bad := snow < rain).any():
        return finding(bad, keys[1], lambda r, s: "precipitation is all snow at or below the first "
                       "and all rain at or above the second, so the first cannot be the higher "
                       f"one. DHSVM then divides snow from rain at {s:g} degC alone",
                       Severity.WARNING)
    return []


def _percent(share: float) -> str:
    return f"{100 * share:.2g}%" if share < 0.99 else f"{share:.0%}"


# ------------------------------------------------------------------ MET-004
MET_004 = RuleInfo(
    id="DHSVM-MET-004",
    title="Every time step finds its record in every station file, and no record is passed over",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "In each time step DHSVM reads on in every station file until it finds the record with "
        "the time at which the step begins. If there is none it reads to the end of the file and "
        "stops, and so it does at a record that it cannot read (L0). Records in between it "
        "passes over without a word. With hourly records and a time step of three hours two "
        "thirds of the rain are gone, and DHSVM ends with exit status 0 (L1)."
    ),
    evidence=(
        Evidence(
            "ReadMetRecord reads a date and, while that is not the time of the step, the numbers "
            "after it and the next date. A date that it cannot read, and the end of the file is "
            "one, is error 23; numbers that it cannot read are error 5. How many it reads "
            "depends on the options: five, one more for each soil layer with Sensible Heat "
            "Flux = TRUE, precipitation unless it comes from radar, two for Precipitation "
            "Separation, and one for each lapse rate that is VARIABLE.",
            Status.VERIFIED_SOURCE,
            SRC + "ReadMetRecord.c:38-82; Calendar.c:87-167; Files.c:89-99",
        ),
        Evidence(
            "Chiwawa with one record missing in every file stops with exit status 23, 'Invalid "
            "date specified in', when the run comes to it. So it does with files that begin "
            "late or end early, with a line of headings, with dates as 1970-10-01-00, with two "
            "records in the wrong order and with a number more or less in each record.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_stops_on_mutant, ::test_dhsvm_stops_on_station_files "
                   "(2026-12-27)",
        ),
        Evidence(
            "ReadMetRecord, compiled from DHSVM's source and called without the model on 4,000 "
            "station files with something wrong in most of them, ends with the exit status that "
            "this rule says, after as many steps, and reads the same numbers. It does not look at "
            "the ends of lines. A file that is cut off after a date gives exit status 28.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_the_records_are_those_that_dhsvm_reads (2026-12-27)",
        ),
        Evidence(
            "With hourly records, each with a third of the rain of three hours, and its time "
            "step of 3 hours Chiwawa runs to the end with exit status 0 and the same warnings, "
            "and has a third of the rain. Over a year the outlet has -72.3% / -30.3%.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_runs_the_mutant[finer-forcing]; the year by hand (2026-12-27)",
        ),
    ),
    mutations=("gap-in-forcing", "finer-forcing"),
)


_STOPS = {"numbers": "'Error reading input in file', exit 5",
          "cut": "'Date in met file does not correspond to current model time', exit 28"}
_NO_DATE = "'Invalid date specified in', exit 23"


@register(MODEL, MET_004)
def check_met_004(case: DhsvmCase, params: dict) -> CheckOutput:
    f = case.forcing
    f.require_used()
    steps = f.steps
    series = [s for s in f.series if s.kind != "file"]
    if not series:
        raise NotApplicable("DHSVM cannot open the files of the stations (see DHSVM-MET-001)")
    findings = []
    stopped: dict[str, list[Series]] = defaultdict(list)
    for s in sorted(series, key=lambda s: s.used):
        if s.stop:
            stopped[s.kind].append(s)
    for kind, bad in stopped.items():
        first, others = bad[0], len(bad) - 1
        when = f"the step of {show(steps.time(first.used))}" if first.used else "its first step"
        hint = f" The files of {others} more stations have the same fault." if others > 1 else (
            f" The file of station {bad[1].station} has the same fault." if others else "")
        if kind == "gap" and first.spacing > steps.hours:
            hint = (f" The records are {_long(first.spacing)} apart, the steps "
                    f"{_long(steps.hours)}.{hint}")
        elif kind in ("date", "numbers") and first.used < 2:
            hint = (f" A record is a date and {len(f.columns)} numbers here: "
                    f"{', '.join(f.columns)}.{hint}")
        findings.append(Finding(
            MET_004.id, Severity.ERROR,
            f"the file of station {first.station} {first.stop}; DHSVM stops at {when} "
            f"({_STOPS.get(kind, _NO_DATE)}).{hint}", where=_where(s.station for s in bad),
            values={"step": first.used}, level="L0"))
    passed = [s for s in series if s.skipped and not s.stop]
    if passed:
        most = max(passed, key=lambda s: s.skipped)
        rain = sum(s.skipped_rain for s in passed)
        kept = sum(s.total.get(RAIN, 0.0) for s in passed)
        lost = f", with {rain / (rain + kept):.0%} of the precipitation" if rain > 0 else ""
        up_to = "up to " if any(s.skipped != most.skipped for s in passed) else ""
        many = "each file" if len(passed) > 1 else "the file"
        apart = (f"the records are {_long(most.spacing)} apart" if most.spacing != steps.hours
                 else "some times are there twice")
        findings.append(Finding(
            MET_004.id, Severity.ERROR,
            f"DHSVM passes over {up_to}{_count(most.skipped, 'record')} in {many} "
            f"of {_named((s.station for s in passed), len(series))}{lost}, without a message. It "
            f"uses one record for each step of {_long(steps.hours)}, and {apart}",
            where=_where(s.station for s in passed),
            values={"skipped": most.skipped, "spacing_hours": most.spacing}, level="L1"))
    good = sum(not s.stop for s in series)
    return CheckOutput(
        f"{good} of {_count(len(series), 'station file has', 'station files have')} a record for "
        f"each of the {steps.count} steps "
        f"from {show(steps.start)} to {show(steps.time(steps.count - 1))}", findings,
        {"steps": steps.count, "step_hours": steps.hours, "files": len(series),
         "columns": list(f.columns)})
