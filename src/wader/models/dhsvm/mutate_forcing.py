"""Mutation operators for the weather, the clock and the period: see ``mutate``, which holds the
others.

Some change entries of the INPUT. The others write the files of the stations anew, into a
folder of the mutant, and point the INPUT there.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta

import numpy as np

from wader.core.rules import InputProblem, NotApplicable
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_float, c_int, scan_date
from wader.models.dhsvm.forcing import MET, RAIN, TEMPERATURE, show
from wader.models.dhsvm.mutate import MUTATIONS, Mutated, MutationError, MutationInfo, _operator

FOLDER = "forcing"
Records = np.ndarray  # (record, 1 + numbers), the words of a station file


def _new_files(case: DhsvmCase, name: str, change: Callable[[Records], Records],
               what: str) -> Mutated:
    """A mutant with ``change`` applied to the records of every station in use."""
    f = case.forcing
    try:
        stations = f.require_used()
    except (InputProblem, NotApplicable) as exc:
        raise MutationError(f"the stations cannot be read: {exc}") from exc
    width = len(f.columns) + 1
    out = Mutated(MUTATIONS[name][0], {}, [f"{len(stations)} station files: {what}"])
    for s in stations:
        words = s.path.read_text(encoding="latin-1").split()
        if not words or len(words) % width:
            raise MutationError(f"{s.path} does not have {width - 1} numbers after each date")
        records = change(np.array(words, dtype=object).reshape(-1, width))
        file = s.path.name if f.gridded else f"{s.number:04d}_{s.path.name}"
        out.tree[f"{FOLDER}/{file}"] = "".join(
            " ".join(record) + "\n" for record in records.tolist()).encode("latin-1")
        if not f.gridded:
            out.values[MET, f"Station File {s.number}"] = f"{{out}}/{FOLDER}/{file}"
    if f.gridded:
        out.values[MET, "Met File Path"] = f"{{out}}/{FOLDER}/"
    return out


def _column(case: DhsvmCase, name: str) -> int:
    if name not in case.forcing.columns:
        raise MutationError(f"the station files have no {name}")
    return case.forcing.columns.index(name) + 1


def _scaled(column: int, factor: float, offset: float) -> Callable[[Records], Records]:
    def change(records: Records) -> Records:
        records[:, column] = [f"{float(v) * factor + offset:.9g}" for v in records[:, column]]
        return records
    return change


@_operator(MutationInfo(
    name="rain-in-mm",
    title="Write the precipitation in millimetres",
    targets=("DHSVM-MET-002",),
    description="Multiply the precipitation in every station file by 1000. DHSVM wants metres.",
    dhsvm="runs to the end with exit status 0 and the same warnings, with 1,000 times the rain",
))
def rain_in_mm(case: DhsvmCase, params: dict) -> Mutated:
    return _new_files(case, "rain-in-mm", _scaled(_column(case, RAIN), 1000, 0),
                      "precipitation in mm instead of m")


@_operator(MutationInfo(
    name="temperature-in-kelvin",
    title="Write the air temperature in kelvin",
    targets=("DHSVM-MET-002",),
    description=(
        "Add 273.15 to the air temperature in every station file. DHSVM wants degC."
    ),
    dhsvm="runs at about 280 degC with the same warnings: the snow melts, and next to nothing "
          "evaporates. It ends with exit status 0, or with 47 at the first step in which a cell is "
          "warmer than 300 K, 26.85 degC",
))
def temperature_in_kelvin(case: DhsvmCase, params: dict) -> Mutated:
    return _new_files(case, "temperature-in-kelvin",
                      _scaled(_column(case, TEMPERATURE), 1, 273.15),
                      "air temperature in K instead of degC")


@_operator(MutationInfo(
    name="gap-in-forcing",
    title="Take one record out of the station files",
    targets=("DHSVM-MET-004",),
    description=(
        "Take the record of one time step, number `step` from 0 (default 4), out of every "
        "station file, as in data with a missing hour."
    ),
    dhsvm="stops when the run comes to that step: it reads to the end of the first file, "
          "'Invalid date specified in', exit 23",
))
def gap_in_forcing(case: DhsvmCase, params: dict) -> Mutated:
    step = int(params.get("step", 4))
    steps = case.forcing.steps
    if not 0 <= step < steps.count:
        raise MutationError(f"step = {step}, but the run has the steps 0 to {steps.count - 1}")
    missing = steps.time(step)

    def change(records: Records) -> Records:
        keep = np.array([scan_date(word) != missing for word in records[:, 0]])
        if keep.all():
            raise MutationError(f"a station file has no record for {show(missing)}")
        return records[keep]
    return _new_files(case, "gap-in-forcing", change, f"without the record of {show(missing)}")


@_operator(MutationInfo(
    name="finer-forcing",
    title="Give the station files a shorter time step than the model",
    targets=("DHSVM-MET-004",),
    description=(
        "Divide each record into `parts` (default 3) records of equal length: each has an equal "
        "part of the precipitation and the same other numbers. This is right for a model with "
        "that time step; the INPUT keeps the longer one."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, and uses only the records "
          "at the times of its steps, so a third of the rain is left",
))
def finer_forcing(case: DhsvmCase, params: dict) -> Mutated:
    parts, steps = int(params.get("parts", 3)), case.forcing.steps
    if parts < 2 or steps.seconds % parts:
        raise MutationError(f"a time step of {steps.hours:g} hours does not have {parts} parts")
    water = [i + 1 for i, name in enumerate(case.forcing.columns) if name in (RAIN, "rain", "snow")]
    part = timedelta(seconds=steps.seconds // parts)

    def change(records: Records) -> Records:
        out = []
        for record in records.tolist():
            begin = scan_date(record[0])
            if begin is None:
                raise MutationError(f"{record[0]!r} is not a date")
            for i in water:
                record[i] = f"{float(record[i]) / parts:.9g}"
            out += [[f"{begin + k * part:%m/%d/%Y-%H:%M}", *record[1:]] for k in range(parts)]
        return np.array(out, dtype=object)
    return _new_files(case, "finer-forcing", change,
                      f"{parts} records for each, {steps.hours / parts:g} hours apart")


@_operator(MutationInfo(
    name="stations-beside-the-grid",
    title="Put the weather stations beside the grid",
    targets=("DHSVM-MET-001",),
    description=(
        "Swap the north and east coordinates of every station of the INPUT. For gridded forcing, "
        "which has its places from the names of its files, add 1 to the UTM zone."
    ),
    dhsvm="leaves out stations of the INPUT without a warning and runs to the end without any "
          "weather, with exit status 0; with gridded forcing it stops, 'No gridded met file is "
          "found within the basin boundary', exit 69",
))
def stations_beside_the_grid(case: DhsvmCase, params: dict) -> Mutated:
    f, values = case.forcing, {}
    if f.gridded:
        zone = c_int(case.config.get(MET, "UTM Zone", "") or "")
        if zone is None:
            raise MutationError("[METEOROLOGY] UTM Zone is not an integer")
        values[MET, "UTM Zone"] = str(zone + 1)
        changes = [f"UTM zone {zone} -> {zone + 1}"]
    else:
        for s in f.stations:
            north, east = (case.config.get(MET, f"{key} Coordinate {s.number}", "") or ""
                           for key in ("North", "East"))
            values[MET, f"North Coordinate {s.number}"] = east
            values[MET, f"East Coordinate {s.number}"] = north
        changes = [f"{len(f.stations)} stations: north and east coordinates swapped"]
        if not values:
            raise MutationError("the INPUT lists no station")
    return Mutated(MUTATIONS["stations-beside-the-grid"][0], {}, changes, values=values)


@_operator(MutationInfo(
    name="stray-forcing-file",
    title="Leave a copy of a forcing file in the folder of the gridded forcing",
    targets=("DHSVM-MET-001",),
    description=(
        "Point Met File Path to a folder with the forcing files, linked, and a copy of the first "
        "of them with '~' at the end of its name, as editors write one. Only for gridded forcing."
    ),
    dhsvm="does not look at what follows the coordinates in the name, takes the copy for one more "
          "station at the same place and runs to the end with exit status 0 and the same "
          "warnings; that station then counts twice",
))
def stray_forcing_file(case: DhsvmCase, params: dict) -> Mutated:
    f = case.forcing
    if not f.gridded:
        raise MutationError("the stations are listed in the INPUT, so DHSVM reads no folder")
    if not f.used:
        raise MutationError("DHSVM finds no file in the basin")
    folder, first = case.start_path(f.folder[0]), f.used[0].path.name
    out = Mutated(MUTATIONS["stray-forcing-file"][0], {}, [f"{first}~ beside {first}"],
                  values={(MET, "Met File Path"): f"{{out}}/{FOLDER}/"})
    out.links = {f"{FOLDER}/{name}": folder / name for name in f.names
                 if (folder / name).is_file()}
    out.tree[f"{FOLDER}/{first}~"] = f.used[0].path.read_bytes()
    return out


@_operator(MutationInfo(
    name="lapse-rate-sign",
    title="Leave out the minus sign of the temperature lapse rate",
    targets=("DHSVM-MET-003",),
    description=(
        "Write [CONSTANTS] Temperature Lapse Rate as a positive number, as many tables give it. "
        "DHSVM adds the rate times the difference in elevation, so it must be negative."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, warmer above the stations "
          "and colder below them",
))
def lapse_rate_sign(case: DhsvmCase, params: dict) -> Mutated:
    entry = ("CONSTANTS", "Temperature Lapse Rate")
    text = case.config.get(*entry, "") or ""
    rate = c_float(text)
    if case.option("Temperature lapse rate")[:8] != "CONSTANT" or not rate or rate > 0:
        raise MutationError(f"the INPUT has no negative temperature lapse rate ({text!r})")
    return Mutated(MUTATIONS["lapse-rate-sign"][0], {},
                   [f"temperature lapse rate {rate:g} -> {-rate:g} degC per metre"],
                   values={entry: f"{-rate:g}"})


@_operator(MutationInfo(
    name="meridian-of-utc",
    title="Set the time zone meridian for UTC and leave the stamps in local time",
    targets=("DHSVM-CFG-001",),
    description="Set [AREA] Time Zone Meridian to 0. The stamps of the forcing stay as they are.",
    dhsvm="runs to the end with exit status 0 and the same warnings; on Chiwawa its sun is then "
          "down for 19% of the shortwave, which it sets to 0",
))
def meridian_of_utc(case: DhsvmCase, params: dict) -> Mutated:
    entry = ("AREA", "Time Zone Meridian")
    text = case.config.get(*entry, "") or ""
    if not c_float(text):
        raise MutationError(f"Time Zone Meridian is {text!r} already, or not a number")
    return Mutated(MUTATIONS["meridian-of-utc"][0], {},
                   [f"time zone meridian {text} -> 0.0"], values={entry: "0.0"})


@_operator(MutationInfo(
    name="end-before-start",
    title="End the run before it starts",
    targets=("DHSVM-CFG-002",),
    description="Set [TIME] Model End to a day before Model Start.",
    dhsvm="reads its input, computes no time step, writes 'END OF MODEL RUN' and ends with exit "
          "status 0",
))
def end_before_start(case: DhsvmCase, params: dict) -> Mutated:
    start, end = case.period
    new = show(start - timedelta(days=1))
    return Mutated(MUTATIONS["end-before-start"][0], {},
                   [f"Model End {show(end)} -> {new}, a day before Model Start"],
                   values={("TIME", "Model End"): new})
