"""Mutation operators: write a copy of an EF5 setup with one known error in it.

Each operator names the rule that must catch it and says what EF5 itself does with the mutant
(``MutationInfo.ef5``); ``tests/test_ef5_runs.py`` checks that by running EF5.

A mutant is a new control file, with new files for those that the error is in; their names end with
that of the mutation, so that several mutants can share a directory. All other entries stay as they
are, so EF5 has to be started in the same directory as for the original.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wader.core.rules import MutationError, spare
from wader.models.ef5.case import Ef5Case
from wader.models.ef5.control import LONGEST, Control, Entry, Task, atof, say_time
from wader.models.ef5.forcing import KINDS, files
from wader.models.ef5.grids import Grid, read_grid, why_unreadable, write_asc, write_tif
from wader.models.ef5.network import CODINGS, OWN, ways_to


@dataclass(frozen=True)
class MutationInfo:
    name: str
    title: str
    targets: tuple[str, ...]
    description: str
    ef5: str  # what EF5 does with the mutant


@dataclass
class Mutated:
    info: MutationInfo
    changes: list[str] = field(default_factory=list)
    # new text for entries of the control file; "{out}" stands for the directory of the mutant
    values: dict[Entry, str] = field(default_factory=dict)
    # grids of the mutant's own by file name: the numbers, and the grid whose place they have
    grids: dict[str, tuple[np.ndarray, Grid]] = field(default_factory=dict)
    links: dict[str, Path] = field(default_factory=dict)  # by path below its directory


Operator = Callable[[Ef5Case, Task, MutationInfo], Mutated]
MUTATIONS: dict[str, tuple[MutationInfo, Operator]] = {}


def _operator(info: MutationInfo) -> Callable[[Operator], Operator]:
    def deco(fn: Operator) -> Operator:
        MUTATIONS[info.name] = (info, fn)
        return fn
    return deco


def _entries(case: Ef5Case, kind: str, name: str, key: str) -> list[Entry]:
    found = case.control.find(kind, name, key)
    if not found:
        raise MutationError(f"[{kind} {name}] has no {key.upper()}")
    return found


# --------------------------------------------------------------------- directions
def _new_directions(case: Ef5Case, info: MutationInfo, data: np.ndarray, esri: bool,
                    changes: list[str]) -> Mutated:
    ddm = case.basic_grids.ddm
    asc = case.basic.ddm.lower().endswith(".asc")
    name = f"directions.{info.name}.{'asc' if asc else 'tif'}"
    header = next(h for h, _ in reversed(case.control.sections) if h.kind.lower() == "basic")
    return Mutated(info, changes, {
        _entries(case, "basic", header.name, "ddm")[-1]: f"{{out}}/{name}",
        _entries(case, "basic", header.name, "esriddm")[-1]: "true" if esri else "false"},
        {name: (data, ddm)})


def _recoded(case: Ef5Case, info: MutationInfo, coding: str, esri: bool) -> Mutated:
    codes, nodata = case.terrain.codes, case.basic_grids.ddm.nodata
    back = {way: code for code, way in CODINGS[coding].items()}
    data = np.full(codes.shape, nodata, "f4")
    for own, way in OWN.items():
        data[codes == own] = back[way]
    n = int(np.isin(codes, list(OWN)).sum())
    return _new_directions(case, info, data, esri, [
        f"wrote the directions of {n:,} cells in the codes of {coding}, with "
        f"ESRIDDM={'true' if esri else 'false'}"])


@_operator(MutationInfo(
    name="grass-directions",
    title="Give the directions in the codes of GRASS as those of EF5",
    targets=("EF5-NET-001",),
    description=("The directions stay the same, but they are written as r.watershed of GRASS does, "
                 "1 for north-east and on counter-clockwise, with ESRIDDM=false. EF5 has 1 for "
                 "east then, so it turns every direction by 45 degrees."),
    ef5="runs to the end with exit status 0, finds next to no cells, and has next to no flow",
))
def grass_directions(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _recoded(case, info, "GRASS", False)


@_operator(MutationInfo(
    name="whitebox-directions",
    title="Give the directions in the codes of WhiteboxTools as those of ESRI",
    targets=("EF5-NET-001",),
    description=("Both have the powers of 2 from 1 to 128, clockwise, but WhiteboxTools begins in "
                 "the north-east and ESRI in the east. EF5 finds only codes that it knows."),
    ef5="runs to the end with exit status 0, finds next to no cells, and has next to no flow",
))
def whitebox_directions(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _recoded(case, info, "WhiteboxTools", True)


@_operator(MutationInfo(
    name="hole-in-the-directions",
    title="Take the direction from one cell of the main stem",
    targets=("EF5-NET-001",),
    description=("The cell is the first one up from the outlet through which three quarters of the "
                 "basin or less drain."),
    ef5="runs to the end with exit status 0 and leaves out all cells above that one",
))
def hole_in_the_directions(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    carved, down = case.carved(task), case.terrain.down
    if not carved.walks:
        raise MutationError("EF5 finds no cells above a gauge")
    if carved.trouble == "loop":
        raise MutationError("the outlet is part of a loop")
    cells = ways_to(down, carved.walks[0].gauge.cell)
    above = np.zeros(len(down), "i8")
    for cell in cells[::-1].tolist():  # the cells come in the order of their way to the gauge
        above[cell] += 1
        if cell != cells[0]:
            above[down[cell]] += above[cell]
    at, most = int(cells[0]), int(above[cells[0]])
    while above[at] > 0.75 * most:
        up = np.flatnonzero(down == at)
        up = up[above[up] > 0]
        if not len(up):
            raise MutationError("no cell of the main stem drains less than three quarters")
        at = int(up[np.argmax(above[up])])
    ddm = case.basic_grids.ddm
    data = ddm.data.copy()
    data.flat[at] = 0 if np.isnan(ddm.nodata) else ddm.nodata
    row, column = divmod(at, data.shape[1])
    return _new_directions(case, info, data, case.basic.esri, [
        f"the cell at row {row}, column {column}, has no direction; {above[at]:,} of {most:,} "
        "cells drain through it"])


# ------------------------------------------------------------------------ weather
def _forcing_folder(case: Ef5Case, info: MutationInfo, task: Task, key: str,
                    links: dict[str, Path], changes: list[str]) -> Mutated:
    forcing = task.forcing[key]
    entry = _entries(case, f"{forcing.kind}forcing", forcing.name, "loc")[-1]
    folder = f"{key}.{info.name}"
    return Mutated(info, changes, {entry: f"{{out}}/{folder}"},
                   links={f"{folder}/{name}": path for name, path in links.items()})


def _there(case: Ef5Case, task: Task, key: str) -> dict[str, Path]:
    """The files that EF5 reads for a forcing, by their names in its folder."""
    forcing = task.forcing[key]
    names = {name: name[len(forcing.folder) + 1:] for name in files(task, key)}
    out = {short: case.path(name) for name, short in names.items()
           if why_unreadable(case.path(name), forcing.type) is None}
    if not out:
        raise MutationError(f"the case has no files of {KINDS[key][0]}")
    return out


def _without_the_greatest(case: Ef5Case, task: Task, info: MutationInfo, key: str) -> Mutated:
    kind = task.forcing[key].type
    if kind not in ("asc", "tif", "bif"):
        raise MutationError(f"wader does not read files of the type {kind}")
    there = _there(case, task, key)

    def mean(path: Path) -> float:
        data = read_grid(path, kind).data
        return float(data[data > 0].sum()) / data.size

    name = max(there, key=lambda n: mean(there[n]))
    steps = next(u.steps for n, u in files(task, key).items() if n.endswith("/" + name))
    del there[name]
    return _forcing_folder(case, info, task, key, there, [
        f"there is no {name}, the file of the greatest {KINDS[key][0]}, for the time step that "
        f"ends at {say_time(steps[0])}"])


@_operator(MutationInfo(
    name="missing-rain-file",
    title="Leave out the file of the wettest time step",
    targets=("EF5-MET-001",),
    description="All other files of precipitation are there.",
    ef5="runs to the end with exit status 0 and takes the time step for a dry one",
))
def missing_rain_file(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _without_the_greatest(case, task, info, "precip")


@_operator(MutationInfo(
    name="missing-pet-file",
    title="Leave out the file of the greatest evapotranspiration",
    targets=("EF5-MET-001",),
    description="All other files of evapotranspiration are there.",
    ef5="runs to the end with exit status 0; missingQPE in results.json is 0, and only a line of "
        "the log names the file",
))
def missing_pet_file(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _without_the_greatest(case, task, info, "pet")


@_operator(MutationInfo(
    name="rain-named-after-the-beginning",
    title="Name the files of precipitation after the beginning of their intervals",
    targets=("EF5-MET-001",),
    description=("The file of the hour from 5 to 6 is named after 5 h. EF5 takes the time in a "
                 "name for the end of the interval."),
    ef5="runs to the end with exit status 0; all rain comes one interval early, and the last file "
        "is missing",
))
def rain_named_after_the_beginning(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    forcing, there = task.forcing["precip"], _there(case, task, "precip")
    links, before = {}, task.begin
    for name, use in files(task, "precip").items():
        short = name[len(forcing.folder) + 1:]
        if short in there:
            links[forcing.file.at(before)] = there[short]
        before = use.until
    return _forcing_folder(case, info, task, "precip", links, [
        f"each file of precipitation is named {forcing.every} earlier"])


# --------------------------------------------------------------------- parameters
def _parameter(case: Ef5Case, task: Task, info: MutationInfo, part: str, name: str, text: str,
               change: str, share: float | None = None) -> Mutated:
    """Another number for a parameter, for all gauges, and with ``share`` a grid of one value."""
    sets = task.sets.get(part)
    kind = f"{sets.model}paramset" if sets else ""
    if sets is None or not case.control.find(kind, sets.name, name):
        raise MutationError(f"the case has no parameter {name.upper()}")
    if name in sets.grids:
        raise MutationError(f"the case has a grid for {name.upper()} already")
    entries = _entries(case, kind, sets.name, name)
    out = Mutated(info, [change], {entry: text for entry in entries})
    if share is not None:
        dem = case.basic_grids.dem
        file = f"{name}.{info.name}.tif"
        out.values[entries[-1]] = f"{text}\n{name.upper()}_GRID={{out}}/{file}"
        nodata = np.float32(-9999)
        like = Grid(dem.data, nodata, dem.cell, dem.left, dem.top, dem.bottom, dem.right, dem.tags)
        out.grids[file] = (np.where(case.terrain.there, np.float32(share), nodata), like)
    return out


@_operator(MutationInfo(
    name="impervious-grid-in-percent",
    title="Give the impervious share as a grid in percent",
    targets=("EF5-PAR-001",),
    description="IM is 1, and IM_GRID has 10 in every cell for 10%.",
    ef5="runs to the end with exit status 0 and takes every cell for wholly impervious",
))
def impervious_grid_in_percent(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _parameter(case, task, info, "water", "im", "1",
                      "IM=1 with a grid of 10 in every cell", 10.0)


@_operator(MutationInfo(
    name="impervious-share-as-number",
    title="Give the impervious share as a number from 0 to 1",
    targets=("EF5-PAR-001",),
    description="IM is 0.1 for a tenth of each cell. Without a grid EF5 takes it for a percentage.",
    ef5="runs to the end with exit status 0 and takes 0.1% of each cell for impervious",
))
def impervious_share_as_number(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _parameter(case, task, info, "water", "im", "0.1", "IM=0.1 without a grid")


@_operator(MutationInfo(
    name="soil-water-as-grid",
    title="Give the soil water at the start as a grid",
    targets=("EF5-PAR-001",),
    description="IWU is 1, and IWU_GRID has 50 in every cell for 50% of WM.",
    ef5="runs to the end with exit status 0 and starts with dry soil",
))
def soil_water_as_grid(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _parameter(case, task, info, "water", "iwu", "1",
                      "IWU=1 with a grid of 50 in every cell", 50.0)


@_operator(MutationInfo(
    name="interflow-in-mm",
    title="Give the interflow at the start in mm",
    targets=("EF5-PAR-001",),
    description="ISU is 1 for 1 mm. EF5 takes it for mm per second.",
    ef5="runs to the end with exit status 0 and lets metres of water out of the ground",
))
def interflow_in_mm(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _parameter(case, task, info, "routing", "isu", "1", "ISU=1")


def _scaled(case: Ef5Case, task: Task, info: MutationInfo, name: str, factor: float,
            needs_grid: bool = False) -> Mutated:
    """The numbers of a parameter of the water balance times a factor, for all gauges."""
    sets = task.sets["water"]
    entries = _entries(case, f"{sets.model}paramset", sets.name, name)
    if needs_grid and name not in sets.grids:
        raise MutationError(f"the case has no grid for {name.upper()}")
    values = {entry: f"{atof(entry.value) * factor:.9g}" for entry in entries}
    said = ", ".join(dict.fromkeys(values.values()))
    return Mutated(info, [f"{name.upper()}={said}"], values)


@_operator(MutationInfo(
    name="soil-capacity-in-m",
    title="Give the water capacity of the soil in metres",
    targets=("EF5-PAR-001",),
    description="WM is a thousandth of what it was. EF5 takes it for millimetres.",
    ef5="runs to the end with exit status 0; the soil holds next to nothing, and more water runs "
        "off",
))
def soil_capacity_in_m(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _scaled(case, task, info, "wm", 1e-3)


@_operator(MutationInfo(
    name="conductivity-in-m-per-s",
    title="Give the conductivity of the soil in metres per second",
    targets=("EF5-PAR-001",),
    description="FC is divided by 3,600,000. EF5 takes it for mm per hour.",
    ef5="runs to the end with exit status 0 and lets no water into the ground beyond what the soil "
        "keeps: all of it runs off on the ground",
))
def conductivity_in_m_per_s(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _scaled(case, task, info, "fc", 1 / 3.6e6)


@_operator(MutationInfo(
    name="whole-capacity-beside-a-grid",
    title="Give the water capacity of the soil as a number and as a grid",
    targets=("EF5-PAR-001",),
    description=("WM is 200 times what it was, as if it were 200 mm for want of a grid, and "
                 "WM_GRID holds the capacity in mm. EF5 multiplies the two."),
    ef5="runs to the end with exit status 0; the soil holds metres of water, and less runs off",
))
def whole_capacity_beside_a_grid(case: Ef5Case, task: Task, info: MutationInfo) -> Mutated:
    return _scaled(case, task, info, "wm", 200.0, needs_grid=True)


# ----------------------------------------------------------------------- writing
def mutate_case(case: Ef5Case, name: str, out_dir: str | Path,
                params: dict | None = None) -> tuple[Path, Mutated]:
    """Write the mutant's files and its control file, ``out_dir/control.<name>.txt``. The
    operators work on the first task that simulates, and have no parameters."""
    if name not in MUTATIONS:
        raise MutationError(f"unknown mutation {name!r}; choose from {', '.join(MUTATIONS)}")
    if params:
        raise MutationError(f"{name} has no parameter {', '.join(params)}")
    if not case.simulations:
        raise MutationError("no task of the case simulates")
    info, fn = MUTATIONS[name]
    mutated = fn(case, case.simulations[0], info)
    root = Path(out_dir).resolve()
    control = root / f"control.{name}.txt"
    basic, sets = case.basic, [s for task in case.tasks for s in task.sets.values()]
    spare((case.control_path, *mutated.links.values(), *map(case.path, (
        basic.dem, basic.ddm, basic.fam, *(e.value for s in sets for e in s.grids.values())))),
        (control, *(root / file for file in (*mutated.grids, *mutated.links))))
    root.mkdir(parents=True, exist_ok=True)
    values = {entry: text.replace("{out}", str(root)) for entry, text in mutated.values.items()}
    for path in [text.split("=")[-1] for text in values.values() if str(root) in text]:
        if " " in path or len(path) > LONGEST:
            raise MutationError(f"EF5 cannot read the path {path}: it has a space, or more than "
                                f"{LONGEST} characters; choose another output directory")
    for file, (data, like) in mutated.grids.items():
        (write_asc if file.endswith(".asc") else write_tif)(root / file, data, like)
    for folder in {(root / file).parent for file in mutated.links}:
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():  # of the same mutation of another case
            if old.is_symlink():
                old.unlink()
    for file, source in mutated.links.items():
        target = root / file
        try:
            target.symlink_to(source.resolve())
        except OSError:  # no symbolic links here: copy instead
            shutil.copyfile(source, target)
    text = case.control.with_values(values)
    Control.read(text)  # EF5 accepts it
    control.write_bytes(text.encode("latin-1"))
    return control, mutated
