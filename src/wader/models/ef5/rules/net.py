"""The flow directions and the cells that EF5 finds with them (EF5-NET-001).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import numpy as np

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.ef5.case import Ef5Case
from wader.models.ef5.control import Task
from wader.models.ef5.network import CODINGS, Carved, Fit, Walk, fits, ways_to

MODEL = "ef5"
SRC = "chrimerss/EF5@ac5b513 "
ESRIS, OWNS = "ESRI", "TauDEM (EF5's own)"  # of CODINGS: with ESRIDDM=true, and with false

NET_001 = RuleInfo(
    id="EF5-NET-001",
    title="EF5 reads the flow directions as they are meant, and every cell above a gauge leads to "
          "it",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "EF5 computes nothing but the cells whose flow directions lead to a gauge. It takes the "
        "numbers of DDM for the codes of ESRI with ESRIDDM=true, and for its own ones, which are "
        "those of TauDEM, with false. It stops at a number that its coding does not have (L0). "
        "But the codes of GRASS (1 to 8) all look like its own, and those of WhiteboxTools (1 to "
        "128) like those of ESRI: every direction is turned then, a handful of cells lead to the "
        "gauge, and EF5 ends as after a good run (L1). The drainage area shows which coding is "
        "meant, because it has to grow from each cell to the next one. The flow accumulation "
        "also says how many cells there are above a gauge: if fewer lead to it, a hole or a loop "
        "in the directions cuts off the others, and their water is missing. EF5 crashes if more "
        "lead to it than the flow accumulation says, and at a gauge that is on no cell."
    ),
    evidence=(
        Evidence(
            "With ESRIDDM=true EF5 accepts 0, 1, 2, 4, 8, 16, 32, 64 and 128 and turns them into "
            "its own codes, with false 0 to 8 as they are: 1 is east, and the others follow "
            "counter-clockwise. 0 becomes a missing value. At any other number it writes an "
            "error and computes nothing; the exit status is 0.",
            Status.VERIFIED_SOURCE,
            SRC + "BasicGrids.cpp:110-125, 1331-1417; Defines.h:29-39; "
                  "ExecutionController.cpp:45-47; EF5.cpp:52",
        ),
        Evidence(
            "A cell without a value in one of the DEM, the directions and the flow accumulation "
            "has none in the other two either.",
            Status.VERIFIED_SOURCE,
            SRC + "BasicGrids.cpp:1419-1434",
        ),
        Evidence(
            "From the gauge with the largest flow accumulation on EF5 goes against the directions "
            "from cell to cell, and then does the same for each gauge that it has not met. All "
            "other cells are left out. It gives the number that it has found, but does not "
            "compare it with anything ('Walked N (out of M) nodes').",
            Status.VERIFIED_SOURCE,
            SRC + "BasicGrids.cpp:824-1089, 1115-1323",
        ),
        Evidence(
            "It makes room in its memory for as many cells as the flow accumulation at the gauge "
            "says, one more with SELFFAM=false, and does not test that this is enough.",
            Status.VERIFIED_SOURCE,
            SRC + "BasicGrids.cpp:924-935, 1050-1055",
        ),
        Evidence(
            "It takes CELLX and CELLY as they are. A gauge by LAT and LON that is not on the grid "
            "is left out, with a warning. With PROJ=LAEA it turns LAT and LON into a projection "
            "with its centre at 45 N, 100 W, whatever the grids are in.",
            Status.VERIFIED_SOURCE,
            SRC + "BasicGrids.cpp:661-677, 815-822; LAEAProjection.cpp:7-11, 38-53",
        ),
        Evidence(
            "wader finds the same cells as EF5, and foresees the same crashes and errors. That "
            "was tested on 35,000 small random terrains, with holes, loops, wrong codes, wrong "
            "flow accumulations and misplaced gauges: the cells, the counts in EF5's log and the "
            "parameters that each cell gets were the same in all of them. So were the cells above "
            "each of the 9,272 gauges of EF5's own synthetic domain, 2.4 million in all.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_network.py::test_ef5_finds_the_same_cells runs 300 more terrains, and "
            "tests/test_ef5_runs.py::test_ef5s_own_domain a smaller domain (2026-12-29)",
        ),
        Evidence(
            "Camp Branch with its directions in the codes of GRASS and ESRIDDM=false, or in those "
            "of WhiteboxTools and ESRIDDM=true: EF5 ends with exit status 0, finds 1 of 4,276 "
            "cells, and has no flow. With one hole in the main stem it finds 1,082 cells, and the "
            "outlet has 1.08 instead of 3.91 mm in ten days; a loop does the same. The log has "
            "one error, that some other gauge has no parameters, because that one is no longer "
            "upstream of the outlet; with a single gauge it has none.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_runs_every_mutant, "
            "::test_with_one_gauge_ef5_says_nothing_of_wrong_directions, "
            "::test_a_loop_cuts_off_what_is_above_it (2026-12-29)",
        ),
        Evidence(
            "A gauge on a cell without a value, a loop that a gauge is part of, and a flow "
            "accumulation that is too small (in km2, or without the cell itself and "
            "SELFFAM=true) make EF5 crash. If the missing value is not below 0, a gauge on such a "
            "cell gives an error in the log and no flow. CELLX or CELLY outside of the grid made "
            "it crash in about 60% of the random cases; in the others it went on with what it "
            "found in its memory.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_crashes_as_the_rule_says, "
            "::test_a_gauge_beside_the_grid, "
            "tests/test_ef5_network.py::test_a_gauge_on_a_cell_without_data (2026-12-29)",
        ),
    ),
    mutations=("grass-directions", "whitebox-directions", "hole-in-the-directions"),
    params={"least_growing_share": 0.85, "most_lost_share": 0.01},
    reasons={
        "least_growing_share": (
            "Read as they are meant, the directions of Camp Branch let the drainage area grow "
            "along all steps from cell to cell. Read in a wrong coding it grows along 46% of them "
            "(GRASS and WhiteboxTools), and never along more than 77%. The accumulations of "
            "GRASS's r.watershed belong to its directions only roughly if it spreads the flow "
            "over several cells: along 93 to 97% of the steps in runs by hand on Camp Branch and "
            "Chiwawa, and 74% at most in a wrong coding. 0.85 lies between the two for these two "
            "basins. In simple terrain a wrong coding does better, 95% in a valley with straight "
            "sides: then the lost cells are reported, but not that the coding is wrong."),
        "most_lost_share": (
            "Fewer cells are a warning, not an error. A preprocessor can leave out a few cells at "
            "the edge of the basin; they carry about as much of the water as their share of the "
            "area. DHSVM-NET-014 has the same limit."),
    },
)


def directions(case: Ef5Case, least: float) -> tuple[str, dict[str, Fit], list[str]]:
    """The coding that EF5 reads the directions in, how well it fits the flow accumulation, and the
    codings that fit, the best one first. The others are looked at only if EF5's does not fit."""
    g = case.basic_grids
    mine = ESRIS if case.basic.esri else OWNS
    fit = fits(g.dem, g.ddm, g.fam, [mine])
    if not fit[mine].knows or fit[mine].grows < least:
        fit |= fits(g.dem, g.ddm, g.fam, [name for name in CODINGS if name != mine])
    good = sorted((n for n, f in fit.items() if f.knows and f.grows >= least),
                  key=lambda n: -fit[n].grows)
    return mine, fit, good


def _cells(n: int) -> str:
    return f"{n:,} cell{'s' * (n != 1)}"


def _switch(case: Ef5Case) -> str:
    return f"ESRIDDM={'true' if case.basic.esri else 'false'}"


def _advice(good: list[str]) -> str:
    if not good:
        return ""
    if good[0] in (ESRIS, OWNS):
        return f" Write ESRIDDM={'true' if good[0] == ESRIS else 'false'}."
    return " No ESRIDDM fits them: turn them into the codes of ESRI, with ESRIDDM=true."


def _promised(case: Ef5Case, walk: Walk) -> int | None:
    """How many cells the flow accumulation has above a gauge, itself included, or None if it does
    not count cells."""
    t = case.terrain
    if not t.counts_cells:
        return None
    least = t.least
    return int(walk.gauge.accumulation + 1 - least
               - sum(p.accumulation - least for p in walk.shut))  # nothing above them is wanted


def _where_lost(case: Ef5Case, carved: Carved, walk: Walk, lost: int) -> tuple[str, dict]:
    """Where the lost cells are missing. A cell that EF5 has found lacks some if its flow
    accumulation is more than what the cells bring that lead to it. So cells of another basin,
    which nobody misses, do not count."""
    t, fam = case.terrain, case.basic_grids.fam
    down, columns = t.down, t.fam.shape[1]
    # how many cells drain through each cell, itself included
    count = np.where(fam.there, np.abs(fam.data).astype("f8") + 1 - t.least, 0).ravel()
    leads = np.flatnonzero(down >= 0)
    short = count - 1 - np.bincount(down[leads], count[leads], len(down))
    there = t.there.ravel()
    less = int((short[there] < 0).sum())
    # one that spreads the flow does so in 30% of the cells of Camp Branch, and a mistake in one
    # direction gives one such cell
    if less > max(5, there.sum() / 10):
        return (f" But the flow accumulation does not come from these directions: at {less:,} "
                "cells it is less than what they bring there. Look first whether the "
                f"{walk.cells:,} cells that EF5 finds are the whole basin. If they are, no cell is "
                "lost, and the flow accumulation spreads the flow over several cells, as "
                "r.watershed of GRASS does without -s: compute it again from these directions. If "
                "they are not, the directions or their coding are wrong, and a new flow "
                "accumulation would only hide that."), {}
    cells = ways_to(down, walk.gauge.cell)
    cells = cells[(carved.owner[cells] >= 0) & (short[cells] > 0)]
    cells = cells[np.argsort(-short[cells], kind="stable")[:5]]
    places = [(*divmod(int(c), columns), int(short[c])) for c in cells]
    if not places:
        return "", {}
    row, column, n = places[0]
    they = f"{n:,} of them" if n < lost else "It" if n == 1 else "They"
    source = _from(case, short, row, column, n)
    return f" {they} should come in at row {row}, column {column}, {source}.", {
        "missing_at": [{"row": r, "column": c, "cells": n} for r, c, n in places]}


def _from(case: Ef5Case, short: np.ndarray, row: int, column: int, n: int) -> str:
    """The cell beside a place that should lead there with ``n`` cells, and why it does not."""
    t, grids = case.terrain, case.basic_grids
    rows, columns = t.fam.shape
    found, edge = [], False
    for r in range(row - 1, row + 2):
        for c in range(column - 1, column + 2):
            if not (0 <= r < rows and 0 <= c < columns):
                edge = True
                continue
            to = int(t.down[r * columns + c])
            if (r, c) == (row, column) or to == row * columns + column:
                continue
            lacking = [name for name, g in (
                ("DEM", grids.dem), ("directions", grids.ddm), ("flow accumulation", grids.fam))
                if not g.there[r, c]]
            if lacking:
                why = f"which has no value in the {' and the '.join(lacking)}"
            elif to < 0 and t.codes[r, c] not in CODINGS[OWNS]:
                why = f"which has no direction (it holds {float(grids.ddm.data[r, c]):g})"
            elif to < 0:
                why = "which points out of the grid"
            elif _goes_round(t.down, to):
                why = "whose way leads into a loop"
            elif short[to] < 0:  # it brings more there than the flow accumulation has
                why = f"which leads to row {to // columns}, column {to % columns} instead"
            else:
                continue
            known = bool(grids.fam.there[r, c])
            as_many = known and abs(float(grids.fam.data[r, c])) + 1 - t.least == n
            found.append((not as_many, known, r, c, why))
    if found:
        *_, r, c, why = min(found)
        return f"from row {r}, column {c}, {why}"
    if edge:
        return "from beyond the edge of the grid"
    return ("and nothing beside it explains that: the flow accumulation may come from a larger "
            "map, or from other directions")


def _goes_round(down: np.ndarray, cell: int) -> bool:
    seen = set()
    while cell >= 0 and cell not in seen:
        seen.add(cell)
        cell = int(down[cell])
    return cell >= 0


def network_is_whole(case: Ef5Case, task: Task) -> bool:
    """Whether the directions are read as they are meant, every gauge is on a cell, and no cell is
    lost, so that a gauge which EF5 finds above no other one does lie above none."""
    mine, fit, _ = directions(case, NET_001.params["least_growing_share"])
    carved = case.carved(task)
    return not (fit[mine].grows < NET_001.params["least_growing_share"] or carved.outside or any(
        not case.terrain.has_value(p.cell) for p in carved.gauges)) and all(
        (n := _promised(case, walk)) is None or n <= walk.cells
        for walk in carved.walks)


def _basins(case: Ef5Case) -> list[Task]:
    return list({t.basin.name: t for t in case.tasks if t.style != "make_basic"}.values())


@register(MODEL, NET_001)
def check_net_001(case: Ef5Case, params: dict) -> CheckOutput:
    t = case.terrain
    least_growing = float(params["least_growing_share"])
    mine, fit, good = directions(case, least_growing)
    metrics = {"growing_share": {name: round(f.grows, 4) for name, f in fit.items() if f.knows}}
    findings: list[Finding] = []

    def found(message: str, level: str = "L1", severity: Severity = Severity.ERROR,
              where: dict | None = None, values: dict | None = None) -> None:
        findings.append(Finding(NET_001.id, severity, message, where or {}, values or {}, level))

    if t.refused:
        code, row, column, n = t.refused
        meant = f" They are the codes of {good[0]}." if good else ""
        found(f"The directions hold {code} at row {row}, column {column}, which is no code with "
              f"{_switch(case)}; that goes for {_cells(n)}. EF5 computes nothing and ends with "
              f"exit status 0.{meant}{_advice(good)}", "L0",
              where={"row": row, "column": column}, values={"code": code, "cells": n})
        return CheckOutput("EF5 stops at the directions", findings, metrics)

    wrong = fit[mine].grows < least_growing
    said, judged, incomplete = [], True, 0
    for task in _basins(case):
        carved = case.carved(task)
        _gauges(case, task, carved, found)
        full = False
        for walk in carved.walks:
            name, n = walk.gauge.gauge.name, walk.cells
            promised = _promised(case, walk)
            if carved.trouble == "loop" and walk is carved.walks[-1]:
                continue
            of = "" if promised is None else f" of {promised:,}"
            said.append(f"{f'{n:,}{of} cells' if of else _cells(n)} lead{'s' * (n == 1)} to gauge "
                        f"{name}")
            judged = judged and promised is not None
            lost = 0 if promised is None else promised - n
            if lost > 0 and not wrong:
                share = lost / promised
                incomplete += 1
                text, where = (_where_lost(case, carved, walk, lost) if incomplete <= 5
                               else ("", {}))
                found(f"{lost:,} of the {promised:,} cells that the flow accumulation has above "
                      f"gauge {name} {'does' if lost == 1 else 'do'} not lead to it ({share:.1%}). "
                      f"EF5 leaves {'it' if lost == 1 else 'them'} out, and "
                      f"{'its' if lost == 1 else 'their'} water too.{text}", where=where,
                      severity=Severity.ERROR if share > float(params["most_lost_share"])
                      else Severity.WARNING, values={"lost": lost, "above": promised})
            if walk.count > walk.room and not full:
                full = True
                found(f"EF5 finds {_cells(walk.count)} up to gauge {name}, and makes room for "
                      f"{walk.room:,}, the flow accumulation at the gauge"
                      f"{'' if case.basic.counts_itself else ' and one'}. It writes the others "
                      "beyond its memory, and crashes. FAM has to count the cells above each "
                      "cell, with itself and SELFFAM=true or without and SELFFAM=false.",
                      values={"cells": walk.count, "room": walk.room})
    if wrong:
        better = (f", but they are those of {good[0]}: read like that, the drainage area grows "
                  f"along {fit[good[0]].grows:.0%} of the steps from cell to cell, and read as "
                  f"EF5 does along {fit[mine].grows:.0%}." if good else
                  f". Read like that, the drainage area grows along {fit[mine].grows:.0%} of the "
                  "steps from cell to cell only, and in no coding that wader knows along "
                  f"{least_growing:.0%} of them: the directions and the flow accumulation do not "
                  "belong together.")
        findings.insert(0, Finding(
            NET_001.id, Severity.ERROR,
            f"EF5 reads the directions as the codes of {mine}, with {_switch(case)}{better} EF5 "
            f"does not notice: {_several(said) or 'it finds no cells'}.{_advice(good)}", {},
            {"growing_share": fit[mine].grows}, "L1"))
    elif not judged:
        found(f"The flow accumulation does not count cells: its least value is {t.least:g}, not 0 "
              "or 1. So wader cannot tell whether EF5 finds all cells above a gauge.",
              severity=Severity.INFO)
    out_of = f"the directions are read as the codes of {mine}"
    return CheckOutput(f"{out_of}; {_several(said)}" if said else out_of, findings, metrics)


def _several(said: list[str]) -> str:
    more = len(said) - 3
    return "; ".join(said[:3]) + (f"; and {more:,} more gauge{'s' * (more != 1)}" * (more > 0))


def _gauges(case: Ef5Case, task: Task, carved: Carved, found) -> None:
    """Gauges that EF5 cannot start from."""
    t = case.terrain
    rows, columns = t.fam.shape
    hint = (" With PROJ=LAEA it turns LAT and LON into its own projection, with the centre at "
            "45 N, 100 W; on another grid give CELLX and CELLY."
            if case.basic.projection == "laea" else "")
    where = carved.where
    stops = "" if carved.trouble != "parameters" else (
        f"stops at gauge {where.name}, which has no parameters, and computes "
        f"{'only what it has found until then' if carved.walks else 'nothing'}.")
    for gauge in carved.outside:
        rest = ("EF5 has no other gauge, and crashes." if not carved.gauges else
                f"EF5 leaves it out, with a warning{f', and {stops}' if stops else '.'}")
        found(f"Gauge {gauge.name} is not on the grid, by its LAT and LON. {rest}{hint}")
    if carved.trouble == "off the grid" and where not in carved.outside:
        found(f"Gauge {where.name} is at column {where.column}, row {where.row}, and the grid has "
              f"{columns} columns and {rows} rows, counted from 0. EF5 does not test that: it "
              "takes what lies in its memory there, and crashes or goes on with it.")
        return
    if carved.trouble == "loop":
        found(f"The way from gauge {where.name} leads back to it. EF5 follows it round and round "
              "until it leaves its memory, and crashes.")
        return
    for placed in carved.gauges:
        if t.has_value(placed.cell):
            continue
        row, column = divmod(placed.cell, columns)
        if stops:
            what = f"Before it gets there, EF5 {stops}"
        elif carved.crashes:
            what = "EF5 crashes."
        else:
            what = "EF5 logs an error, turns the routing off and has no flow at all."
        found(f"Gauge {placed.gauge.name} is on a cell without a value, at row {row}, column "
              f"{column}. {what}", where={"row": row, "column": column})
