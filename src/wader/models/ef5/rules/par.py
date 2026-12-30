"""The parameters of the water balance and the routing (EF5-PAR-001).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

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
from wader.models.ef5.case import Ef5Case
from wader.models.ef5.control import DatedName, Number, ParameterSet, Task
from wader.models.ef5.grids import Grid, why_unreadable
from wader.models.ef5.parameters import (
    MEANINGS,
    STARTS,
    ZERO,
    InCells,
    Meaning,
    in_cells,
    numbers_for,
)
from wader.models.ef5.rules.net import network_is_whole

MODEL = "ef5"
SRC = "chrimerss/EF5@ac5b513 "
PERCENT = {"im": "of each cell", "iwu": "of WM", "igw": "of HMAXAQ"}  # as numbers without a grid
STATES = {  # the state file that takes the place of a parameter at the start
    ("crest", "iwu"): "crest_SM", ("crestphys", "iwu"): "crestphys_SM",
    ("crestphys", "igw"): "crestphys_GW", ("kw", "isu"): "kwr_IR"}
WITHOUT = {"iwu": "the soil starts dry", "igw": "there is no groundwater at the start",
           "isu": "there is no interflow at the start"}

PAR_001 = RuleInfo(
    id="EF5-PAR-001",
    title="The parameters of EF5 are in the units that it takes, none has an impossible value, and "
          "each one has an effect",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "EF5 takes a parameter as a number, and multiplies it by a grid if there is one. It does "
        "not test the units, and replaces some impossible values without saying so. IM is a "
        "percentage as a number alone, and a factor beside IM_GRID, where the product has to be a "
        "share of 1: a grid in percent with IM=1 makes every cell wholly impervious. IWU, IGW and "
        "ISU have no effect at all if they have a grid. ISU is in mm per second, which the manual "
        "does not say, so 1 is metres of water. WM in metres and FC in metres per second run like "
        "any other number. EF5 ends as after a good run each time. A cell in which a grid has no "
        "value is not judged yet, and passes: EF5 multiplies the number by the missing value "
        "there, mostly -9999, and replaces only some of the products. The summary says how many "
        "such cells there are. A gauge that lies above no "
        "other one and has no parameters stops the search for cells (L0/L1)."
    ),
    evidence=(
        Evidence(
            "The parameter of a cell is the number of its gauge times the grid, whatever number "
            "that is. A gauge without numbers has those of the next gauge downstream, and a gauge "
            "that lies above no other one those of DEFAULTPARAMSGAUGE; without these EF5 writes an "
            "error and looks for no more cells.",
            Status.VERIFIED_SOURCE,
            SRC + "CRESTModel.cpp:300-327; CRESTPhysModel.cpp:367-394; "
                  "KinematicRoute.cpp:436-465; BasicGrids.cpp:853-922, 994-1005",
        ),
        Evidence(
            "IM is divided by 100 only if there is no IM_GRID. IWU, IGW and ISU set the water at "
            "the start only if they have no grid; with one, neither the grid nor the number is "
            "used.",
            Status.VERIFIED_SOURCE,
            SRC + "CRESTModel.cpp:304-307, 329-332; CRESTPhysModel.cpp:371-374, 396-404; "
                  "KinematicRoute.cpp:440-442",
        ),
        Evidence(
            "EF5 replaces IM below 0 by 0 and above 1 by 1, WM below 0 by 100 mm, B below 0 by 1, "
            "FC below 0 by 1 mm/h, LEAKI below 0 by 0 and above 1 by 1, ALPHA and ALPHA0 below 0 "
            "by 1, and BETA below 0 by 0.6; in CRESTPHYS also HMAXAQ below 0 by 0.1 mm, GWE and "
            "GWC below 0 by 0, and KSOIL below 0 by 0 and above 1 by 1.",
            Status.VERIFIED_SOURCE,
            SRC + "CRESTModel.cpp:334-371; CRESTPhysModel.cpp:406-464; KinematicRoute.cpp:467-493",
        ),
        Evidence(
            "The interflow comes in mm per second into the same reservoir that ISU fills at the "
            "start, and what leaks out of it in a time step runs as mm per second. So ISU is the "
            "depth of water divided by the seconds of a time step.",
            Status.VERIFIED_SOURCE,
            SRC + "CRESTModel.cpp:274-275; KinematicRoute.cpp:249-250, 309-317, 440-442",
        ),
        Evidence(
            "A cell is a channel if its flow accumulation is above TH. Interflow goes on from "
            "cell to cell until it reaches a channel, and only there it becomes flow.",
            Status.VERIFIED_SOURCE,
            SRC + "KinematicRoute.cpp:344-356, 495-501, 535-593",
        ),
        Evidence(
            "The routing has the area of the water as ALPHA x flow^BETA. EF5's manual has the flow "
            "as ALPHA x area^BETA.",
            Status.VERIFIED_SOURCE,
            SRC + "KinematicRoute.cpp:381-405; docs/index.html:416-417",
        ),
        Evidence(
            "The manual gives '% between 0 and 100' for IM, IWU and IGW and says nothing of grids, "
            "gives no unit for ISU, and metres for HMAXAQ, which the model has in mm.",
            Status.VERIFIED_SOURCE,
            SRC + "docs/index.html:279-282, 309-315, 415; CRESTPhysModel.cpp:307-335",
        ),
        Evidence(
            "EF5 reads a number as far as it is one: 0,8 is 0, and 5% is 5.",
            Status.VERIFIED_SOURCE,
            SRC + "ParamSetConfigSection.cpp:87",
        ),
        Evidence(
            "Ten days of Camp Branch have 3.91 mm of flow. With IM=1 and a grid of 10 for 10% "
            "they have 45.1 mm; with the 10% that are meant 7.97. With IWU_GRID they have 1.04 "
            "mm, as with IWU=0. With ISU=1 they have 635 mm. With WM in metres they have 7.92 mm, "
            "with FC in metres per second 22.2, and with WM=200 beside a grid in mm 3.49. With "
            "0,8 for KE they have 4.34 mm, as without evapotranspiration. The exit status is 0 "
            "each time.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_runs_every_mutant, "
            "::test_camp_branch_with_other_numbers (2026-12-29)",
        ),
        Evidence(
            "A grid with as many rows and columns as the DEM is taken cell by cell, and any other "
            "one by its place. A cell beside it keeps the number alone, and IM is not divided by "
            "100 there: with IM=1 it is wholly impervious.",
            Status.VERIFIED_SOURCE,
            SRC + "CRESTModel.cpp:304-327; CRESTPhysModel.cpp:371-394; KinematicRoute.cpp:444-465; "
            "Grid.h:28-31, 44-70",
        ),
        Evidence(
            "With a grid of 0.1 and IM=1 Camp Branch has 7.97 mm. If the grid covers the upper 40 "
            "of 76 rows only, it has 22.7 mm, and if it lies elsewhere 45.1.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_camp_branch_with_an_impervious_grid (2026-12-29)",
        ),
        Evidence(
            "Where a grid has no value, EF5 takes the number times the missing value, too. With "
            "KE_GRID that is a negative evapotranspiration, which is water: Camp Branch has 70 m "
            "of flow if a quarter of its cells have no value there.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_a_grid_without_a_value_in_some_cells (2026-12-29)",
        ),
        Evidence(
            "The size of the impervious share says nothing to EF5. With a grid of 0.1 for 10% and "
            "IM=0.01 Camp Branch has 3.95 mm, and with the IM=1 that belongs to it 7.97. With a "
            "grid of 0.7 for 0.7% and IM=1 it has 32.6 mm, and with IM=0.01 4.19.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_camp_branch_with_an_impervious_grid (2026-12-29)",
        ),
        Evidence(
            "With a value that EF5 replaces it gives the same flow, digit for digit, as with the "
            "one that it takes instead.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_replaces_a_value, "
            "::test_crestphys_takes_hmaxaq_in_mm (2026-12-29)",
        ),
        Evidence(
            "Camp Branch without any channel cell (TH=1000000) has no flow at all: its interflow "
            "is in no output. With every cell a channel (TH=0) it has 22.2 mm.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_loses_the_interflow_without_a_channel (2026-12-29)",
        ),
    ),
    mutations=("impervious-grid-in-percent", "impervious-share-as-number", "soil-water-as-grid",
               "interflow-in-mm", "soil-capacity-in-m", "conductivity-in-m-per-s",
               "whole-capacity-beside-a-grid"),
    params={"least_percent": 1.0, "most_share": 1.5, "most_percent_factor": 0.1,
            "most_impervious_share": 0.4, "most_interflow_mm": 100.0, "least_wm_mm": 1.0,
            "most_wm_mm": 5000.0, "least_fc_mm_per_h": 0.001},
    reasons={
        "least_percent": (
            "A percentage between 0 and 1 is most often meant as a share, as 0.3 for 30%. It is a "
            "warning only, because a basin can have less than 1% of impervious area. 0 itself is "
            "fine."),
        "most_share": (
            "A grid in shares of 1 has 1 at most, and resampling adds some hundredths. So a grid "
            "with a greater number anywhere is in percent, also if the cells of the basin have "
            "less than 1%. A number above 100 is no percentage but a mark for missing values that "
            "the file does not declare; it is left out."),
        "most_percent_factor": (
            "IM=0.01 is the factor for a grid in percent, as in EF5's manual (docs/index.html:"
            "264-271), and IM=1 the one for shares of 1. A calibration changes them by some "
            "tenths, and 0.1 is in the middle. Beside a grid in percent a greater number is an "
            "error. Beside a grid that nowhere exceeds 1.5 a number up to 0.1 is a warning only: "
            "one in percent that has been cut to a small basin can have less than 1% everywhere."),
        "most_impervious_share": (
            "The mean of the basin, beside a grid that nowhere exceeds 1.5. Houses on lots of a "
            "quarter acre have 38%, town houses 65% (TR-55, Table 2-2a), so a basin with more than "
            "40% is a city. A grid in percent with IM=1 gives such a mean if its cells have 0.4 to "
            "1%. With less it stays below the limit, and only the mean in the summary shows it."),
        "most_interflow_mm": (
            "That is the interflow which is under way at the start, over the whole basin. In Camp "
            "Branch ISU=0.001, 3.6 mm at time steps of an hour, already gives 16% more flow in "
            "ten days. 100 mm is a hundred days of flow at 1 mm a day, and ISU=1, meant as 1 mm, "
            "is 3,600 mm at time steps of an hour."),
        "least_wm_mm": (
            "WM is the water that the soil can hold, some tens to hundreds of mm. The same in "
            "metres is below 1. The rule looks at the median of the cells, so that rock and water "
            "with no soil do not count."),
        "most_wm_mm": (
            "10 m of soil hold 5 m of water if half of it is pores. WM in the hundreds beside a "
            "grid that has the capacity in mm gives tens of metres."),
        "least_fc_mm_per_h": (
            "FC is a conductivity in mm/h. The soils from clay to sand have 0.6 to 210 mm/h in the "
            "table of Rawls et al. (1982), and the same in m/s is 2E-7 to 6E-5. The limit lies "
            "between the two."),
    },
)
_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


@dataclass
class Part:
    """Cells that share the numbers of one gauge."""

    numbers: dict[str, Number]
    cells: np.ndarray  # flat indices


def _parts(case: Ef5Case, task: Task, sets: ParameterSet) -> tuple[list[Part], bool]:
    """The cells that EF5 computes, by the numbers that they get. If it does not find them
    (EF5-NET-001), all cells with a value stand for them."""
    carved = case.carved(task)
    if not carved.walks or carved.trouble == "loop":
        cells = np.flatnonzero(case.terrain.there)
        return [Part(numbers, cells) for numbers in sets.numbers.values()], False
    above = {p.gauge: q and q.gauge for p, q in carved.above.items()}
    numbers, part_of = [], np.full(len(carved.gauges), -1)
    for k in np.unique(carved.owner[carved.owner >= 0]):
        got = numbers_for(sets, carved.gauges[k].gauge, task.default, above)
        part_of[k] = next((i for i, other in enumerate(numbers) if other is got), len(numbers))
        if part_of[k] == len(numbers):
            numbers.append(got)
    cells = np.flatnonzero(carved.owner >= 0)
    part = part_of[carved.owner[cells]]
    return [Part(n, cells[part == i]) for i, n in enumerate(numbers)], True


def _count(some: np.ndarray) -> str:
    n = int(some.sum())
    if n < len(some):
        return f"in {n:,} of {len(some):,} cells"
    return f"in all {n:,} cells" if n > 1 else "in the only cell"


def _greatest(grid: Grid) -> float:
    """The greatest number of the whole grid, without what no percentage can be."""
    data = grid.data[grid.there]
    return float(data[data <= 100].max(initial=0))


def _number(value: float) -> str:
    return f"{value:,.0f}" if 1000 <= abs(value) < 1e15 else f"{value:.4g}"


def _said(values: np.ndarray) -> str:
    low, high = float(values.min()), float(values.max())
    return _number(low) if low == high else f"{_number(low)} to {_number(high)}"


class _Judge:
    """Looks at one set of parameters of a task."""

    def __init__(self, case: Ef5Case, task: Task, sets: ParameterSet, params: dict,
                 of: str) -> None:
        self.case, self.task, self.sets, self.of = case, task, sets, of
        self.limits = {name: float(value) for name, value in params.items()}
        self.parts, self.found_cells = _parts(case, task, sets)
        self.findings: list[Finding] = []
        self.share = ""  # impervious, of all cells
        self.blind: list[str] = []  # grids without a value in some cells, which are not judged

    def found(self, name: str, message: str, severity: Severity = Severity.ERROR,
              level: str = "L1", **values) -> None:
        self.findings.append(Finding(
            PAR_001.id, severity, message,
            {"set": f"{self.sets.model} {self.sets.name}", "parameter": name.upper()}, values,
            level))

    def grid(self, name: str) -> Grid | None:
        entry = self.sets.grids.get(name)
        return self.case.grid(entry.value, "tif") if entry and entry.value else None

    def numbers(self, name: str) -> Iterator[tuple[Part, Number]]:
        return ((part, part.numbers[name]) for part in self.parts)

    def given(self, name: str) -> str:
        """``WM = 0 (line 306)`` for one number, or what several gauges have."""
        numbers = {n.text: n for _, n in self.numbers(name)}
        first = next(iter(numbers.values()))
        more = f" and {len(numbers) - 1} other numbers" if len(numbers) > 1 else ""
        return f"{name.upper()} = {first.text}{more} (line {first.line}{self.of})"

    def product(self, name: str) -> str:
        """The same, or ``WM x WM_GRID (line 307)`` if there is a grid."""
        if name not in self.sets.grids:
            return self.given(name)
        return (f"{name.upper()} x {name.upper()}_GRID (line {self.sets.grids[name].line}"
                f"{self.of})")

    def run(self) -> list[Finding]:
        for name, meaning in MEANINGS[self.sets.model].items():
            start = STATES.get((self.sets.model, name))
            if start and self.restored(start):
                continue
            grid = self.grid(name)
            if grid is not None and name in STARTS[self.sets.model]:
                self.found(name, f"EF5 uses neither {name.upper()}_GRID (line "
                                 f"{self.sets.grids[name].line}{self.of}) nor the number beside "
                                 f"it: {WITHOUT[name]}. Give the number alone, or a state file.")
                continue
            if self.misread(name):
                continue
            if grid is not None and any(n.value == 0 for _, n in self.numbers(name)):
                self.found(name, f"{self.given(name)} takes the effect from {name.upper()}_GRID: "
                                 f"EF5 multiplies the two. Write {name.upper()}=1 to take the grid "
                                 "as it is.")
                continue
            if grid is None and name in PERCENT:
                self.percent(name)
            if grid is not None:
                self.beside(name, grid)
            values = self.values(name, grid)
            self.range(name, meaning, grid, values)
            if name == "im":
                self.impervious(grid)
            elif name in ("wm", "fc"):
                self.unit(name, values)
            elif name == "isu":
                self.interflow(name)
            elif (name == "th" and self.found_cells and self.case.terrain.counts_cells
                  and not (values < 0).any()):
                self.channels(name, values)
        return self.findings

    def restored(self, start: str) -> bool:
        """Whether EF5 takes the start from a state file (Simulator.cpp:1298-1302)."""
        folder = self.task.paths.get("states")
        if folder is None or self.task.begin is None:
            return False
        name = DatedName.read(f"{start}_YYYYMMDD_HHUU.tif").at(self.task.begin)
        return why_unreadable(self.case.path(f"{folder}/{name}"), "tif") is None

    def misread(self, name: str) -> bool:
        """Report a text that is not a number as a whole. True if the number is another one then."""
        for number in {n.text: n for _, n in self.numbers(name)}.values():
            m = _NUMBER.match(number.text)
            if m and m.end() == len(number.text) and math.isfinite(number.value):
                continue
            wrong = not m or number.text[m.end()] in ",." or not math.isfinite(number.value)
            self.found(name, f"EF5 reads {name.upper()} = {number.text} (line {number.line}"
                             f"{self.of}) as {float(number.value):g}: it takes a text as far as it "
                             "is a number, with a point for the decimals.",
                       Severity.ERROR if wrong else Severity.WARNING)
            if wrong:
                return True
        return False

    def cells(self, name: str, grid: Grid | None) -> InCells:
        """The parameter in all cells, as EF5 has it before it replaces a value."""
        got = [in_cells(name, True, np.full(len(part.cells), number.value), grid,
                        self.case.basic_grids.dem, part.cells)
               for part, number in self.numbers(name)]
        return InCells(np.concatenate([np.zeros(0, "f4"), *(g.values for g in got)]),
                       np.concatenate([np.zeros(0, bool), *(g.given for g in got)]),
                       np.concatenate([np.zeros(0, bool), *(g.reached for g in got)]))

    def beside(self, name: str, grid: Grid) -> None:
        """Cells that the grid does not reach. EF5 takes the number there, which is a factor."""
        got, title = self.cells(name, grid), name.upper()
        alone, inside = got.values[~got.reached], got.values[got.given]
        if (n := int((got.reached & ~got.given).sum())):
            self.blind.append(f"{title}_GRID has no value in {n:,}")
        if not len(alone):
            return
        fits = len(inside) and inside.min() <= alone.min() and alone.max() <= inside.max()
        unit = MEANINGS[self.sets.model][name].unit
        unit = f" {unit}" if unit in ("mm", "mm/h") else ""
        what = ("" if name != "im" else " and does not divide it by 100: "
                f"{_said(np.clip(100 * alone, 0, 100))}% of such a cell is impervious")
        reach = ("reaches none of the cells" if not got.reached.any() else
                 f"does not reach {_count(~got.reached)[3:]}")
        self.found(name, f"{title}_GRID (line {self.sets.grids[name].line}{self.of}) {reach}. EF5 "
                         f"takes {title} = {_said(alone)}"
                         f"{unit} alone there{what}.",
                   Severity.WARNING if fits else Severity.ERROR, cells=len(alone))

    def values(self, name: str, grid: Grid | None) -> np.ndarray:
        """The parameter in the cells where it has a value; the others are the matter of the rule
        on the grids."""
        got = self.cells(name, grid)
        return got.values if grid is None else np.where(got.given, got.values, np.nan)

    def range(self, name: str, m: Meaning, grid: Grid | None, values: np.ndarray) -> None:
        unit = f" {m.unit}" if m.unit and not m.unit.startswith(("%", "share")) else ""
        for some, then, says in (
                (values < m.least, m.below, f"below {m.least:g}"),
                (values == 0, m.zero, "0"), (values > m.most, m.above, f"above {m.most:g}")):
            if not (some.any() and then):
                continue
            percent = name == "im" and says.startswith("above")
            if grid is None:
                is_so = f" is {'above 100%' if percent else says}" if says != "0" else ""
                text = f"{self.product(name)}{is_so}, {_count(some)}: EF5 {then}."
            else:
                text = (f"{self.product(name)} is {_said(values[some])}{unit} {_count(some)}, "
                        f"{says}: EF5 {then}.")
                if percent:
                    text += self.shares(grid)
            self.found(name, text, cells=int(some.sum()), of=len(some),
                       least=float(values[some].min()), greatest=float(values[some].max()))

    def shares(self, grid: Grid) -> str:
        """What to do about an impervious share above 1 that comes from a grid."""
        greatest = float(np.nanmax(np.where(grid.there, grid.data, np.nan)))
        said = " IM is a percentage only without a grid. Beside one it is a factor, and the grid "
        if greatest > 1:
            return said + "has shares of 1: for a grid in percent write IM=0.01."
        return said + "has shares of 1: write IM=1."

    def percent(self, name: str) -> None:
        some = [n for _, n in self.numbers(name) if 0 < n.value < self.limits["least_percent"]]
        if some:
            n = some[0]
            self.found(name, f"{self.given(name)} is {float(n.value):g}% {PERCENT[name]}: without "
                             f"a grid EF5 divides {name.upper()} by 100. If it is meant as a share "
                             f"of 1, write {name.upper()}={float(n.value) * 100:g}.",
                       Severity.WARNING, percent=float(n.value))

    def impervious(self, grid: Grid | None) -> None:
        """The impervious share that EF5 takes, and whether its size fits a grid in shares of 1.
        Only the size can tell, because every number up to 1 is a possible one."""
        got = self.cells("im", grid)
        taken = np.clip(got.values, 0, 1)
        if np.isnan(taken).all():
            return
        self.share = f"{100 * float(np.nanmean(taken)):.3g}%"
        if grid is None:
            return
        numbers = np.concatenate([np.full(len(p.cells), n.value) for p, n in self.numbers("im")])
        judged = got.given & (numbers > 0)
        inside, numbers = got.values[judged], numbers[judged]
        if not len(inside) or (inside > 1).any():
            return
        percent = lambda values: f"{100 * float(np.clip(values, 0, 1).mean()):.3g}%"  # noqa: E731
        basin = "the basin" if got.given.all() else "the cells that it reaches"
        beside = (f"{self.given('im')} stands beside IM_GRID (line {self.sets.grids['im'].line}"
                  f"{self.of}), which ")
        cells = inside / numbers  # what the grid has there, with ZERO for 0
        high = numbers > self.limits["most_percent_factor"]
        greatest = _greatest(grid)
        if greatest > self.limits["most_share"]:
            if high.any():
                self.found("im", f"{beside}is in percent: it has {greatest:.3g} at most, and "
                                 f"{float(cells.max()):.3g} in these cells. EF5 takes the product "
                                 f"for a share of 1, so {percent(inside)} of {basin} is impervious "
                                 f"instead of {percent(np.where(high, cells / 100, inside))}. "
                                 "Write IM=0.01.", greatest=greatest)
        elif not high.all() and cells[~high].max() > 1.01 * float(ZERO):  # not a basin without any
            self.found("im", f"{beside}has {greatest:.3g} at most: {percent(inside)} of {basin} is "
                             "impervious then. IM=0.01 is right for a grid in percent. If this one "
                             "has shares of 1, write IM=1.", Severity.WARNING, greatest=greatest)
        elif float(inside.mean()) > self.limits["most_impervious_share"]:
            self.found("im", f"{self.product('im')} makes {percent(inside)} of {basin} impervious, "
                             "which only a city has. " + (
                                 "If the grid is in percent, with less than 1% in every cell, "
                                 "write IM=0.01." if (numbers <= 1).all() else
                                 "Write IM=1 if the grid has shares of 1, and IM=0.01 if it is in "
                                 "percent."), Severity.WARNING, share=float(inside.mean()))

    def unit(self, name: str, values: np.ndarray) -> None:
        """Whether the cells in the middle have a number that fits the unit."""
        good = values[np.isfinite(values) & (values > 0)]
        if not len(good):
            return
        middle, limits = float(np.median(good)), self.limits
        what = f"{self.product(name)} has a median of {_number(middle)}"
        if name == "wm" and middle < limits["least_wm_mm"]:
            text = (f"{what} mm: such a soil holds next to no water. EF5 takes WM in mm; if it "
                    "is in metres here, make it 1,000 times as large.")
        elif name == "wm" and middle > limits["most_wm_mm"]:
            text = f"{what} mm, more water than 10 m of soil can hold. EF5 " + (
                "multiplies WM by WM_GRID: beside a grid that has the capacity in mm write WM=1."
                if name in self.sets.grids else "takes WM in mm.")
        elif name == "fc" and middle < limits["least_fc_mm_per_h"]:
            text = (f"{what} mm/h, much less than clay lets through. EF5 takes FC in mm/h; if it "
                    "is in m/s here, make it 3,600,000 times as large.")
        else:
            return
        self.found(name, text, Severity.WARNING, "L2", median=middle)

    def interflow(self, name: str) -> None:
        seconds = self.task.step.seconds
        most = max((float(n.value) for _, n in self.numbers(name)), default=0.0) * seconds
        if most > self.limits["most_interflow_mm"]:
            self.found(name, f"{self.given(name)} is {most:,.0f} mm of water in every cell at the "
                             "start: EF5 takes it for mm per second, over a time step of "
                             f"{self.task.step}. For x mm write x / {seconds:,}.", mm=most)

    def channels(self, name: str, threshold: np.ndarray) -> None:
        """Cells with more flow accumulation than TH are channels (KinematicRoute.cpp:495)."""
        cells = np.concatenate([part.cells for part in self.parts])
        fam = np.trunc(self.case.terrain.fam.ravel()[cells])
        channel = fam > threshold
        if np.isnan(threshold).any() or not len(cells):
            return
        if not channel.any():
            self.found(name, f"{self.product(name)} leaves no channel: the flow accumulation is "
                             f"{fam.max():,.0f} cells at most. EF5 loses all interflow then: what "
                             "comes to a gauge through the ground is in no output.",
                       greatest=float(fam.max()))
        elif channel.all() and len(cells) > 1:
            self.found(name, f"{self.product(name)} makes a channel of all {len(cells):,} cells: "
                             "TH is a number of cells. All interflow is in a channel after one "
                             "time step then, whatever LEAKI and UNDER are.", Severity.WARNING)


@register(MODEL, PAR_001)
def check_par_001(case: Ef5Case, params: dict) -> CheckOutput:
    if not case.simulations:
        raise NotApplicable("no task simulates; the units of the parameters are not looked at in a "
                            "calibration yet")
    findings, judged, skipped = [], [], []
    for task in case.simulations:
        of = f", task {task.name}" if len(case.simulations) > 1 else ""
        carved = case.carved(task)
        if carved.trouble == "parameters" and network_is_whole(case, task):
            findings.append(_without(case, task, carved))
        for sets in task.sets.values():
            if sets.model not in MEANINGS:
                skipped.append(sets.model.upper())
                continue
            judge = _Judge(case, task, sets, params, of)
            findings += judge.run()
            judged.append(f"{sets.model.upper()} in {sum(len(p.cells) for p in judge.parts):,} "
                          f"cells{judge.share and f', {judge.share} of them impervious'}"
                          + "".join(f", {b} of them and is not judged there" for b in judge.blind))
    if not judged:
        raise NotApplicable(f"wader does not know the parameters of {', '.join(skipped)} yet")
    summary = "; ".join(dict.fromkeys(judged))
    if skipped:
        summary += f"; not looked at: {', '.join(dict.fromkeys(skipped))}"
    if any(not task.routing for task in case.simulations):
        summary += "; without ROUTING EF5 gives no flow"
    if any(task.routing.lower() == "lr" for task in case.simulations):
        summary += "; with ROUTING=LR EF5 gives no flow"
    return CheckOutput(summary, findings)


def _without(case: Ef5Case, task: Task, carved) -> Finding:
    """A gauge that lies above no other and has no parameters (BasicGrids.cpp:853-922)."""
    gauge = carved.where
    lacking = [f"{s.model}ParamSet {s.name}" for s in task.sets.values()
               if gauge not in s.numbers and task.default not in s.numbers]
    rest = ("computes the cells that it has found until then" if carved.walks else
            "computes nothing")
    return Finding(
        PAR_001.id, Severity.ERROR,
        f"Gauge {gauge.name} lies upstream of no other gauge and has no parameters in "
        f"[{lacking[0]}]. EF5 logs an error, looks for no more cells and {rest}, with exit status "
        "0. Give the gauge its own parameters or name another one in DEFAULTPARAMSGAUGE.",
        {"gauge": gauge.name}, {}, "L1" if carved.walks else "L0")
