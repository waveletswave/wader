"""Rules on what DHSVM writes and where (DHSVM-RUN-001, -003 and -004); ``run`` has the output
directory.

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

import math
import os
from datetime import datetime
from itertools import pairwise

import numpy as np

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    InputProblem,
    NotApplicable,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_float, c_int, scan_date
from wader.models.dhsvm.forcing import Steps, show
from wader.models.dhsvm.maps import max_soil_layers, max_veg_layers
from wader.models.dhsvm.outputs import (
    INFILTRATION,
    POTENTIAL,
    VARIABLES,
    Variable,
    images,
    when_written,
)
from wader.models.dhsvm.rules.table import EXIT_51, text

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_input.py::"
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"
OUT = "OUTPUT"

# ------------------------------------------------------------------ RUN-001
RUN_001 = RuleInfo(
    id="DHSVM-RUN-001",
    title="The paths of the output and of the states fit into DHSVM's memory",
    level="L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM puts Output Directory and Initial State Directory in front of its file names, in "
        "texts of 100 and 128 characters, and does not count. A longer path writes over other "
        "memory. What happens then depends on the compiler: a crash that names no path, or a run "
        "with damaged memory. What counts is the path as it stands in the INPUT, so a path that is "
        "relative to the directory DHSVM is started from can lead anywhere."
    ),
    evidence=(
        Evidence(
            "RouteSubSurface puts the output directory in front of 'saturation_extent.txt' in a "
            "char[100] at the end of each step, which leaves 78 characters for it, and InitDump in "
            "front of 'failure_summary.txt', which leaves 80. InitModelState puts the state "
            "directory in front of a name of 42 characters in a char[128], which leaves 85.",
            Status.VERIFIED_SOURCE,
            SRC + "RouteSubSurface.c:125, 342; InitDump.c:70, 97; InitModelState.c:57, 80; "
                  "settings.h:94",
        ),
        Evidence(
            "DHSVM runs with 78 and with 85 characters and crashes with one more ('buffer overflow "
            "detected', on Ubuntu 24.04, whose compiler guards such texts).",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_the_room_for_a_path (2026-12-27)",
        ),
        Evidence(
            "Built without those guards it writes the same output with up to 90 characters. With "
            "100 it does not come to an end, and from 112 on it crashes. A state directory of 86 "
            "characters or more it does not find ('Cannot open file', exit 3).",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("long-output-path",),
)
OUTPUT_MAX = 100 - len("saturation_extent.txt") - 1  # char[100], RouteSubSurface.c:125, 342
SETUP_MAX = 100 - len("failure_summary.txt") - 1  # char[100], InitDump.c:70, 97
STATE_MAX = 128 - len("Interception.State.MM.DD.YYYY.HH.MM.SS.bin") - 1  # InitModelState.c:57


@register(MODEL, RUN_001)
def check_run_001(case: DhsvmCase, params: dict) -> CheckOutput:
    output, state = (len(p) for p in (case.output_prefix, case.state_prefix))
    findings = []
    if output > OUTPUT_MAX:
        when = ("when it sets up its output" if output > SETUP_MAX else
                "at the end of its first time step")
        findings.append(Finding(
            RUN_001.id, Severity.ERROR,
            f"[OUTPUT] Output Directory has {output} characters, and DHSVM has room for "
            f"{OUTPUT_MAX}: it puts them in front of 'saturation_extent.txt' in a text of 100 "
            f"characters. {when.capitalize()} it writes beyond that text, and crashes or goes on "
            "with damaged memory, as the compiler has it. A path relative to the directory that "
            "DHSVM is started from can be shorter",
            where={"entry": "[OUTPUT] Output Directory", "value": case.output_prefix},
            values={"characters": output, "room": OUTPUT_MAX}))
    if state > STATE_MAX:
        findings.append(Finding(
            RUN_001.id, Severity.ERROR,
            f"[OUTPUT] Initial State Directory has {state} characters, and DHSVM has room for "
            f"{STATE_MAX}: it puts them in front of 'Interception.State.' and the date in a text "
            "of 128 characters. It writes beyond that text when it restores the model state, and "
            "crashes or does not find the file",
            where={"entry": "[OUTPUT] Initial State Directory", "value": case.state_prefix},
            values={"characters": state, "room": STATE_MAX}))
    return CheckOutput(
        f"Output Directory has {output} of {OUTPUT_MAX} characters, Initial State Directory "
        f"{state} of {STATE_MAX}", findings, {"output": output, "state": state})


# ------------------------------------------------------------------ RUN-003
RUN_003 = RuleInfo(
    id="DHSVM-RUN-003",
    title="The output directory does not hold the results of an earlier run",
    level="L0/L1",
    severity=Severity.WARNING,
    rationale=(
        "DHSVM writes its output files anew, but opens saturation_extent.txt to add to it. In a "
        "directory that has been used before the file then holds both runs, one after the other, "
        "and nothing marks where the second begins (L1). If DHSVM cannot open the file it stops "
        "after its first time step, and with exit status 0 (L0)."
    ),
    evidence=(
        Evidence(
            "RouteSubSurface opens the file with fopen(..., \"a\") in each time step, and calls "
            "exit(0) if that fails.",
            Status.VERIFIED_SOURCE,
            SRC + "RouteSubSurface.c:342-351",
        ),
        Evidence(
            "After a second run the file holds its lines twice, and every other file is the same "
            "as after the first.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_second_run_adds_to_the_saturation_extent, "
            "::test_dhsvm_and_the_mutants_of_the_input[used-output-directory] (2026-12-27)",
        ),
        Evidence(
            "It has happened to PNNL. The output that comes with its Lawler case has three such "
            "files, with 10, 8 and 9 runs one after the other, and not all of them alike.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_lawler.py::test_pnnl_ships_an_output_file_with_several_runs (2026-12-27)",
        ),
        Evidence(
            "If the file cannot be written DHSVM prints 'Cannot open saturation extent output "
            "file.' and ends with exit status 0, without 'END OF MODEL RUN'.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_saturation_extent_that_cannot_be_written (2026-12-27)",
        ),
    ),
    mutations=("used-output-directory",),
)
SATURATION = "saturation_extent.txt"


@register(MODEL, RUN_003)
def check_run_003(case: DhsvmCase, params: dict) -> CheckOutput:
    prefix = case.output_prefix
    if not prefix:
        raise NotApplicable("DHSVM has no Output Directory (see DHSVM-RUN-002)")
    path = case.start_path(prefix + SATURATION)
    shown = os.path.normpath(path)
    if not path.exists():
        return CheckOutput(f"there is no {prefix}{SATURATION} yet")
    if path.is_dir() or not os.access(path, os.W_OK):
        return CheckOutput(f"DHSVM cannot write to {shown}", [Finding(
            RUN_003.id, Severity.ERROR,
            f"DHSVM cannot write to {shown}. It stops at the end of its first time step ('Cannot "
            "open saturation extent output file.') with exit status 0, as after a run that went "
            "well", where={"file": shown}, level="L0")])
    lines = path.read_text(encoding="latin-1").split("\n")
    dates = [d for d in (scan_date(line.split()[0].replace(".", "/", 2)) for line in lines
                         if line.split()) if d]
    if not dates:
        return CheckOutput(f"{shown} is empty")
    runs = 1 + sum(late <= early for early, late in pairwise(dates))
    old, all_ = ("an earlier run", "both runs") if runs == 1 else (f"{runs} earlier runs",
                                                                    f"{runs + 1} runs")
    return CheckOutput(f"{shown} has the lines of {old}", [Finding(
        RUN_003.id, Severity.WARNING,
        f"{shown} has {len(dates):,} lines of {old}, from {show(min(dates))} to "
        f"{show(max(dates))}. DHSVM writes its other files anew, but adds to this one, so it will "
        f"hold {all_}", where={"file": shown}, values={"lines": len(dates), "runs": runs},
        level="L1")])


# ------------------------------------------------------------------ RUN-004
RUN_004 = RuleInfo(
    id="DHSVM-RUN-004",
    title="DHSVM writes every state, map, image and pixel that the INPUT asks for",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM writes a state or a map when its clock shows exactly the date that the INPUT gives: "
        "at the start of a time step, or one step after the last. For another date it writes "
        "nothing and does not say so, and the state for the next run is missing after a long one. "
        "It accepts 74 variables for maps and images, creates a file for each, and can write 38. "
        "Images it writes at intervals that it counts or adds up inexactly: with hourly images "
        "only the first four to six. The rule also reports the entries on which DHSVM stops (L0), "
        "pixels outside the basin, and requests that end in the same file. A state is written at "
        "the end of the step that begins at its date, so it is that of the next step."
    ),
    evidence=(
        Evidence(
            "ExecDump runs at the end of each time step, when the clock still shows its beginning, "
            "and once more after the last step, with the clock one step on. It compares that time "
            "with every date.",
            Status.VERIFIED_SOURCE,
            SRC + "MainDHSVM.c:266-267, 395-405; ExecDump.c:57-112",
        ),
        Evidence(
            "Of seven states DHSVM writes the four whose dates are the start of a step or one step "
            "after the last, and says nothing about the others. The state of a date is what the "
            "step that begins then leaves behind, unless the run ends before it.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_which_states_dhsvm_writes, "
                   "::test_a_state_is_that_of_the_end_of_its_step (2026-12-27)",
        ),
        Evidence(
            "DumpMap has code for 38 of the 74 variables in DHSVM's table, and no message for the "
            "others: their files stay empty. Variable 514 stops DHSVM (exit 67) unless "
            "Infiltration is DYNAMIC.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "VarID.c:37-281; ExecDump.c:113-1166; "
            + RUNS + "test_the_variables_are_those_of_dhsvm, "
            "::test_every_variable_as_a_map (2026-12-27)",
        ),
        Evidence(
            "InitImageDump takes the days times 86400 / interval, a whole number, and one more for "
            "the number of images, so an interval above a day gives one image. It adds the "
            "interval to the time before, while the clock of the run multiplies, and IsEqualTime "
            "allows a difference in the last digit only. With intervals of 1, 2, 4 or 8 hours four "
            "to six images are left of any number.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitDump.c:372-387; Calendar.c:172-195, 332-343; equal.c:63-77; "
            + RUNS + "test_how_many_images_dhsvm_writes (2026-12-27)",
        ),
        Evidence(
            "For an image of variable 102 DumpMap writes a 4-byte 0 for each cell outside the "
            "basin into an array of one byte for each cell.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "ExecDump.c:150-156, 233-254; "
            + RUNS + "test_images_beside_their_memory; with AddressSanitizer by hand (2026-12-27)",
        ),
        Evidence(
            "DHSVM ignores a pixel outside the basin with a line on its output, writes two pixels "
            "of one name into one file, and stops at the entries that this rule names, with exit "
            "status 3, 19, 20, 22, 24, 25 or 51.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitDump.c:106-133, 339-392, 451-492, 551-577; "
            + RUNS + "test_pixels, ::test_requests_on_which_dhsvm_stops (2026-12-27)",
        ),
        Evidence(
            "With Number of Graphics above 0 every cell writes into a map that only the X11 build "
            "has.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MainDHSVM.c:238-241; MakeLocalMetData.c:356-362; "
            + RUNS + "test_requests_on_which_dhsvm_stops (2026-12-27)",
        ),
        Evidence(
            "For 4,500 random requests DHSVM wrote what this rule says that it writes, and stopped "
            "where it says that it stops.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("state-off-the-steps", "map-that-stays-empty"),
)
_COUNTS = {  # entry -> what it counts (InitDump.c:106-133)
    "Number of Output Pixels": "pixel", "Number of Model States": "state",
    "Number of Map Variables": "map variable", "Number of Image Variables": "image variable",
    "Number of Graphics": "graphic"}


def _hours(hours: float) -> str:
    return f"{hours:g} hour{'s' * (hours != 1)}"


class _Stop(Exception):
    """DHSVM stops at an entry, so what comes after it does not matter."""

    def __init__(self, finding: Finding) -> None:
        self.finding = finding


def _found(message: str, entry: str, level: str = "L1",
           severity: Severity = Severity.ERROR) -> Finding:
    return Finding(RUN_004.id, severity, message, where={"entry": f"[OUTPUT] {entry}"},
                   level=level)


class _Asked:
    """What [OUTPUT] asks for, read as DHSVM reads it."""

    def __init__(self, case: DhsvmCase, steps: Steps | None) -> None:
        self.case, self.steps = case, steps
        self.findings: list[Finding] = []

    # ------------------------------------------------------------- reading
    def text(self, key: str) -> str:
        return text(self.case.config, OUT, key)

    def stop(self, key: str, what: str) -> _Stop:
        return _Stop(_found(f"[OUTPUT] {key} {what}", key, "L0"))

    def number(self, key: str, convert=c_float, kind: str = "a number"):
        content = self.text(key)
        value = convert(content)
        if value is None:
            raise self.stop(key, (f"= {content!r} is not {kind}" if content else
                                  "is missing or empty") + f"; {EXIT_51}")
        return value

    def whole(self, key: str) -> int:
        return self.number(key, c_int, "an integer")

    def date(self, key: str) -> datetime:
        return self.number(key, scan_date, "a date (MM/DD/YYYY-HH)")

    def count(self, key: str) -> int:
        if not self.text(key):
            return 0
        value = self.whole(key)
        if value < 0 and key != "Number of Model States":
            raise self.stop(key, f"is {value}; {EXIT_51}")
        return value

    def add(self, key: str, message: str, severity: Severity = Severity.ERROR) -> None:
        self.findings.append(_found(message, key, "L1", severity))

    # -------------------------------------------------------------- judging
    def written(self, dates: list[tuple[str, datetime]], what: str) -> None:
        """Dates at which DHSVM writes nothing."""
        if self.steps is None:
            return
        groups: dict[str, list[tuple[str, datetime]]] = {}
        for key, date in dates:
            why = when_written(self.steps, date)
            if why:
                groups.setdefault(why, []).append((key, date))
        last = self.steps.time(self.steps.count)
        for why, bad in groups.items():
            key, date = bad[0]
            more = f" and {len(bad) - 1} more" if len(bad) > 1 else ""
            hint = (f". The last date for which it writes is {show(last)}, one step after Model "
                    "End" if why.startswith("after") else "")
            self.add(key, f"[OUTPUT] {key} = {show(date)}{more} {'are' if more else 'is'} {why}: "
                          f"DHSVM never writes {'these' if more else 'this'} {what}"
                          f"{'s' if more else ''}, and does not say so{hint}")

    def states(self) -> int:
        n = self.count("Number of Model States")
        if n < 0:
            steps = f"{self.steps.count + 1:,} times" if self.steps else "after every step"
            self.add("Number of Model States",
                     f"[OUTPUT] Number of Model States = {n}: DHSVM writes its state after every "
                     f"time step, {steps} in this run", Severity.WARNING)
            return n
        self.written([(f"State Date {i}", self.date(f"State Date {i}"))
                      for i in range(1, n + 1)], "state")
        return n

    def variable(self, key: str, layer: str) -> tuple[int, Variable, int]:
        number = self.whole(key)
        v = VARIABLES.get(number)
        if v is None:
            raise self.stop(key, f"= {number} is none of DHSVM's variables; DHSVM stops ('Not a "
                                 "valid ID for variable to be dumped', exit 19)")
        if not v.layers:
            return number, v, 1
        top = {"vegetation": max_veg_layers, "soil": max_soil_layers}.get(
            v.layers, lambda case: 1)(self.case) + v.more
        got = self.whole(layer)
        if not 1 <= got <= top:
            raise self.stop(layer, f"= {got}, but {v.name} has the layers 1 to {top} here; DHSVM "
                                   "stops ('Wrong layer number to be dumped', exit 20)")
        return number, v, got

    def writable(self, key: str, number: int, v: Variable, file: str, due: bool) -> bool:
        """Whether DHSVM can write the variable. ``due``: a time comes at which it would."""
        if not v.written:
            self.add(key, f"[OUTPUT] {key} = {number} ({v.meaning}): DHSVM knows this variable, "
                          f"but cannot write it. It creates {file} and leaves it empty, without a "
                          "message")
        elif due and number == INFILTRATION and self.case.option("Infiltration")[:7] != "DYNAMIC":
            self.findings.append(_found(
                f"[OUTPUT] {key} = {number} ({v.meaning}) needs Infiltration = DYNAMIC. DHSVM "
                "stops when it is to write it ('The options set in the input file do not support "
                "plotting variable ID', exit 67)", key, "L0"))
        else:
            return True
        return False

    def file(self, kind: str, v: Variable, layer: int) -> str:
        return f"{kind}.{f'{layer}.' if v.layers else ''}{v.name}.bin"  # VarID.c:391-420

    def maps(self) -> int:
        n = self.count("Number of Map Variables")
        files: dict[str, str] = {}
        for i in range(1, n + 1):
            key = f"Map Variable {i}"
            number, v, layer = self.variable(key, f"Map Layer {i}")
            times = self.whole(f"Number of Maps {i}")
            if times < 1:
                raise self.stop(f"Number of Maps {i}", f"= {times}; DHSVM stops ('Invalid number "
                                "of single maps to dump specified in', exit 22)")
            dates = [(k, self.date(k)) for k in (f"Map Date {j} {i}" for j in range(1, times + 1))]
            file = self.file("Map", v, layer)
            due = self.steps is None or any(not when_written(self.steps, d) for _, d in dates)
            if self.writable(key, number, v, file, due):
                self.written(dates, "map")
            if file in files:
                self.add(key, f"[OUTPUT] {files[file]} and {key} are the same variable, "
                              f"{number}. DHSVM writes both into {file}, in the order of their "
                              "dates", Severity.WARNING)
            files.setdefault(file, key)
        return n

    def images(self) -> int:
        n = self.count("Number of Image Variables")
        for i in range(1, n + 1):
            key = f"Image Variable {i}"
            number, v, layer = self.variable(key, f"Image Layer {i}")
            first, last = (self.date(f"Image {k} {i}") for k in ("Start", "End"))
            hours = self.number(f"Image Interval {i}")
            seconds = int(np.float32(hours) * np.float32(3600)) if abs(hours) < 1e5 else 0
            if seconds <= 0 or self.steps and seconds % self.steps.seconds:
                raise self.stop(f"Image Interval {i}", f"= {_hours(hours)} is not a whole number "
                                "of time steps; DHSVM stops ('Invalid time interval for map dumps "
                                "in', exit 24)")
            if last < first:
                raise self.stop(f"Image End {i}", f"= {show(last)} lies before Image Start; DHSVM "
                                "stops ('Invalid period for map dumps in', exit 25)")
            upper, lower = (self.number(f"Image {k} Limit {i}") for k in ("Upper", "Lower"))
            due = self.steps is None or images(self.steps, first, last, seconds)[1] > 0
            if not self.writable(key, number, v, self.file("Image", v, layer), due):
                continue
            if number == POTENTIAL:
                self.add(key, f"[OUTPUT] {key} = {number} ({v.meaning}): for the cells outside the "
                              "basin DHSVM writes four bytes into a memory of one byte for each "
                              "cell, so it damages other memory and may crash")
            if not upper > lower:
                self.add(f"Image Upper Limit {i}",
                         f"[OUTPUT] Image Upper Limit {i} = {upper:g} is not above Image Lower "
                         f"Limit {i} = {lower:g}, and DHSVM divides by the difference")
            if self.steps:
                self.times(i, first, last, seconds)
        return n

    def times(self, i: int, first: datetime, last: datetime, seconds: int) -> None:
        """Images that DHSVM does not write at their time."""
        asked, got = images(self.steps, first, last, seconds)
        every = f"every {_hours(seconds / 3600)} from {show(first)}"
        if not asked:
            self.add(f"Image Start {i}",
                     f"[OUTPUT] the images of Image Variable {i}, {every}, fall on no time at "
                     "which a step of this run begins. DHSVM writes none, and does not say so")
        elif got < asked:
            why = ("It takes the number of images in a day, a whole number, times the days, and "
                   f"one more: {86400 // seconds} a day here" if 86400 % seconds else
                   "It adds the interval to the time of the image before, and compares the sum "
                   "with its clock. Where the interval is no binary fraction of a day the two soon "
                   "differ in the last digit")
            self.add(f"Image Interval {i}",
                     f"[OUTPUT] DHSVM writes {got:,} of the {asked:,} images of Image Variable "
                     f"{i}, {every}, and does not say so. {why}")

    def pixels(self) -> int:
        n = self.count("Number of Output Pixels")
        names: dict[str, int] = {}
        beside = []
        for i in range(1, n + 1):
            north, east = (self.number(f"{k} Coordinate {i}") for k in ("North", "East"))
            name = self.text(f"Name {i}")
            if not name:
                raise self.stop(f"Name {i}", f"is missing or empty; {EXIT_51}")
            if not self._in_basin(north, east):
                beside.append((i, name, north, east))
                continue
            folder = self.case.start_path(f"{self.case.output_prefix}Pixel.{name}").parent
            if "/" in name and not folder.is_dir():
                raise self.stop(f"Name {i}", f"= {name!r} has a '/' in it, and there is no such "
                                "directory; DHSVM stops ('Cannot open file', exit 3)")
            if name in names:
                self.add(f"Name {i}", f"[OUTPUT] pixels {names[name]} and {i} have the same name, "
                         f"{name!r}. DHSVM writes both into one file, Pixel.{name}, one over the "
                         "other")
            names.setdefault(name, i)
        if beside:
            i, name, north, east = beside[0]
            swapped = all(self._in_basin(e, n_) for _, _, n_, e in beside)
            self.add(
                f"North Coordinate {i}",
                f"[OUTPUT] pixel{'s' * (len(beside) > 1)} "
                f"{', '.join(f'{j} ({x})' for j, x, *_ in beside[:8])}"
                f"{' and more' * (len(beside) > 8)} {'lie' if len(beside) > 1 else 'lies'} outside "
                "the basin. DHSVM ignores such a pixel, and says so only in a line among its "
                "messages" + (". The north and east coordinates look swapped" if swapped else ""),
                Severity.WARNING)
        return n

    def _in_basin(self, north: float, east: float) -> bool:
        g = self.case.grid
        place = ((g.north - 0.5 * g.cellsize - north) / g.cellsize,
                 (east - (g.west + 0.5 * g.cellsize)) / g.cellsize)
        if not all(math.isfinite(p) and abs(p) < 2**31 for p in place):
            return False
        row, col = (int(math.copysign(math.floor(abs(p) + 0.5), p)) for p in place)  # Round.c
        return 0 <= row < g.nrows and 0 <= col < g.ncols and bool(self.case.mask[row, col])

    def graphics(self) -> int:
        n = self.count("Number of Graphics")
        for i in range(1, n + 1):
            self.whole(f"Graphics ID {i}")
        if n:
            self.add("Number of Graphics",
                     f"[OUTPUT] Number of Graphics = {n}: DHSVM draws them on an X11 screen. Built "
                     "without X11, as wader builds it, it crashes in the first time step")
        return n


@register(MODEL, RUN_004)
def check_run_004(case: DhsvmCase, params: dict) -> CheckOutput:
    try:
        steps = case.forcing.steps
    except NotApplicable:
        steps = None  # DHSVM-CFG-002 has the period
    asked, point = _Asked(case, steps), case.option("Extent")[:5] == "POINT"
    got: dict[str, int] = {}
    try:
        for key, what in _COUNTS.items():  # DHSVM reads all counts first
            got[what] = asked.count(key)
        if point:
            if any(got.values()):
                asked.add("Extent", "[OPTIONS] Extent = POINT: DHSVM writes its values for the "
                          "point into Aggregated.Values, and no states, maps, images or pixels, "
                          "although [OUTPUT] asks for some", Severity.WARNING)
        else:
            for read in (asked.states, asked.pixels, asked.maps, asked.images, asked.graphics):
                read()
    except _Stop as stop:
        asked.findings.append(stop.finding)
    except InputProblem as exc:
        raise NotApplicable(f"the tables or maps cannot be read: {exc}") from exc
    names = [f"{'all' if n < 0 else n} {what}{'s' * (n != 1)}" for what, n in got.items() if n]
    summary = f"the INPUT asks for {', '.join(names)}" if names else \
        "the INPUT asks for no states, maps, images or pixels"
    if steps and got.get("state", 0) > 0:
        summary += (". DHSVM writes a state at the end of the step that begins at its date, one "
                    "step late, except for the date after the last step")
    return CheckOutput(summary, asked.findings, {k.replace(" ", "_") + "s": n
                                                 for k, n in got.items()})
