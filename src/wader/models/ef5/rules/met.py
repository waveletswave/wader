"""The files of rain, evapotranspiration and temperature (EF5-MET-001).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import gzip
import struct
from bisect import bisect
from os.path import commonprefix
from pathlib import Path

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
from wader.models.ef5.control import Task, file_name, say_time
from wader.models.ef5.forcing import KINDS, Use, files, steps, too_fine
from wader.models.ef5.grids import why_unreadable

MODEL = "ef5"
SRC = "chrimerss/EF5@ac5b513 "
CAP = 20  # files listed per finding
STYLES = ("simu", "simu_rp", "cali_ars", "cali_dream", "basin_avg")  # those that need weather
INSTEAD = {"precip": "no rain", "pet": "no evapotranspiration", "temp": "0 degC"}
SAYS = {"precip": "Its log names {them}, and `missingQPE` in results.json counts {them}.",
        "pet": "Only its log names {them}: `missingQPE` in results.json counts files of "
               "precipitation.",
        "temp": "Only its log names {them}."}

MET_001 = RuleInfo(
    id="EF5-MET-001",
    title="EF5 finds a file of rain and one of evapotranspiration for every time step, and one of "
          "temperature if it has a snow model",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "EF5 makes the name of each file of weather from the time. If there is no file of that "
        "name, or none that it can read, it takes no rain, no evapotranspiration or 0 degC for "
        "that time, writes a line into its log, and ends with exit status 0 like any other run. A "
        "wrong LOC, NAME, TYPE or FREQ does that to all files, and a gap in a download to a few. "
        "The time in a name is the end of the interval that a file is for: files that are named "
        "after its beginning are all there but the last one, and all of them come too early. If "
        "the folder goes on beyond the end of the run even that one is there, and the names do not "
        "tell. With FREQ=1m EF5 opens the file of the month in which the interval ends: a run that "
        "begins in February takes the one of March. wader looks at the head of each file, not at "
        "its numbers yet: a download that broke off passes, and EF5 says nothing of it either. "
        "EF5 refuses rain and evapotranspiration that come more often than its time steps (L0)."
    ),
    evidence=(
        Evidence(
            "Each forcing has a clock that starts at TIME_BEGIN and goes on by one FREQ when the "
            "time step has passed it, by one only, however long the step is. The name of the "
            "file is LOC, a slash, and NAME with the time of that clock. The first time step ends "
            "one TIMESTEP after TIME_BEGIN.",
            Status.VERIFIED_SOURCE,
            SRC + "Simulator.cpp:115-121, 840-869, 1357-1358; DatedName.cpp:14-69; "
                  "TimeVar.cpp:224-255",
        ),
        Evidence(
            "If EF5 cannot read a file, it takes 0 in every cell, writes 'Missing precip file', "
            "'Missing PET file' or 'Missing Temp file' with the name into its log, and goes on. "
            "PRECIPFORECAST and TEMPFORECAST take the place of a file that is missing. "
            "missingQPE in results.json counts the files of precipitation only.",
            Status.VERIFIED_SOURCE,
            SRC + "Simulator.cpp:866-919, 1770-1771; PrecipReader.cpp:58-66; "
                  "PETReader.cpp:43-49; TempReader.cpp:53-61",
        ),
        Evidence(
            "EF5 ends with an error if the FREQ of the precipitation or the evapotranspiration is "
            "shorter than TIMESTEP. It then computes nothing, and the exit status is 0.",
            Status.VERIFIED_SOURCE,
            SRC + "Simulator.cpp:84-92; ExecutionController.cpp:133-141; EF5.cpp:52",
        ),
        Evidence(
            "With PRELOAD_FILE, and in every calibration with califorcings.bin, EF5 takes the "
            "weather of all steps from that file in OUTPUT, if it is there and has the same "
            "beginning, end and number of steps. It opens no other file then.",
            Status.VERIFIED_SOURCE,
            SRC + "Simulator.cpp:416-438, 2019-2047; ExecutionController.cpp:152-159, 175-182",
        ),
        Evidence(
            "wader foresees the names that EF5 asks for. That was tested on 4,000 random time "
            "steps, periods, frequencies and forms of names, from seconds to years: EF5 asked for "
            "the same 78,000 files in the same order.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_forcing.py::test_ef5_asks_for_the_same_files runs 150 more of them "
            "(2026-12-29)",
        ),
        Evidence(
            "Camp Branch without the file of its wettest hour has 3.05 instead of 3.91 mm of flow "
            "in ten days, and missingQPE is 1. Without one file of evapotranspiration it has 3.92 "
            "mm, and missingQPE is 0. With the files of rain named after the beginning of their "
            "hours it has 3.94 mm, all of it an hour early, and missingQPE is 1. The exit status "
            "is 0 each time.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_ef5_runs.py::test_ef5_runs_every_mutant (2026-12-29)",
        ),
    ),
    mutations=("missing-rain-file", "missing-pet-file", "rain-named-after-the-beginning"),
    params={"most_missing_files": 0},
    reasons={
        "most_missing_files": (
            "One missing file can be the one of the flood: in Camp Branch the wettest hour makes "
            "22% of the flow. A larger number turns the error into a warning up to that many "
            "files, as for a long run on radar data with known gaps."),
    },
)


def _neighbour(path: Path) -> str:
    """A file in the same folder with a name like the one that is missing."""
    if path.exists():
        return ""
    try:
        names = sorted(p.name for p in path.parent.iterdir())
    except OSError:
        return f"; there is no folder {path.parent.name!r}" if not path.parent.is_dir() else ""
    if not names:
        return "; the folder is empty"
    k = bisect(names, path.name)
    near = max(names[max(k - 1, 0): k + 1], key=lambda n: len(commonprefix([n, path.name])))
    return f"; the folder holds {near}"


def saved(case: Ef5Case, task: Task) -> str | None:
    """The file of an earlier run from which EF5 takes the weather of all steps instead, if there
    is one for this period: ``LoadSavedForcings`` (Simulator.cpp:416-438, 2019-2047). A
    calibration always looks for ``califorcings.bin`` (ExecutionController.cpp:158, 181)."""
    name = "califorcings.bin" if task.calibrates else task.paths.get("preload_file")
    if not name or task.style == "basin_avg":
        return None
    text = f"{task.paths['output']}/{name}"
    try:
        with gzip.open(case.path(text)) as f:
            begin, end, count = struct.unpack("<3q", f.read(24))
    except (OSError, EOFError, struct.error):
        return None
    same = (begin, end) == (task.begin, task.end) and count == sum(1 for _ in steps(task))
    return text if same else None


def _missing(case: Ef5Case, task: Task, key: str) -> tuple[dict[str, Use], dict[str, str]]:
    """The files that EF5 opens for a forcing, and those of them that it gets nothing from, with
    the reason. A forecast takes the place of a file that is not there (Simulator.cpp:866-907)."""
    kind = task.forcing[key].type
    used = files(task, key)
    why = {name: reason for name in used
           if (reason := why_unreadable(case.path(name), kind)) is not None}
    forecast = KINDS[key][1]
    if why and forecast in task.forcing:
        kind = kind if key == "temp" else task.forcing[forecast].type  # Simulator.cpp:872, 891
        at = {step: name for name, use in files(task, forecast).items() for step in use.steps}
        there: dict[str, bool] = {}
        for name in list(why):
            for step in used[name].steps:
                there.setdefault(at[step], why_unreadable(case.path(at[step]), kind) is None)
            if all(there[at[step]] for step in used[name].steps):
                del why[name]
    return used, why


@register(MODEL, MET_001)
def check_met_001(case: Ef5Case, params: dict) -> CheckOutput:
    tasks = [task for task in case.tasks if task.style in STYLES]
    if not tasks:
        raise NotApplicable("no task needs the weather")
    most = int(params["most_missing_files"])
    findings, said, metrics = [], [], {}
    for task in tasks:
        of = f" of task {task.name}" if len(tasks) > 1 else ""
        for key in too_fine(task):
            findings.append(Finding(
                MET_001.id, Severity.ERROR,
                f"The {KINDS[key][0]}{of} comes every {task.forcing[key].every}, and the time step "
                f"is {task.step}. EF5 takes no files that come more often than its time steps: it "
                "computes nothing and ends with exit status 0.", {}, {}, "L0"))
        if too_fine(task):
            continue
        kept = saved(case, task)
        if kept:
            findings.append(Finding(
                MET_001.id, Severity.INFO,
                f"EF5 takes the weather{of} from {kept}, which an earlier run has left there for "
                "this period. It opens no other file, and does not see it if they have changed.",
                {}, {}, "L1"))
            continue
        keys = ["precip"] if task.style == "basin_avg" else [
            "precip", "pet", *["temp"] * bool(task.snow)]
        for key in keys:
            finding, summary, numbers = _one(case, task, key, of, most)
            findings += finding
            said.append(summary)
            metrics[f"{key}{of.replace(' of task ', '_')}"] = numbers
    return CheckOutput("; ".join(said) or "EF5 opens no file of weather", findings, metrics)


def _one(case: Ef5Case, task: Task, key: str, of: str,
         most: int) -> tuple[list[Finding], str, dict]:
    what, forcing = KINDS[key][0], task.forcing[key]
    used, why = _missing(case, task, key)
    n_steps = sum(len(use.steps) for use in used.values())
    findings = []
    late = [(name, step, use.until) for name, use in used.items() for step in use.steps
            if use.until < step]
    if late:
        name, step, until = late[0]
        findings.append(Finding(
            MET_001.id, Severity.ERROR,
            f"The files of {what}{of} fall behind: at each time step EF5 goes on by one file "
            f"({forcing.every}) at most, however long the step is. At {say_time(step)} it opens "
            f"{name}, the file of {say_time(until)}. That holds for {len(late):,} of {n_steps:,} "
            "steps.",
            {"first": name}, {"steps": len(late)}, "L1"))
    if why:
        first = next(iter(why))
        hit = sum(len(used[name].steps) for name in why)
        gone = sum(w == "does not exist" for w in why.values())
        text = f"{len(why):,} of the {len(used):,} files of {what}{of} " + " or ".join(
            ["is missing" if gone == 1 == len(why) else "are missing"] * (gone > 0)
            + ["cannot be read"] * (gone < len(why)))
        text += f": {first} {why[first]}{_neighbour(case.path(first))}."
        text += (f" EF5 takes {INSTEAD[key]} for {hit:,} of {n_steps:,} time steps and goes on. "
                 + SAYS[key].format(them="it" if len(why) == 1 else "them"))
        text += _stamp(case, task, key, used, why)
        findings.append(Finding(
            MET_001.id, Severity.ERROR if len(why) > most else Severity.WARNING, text,
            {"files": list(why)[:CAP]},
            {"missing_files": len(why), "files": len(used), "steps": hit}, "L1"))
    summary = f"{len(used) - len(why):,} of {len(used):,} files of {what}{of}"
    return findings, summary, {"files": len(used), "missing": len(why), "steps": n_steps}


def _stamp(case: Ef5Case, task: Task, key: str, used: dict, why: dict) -> str:
    """A hint if the files seem to be named after the beginning of their intervals: then the last
    one is missing, and the one of the beginning of the run is there and never opened."""
    forcing = task.forcing[key]
    unused = f"{forcing.folder}/{forcing.file.at(task.begin)}"
    last = next(reversed(used))
    if last not in why or len(why) == len(used) or unused in used:
        return ""
    if why_unreadable(case.path(unused), forcing.type) is not None:
        return ""
    return (f" It never opens {file_name(unused).name}: for EF5 the time in a name is the end of "
            "the interval. If these files are named after its beginning, all of them come one "
            f"interval ({forcing.every}) too early.")
