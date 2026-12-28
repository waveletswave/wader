"""Conformance on PNNL's Lawler case (cases/lawler/fetch.py), wader's second reference case.

One basin cell in a grid of 3 x 3, half-hourly weather, a stream network of one segment, and maps
for the snow threshold and the albedo of fresh snow. That is far from Chiwawa, so these tests ask
of every rule whether it holds in another setup as well. PNNL ships the output of its own runs,
and DHSVM computes a setup in a fraction of a second, so each test can run it over the whole
winter.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import scan_date
from wader.models.dhsvm.forcing import parse_records
from wader.models.dhsvm.maps import state_files
from wader.models.dhsvm.mutate import MUTATIONS, MutationError, mutate_case

pytestmark = pytest.mark.case_data
SETUPS = ("gap", "forest", "opening")
STATION, OUTPUT = ("METEOROLOGY", "Station File 1"), ("OUTPUT", "Output Directory")
STATES, CONSTANTS = ("OUTPUT", "Initial State Directory"), "CONSTANTS"
MEASURED, SUMMER_TIME = datetime(2008, 2, 16), datetime(2008, 3, 9)  # where the clock changes
LATE = (3, -1, 1)  # half hours by which the weather of the three parts between them is late
STEPS = 10897


def shipped(lawler: Path, name: str) -> DhsvmCase:
    """A setup as PNNL ships it."""
    work = lawler / "run" / "wader-tests"
    work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((lawler / "MANIFEST.json").read_text())
    return DhsvmCase(lawler / manifest["setups"][name]["input"], work)


def reference(lawler: Path, name: str) -> Path:
    """The output of PNNL's own run."""
    manifest = json.loads((lawler / "MANIFEST.json").read_text())
    return lawler / manifest["setups"][name]["reference"]


def prepare(lawler: Path, name: str, folder: str, *, clock: bool = True,
            states: bool = True) -> DhsvmCase:
    """A setup in a directory of its own below ``run/``, with an output directory that exists,
    and with the clock of its forcing and the size of its states put right."""
    old = shipped(lawler, name)
    work = lawler / "run" / f"pytest-{folder}-{name}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "output").mkdir(parents=True)
    cfg = old.config.with_value(*OUTPUT, "output/")
    if clock:
        records = [line.split(maxsplit=1) for line in
                   old.path(*STATION).read_text().splitlines()]
        dates = [scan_date(date) for date, _ in records]
        edges = [0, *(sum(d < t for d in dates) for t in (MEASURED, SUMMER_TIME)), len(records)]
        numbers = [records[min(max(k + late, first), last - 1)][1]
                   for (first, last), late in zip(pairwise(edges), LATE, strict=True)
                   for k in range(first, last)]
        (work / "met.txt").write_text("".join(
            f"{date} {text}\n" for (date, _), text in zip(records, numbers, strict=True)))
        cfg = cfg.with_value(*STATION, "met.txt")
    if states:
        (work / "state").mkdir()
        [channel] = old.path(*STATES).glob("Channel.State.10.01.2007.*")
        shutil.copy(channel, work / "state")
        for spec in state_files(old):
            held = spec.path.read_bytes()
            (work / "state" / spec.path.name).write_bytes(
                held[:spec.expected_bytes(old.grid.nrows, old.grid.ncols)])
        cfg = cfg.with_value(*STATES, "state/")
    cfg.write(work / "INPUT")
    return DhsvmCase(work / "INPUT", work)


def with_constant(case: DhsvmCase, key: str, value: str | float) -> DhsvmCase:
    """The same setup with another constant: text, or a number for all cells of a map."""
    if isinstance(value, float):
        np.full((case.grid.nrows, case.grid.ncols), value, "<f4").tofile(
            case.workdir / "constant.bin")
        value = "constant.bin"
    case.config.with_entry(CONSTANTS, key, value).write(case.workdir / "INPUT")
    return DhsvmCase(case.workdir / "INPUT", case.workdir)


def check(case: DhsvmCase, *rules: str) -> dict:
    report = dhsvm.check(case.config.path, case.workdir, rules=list(rules) or None)
    return {r.rule.id.removeprefix("DHSVM-"): r for r in report.results}


def failing(results: dict) -> dict:
    """The severity of the worst finding of each rule that does not pass."""
    return {name: max((f.severity for f in r.findings), default=None)
            for name, r in results.items() if r.outcome not in (Outcome.PASS, Outcome.SKIP)}


@dataclass
class Got:
    status: int
    log: str
    files: dict[str, bytes]

    @property
    def ended(self) -> bool:
        return self.status == 0 and "END OF MODEL RUN" in self.log

    def column(self, name: str) -> np.ndarray:
        """A column of Aggregated.Values, one number for each step."""
        rows = [line.split() for line in self.files["Aggregated.Values"].decode().splitlines()]
        k = rows[0].index(name)
        return np.array([float(row[k]) for row in rows[1:]])

    @property
    def snow(self) -> np.ndarray:
        """Water in the snow, mm."""
        return 1000 * self.column("Swq")


def limit_memory() -> None:
    import resource  # POSIX only

    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))


def run(case: DhsvmCase, exe: Path) -> Got:
    """Start DHSVM in the directory of a setup that ``prepare`` has made."""
    inp = Path(case.config.path)
    got = subprocess.run(
        [str(exe), str(inp.relative_to(case.workdir)) if inp.is_relative_to(case.workdir)
         else str(inp)], cwd=case.workdir, capture_output=True, timeout=300,
        preexec_fn=limit_memory if sys.platform == "linux" else None)
    out = case.workdir / "output"
    return Got(got.returncode, (got.stdout + got.stderr).decode("latin-1"),
               {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()})


# ------------------------------------------------------------- the case as PNNL ships it
@pytest.mark.parametrize("name", SETUPS)
def test_the_setups_as_distributed(lawler, name):
    """As distributed each setup fails three rules: its forcing has three clocks (an error), its
    output directory does not exist (an error), and its interception state is written for more
    canopy layers than it has (a warning, as all of it is 0). All are tested below."""
    res = check(shipped(lawler, name))
    assert failing(res) == {"CFG-001": Severity.ERROR, "RUN-002": Severity.ERROR,
                            "STA-001": Severity.WARNING}
    # the opening has no overstory, so there is nothing for the rules on its leaves and roots
    skipped = {k for k, r in res.items() if r.outcome == Outcome.SKIP}
    assert skipped == ({"VEG-002", "VEG-003"} if name == "opening" else set())
    # the gap map has 4 bytes for each cell, as DHSVM reads it; that of Chiwawa has one
    sizes = {f["map"]: f["bytes"] for f in res["MAP-001"].metrics["files"]}
    assert sizes.get("canopy gap") == (9 * 4 if name == "gap" else None)
    assert {"snow threshold (snow parameter)", "fresh snow albedo (snow parameter)"} <= set(sizes)
    assert res["CFG-002"].metrics == {"steps": STEPS, "step_hours": 0.5}


@pytest.mark.parametrize("name", SETUPS)
def test_the_case_put_right_passes_every_rule(lawler, name):
    res = check(prepare(lawler, name, "right"))
    assert failing(res) == {}, {k: res[k].summary for k in failing(res)}
    assert not [f for r in res.values() for f in r.findings if f.severity > Severity.INFO]
    assert not any("nan" in r.summary or "-0 " in r.summary for r in res.values())
    # a network of one segment has no links to test
    assert res["NET-004"].summary == res["NET-005"].summary == "no segment flows into another one"


@pytest.mark.parametrize("name", SETUPS)
def test_the_forcing_has_three_clocks(lawler, name):
    case = shipped(lawler, name)
    [found] = [f for f in check(case, "CFG-001")["CFG-001"].findings]
    assert found.severity == Severity.ERROR
    assert ("in March it comes 9 minutes later, in October 1 hour 42 minutes later. It moves at "
            "once, around Saturday 02/16/2008 (1 hour 47 minutes earlier) and around Sunday "
            "03/09/2008 (55 minutes later).") in found.message
    assert found.values["dark_share"] == pytest.approx(0.033, abs=5e-4)
    # until 02/16 every number stands in two records in a row, and dates are written another way
    lines = case.path(*STATION).read_text().splitlines()
    first = sum(scan_date(line.split()[0]) < MEASURED for line in lines)
    numbers = [line.split()[1:] for line in lines]
    assert first % 2 == 0 and numbers[:first:2] == numbers[1:first:2]
    assert lines[first - 1].startswith("02/15/2008") and lines[first].startswith("2/16/2008")
    # daylight saving time began at 2 h on the second Sunday in March, which was 03/09/2008. The
    # records of the hour that the clock on the wall skips are the only two that are the same
    # after that, and the temperature in them is 0
    assert SUMMER_TIME.isoweekday() == 7 and 8 <= SUMMER_TIME.day <= 14
    [k] = [k for k in range(first, STEPS - 1) if numbers[k] == numbers[k + 1]]
    assert scan_date(lines[k].split()[0]) == datetime(2008, 3, 9, 2)
    assert [numbers[k + j][0] for j in (-1, 0, 1, 2)] == ["0.453000", "0.000000", "0.000000",
                                                          "-0.707000"]


def test_the_forcing_put_right_agrees_with_the_sun(lawler):
    right = check(prepare(lawler, "opening", "clock"), "CFG-001")["CFG-001"]
    months = right.metrics["late_hours_by_month"]
    assert set(months) == {10, 11, 12, 1, 2, 3, 4, 5} and not right.metrics["jumps"]
    assert max(map(abs, months.values())) < 0.21  # 12 minutes
    assert right.metrics["dark_share"] < 0.005


def test_each_record_holds_a_whole_step(lawler):
    """Half-hour records with minutes in their dates, in two styles."""
    case = shipped(lawler, "gap")
    times, numbers, *wrong = parse_records(case.path(*STATION).read_bytes(), 6)
    assert numbers.shape == (STEPS, 6) and wrong == ["", ""]
    assert set(np.diff(times).tolist()) == {1800}
    assert check(case, "MET-004")["MET-004"].outcome == Outcome.PASS


@pytest.mark.parametrize(("name", "runs"), [("gap", 10), ("forest", 8), ("opening", 9)])
def test_pnnl_ships_an_output_file_with_several_runs(lawler, name, runs):
    """What DHSVM-RUN-003 warns of has happened to PNNL's own output."""
    folder = reference(lawler, name)
    cfg = shipped(lawler, name).config.with_value(*OUTPUT, f"{folder}/")
    path = cfg.write(lawler / "run" / "wader-tests" / f"INPUT.used-{name}")
    [found] = check(DhsvmCase(path, path.parent), "RUN-003")["RUN-003"].findings
    path.unlink()
    assert found.values == {"lines": runs * STEPS, "runs": runs}
    assert f"has {runs * STEPS:,} lines of {runs} earlier runs, from 10/01/2007" in found.message
    lines = (folder / "saturation_extent.txt").read_text().splitlines()
    assert len({tuple(lines[k:k + STEPS]) for k in range(0, len(lines), STEPS)}) > 1  # not alike


# ------------------------------------------------------------------- the mutations
# Mutations that need more than one segment, basin cell or station in a folder, a time step that
# is longer than an hour, and snow or water on the trees at the start.
NOT_HERE = {"reverse-network", "jump", "force-wire", "cut-main-stem", "dangling-outlet", "cycle",
            "map-swap-row-col", "pit-in-dem", "stray-forcing-file", "state-off-the-steps",
            "snow-state-in-kelvin", "canopy-state-in-mm"}
OF_GAPS = {"gap-wider-than-its-cell"}
OF_TREES = {"cover-in-percent", "vpd-in-kpa", "leafless-overstory", "lai-from-october",
            "cumulative-root-fractions", "canopy-height-cm"}
IN_ONE_CELL = {"shallow-soil", "nan-soil-depth", "unknown-veg-class", "unknown-soil-class",
               "nan-in-soil-state", "nan-in-snow-state"}
# Exit status of DHSVM where it is not 0
STOPS = {
    "zero-slope": 5, "missing-class": 5, "truncate-map": 2, "shallow-soil": 255,
    "field-capacity-above-porosity": 11, "nodata-veg": 1, "unknown-veg-class": 255,
    "unknown-soil-class": 32, "truncate-state": 2, "missing-output-dir": 3,
    "temperature-in-kelvin": 47, "gap-in-forcing": 23, "option-in-lower-case": 51,
    "gaps-without-light": 71, "long-output-path": -6, "leafless-overstory": 255,
    "impervious-without-file": 51, "gap-wider-than-its-cell": -11, "nan-in-snow-state": 47,
}
BY_WEATHER = {"cover-in-percent", "canopy-height-cm"}  # 0, or 47 after some days or weeks


def mutants(case: DhsvmCase, folder: Path):
    """(name, targets, INPUT) of every mutation, with None where it does not fit the case."""
    for mutation, (info, _) in MUTATIONS.items():
        out = folder / "m"
        shutil.rmtree(out, ignore_errors=True)
        try:
            path, _ = mutate_case(case, mutation, out,
                                  {"cells": 1} if mutation in IN_ONE_CELL else None)
        except MutationError:
            path = None
        yield mutation, info.targets, path


@pytest.mark.parametrize("name", SETUPS)
def test_every_mutation_that_fits_is_caught(lawler, name, short_tmp):
    case = prepare(lawler, name, "mutants")
    left_out = set()
    for mutation, targets, path in mutants(case, short_tmp):
        if path is None:
            left_out.add(mutation)
            continue
        found = failing(check(DhsvmCase(path, case.workdir)))
        assert found.keys() & {t.removeprefix("DHSVM-") for t in targets}, (mutation, found)
    assert left_out == NOT_HERE | (set() if name == "gap" else OF_GAPS) | (
        OF_TREES if name == "opening" else set())


@pytest.mark.dhsvm
@pytest.mark.parametrize("name", ["gap", "forest"])
def test_dhsvm_and_the_mutants(lawler, dhsvm_bin, name, short_tmp):
    """DHSVM does here what it does with the same mutations of Chiwawa and of the synthetic case:
    it stops with the same exit status, or it runs to the end."""
    case = prepare(lawler, name, "mutants-run")
    wrong = {}
    for mutation, _, path in mutants(case, short_tmp):
        if path is None or mutation == "nodata-veg" and sys.platform != "linux":
            continue
        shutil.rmtree(case.workdir / "output")
        (case.workdir / "output").mkdir()
        got = run(DhsvmCase(path, case.workdir), dhsvm_bin)
        allowed = (0, 47) if mutation in BY_WEATHER else (STOPS.get(mutation, 0),)
        if got.status not in allowed or got.ended != (got.status == 0):
            wrong[mutation] = got.status, got.log[-200:]
    assert not wrong


# ----------------------------------------------------------------- experiments with DHSVM
@pytest.mark.dhsvm
def test_dhsvm_gives_the_output_that_pnnl_ships(lawler, dhsvm_bin):
    """All numbers that both have, but for one column in another unit (cases/lawler/run.py)."""
    got = subprocess.run(
        [sys.executable, str(REPO / "cases" / "lawler" / "run.py"), "--case", str(lawler),
         "--dhsvm", str(dhsvm_bin)], capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    for name, runs in (("gap", 10), ("forest", 8), ("opening", 9)):
        summary = json.loads((lawler / "run" / name / "summary.json").read_text())
        assert summary["problems"] == [] and summary["runs_in_reference_extent"] == runs
        assert list(summary["other_columns"]) == ([] if name == "opening" else
                                                  ["PotTransp.Story0"])


@pytest.mark.dhsvm
@pytest.mark.parametrize("name", SETUPS)
def test_a_state_for_two_canopy_layers_changes_nothing_here(lawler, dhsvm_bin, name):
    """DHSVM reads 3 data sets of the interception state, or 1 without a canopy, and the file has
    5. It would take the third for the wrong variable, but all of them are 0."""
    old, new = (prepare(lawler, name, f"states-{right}", clock=False, states=right)
                for right in (False, True))
    [found] = [f for f in check(old, "STA-001")["STA-001"].findings if f.severity > Severity.INFO]
    assert found.severity == Severity.WARNING and "5 data sets, as a state written" in found.message
    assert found.message.endswith("hold the same numbers in the basin, so the run starts as it "
                                  "should")
    assert check(new, "STA-001")["STA-001"].outcome == Outcome.PASS
    assert run(old, dhsvm_bin).files == run(new, dhsvm_bin).files


@pytest.mark.dhsvm
@pytest.mark.parametrize(("name", "most", "loss"), [
    ("gap", (177.1, 175.0), 3.6), ("forest", (172.4, 168.5), 9.2),
    ("opening", (148.1, 142.2), 25.7)])
def test_dhsvm_with_the_clocks_put_right(lawler, dhsvm_bin, name, most, loss):
    old, new = (run(prepare(lawler, name, f"clock-{right}", clock=right), dhsvm_bin).snow
                for right in (False, True))
    assert (old.max(), new.max()) == pytest.approx(most, abs=0.1)
    assert (old - new).max() == pytest.approx(loss, abs=0.1)


@pytest.mark.dhsvm
@pytest.mark.parametrize(("key", "value", "least", "words"), [
    ("Snow Threshold", -9999.0, 0, "Precipitation stays rain down to -9999 degC"),
    ("Snow Threshold", 276.15, 154.7, "Even at 10 degC 96% of the precipitation is snow"),
    ("Snow Threshold", float("nan"), 0, "compared with a number that is not finite"),
    ("Rain Threshold", -9999.0, 123.8, "At -10 degC only 0.13% of the precipitation is snow"),
])
def test_a_threshold_that_is_a_map(lawler, dhsvm_bin, key, value, least, words):
    """The case has its Snow Threshold as a map, Ts.bin, with 3 degC in every cell. With a mark
    for missing data in it DHSVM runs to the end without a word."""
    case = prepare(lawler, "opening", "threshold")
    usual = run(case, dhsvm_bin)
    assert usual.ended and usual.snow.max() == pytest.approx(142.2, abs=0.1)
    case = with_constant(case, key, value)
    got = run(case, dhsvm_bin)
    assert got.ended and got.log.lower().count("warning") == usual.log.lower().count("warning")
    assert got.snow.max() == pytest.approx(least, abs=0.1)
    [found] = check(case, "MET-003")["MET-003"].findings
    assert (found.severity, found.level) == (Severity.ERROR, "L1")
    assert found.message.startswith("in 1 of 1 basin cell, ") and words in found.message


@pytest.mark.dhsvm
def test_the_diameter_of_a_canopy_gap(lawler, dhsvm_bin):
    """The gap of 60 m in the cell of 90 m, and others in its place."""
    entry = ("VEGETATION", "Canopy Gap Map File")
    most = {}
    for diameter in (60, 80, 101.5, 101.6, 197, 1, 0, -9999, np.nan):
        case = prepare(lawler, "gap", "diameter")
        gaps = np.fromfile(case.path(*entry), "<f4")
        assert gaps.tolist() == [0, 0, 0, 0, 60, 0, 0, 0, 0]
        gaps[4] = diameter
        gaps.tofile(case.workdir / "gap.bin")
        case.config.with_value(*entry, "gap.bin").write(case.workdir / "INPUT")
        case = DhsvmCase(case.workdir / "INPUT", case.workdir)
        found = [(f.severity, f.level) for f in check(case, "VEG-007")["VEG-007"].findings]
        got = run(case, dhsvm_bin)
        if diameter > 101.55:  # its area is that of the cell
            assert got.status == -11 and found == [(Severity.ERROR, "L1")]
            continue
        assert got.ended and found == ([(Severity.WARNING, "L2")] if diameter == 1 else [])
        most[diameter] = got.snow.max()
    assert (most[60], most[80], most[0]) == pytest.approx((175.0, 233.4, 103.3), abs=0.1)
    assert most[-9999] == list(most.values())[-1] == most[0]
    assert abs(most[1] - most[0]) < 0.15


@pytest.mark.dhsvm
def test_the_lapse_rate_makes_the_air_pressure_too(lawler, dhsvm_bin):
    """The only basin cell and its station both lie at 1,000 m, so the rate has no other effect."""
    got = {}
    for rate in ("-0.0065", "0", "0.28", "0.29", "1"):
        case = with_constant(prepare(lawler, "opening", "pressure"), "Temperature Lapse Rate", rate)
        got[rate] = run(case, dhsvm_bin), check(case, "MET-003")["MET-003"]
    most = {rate: g.snow.max() for rate, (g, _) in got.items() if g.ended}
    assert most["-0.0065"] == pytest.approx(142.2, abs=0.1) and not got["-0.0065"][1].findings
    assert most["0"] == pytest.approx(135.1, abs=0.1)
    [f] = got["0"][1].findings
    assert f.severity == Severity.INFO and f.message.endswith(
        "At 1,000 m, the highest basin cell, that is 13% too much")
    assert got["0.28"][0].ended and not np.isnan(got["0.28"][0].snow).any()
    for rate, nan in (("0.28", False), ("0.29", True), ("1", True)):
        g, r = got[rate]
        assert (g.status == 47 or bool(np.isnan(g.snow).any())) == nan
        [f] = r.findings
        assert f.severity == Severity.ERROR and ("is NaN at 1,000 m. It stops" in f.message) == nan


@pytest.mark.dhsvm
def test_a_multiplier_among_the_options(lawler, dhsvm_bin):
    """The INPUT files have Precipitation Multiplier Map, without a value, in [OPTIONS]. DHSVM
    looks for it in [CONSTANTS], so a value given there has no effect."""
    case = prepare(lawler, "opening", "multiplier")
    key = "Precipitation Multiplier Map"
    assert case.config.get("OPTIONS", key) == "" and case.config.entry(CONSTANTS, key) is None
    usual = run(case, dhsvm_bin)
    case.config.with_value("OPTIONS", key, "nan").write(case.workdir / "INPUT")
    case = DhsvmCase(case.workdir / "INPUT", case.workdir)
    got = run(case, dhsvm_bin)
    assert got.ended and got.files.keys() == usual.files.keys()
    assert got.files["Aggregated.Values"] == usual.files["Aggregated.Values"]
    found = [f for f in check(case, "CFG-003")["CFG-003"].findings if f.severity > Severity.INFO]
    assert len(found) == 1 and "[CONSTANTS]" in found[0].message
