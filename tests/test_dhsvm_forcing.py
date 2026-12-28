"""Experiments with DHSVM itself on the weather, the clock and the period.

They are the evidence (status ``verified-experiment``) of DHSVM-CFG-001/002 and DHSVM-MET-001 to
004. Every run uses the Chiwawa case for a few days and differs in one thing from the case as it
is or, in most tests, from the case with its 13 forcing files listed as stations.
"""

from __future__ import annotations

import dataclasses
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO, _missing, make_synthetic_case
from test_dhsvm_runs import FORCING_MUTATIONS, limit_memory

from wader.cache import chiwawa_dir
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.met import deg2utm
from wader.models.dhsvm.mutate import mutate_case
from wader.models.dhsvm.sun import sun

pytestmark = [pytest.mark.dhsvm, pytest.mark.case_data]
END = "10/05/1970-00"  # four days, with 1.4 mm of rain
STEPS = 33
MET, TIME, AREA, CONSTANTS, OPTIONS = "METEOROLOGY", "TIME", "AREA", "CONSTANTS", "OPTIONS"
T, WIND, RH, SW, LW, P = range(1, 7)  # places in a record, after its date
NO_SHADING = {(OPTIONS, "Shading"): "FALSE"}


@dataclass
class Run:
    status: int
    log: str
    output: Path

    @property
    def ended(self) -> bool:
        return "END OF MODEL RUN" in self.log

    @property
    def warnings(self) -> int:
        return sum("warning" in line for line in self.log.lower().splitlines())

    @property
    def water(self) -> tuple[float, float]:
        """Precipitation and evapotranspiration of the run, mm."""
        text = (self.output / "Mass.Final.Balance").read_text()
        rain, et = (re.search(rf"{re.escape(key)} \.+\s+(\S+)", text)[1]
                    for key in ("Precip/Inflow", "ET"))
        return float(rain), float(et)

    @property
    def flow(self) -> np.ndarray:
        """The flow at the outlet in each step."""
        rows = [line.split() for line in
                (self.output / "Streamflow.Only").read_text().splitlines()[1:]]
        return np.array([float(row[1]) for row in rows if len(row) > 1])

    def column(self, name: str) -> np.ndarray:
        """A column of Aggregated.Values, one number for each step."""
        head, *rows = (self.output / "Aggregated.Values").read_text().splitlines()
        at = head.split().index(name)
        rows = [row.split() for row in rows]
        return np.array([float(row[at]) for row in rows if len(row) > at])

    @property
    def light(self) -> np.ndarray:
        """Whether shortwave reached the canopy or the ground in each step."""
        return self.column("NetShort.Story1") + self.column("NetShort.Story2") > 0


def run(config: DhsvmConfig, name: str, dhsvm_bin: Path, end: str | None = END,
        timeout: float = 600) -> Run:
    """Run DHSVM whether it succeeds or not."""
    work = chiwawa_dir() / "run" / f"pytest-met-{re.sub(r'[^A-Za-z0-9]+', '-', name)[:60]}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "output").mkdir(parents=True)
    if end is not None:
        config = config.with_value(TIME, "Model End", end)
    config.with_value("OUTPUT", "Output Directory", "output/").write(work / "INPUT")
    got = subprocess.run([str(dhsvm_bin), "INPUT"], cwd=work, capture_output=True, text=True,
                         errors="replace", timeout=timeout,
                         preexec_fn=limit_memory if sys.platform == "linux" else None)
    return Run(got.returncode, got.stdout + got.stderr, work / "output")


def with_entries(config: DhsvmConfig, entries: dict[tuple[str, str], str]) -> DhsvmConfig:
    """New entries at the start of their sections. DHSVM takes the first of two with one name."""
    text = config.text
    for section in {s for s, _ in entries}:
        new = "".join(f"{key} = {value}\n" for (s, key), value in entries.items() if s == section)
        text, n = re.subn(rf"(?m)^(\[{section}\][^\n]*\n)", lambda m, new=new: m[1] + new, text)
        assert n == 1, section
    return DhsvmConfig(text, config.path)


def levels(config: DhsvmConfig, workdir: Path, rule: str, tmp_path: Path) -> set[str]:
    """The levels of what the rule finds in an INPUT."""
    path = config.with_value(TIME, "Model End", END).write(tmp_path / "INPUT.checked")
    return {f.level for f in dhsvm.check(path, workdir, rules=[rule]).results[0].findings}


@pytest.fixture(scope="module")
def case(chiwawa_input, chiwawa_workdir) -> DhsvmCase:
    return DhsvmCase(chiwawa_input, chiwawa_workdir)


@pytest.fixture(scope="module")
def listed(case) -> DhsvmConfig:
    """The case with its forcing files as stations of the INPUT, and without shading, which
    needs a map for each time step of the day."""
    points = {p.name: p for p in case.forcing.points}
    zone = int(case.config.get(MET, "UTM Zone"))
    entries = {(MET, "Number of Stations"): str(len(case.forcing.used))}
    for i, s in enumerate(case.forcing.used, 1):
        east, north = deg2utm(points[s.name].lat, points[s.name].lon, zone)
        entries |= {(MET, f"Station Name {i}"): f"s{i}", (MET, f"North Coordinate {i}"): str(north),
                    (MET, f"East Coordinate {i}"): str(east),
                    (MET, f"Elevation {i}"): f"{s.elevation:.3f}",
                    (MET, f"Station File {i}"): str(s.path.resolve())}
    return with_entries(case.config, entries | NO_SHADING | {
        (OPTIONS, "Gridded Met data"): "FALSE"})


@pytest.fixture(scope="module")
def base(listed, dhsvm_bin) -> Run:
    got = run(listed, "as it is", dhsvm_bin)
    assert got.status == 0 and got.ended
    return got


def written(listed: DhsvmConfig, folder: Path, change: Callable[[list[list[str]]], list],
            days: float = 5) -> DhsvmConfig:
    """The case with other station files: ``change`` gets the records of the first days."""
    folder.mkdir(parents=True, exist_ok=True)
    count = int(listed.get(MET, "Number of Stations"))
    for i in range(1, count + 1):
        with open(listed.get(MET, f"Station File {i}")) as f:
            rows = [next(f).split() for _ in range(round(8 * days))]
        lines = [row if isinstance(row, str) else " ".join(row) for row in change(rows)]
        (folder / f"s{i}.txt").write_text("\n".join(lines) + "\n")
        listed = listed.with_value(MET, f"Station File {i}", str(folder / f"s{i}.txt"))
    return listed


def one(place: int, text: str, step: int = 9) -> Callable:
    """One number replaced in the record of one step."""
    def change(rows):
        rows[step][place] = text
        return rows
    return change


def every(place: int, text: str) -> Callable:
    def change(rows):
        for row in rows:
            row[place] = text
        return rows
    return change


# ---------------------------------------------------------------- mutations
def test_the_same_forcing_as_stations(base, case, dhsvm_bin):
    got = run(case.config.with_value(OPTIONS, "Shading", "FALSE"), "gridded", dhsvm_bin)
    assert got.water == pytest.approx(base.water, abs=2e-3)
    assert got.flow == pytest.approx(base.flow, rel=1e-3) and got.warnings == base.warnings
    assert base.water == pytest.approx((1.39, 5.74), rel=0.02) and len(base.flow) == STEPS - 1


@pytest.mark.parametrize("mutation", sorted(FORCING_MUTATIONS - {"gap-in-forcing",
                                                                 "stations-beside-the-grid"}))
def test_dhsvm_runs_the_mutant(mutation, case, base, dhsvm_bin, short_tmp):
    """Each runs to the end with exit status 0 and no more warnings than the case."""
    config = case.config.with_value(OPTIONS, "Shading", "FALSE").with_value(TIME, "Model End", END)
    path = config.write(short_tmp / "INPUT")
    mutated, m = mutate_case(DhsvmCase(path, case.workdir), mutation, short_tmp / "mut")
    got = run(DhsvmConfig.read(mutated), mutation, dhsvm_bin, end=None)
    assert got.status == 0 and got.ended, got.log[-1000:]
    assert got.warnings <= base.warnings
    if mutation == "end-before-start":
        assert not len(got.flow) and got.water == (0, 0)  # not one step
        return
    (rain, et), (rain_0, et_0) = got.water, base.water
    if mutation == "stray-forcing-file":
        assert "Final number of stations in bounding box is 14" in got.log
        assert rain != pytest.approx(rain_0, rel=1e-3)
    elif mutation == "rain-in-mm":
        assert rain == pytest.approx(1000 * rain_0, rel=0.01)
        assert got.flow[-1] > 2 * base.flow[-1]
    elif mutation == "temperature-in-kelvin":
        assert et < 0.02 * et_0 and got.flow[-1] > 1.2 * base.flow[-1]
    elif mutation == "finer-forcing":
        assert rain == pytest.approx(rain_0 / 3, rel=0.01)
    elif mutation == "lapse-rate-sign":
        assert rain == pytest.approx(rain_0, rel=1e-4) and abs(et / et_0 - 1) > 0.01
    elif mutation == "nodata-in-dem":  # one cell of 55,046
        assert m.changes == ["DEM: row 230, column 137 from 1092.27 to -9999 m"]
        assert got.flow == pytest.approx(base.flow, rel=1e-3)
        assert rain == pytest.approx(rain_0, rel=1e-3) and abs(et / et_0 - 1) < 1e-3
    else:
        assert mutation == "meridian-of-utc"
        assert (got.light != base.light).any() and abs(et / et_0 - 1) > 0.01


@pytest.mark.parametrize(("mutation", "status", "message"), [
    ("gap-in-forcing", 23, "Invalid date specified in"),
    ("stations-beside-the-grid", 69, "No gridded met file is found within the basin boundary"),
])
def test_dhsvm_stops_on_mutant(mutation, status, message, case, dhsvm_bin, short_tmp):
    mutated, _ = mutate_case(case, mutation, short_tmp / "mut")
    got = run(DhsvmConfig.read(mutated), mutation, dhsvm_bin)
    assert got.status == status and message in got.log and not got.ended


# ----------------------------------------------------------------- stations
def test_stations_beside_the_grid_give_no_weather(listed, base, case, dhsvm_bin, tmp_path):
    path = listed.write(tmp_path / "INPUT")
    mutated, _ = mutate_case(DhsvmCase(path, case.workdir), "stations-beside-the-grid",
                             tmp_path / "mut")
    got = run(DhsvmConfig.read(mutated), "swapped", dhsvm_bin)
    assert got.status == 0 and got.ended and got.warnings <= base.warnings
    assert "Final number of stations in bounding box is 0" in got.log
    assert got.water == (0, 0) and not got.light.any()


@pytest.mark.parametrize(("north", "status"), [("nan", 0), ("inf", 16), ("-1e30", 16)])
def test_a_coordinate_that_is_no_place(north, status, listed, case, dhsvm_bin, tmp_path):
    config = listed.with_value(MET, "North Coordinate 5", north)
    got = run(config, "no-coordinate", dhsvm_bin, end="10/01/1970-03")
    assert got.status == status, got.log[-500:]
    assert ("Absolute value of number larger than MAX_INT" in got.log) == (status == 16)
    assert ("Final number of stations in bounding box is 12" in got.log) == (status == 0)
    assert levels(config, case.workdir, "MET-001", tmp_path) == {"L1" if status == 0 else "L0"}


@pytest.mark.skipif(sys.platform != "linux", reason="what lies behind an array depends on the "
                                                    "system")
def test_a_station_just_south_of_the_grid_crashes(listed, case, dhsvm_bin, tmp_path):
    g = case.grid
    for row, status in ((g.nrows, -signal.SIGSEGV), (g.nrows + 1, 0)):
        north = g.north - (row + 0.5) * g.cellsize
        config = listed.with_value(MET, "North Coordinate 5", str(north))
        config = config.with_value(OPTIONS, "Outside", "TRUE")
        got = run(config, f"south-{row}", dhsvm_bin, end="10/01/1970-03")
        assert got.status == status, got.log[-500:]
        assert levels(config, case.workdir, "MET-001", tmp_path) == ({"L1"} if status else set())


@pytest.mark.parametrize(("entries", "status", "message"), [
    ({"GRID_DECIMAL": "4"}, 69, "doesn't exist"),
    ({"Met File Path": "{path}"}, 69, "No gridded met file is found"),  # without a slash
    ({"Met File Path": "nowhere/"}, 3, "Cannot open file"),
    ({"UTM Zone": "11"}, 69, "No gridded met file is found"),
    ({"Outside": "TRUE"}, 69, "No gridded met file is found"),
])
def test_dhsvm_stops_on_gridded_forcing(entries, status, message, case, dhsvm_bin, tmp_path):
    folder = str(case.start_path(case.forcing.folder[0]).resolve())
    config = case.config.with_value(MET, "Met File Path", folder + "/")
    for key, value in entries.items():
        config = config.with_value(OPTIONS if key == "Outside" else MET, key,
                                   value.replace("{path}", folder))
    got = run(config, "gridded-" + "-".join(entries), dhsvm_bin)
    assert got.status == status and message in got.log and not got.ended
    assert levels(config, case.workdir, "MET-001", tmp_path) == {"L0"}


def test_a_file_without_coordinates_repeats_a_station(case, dhsvm_bin, tmp_path):
    """DHSVM reads the folder in the order in which the file system lists it. For a name without
    coordinates it has those of the entry before, and for the first one what is in memory."""
    folder = tmp_path / "forcing"
    folder.mkdir()
    for s in case.forcing.used:
        (folder / s.path.name).symlink_to(s.path.resolve())
    for name in ("README", "notes.txt"):
        (folder / name).write_text("")
        if os.listdir(folder)[0] != name:
            break
        (folder / name).unlink()
    config = case.config.with_value(MET, "Met File Path", f"{folder}/")
    got = run(config, "readme", dhsvm_bin, end="10/01/1970-03")
    assert got.status == 0 and "Final number of stations in bounding box is 14" in got.log
    assert levels(config, case.workdir, "MET-001", tmp_path) == {"L1"}


# --------------------------------------------------------------- the records
@pytest.mark.parametrize(("change", "status"), [
    (lambda rows: rows[8:], 23),  # begin a day late
    (lambda rows: rows[:10], 23),  # end early
    (lambda rows: [["date", "T", "W", "RH", "SW", "LW", "P"], *rows], 23),
    (lambda rows: [["1970-10-01-" + r[0][-2:], *r[1:]] for r in rows], 23),
    (lambda rows: [*rows[:4], rows[5], rows[4], *rows[6:]], 23),
    (lambda rows: [[*r, "0"] for r in rows], 23),  # a number more
    (lambda rows: [r[:-1] for r in rows], 23),  # a number less
    (lambda rows: [[r[0], *(v.replace(".", ",") for v in r[1:])] for r in rows], 5),
    (lambda rows: [[",".join(r)] for r in rows], 23),
], ids=["late", "short", "heading", "ISO dates", "order", "more", "less", "decimal commas",
        "commas"])
def test_dhsvm_stops_on_station_files(change, status, listed, case, dhsvm_bin, tmp_path):
    config = written(listed, tmp_path / "met", change)
    got = run(config, "records", dhsvm_bin)
    message = {23: "Invalid date specified in", 5: "Error reading input in file"}[status]
    assert got.status == status and message in got.log and not got.ended
    assert levels(config, case.workdir, "MET-004", tmp_path) == {"L0"}


def test_dhsvm_reads_other_ways_to_write_the_same(listed, base, dhsvm_bin, tmp_path):
    """Records before the run, empty lines, line ends of Windows, minutes, no last line end, and
    a time that is there twice, of which the first counts."""
    def change(rows):
        early = [["09/30/1970-18", "9", "9", "9", "9", "9", "9"],
                 ["09/30/1970-21", "9", "9", "9", "9", "9", "9"]]
        twice = [rows[3][0], "99", "99", "99", "99", "99", "99"]
        rows[5][0] += ":00:00"
        return [*early, "", *rows[:4], twice, *(" ".join(r) + "\r" for r in rows[4:])]
    got = run(written(listed, tmp_path / "met", change), "other-ways", dhsvm_bin)
    assert got.status == 0 and got.water == base.water and (got.flow == base.flow).all()


STRANGE = "0123456789+-.eExXpnaifNAIF_,;:/# \n\t\r\0"


def spoiled(text: str, rng: np.random.Generator) -> str:
    """A station file with something wrong: other characters, or lines cut, moved or joined."""
    kind = rng.integers(8)
    if kind < 4:
        chars = list(text)
        for _ in range(rng.integers(1, 4)):
            at = int(rng.integers(len(chars)))
            new = STRANGE[rng.integers(len(STRANGE))] if rng.random() < 0.7 else ""
            chars[at:at + rng.integers(2)] = new
        return "".join(chars)
    lines = text.split("\n")
    at = int(rng.integers(len(lines) - 1))
    if kind == 4:
        lines[at:at + 2] = [" ".join(lines[at:at + 2])]
    elif kind == 5:
        lines[at:at + 2] = lines[at:at + 2][::-1]
    elif kind == 6:
        del lines[at]
    else:
        return text[: rng.integers(len(text))]
    return "\n".join(lines)


@pytest.mark.parametrize("options", [
    (), ("Sensible Heat Flux", "Precipitation Separation", "Temperature lapse rate"),
    ("Precipitation Source",), ("Precipitation lapse rate",)])
def test_the_records_are_those_that_dhsvm_reads(options, dhsvm_bin, tmp_path):
    """DHSVM's own ReadMetRecord, called without the model, on a thousand station files with
    something wrong in most of them: the same exit status, after as many steps, and the same
    numbers."""
    source = dhsvm_bin.resolve().parents[1] / "src" / "DHSVM" / "sourcecode"
    compiler = shutil.which("cc") or shutil.which("gcc")
    if not (source / "ReadMetRecord.c").is_file() or compiler is None:
        _missing("DHSVM's source beside its executable (scripts/build_dhsvm.sh) or a C compiler")
    subprocess.run([compiler, "-O2", "-w", f"-I{source}", "-o", str(tmp_path / "records"),
                    str(REPO / "tests" / "dhsvm_records.c"),
                    *(str(source / f"{name}.c") for name in (
                        "ReadMetRecord", "Calendar", "Files", "ReportError", "equal", "globals",
                        "Round")), "-lm"], check=True, capture_output=True, text=True)
    values = {"Sensible Heat Flux": ("TRUE", 1), "Precipitation Source": ("RADAR", 2),
              "Precipitation Separation": ("TRUE", 4), "Precipitation lapse rate": ("VARIABLE", 8),
              "Temperature lapse rate": ("VARIABLE", 16)}
    config = DhsvmConfig.read(make_synthetic_case(tmp_path))
    for key in options:
        config = config.with_value(OPTIONS, key, values[key][0])
    f = DhsvmCase(config.write(tmp_path / "INPUT"), tmp_path).forcing
    count, width = f.steps.count, len(f.columns)

    rng = np.random.default_rng(len(options))
    files = []
    for k in range(1000):
        rows = [f"{f.steps.time(i):%m/%d/%Y-%H} " + " ".join(f"{v:.5g}" for v in rng.normal(
            0, 50, width)) for i in range(-int(rng.integers(2)), count + int(rng.integers(3)))]
        text = "\n".join(rows) + "\n"
        for _ in range(rng.integers(3)):
            text = spoiled(text, rng) or "\n"
        files.append(tmp_path / f"{k}.txt")
        files[-1].write_bytes(text.encode("latin-1"))
    (tmp_path / "list").write_text("".join(f"{path}\n" for path in files))
    subprocess.run([str(tmp_path / "records"), "1970", "10", "1", "0", str(f.steps.seconds),
                    str(count), str(sum(values[key][1] for key in options)), "3",
                    str(tmp_path / "list"), str(tmp_path / "out")], check=True)
    data, at, seen = (tmp_path / "out").read_bytes(), 0, set()
    names = {0: "air temperature", 1: "wind speed", 6: "rain", 7: "snow",
             8: "precipitation lapse rate", 9: "temperature lapse rate"}
    for path in files:
        status, steps = np.frombuffer(data, "<i4", 2, at)
        theirs = np.frombuffer(data, "<f4", 10 * steps, at + 8).reshape(-1, 10).astype(float)
        at += 8 + 40 * int(steps)
        ours = f._read(dataclasses.replace(f.stations[0], path=path))
        expected = {"": 0, "numbers": 5, "cut": 28}.get(ours.kind, 23)
        assert (status, steps) == (expected, ours.used), (path.read_text("latin-1"), ours.stop)
        for column, name in names.items():
            numbers = theirs[:, column]
            if name in f.columns and steps and np.isfinite(numbers).all():
                assert (ours.low[name], ours.high[name]) == (numbers.min(), numbers.max())
                assert ours.total[name] == pytest.approx(numbers.sum(), abs=1e-3, rel=1e-9)
        seen.add((int(status), ours.kind))
    assert at == len(data) and {status for status, _ in seen} >= {0, 5, 23}


# --------------------------------------------------------------- the numbers
@pytest.mark.parametrize(("place", "text", "status", "said"), [
    (T, "-999", 47, False), (T, "nan", 47, False), (T, "inf", 47, False),
    (WIND, "-999", 0, False), (RH, "-999", 0, True), (SW, "-999", 0, True),
    (LW, "-999", 0, True), (P, "-999", 0, True),
])
def test_a_mark_for_missing_data(place, text, status, said, listed, base, case, dhsvm_bin,
                                 tmp_path):
    """One record in every file, that of the second day at 03 h."""
    config = written(listed, tmp_path / "met", one(place, text))
    got = run(config, f"mark-{place}{text}", dhsvm_bin)
    assert got.status == status, got.log[-500:]
    assert levels(config, case.workdir, "MET-002", tmp_path) == {"L1" if status == 0 else "L0"}
    if status == 47:
        assert "Table index out of bounds" in got.log
        return
    assert got.ended and (got.warnings > base.warnings) == said


@pytest.mark.parametrize("place", [WIND, RH, LW, P])
def test_nan_is_a_number_to_dhsvm(place, listed, case, dhsvm_bin, tmp_path):
    """It goes on to the energy balance. The run ends with a water balance of NaN and exit status
    0, or it stops at a temperature that is not in the table. Which of the two is chance, because
    DHSVM then uses a variable that has no value yet."""
    config = written(listed, tmp_path / "met", one(place, "nan"))
    got = run(config, f"nan-{place}", dhsvm_bin)
    if got.status == 0:
        assert got.ended and math.isnan(sum(got.water))
    else:
        assert got.status == 47 and "Table index out of bounds" in got.log
    assert "Invalid date" not in got.log and "Error reading" not in got.log
    assert levels(config, case.workdir, "MET-002", tmp_path) == {"L1"}


@pytest.mark.parametrize(("degrees", "status"), [("299", 0), ("301", 47)])
def test_the_warmest_that_dhsvm_takes(degrees, status, listed, dhsvm_bin, tmp_path):
    """Without a lapse rate, so that each cell has the temperature of the stations."""
    config = written(listed, tmp_path / "met", one(T, degrees))
    got = run(config.with_value(CONSTANTS, "Temperature Lapse Rate", "0"), f"warm-{degrees}",
              dhsvm_bin)
    assert got.status == status and ("FloatLookup" in got.log) == (status == 47)


def test_a_lapse_rate_per_km(listed, case, dhsvm_bin, tmp_path):
    config = listed.with_value(CONSTANTS, "Temperature Lapse Rate", "-6.5")
    got = run(config, "lapse-per-km", dhsvm_bin)
    assert got.status == 47 and "Table index out of bounds" in got.log
    assert levels(config, case.workdir, "MET-003", tmp_path) == {"L0"}


def test_a_precipitation_multiplier_of_1(listed, base, case, dhsvm_bin, tmp_path):
    """DHSVM multiplies by 1 plus this number times the height above the lowest cell."""
    height = case.dem[case.mask] - case.dem[case.mask].min()
    rates = {"0": 1, "0.00015": 1.12, "1": height.mean()}
    for text, factor in rates.items():
        config = with_entries(listed, {(CONSTANTS, "Precipitation Multiplier Map"): text})
        got = run(config, f"multiplier-{text}", dhsvm_bin)
        assert got.status == 0 and got.warnings <= base.warnings
        assert got.water[0] / base.water[0] == pytest.approx(factor, rel=0.3 if text == "1" else
                                                             0.03)
        assert levels(config, case.workdir, "MET-003", tmp_path) == (
            {"L1"} if text == "1" else set())


# --------------------------------------------------------- the sun, the clock
@pytest.fixture(scope="module")
def dhsvm_sun(dhsvm_bin, tmp_path_factory):
    """DHSVM's own functions for the sun, as a program: SunMax in each step of a year."""
    source = dhsvm_bin.resolve().parents[1] / "src" / "DHSVM" / "sourcecode"
    compiler = shutil.which("cc") or shutil.which("gcc")
    if not (source / "CalcSolar.c").is_file() or compiler is None:
        _missing("DHSVM's source beside its executable (scripts/build_dhsvm.sh) or a C compiler")
    tmp = tmp_path_factory.mktemp("sun")
    subprocess.run([compiler, "-O2", "-w", f"-I{source}", "-o", str(tmp / "sun"),
                    str(REPO / "tests" / "dhsvm_sun.c"), str(source / "CalcSolar.c"),
                    str(source / "equal.c"), "-lm"], check=True, capture_output=True, text=True)

    def call(latitude, longitude, meridian, hours):
        subprocess.run([str(tmp / "sun"), *(repr(float(v)) for v in (
            latitude, longitude, meridian, hours)), str(tmp / "out")], check=True)
        return np.fromfile(tmp / "out", dtype="<f4")
    return call


def test_the_sun_is_that_of_dhsvm(dhsvm_sun):
    rng = np.random.default_rng(3)
    steps = 0
    for _ in range(300):
        latitude, longitude = float(rng.uniform(-75, 75)), float(rng.uniform(-180, 180))
        meridian = float(rng.choice([0, 15 * round(longitude / 15), -longitude,
                                     rng.uniform(-180, 180)]))
        hours = float(rng.choice([0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 24]))
        theirs = dhsvm_sun(latitude, longitude, meridian, hours)
        start = np.datetime64("2000-01-01T00:00:00") + np.arange(len(theirs)) * np.timedelta64(
            round(hours * 3600), "s")  # a leap year: 366 days
        ours = sun(start, hours, latitude, longitude, meridian).dhsvm
        assert ((ours > 0) == (theirs > 0)).all()
        assert np.abs(ours - theirs).max() < 0.002
        steps += len(ours)
    assert steps > 1_000_000


def test_dhsvm_drops_the_light_of_dark_steps(listed, case, dhsvm_bin, tmp_path):
    """Shortwave of 500 W/m2 in every record, day and night."""
    for meridian in ("-120.0", "0"):
        config = written(listed, tmp_path / "met", every(SW, "500"))
        config = config.with_value(AREA, "Time Zone Meridian", meridian)
        got = run(config, f"constant-light-{meridian}", dhsvm_bin)
        path = config.with_value(TIME, "Model End", END).write(tmp_path / "INPUT")
        up = DhsvmCase(path, case.workdir).forcing.sun.dhsvm > 0
        assert (got.light[:len(up)] == up).all() and 15 < up.sum() < 25


@pytest.mark.parametrize("key", ["Center Latitude", "Center Longitude", "Time Zone Meridian"])
def test_dhsvm_needs_a_place_for_its_sun(key, listed, case, dhsvm_bin, tmp_path):
    config = listed.with_value(AREA, key, "120 W")
    got = run(config, "no-place", dhsvm_bin)
    assert got.status == 51 and f"Key not found or invalid entry: {key.upper()}" in got.log
    assert levels(config, case.workdir, "CFG-001", tmp_path) == {"L0"}
    config = listed.with_value(AREA, key, "nan")
    got = run(config, "place-nan", dhsvm_bin)
    assert got.status == 0 and got.ended and not got.light.any()
    assert levels(config, case.workdir, "CFG-001", tmp_path) == {"L1"}


def test_dhsvm_has_no_sun_on_a_day_without_sunset(listed, case, dhsvm_bin, tmp_path):
    config = listed.with_value(AREA, "Center Latitude", "-88")
    got = run(config, "polar", dhsvm_bin)
    assert got.status == 0 and got.ended and not got.light.any()
    path = config.with_value(TIME, "Model End", END).write(tmp_path / "INPUT")
    f = DhsvmCase(path, case.workdir).forcing
    assert f.sun.endless.all() and (f.sun.top > 0).all() and not (f.sun.dhsvm > 0).any()


def test_a_time_step_of_a_day_can_lose_all_light(listed, case, dhsvm_bin, tmp_path):
    """With -125 the day ends a few minutes after midnight by DHSVM's sun."""
    def daily(rows):
        out = []
        for k in range(0, len(rows) - 7, 8):
            part = np.array([[float(v) for v in row[1:]] for row in rows[k:k + 8]])
            numbers = [*part[:, :5].mean(axis=0), part[:, 5].sum()]
            out.append([rows[k][0], *(f"{v:.6g}" for v in numbers)])
        return out
    config = written(listed, tmp_path / "met", daily, days=8).with_value(TIME, "Time Step", "24")
    evaporated = {}
    for meridian in ("-120.0", "-125.0"):
        changed = config.with_value(AREA, "Time Zone Meridian", meridian)
        got = run(changed, f"daily-{meridian}", dhsvm_bin, end="10/07/1970-00")
        assert got.status == 0 and got.light.all() == (meridian == "-120.0")
        assert got.light.any() == (meridian == "-120.0")
        evaporated[meridian] = got.water[1]
        path = changed.with_value(TIME, "Model End", "10/07/1970-00").write(tmp_path / "INPUT")
        res = dhsvm.check(path, case.workdir, rules=["CFG-001"]).results[0]
        assert res.metrics["dark_share"] == (0 if meridian == "-120.0" else 1)
    assert evaporated["-125.0"] < 0.1 * evaporated["-120.0"]


# --------------------------------------------------------------- the period
@pytest.mark.parametrize(("entries", "status", "message", "level"), [
    ({"Time Step": "5"}, 7, "Hourly timestep does not divide 24", "L0"),
    ({"Time Step": "48"}, 7, "Hourly timestep does not divide 24", "L0"),
    ({"Model Start": "10/01/1970-01"}, 9, "Invalid starting time and timestep", "L0"),
    ({"Time Step": "3:00"}, 51, "Key not found or invalid entry: TIME STEP", "L0"),
    ({"Model Start": "1970-10-01-00"}, 51, "Key not found or invalid entry: MODEL START", "L0"),
    ({"Time Step": "0"}, -signal.SIGFPE, "", "L1"),
])
def test_dhsvm_stops_on_the_time_section(entries, status, message, level, listed, case, dhsvm_bin,
                                         tmp_path):
    if status == -signal.SIGFPE and platform.machine() not in ("x86_64", "AMD64"):
        pytest.skip("not every processor stops at a division by 0")
    config = listed
    for key, value in entries.items():
        config = config.with_value(TIME, key, value)
    got = run(config, "time-" + "-".join(entries.values()), dhsvm_bin)
    assert got.status == status and message in got.log and not got.ended
    assert levels(config, case.workdir, "CFG-002", tmp_path) == {level}


def test_a_time_step_below_0_turns_the_clock_back(listed, case, dhsvm_bin, tmp_path):
    """DHSVM stops at the start with shading, and otherwise at one of the first steps."""
    config = listed.with_value(TIME, "Time Step", "-24")
    got = run(config, "time-back", dhsvm_bin)
    assert got.status in (1, 23, 47) and not got.ended
    assert "10/01/1970-00:00:00" in got.log and "10/02/1970" not in got.log
    assert levels(config, case.workdir, "CFG-002", tmp_path) == {"L0"}
