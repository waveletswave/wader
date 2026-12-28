"""Experiments with DHSVM itself on what the state files hold.

They are the evidence (status ``verified-experiment``) of DHSVM-STA-003 and -004. DHSVM computes
the synthetic case of ``conftest`` in a few hundredths of a second, and PNNL's Lawler case, a whole
winter in one basin cell, in a few tenths. Chiwawa shows what the state does that PNNL ships.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    CELL,
    FIELD_CAPACITY,
    NCOLS,
    NROWS,
    STATIONS,
    Entries,
    Got,
    changed,
    forcing_records,
    synthetic_mask,
    write_records,
    write_state,
)
from test_dhsvm_runs import STATE_DIR, STATE_MUTATIONS, linked_states, run_any, variant
from test_lawler import SETUPS, prepare
from test_lawler import Got as Winter
from test_lawler import run as run_lawler

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.maps import state_files
from wader.models.dhsvm.mutate import mutate_case
from wader.models.dhsvm.states import SNOW_SETS, soil_table

pytestmark = pytest.mark.dhsvm
SOIL_SETS = ("root 1", "root 2", "root 3", "below", "surface temperature", "temperature 1",
             "temperature 2", "temperature 3", "heat", "ground")
WATER = SOIL_SETS[:4]
CANOPY_SETS = ("rain", "snow", "storage")  # of Lawler, with one canopy layer
TWO_LAYERS = ("rain 1", "rain 2", "snow 1", "snow 2", "storage")
SHAPE = NROWS, NCOLS
BASIN = synthetic_mask() != 0
THICK, PORES = (0.10, 0.25, 0.40, 0.75), (0.45, 0.43, 0.40, 0.40)  # of the synthetic soil
SAND_THICK = 0.15, 0.30, 1.05  # and of another one, with two layers
ONE_STEP: Entries = {("TIME", "Model End"): "10/01/1970-00"}
SAND: Entries = {("SOILS", "Number of Soil Types"): "2"} | {("SOILS", f"{key} 2"): value for
                                                          key, value in {
    "Soil Description": "Sand", "Lateral Conductivity": "1e-4", "Exponential Decrease": "1.0",
    "Depth Threshold": "1.0", "Maximum Infiltration": "3e-5", "Surface Albedo": "0.1",
    "Number of Soil Layers": "2", "Porosity": "0.46 0.44", "Pore Size Distribution": "0.5 0.5",
    "Bubbling Pressure": "0.1 0.1", "Field Capacity": "0.10 0.10", "Wilting Point": "0.04 0.04",
    "Bulk Density": "1450 1500", "Vertical Conductivity": "5e-5 5e-5",
    "Thermal Conductivity": "7 7", "Thermal Capacity": "1.4e6 1.4e6"}.items()} | {
    ("VEGETATION", "Number of Root Zones 2"): "2",
    ("VEGETATION", "Root Zone Depths 2"): "0.15 0.30",
    ("VEGETATION", "Understory Root Fraction 2"): "0.5 0.5"}
EXCESS = "WARNING:excess water in soil profile is "


def excess(log: str) -> float:
    """m3 of water that DHSVM says it drops at the start."""
    return sum(float(line.split(EXCESS)[1].split()[0]) for line in log.splitlines()
               if EXCESS in line)


# ------------------------------------------------------------------ the synthetic case
def soil(**given) -> Callable[[Path], None]:
    """The soil state at field capacity, but for some data sets."""
    sets = {name: FIELD_CAPACITY if name in WATER else 0.0 for name in SOIL_SETS}
    sets |= {name.replace("_", " "): value for name, value in given.items()}
    assert len(sets) == len(SOIL_SETS)
    return lambda work: write_state(work, "Soil", list(sets.values()))


def at(*cell: int, value: float, elsewhere: float = 0.0) -> np.ndarray:
    out = np.full(SHAPE, elsewhere, "<f4")
    out[cell] = value
    return out


def test_a_soil_state_in_percent(quick):
    """All that does not fit into the pores is dropped, so 21 percent, a water content of 1 and one
    of 0.5 in every layer are the same to DHSVM. It says so in one line of its log."""
    logs, outputs = {}, set()
    for water in (0.5, 1, 21, 1000):
        got = quick(prepare=soil(**dict.fromkeys(WATER, water)))
        [f] = got.found("STA-003")
        assert got.ended and f.severity == Severity.ERROR and len(got.errors) == 1
        assert ("is this percent, or mm of water?" in f.message) == (water > 1)
        logs[water] = got.log
        outputs.add(tuple(got.files.items()))
    assert len(outputs) == 1 and all(log.count(EXCESS) == 1 for log in logs.values())
    assert excess(logs[21]) > 10 * excess(logs[1]) > 0
    assert EXCESS not in quick().log


def test_what_dhsvm_uses_of_the_soil_state(quick):
    """Not the temperatures of the layers and the heat storage, and that of the surface with
    Sensible Heat Flux = TRUE only. The weather has the temperatures of the layers as well then."""
    def start(flux: str, **given) -> Got:
        def write(work: Path) -> None:
            soil(**given)(work)
            if flux == "TRUE":
                rows = [[*row[:6], "8", "8", "8", row[6]] for row in forcing_records()]
                for name in STATIONS:
                    write_records(work / "input" / f"{name.lower()}.txt", rows)
        got = quick(changed({("OPTIONS", "Sensible Heat Flux"): flux}), write)
        assert got.ended
        return got

    for flux in ("FALSE", "TRUE"):
        base = start(flux)
        assert not base.errors
        for value in (math.nan, -9999.0, 1e4):
            for name in ("temperature_1", "temperature_2", "temperature_3", "heat"):
                got = start(flux, **{name: value})
                assert got.files == base.files and not got.found("STA-003"), (flux, name, value)
        got = start(flux, surface_temperature=at(5, 5, value=math.nan))
        if flux == "FALSE":
            assert got.files == base.files and not got.found("STA-003")
        else:
            assert math.isnan(got.balance("Mass Error (mm)"))
            [f] = got.found("STA-003")
            assert "temperature of the soil surface" in f.message


def some_weather(warmer: float, rain: float) -> Callable[[Path], None]:
    def write(work: Path) -> None:
        rows = forcing_records(1)
        for row in rows:
            row[1], row[6] = f"{float(row[1]) + warmer:.3f}", f"{rain:.5f}"
        for name in STATIONS:
            write_records(work / "input" / f"{name.lower()}.txt", rows)
        # channels that take no soil away: the module states.py leaves that out
        path = work / "input" / "stream.map.dat"
        path.write_text(path.read_text().replace("  2.000 ", "  0.0001 "))
    return write


def some_states(rng: np.random.Generator) -> dict[str, list[np.ndarray]]:
    """Soil, snow and canopy, each as it may be, or with a few numbers that cannot be."""
    def between(low: float, high: float) -> np.ndarray:
        return rng.uniform(low, high, SHAPE).astype("<f4")

    def damage(sets: list[np.ndarray], values: list[float], share: float) -> None:
        if rng.random() < share:
            for k in rng.choice(len(sets), rng.integers(1, 4), replace=False):
                n = rng.choice([1, 3, 20])
                sets[k][rng.integers(0, NROWS, n), rng.integers(0, NCOLS, n)] = rng.choice(
                    values, n)

    soil = [*(between(0.11, p) for p in PORES[:3]), between(0.21, PORES[3] - 0.001),
            *(between(-5, 15) for _ in range(5)), np.zeros(SHAPE, "<f4")]
    kind = rng.integers(0, 5)
    if kind == 1:
        soil[:4] = [between(0, 0.6) for _ in WATER]
    elif kind == 2:
        soil[:4] = [v * np.float32(rng.choice([0.01, 0.1, 10, 100, 1000])) for v in soil[:4]]
    elif kind == 3:
        soil[:4] = [np.full(SHAPE, rng.choice([-9999, 0, 0.1, 0.2, 0.21, 0.3, 0.4, 0.43, 0.45]),
                            "<f4") for _ in WATER]
    elif kind == 4:
        damage(soil, [math.nan, -9999, -0.01, 0, 0.05, 0.5, 1, 30], 1)
    if rng.random() < 0.3:
        soil[9] = between(0, rng.choice([0.001, 0.02, 0.1]))

    deep = between(0, 0.3) * (between(0, 1) < 0.8)
    deep[deep < 0.002] = 0
    snow = [(deep > 0).astype("<f4"), np.full(SHAPE, 4, "<f4"), deep, deep * between(0, 0.01),
            between(-10, 0) * (deep > 0.13), deep * between(0, 0.008), between(-12, 0) * (deep > 0),
            np.zeros(SHAPE, "<f4")]
    damage(snow, [math.nan, -9999, -0.01, 0.2, 0.5, 1, -90, 5, 273, 400, -400], 0.6)
    canopy = [between(0, 4e-4), between(0, 2e-4), between(0, 4e-3), between(0, 1e-4),
              np.zeros(SHAPE, "<f4")]
    damage(canopy, [math.nan, -9999, -0.01, 0.008, 0.02, 0.09, 0.2, 5], 0.6)
    states = {"Soil": soil}
    if rng.random() < 0.5:
        states["Snow"] = snow
    if rng.random() < 0.5:
        states["Interception"] = canopy
    return states


def held(states: dict[str, list[np.ndarray]], sand: np.ndarray) -> float:
    """mm of water in the files, as a mean over the basin. Less than none in the canopy is how
    DHSVM marks a layer that a class does not have."""
    loam, other = (sum(v.astype("f8") * t for v, t in zip(states["Soil"], thick, strict=False))
                   for thick in (THICK, SAND_THICK))
    water = np.where(sand, other, loam) + states["Soil"][9]
    if "Snow" in states:
        water = water + states["Snow"][2]
    if "Interception" in states:
        rain_1, rain_2, snow_1, snow_2 = (np.maximum(v, 0) for v in states["Interception"][:4])
        water = water + rain_1 + snow_1 + np.where(sand, 0, rain_2 + snow_2)
    return 1000 * float(water[BASIN].mean())


@pytest.mark.parametrize("soils", [1, 2])
def test_the_water_that_dhsvm_starts_with(quick, soils):
    """Two hundred states in the first time step, the second time with sand and grass in the east,
    which has a layer less. The rules know what DHSVM starts with and what it drops. If they find
    nothing, that is what the files hold, to 1 mm, and the balance closes; whenever DHSVM stops or
    ends with a balance of NaN, they have found an error."""
    rng = np.random.default_rng(3)
    seen = Counter()
    sand = np.zeros(SHAPE, bool)
    sand[:, 6:] = soils == 2
    for _ in range(200):
        states = some_states(rng)
        weather = some_weather(rng.choice([0, -14]), rng.choice([0, 0.002]))

        def write(work: Path, states=states, weather=weather) -> None:
            weather(work)
            for kind in ("soil", "veg"):
                (sand + 1).astype("u1").tofile(work / "input" / f"{kind}.bin")
            for kind, sets in states.items():
                write_state(work, kind, sets)

        got = quick(changed(ONE_STEP | (SAND if soils == 2 else {})), write)
        of_soil, of_snow = (r.metrics for r in got.report.results if r.rule.id in (
            "DHSVM-STA-003", "DHSVM-STA-004"))
        found = [*got.found("STA-003"), *got.found("STA-004")]
        balance = got.files.get("Mass.Final.Balance", b"nan")
        if got.status != 0 or b"nan" in balance:
            assert got.status in (0, 34, 47) and any(f.severity == Severity.ERROR for f in found)
            seen["breaks"] += 1
        if got.status == 0 and not math.isnan(got.balance("Initial Storage")):
            taken = (of_soil["soil_water_mm"] + of_soil["ground_water_mm"]
                     + of_snow["snow_water_mm"] + of_snow["canopy_water_mm"])
            assert got.balance("Initial Storage") == pytest.approx(taken, abs=0.02, rel=5e-6)
            area = BASIN.sum() * CELL ** 2
            assert 1000 * excess(got.log) / area == pytest.approx(of_soil["dropped_mm"], abs=0.02,
                                                                  rel=1e-5)
            seen["starts"] += 1
        if not found:
            assert got.ended and abs(got.balance("Mass Error (mm)")) < 0.01
            assert got.balance("Initial Storage") == pytest.approx(held(states, sand), abs=1.02)
            seen["nothing found"] += 1
    assert min(seen.values()) > 20 and len(seen) == 3, seen


# --------------------------------------------------------------------- Lawler's winter
def cell_of(data: bytes) -> np.ndarray:
    """The data sets of a state file of Lawler, in its one basin cell."""
    return np.frombuffer(data, "<f4").reshape(-1, 9)[:, 4].copy()


def with_cell(numbers: np.ndarray) -> bytes:
    return np.repeat(numbers.astype("<f4"), 9).tobytes()


@pytest.fixture(scope="module")
def winter(lawler, dhsvm_bin) -> Callable[..., tuple[Winter, dict]]:
    """Start a Lawler setup from the state that DHSVM itself has written of some day, or from the
    one that it ships, with other numbers in it: what DHSVM does, and the severity and level of
    what the rules find."""
    @functools.cache
    def written(name: str, day: datetime) -> dict[str, bytes]:
        case = prepare(lawler, name, "winter")
        cfg = case.config.with_entry("OUTPUT", "Number of Model States", "1")
        cfg.with_entry("OUTPUT", "State Date 1", f"{day:%m/%d/%Y-%H}").write(case.input_path)
        got = run_lawler(DhsvmCase(case.input_path, case.workdir), dhsvm_bin)
        assert got.ended
        return {n: data for n, data in got.files.items() if ".State." in n}

    def start(name: str, day: datetime | None = None, **new) -> tuple[Winter, dict]:
        case = prepare(lawler, name, "started")
        if day:
            for path in (case.workdir / "state").iterdir():
                path.unlink()
            for file, data in written(name, day).items():
                (case.workdir / "state" / file).write_bytes(data)
            case.config.with_value("TIME", "Model Start", f"{day:%m/%d/%Y-%H}").write(
                case.input_path)
            case = DhsvmCase(case.input_path, case.workdir)
        for spec, names in zip(state_files(case), (CANOPY_SETS, SNOW_SETS, SOIL_SETS), strict=True):
            numbers = cell_of(spec.path.read_bytes())
            for key in new.keys() & {n.replace(" ", "_") for n in names}:
                k = names.index(key.replace("_", " "))
                numbers[k] = new[key](numbers[k]) if callable(new[key]) else new[key]
            spec.path.write_bytes(with_cell(numbers))
        report = dhsvm.check(case.input_path, case.workdir, rules=["STA-003", "STA-004"])
        found = {r.rule.id[-3:]: [(f.severity.name, f.level) for f in r.findings
                                  if f.severity > Severity.INFO] for r in report.results}
        return run_lawler(case, dhsvm_bin), found

    return start


def balance(got: Winter, key: str) -> float:
    for line in got.files["Mass.Final.Balance"].decode().splitlines():
        if line.strip().startswith(key):
            return float(line.split()[-1])
    raise AssertionError(key)


ERROR_L1, WARNING_L1 = ("ERROR", "L1"), ("WARNING", "L1")
MIDWINTER = datetime(2008, 2, 14)


@pytest.mark.case_data
@pytest.mark.parametrize(("name", "flow"), [("gap", 180), ("forest", 163), ("opening", 240)])
def test_a_soil_state_without_a_number(winter, name, flow):
    """nan in the one cell of the basin: DHSVM ends as after a run that went well."""
    base, found = winter(name)
    assert base.ended and found == {"003": [], "004": []}
    assert balance(base, "ChannelInt") == pytest.approx(flow, abs=0.5)
    for water in ("root_1", "below", "ground"):
        got, found = winter(name, **{water: math.nan})
        assert got.ended and found == {"003": [ERROR_L1], "004": []}
        assert math.isnan(balance(got, "Mass Error"))
        if water == "ground":
            assert math.isnan(balance(got, "ChannelInt"))
        else:
            assert balance(got, "ChannelInt") < 0.12


@pytest.mark.case_data
def test_less_than_no_water_on_the_ground(winter):
    """-0.1 m, over a root zone of 0.1 m that has 0.225 m3 of water in each m3 of soil."""
    broken = []
    for name in SETUPS:
        got, found = winter(name, ground=-0.1)
        assert got.ended and found["003"] == [ERROR_L1]
        assert got.column("SoilMoist1")[0] == pytest.approx(-0.775, abs=0.002)
        if math.isnan(balance(got, "Mass Error")):
            broken.append(name)
    assert broken == ["gap", "opening"]


@pytest.mark.case_data
@pytest.mark.parametrize("name", SETUPS)
def test_states_that_dhsvm_writes_pass(lawler, dhsvm_bin, name):
    """One for every five days of the winter, at different hours: the rules find nothing in them,
    not even a little that DHSVM would drop, and next to nothing that it would add."""
    case = prepare(lawler, name, "own-states")
    days = [datetime(2007, 10, 3) + timedelta(days=5 * k, hours=7 * k % 24) for k in range(44)]
    cfg = case.config.with_entry("OUTPUT", "Number of Model States", str(len(days)))
    for i, day in enumerate(days, 1):
        cfg = cfg.with_entry("OUTPUT", f"State Date {i}", f"{day:%m/%d/%Y-%H}")
    cfg.write(case.input_path)
    assert run_lawler(DhsvmCase(case.input_path, case.workdir), dhsvm_bin).ended
    cfg = cfg.with_value("OUTPUT", "Initial State Directory", "output/")
    snowy = 0
    for day in days:
        path = cfg.with_value("TIME", "Model Start", f"{day:%m/%d/%Y-%H}").write(
            case.workdir / "INPUT.again")
        results = {r.rule.id[-3:]: r for r in dhsvm.check(path, case.workdir,
                                                          rules=["DHSVM-STA"]).results}
        assert {r.outcome for r in results.values()} == {Outcome.PASS}, day
        assert not results["003"].findings and not results["004"].findings
        soil, snow = results["003"].metrics, results["004"].metrics
        assert soil["dropped_mm"] == soil["lacking_below_the_roots_mm"] == 0
        assert soil["added_to_the_roots_mm"] < 0.01 and soil["ground_water_mm"] < 0.01
        assert snow["liquid_water_mm"] <= 0.0101 * snow["snow_water_mm"]  # Snow Water Capacity
        assert snow["canopy_water_mm"] < 9
        snowy += snow["cells_with_snow"]
        assert snow["coldest_c"] is None or -35 < snow["coldest_c"] <= 0
    assert 20 < snowy < 44


@pytest.mark.case_data
def test_numbers_that_snow_cannot_have(winter):
    """The winter begins on 02/14/2008, with the state that DHSVM writes of that day: 101 mm of snow
    in the opening, all in the surface layer, and 147 mm in the forest, in two layers."""
    base = {name: winter(name, MIDWINTER)[0] for name in ("opening", "forest")}
    first = {name: got.snow[0] for name, got in base.items()}
    assert first == pytest.approx({"opening": 101.05, "forest": 146.74}, abs=0.05)
    [melted] = np.flatnonzero(base["forest"].snow == 0)[:1]
    assert 58 < melted / 48 < 59  # days

    for name in base:
        for key in ("Swq", "PackWater", "TPack", "SurfWater", "TSurf"):
            got, found = winter(name, MIDWINTER, **{key: math.nan})
            assert found == {"003": [], "004": [ERROR_L1]}
            assert got.status == 47 or got.ended and math.isnan(balance(got, "Mass Error"))
        got, found = winter(name, MIDWINTER, TSurf=-9999)
        assert got.status == 47 and found["004"] == [("ERROR", "L0")]
        # more liquid water than there is snow, and half as much
        got, found = winter(name, MIDWINTER, SurfWater=2 * first[name] / 1000)
        assert got.ended and got.snow[0] == 0 and found["004"] == [ERROR_L1]
        got, found = winter(name, MIDWINTER, SurfWater=first[name] / 2000)
        assert got.ended and got.snow[0] / first[name] == pytest.approx(0.52, abs=0.03)
        assert found["004"] == [WARNING_L1]
        # below 0
        got, found = winter(name, MIDWINTER, SurfWater=-9999)
        assert got.ended and got.snow[0] > 9e6 and found["004"] == [ERROR_L1]
        got, found = winter(name, MIDWINTER, Swq=-9999)
        assert got.ended and got.snow[0] < -9e6 and found["004"] == [ERROR_L1]
        got, found = winter(name, MIDWINTER, Swq=lambda metres: 1000 * metres)
        assert got.ended and got.snow[0] > 1e5 and found["004"] == [("WARNING", "L2")]

    def kelvin(celsius: float) -> float:
        return celsius + 273.15

    # the opening has no lower layer, so the temperature of that one does not count
    for key, name, left in (("TSurf", "opening", 0), ("TSurf", "forest", 88.7),
                            ("TPack", "opening", 101.05), ("TPack", "forest", 109.3)):
        got, found = winter(name, MIDWINTER, **{key: kelvin})
        assert got.ended and got.snow[0] == pytest.approx(left, abs=0.1)
        assert found["004"] == ([] if left > 101 and name == "opening" else [ERROR_L1])
    got, found = winter("forest", MIDWINTER, TPack=-9999)
    assert got.ended and got.snow.min() > 140 and found["004"] == [ERROR_L1]


@pytest.mark.case_data
def test_more_on_the_trees_than_they_hold(winter):
    base, _ = winter("forest", MIDWINTER)
    channel, first = balance(base, "ChannelInt"), base.snow[0]
    got, found = winter("forest", MIDWINTER, rain=0.5)
    assert got.ended and found["004"] == [ERROR_L1]
    assert balance(got, "ChannelInt") - channel == pytest.approx(490, abs=1)
    got, found = winter("forest", MIDWINTER, snow=0.5)
    assert got.ended and found["004"] == [ERROR_L1]
    assert got.snow[0] - first == pytest.approx(470, abs=1)
    for key in ("rain", "snow"):
        got, found = winter("forest", MIDWINTER, **{key: math.nan})
        assert found["004"] == [ERROR_L1]
        assert got.status == 47 or math.isnan(balance(got, "Mass Error"))
    # there is no snow on the trees that day, so the storage of melted snow does not count
    for key, value in (("storage", 0.5), ("storage", math.nan), ("rain", -9999), ("snow", -9999)):
        got, found = winter("forest", MIDWINTER, **{key: value})
        assert got.files == base.files and found["004"] == []


@pytest.mark.case_data
def test_what_dhsvm_uses_of_the_snow_state(winter):
    """The flag and the time since the last snowfall change the brightness of the snow for some
    days, and the cold content nothing."""
    for name in ("opening", "forest"):
        base, _ = winter(name, MIDWINTER)
        for value in (math.nan, -9999, -1e6):
            got, found = winter(name, MIDWINTER, ColdContent=value)
            assert got.files == base.files and found["004"] == []
        for change in ({"HasSnow": 0}, {"LastSnow": 0}, {"LastSnow": 365}):
            got, found = winter(name, MIDWINTER, **change)
            assert got.ended and found["004"] == []
            assert abs(got.snow.max() - base.snow.max()) < 1.5  # mm
            gone, usual = (int(np.flatnonzero(run.snow == 0)[0]) for run in (got, base))
            assert abs(gone - usual) <= 16  # half hours


# --------------------------------------------------------------------------- Chiwawa
@pytest.fixture(scope="module")
def chiwawa_case(chiwawa_input, chiwawa_workdir) -> DhsvmCase:
    return DhsvmCase(chiwawa_input, chiwawa_workdir)


@pytest.fixture(scope="module")
def two_days(chiwawa_input, dhsvm_bin) -> dict:
    got = run_any(chiwawa_input, "pytest-states", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    return got


def with_soil(case: DhsvmCase, folder: Path, sets: np.ndarray) -> Path:
    """The INPUT of Chiwawa with another soil state."""
    [spec] = [s for s in state_files(case) if s.label == "soil state"]
    states = linked_states(case, folder / "state", skip=("soil state",))
    sets.astype("<f4").tofile(states / spec.path.name)
    return variant(case, folder / "v", values={STATE_DIR: f"{states}/"})


@pytest.mark.case_data
def test_less_than_no_water_below_the_roots_counts_as_none(chiwawa_case, two_days, dhsvm_bin,
                                                           short_tmp):
    """PNNL's state has negative water contents below the roots in 3,130 cells. DHSVM takes 0 for
    them, and not the field capacity, which its source means to give (InitModelState.c:328-332)."""
    case, table = chiwawa_case, soil_table(chiwawa_case)
    [spec] = [s for s in state_files(case) if s.label == "soil state"]
    held = np.fromfile(spec.path, "<f4").reshape(spec.layers, *case.mask.shape)
    negative = held[3] < 0
    assert (negative & case.mask).sum() == 3130
    assert held[3][case.mask].min() == pytest.approx(-548.4, abs=0.1)
    capacity = np.zeros(case.mask.shape, "<f4")
    capacity[case.mask] = table.lowest(table.field_capacity)
    outputs = {}
    for name, instead in (("none", 0), ("capacity", capacity)):
        sets = held.copy()
        sets[3] = np.where(negative, instead, held[3])
        got = run_any(with_soil(case, short_tmp / name, sets), f"pytest-below-{name}", dhsvm_bin)
        assert got["exit_code"] == 0
        outputs[name] = got["outputs"]
    assert outputs["none"] == two_days["outputs"] != outputs["capacity"]


@pytest.mark.case_data
@pytest.mark.parametrize("mutation", sorted(STATE_MUTATIONS))
def test_dhsvm_and_the_mutants_of_the_states(mutation, chiwawa_case, two_days, dhsvm_bin,
                                             short_tmp):
    """What the descriptions of the mutations say (src/wader/models/dhsvm/mutate_state.py)."""
    def number(got: dict, key: str) -> float:
        [line] = [line for line in got["outputs"]["Mass.Final.Balance"].decode().splitlines()
                  if line.strip().startswith(key)]
        return float(line.split()[-1])

    def swq(got: dict) -> float:
        """mm of water in the snow after the first time step, as a mean over the basin."""
        head, first, *_ = got["outputs"]["Aggregated.Values"].decode().splitlines()
        return 1000 * float(first.split()[head.split().index("Swq")])

    mutated, _ = mutate_case(chiwawa_case, mutation, short_tmp / "m")
    got = run_any(mutated, f"pytest-{mutation}", dhsvm_bin)
    if mutation == "nan-in-snow-state":
        assert got["exit_code"] == 47 and "Table index out of bounds" in got["log"]
        return
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    less = mutation == "nodata-in-soil-state"  # nothing in the soil is too much then
    assert (EXCESS in two_days["log"], EXCESS in got["log"]) == (True, not less)
    assert got["warning_lines"] == two_days["warning_lines"] - less
    more = {key: number(got, key) - number(two_days, key) for key in (
        "Initial Storage", "ChannelInt")}
    if mutation == "nan-in-soil-state":
        assert math.isnan(number(got, "Mass Error")) and math.isnan(more["Initial Storage"])
        assert got["outputs"]["Streamflow.Only"] == two_days["outputs"]["Streamflow.Only"]
        return
    assert abs(number(got, "Mass Error")) < 0.05
    if mutation == "nodata-in-soil-state":
        assert more["Initial Storage"] == pytest.approx(-231.2, abs=0.1)
    elif mutation == "soil-state-in-percent":
        assert more["Initial Storage"] == pytest.approx(688.0, abs=0.1)
        assert excess(got["log"]) > 1000 * excess(two_days["log"]) > 0
    elif mutation == "snow-state-in-kelvin":
        assert (swq(two_days), swq(got)) == pytest.approx((76.6, -51.8), abs=0.1)
        assert more["ChannelInt"] == pytest.approx(107.5, abs=0.2)
    else:
        assert mutation == "canopy-state-in-mm"
        assert more["Initial Storage"] == pytest.approx(239.8, abs=0.1)
