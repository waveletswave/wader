"""Shared fixtures: a small synthetic DHSVM case, the fetched Chiwawa and Lawler cases, DHSVM; and
the setups of EF5, with EF5 itself (``ef5_setups.py`` has what they are made of).

Tests that need fetched data or a DHSVM executable skip when these are missing,
unless WADER_REQUIRE_CASES=1 (set in CI), in which case they fail. Those that need
EF5 build it then.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from ef5_setups import build_reader, make_camp_branch, small_case

from wader.cache import chiwawa_dir, dhsvm_executable, ef5_executable, lawler_dir
from wader.core import Severity
from wader.models import dhsvm
from wader.models.dhsvm.config import DhsvmConfig

REPO = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------- synthetic case
# A 16 x 12 grid of 30 m cells; the valley runs down column 6 to the south edge.
NROWS, NCOLS, CELL = 16, 12, 30.0
SEGMENTS = {  # id: (row, col) cells, upstream end first
    1: [(0, 6), (1, 6), (2, 6), (3, 6)],
    2: [(0, 2), (1, 3), (2, 4), (3, 5)],
    3: [(4, 6), (5, 6), (6, 6), (7, 6), (8, 6)],
    4: [(5, 10), (6, 9), (7, 8), (8, 7)],
    5: [(r, 6) for r in range(9, 16)],  # outlet; contains the lowest cell (15, 6)
    6: [(11, 8), (12, 7)],
}
DOWN = {1: 3, 2: 3, 3: 5, 4: 5, 5: None, 6: 5}
ORDER = {1: 1, 2: 1, 3: 2, 4: 1, 5: 3, 6: 1}
LENGTH = {1: 120.0, 2: 170.0, 3: 150.0, 4: 170.0, 5: 210.0, 6: 72.4}

_INPUT = """\
# Synthetic DHSVM setup for wader tests; DHSVM runs it (tests/test_dhsvm_input.py)
[OPTIONS]                     # Model options
Format               = BIN    # BIN, BYTESWAP or NETCDF
Extent               = BASIN
Gradient             = TOPOGRAPHY
Flow Routing         = NETWORK
Routing Neighbors    = 4
Sensible Heat Flux   = FALSE
Infiltration         = STATIC
Gridded Met data     = FALSE
Shading              = FALSE
Canopy Gapping       = FALSE
Canopy radiation attenuation mode = FIXED
Variable Light Transmittance = FALSE
Snow Sliding         = FALSE
Stream Temperature   = FALSE
Riparian Shading     = FALSE
MM5                  = FALSE
QPF                  = FALSE
PRISM                = FALSE
Snotel               = FALSE
Rhoverride           = FALSE
Interpolation        = INVDIST
Outside              = FALSE
Precipitation Source = STATION
Precipitation Separation = FALSE
Wind Source          = STATION
Temperature lapse rate = CONSTANT
Precipitation lapse rate = CONSTANT
[AREA]
Coordinate System    = UTM
Center Latitude      = 45.155
Center Longitude     = -122.998
Time Zone Meridian   = -120.0
Extreme North        = 5000480.0
Extreme West         = 500000.0
Number of Rows       = 16
Number of Columns    = 12
Grid spacing         = 30
[TIME]
Time Step            = 3
Model Start          = 10/01/1970-00
Model End            = 10/08/1970-00
[CONSTANTS]
Ground Roughness     = 0.02
Snow Roughness       = 0.01
Snow Water Capacity  = 0.03
Reference Height     = 40.0
Rain LAI Multiplier  = 0.0001
Snow LAI Multiplier  = 0.0005
Min Intercepted Snow = 0.005
Outside Basin Value  = 0
Rain Threshold       = -0.5
Snow Threshold       = 0.5
Fresh Snow Albedo    = 0.9
Albedo Accumulation Lambda = 0.95
Albedo Melting Lambda = 0.7
Albedo Accumulation Min = 0.7
Albedo Melting Min   = 0.5
Temperature Lapse Rate = -0.0065
Precipitation Lapse Rate = 0.001
[TERRAIN]
DEM File             = input/dem.bin
Basin Mask File      = input/mask.bin
[ROUTING]
Stream Map File      = input/stream.map.dat
Stream Network File  = input/stream.network.dat
Stream Class File    = input/stream.class.dat
[SOILS]
Soil Map File        = input/soil.bin
Soil Depth File      = input/soild.bin
Number of Soil Types = 1
Soil Description 1   = Sandy Loam
Lateral Conductivity 1 = 5e-5
Exponential Decrease 1 = 1.0
Depth Threshold 1    = 1.0
Maximum Infiltration 1 = 1e-5
Surface Albedo 1     = 0.1
Number of Soil Layers 1 = 3
Porosity 1           = 0.45 0.43 0.40
Pore Size Distribution 1 = 0.38 0.38 0.38
Bubbling Pressure 1  = 0.15 0.15 0.15
Field Capacity 1     = 0.21 0.21 0.21
Wilting Point 1      = 0.10 0.10 0.10
Bulk Density 1       = 1450 1500 1600
Vertical Conductivity 1 = 6e-6 6e-6 6e-6
Thermal Conductivity 1 = 7.7 7.5 7.5
Thermal Capacity 1   = 1.4e6 1.4e6 1.4e6
[VEGETATION]
Vegetation Map File  = input/veg.bin
Number of Vegetation Types = 2
Vegetation Description 1 = Forest
Impervious Fraction 1 = 0.0
Detention Fraction 1 = 0
Detention Decay 1    = 0
Overstory Present 1  = TRUE
Understory Present 1 = TRUE
Fractional Coverage 1 = 0.8
Trunk Space 1        = 0.4
Aerodynamic Attenuation 1 = 2.0
Radiation Attenuation 1 = 0.2
Max Snow Int Capacity 1 = 0.02
Mass Release Drip Ratio 1 = 0.4
Snow Interception Eff 1 = 0.6
Height 1             = 20.0 0.5
Overstory Monthly LAI 1 = 0.5 0.5 0.6 1.0 3.5 5.2 5.4 5.2 4.6 2.0 0.7 0.5
Understory Monthly LAI 1 = 0.7 0.7 1.0 1.7 2.1 2.1 2.1 2.1 1.7 1.4 1.0 0.7
Maximum Resistance 1 = 5000 3000
Minimum Resistance 1 = 660 200
Moisture Threshold 1 = 0.33 0.13
Vapor Pressure Deficit 1 = 4000 4000
Rpc 1                = 0.108 0.108
Overstory Monthly Alb 1 = 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2
Understory Monthly Alb 1 = 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2
Number of Root Zones 1 = 3
Root Zone Depths 1   = 0.10 0.25 0.40
Overstory Root Fraction 1 = 0.20 0.40 0.40
Understory Root Fraction 1 = 0.40 0.60 0.00
Vegetation Description 2 = Grass   # in the table, not on the map
Impervious Fraction 2 = 0.0
Detention Fraction 2 = 0
Detention Decay 2    = 0
Overstory Present 2  = FALSE
Understory Present 2 = TRUE
Height 2             = 0.5
Understory Monthly LAI 2 = 0.7 0.7 1.0 1.7 2.1 2.1 2.1 2.1 1.7 1.4 1.0 0.7
Maximum Resistance 2 = 3000
Minimum Resistance 2 = 200
Moisture Threshold 2 = 0.13
Vapor Pressure Deficit 2 = 4000
Rpc 2                = 0.108
Understory Monthly Alb 2 = 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2
Number of Root Zones 2 = 3
Root Zone Depths 2   = 0.10 0.20 0.30
Understory Root Fraction 2 = 0.40 0.60 0.00
[METEOROLOGY]
{stations}
[OUTPUT]
Output Directory     = output/
Initial State Directory = state/
[End]
"""
SOIL_DEPTH = 1.5  # m, everywhere (also outside the basin mask)
ROOT_DEPTH = 0.75  # m, total of vegetation class 1, the only class on the map
STAMP = "10.01.1970.00.00.00"  # Model Start, as in state file names
STATE_SETS = {"Interception": 5, "Snow": 8, "Soil": 10}  # 2 canopy layers, 3 soil layers
FIELD_CAPACITY = 0.21  # what the soil holds at the start, in every layer
START, STEP = datetime(1970, 10, 1), 3  # Model Start and Time Step, h
STATIONS = {"Ridge": (2, 2), "Valley": (8, 6), "Mouth": (14, 8)}  # name: (row, col)
POINTS = {  # the same places as names of gridded forcing files, in UTM zone 10
    "Ridge": "data_45.15712_-122.99904", "Valley": "data_45.15550_-122.99752",
    "Mouth": "data_45.15388_-122.99676"}


def synthetic_dem() -> np.ndarray:
    rows, cols = np.mgrid[0:NROWS, 0:NCOLS]
    return (100.0 + 4.0 * (NROWS - 1 - rows) + 3.0 * np.abs(cols - 6)).astype("<f4")


def synthetic_mask() -> np.ndarray:
    mask = np.ones((NROWS, NCOLS), dtype="u1")
    mask[0, 0] = mask[0, -1] = mask[-1, 0] = mask[-1, -1] = 0
    return mask


def network_text(down: dict, order: dict, outlet_text: str = "0") -> str:
    lines = ["# id order slope length class outlet [SAVE \"name\"]"]
    for sid in sorted(down):
        out = outlet_text if down[sid] is None else str(down[sid])
        save = ' SAVE "Outlet"' if down[sid] is None else ""
        lines.append(f"{sid:5d} {order[sid]:3d} {0.05:9.5f} {LENGTH[sid]:10.3f} {1:3d} "
                     f"{out:>5s}{save}")
    return "\n".join(lines) + "\n"


def map_text() -> str:
    lines = ["#  col  row   id   length  cut_h  cut_w  azimuth"]
    for sid, cells in SEGMENTS.items():
        for r, c in cells:
            lines.append(f"{c:5d} {r:4d} {sid:4d} {CELL:8.3f} {0.5:6.3f} {2.0:6.3f} {180.0:8.1f}")
    return "\n".join(lines) + "\n"


def forcing_records(days: int = 8, hours: float = STEP) -> list[list[str]]:
    """Weather that could be: warmest at 15 h, light from 6 to 18 h with its middle at noon, and
    rain on two days. Each record is a date and air temperature, wind speed, relative humidity,
    shortwave, longwave and precipitation."""
    out = []
    for k in range(round(days * 24 / hours)):
        begin = START + timedelta(hours=k * hours)
        middle = (k * hours + hours / 2) % 24
        warm = 10 + 5 * math.sin(math.pi * (middle - 9) / 12)
        light = 600 * max(0.0, math.sin(math.pi * (middle - 6) / 12))
        rain = 0.0002 * hours if begin.day in (2, 5) else 0.0
        out.append([f"{begin:%m/%d/%Y-%H}" + (f":{begin:%M}" if begin.minute else ""),
                    f"{warm:.3f}", "2.0", "70.0", f"{light:.2f}", "300.0", f"{rain:.5f}"])
    return out


def write_records(path: Path, records: list[list[str]]) -> None:
    path.write_text("".join(" ".join(r) + "\n" for r in records))


def station_entries(places: dict[str, tuple[float, float, float]]) -> str:
    """The entries of [METEOROLOGY] for stations {name: (north, east, elevation)}."""
    lines = [f"Number of Stations   = {len(places)}"]
    for i, (name, (north, east, elevation)) in enumerate(places.items(), 1):
        lines += [f"Station Name {i}       = {name}", f"North Coordinate {i}   = {north}",
                  f"East Coordinate {i}    = {east}", f"Elevation {i}          = {elevation}",
                  f"Station File {i}       = input/{name.lower()}.txt"]
    return "\n".join(lines)


def station_places() -> dict[str, tuple[float, float, float]]:
    """The stations of the synthetic case, each in the middle of its cell."""
    dem = synthetic_dem()
    return {name: (5000480.0 - (r + 0.5) * CELL, 500000.0 + (c + 0.5) * CELL, float(dem[r, c]))
            for name, (r, c) in STATIONS.items()}


INPUT_TEMPLATE = _INPUT.replace("{stations}", station_entries(station_places()))


def grid_the_forcing(root: Path) -> None:
    """Give the synthetic case under ``root`` its forcing as a folder of files, one for each
    point of a grid, instead of as stations of the INPUT."""
    folder = root / "input" / "forcing"
    folder.mkdir()
    for name, point in POINTS.items():
        shutil.move(root / "input" / f"{name.lower()}.txt", folder / point)
    path = root / "INPUT.synthetic"
    text = path.read_text().replace("Gridded Met data     = FALSE", "Gridded Met data     = TRUE")
    text = text.replace(station_entries(station_places()), """\
Extreme North Lat    = 45.2
Extreme South Lat    = 45.1
Extreme East Lon     = -122.9
Extreme West Lon     = -123.1
Number of Grids      = 5
GRID_DECIMAL         = 5
Met File Path        = input/forcing/
File Prefix          = data
UTM Zone             = 10""")
    assert "Number of Grids" in text and "Station Name" not in text
    path.write_text(text)


Entries = dict[tuple[str, str], str | None]


def changed(entries: Entries, text: str = INPUT_TEMPLATE) -> str:
    """The INPUT with other values, with new entries, or without those that are None."""
    c = DhsvmConfig(text)
    for (section, key), value in entries.items():
        if value is not None:
            c = c.with_entry(section, key, value)
        elif c.entry(section, key) is not None:
            c = c.without(section, key)
    return c.text


GAPS: Entries = {  # what the synthetic case needs for canopy gaps in its forest
    ("OPTIONS", "Canopy Gapping"): "TRUE",
    ("OPTIONS", "Variable Light Transmittance"): "TRUE",
    ("CONSTANTS", "Gap Wind Adj Factor"): "0.9",
    ("VEGETATION", "Canopy Gap Map File"): "input/gap.bin",
    ("VEGETATION", "Diffuse Radiation Attenuation 1"): "0.215",
    ("VEGETATION", "Canopy View Adj Factor 1"): "1.2",
    ("VEGETATION", "Monthly Light Extinction 1"): " ".join(["0.065"] * 12),
}


def open_the_canopy(root: Path, diameter: float = 20.0) -> None:
    """Give twelve cells of the synthetic case under ``root`` a canopy gap."""
    gaps = np.zeros((NROWS, NCOLS), dtype="<f4")
    gaps[4:8, 1:4] = diameter
    gaps.tofile(root / "input" / "gap.bin")
    (root / "INPUT.synthetic").write_text(changed(GAPS, (root / "INPUT.synthetic").read_text()))


def write_state(root: Path, kind: str, sets: Sequence, folder: str = "state") -> None:
    """A state file of the synthetic case under ``root``. Each data set is one number for all
    cells, or an array."""
    cells = np.stack([np.broadcast_to(np.asarray(v, dtype="<f4"), (NROWS, NCOLS)) for v in sets])
    cells.tofile(root / folder / f"{kind}.State.{STAMP}.bin")


def make_synthetic_case(root: Path, down: dict | None = None, order: dict | None = None,
                        outlet_text: str = "0") -> Path:
    """Write the synthetic case under ``root`` and return its INPUT path.
    Relative paths in it resolve against ``root`` (the working directory)."""
    inp = root / "input"
    inp.mkdir(parents=True, exist_ok=True)
    synthetic_dem().tofile(inp / "dem.bin")
    synthetic_mask().tofile(inp / "mask.bin")
    np.ones((NROWS, NCOLS), dtype="u1").tofile(inp / "soil.bin")
    np.full((NROWS, NCOLS), SOIL_DEPTH, dtype="<f4").tofile(inp / "soild.bin")
    np.ones((NROWS, NCOLS), dtype="u1").tofile(inp / "veg.bin")
    (inp / "stream.network.dat").write_text(network_text(down or DOWN, order or ORDER,
                                                         outlet_text))
    (inp / "stream.map.dat").write_text(map_text())
    (inp / "stream.class.dat").write_text("1 2.0 0.5 0.04 0.0\n")
    (root / "output").mkdir(exist_ok=True)
    (root / "state").mkdir(exist_ok=True)
    for kind, sets in STATE_SETS.items():
        write_state(root, kind, [FIELD_CAPACITY] * 4 + [0] * 6 if kind == "Soil" else [0] * sets)
    (root / "state" / f"Channel.State.{STAMP}").write_text(
        "".join(f"{sid:12d} {0.0:12g}\n" for sid in sorted(SEGMENTS)))
    for name in STATIONS:
        write_records(inp / f"{name.lower()}.txt", forcing_records())
    path = root / "INPUT.synthetic"
    path.write_text(INPUT_TEMPLATE)
    return path


@pytest.fixture
def short_tmp():
    """A temporary directory with a short path. DHSVM has room for 85 characters in front
    of a state file name (InitModelState.c:57), and pytest's own paths can be longer."""
    path = Path(tempfile.mkdtemp(prefix="wader-", dir="/tmp" if Path("/tmp").is_dir() else None))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[Path, Path]:
    """(INPUT path, working directory) of a clean synthetic case."""
    return make_synthetic_case(tmp_path), tmp_path


def lay_snow(root: Path) -> None:
    """Start the synthetic case under ``root`` with 0.1 m of water in the snow, as DHSVM writes a
    state five steps after a snowfall."""
    write_state(root, "Snow", [1, 5, 0.1, 0, -1, 0.001, -2, 0])


def wet_the_canopy(root: Path) -> None:
    """Start the synthetic case under ``root`` with some rain and snow on the trees."""
    write_state(root, "Interception", [2e-4, 1e-4, 1e-3, 0, 5e-4])


# what the synthetic case has to have for some of the mutations
PREPARE = {"stray-forcing-file": grid_the_forcing, "gap-wider-than-its-cell": open_the_canopy,
           "snow-state-in-kelvin": lay_snow, "canopy-state-in-mm": wet_the_canopy}


# ------------------------------------------------------- reference data
def _require() -> bool:
    return os.environ.get("WADER_REQUIRE_CASES", "") not in ("", "0")


def _missing(what: str) -> None:
    if _require():
        pytest.fail(f"{what} is required (WADER_REQUIRE_CASES=1) but missing")
    pytest.skip(f"{what} not available")


@pytest.fixture(scope="session")
def chiwawa() -> Path:
    """Root of the fetched Chiwawa case (cases/chiwawa/fetch.py)."""
    root = chiwawa_dir()
    if not (root / "MANIFEST.json").is_file():
        _missing(f"the fetched Chiwawa case ({root}; run cases/chiwawa/fetch.py)")
    return root


@pytest.fixture(scope="session")
def chiwawa_workdir(chiwawa: Path) -> Path:
    """A run directory two levels below the case root, as the INPUT paths require."""
    work = chiwawa / "run" / "wader-tests"
    work.mkdir(parents=True, exist_ok=True)
    return work


@pytest.fixture(scope="session")
def chiwawa_input(chiwawa: Path) -> Path:
    return chiwawa / "TestCase" / "Chiwawa" / "INPUT.Chiwawa.Baseline"


@pytest.fixture(scope="session")
def lawler() -> Path:
    """Root of the fetched Lawler case. It is small, so tests that must not skip fetch it."""
    root = lawler_dir()
    if not (root / "MANIFEST.json").is_file():
        if not _require():
            _missing(f"the fetched Lawler case ({root}; run cases/lawler/fetch.py)")
        subprocess.run([sys.executable, str(REPO / "cases" / "lawler" / "fetch.py")], check=True)
    return root


@pytest.fixture(scope="session")
def dhsvm_bin() -> Path:
    exe = dhsvm_executable()
    if exe is None or not exe.is_file():
        _missing("a DHSVM executable (scripts/build_dhsvm.sh or WADER_DHSVM)")
    return exe


# ----------------------------------------------------------------------- EF5
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """A test that uses EF5 is one of those that need fetched data, whether it says so or not."""
    for item in items:
        if {"ef5_bin", "ef5_reads"} & set(getattr(item, "fixturenames", ())):
            item.add_marker("ef5")
            item.add_marker("case_data")


@pytest.fixture(scope="session")
def ef5_bin() -> Path:
    """The EF5 executable. Tests that must not skip build it, in half a minute."""
    exe = ef5_executable()
    if exe is None or not exe.is_file():
        if not _require():
            _missing("an EF5 executable (scripts/build_ef5.sh or WADER_EF5)")
        done = subprocess.run(["bash", str(REPO / "scripts" / "build_ef5.sh")], check=True,
                              stdout=subprocess.PIPE, text=True)
        exe = Path(done.stdout.splitlines()[-1])
    return exe


@pytest.fixture(scope="session")
def ef5_reads(ef5_bin: Path, tmp_path_factory) -> Path:
    """The program of ``ef5_reads.cpp``, which calls the readers of EF5 without the model."""
    return build_reader(ef5_bin, tmp_path_factory.mktemp("ef5_reads") / "ef5_reads")


@pytest.fixture(scope="session")
def _camp_branch(tmp_path_factory) -> Path:
    return make_camp_branch(tmp_path_factory.mktemp("camp_branch"))


@pytest.fixture
def camp_branch(_camp_branch: Path, tmp_path: Path) -> Path:
    """The control file of Camp Branch in a folder of the test's own. The grids are links to one
    copy, so a test may change the control file and the output, and has to replace a grid."""
    work = tmp_path / "camp_branch"
    work.mkdir()
    for path in sorted(_camp_branch.parent.rglob("*")):
        target = work / path.relative_to(_camp_branch.parent)
        if path.is_dir():
            target.mkdir(parents=True)
        elif path.name == "control.txt":
            target.write_bytes(path.read_bytes())
        else:
            target.symlink_to(path)
    return work / "control.txt"


@pytest.fixture
def small_ef5(tmp_path: Path) -> Path:
    """The control file of the small EF5 case, in the folder where EF5 is started."""
    return small_case(tmp_path / "small")


# ------------------------------------------------- DHSVM on the synthetic case
@dataclass
class Got:
    status: int
    log: str
    files: dict[str, bytes]
    report: object  # of wader, on the same INPUT

    @property
    def ended(self) -> bool:
        return self.status == 0 and "END OF MODEL RUN" in self.log

    def found(self, rule: str) -> list:
        [result] = [r for r in self.report.results if r.rule.id == f"DHSVM-{rule}"]
        return [f for f in result.findings if f.severity > Severity.INFO]

    @property
    def errors(self) -> list:
        return [f for r in self.report.results for f in r.findings if f.severity == Severity.ERROR]

    def balance(self, key: str) -> float:
        """A number of Mass.Final.Balance, mm."""
        text = self.files["Mass.Final.Balance"].decode()
        return float(re.search(rf"{re.escape(key)} ?\.+\s+(\S+)", text)[1])


@pytest.fixture
def quick(dhsvm_bin, short_tmp) -> Callable[..., Got]:
    """Run DHSVM and wader on the synthetic case with another INPUT."""
    count = iter(range(10**6))

    def run(text: str = INPUT_TEMPLATE, prepare: Callable[[Path], None] | None = None) -> Got:
        work = short_tmp / str(next(count))
        path = make_synthetic_case(work)
        path.write_bytes(text.encode("latin-1"))
        if prepare:
            prepare(work)
        report = dhsvm.check(path, work)
        got = subprocess.run([str(dhsvm_bin), path.name], cwd=work, capture_output=True,
                             timeout=120)
        out = work / "output"
        files = {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()}
        shutil.rmtree(work)
        return Got(got.returncode, (got.stdout + got.stderr).decode("latin-1"), files, report)

    return run
