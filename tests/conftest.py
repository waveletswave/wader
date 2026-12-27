"""Shared fixtures: a small synthetic DHSVM case, the fetched Chiwawa case, DHSVM.

Tests that need fetched data or a DHSVM executable skip when these are missing,
unless WADER_REQUIRE_CASES=1 (set in CI), in which case they fail.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from wader.cache import chiwawa_dir, dhsvm_executable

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

INPUT_TEMPLATE = """\
# Synthetic DHSVM setup for wader tests (only the entries wader reads)
[OPTIONS]                     # Model options
Format               = BIN    # BIN, BYTESWAP or NETCDF
Extent               = BASIN
Flow Routing         = NETWORK
Sensible Heat Flux   = FALSE
Infiltration         = STATIC
Gridded Met data     = FALSE
Shading              = FALSE
Canopy Gapping       = FALSE
Canopy radiation attenuation mode = FIXED
Variable Light Transmittance = FALSE
[AREA]
Center Latitude      = 45.0
Extreme North        = 5000480.0
Extreme West         = 500000.0
Number of Rows       = 16
Number of Columns    = 12
Grid spacing         = 30
[TIME]
Time Step            = 3
Model Start          = 10/01/1970-00
Model End            = 10/02/1970-00
[CONSTANTS]
Ground Roughness     = 0.02
Reference Height     = 40.0
Outside Basin Value  = 0
Rain Threshold       = -0.5
Snow Threshold       = 0.5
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
[OUTPUT]
Output Directory     = output/
Initial State Directory = state/
[End]
"""
SOIL_DEPTH = 1.5  # m, everywhere (also outside the basin mask)
ROOT_DEPTH = 0.75  # m, total of vegetation class 1, the only class on the map
STAMP = "10.01.1970.00.00.00"  # Model Start, as in state file names
STATE_SETS = {"Interception": 5, "Snow": 8, "Soil": 10}  # 2 canopy layers, 3 soil layers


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
        np.zeros((sets, NROWS, NCOLS), dtype="<f4").tofile(
            root / "state" / f"{kind}.State.{STAMP}.bin")
    (root / "state" / f"Channel.State.{STAMP}").write_text(
        "".join(f"{sid:12d} {0.0:12g}\n" for sid in sorted(SEGMENTS)))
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
def dhsvm_bin() -> Path:
    exe = dhsvm_executable()
    if exe is None or not exe.is_file():
        _missing("a DHSVM executable (scripts/build_dhsvm.sh or WADER_DHSVM)")
    return exe
