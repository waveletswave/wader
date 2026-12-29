"""EF5 setups for the tests, and what EF5 makes of them.

These setups have no mistake in them:

* ``small_case``: 12 x 10 cells of 100 m, which EF5 computes in a hundredth of a second;
* Camp Branch in ``cases/camp_branch``, which a preprocessor has written (``make_camp_branch``);
* the four basins of EF5's own mass-balance test (``mass_balance_cases``), but for the files of
  rain, of which it needs one only; and the synthetic domain of its other test (``conus_case``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wader.models.ef5.control import PARAMETERS, Control
from wader.models.ef5.forcing import KINDS, files
from wader.models.ef5.grids import Grid, write_asc, write_tif
from wader.models.ef5.network import ESRI

REPO = Path(__file__).resolve().parents[1]
ROWS, COLUMNS, CELL = 12, 10, 100.0
OUTLET, INNER = (11, 5), (6, 5)  # row, column
HOURS = 48
NODATA = np.float32(-9999)

SMALL = """\
# A small EF5 setup for the tests of wader
[Basic]
DEM=dem.asc
DDM=ddm.asc
FAM=fam.asc
PROJ=LAEA
ESRIDDM=true      # the codes are those of ESRI
SELFFAM=true

[PrecipForcing rain]
TYPE=TIF
UNIT=mm/h
FREQ=1h
LOC=rain
NAME=rain_YYYYMMDDHH.tif

[PETForcing pet]
TYPE=ASC
UNIT=mm/h
FREQ=1d
LOC=pet
NAME=pet_YYYYMMDD.asc

[Gauge outlet]
CELLX=5
CELLY=11
WANTCO=true

[Gauge inner]
CELLX=5
CELLY=6
WANTCO=true

[Basin valley]
GAUGE=outlet
GAUGE=inner

[CrestParamSet soil]
GAUGE=outlet
WM=1              # mm, times the grid
WM_GRID=wm.tif
B=1
IM=5              # %
KE=1
FC=5
IWU=60            # %

[KWParamSet kw]
GAUGE=outlet
UNDER=1
LEAKI=0.2
TH=8
ISU=0
ALPHA=1
BETA=0.6
ALPHA0=1

[Task run]
STYLE=SIMU
MODEL=CREST
ROUTING=KW
BASIN=valley
PRECIP=rain
PET=pet
OUTPUT=out/
PARAM_SET=soil
ROUTING_PARAM_SET=kw
TIMESTEP=1h
TIME_BEGIN=2020022800
TIME_END=2020030100
CO_FILE=out/flow.csv

[Execute]
TASK=run
"""

# the same with one section of every kind; EF5 reads it, and needs more files to run it
FULL = SMALL.replace("[Task run]", """\
[TempForcing air]
TYPE=TIF
UNIT=C
FREQ=1h
LOC=air
DEM=air.tif
NAME=t_YYYYMMDDHH.tif

[Snow17ParamSet snow]
GAUGE=inner
UADJ=0.1 MBASE=1 MFMAX=1.5 MFMIN=0.5 TIPM=0.1 NMF=0.15 PLWHC=0.04 SCF=1
GAUGE=outlet
UADJ=0.2 MBASE=1 MFMAX=1.5 MFMIN=0.5 TIPM=0.1 NMF=0.15 PLWHC=0.04 SCF=1
SCF_GRID=scf.tif

[SimpleInundationParamSet flood]
GAUGE=outlet ALPHA=1 BETA=2

[CrestCaliParams soil]
GAUGE=outlet
OBJECTIVE=NSCE
DREAM_NDRAW=100
WM=5,250,100 B=0.1,20 IM=0,0.5,0.1 KE=0,1 FC=0,150 IWU=0,100

[KWCaliParams kw]
GAUGE=outlet
UNDER=0,1 LEAKI=0,1 TH=1,2 ISU=0,1 ALPHA=0,1 BETA=0,1 ALPHA0=0,1

[Snow17CaliParams snow]
GAUGE=outlet
UADJ=0,1 MBASE=0,1 MFMAX=0,1 MFMIN=0,1 TIPM=0,1 NMF=0,1 PLWHC=0,1 SCF=0,1

[Task run]""").replace("STYLE=SIMU", "STYLE=CALI_DREAM").replace("ROUTING=KW\n", """\
ROUTING=KW
SNOW=SNOW17
SNOW_PARAM_SET=snow
TEMP=air
TEMPFORECAST=air
PRECIPFORECAST=rain
INUNDATION=SIMPLEINUNDATION
INUNDATION_PARAM_SET=flood
TIMESTEP_LR=3h
TIME_BEGIN_LR=2020022900
DEFAULTPARAMSGAUGE=inner
CALI_PARAM=soil
ROUTING_CALI_PARAM=kw
SNOW_CALI_PARAM=snow
OUTPUT_GRIDS=STREAMFLOW|SOILMOISTURE
""").replace("[Execute]\n", """\
[EnsembleTask several]
STYLE=CALI_DREAM
TASK=run

[Execute]
ENSEMBLETASK=several
""")


def small_dem() -> np.ndarray:
    row, column = np.mgrid[0:ROWS, 0:COLUMNS]
    dem = (100 + 4 * (ROWS - 1 - row) + 6 * abs(column - 5)).astype("f4")
    dem[0, 0] = dem[0, -1] = dem[-1, 0] = NODATA  # corners that belong to no basin
    return dem


def steepest(dem: np.ndarray) -> np.ndarray:
    """The codes of ESRI for the steepest way down; the lowest cell drains to the south."""
    out = np.full(dem.shape, NODATA, "f4")
    for (r, c), height in np.ndenumerate(dem):
        if height == NODATA:
            continue
        best = (0.0, 4)
        for code, (down, right) in ESRI.items():
            r2, c2 = r + down, c + right
            if 0 <= r2 < dem.shape[0] and 0 <= c2 < dem.shape[1] and dem[r2, c2] != NODATA:
                best = max(best, ((height - dem[r2, c2]) / np.hypot(down, right), code))
        out[r, c] = best[1]
    return out


def accumulated(ddm: np.ndarray) -> np.ndarray:
    """How many cells drain through each cell, itself included."""
    rows, columns = ddm.shape
    target, waiting = {}, np.zeros(ddm.shape, int)
    for (r, c), code in np.ndenumerate(ddm):
        down, right = ESRI.get(int(code), (0, 0))
        r2, c2 = r + down, c + right
        if (down or right) and 0 <= r2 < rows and 0 <= c2 < columns and ddm[r2, c2] != NODATA:
            target[r, c] = (r2, c2)
            waiting[r2, c2] += 1
    out = np.where(ddm != NODATA, 1, NODATA).astype("f4")
    ready = deque(zip(*np.nonzero((waiting == 0) & (ddm != NODATA)), strict=True))
    while ready:
        cell = ready.popleft()
        if cell in target:
            below = target[cell]
            out[below] += out[cell]
            waiting[below] -= 1
            if not waiting[below]:
                ready.append(below)
    return out


def at_place(data: np.ndarray, cell: float = CELL) -> Grid:
    rows, columns = data.shape
    return Grid(data, NODATA, cell, 500_000.0, 4_000_000.0, 4_000_000.0 - rows * cell,
                500_000.0 + columns * cell)


def small_case(root: Path) -> Path:
    """Write the small case under ``root`` and return its control file."""
    root.mkdir(parents=True, exist_ok=True)
    dem = small_dem()
    ddm = steepest(dem)
    place = at_place(dem)
    write_asc(root / "dem.asc", dem, place)
    write_asc(root / "ddm.asc", ddm, place)
    write_asc(root / "fam.asc", accumulated(ddm), place)
    write_tif(root / "wm.tif", np.full(dem.shape, 50, "f4"), place)
    for folder in ("rain", "pet", "out"):
        (root / folder).mkdir(exist_ok=True)
    path = root / "control.txt"
    path.write_text(SMALL)
    write_weather(root, SMALL)
    return path


def write_weather(root: Path, text: str) -> None:
    """The files of rain and evapotranspiration that a control file asks for: rain from the fifth
    to the eighth time step, and evapotranspiration all the time."""
    place = at_place(small_dem())
    for task in Control.read(text).runs:
        for key in ("precip", "pet"):
            forcing = task.forcing[key]
            for k, name in enumerate(files(task, key)):
                amount = 0.1 if key == "pet" else 5.0 * (5 <= k + 1 <= 8)
                data = np.full((ROWS, COLUMNS), amount, "f4")
                (write_tif if forcing.type == "tif" else write_asc)(root / name, data, place)


# ------------------------------------------------------------------------- the others
CAMP_BRANCH = REPO / "cases" / "camp_branch"


def make_camp_branch(root: Path) -> Path:
    """The case of ``cases/camp_branch`` under ``root``, as its own script makes it."""
    spec = importlib.util.spec_from_file_location("make_camp_branch", CAMP_BRANCH / "make.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make(root)


def source_of(ef5: Path) -> Path:
    """The source with which an executable was built: beside it, as ``build_ef5.sh`` leaves it, or
    around it, as in a checkout of EF5."""
    home = ef5.resolve().parents[1]
    return next(p for p in (home / "src", home) if (p / "src" / "TifGrid.o").is_file())


def mass_balance_cases(ef5: Path, root: Path) -> dict[str, Path]:
    """The setups of ``tests/mass_balance/basin_test.py`` of EF5, by their names. The program
    writes them below ``root`` before it calls EF5; a stand-in takes EF5's place here."""
    root.mkdir()
    stand_in = root / "no-ef5"
    stand_in.write_text("#!/bin/sh\nexit 1\n")
    stand_in.chmod(0o755)
    subprocess.run([sys.executable, str(source_of(ef5) / "tests/mass_balance/basin_test.py"),
                    str(stand_in), str(root)], capture_output=True)
    return {path.parent.name: path for path in sorted(root.glob("*/control.txt"))}


def conus_case(ef5: Path, root: Path, columns: int = 420, rows: int = 210) -> Path:
    """A small copy of the synthetic domain on which EF5's ``tests/run_conus.sh`` runs CRESTPHYS,
    with a grid for most parameters and a gauge at each of its many outlets."""
    source = source_of(ef5)
    root.mkdir()
    subprocess.run(["g++", "-O1", "-w", f"-I{source / 'src'}", f"-I{source}",
                    "-I/usr/include/geotiff", "-o", str(root / "gen_conus"),
                    str(source / "tests/conus/gen_conus.cpp"), str(source / "src/TifGrid.o"),
                    "-lgeotiff", "-ltiff", "-lz"], check=True)
    subprocess.run([str(root / "gen_conus"), str(root / "domain"), "5", str(columns), str(rows)],
                   check=True, capture_output=True)
    (root / "out").mkdir()
    control = root / "control.txt"
    control.write_text((root / "domain" / "control.txt").read_text() + """
[Task CONUS]
STYLE=SIMU
MODEL=CRESTPHYS
ROUTING=KW
BASIN=CONUS
PRECIP=MRMS
PET=PET
OUTPUT=out/
PARAM_SET=P
ROUTING_PARAM_SET=R
DEFAULTPARAMSGAUGE=g0
TIMESTEP=2u
TIME_BEGIN=202306010000
TIME_END=202306010010
[Execute]
TASK=CONUS
""")
    return control


# ------------------------------------------------------------------------------- EF5
@dataclass
class Got:
    """What a run of EF5 leaves."""

    status: int
    log: str  # without the colours
    flow: dict[str, list[float]]  # m3/s by gauge, from CO_FILE
    results: dict  # results.json; empty if EF5 has not come to its end

    @property
    def ended(self) -> bool:
        return self.status == 0 and bool(self.results)

    @property
    def walked(self) -> list[tuple[str, int, int]]:
        """Gauge, N and M of each line ``Walked N (out of M) nodes for <gauge>!``."""
        return [(g, int(n), int(m)) for n, m, g in
                re.findall(r"Walked (\d+) \(out of (\d+)\) nodes for (.*)!", self.log)]

    @property
    def errors(self) -> list[str]:
        return re.findall(r"ERROR:\S+ (.*)", self.log)

    def missing(self, kind: str) -> list[str]:
        """The files that EF5 names as missing: ``precip``, ``PET`` or ``Temp``."""
        return re.findall(rf"Missing {kind} file\(([^)]*)\)", self.log)

    def depth(self, gauge: str, cells: int, cell: float, seconds: int = 3600) -> float:
        """The flow at a gauge in mm over its cells."""
        return sum(self.flow[gauge]) * seconds / (cells * cell**2) * 1000


def run_ef5(ef5: Path, work: Path, control: Path | str = "control.txt",
            co_file: str = "out/flow.csv", timeout: float = 60) -> Got:
    """Run EF5 in ``work``. It adds to CO_FILE, so that one is removed first."""
    (work / co_file).unlink(missing_ok=True)
    results = (work / co_file).parent / "results.json"
    results.unlink(missing_ok=True)
    # line by line, or a crash takes the end of the log with it
    done = subprocess.run(["stdbuf", "-oL", str(ef5), str(control)], cwd=work,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                          env=os.environ | {"OMP_NUM_THREADS": "1"})
    flow: dict[str, list[float]] = {}
    if (work / co_file).is_file():
        for line in (work / co_file).read_text("latin-1").splitlines():
            _, gauge, value = line.rsplit(",", 2)
            flow.setdefault(gauge, []).append(float(value))
    log = re.sub(r"\x1b\[[0-9;]*m", "", done.stdout.decode("latin-1"))
    return Got(done.returncode, log, flow,
               json.loads(results.read_text()) if results.is_file() else {})


def build_reader(ef5: Path, target: Path) -> Path:
    """Compile ``ef5_reads.cpp`` with the objects of EF5."""
    source = source_of(ef5) / "src"
    objects = sorted(str(o) for o in source.glob("*.o") if o.name not in ("EF5.o", "KWTest.o"))
    subprocess.run(["g++", "-O1", "-w", "-fopenmp", "-I/usr/include/geotiff", f"-I{source}", "-o",
                    str(target), str(REPO / "tests" / "ef5_reads.cpp"), *objects, "-lgeotiff",
                    "-ltiff", "-lz"], check=True)
    return target


def read_with(reader: Path, what: str, paths: list[Path]) -> list[list[str]]:
    """The lines of ``ef5_reads`` for each file."""
    out: list[list[str]] = []
    for k in range(0, len(paths), 500):
        done = subprocess.run([str(reader), what, *map(str, paths[k: k + 500])],
                              capture_output=True)
        for line in done.stdout.decode("latin-1").split("\n"):
            if line.startswith("@file "):
                out.append([])
            elif line.startswith("@"):
                out[-1].append(line)
    return out


# ----------------------------------------------------- the same words as ef5_reads.cpp
def _number(value) -> str:
    return f"{float(value):.9g}"


def described(control: Control) -> list[str]:
    """What ``ef5_reads control`` prints for a file that EF5 accepts."""
    c, out = control, ["@accepted"]
    if c.basic:
        b = c.basic
        out.append(f"@basic dem={b.dem} ddm={b.ddm} fam={b.fam} "
                   f"proj={int(b.projection == 'laea')} esri={int(b.esri)} "
                   f"self={int(b.counts_itself)}")
    for kind in KINDS:
        for name, f in sorted(c.forcing[kind].items()):
            out.append(f"@{kind} [{name}] type={f.type} loc={f.folder} "
                       f"freq={f.every.count}{f.every.unit} file={f.file.text},"
                       + ",".join(map(str, f.file.places)))
    for kind in ("precip", "pet"):
        out += [f"@per {name} {0 if f.temperature else f.per.seconds}"
                for name, f in sorted(c.forcing[kind].items())]
    for name, g in sorted(c.gauges.items()):
        given = [f" {key}={_number(v) if key in ('lat', 'lon', 'area') else v}"
                 for key, v in (("lat", g.lat), ("lon", g.lon), ("x", g.column), ("y", g.row),
                                ("area", g.area)) if v is not None]
        out.append(f"@gauge [{name}]{''.join(given)} up={int(g.upstream)}")
    out += [f"@basin [{name}]" + "".join(f" {g.name}" for g in b.gauges)
            for name, b in sorted(c.basins.items())]
    for model in PARAMETERS:
        for (m, name), s in sorted(c.sets.items()):
            if m != model:
                continue
            out.append(f"@set {m} [{name}]" + "".join(
                f" {p}_grid={s.grids[p].value if p in s.grids else ''}" for p in PARAMETERS[m]))
            out += [f"@numbers {m} [{name}] {g.name}" + "".join(
                f" {_number(n[p].value)}" for p in PARAMETERS[m])
                for g, n in sorted(s.numbers.items(), key=lambda pair: pair[0].name)]
    for name, t in sorted(c.tasks.items()):
        line = (f"@task [{name}] {t.style} {t.water} {t.routing} {t.snow} {t.inundation} "
                f"basin={t.basin.name}")
        line += f" default={t.default.name}" if t.default else ""
        line += "".join(f" {key}={t.forcing[key].name}" for key in (
            "precip", "pet", "precipforecast", "temp", "tempforecast") if key in t.forcing)
        line += "".join(f" {key}={t.sets[key].name}" for key in ("water", "routing", "snow")
                        if key in t.sets)
        line += f" step={t.step.count}{t.step.unit}"
        line += f" long={t.step_long.count}{t.step_long.unit}" if t.step_long else ""
        warm = None if "time_warmend" not in _keys(c, name) else t.warm_end
        line += "".join(f" {key}={v}" for key, v in (
            ("begin", t.begin), ("end", t.end), ("from", t.begin_long), ("warm", warm),
            ("state", t.state_time)) if v is not None)
        line += f" output={t.paths['output']}"
        line += f" states={t.paths['states']}" if "states" in t.paths else ""
        out.append(line + f" preload={t.paths.get('preload_file', '')}")
    if c.runs is not None:
        out.append("@execute" + "".join(f" {t.name}" for t in c.runs))
    return out


def _keys(control: Control, task: str) -> set[str]:
    return {e.key.lower() for h, entries in control.sections for e in entries
            if h.kind.lower() == "task" and h.name == task}


def change(text: str, **values: str) -> str:
    """The control file with other values for entries that it has once. ``None`` takes the entry
    out, and a value can hold further lines."""
    for key, value in values.items():
        lines = re.findall(rf"(?m)^{key}=[^ \n]*", text)
        assert len(lines) == 1, (key, lines)
        new = "" if value is None else f"{key}={value}"
        text = re.sub(rf"(?m)^{key}=[^ \n]*", lambda _, new=new: new, text)
    return text
