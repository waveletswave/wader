"""The flow directions as EF5 takes them, and the cells that it finds upstream of its gauges.

EF5 computes nothing but the cells whose directions lead to a gauge. ``CarveBasin``
(BasicGrids.cpp:638-1113) starts at the gauge with the largest flow accumulation, goes from cell
to cell against the directions, and then does the same for every gauge that it has not met. Its
log says ``Walked N (out of M) nodes for <gauge>!``: N cells found, and M that the flow
accumulation at the gauge has made room for.

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from wader.core.rules import InputProblem
from wader.models.ef5.control import Basic, Gauge
from wader.models.ef5.grids import Grid

E, NE, N, NW, W, SW, S, SE = ((0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1))
OWN = dict(enumerate((E, NE, N, NW, W, SW, S, SE), 1))  # Defines.h:29-39
ESRI = {1: E, 2: SE, 4: S, 8: SW, 16: W, 32: NW, 64: N, 128: NE}  # BasicGrids.cpp:1385-1417
CODINGS = {  # what the numbers stand for in the files of other programs, as (rows, columns) to go
    "ESRI": ESRI,
    "TauDEM (EF5's own)": OWN,
    "GRASS": dict(enumerate((NE, N, NW, W, SW, S, SE, E), 1)),
    "WhiteboxTools": {1: NE, 2: E, 4: SE, 8: S, 16: SW, 32: W, 64: NW, 128: N},
    "SAGA": dict(enumerate((N, NE, E, SE, S, SW, W, NW))),
    "PCRaster": {1: SW, 2: S, 3: SE, 4: W, 6: E, 7: NW, 8: N, 9: NE},
    "VIC routing": dict(enumerate((N, NE, E, SE, S, SW, W, NW), 1)),
}


def next_cells(codes: np.ndarray, coding: dict[int, tuple[int, int]]) -> np.ndarray:
    """For each cell the flat index of the one that its code leads to; -1 if there is none."""
    rows, columns = codes.shape
    out = np.full(codes.shape, -1, "i8")
    for code, (down, right) in coding.items():
        r, c = np.nonzero(codes == code)
        r2, c2 = r + down, c + right
        ok = (r2 >= 0) & (r2 < rows) & (c2 >= 0) & (c2 < columns)
        out[r[ok], c[ok]] = r2[ok] * columns + c2[ok]
    return out.ravel()


@dataclass
class Terrain:
    """The DEM, the directions and the flow accumulation as EF5 has them in its memory."""

    dem: np.ndarray
    fam: np.ndarray
    codes: np.ndarray  # EF5's own codes; another number stands for no direction
    grid: Grid  # the one of the flow accumulation, which places the gauges
    there: np.ndarray  # cells with a value in all three files
    refused: tuple[int, int, int, int] | None  # the first code that EF5 does not accept, its row
    # and column, and how many cells have such codes

    @cached_property
    def down(self) -> np.ndarray:
        return next_cells(self.codes, OWN)

    @property
    def counts_cells(self) -> bool:
        """Whether the flow accumulation is a number of cells, and no area."""
        return self.least in (0.0, 1.0)

    @cached_property
    def least(self) -> float:
        """The least flow accumulation: if it counts cells, that is 1 for those which nothing drains
        into, or 0 if a cell does not count itself. r.watershed of GRASS puts a minus where water
        can come from beyond the map."""
        return float(np.abs(self.fam[self.there]).min()) if self.there.any() else math.nan

    def has_value(self, cell: int) -> bool:
        """Whether a gauge can be on a cell (BasicGrids.cpp:938-944)."""
        return bool(self.there.flat[cell] and self.fam.flat[cell] >= 0)


def _whole(numbers: np.ndarray) -> np.ndarray:
    """``(int)`` of a float. What does not fit becomes the smallest int, as on x86."""
    with np.errstate(invalid="ignore"):
        fits = np.abs(numbers) < 2**31  # not so for nan
    return np.where(fits, numbers, -(2**31)).astype("i8")


def load(dem: Grid, ddm: Grid, fam: Grid, esri: bool) -> Terrain:
    """``LoadBasicGrids`` behind the reading of the files (BasicGrids.cpp:104-128)."""
    for name, grid in (("directions", ddm), ("flow accumulation", fam)):
        if grid.shape != dem.shape:
            raise InputProblem(
                f"EF5 computes nothing: the DEM has {dem.shape[0]} x {dem.shape[1]} cells, the "
                f"{name} {grid.shape[0]} x {grid.shape[1]} (BasicGrids.cpp:88-107)")
    there = dem.there & ddm.there & fam.there
    codes, whole = ddm.data.copy(), _whole(ddm.data)
    codes[ddm.there & (whole == 0)] = ddm.nodata  # CheckESRIDDM, CheckSimpleDDM (1331-1383)
    known = np.isin(whole, [0, *(ESRI if esri else OWN)]) | ~ddm.there
    refused = None
    if not known.all():
        row, column = np.argwhere(~known)[0].tolist()
        refused = (int(whole[row, column]), row, column, int((~known).sum()))
    if esri:  # ReclassifyDDM (1385-1417)
        whole = _whole(codes)
        for own, way in OWN.items():
            codes[whole == next(k for k, v in ESRI.items() if v == way)] = own
    gone = ~dem.there | ~fam.there | (codes == ddm.nodata)  # FixFAM (1419-1434)
    out = [np.where(gone, g.nodata, a) for g, a in ((dem, dem.data), (fam, fam.data), (ddm, codes))]
    return Terrain(*out, fam, there & ~gone, refused)


# --------------------------------------------------------------------- the gauges
@dataclass(eq=False)
class Placed:
    gauge: Gauge
    cell: int  # flat index
    accumulation: int  # the flow accumulation there, without its decimals


@dataclass
class Walk:
    """What EF5 finds from one gauge that lies above no other."""

    gauge: Placed
    cells: int
    count: int  # the N and the M of its log, which add up over the walks
    room: int
    shut: list[Placed]  # the gauges among them above which it does not go on (CONTINUEUPSTREAM)


@dataclass
class Carved:
    """The cells that EF5 computes."""

    gauges: list[Placed]  # in EF5's order, the largest flow accumulation first
    outside: list[Gauge]  # not on the grid by their LAT and LON: EF5 drops them, with a warning
    walks: list[Walk]
    owner: np.ndarray  # for each cell the place in ``gauges`` of the next gauge downstream, or -1
    above: dict[Placed, Placed | None]  # the gauge downstream of each one, as EF5 first meets it
    trouble: str = ""  # why it ends there: "off the grid", "no data", "parameters" or "loop"
    where: Gauge | None = None  # at which gauge
    crashes: bool = False  # whether EF5 does so because of it


def _length(basic: Basic, cell: float) -> float:
    """``GetLen`` to the north, m (LAEAProjection.cpp:15-34, 74-77; GeographicProjection.cpp:10-31,
    57-60)."""
    return float(np.float32(cell) * np.float32(1 if basic.projection == "laea" else 110574))


def _area(basic: Basic, cell: float, lat: np.float32) -> np.float32:
    """``GetArea``, km2 (LAEAProjection.cpp:36, 74-79; GeographicProjection.cpp:33-37)."""
    side = _length(basic, cell)
    if basic.projection == "laea":
        return np.float32(side**2 / 1_000_000)
    across = np.float32(side * math.cos(float(np.float32(lat / np.float32(180))) * 3.1415926))
    return np.float32(float(across) * side / 1_000_000)


def _project(lon: np.float32, lat: np.float32) -> tuple[np.float32, np.float32]:
    """``LAEAProjection::ReprojectPoint`` (LAEAProjection.cpp:38-53)."""
    f = np.float32

    def radians(degrees: np.float32) -> np.float32:
        return f(float(f(degrees / f(180))) * 3.1415926)

    centre, middle, radius = float(f(45 / 180 * 3.1415926)), f(-100 / 180 * 3.1415926), f(6370997)
    across, lat = float(radians(lon) - middle), float(radians(lat))
    k = f(math.sqrt(2.0 / (1.0 + math.sin(centre) * math.sin(lat)
                           + math.cos(centre) * math.cos(lat) * math.cos(across))))
    x = f(float(k) * math.cos(lat) * math.sin(across))
    y = f(float(k) * (math.cos(centre) * math.sin(lat)
                      - math.sin(centre) * math.cos(lat) * math.cos(across)))
    return radius * x, radius * y


_RAYS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))  # (x, y), as below


def _nearest_area(t: Terrain, basic: Basic, gauge: Gauge, column: int, row: int,
                  lat: np.float32) -> tuple[int, int]:
    """With BASINAREA EF5 moves a gauge to the cell with the closest drainage area, along eight
    rays of up to 20 km (BasicGrids.cpp:679-814)."""
    cell = t.grid.cell
    wanted = np.float32(gauge.area * (np.float32(1.0 / float(_area(basic, cell, lat)))))
    reach = max(int(20000.0 / _length(basic, cell)), 2)
    rows, columns = t.fam.shape
    far = np.arange(1, reach)[:, None]
    x = column + far * np.array([r[0] for r in _RAYS])
    y = row + far * np.array([r[1] for r in _RAYS])
    # to the west and north EF5 leaves out the first column and row
    ok = np.where(np.array([r[0] for r in _RAYS]) < 0, x > 0, x < columns)
    ok &= np.where(np.array([r[1] for r in _RAYS]) < 0, y > 0, y < rows)
    x, y = x[ok], y[ok]
    x, y = np.concatenate(([column], x)), np.concatenate(([row], y))
    values = t.fam[y, x]
    with np.errstate(over="ignore", invalid="ignore"):
        off = ((values - wanted).astype("f8") ** 2).astype("f4")
    off[1:][values[1:] == t.grid.nodata] = np.inf
    off[1:][np.isnan(off[1:])] = np.inf
    if np.isnan(off[0]):  # nothing is less than nan
        return column, row
    best = int(np.argmin(off))
    return int(x[best]), int(y[best])


def _place(t: Terrain, basic: Basic, gauge: Gauge) -> tuple[int, int] | None:
    """Column and row of a gauge, or None if its LAT and LON are not on the grid
    (BasicGrids.cpp:661-821)."""
    if gauge.lat is not None:
        if gauge.lon is None:
            raise InputProblem(f"gauge {gauge.name} has a LAT without a LON; EF5 takes the LON "
                               "from memory that it never set")
        lon, lat = gauge.lon, gauge.lat
        if basic.projection == "laea":
            lon, lat = _project(lon, lat)
        column, row, inside = t.grid.at(lon, lat)
        if not inside:
            return None
        column, row = int(column), int(row)
    else:
        if gauge.column is None:
            raise InputProblem(f"gauge {gauge.name} has a CELLY without a CELLX; EF5 takes the "
                               "CELLX from memory that it never set")
        column, row = gauge.column, gauge.row
        lat = t.grid.corner(column, row)[1]
    rows, columns = t.fam.shape
    if not (0 <= row < rows and 0 <= column < columns):
        return column, row
    if gauge.area is not None:
        column, row = _nearest_area(t, basic, gauge, column, row, lat)
    return column, row


def carve(t: Terrain, basic: Basic, gauges: list[Gauge],
          provided: Callable[[Gauge], bool]) -> Carved:
    """``CarveBasin`` (BasicGrids.cpp:638-1113). ``provided`` says whether EF5 has parameters for
    a gauge that lies above no other. Gauges with the same flow accumulation stay in the order of
    the control file here, and EF5 leaves it to ``std::sort`` (826)."""
    rows, columns = t.fam.shape
    out = Carved([], [], [], np.full(rows * columns, -1, "i4"), {})
    for gauge in gauges:
        place = _place(t, basic, gauge)
        if place is None:
            out.outside.append(gauge)
            continue
        column, row = place
        if not (0 <= row < rows and 0 <= column < columns):
            out.trouble, out.where = "off the grid", gauge
            return out
        with np.errstate(invalid="ignore"):
            amount = t.fam[row, column]
            amount = int(amount) if abs(amount) < 2**63 else -(2**63)  # not so for nan
        out.gauges.append(Placed(gauge, row * columns + column, amount))
    out.gauges.sort(key=lambda p: -p.accumulation)
    seen: dict[int, Placed] = {}
    for p in out.gauges:  # of two gauges at one place EF5 keeps the first
        seen.setdefault(p.cell, p)
    out.gauges = [p for p in out.gauges if seen[p.cell] is p]
    if not out.gauges:
        out.trouble, out.where = "off the grid", gauges[0]
        return out

    down, closed = t.down, np.array([not p.gauge.upstream for p in out.gauges])
    next_gauge = _next_gauge(down, [p.cell for p in out.gauges])
    # EF5 goes against the directions; the gauges make a tree of which each one is a branch
    inside: list[list[int]] = [[] for _ in out.gauges]  # the next gauges upstream
    for k, p in enumerate(out.gauges):
        below = int(next_gauge[down[p.cell]]) if down[p.cell] >= 0 else -1
        if below >= 0 and not closed[below]:
            inside[below].append(k)
    cells = np.bincount(next_gauge[next_gauge >= 0], minlength=len(out.gauges))
    cells[closed] = 1  # the one of the gauge itself

    count = room = 0
    met = np.zeros(len(out.gauges), bool)
    for start, placed in enumerate(out.gauges):
        if met[start]:
            continue
        if not provided(placed.gauge):
            out.trouble, out.where = "parameters", placed.gauge
            break
        room += placed.accumulation + (not basic.counts_itself)
        if not t.has_value(placed.cell):
            out.trouble, out.where = "no data", placed.gauge
            out.crashes = room <= count  # there is no room for the cell of the gauge itself
            break
        out.above.setdefault(placed, None)
        found, waiting = [], [start]
        while waiting:
            k = waiting.pop()
            found.append(k)
            for above in inside[k]:
                out.above.setdefault(out.gauges[above], out.gauges[k])
                if above == start:  # EF5 goes round until it leaves its memory
                    out.trouble, out.where, out.crashes = "loop", placed.gauge, True
                else:
                    waiting.append(above)
        met[found] = True
        n = int(cells[found].sum())
        count += n
        out.walks.append(Walk(placed, n, count, room, [out.gauges[k] for k in found if closed[k]]))
        if out.trouble:
            break
    computed = np.append(met & ~closed, False)[next_gauge]
    out.owner[computed] = next_gauge[computed]
    for k in np.flatnonzero(met & closed):
        out.owner[out.gauges[k].cell] = k
    return out


def _next_gauge(down: np.ndarray, at: list[int]) -> np.ndarray:
    """For each cell the place in ``at`` of the first of these cells on its way, itself included,
    or -1."""
    place = np.full(len(down), -1, "i4")
    place[at] = np.arange(len(at))
    way = np.where((down >= 0) & (place < 0), down, np.arange(len(down)))
    for _ in range(max(1, len(down) - 1).bit_length()):
        further = way[way]
        if (further == way).all():
            break
        way = further
    return place[way]


def ways_to(down: np.ndarray, cell: int) -> np.ndarray:
    """The cells from which the way leads to a cell, itself first, and each one behind the one that
    it leads to. The way must not lead back to the cell."""
    sources = np.flatnonzero(down >= 0)
    sources = sources[np.argsort(down[sources], kind="stable")]
    many = np.bincount(down[sources], minlength=len(down))
    begin = np.cumsum(many) - many
    front, found = np.array([cell]), []
    while len(front):
        found.append(front)
        each = many[front]
        offset = np.repeat(begin[front] - (np.cumsum(each) - each), each)
        front = sources[offset + np.arange(len(offset))]
    return np.concatenate(found)


# ------------------------------------------------------------------- what they mean
@dataclass(frozen=True)
class Fit:
    """How well a coding fits the flow accumulation: the drainage area has to grow from each cell
    to the next one, whatever unit it is in."""

    knows: bool  # every code but 0
    grows: float  # share of the steps; nan if there are none


def fits(dem: Grid, ddm: Grid, fam: Grid, names: Iterable[str] = CODINGS) -> dict[str, Fit]:
    there = dem.there & ddm.there & fam.there
    area = np.abs(fam.data.ravel())  # as in Terrain.least
    out = {}
    for name in names:
        coding = CODINGS[name]
        codes = np.where(there, ddm.data, np.nan)
        if name == "GRASS":  # with a minus where the water leaves the map
            codes = np.abs(codes)
        knows = bool(np.isin(codes[there], [0, *coding]).all())
        to = next_cells(codes, coding)
        steps = np.flatnonzero(to >= 0)
        steps = steps[there.ravel()[to[steps]]]
        grows = float((area[to[steps]] > area[steps]).mean()) if len(steps) else math.nan
        out[name] = Fit(knows, grows)
    return out


def ends(down: np.ndarray) -> np.ndarray:
    """For each cell the last one on its way. Cells whose way leads into a loop get a cell of that
    loop, always the same one."""
    way = np.where(down >= 0, down, np.arange(len(down)))
    for _ in range(max(1, len(down) - 1).bit_length()):
        further = way[way]
        if (further == way).all():
            break
        way = further
    # those still under way after more steps than there are cells go round and round
    name = np.arange(len(down))
    for cell in np.unique(way[down[way] >= 0]).tolist():
        if name[cell] == cell:
            loop = [cell]
            while down[loop[-1]] != cell:
                loop.append(int(down[loop[-1]]))
            name[loop] = min(loop)
    return name[way]
