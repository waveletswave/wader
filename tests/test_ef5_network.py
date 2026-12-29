"""The cells that EF5 finds upstream of its gauges. The last test lets EF5 look for them."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from ef5_setups import (
    NODATA,
    SMALL,
    Got,
    accumulated,
    at_place,
    change,
    run_ef5,
    small_dem,
    steepest,
    write_tif,
)

from wader.models.ef5.case import Ef5Case
from wader.models.ef5.grids import Grid, read_asc, read_tif, write_asc
from wader.models.ef5.network import CODINGS, ESRI, OWN, ends, fits, next_cells
from wader.models.ef5.parameters import numbers_for


def test_the_codes_of_other_programs():
    """Each coding has eight different directions, and none is another one under a new name."""
    for name, coding in CODINGS.items():
        assert len(set(coding.values())) == 8, name
    assert len({tuple(sorted(c.items())) for c in CODINGS.values()}) == len(CODINGS)
    assert (ESRI[1], ESRI[4], ESRI[64]) == ((0, 1), (1, 0), (-1, 0))  # east, south, north
    assert (OWN[1], OWN[3], OWN[7]) == ((0, 1), (-1, 0), (1, 0))


def test_where_the_ways_end():
    #    0 -> 1 -> 2 (out);  3 -> 4 <-> 5;  6 -> 6 cannot be;  7 -> 8 -> 9 -> 7
    down = np.array([1, 2, -1, 4, 5, 4, 2, 8, 9, 7])
    assert ends(down).tolist() == [2, 2, 2, 4, 4, 4, 2, 7, 7, 7]


def test_a_wrong_coding_does_not_fit_the_drainage_area():
    dem = small_dem()
    ddm = steepest(dem)
    fam = accumulated(ddm)
    fit = fits(*(at_place(a) for a in (dem, ddm, fam)))
    assert fit["ESRI"].knows and fit["ESRI"].grows == 1
    assert {n for n, f in fit.items() if f.knows} == {"ESRI", "WhiteboxTools"}
    assert fit["WhiteboxTools"].grows < 0.6
    # it does not matter in which unit the area is
    assert fits(at_place(dem), at_place(ddm), at_place(np.where(fam > 0, fam * 1e-2, fam)))[
        "ESRI"].grows == 1


# ----------------------------------------------------------------------- random terrains
def terrain(root: Path, rng: np.random.Generator) -> None:
    """A setup on 4 to 12 rows and columns with holes, loops, wrong codes, a flow accumulation that
    is too large or too small, gauges on any cell or beside the grid, and parameters for some of
    them. The parameter IWU is another one for each gauge, and there is no rain."""
    rows, columns = (int(n) for n in rng.integers(4, 13, 2))
    esri, own, laea = rng.random() < 0.5, rng.random() < 0.6, rng.random() < 0.7
    cell, left, top = (100.0, 5e5, 4e6) if laea else (0.01, -100.0, 40.0)
    row, column = np.mgrid[0:rows, 0:columns]
    dem = (100 + 4 * (rows - 1 - row) + 6 * abs(column - columns // 2)
           + rng.random((rows, columns)) * rng.choice([0, 3, 30])).astype("f4")
    hole = np.zeros((rows, columns), bool)
    if rng.random() < 0.6:
        hole[rng.integers(0, rows, 3), rng.integers(0, columns, 3)] = True
    ddm = steepest(np.where(hole, NODATA, dem).astype("f4"))
    if rng.random() < 0.3:  # directions of no terrain, with loops
        some = (rng.random((rows, columns)) < rng.choice([0.02, 0.1, 0.5, 1])) & ~hole
        ddm[some] = rng.choice(list(ESRI), int(some.sum()))
    down = next_cells(np.where(hole, np.nan, ddm), ESRI)
    fam = np.where(hole, 0, 1 if own else 0).astype("f8")
    for start in np.flatnonzero(~hole):
        seen, at = {start}, down[start]
        while at >= 0 and at not in seen and not hole.flat[at]:
            fam.flat[at] += 1
            seen.add(at)
            at = down[at]
    kind = rng.random()
    if kind < 0.08:
        fam *= 0.01
    elif kind < 0.2:
        fam = np.round(fam * rng.uniform(0.8, 1.6, fam.shape), 1)
    if not esri:
        to_own = {code: next(k for k, v in OWN.items() if v == way) for code, way in ESRI.items()}
        ddm = np.vectorize(lambda code: to_own.get(int(code), code))(ddm)
    if rng.random() < 0.1:
        ddm[rng.integers(rows), rng.integers(columns)] = rng.choice([0, 3, 9, -1, 255, 2.9, 0.5])
    order = np.argsort(-np.where(hole, -1, fam).ravel())
    for name, data in (("dem", dem), ("ddm", ddm), ("fam", fam)):
        nodata = np.float32(rng.choice([-9999, -9999, -9999, -1, 0, 1e30, np.nan]))
        data = np.where(hole, nodata, data).astype("f4")
        if rng.random() < 0.25:
            data[rng.integers(rows), rng.integers(columns)] = nodata
        write_tif(root / f"{name}.tif", data, Grid(data, nodata, cell, left, top, 0, 0))

    names, gauges = [f"g{k}" for k in range(rng.integers(1, 7))], ""
    for k, name in enumerate(names):
        most = 1 + rng.random() * (1 if k == 0 else rows * columns / (4 if rng.random() < 0.7
                                                                      else 1))
        r, c = divmod(int(order[int(rng.integers(0, max(1, int(most))))]), columns)
        if rng.random() < 0.02:
            r, c = [(rows, c), (r, columns), (-1, c), (r, -1)][rng.integers(4)]
        gauges += f"[Gauge {name}]\n"
        if not laea and rng.random() < 0.5:
            north = 5 * (rng.random() < 0.05)
            gauges += (f"LAT={top - (r + rng.random()) * cell + north:.6f}\n"
                       f"LON={left + (c + rng.random()) * cell:.6f}\n")
        else:
            gauges += f"CELLX={c}\nCELLY={r}\n"
        if rng.random() < 0.25:
            gauges += f"BASINAREA={rng.uniform(0.01, rows * columns * (0.01 if laea else 1)):.4f}\n"
        gauges += "CONTINUEUPSTREAM=false\n" * (rng.random() < 0.15) + "WANTCO=true\n"

    def some_of(names: list[str]) -> list[str]:
        return [n for n in names if rng.random() < 0.5] or [names[rng.integers(len(names))]]

    crest = "".join(f"GAUGE={n}\nWM=100\nB=1\nIM=0\nKE=1\nFC=1\nIWU={10 + 5 * int(n[1:])}\n"
                    for n in some_of(names))
    wave = "".join(f"GAUGE={n}\nUNDER=1\nLEAKI=0.1\nTH=10\nISU=0\nALPHA=1\nBETA=0.6\nALPHA0=1\n"
                   for n in some_of(names))
    basin = "".join(f"GAUGE={n}\n" for n in rng.permutation(names))
    default = f"DEFAULTPARAMSGAUGE={rng.choice(names)}\n" if rng.random() < 0.8 else ""
    weather = "TYPE=TIF\nUNIT=mm/h\nFREQ=1h\nLOC=.\nNAME=none_YYYYMMDDHH.tif\n"
    (root / "control.txt").write_text(
        f"[Basic]\nDEM=dem.tif\nDDM=ddm.tif\nFAM=fam.tif\nPROJ={'LAEA' if laea else 'GEOGRAPHIC'}\n"
        f"ESRIDDM={str(bool(esri)).lower()}\nSELFFAM={str(bool(own)).lower()}\n"
        f"[PrecipForcing none]\n{weather}[PETForcing none]\n{weather}{gauges}[Basin b]\n{basin}"
        f"[CrestParamSet s]\n{crest}[KWParamSet k]\n{wave}[Task t]\nSTYLE=SIMU\nMODEL=CREST\n"
        "ROUTING=KW\nBASIN=b\nPRECIP=none\nPET=none\nOUTPUT=out/\nPARAM_SET=s\n"
        "ROUTING_PARAM_SET=k\nTIMESTEP=1h\nTIME_BEGIN=2020010100\nTIME_END=2020010101\n"
        f"CO_FILE=out/flow.csv\nOUTPUT_GRIDS=SOILMOISTURE\n{default}[Execute]\nTASK=t\n")
    (root / "out").mkdir()


def differs(root: Path, got: Got) -> tuple[str, str]:
    """What EF5 did, by wader's word for it, and in what the two differ, if they do."""
    case = Ef5Case(root / "control.txt", root)
    [task] = case.tasks
    refused = case.terrain.refused
    if refused:
        code, row, column, _ = refused
        bad = [e for e in got.errors if e.startswith("Bad DDM value")]  # only with ESRIDDM=true
        same = (got.status == 0 and any("invalid values" in e for e in got.errors)
                and all(e.startswith(f"Bad DDM value {code} at ({column}, {row})") for e in bad))
        return "refused code", "" if same else f"{refused} {got.errors}"
    c = case.carved(task)
    crashed = got.status != 0
    if c.trouble == "off the grid" and c.where not in c.outside:
        return c.trouble, ""  # EF5 goes on with what lies in its memory, if it does not crash
    if any(walk.count > walk.room for walk in c.walks):
        return "no room", "" if crashed else "EF5 does not crash"
    if crashed != (c.crashes or c.trouble == "off the grid"):
        return c.trouble, f"status {got.status}"
    said = {"parameters": "lacks a ", "no data": "is located in a no data grid cell"}
    if c.trouble in said and not crashed and not any(
            f'"{c.where.name}"' in e and said[c.trouble] in e for e in got.errors):
        return c.trouble, str(got.errors)
    # where EF5 puts each gauge, also those that BASINAREA moves
    theirs = {name: tuple(map(int, place)) for name, *place in re.findall(
        r"Gauge (\S+) \(\S+, \S+; (\d+), (\d+)\): FAM (-?\d+)", got.log)}
    columns = case.terrain.fam.shape[1]
    if any(theirs[p.gauge.name] != (*divmod(p.cell, columns), p.accumulation) for p in c.gauges):
        return c.trouble, f"places {theirs}"
    walks = [(w.gauge.gauge.name, w.count, w.room) for w in c.walks]
    if got.walked != (walks[:-1] if c.trouble == "loop" else walks):
        return c.trouble, f"{got.walked} {walks}"
    if sorted(re.findall(r"Gauge (\S+) is outside", got.log)) != sorted(g.name for g in c.outside):
        return c.trouble, "gauges outside"
    if c.trouble:
        return c.trouble, ""
    # the soil water at the end shows whose parameters each cell has
    mine, above = np.full(c.owner.shape, np.nan), {p.gauge: q and q.gauge
                                                   for p, q in c.above.items()}
    for k, placed in enumerate(c.gauges):
        if (c.owner == k).any():
            numbers = numbers_for(task.sets["water"], placed.gauge, task.default, above)
            mine[c.owner == k] = numbers["iwu"].value
    [path] = (root / "out").glob("sm.*.tif")
    theirs = np.where(read_tif(path).there, read_tif(path).data, np.nan).ravel()
    same = np.isclose(mine, theirs, atol=0.02, equal_nan=True)
    return "cells", "" if same.all() else f"{int((~same).sum())} cells"


def test_ef5_finds_the_same_cells(ef5_bin, tmp_path):
    """300 random terrains, with all that can go wrong. EF5 finds the same cells, in the same
    number, gives each one the parameters of the same gauge, and stops or crashes where wader says
    so. 35,000 more have been compared by hand."""
    seen: dict[str, int] = {}
    for k in range(300):
        root = tmp_path / str(k)
        root.mkdir()
        terrain(root, np.random.default_rng([2026, k]))
        what, how = differs(root, run_ef5(ef5_bin, root))
        assert not how, f"{k}: {what}: {how}"
        seen[what] = seen.get(what, 0) + 1
    assert seen["cells"] > 60 and {"refused code", "loop", "parameters", "no data", "no room",
                                   "off the grid"} <= seen.keys(), seen


@pytest.mark.parametrize("missing, own, crashes", [
    (-9999, True, True), (-1, False, True), (0, True, True), (0, False, False),
    (255, True, False)])
def test_a_gauge_on_a_cell_without_data(ef5_bin, small_ef5, missing, own, crashes):
    """EF5 makes room for as many cells as the missing value says. It crashes if that is none, or
    less; otherwise it logs an error and has no flow at all."""
    work = small_ef5.parent
    grid = read_asc(work / "fam.asc")
    data = np.where(grid.there, grid.data, missing).astype("f4")
    data[11, 5] = missing
    write_asc(work / "fam.asc", data, Grid(data, np.float32(missing), grid.cell, grid.left,
                                           grid.top, grid.bottom, grid.right))
    text = change(SMALL, SELFFAM=str(own).lower())
    small_ef5.write_text(text.replace("GAUGE=outlet\nGAUGE=inner\n", "GAUGE=outlet\n"))
    case = Ef5Case(small_ef5, work)
    carved = case.carved(case.tasks[0])
    assert (carved.trouble, carved.crashes) == ("no data", crashes)
    got = run_ef5(ef5_bin, work)
    assert (got.status != 0) == crashes
    if not crashes:
        assert 'Gauge "outlet" is located in a no data grid cell!' in got.errors
        assert set(got.flow["outlet"]) == {0}
