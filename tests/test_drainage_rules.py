"""NET-014 on the synthetic case: the water of every basin cell reaches a channel."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import CELL, NCOLS, NROWS, make_synthetic_case, map_text, synthetic_dem

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.mutate import MutationError, mutate_case

BASIN = NROWS * NCOLS - 4  # the corners are outside the mask


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def neighbours(work, line):
    """Put ``line`` in the place of Routing Neighbors = 4."""
    path = work / "INPUT.synthetic"
    text = path.read_text()
    assert text.count("Routing Neighbors    = 4\n") == 1
    path.write_text(text.replace("Routing Neighbors    = 4\n", line))


def check(work, **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=["NET-014"],
                       params=params or None).results[0]


def write_dem(work, dem):
    dem.astype("<f4").tofile(work / "input" / "dem.bin")


@pytest.mark.parametrize(("line", "number"), [
    ("Routing Neighbors = 4\n", 4), ("", 4), ("Routing Neighbors = 8\n", 8)])
def test_a_valley_with_a_channel(work, line, number):
    neighbours(work, line)  # without the entry DHSVM takes 4
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == (f"the water of all {BASIN} basin cells reaches a channel "
                           f"({number} routing neighbours)")
    assert res.metrics["share_of_water"] == 0 and res.metrics["routing_neighbours"] == number


def test_a_pit_in_the_dem(work, tmp_path):
    neighbours(work, "Routing Neighbors = 8\n")
    mutated, m = mutate_case(DhsvmCase(work / "INPUT.synthetic", work), "pit-in-dem",
                             tmp_path / "mut")
    assert m.changes == ["DEM (dem.bin): row 15, column 4 lowered from 106 to 96 m"]
    report = dhsvm.check(mutated, work)
    failing = [r for r in report.results if r.outcome != Outcome.PASS]
    assert [r.rule.id for r in failing] == ["DHSVM-NET-014"], report.to_text()
    (res,) = failing
    (f,) = res.findings
    assert (f.severity, res.rule.level) == (Severity.ERROR, "L1")  # 26 of 188 cells
    assert f.where == {"row": 15, "column": 4, "x": 500000 + 4.5 * CELL, "y": 5000480 - 15.5 * CELL}
    assert f.values == {"water_of_cells": 26, "cells": 2}
    assert "the water of 26 basin cells ends here and stays on the ground. 2 cells pass it to " \
           "each other, and none of them has a channel" in f.message
    assert (f"the water of 26 of {BASIN} basin cells (13.83%) reaches no channel; it ends in 1 "
            "place (8 routing") in res.summary
    # a channel in the hole takes the water: one more record of the nearest segment
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + "4 15 5 30.0 0.5 2.0 180.0\n")
    assert dhsvm.check(mutated, work, rules=["NET-014"]).results[0].outcome == Outcome.PASS


def test_where_the_hole_goes(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    _, m = mutate_case(case, "pit-in-dem", tmp_path / "a", {"row": 10, "column": 1, "depth": 3})
    before = synthetic_dem()
    after = np.fromfile(tmp_path / "a" / "dem.bin", dtype="<f4").reshape(before.shape)
    assert np.argwhere(after != before).tolist() == [[10, 1]]
    assert before[10, 1] - after[10, 1] == 3
    for params, message in (({"row": 0, "column": 0}, "no cell of the basin"),
                            ({"row": 3}, "no cell of the basin"), ({"depth": 0}, "not above 0")):
        with pytest.raises(MutationError, match=message):
            mutate_case(case, "pit-in-dem", tmp_path / "x", params)


def test_a_little_water_is_a_warning(work):
    neighbours(work, "Routing Neighbors = 8\n")
    dem = synthetic_dem()
    dem[7, 0] = 100  # by default a hole of any size at the edge of the basin gets some water
    write_dem(work, dem)
    share = check(work).metrics["share_of_water"]
    assert 0 < share < 0.1
    for limit, severity in ((share * 0.99, Severity.ERROR), (share, Severity.WARNING)):
        assert {f.severity for f in check(work, max_share=limit).findings} == {severity}


def test_level_ground_below_all_around_it(work):
    """A lake without a channel. The first of equal neighbours takes the water, so it runs to
    the south-west, then east along the shore, and goes round in the last three cells."""
    neighbours(work, "Routing Neighbors = 8\n")
    dem = synthetic_dem()
    dem[6:11, 0:4] = 120
    write_dem(work, dem)
    (f,) = check(work).findings
    assert f.where["row"] in (9, 10) and f.where["column"] in (2, 3) and f.values["cells"] == 3
    assert f.values["water_of_cells"] >= 20  # the lake itself, and what runs into it
    # one channel record in one of the three lets all of it out
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + "3 10 5 30.0 0.5 2.0 180.0\n")
    assert check(work).outcome == Outcome.PASS


def test_only_records_in_the_basin_count(work):
    neighbours(work, "Routing Neighbors = 8\n")
    path = work / "input" / "stream.map.dat"
    path.write_text("0 0 5 30.0 0.5 2.0 180.0\n")  # outside the mask: DHSVM never uses it
    res = check(work)
    assert res.outcome == Outcome.SKIP and "DHSVM-NET-007" in res.summary
    path.write_text("0 0 5 30.0 0.5 2.0 180.0\n6 15 5 30.0 0.5 2.0 180.0\n")
    assert check(work).metrics["channel_cells"] == 1


def test_many_places_are_counted(work):
    neighbours(work, "Routing Neighbors = 8\n")
    mask = np.zeros((NROWS, NCOLS), dtype="u1")
    for col in (0, 3, 6, 9):
        mask[::2, col:col + 2] = 1  # 32 pairs of cells, each on its own
    mask.tofile(work / "input" / "mask.bin")
    (work / "input" / "stream.map.dat").write_text("6 14 5 30.0 0.5 2.0 180.0\n")
    res = check(work)
    assert res.metrics["n_places"] == 31 and res.metrics["share_of_water"] == 31 / 32
    assert len(res.findings) == 21 and res.findings[-1].message == "... and 11 more places"


def test_an_outside_value_that_is_not_zero(work):
    """The mask of the synthetic case with 255 outside: DHSVM asks for 0 before it takes a
    neighbour for one outside, so water that runs to the corners leaves the basin."""
    neighbours(work, "Routing Neighbors = 8\n")
    path = work / "INPUT.synthetic"
    path.write_text(path.read_text().replace("Outside Basin Value  = 0",
                                             "Outside Basin Value  = 255"))
    mask = np.fromfile(work / "input" / "mask.bin", dtype="u1")
    np.where(mask == 0, 255, mask).astype("u1").tofile(work / "input" / "mask.bin")
    assert check(work).outcome == Outcome.PASS  # the corners are high
    dem = synthetic_dem()
    dem[-1, 0] = 50
    write_dem(work, dem)
    res = check(work)
    (f,) = res.findings
    assert f.where == {} and f.values["cells"] == 0 and f.values["water_of_cells"] >= 3
    assert "leaves the basin without a channel. Outside it the mask holds 255" in f.message


def test_a_basin_cell_on_its_own(work):
    mask = np.fromfile(work / "input" / "mask.bin", dtype="u1").reshape(NROWS, NCOLS)
    mask[0:3, 0:3] = 0
    mask[0, 0] = 1
    mask.tofile(work / "input" / "mask.bin")
    (f,) = check(work).findings
    assert f.where["row"] == f.where["column"] == 0
    assert "no neighbour in the basin that could take its water; the water of 1 cell" in f.message


def test_what_dhsvm_does_not_accept(work):
    neighbours(work, "Routing Neighbors = 6\n")
    res = check(work)
    assert res.outcome == Outcome.SKIP and "6 is not 4 or 8 (see DHSVM-CFG-004)" in res.summary
    text = (work / "INPUT.synthetic").read_text()
    (work / "INPUT.synthetic").write_text(text.replace("= NETWORK", "= UNIT_HYDROGRAPH"))
    assert check(work).outcome == Outcome.SKIP
