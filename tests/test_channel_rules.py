"""NET-008 and NET-012 on the synthetic case: the depth of the channel against the soil of
its cell, and its area against the area of the cell."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import CELL, NCOLS, NROWS, SEGMENTS, SOIL_DEPTH, make_synthetic_case, map_text

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.mutate import mutate_case

RECORDS = sum(len(cells) for cells in SEGMENTS.values())  # one per cell, 30 m long, 2 m wide


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule="NET-012"):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule]).results[0]


def record(row, col, segment, length, width, cut=0.5):
    return f"{col} {row} {segment} {length} {cut} {width} 180.0\n"


# ------------------------------------------------------------------ NET-008
def test_channels_that_end_in_the_soil(work):
    res = check(work, "NET-008")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.metrics["records"] == RECORDS and res.metrics["max_ratio"] == pytest.approx(1 / 3)
    assert "the median cut is 33% of the soil depth" in res.summary


def test_a_cut_deeper_than_the_soil(work):
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + record(8, 6, 3, 30.0, 2.0, cut=SOIL_DEPTH))
    assert check(work, "NET-008").outcome == Outcome.PASS  # DHSVM keeps a cut as deep as the soil
    path.write_text(map_text() + record(8, 6, 3, 30.0, 2.0, cut=1.5001)
                    + record(9, 6, 5, 30.0, 2.0, cut=4.5))
    res = check(work, "NET-008")
    (f,) = res.findings
    assert (f.severity, res.rule.level) == (Severity.WARNING, "L1")
    n = len(map_text().splitlines())
    assert f.where == {"n_records": 2, "lines": [n + 2, n + 1], "segments": [3, 5]}  # worst first
    assert f.values["max_ratio"] == pytest.approx(3) and f"2 of {RECORDS + 2}" in f.message
    assert f"up to 3 times (line {n + 2}: 4.5 m in 1.5 m of soil)" in f.message


def test_cuts_that_other_rules_report_do_not_count(work):
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + record(0, 0, 1, 30.0, 2.0, cut=9))  # outside the basin
    depth = np.full((NROWS, NCOLS), SOIL_DEPTH, dtype="<f4")
    depth[8, 6], depth[9, 6] = -9999, np.nan  # NET-007 and SOIL-003
    depth.tofile(work / "input" / "soild.bin")
    res = check(work, "NET-008")
    assert res.outcome == Outcome.PASS and res.metrics["deeper_than_soil"] == 0
    depth[:] = -9999
    depth.tofile(work / "input" / "soild.bin")
    res = check(work, "NET-008")
    assert res.outcome == Outcome.SKIP and "SOIL-003" in res.summary


# ------------------------------------------------------------------ NET-012


def test_a_channel_much_smaller_than_its_cell(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.metrics["channel_cells"] == RECORDS and res.metrics["cells_too_large"] == 0
    assert res.metrics["max_share_of_cell"] == pytest.approx(2.0 * CELL / CELL ** 2)
    assert "at most 6.7% of its cell" in res.summary


def test_a_channel_as_large_as_its_cell(work):
    lines = map_text().splitlines(keepends=True)
    other = [ln for ln in lines if ln.split()[:2] != ["6", "8"]]  # the record in (8, 6)
    path = work / "input" / "stream.map.dat"
    path.write_text("".join(other) + record(8, 6, 3, 30.0, 29.99))
    assert check(work).outcome == Outcome.PASS
    path.write_text("".join(other) + record(8, 6, 3, 30.0, 30.0))  # soil on an area of zero
    res = check(work)
    assert res.outcome == Outcome.FAIL
    (f,) = res.findings
    assert (f.severity, res.rule.level) == (Severity.ERROR, "L1")
    assert f.where == {"n_cells": 1, "cells": [[8, 6]], "segments": [3]}
    assert f.values == {"max_share_of_cell": 1.0, "n_segments": 1}
    assert "up to 1.00 times (row 8, column 6: 30.0 m of channel, 30.0 m wide" in f.message


def test_the_records_of_a_cell_are_added_up(work):
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + record(8, 6, 4, 30.0, 14.0) + record(9, 6, 6, 30.0, 40.0))
    (f,) = check(work).findings  # (8, 6): 2 m + 14 m wide, 53%; (9, 6): 2 m + 40 m, 140%
    assert f.where["cells"] == [[9, 6]] and f.where["segments"] == [5, 6]
    assert f.values["max_share_of_cell"] == pytest.approx(42 / 30)
    path.write_text(map_text() + record(8, 6, 4, 30.0, 29.0) + record(9, 6, 6, 30.0, 40.0))
    (f,) = check(work).findings  # the largest comes first
    assert f.where["cells"] == [[9, 6], [8, 6]] and "in 2 of 26 channel cells" in f.message


def test_records_that_dhsvm_does_not_use_do_not_count(work):
    path = work / "input" / "stream.map.dat"
    path.write_text(map_text() + record(0, 0, 1, 30.0, 99.0) + record(99, 0, 1, 30.0, 99.0))
    res = check(work)  # a corner outside the basin mask, and a row outside the grid
    assert res.outcome == Outcome.PASS and res.metrics["channel_cells"] == RECORDS
    path.write_text(record(0, 0, 1, 30.0, 99.0))
    res = check(work)
    assert res.outcome == Outcome.SKIP and "NET-007" in res.summary


def test_wide_channel_mutation_is_caught_by_this_rule_only(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, m = mutate_case(case, "wide-channel", tmp_path / "mut")
    res = {r.rule.id: r for r in dhsvm.check(mutated, work).results}
    assert {i for i, r in res.items() if r.outcome != Outcome.PASS} == {"DHSVM-NET-012"}
    (f,) = res["DHSVM-NET-012"].findings
    # the main stem: outlet 5, then 3 (the most channel above it), then 2 (longer than 1)
    assert f.where["segments"] == [2, 3, 5] and f.where["n_cells"] == 4 + 5 + 7
    assert f.values["max_share_of_cell"] == pytest.approx(1.5, rel=1e-5)
    assert "16 records in 16 cells" in m.changes[0]
    # the limit itself is caught too
    mutated, _ = mutate_case(case, "wide-channel", tmp_path / "one", {"share": 1})
    assert dhsvm.check(mutated, work, rules=["NET-012"]).results[0].outcome == Outcome.FAIL
    mutated, _ = mutate_case(case, "wide-channel", tmp_path / "less", {"share": 0.99})
    assert dhsvm.check(mutated, work, rules=["NET-012"]).results[0].outcome == Outcome.PASS
