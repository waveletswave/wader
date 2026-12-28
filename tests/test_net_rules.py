"""Stream-network rules on the synthetic case: no false alarms, every mutation caught."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import (
    DOWN,
    ORDER,
    PREPARE,
    REPO,
    SEGMENTS,
    make_synthetic_case,
    map_text,
    network_text,
    synthetic_dem,
)

from wader.core import Outcome, Severity, Status, registered_rules
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.mutate import MUTATIONS, mutate_case

RULES = registered_rules("dhsvm")
# the synthetic network has only two headwaters that do not already drain into the outlet,
# so force-wire gives its outlet five direct inflows; on Chiwawa it gives ten, which the
# default limit of seven catches (test_chiwawa.py)
SYNTHETIC_PARAMS = {"force-wire": {"count": 2}}
RULE_PARAMS = {("DHSVM-NET-006", "force-wire"): {"max_direct_inflows": 4}}


def outcomes(report) -> dict[str, Outcome]:
    return {r.rule.id: r.outcome for r in report.results}


def test_clean_case_passes_every_rule(synthetic):
    path, work = synthetic
    report = dhsvm.check(path, work)
    assert set(outcomes(report).values()) == {Outcome.PASS}, report.to_text()
    assert report.exit_code() == 0


@pytest.mark.parametrize(
    ("rule_id", "mutation"),
    [(r.info.id, m) for r in RULES for m in r.info.mutations],
)
def test_rule_catches_its_mutations(synthetic, tmp_path, rule_id, mutation):
    path, work = synthetic
    PREPARE.get(mutation, lambda work: None)(work)
    case = DhsvmCase(path, work)
    mutated_input, _ = mutate_case(case, mutation, tmp_path / "mut",
                                   SYNTHETIC_PARAMS.get(mutation))
    report = dhsvm.check(mutated_input, work, rules=[rule_id],
                         params=RULE_PARAMS.get((rule_id, mutation)))
    assert outcomes(report)[rule_id] == Outcome.FAIL, report.to_text()


def test_every_rule_is_documented():
    assert RULES, "no rules registered"
    for r in RULES:
        info = r.info
        assert info.evidence, f"{info.id} has no evidence"
        assert all(e.source and isinstance(e.status, Status) for e in info.evidence)
        assert info.mutations, f"{info.id} has no mutation test (CLAUDE.md rule 2)"
        assert set(info.mutations) <= set(MUTATIONS), info.id
    for name, (minfo, _) in MUTATIONS.items():
        assert minfo.targets, name


def test_cited_tests_exist():
    """Evidence that cites an experiment as ``tests/file.py::test_name`` must name a test
    that exists, so a ``verified-experiment`` status can always be reproduced."""
    cited = 0
    for r in RULES:
        for e in r.info.evidence:
            file = None
            for path, name in re.findall(r"(tests/\w+\.py)|::(test_\w+)", e.source):
                if path:
                    file = REPO / path
                    assert file.is_file(), f"{r.info.id}: {path} does not exist"
                else:
                    assert file is not None, f"{r.info.id}: {name} cited without a file"
                    assert f"def {name}(" in file.read_text(), f"{r.info.id}: no {name}"
                    cited += 1
            if e.status == Status.VERIFIED_EXPERIMENT:
                assert e.source.strip(), r.info.id
    assert cited >= 15


def test_reverse_network_findings(synthetic, tmp_path):
    path, work = synthetic
    mutated, m = mutate_case(DhsvmCase(path, work), "reverse-network", tmp_path / "mut")
    assert m.downstream == {1: 3, 2: None, 3: 2, 4: 5, 5: 3, 6: 5}
    report = dhsvm.check(mutated, work)
    res = {r.rule.id: r for r in report.results}
    rises = sorted(f.values["rise_m"] for f in res["DHSVM-NET-004"].findings)
    assert rises == [23.0, 28.0]  # E -> C and C -> B now climb
    assert outcomes(report)["DHSVM-NET-005"] == Outcome.PASS  # no jumps were introduced
    [far] = [f for f in res["DHSVM-NET-006"].findings if f.severity == Severity.ERROR]
    assert far.values["distance_cells"] == pytest.approx(12.04, abs=0.01)
    assert report.exit_code() == 1


def test_jump_is_isolated_to_net005(synthetic, tmp_path):
    path, work = synthetic
    mutated, m = mutate_case(DhsvmCase(path, work), "jump", tmp_path / "mut")
    assert m.downstream[2] == 5
    got = outcomes(dhsvm.check(mutated, work))
    assert got["DHSVM-NET-005"] == Outcome.FAIL
    assert got["DHSVM-NET-004"] == Outcome.PASS and got["DHSVM-NET-006"] == Outcome.PASS


def test_tolerance_parameter(synthetic, tmp_path):
    path, work = synthetic
    mutated, _ = mutate_case(DhsvmCase(path, work), "reverse-network", tmp_path / "mut")
    loose = dhsvm.check(mutated, work, rules=["NET-004"], params={"tolerance_m": "50"})
    assert outcomes(loose)["DHSVM-NET-004"] == Outcome.PASS


def test_negative_outlet_naming_no_segment_is_an_error(tmp_path):
    down = dict(DOWN)
    path = make_synthetic_case(tmp_path, down, ORDER, outlet_text="-9")
    res = dhsvm.check(path, tmp_path, rules=["NET-013"]).results[0]
    assert res.outcome == Outcome.FAIL
    assert res.findings[0].severity == Severity.ERROR and res.findings[0].values["read_as"] == 9


@pytest.mark.parametrize("rule", ["NET-004", "NET-005"])
def test_a_network_without_a_link_to_test(tmp_path, rule):
    """Every segment is an outlet; then one of two segments of a link has no record in the map."""
    path = make_synthetic_case(tmp_path, dict.fromkeys(DOWN), ORDER)
    res = dhsvm.check(path, tmp_path, rules=[rule]).results[0]
    assert res.outcome == Outcome.PASS and res.summary == "no segment flows into another one"
    make_synthetic_case(tmp_path, dict.fromkeys(DOWN) | {1: 3}, ORDER)
    stream_map = tmp_path / "input" / "stream.map.dat"
    stream_map.write_text("".join(line for line in stream_map.read_text().splitlines(keepends=True)
                                  if line.split()[2:3] != ["1"]))
    res = dhsvm.check(path, tmp_path, rules=[rule]).results[0]
    assert res.outcome == Outcome.PASS and res.summary == "none of the 1 link could be tested"
    assert res.metrics["links"] == 0 and res.metrics["not_evaluated"] == 1


def test_network_without_an_outlet(tmp_path):
    down = dict(DOWN)
    down[5] = 1  # the outlet drains into a headwater: every segment has a downstream
    path = make_synthetic_case(tmp_path, down, ORDER)
    res = {r.rule.id: r for r in dhsvm.check(path, tmp_path).results}
    # NET-003 owns this error; the outlet-position rule has nothing to evaluate
    assert res["DHSVM-NET-003"].outcome == Outcome.FAIL
    assert any("no segment leaves the network" in f.message
               for f in res["DHSVM-NET-003"].findings)
    assert res["DHSVM-NET-006"].outcome == Outcome.SKIP
    assert "NET-003" in res["DHSVM-NET-006"].summary


# ------------------------------------------------- NET-006: where the network ends
def net006(path, work, **params):
    return dhsvm.check(path, work, rules=["NET-006"], params=params or None).results[0]


def test_the_only_outlet_is_at_the_lowest_edge_cell(synthetic):
    res = net006(*synthetic)
    assert res.outcome == Outcome.PASS and not res.findings
    [outlet] = res.metrics["outlets"]
    assert (outlet["segment"], outlet["share_of_channel_length"]) == (5, 1.0)
    assert outlet["distance_cells"] == 0.0 and outlet["height_above_lowest_m"] == 0.0
    assert res.metrics["lowest_edge_cell"] == [15, 6]


# The main stem ends in cell (8, 6), seven cells above the mouth; segments 5 and 6 are left
# with the mouth and 282.4 of the network's 892.4 m of channel.
TWO_OUTLETS = {1: 3, 2: 3, 3: None, 4: 3, 5: None, 6: 5}


def test_a_main_stem_that_ends_above_the_mouth(tmp_path):
    path = make_synthetic_case(tmp_path, TWO_OUTLETS, {1: 1, 2: 1, 3: 2, 4: 1, 5: 2, 6: 1})
    res = net006(path, tmp_path, max_outlet_distance_m=90)
    error, warning = res.findings
    assert (error.severity, error.where) == (Severity.ERROR, {"segment": 3})
    assert error.values["share_of_channel_length"] == pytest.approx(610 / 892.4)
    assert error.values["distance_cells"] == 7.0 and error.values["distance_km"] == 0.21
    assert error.values["height_above_lowest_m"] == 28.0
    assert "(68.4% of the channel length)" in error.message
    assert "row 15, column 6" in error.message
    assert (warning.severity, warning.where) == (Severity.WARNING, {"segments": [5]})
    assert warning.values["share_of_channel_length"] == pytest.approx(282.4 / 892.4)
    assert [o["segment"] for o in res.metrics["outlets"]] == [3, 5]  # largest share first
    # seven cells of 30 m are within the default limit of 300 m; the second outlet remains
    (f,) = net006(path, tmp_path).findings
    assert f.severity == Severity.WARNING and "1 more outlet(s) drain 31.6%" in f.message
    # an outlet that drains next to nothing is only mentioned
    res = net006(path, tmp_path, max_other_outlets_share=0.4)
    assert res.outcome == Outcome.PASS and [f.severity for f in res.findings] == [Severity.INFO]


def test_only_the_edge_of_the_basin_counts(synthetic):
    path, work = synthetic
    dem = synthetic_dem()
    dem[8, 3] = 50.0  # a pit inside the basin, 50 m below the mouth
    dem.tofile(work / "input" / "dem.bin")
    assert net006(path, work, max_outlet_distance_m=0).outcome == Outcome.PASS
    # the same cell in the edge is a lower way out
    dem[8, 3], dem[8, 0] = 121.0, 50.0
    dem.tofile(work / "input" / "dem.bin")
    (f,) = net006(path, work, max_outlet_distance_m=0).findings
    assert f.severity == Severity.ERROR and "row 8, column 0" in f.message
    assert f.values["distance_cells"] == pytest.approx(37 ** 0.5)  # from (9, 6)


def test_edge_cells_that_are_nearly_as_low_count_as_the_lowest_place(synthetic):
    path, work = synthetic
    dem = synthetic_dem()
    dem[2, 0] = 99.5  # half a metre lower than the mouth, nine cells away
    dem.tofile(work / "input" / "dem.bin")
    assert net006(path, work, max_outlet_distance_m=0).outcome == Outcome.PASS
    res = net006(path, work, max_outlet_distance_m=0, outlet_height_tolerance_m=0.4)
    assert res.outcome == Outcome.FAIL and res.metrics["lowest_edge_cell"] == [2, 0]


def test_a_hole_in_the_mask_and_the_border_of_the_grid_are_edges(synthetic):
    from wader.models.dhsvm.rules.net import _edge_cells

    basin = np.ones((5, 6), dtype=bool)
    edge = _edge_cells(basin)
    assert edge.sum() == 30 - 3 * 4 and not edge[1:-1, 1:-1].any()
    basin[2, 2] = False
    assert _edge_cells(basin)[1:4, 1:4].sum() == 8 and not _edge_cells(basin)[2, 4]


def test_outlet_without_map_cells(synthetic):
    path, work = synthetic
    lines = [ln for ln in map_text().splitlines() if ln.startswith("#") or ln.split()[2] != "5"]
    (work / "input" / "stream.map.dat").write_text("\n".join(lines) + "\n")
    (f,) = net006(path, work).findings
    assert f.severity == Severity.ERROR and "segment 5 has no stream-map cells" in f.message


@pytest.mark.parametrize(("extra", "outcome"), [(4, Outcome.PASS), (5, Outcome.FAIL)])
def test_at_most_seven_segments_drain_into_an_outlet(synthetic, monkeypatch, extra, outcome):
    path, work = synthetic
    more = {7 + k: [(9 + k, 5)] for k in range(extra)}  # one-cell segments beside segment 5
    monkeypatch.setattr("conftest.LENGTH", {**dict.fromkeys(more, 30.0), 1: 120.0, 2: 170.0,
                                            3: 150.0, 4: 170.0, 5: 210.0, 6: 72.4})
    monkeypatch.setattr("conftest.SEGMENTS", {**SEGMENTS, **more})
    down = {**DOWN, **dict.fromkeys(more, 5)}
    (work / "input" / "stream.network.dat").write_text(
        network_text(down, {**ORDER, **dict.fromkeys(more, 1)}))
    (work / "input" / "stream.map.dat").write_text(map_text())
    res = net006(path, work)
    assert res.metrics["outlets"][0]["direct_inflows"] == 3 + extra
    assert res.outcome == outcome, res.summary


def test_missing_file_is_not_evaluated(synthetic):
    path, work = synthetic
    (work / "input" / "dem.bin").unlink()
    report = dhsvm.check(path, work, rules=["NET-004"])
    assert report.results[0].outcome == Outcome.ERROR
    assert report.exit_code() == 2
