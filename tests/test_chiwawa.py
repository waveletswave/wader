"""Conformance on the PNNL Chiwawa reference case (needs cases/chiwawa/fetch.py)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import scan_date
from wader.models.dhsvm.flow import dead_ends, flow_directions
from wader.models.dhsvm.forcing import parse_records
from wader.models.dhsvm.io import rewrite_network
from wader.models.dhsvm.maps import state_files
from wader.models.dhsvm.mutate import MUTATIONS, mutate_case
from wader.models.dhsvm.states import SOIL, soil_table

pytestmark = pytest.mark.case_data
TOPOLOGY = ("DHSVM-NET-004", "DHSVM-NET-005", "DHSVM-NET-006")
FILES = ("DHSVM-MAP-001", "DHSVM-NET-001", "DHSVM-NET-003", "DHSVM-NET-007", "DHSVM-NET-010",
         "DHSVM-NET-012")
OLD_ENTRY = ("CONSTANTS", "Precipitation Multiplier")
STATES = ("OUTPUT", "Initial State Directory")


def by_id(report):
    return {r.rule.id: r for r in report.results}


def test_original_network_passes_topology_rules(chiwawa_input, chiwawa_workdir):
    report = dhsvm.check(chiwawa_input, chiwawa_workdir)
    res = by_id(report)
    for rid in TOPOLOGY:
        assert res[rid].outcome == Outcome.PASS, report.to_text()
    assert res["DHSVM-NET-004"].metrics["links"] == 493
    [outlet] = res["DHSVM-NET-006"].metrics["outlets"]
    assert outlet["segment"] == 494 and outlet["distance_cells"] == 0.0
    assert outlet["direct_inflows"] == 2 and outlet["share_of_channel_length"] == 1.0
    # As distributed, the case fails six rules: its outlet is written as -1 (a warning), some
    # of its water reaches no channel (a warning), DHSVM does not look up one of its entries (a
    # warning), its forcing comes three hours late (an error), its soil state has negative water
    # contents (an error), and its output directory does not exist (an error). All are tested below.
    failing = {r.rule.id for r in report.results if r.outcome != Outcome.PASS}
    assert failing == {"DHSVM-CFG-001", "DHSVM-CFG-003", "DHSVM-NET-013", "DHSVM-NET-014",
                       "DHSVM-RUN-002", "DHSVM-STA-003"}
    assert report.exit_code() == 1


def test_original_case_passes_the_file_rules(chiwawa_input, chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    for rid in FILES:
        assert res[rid].outcome == Outcome.PASS and not res[rid].findings, res[rid].summary
    assert res["DHSVM-NET-001"].metrics["segments"] == 494
    assert res["DHSVM-NET-003"].metrics["outlets"] == 1
    assert res["DHSVM-NET-007"].metrics["records"] == 4566
    channel = res["DHSVM-NET-012"].metrics
    assert channel["channel_cells"] == 4073 and channel["max_share_of_cell"] < 0.02
    classes = res["DHSVM-NET-010"].metrics
    assert (classes["classes"], classes["classes_used"]) == (18, 14)
    assert classes["bank_height_m"] == [0.4, 2.508] and classes["manning_n"] == [0.03, 0.0506]
    # DEM, mask, soil type, soil depth, vegetation type, sky view, and one shading file
    # for each of the 12 months of the run (8 three-hourly data sets of 1 byte per cell)
    sizes = {f["map"]: f["bytes"] for f in res["DHSVM-MAP-001"].metrics["files"]}
    assert len(sizes) == 18 and sizes["DEM"] == 425 * 300 * 4
    assert sizes["shading, month 01"] == 425 * 300 * 8


def test_canopy_gap_map_is_too_short_once_dhsvm_reads_it(chiwawa_input, chiwawa_workdir,
                                                        tmp_path):
    # The shipped INPUT has Canopy Gapping = FALSE, so CanopyGap.bin (1 byte per cell) is
    # never read. DHSVM reads that map as 4-byte floats (VarID.c:67-69).
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    case.config.with_value("OPTIONS", "Canopy Gapping", "TRUE").write(tmp_path / "INPUT")
    res = dhsvm.check(tmp_path / "INPUT", chiwawa_workdir, rules=["MAP-001"]).results[0]
    [f] = res.findings
    assert f.where["map"] == "canopy gap" and f.level == "L0"
    assert f.values == {"bytes": 127500, "expected_bytes": 510000}


def test_original_outlet_written_as_minus_one_is_reported(chiwawa_input, chiwawa_workdir):
    res = dhsvm.check(chiwawa_input, chiwawa_workdir, rules=["NET-013"]).results[0]
    assert res.outcome == Outcome.FAIL
    [f] = [f for f in res.findings if f.severity == Severity.WARNING]
    assert f.where["segment"] == 494
    assert f.values == {"written": -1, "read_as": 1, "dropped": True}


def earlier_forcing(case: DhsvmCase, folder: Path, hours: int = 3) -> str:
    """Copies of the forcing files with earlier stamps: the folder, as Met File Path."""
    folder.mkdir()
    for s in case.forcing.used:
        records = [line.split(maxsplit=1) for line in s.path.read_text().splitlines()]
        (folder / s.path.name).write_text("".join(
            f"{scan_date(date) - timedelta(hours=hours):%m/%d/%Y-%H} {numbers}\n"
            for date, numbers in records))
    return f"{folder}/"


def soil_put_right(case: DhsvmCase, folder: Path) -> str:
    """The states of the case, as Initial State Directory, with a soil state that DHSVM starts from
    as it is: field capacity below the roots where that lacks water, no more than the pores
    hold, and nothing on the ground."""
    folder.mkdir()
    for path in case.start_path(case.state_prefix).glob("*.State.10.01.1970.00.00.00*"):
        (folder / path.name).symlink_to(path.resolve())
    [spec] = [s for s in state_files(case) if s.label == SOIL]
    sets = np.fromfile(spec.path, "<f4").reshape(spec.layers, *case.mask.shape)
    soil, water = soil_table(case), sets[:4, case.mask]
    pores = np.concatenate([soil.porosity, soil.lowest(soil.porosity)[None]])
    water[3] = np.maximum(water[3], soil.lowest(soil.field_capacity))
    sets[:4, case.mask], sets[-1] = np.minimum(water, pores), 0
    (folder / spec.path.name).unlink()
    sets.tofile(folder / spec.path.name)
    return f"{folder}/"


def test_the_case_put_right_passes_every_rule(chiwawa_input, chiwawa_workdir, short_tmp):
    """With the outlet written as 0, an output directory that exists, the forcing three hours
    earlier, without the entry of an older DHSVM, with a soil state that the soil can hold, and with
    six more stream map records, one in each of the places where water ends that reaches no
    channel."""
    tmp_path = short_tmp  # DHSVM has room for 78 characters of the output directory
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    net = case.network
    fixed = tmp_path / "stream.network.dat"
    fixed.write_text(rewrite_network(net, net.intended_downstream(),
                                     {s.id: s.order for s in net.segments},
                                     outlet_sentinel="0"))
    (tmp_path / "output").mkdir()
    cfg = case.config.with_value("ROUTING", "Stream Network File", str(fixed))
    cfg = cfg.with_value("OUTPUT", "Output Directory", f"{tmp_path}/output/")
    cfg = cfg.with_value("METEOROLOGY", "Met File Path", earlier_forcing(case, tmp_path / "met"))
    cfg = cfg.with_value(*STATES, soil_put_right(case, tmp_path / "state"))
    cfg = cfg.without(*OLD_ENTRY)
    cfg.write(tmp_path / "INPUT.outlet0")
    report = dhsvm.check(tmp_path / "INPUT.outlet0", chiwawa_workdir)
    failing = {r.rule.id: r for r in report.results if r.outcome != Outcome.PASS}
    assert set(failing) == {"DHSVM-NET-014"}, report.to_text()

    # each new record belongs to the segment of the nearest channel cell
    sm = case.stream_map
    lines = list(sm.lines)
    for place in failing["DHSVM-NET-014"].metrics["places"]:
        row, col = place["row"], place["column"]
        k = int(((sm.row - row) ** 2 + (sm.col - col) ** 2).argmin())
        cut = min(sm.cut_height[k], 0.95 * case.soil_depth[row, col])
        lines.append(f"{col} {row} {sm.segment[k]} 90.0 {cut:.4f} {sm.cut_width[k]:.4f} 180")
    more = tmp_path / "stream.map.dat"
    more.write_text("\n".join(lines) + "\n")
    cfg.with_value("ROUTING", "Stream Map File", str(more)).write(tmp_path / "INPUT.drained")
    report = dhsvm.check(tmp_path / "INPUT.drained", chiwawa_workdir)
    assert {r.outcome for r in report.results} == {Outcome.PASS}, report.to_text()


def test_the_input_has_an_entry_of_an_older_dhsvm(chiwawa_input, chiwawa_workdir, tmp_path):
    """CFG-003 finds a real problem in the reference case: DHSVM has not looked up `Precipitation
    Multiplier` since October 2018, and its INPUT sets it to 0.00015. DHSVM takes 0 instead
    (tests/test_dhsvm_input.py::test_an_entry_of_an_older_dhsvm_has_no_effect)."""
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))["DHSVM-CFG-003"]
    old, *others = res.findings
    assert old.severity == Severity.WARNING and old.where["lines"] == [105]
    assert "Its name is Precipitation Multiplier Map now; DHSVM takes 0 without a message" \
        in old.message
    # the others are of no matter: four entries that ask for nothing, and the sky view map
    assert [f.severity for f in others] == [Severity.INFO] * 5
    assert [f.where["entry"] for f in others] == [
        "[OPTIONS] Overland Routing", "[SOILS] Residual Water Content 1", "[SOILS] Mannings N 1",
        "[VEGETATION] Canopy Gap Diameter 1", "[OPTIONS] Skyview Data Path"]
    config = DhsvmCase(chiwawa_input, chiwawa_workdir).config
    config.without(*OLD_ENTRY).write(tmp_path / "INPUT")
    res = dhsvm.check(tmp_path / "INPUT", chiwawa_workdir, rules=["CFG-003"]).results[0]
    assert res.outcome == Outcome.PASS and len(res.findings) == 5


def test_original_case_passes_the_other_rules_on_the_input(chiwawa_input, chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    for rid in ("DHSVM-CFG-004", "DHSVM-CFG-005", "DHSVM-RUN-001", "DHSVM-RUN-003",
                "DHSVM-RUN-004"):
        assert res[rid].outcome == Outcome.PASS and not res[rid].findings, res[rid].summary
    assert res["DHSVM-CFG-004"].metrics["on"] == ["Gridded Met Data", "Shading",
                                                  "Variable Light Transmittance"]
    snow = res["DHSVM-CFG-005"].metrics
    assert (snow["Snow Roughness"], snow["Snow Water Capacity"]) == (0.03, 0.06)
    assert snow["Rain LAI Multiplier"] == 0.0001 and snow["Albedo Melting Min"] == 0.3
    assert "Fresh Snow Albedo" not in snow  # DHSVM takes its 0.85


def test_the_forcing_of_the_case_is_three_hours_late(chiwawa_input, chiwawa_workdir, tmp_path):
    """CFG-001 finds a real problem in the reference case: the stamps of its forcing mark the end
    of three hours, and DHSVM takes them for the start."""
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    res = dhsvm.check(chiwawa_input, chiwawa_workdir, rules=["CFG-001"]).results[0]
    [f] = res.findings
    assert (f.severity, f.level) == (Severity.ERROR, "L1")
    assert "comes 3 hours 17 minutes later than the sun over the basin" in f.message
    assert "They agree to 17 minutes if the stamps mark the end of 3 hours" in f.message
    assert res.metrics["late_hours"] == pytest.approx(3.29, abs=0.01)
    assert res.metrics["dark_share"] == pytest.approx(0.053, abs=0.001)

    # What the light itself says, without the rule: as DHSVM reads the stamps, half of the
    # shortwave comes in steps in which it is more than the sun gives above the atmosphere.
    station = case.forcing.used[0]
    times, numbers, _, _ = parse_records(station.path.read_bytes(), 6)
    light = numbers[: case.forcing.steps.count, 3].astype(float)
    assert light[light > case.forcing.sun.top].sum() / light.sum() == pytest.approx(0.5, abs=0.1)
    # And the files come from daily numbers. Wind and rain are the same in eight records in a row,
    # from the stamp 03 to the stamp 00 of the next day: a day from 0 to 24 h by the end of steps.
    for column in (1, 5):
        same = {}
        for first in range(8):
            days = numbers[first:, column][: (len(numbers) - first) // 8 * 8].reshape(-1, 8)
            days = days[days.max(axis=1) > 0]
            same[first * 3] = (np.ptp(days, axis=1) < 1e-6).mean()
        assert same.pop(3) == 1 and max(same.values()) < 0.02

    path = case.config.with_value("METEOROLOGY", "Met File Path",
                                  earlier_forcing(case, tmp_path / "met")).write(tmp_path / "IN")
    res = dhsvm.check(path, chiwawa_workdir, rules=["CFG-001"]).results[0]
    assert res.outcome == Outcome.PASS and res.metrics["dark_share"] < 0.001
    assert res.metrics["late_hours"] == pytest.approx(0.29, abs=0.01)


def test_some_water_of_the_original_case_reaches_no_channel(chiwawa_input, chiwawa_workdir,
                                                            tmp_path):
    """NET-014 finds a real problem in the reference case. It is small, so it is a warning."""
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    res = dhsvm.check(chiwawa_input, chiwawa_workdir, rules=["NET-014"]).results[0]
    assert res.outcome == Outcome.FAIL
    assert {f.severity for f in res.findings} == {Severity.WARNING}
    m = res.metrics
    assert (m["routing_neighbours"], m["basin_cells"], m["channel_cells"]) == (8, 55046, 4073)
    assert m["share_of_water"] * m["basin_cells"] == pytest.approx(147)
    assert [(p["water_of_cells"], p["cells"]) for p in m["places"]] == [
        (52, 2), (39, 2), (21, 2), (12, 2), (12, 3), (11, 2)]
    # one hole in a hillside takes the water of 95 cells more
    mutated, _ = mutate_case(case, "pit-in-dem", tmp_path / "mut")
    m = dhsvm.check(mutated, chiwawa_workdir, rules=["NET-014"]).results[0].metrics
    assert m["share_of_water"] * m["basin_cells"] == pytest.approx(242)
    assert m["places"][0]["water_of_cells"] == 95 and m["n_places"] == 7


def test_the_state_of_the_case_shows_the_dead_ends(chiwawa_input, chiwawa_workdir, tmp_path):
    """The soil state that comes with the case has 57.9 mm of water on the ground. All but a
    thousandth of it stands in the 34 cells in which NET-014 says that water ends with four
    routing neighbours, DHSVM's default. The INPUT of the case asks for eight."""
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    [soil] = [s for s in state_files(case) if s.path.name.startswith("Soil.State")]
    shape = (soil.layers, case.grid.nrows, case.grid.ncols)
    water = np.fromfile(soil.path, dtype="<f4").reshape(shape)[-1]  # the last data set
    assert 1000 * water[case.mask].mean() == pytest.approx(57.87, abs=0.01)
    standing = water[case.mask] > 0.1
    assert standing.sum() == 34 and water[case.mask].max() == pytest.approx(433.1, abs=0.1)
    assert water[case.mask][standing].sum() > 0.999 * water[case.mask].sum()

    channel = np.zeros(case.mask.shape, dtype=bool)
    channel[case.stream_map.row, case.stream_map.col] = True
    for neighbours, cells, same in ((4, 34, True), (8, 13, False)):
        ways = flow_directions(case.dem, case.mask_values, 0, 90.0, neighbours)
        ends = np.zeros(len(ways.cells), dtype=bool)
        ends[np.concatenate([e.cells for e in dead_ends(ways, channel[case.mask])])] = True
        assert ends.sum() == cells and (ends == standing).all() == same
    path = case.config.with_value("OPTIONS", "Routing Neighbors", "4").write(tmp_path / "INPUT")
    m = dhsvm.check(path, chiwawa_workdir, rules=["NET-014"]).results[0].metrics
    assert (m["routing_neighbours"], m["n_places"]) == (4, 8)
    assert m["share_of_water"] == pytest.approx(0.0087, abs=1e-4)
    # so with four STA-003 has nothing to say about it, and with eight nearly all of it runs off
    for inp, runs in ((path, 0.01), (chiwawa_input, 53.0)):
        res = dhsvm.check(inp, chiwawa_workdir, rules=["STA-003"]).results[0]
        assert res.metrics["ground_water_mm"] == pytest.approx(57.87, abs=0.01)
        assert res.metrics["ground_water_that_runs_off_mm"] == pytest.approx(runs, abs=0.05)
        assert any("have a way to a channel" in f.message for f in res.findings) == (runs > 1)


def test_the_soil_state_of_the_case(chiwawa_input, chiwawa_workdir):
    """What STA-003 finds in PNNL's state; tests/test_dhsvm_states.py has what DHSVM makes of it."""
    [res] = dhsvm.check(chiwawa_input, chiwawa_workdir, rules=["STA-003"]).results
    negative, full, lacking, ground = res.findings
    assert (negative.severity, negative.where["n_cells"]) == (Severity.ERROR, 3130)
    assert "down to -548 m3/m3 below the roots" in negative.message
    assert (full.severity, full.where["n_cells"]) == (Severity.WARNING, 941)
    assert "up to 0.515 m3/m3 in root zone 1, where the porosity is 0.47" in full.message
    assert (lacking.severity, lacking.where["n_cells"]) == (Severity.WARNING, 12110)
    assert ground.severity == Severity.WARNING and ground.where["cells"] == [[312, 190]]
    got = [res.metrics[k] for k in ("soil_water_mm", "dropped_mm", "lacking_below_the_roots_mm",
                                    "added_to_the_roots_mm")]
    assert got == pytest.approx([258.14, 0.119, 19.63, 0.527], abs=0.006)


def test_original_case_passes_the_snow_and_canopy_rule(chiwawa_input, chiwawa_workdir):
    [res] = dhsvm.check(chiwawa_input, chiwawa_workdir, rules=["STA-004"]).results
    [note] = res.findings  # a state that was written with another vegetation map
    assert res.outcome == Outcome.PASS and note.severity == Severity.INFO
    assert note.where["n_cells"] == 12207 and "another vegetation" in note.message
    m = res.metrics
    assert m["cells_with_snow"] == 3224 and m["snow_water_mm"] == pytest.approx(76.65, abs=0.01)
    assert m["canopy_water_mm"] == pytest.approx(0.24, abs=0.001)


def test_original_case_passes_the_class_soil_depth_and_state_rules(chiwawa_input,
                                                                   chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    classes = res["DHSVM-MAP-002"]
    assert classes.outcome == Outcome.PASS and not classes.findings, classes.summary
    # one class each, and both maps hold it outside the basin too
    for kind in ("vegetation", "soil"):
        assert classes.metrics[kind]["basin_cells_by_class"] == {1: 55046}
        assert classes.metrics[kind]["other_cells_by_class"] == {1: 72454}
    soil = res["DHSVM-MAP-003"]
    assert soil.outcome == Outcome.PASS and not soil.findings, soil.summary
    # one vegetation class, root zones of 0.06 + 0.13 + 0.21 m; the shallowest soil is 0.97 m
    [cls] = soil.metrics["classes"]
    assert cls["total_root_depth_m"] == pytest.approx(0.40, abs=1e-6)
    assert soil.metrics["min_margin_m"] == pytest.approx(0.57, abs=1e-3)
    assert soil.metrics["tested_cells"] == soil.metrics["basin_cells"]
    state = res["DHSVM-STA-001"]
    assert state.outcome == Outcome.PASS, state.summary
    # 2 canopy layers and 3 soil layers: 5, 8 and 10 data sets of 425 x 300 floats
    assert [(f["data_sets"], f["bytes"]) for f in state.metrics["files"]] == [
        (n, 425 * 300 * 4 * n) for n in (5, 8, 10)]


def test_original_case_passes_the_soil_rules(chiwawa_input, chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    for rid in ("DHSVM-SOIL-001", "DHSVM-SOIL-002", "DHSVM-SOIL-003", "DHSVM-NET-008"):
        assert res[rid].outcome == Outcome.PASS and not res[rid].findings, res[rid].summary
    table = res["DHSVM-SOIL-001"].metrics
    assert table["classes"] == 1 and table["ranges"]["Porosity"] == pytest.approx([0.47, 0.47])
    assert res["DHSVM-SOIL-002"].metrics == {
        "tested_cells": 55046, "cells_that_do_not_match": 0, "combinations": 1}
    assert res["DHSVM-SOIL-003"].metrics["soil_depth_m"] == pytest.approx([0.97, 1.37, 1.52],
                                                                          abs=0.005)
    # 85% of PNNL's records are cut to 0.95 x soil depth, and none is deeper than the soil
    cuts = res["DHSVM-NET-008"].metrics
    assert (cuts["records"], cuts["deeper_than_soil"]) == (4566, 0)
    assert cuts["median_ratio"] == pytest.approx(0.95, abs=1e-4) and cuts["max_ratio"] < 1


def test_original_case_passes_the_vegetation_rules(chiwawa_input, chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    for k in range(1, 7):
        rule = res[f"DHSVM-VEG-00{k}"]
        assert rule.outcome == Outcome.PASS and not rule.findings, rule.summary
    table = res["DHSVM-VEG-001"].metrics
    assert table["classes"] == 1 and "Radiation Attenuation" not in table["ranges"]
    assert table["ranges"]["Vapor Pressure Deficit"] == [4000, 4000]
    assert res["DHSVM-VEG-002"].metrics["highest"] == {"Overstory": 5, "Understory": 3}
    assert res["DHSVM-VEG-003"].metrics["sums"] == {"Overstory": {1: 1.0},
                                                    "Understory": {1: 1.0}}
    assert res["DHSVM-VEG-006"].metrics == {"reference_height_m": 75, "canopy_heights_m": [2.5]}


def test_original_case_passes_the_weather_rules(chiwawa_input, chiwawa_workdir):
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))
    for rid in ("DHSVM-CFG-002", *(f"DHSVM-MET-00{k}" for k in range(1, 5))):
        assert res[rid].outcome == Outcome.PASS and not res[rid].findings, res[rid].summary
    assert res["DHSVM-CFG-002"].metrics == {"steps": 2921, "step_hours": 3.0}
    assert res["DHSVM-MET-001"].summary == "DHSVM uses 13 points of a grid"
    means = res["DHSVM-MET-002"].metrics["means"]
    assert means["air temperature"] == pytest.approx([-1.55, 5.34], abs=0.01)
    assert means["shortwave"] == pytest.approx([197.0, 219.2], abs=0.1)
    assert res["DHSVM-MET-003"].metrics["temperature_lapse_rate"] == -0.0065
    assert res["DHSVM-MET-004"].metrics["files"] == 13


def test_pnnl_routing_file_for_impervious_area(chiwawa, chiwawa_input, chiwawa_workdir,
                                               tmp_path):
    """The case has a routing file that its INPUT does not name, as it has no impervious
    area. With some, the file passes: it sends every cell's runoff to a channel."""
    routing = chiwawa / "TestCase" / "Chiwawa" / "input" / "surface.routing.txt"
    cfg = DhsvmCase(chiwawa_input, chiwawa_workdir).config
    text = cfg.with_value("VEGETATION", "Impervious Fraction 1", "0.05").text
    anchor = "Number of Vegetation Types"
    (tmp_path / "INPUT").write_text(text.replace(
        anchor, f"Impervious Surface Routing File = {routing}\n{anchor}"), encoding="latin-1")
    res = dhsvm.check(tmp_path / "INPUT", chiwawa_workdir, rules=["VEG-005"]).results[0]
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.metrics == {"basin_cells": 55046, "impervious_cells": 55046}


def test_case_as_distributed_has_no_output_directory(chiwawa, chiwawa_input, chiwawa_workdir):
    """RUN-002 finds a real problem in the reference case: its INPUT names
    TestCase/Chiwawa/output/, which the repository does not contain. DHSVM stops on it
    (tests/test_dhsvm_runs.py::test_chiwawa_as_distributed_has_no_output_directory)."""
    assert not (chiwawa / "TestCase" / "Chiwawa" / "output").exists()
    res = by_id(dhsvm.check(chiwawa_input, chiwawa_workdir))["DHSVM-RUN-002"]
    assert res.outcome == Outcome.FAIL
    (f,) = res.findings
    assert f.level == "L0" and "does not exist" in f.message
    assert "Cannot open file: ../../TestCase/Chiwawa/output/Aggregated.Values" in f.message


def test_run_002_passes_once_the_output_directory_exists(chiwawa_input, chiwawa_workdir,
                                                         tmp_path):
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    (tmp_path / "output").mkdir()
    path = case.config.with_value("OUTPUT", "Output Directory",
                                  f"{tmp_path}/output/").write(tmp_path / "INPUT")
    res = by_id(dhsvm.check(path, chiwawa_workdir))["DHSVM-RUN-002"]
    assert res.outcome == Outcome.PASS and not res.findings


@pytest.mark.parametrize("name", sorted(MUTATIONS.keys() - {
    "negative-outlet", "gap-wider-than-its-cell"}))  # it has the first, and no canopy gaps
def test_mutations_are_caught(chiwawa_input, chiwawa_workdir, short_tmp, name):
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    if name == "meridian-of-utc":  # with the forcing put right, which the rule reports as well
        cfg = case.config.with_value("METEOROLOGY", "Met File Path",
                                     earlier_forcing(case, short_tmp / "met"))
        case = DhsvmCase(cfg.write(short_tmp / "INPUT"), chiwawa_workdir)
        clock = by_id(dhsvm.check(case.input_path, chiwawa_workdir))["DHSVM-CFG-001"]
        assert clock.outcome == Outcome.PASS
    if name == "lai-from-october":  # Chiwawa's leaf area has no season to move
        cfg = case.config.with_value("VEGETATION", "Overstory Monthly LAI 1",
                                     "1 1 1 2 4 5 5 5 4 2 1 1")
        case = DhsvmCase(cfg.write(short_tmp / "INPUT"), chiwawa_workdir)
        season = by_id(dhsvm.check(case.input_path, chiwawa_workdir))["DHSVM-VEG-002"]
        assert season.outcome == Outcome.PASS
    if "soil-state" in name:  # with a state that the soil can hold
        cfg = case.config.with_value(*STATES, soil_put_right(case, short_tmp / "state"))
        case = DhsvmCase(cfg.write(short_tmp / "INPUT"), chiwawa_workdir)
        state = by_id(dhsvm.check(case.input_path, chiwawa_workdir))["DHSVM-STA-003"]
        assert state.outcome == Outcome.PASS
    if name in ("misspelt-entry", "entry-in-wrong-section"):  # without the entry of an older DHSVM
        case = DhsvmCase(case.config.without(*OLD_ENTRY).write(short_tmp / "INPUT"),
                         chiwawa_workdir)
        names = by_id(dhsvm.check(case.input_path, chiwawa_workdir))["DHSVM-CFG-003"]
        assert names.outcome == Outcome.PASS
    mutated, m = mutate_case(case, name, short_tmp / "mut")
    res = by_id(dhsvm.check(mutated, chiwawa_workdir))
    for rid in m.info.targets:
        assert res[rid].outcome == Outcome.FAIL, (rid, res[rid].summary)
    if name == "reverse-network":
        assert res["DHSVM-NET-005"].outcome == Outcome.PASS
        assert res["DHSVM-NET-004"].metrics["uphill"] >= 40
        [outlet] = res["DHSVM-NET-006"].metrics["outlets"]
        assert outlet["distance_cells"] > 400
    if name == "cut-main-stem":
        # the part above the cut is the main one now, 0.9 km from the mouth
        assert res["DHSVM-NET-004"].outcome == res["DHSVM-NET-005"].outcome == Outcome.PASS
        main, mouth = res["DHSVM-NET-006"].metrics["outlets"]
        assert (main["segment"], mouth["segment"]) == (492, 494)
        assert main["share_of_channel_length"] == pytest.approx(0.95, abs=0.005)
        assert main["distance_km"] == pytest.approx(0.88, abs=0.01)
        assert [f.severity for f in res["DHSVM-NET-006"].findings] == [Severity.ERROR,
                                                                       Severity.WARNING]
    if name == "jump":
        assert res["DHSVM-NET-004"].outcome == Outcome.PASS
        assert res["DHSVM-NET-006"].outcome == Outcome.PASS
