"""MAP rules on the synthetic case: which binary maps DHSVM reads and how many bytes
(MAP-001), class values (MAP-002), and soil depth against root depth (MAP-003)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import INPUT_TEMPLATE, NCOLS, NROWS, ROOT_DEPTH, make_synthetic_case

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.maps import _shadow_layers, expected_maps, max_soil_layers
from wader.models.dhsvm.mutate import mutate_case

CELLS = NROWS * NCOLS


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=["MAP-001"]).results[0]


def set_input(work, *replacements, add=""):
    text = INPUT_TEMPLATE
    for old, new in replacements:
        assert old in text, old
        text = text.replace(old, new)
    (work / "INPUT.synthetic").write_text(text.replace("[End]\n", add + "[End]\n"))


def test_clean_case(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    files = {f["map"]: f for f in res.metrics["files"]}
    assert list(files) == ["DEM", "basin mask", "soil type", "soil depth", "vegetation type"]
    assert files["DEM"]["expected_bytes"] == files["DEM"]["bytes"] == CELLS * 4
    assert files["basin mask"]["expected_bytes"] == CELLS
    assert files["DEM"]["entry"] == "[TERRAIN] DEM File"
    assert "VarID.c:51-53" in files["DEM"]["source"]


def test_short_long_and_missing_files(work):
    inp = work / "input"
    np.zeros(CELLS - 1, dtype="u1").tofile(inp / "mask.bin")  # one byte short
    np.zeros(CELLS, dtype="<f8").tofile(inp / "soild.bin")  # 8-byte floats
    np.zeros(CELLS + 5, dtype="u1").tofile(inp / "soil.bin")  # five stray bytes
    (inp / "veg.bin").unlink()
    res = check(work)
    assert res.outcome == Outcome.FAIL
    found = {f.where["map"]: f for f in res.findings}
    assert set(found) == {"basin mask", "soil depth", "soil type", "vegetation type"}
    assert all(f.severity == Severity.ERROR for f in found.values())
    assert found["basin mask"].level == "L0" and "exit 2" in found["basin mask"].message
    assert found["vegetation type"].level == "L0" and "exit 3" in found["vegetation type"].message
    assert found["soil depth"].level == "L1" and "8-byte floats" in found["soil depth"].message
    assert found["soil type"].level == "L1"
    assert "another grid size or number type" in found["soil type"].message
    assert res.metrics["missing"] == res.metrics["too_short"] == 1
    assert res.metrics["too_long"] == 2


def test_optional_and_layered_maps(work):
    inp = work / "input"
    np.zeros(CELLS * 12, dtype="<f4").tofile(inp / "lai.bin")  # 12 monthly data sets
    np.zeros(CELLS * 2, dtype="<f4").tofile(inp / "porosity.bin")  # 2 layers, 3 are read
    np.zeros(CELLS, dtype="u1").tofile(inp / "gap.bin")  # 1 byte per cell, a float is read
    np.zeros(CELLS, dtype="<f4").tofile(inp / "ts.bin")
    set_input(
        work,
        ("Canopy Gapping       = FALSE", "Canopy Gapping       = TRUE"),
        ("Snow Threshold       = 0.5", "Snow Threshold       = input/ts.bin"),
        ("Vegetation Map File  = input/veg.bin",
         "Vegetation Map File  = input/veg.bin\n"
         "Vegetation LAI Map File = input/lai.bin\n"
         "Vegetation FC Map File = none\n"
         "Canopy Gap Map File  = input/gap.bin"),
        ("Soil Depth File      = input/soild.bin",
         "Soil Depth File      = input/soild.bin\nSoil Porosity Map File = input/porosity.bin"),
    )
    case = DhsvmCase(work / "INPUT.synthetic", work)
    assert max_soil_layers(case) == 3
    specs = {s.label: s for s in expected_maps(case)}
    assert specs["vegetation LAI"].layers == 12 and specs["soil porosity"].layers == 3
    assert "vegetation fractional cover" not in specs and "lateral conductivity" not in specs
    assert specs["snow threshold (snow parameter)"].path == work / "input" / "ts.bin"
    res = check(work)
    found = {f.where["map"]: f for f in res.findings}
    assert set(found) == {"soil porosity", "canopy gap"}
    assert "x 3 data sets" in found["soil porosity"].message
    assert f"{CELLS} bytes, but DHSVM reads {CELLS * 4} bytes" in found["canopy gap"].message


def test_shading_maps_are_read_month_by_month(work):
    shadow = work / "input" / "shadow"
    shadow.mkdir()
    np.ones(CELLS, dtype="<f4").tofile(shadow / "SkyView.bin")
    for month in (11, 12, 1):  # 8 steps per day; the run starts on 11/20 and ends on 2/1
        np.zeros(CELLS * 8, dtype="u1").tofile(shadow / f"Shadow.{month:02d}.bin")
    np.zeros(CELLS * 24, dtype="u1").tofile(shadow / "Shadow.12.bin")  # an hourly file
    set_input(
        work,
        ("Shading              = FALSE",
         "Shading              = TRUE\n"
         "Shading data path    = input/shadow/Shadow\n"
         "Shading data extension = bin\n"
         "Skyview data path    = input/shadow/SkyView.bin"),
        ("Model Start          = 10/01/1970-00", "Model Start          = 11/20/1970-00"),
        ("Model End            = 10/08/1970-00", "Model End            = 02/01/1971-00"),
    )
    case = DhsvmCase(work / "INPUT.synthetic", work)
    labels = [s.label for s in expected_maps(case)]
    assert labels[-5:] == ["sky view", "shading, month 11", "shading, month 12",
                           "shading, month 01", "shading, month 02"]
    res = check(work)
    found = {f.where["map"]: f for f in res.findings}
    assert set(found) == {"shading, month 12", "shading, month 02"}
    # the last time step (02/01, 00:00) is in February, so DHSVM opens that file too
    assert found["shading, month 02"].level == "L0"
    assert "when the run reaches month 02" in found["shading, month 02"].message
    assert found["shading, month 12"].level == "L1"
    assert "holds 24 data sets of that size where DHSVM reads 8" in (
        found["shading, month 12"].message)


def test_shadow_layers_follow_the_time_step():
    # InitNewMonth.c:98-106; above 24 steps per day the index uses integer division
    assert [_shadow_layers(n) for n in (1, 8, 24, 48, 36, 96)] == [1, 8, 24, 24, 36, 24]


def test_inputs_that_are_not_checked_are_named(work):
    set_input(work, ("Gridded Met data     = FALSE",
                     "Gridded Met data     = FALSE\nPRISM                = TRUE\n"
                     "Precipitation lapse rate = MAP"))
    res = check(work)
    assert res.outcome == Outcome.PASS
    [note] = res.findings
    assert note.severity == Severity.INFO
    assert "PRISM" in note.message and "lapse rate map" in note.message


@pytest.mark.parametrize(("value", "outcome", "words"), [
    ("NETCDF", Outcome.ERROR, "map format NETCDF is not supported yet (wader reads BIN only)"),
    ("BYTESWAP", Outcome.SKIP, "cannot use maps in the format BYTESWAP (see DHSVM-CFG-004)"),
    ("GRID", Outcome.SKIP, "'GRID' is not BIN, NETCDF or BYTESWAP (see DHSVM-CFG-004)"),
])
def test_formats_other_than_bin_are_not_evaluated(work, value, outcome, words):
    set_input(work, ("Format               = BIN", f"Format               = {value}"))
    res = check(work)
    assert res.outcome == outcome and words in res.summary


def test_missing_entry_for_a_required_map_is_not_evaluated(work):
    set_input(work, ("Soil Map File        = input/soil.bin\n", ""))
    res = check(work)
    assert res.outcome == Outcome.ERROR and "Soil Map File" in res.summary


# ------------------------------------------------------------------ MAP-002
INSIDE = NROWS * NCOLS - 4  # the four corners are outside the basin


def check2(work):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=["MAP-002"]).results[0]


def write_classes(work, name, cells, fill=1):
    classes = np.full((NROWS, NCOLS), fill, dtype="u1")
    for (row, col), value in cells.items():
        classes[row, col] = value
    classes.tofile(work / "input" / name)


def test_every_cell_has_a_class_of_the_tables(work):
    res = check2(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert f"all {CELLS} cells" in res.summary
    assert "(classes 1 to 2)" in res.summary and "(class 1 only)" in res.summary
    veg, soil = res.metrics["vegetation"], res.metrics["soil"]
    assert (veg["classes_in_table"], soil["classes_in_table"]) == (2, 1)
    assert veg["basin_cells_by_class"] == soil["basin_cells_by_class"] == {1: INSIDE}
    assert veg["other_cells_by_class"] == soil["other_cells_by_class"] == {1: 4}


def test_the_last_class_of_the_table_is_accepted_everywhere(work):
    write_classes(work, "veg.bin", {}, fill=2)
    assert check2(work).outcome == Outcome.PASS


def test_unknown_vegetation_classes(work):
    # two basin cells, two corners outside the basin; 255 is another usual no-data value
    write_classes(work, "veg.bin", {(3, 3): 0, (4, 4): 7, (0, 0): 0, (15, 11): 255})
    res = check2(work)
    assert res.outcome == Outcome.FAIL
    inside, outside = res.findings
    assert {f.severity for f in res.findings} == {Severity.ERROR}
    assert (inside.level, outside.level) == ("L0", "L1")
    assert inside.where == {"map": "vegetation", "n_cells": 2, "cells": [[3, 3], [4, 4]]}
    assert inside.values == {"classes": [0, 7], "classes_in_table": 2}
    assert "2 basin cells" in inside.message and "veg value N out of range" in inside.message
    assert "first at row 3, column 3" in inside.message
    assert outside.where["cells"] == [[0, 0], [15, 11]] and outside.values["classes"] == [0, 255]
    assert "outside the basin" in outside.message and "Cannot allocate" in outside.message
    assert res.summary == ("vegetation: 2 basin cells and 2 cells outside the basin have no "
                           "class of the table")


def test_unknown_soil_classes(work):
    # above the number of types: DHSVM stops wherever the cell is
    write_classes(work, "soil.bin", {(2, 2): 2, (0, 0): 9})
    (f,) = check2(work).findings
    assert (f.severity, f.level) == (Severity.ERROR, "L0")
    assert f.where["n_cells"] == 2 and "2 cells of the grid (1 in the basin)" in f.message
    assert "exit 32" in f.message and f.values["classes"] == [2, 9]
    # class 0: DHSVM stops only if the cell is in the basin
    write_classes(work, "soil.bin", {(2, 2): 0, (0, 0): 0, (15, 0): 0})
    inside, outside = check2(work).findings
    assert (inside.severity, inside.level) == (Severity.ERROR, "L0")
    assert inside.where["cells"] == [[2, 2]] and "soil value 0 out of range" in inside.message
    assert (outside.severity, outside.level) == (Severity.WARNING, "L1")
    assert outside.where["cells"] == [[0, 0], [15, 0]]


def test_the_mask_decides_what_is_outside(work):
    set_input(work, ("Outside Basin Value  = 0", "Outside Basin Value  = 1"))
    write_classes(work, "soil.bin", {(2, 2): 0, (0, 0): 0})  # now only the corners are inside
    inside, outside = check2(work).findings
    assert inside.where["cells"] == [[0, 0]] and outside.where["cells"] == [[2, 2]]


def test_only_the_first_cells_are_listed(work):
    np.zeros(CELLS, dtype="u1").tofile(work / "input" / "veg.bin")
    inside, outside = check2(work).findings
    assert inside.where["n_cells"] == INSIDE and len(inside.where["cells"]) == 20
    assert outside.where["n_cells"] == 4


def test_a_table_without_classes(work):
    set_input(work, ("Number of Soil Types = 1", "Number of Soil Types = 0"))
    (f,) = check2(work).findings
    assert (f.severity, f.level) == (Severity.ERROR, "L0") and "has no classes" in f.message


@pytest.mark.parametrize(("name", "n_cells", "severity", "level"), [
    ("nodata-veg", 4, Severity.ERROR, "L1"),
    ("nodata-soil", 4, Severity.WARNING, "L1"),
    ("unknown-veg-class", 9, Severity.ERROR, "L0"),
    ("unknown-soil-class", 9, Severity.ERROR, "L0"),
])
def test_class_mutations_are_caught(work, tmp_path, name, n_cells, severity, level):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, _ = mutate_case(case, name, tmp_path / "mut")
    (f,) = dhsvm.check(mutated, work, rules=["MAP-002"]).results[0].findings
    assert (f.where["n_cells"], f.severity, f.level) == (n_cells, severity, level)
    # no other rule reports it
    others = [r for r in dhsvm.check(mutated, work).results if r.rule.id != "DHSVM-MAP-002"]
    assert {r.outcome for r in others} == {Outcome.PASS}


# ------------------------------------------------------------------ MAP-003
def check3(work, **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=["MAP-003"],
                       params=params or None).results[0]


def single_sum(*depths):
    """The sum as DHSVM forms it: accumulated in single precision (CheckOut.c:81-84)."""
    total = np.float32(0.0)
    for d in depths:
        total = np.float32(total + np.float32(d))
    return total


def write_depth(work, cells):
    depth = np.full((NROWS, NCOLS), 1.5, dtype="<f4")
    for (row, col), value in cells.items():
        depth[row, col] = value
    depth.tofile(work / "input" / "soild.bin")


def test_soil_deeper_than_roots_everywhere(work):
    res = check3(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert "188 basin cells" in res.summary and "0.75 m" in res.summary
    assert res.metrics["tested_cells"] == CELLS - 4  # the four corners are outside the basin
    assert res.metrics["min_margin_m"] == pytest.approx(1.5 - ROOT_DEPTH, abs=1e-6)
    # only the class that is on the map is listed; class 2 is in the table only
    assert [c["class"] for c in res.metrics["classes"]] == [1]
    assert res.metrics["classes"][0]["total_root_depth_m"] == float(single_sum(0.10, 0.25, 0.40))


def test_the_comparison_is_dhsvms_single_precision_one(work):
    total = single_sum(0.10, 0.25, 0.40)
    write_depth(work, {(5, 5): total})  # equal: DHSVM stops on "<="
    res = check3(work)
    assert res.outcome == Outcome.FAIL
    (f,) = res.findings
    assert f.severity == Severity.ERROR and res.rule.level == "L0"
    assert f.where["n_cells"] == 1 and f.where["cells"] == [[5, 5]]
    assert "exit 255" in f.message and "row 5, column 5" in f.message
    assert "vegetation class 1 (Forest)" in f.message
    # one single-precision step deeper is enough for DHSVM, and for wader
    write_depth(work, {(5, 5): np.nextafter(total, np.float32(np.inf))})
    res = check3(work)
    assert res.outcome == Outcome.PASS
    assert "in 1 cells the layer below the root zones is thinner than 0.05 m" in res.summary
    assert check3(work, thin_layer_m=1e-9).summary.endswith("m)")


def test_cells_outside_the_basin_do_not_count(work):
    write_depth(work, {(0, 0): 0.0, (15, 11): -9999.0})  # corners, outside the mask
    assert check3(work).outcome == Outcome.PASS


def test_each_cell_is_compared_with_its_own_class(work):
    veg = np.ones((NROWS, NCOLS), dtype="u1")
    veg[8:, :] = 2  # class 2: root zones 0.10 + 0.20 + 0.30
    veg.tofile(work / "input" / "veg.bin")
    write_depth(work, {(2, 2): 0.7, (10, 2): 0.7, (12, 3): single_sum(0.10, 0.20, 0.30)})
    res = check3(work)
    assert res.outcome == Outcome.FAIL
    by_class = {f.where["vegetation_class"]: f for f in res.findings}
    assert sorted(by_class) == [1, 2]
    assert by_class[1].where["cells"] == [[2, 2]]  # 0.7 m is too shallow for class 1 only
    assert by_class[2].where["cells"] == [[12, 3]]
    assert res.metrics["failing_cells"] == 2


def test_cells_without_a_class_of_the_table_are_left_to_map_002(work):
    write_classes(work, "veg.bin", {(3, 3): 0, (4, 4): 7, (0, 0): 9})  # (0, 0) is outside
    res = check3(work)
    assert res.outcome == Outcome.PASS
    (f,) = res.findings
    assert f.severity == Severity.INFO and "2 basin cells were not tested" in f.message
    assert "DHSVM-MAP-002" in f.message and "2 more could not be tested" in res.summary
    assert (res.metrics["tested_cells"], res.metrics["untested_cells"]) == (INSIDE - 2, 2)
    # the cells that have a class are still compared
    write_depth(work, {(3, 3): 0.1, (5, 5): 0.1})
    res = check3(work)
    assert res.outcome == Outcome.FAIL
    assert [f.where["cells"] for f in res.findings if f.severity == Severity.ERROR] == [[[5, 5]]]
    # no cell left to compare
    write_classes(work, "veg.bin", {}, fill=0)
    res = check3(work)
    assert res.outcome == Outcome.SKIP and "DHSVM-MAP-002" in res.summary


def test_shallow_soil_mutation_is_caught(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, _ = mutate_case(case, "shallow-soil", tmp_path / "mut")
    res = dhsvm.check(mutated, work, rules=["MAP-003"]).results[0]
    assert res.outcome == Outcome.FAIL
    assert [f.where["n_cells"] for f in res.findings] == [9]


@pytest.mark.parametrize("old, new, message", [
    ("Root Zone Depths 1   = 0.10 0.25 0.40", "Root Zone Depths 1   = 0.10 0.25",
     "is not 3 numbers"),
    ("Root Zone Depths 1   = 0.10 0.25 0.40", "Root Zone Depths 1   = 0.10 0.25 0.40 0.5",
     "is not 3 numbers"),
    ("Overstory Present 1  = TRUE", "Overstory Present 1  = yes", "is not TRUE or FALSE"),
    ("Number of Root Zones 1 = 3\n", "", "Number of Root Zones 1"),
])
def test_a_vegetation_table_dhsvm_rejects_is_an_input_problem(work, old, new, message):
    set_input(work, (old, new))
    res = check3(work)
    assert res.outcome == Outcome.ERROR and message in res.summary
