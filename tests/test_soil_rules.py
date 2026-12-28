"""SOIL rules on the synthetic case: the soil table (SOIL-001), its layers against the root
zones (SOIL-002), and the soil depth map (SOIL-003)."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import NCOLS, NROWS, SOIL_DEPTH, make_synthetic_case, synthetic_mask

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.mutate import MUTATIONS, MutationError, mutate_case

BASIN = int(synthetic_mask().sum())
SOIL_MUTATIONS = ("field-capacity-above-porosity", "porosity-at-field-capacity",
                  "soil-table-units", "extra-soil-layer", "missing-soil-layer",
                  "nan-soil-depth", "soil-depth-cm", "deep-cut")
NO_GOOD_SOIL = {"field-capacity-above-porosity", "porosity-at-field-capacity", "extra-soil-layer",
                "missing-soil-layer"}


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule="SOIL-001", **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def edit(work, values, section="SOILS"):
    """Give entries of the INPUT new text."""
    cfg = DhsvmConfig.read(work / "INPUT.synthetic")
    for key, text in values.items():
        cfg = cfg.with_value(section, key, text)
    cfg.write(work / "INPUT.synthetic")


def add_class(work, cls, values):
    """Another soil class: a copy of class 1 with some entries changed. ``None`` leaves the
    entry out."""
    text = (work / "INPUT.synthetic").read_text()
    soils = text[text.index("[SOILS]"):text.index("[VEGETATION]")]
    lines = []
    for line in soils.splitlines():
        key, _, value = line.partition("=")
        name = key.strip().removesuffix(" 1")
        if key.strip() == name:  # an entry of the section, not of the class
            continue
        value = values.get(name, value.strip())
        if value is not None:
            lines.append(f"{name} {cls} = {value}")
    new = re.sub(r"Number of Soil Types = \d+", f"Number of Soil Types = {cls}", soils)
    new += "\n".join(lines) + "\n"
    (work / "INPUT.synthetic").write_text(text.replace(soils, new))


def write_soil_map(work, classes):
    np.asarray(classes, dtype="u1").tofile(work / "input" / "soil.bin")


# ----------------------------------------------------------------- SOIL-001
def test_a_plausible_table(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert "1 soil class: DHSVM accepts the table" in res.summary
    assert res.metrics["classes_in_basin"] == [1]
    assert res.metrics["ranges"]["Porosity"] == pytest.approx([0.40, 0.45])
    assert "Capillary Drive" not in res.metrics["ranges"]  # not read with STATIC


@pytest.mark.parametrize(("text", "words"), [
    ("", "is missing; DHSVM stops ('Key not found or invalid entry', exit 51)"),
    ("one", "is 'one', not an integer"),
    ("0", "'No types defined in file', exit 8"),
    ("-1", "'Cannot allocate enough memory', exit 1"),
])
def test_the_number_of_soil_types(work, text, words):
    edit(work, {"Number of Soil Types": text})
    res = check(work)
    (f,) = res.findings
    assert (f.severity, f.level) == (Severity.ERROR, "L0") and words in f.message


def test_entries_that_dhsvm_rejects(work):
    add_class(work, 2, {"Porosity": "0.45 0.43", "Bulk Density": None})
    add_class(work, 3, {"Porosity": "0.45 0.43", "Bulk Density": None,
                        "Lateral Conductivity": "5e-5 m/s", "Soil Description": "",
                        "Number of Soil Layers": "three"})
    res = check(work)
    assert res.outcome == Outcome.FAIL and "DHSVM rejects the table" in res.summary
    found = {(f.where["entry"], tuple(f.where["classes"])): f for f in res.findings}
    # the layers of class 3 are unknown, so its entries with one number per layer are left out
    assert set(found) == {("Porosity", (2,)), ("Bulk Density", (2,)),
                          ("Lateral Conductivity", (3,)), ("Soil Description", (3,)),
                          ("Number of Soil Layers", (3,))}
    assert {f.level for f in res.findings} == {"L0"}
    assert "= '0.45 0.43' is not 3 numbers" in found["Porosity", (2,)].message
    assert "is missing or empty" in found["Bulk Density", (2,)].message
    assert "= '5e-5 m/s' is not one number" in found["Lateral Conductivity", (3,)].message


def test_a_negative_number_of_layers(work):
    edit(work, {"Number of Soil Layers 1": "-1"})
    (f,) = check(work).findings
    assert f.level == "L0" and "= -1 is below 0; DHSVM stops" in f.message
    assert "exit 1)" in f.message and check(work, "SOIL-002").outcome == Outcome.PASS


def test_one_finding_for_the_same_mistake_in_many_classes(work):
    for cls in range(2, 31):
        add_class(work, cls, {"Porosity": "0.45"})
    (f,) = check(work).findings
    assert f.where["classes"] == list(range(2, 31))
    assert "classes 2, 3," in f.message and "21 and 9 more" in f.message


def test_capillary_drive_is_read_with_dynamic_infiltration_only(work):
    edit(work, {"Infiltration": "DYNAMIC"}, section="OPTIONS")
    (f,) = check(work).findings
    assert f.level == "L0" and f.where["entry"] == "Capillary Drive"
    text = (work / "INPUT.synthetic").read_text()
    for value, words in (("0.127", None), ("12.7", "above 3. DHSVM wants metres")):
        (work / "INPUT.synthetic").write_text(text.replace(
            "[VEGETATION]", f"Capillary Drive 1 = {value}\n[VEGETATION]"))
        found = check(work).findings
        assert [words in f.message for f in found] == ([True] if words else [])


@pytest.mark.parametrize(("values", "numbers"), [
    ({"Field Capacity 1": "0.21 0.21 0.41"}, "layer 3 (0.4, 0.41, 0.1)"),
    ({"Wilting Point 1": "0.10 0.22 0.10"}, "layer 2 (0.43, 0.21, 0.22)"),
])
def test_layers_that_stop_dhsvm(work, values, numbers):
    edit(work, values)
    (f,) = check(work).findings
    assert (f.severity, f.level) == (Severity.ERROR, "L0")
    assert f"in soil class 1, {numbers}; DHSVM stops" in f.message and "exit 11" in f.message


def test_a_porosity_equal_to_the_field_capacity(work):
    # the two are equal as C floats, which is what DHSVM compares and divides by
    edit(work, {"Porosity 1": "0.45 0.43 0.47", "Field Capacity 1": "0.21 0.21 0.46999999"})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (Severity.ERROR, "L1") and f.where["layers"] == [[1, 3]]
    assert "the water table depth becomes NaN" in f.message
    edit(work, {"Field Capacity 1": "0.21 0.21 0.4699"})
    assert check(work).outcome == Outcome.PASS


@pytest.mark.parametrize(("key", "text", "words"), [
    ("Porosity 1", "45 43 40", "is 40 to 45, above 1, which a fraction cannot be"),
    ("Porosity 1", "nan nan nan", "not a finite number"),
    ("Pore Size Distribution 1", "0.38 0 0.38", "is 0, which is not possible"),
    ("Bubbling Pressure 1", "-0.15 -0.15 -0.15", "is -0.15 m, below 0"),
    ("Vertical Conductivity 1", "6e-6 -6e-6 6e-6", "is -6e-06 m/s, below 0"),
    ("Lateral Conductivity 1", "-5e-5", "below 0, which is not possible"),
    ("Maximum Infiltration 1", "-1e-5", "below 0, which is not possible"),
    ("Maximum Infiltration 1", "1e39", "not a finite number"),  # infinite as a C float
    ("Surface Albedo 1", "10", "above 1, which a fraction cannot be"),
])
def test_impossible_values_that_dhsvm_accepts(work, key, text, words):
    edit(work, {key: text})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (Severity.ERROR, "L1")
    assert words in f.message and "DHSVM takes it without a message" in f.message
    assert f.where["entry"] == key.removesuffix(" 1")


# Sand, sandy loam and clay after Rawls et al. (1982): porosity, field capacity, wilting
# point, bubbling pressure (cm), pore size index, saturated conductivity (cm/h)
RAWLS = [(0.437, 0.091, 0.033, 7.26, 0.694, 23.56), (0.453, 0.207, 0.095, 14.66, 0.378, 2.18),
         (0.475, 0.396, 0.272, 37.30, 0.165, 0.06)]


def rawls_table(row, bubbling=0.01, conductivity=1 / 360000):
    por, cap, wilt, press, index, ks = row
    return {"Porosity 1": f"{por} " * 3, "Field Capacity 1": f"{cap} " * 3,
            "Wilting Point 1": f"{wilt} " * 3, "Bubbling Pressure 1": f"{press * bubbling} " * 3,
            "Pore Size Distribution 1": f"{index} " * 3,
            "Vertical Conductivity 1": f"{ks * conductivity} " * 3}


@pytest.mark.parametrize("row", RAWLS, ids=["sand", "sandy loam", "clay"])
def test_texture_tables_pass_in_metres_and_seconds_only(work, row):
    edit(work, rawls_table(row))
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    # cm/h, mm/h, um/s and m/day; the bubbling pressure stays in cm
    for conductivity in (1, 10, 1e4 / 3600, 0.24):
        edit(work, rawls_table(row, bubbling=1, conductivity=conductivity))
        found = {f.where["entry"]: f for f in check(work).findings}
        assert set(found) == {"Bubbling Pressure", "Vertical Conductivity"}
        assert {(f.severity, f.level) for f in found.values()} == {(Severity.WARNING, "L2")}
        assert "tables often give cm" in found["Bubbling Pressure"].message
        assert "DHSVM wants m/s" in found["Vertical Conductivity"].message


@pytest.mark.parametrize("values", [
    # PNNL's second test case, TestCase/Lawler/config/Input.Lawler.Gap
    {"Lateral Conductivity 1": "5e-5", "Exponential Decrease 1": "0.03",
     "Depth Threshold 1": "1.5", "Maximum Infiltration 1": "1e-5",
     "Porosity 1": "0.42 0.40 0.35", "Pore Size Distribution 1": "0.38 0.38 0.38",
     "Bubbling Pressure 1": ".146 .146 .146", "Field Capacity 1": ".207 .207 .207",
     "Wilting Point 1": ".095 .095 .095", "Bulk Density 1": "1540 1590 1740",
     "Vertical Conductivity 1": "1e-5 1e-5 1e-5", "Thermal Conductivity 1": "7.70 7.49 7.46"},
    # a light top layer over dense ones, after Du et al. (2014), doi:10.1002/hyp.10110
    {"Lateral Conductivity 1": "1.5e-4", "Exponential Decrease 1": "3",
     "Maximum Infiltration 1": "3e-5", "Porosity 1": "0.65 0.51 0.50",
     "Pore Size Distribution 1": "0.24 0.24 0.24", "Field Capacity 1": "0.48 0.43 0.26",
     "Wilting Point 1": "0.06 0.09 0.17", "Bulk Density 1": "700 1400 1400",
     "Vertical Conductivity 1": "3e-5 3.1e-7 4.8e-7"},
], ids=["Lawler", "Mica Creek"])
def test_tables_of_other_dhsvm_studies_pass(work, values):
    edit(work, values)
    edit(work, {"Sensible Heat Flux": "TRUE"}, section="OPTIONS")
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings


def test_clapp_and_hornberger_b_is_not_lambda(work):
    edit(work, {"Pore Size Distribution 1": "4.05 4.9 11.4"})
    (f,) = check(work).findings
    assert f.severity == Severity.WARNING and "is 4.05 to 11.4, above 2" in f.message
    assert "Clapp and Hornberger's b" in f.message
    assert check(work, max_pore_size_distribution="12").outcome == Outcome.PASS


@pytest.mark.parametrize(("key", "text", "words"), [
    ("Vertical Conductivity 1", "0.0000 0.0000 0.0000", "is 0 m/s, so no water percolates. Was"),
    ("Lateral Conductivity 1", "0.0000", "is 0 m/s, so no water moves downslope"),
    ("Exponential Decrease 1", "-1", "is -1 1/m, below 0"),
])
def test_values_that_are_odd_but_possible(work, key, text, words):
    edit(work, {key: text})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (Severity.WARNING, "L2") and words in f.message


def test_values_that_dhsvm_does_not_use_are_information(work):
    edit(work, {"Bulk Density 1": "1.45 1.50 1.60", "Thermal Capacity 1": "0 0 0"})
    res = check(work)
    assert res.outcome == Outcome.PASS and "its values are plausible" in res.summary
    assert [f.severity for f in res.findings] == [Severity.INFO] * 2
    assert all("does not use it here" in f.message for f in res.findings)
    edit(work, {"Sensible Heat Flux": "TRUE"}, section="OPTIONS")
    density, capacity = check(work).findings
    assert density.severity == Severity.WARNING and "g/cm3" in density.message
    assert capacity.severity == Severity.ERROR and capacity.level == "L1"


def test_classes_outside_the_basin_count_for_dhsvm_only(work):
    add_class(work, 2, {"Bubbling Pressure": "15 15 15"})
    res = check(work)
    assert res.outcome == Outcome.PASS and "2 soil classes, 1 of them in the basin" in res.summary
    soil = np.ones((NROWS, NCOLS), dtype="u1")
    soil[0, 0] = 2  # outside the mask
    write_soil_map(work, soil)
    assert check(work).outcome == Outcome.PASS
    soil[5, 5] = 2
    write_soil_map(work, soil)
    (f,) = check(work).findings
    assert f.where == {"entry": "Bubbling Pressure", "classes": [2], "layers": [1, 2, 3]}
    (work / "input" / "soil.bin").unlink()  # MAP-001's business; every class counts then
    assert check(work).metrics["classes_in_basin"] == [1, 2]
    # DHSVM itself tests every class of the table
    add_class(work, 3, {"Field Capacity": "0.5 0.5 0.5"})
    write_soil_map(work, np.ones((NROWS, NCOLS)))
    (f,) = check(work).findings
    assert f.level == "L0" and "class 3, layer 1" in f.message and "2 more layers" in f.message


# ----------------------------------------------------------------- SOIL-002
def test_as_many_soil_layers_as_root_zones(work):
    res = check(work, "SOIL-002")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == (f"{BASIN} basin cells: as many soil layers as root zones "
                           "everywhere (3)")


@pytest.mark.parametrize(("layers", "words"), [
    ("4", "reads the thickness of the extra layers from memory"),
    ("2", "lets the roots draw on the layer below them"),
    ("0", "lets the roots draw on the layer below them"),
])
def test_another_number_of_soil_layers(work, layers, words):
    edit(work, {"Number of Soil Layers 1": layers})
    res = check(work, "SOIL-002")
    (f,) = res.findings
    assert (f.severity, res.rule.level) == (Severity.ERROR, "L1") and words in f.message
    assert f.where == {"soil_class": 1, "vegetation_class": 1, "n_cells": BASIN}
    assert f.values == {"soil_layers": int(layers), "root_zones": 3}


def test_only_combinations_in_the_basin_count(work):
    # vegetation class 2 gets two root zones; it is in the table, but not on the map
    edit(work, {"Number of Root Zones 2": "2", "Root Zone Depths 2": "0.10 0.20"},
         section="VEGETATION")
    assert check(work, "SOIL-002").outcome == Outcome.PASS
    veg = np.ones((NROWS, NCOLS), dtype="u1")
    veg[4:6, 3:5] = 2
    veg.tofile(work / "input" / "veg.bin")
    res = check(work, "SOIL-002")
    (f,) = res.findings
    assert f.where == {"soil_class": 1, "vegetation_class": 2, "n_cells": 4}
    assert f"in 4 of {BASIN} basin cells" in res.summary
    # classes that are not in the table belong to MAP-002
    np.full((NROWS, NCOLS), 9, dtype="u1").tofile(work / "input" / "veg.bin")
    res = check(work, "SOIL-002")
    assert res.outcome == Outcome.SKIP and "MAP-002" in res.summary


# ----------------------------------------------------------------- SOIL-003
def write_depth(work, change):
    depth = np.full((NROWS, NCOLS), SOIL_DEPTH, dtype="<f4")
    change(depth)
    depth.tofile(work / "input" / "soild.bin")


def test_a_plausible_soil_depth(work):
    res = check(work, "SOIL-003")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.metrics["soil_depth_m"] == [1.5, 1.5, 1.5]


def test_basin_cells_without_a_depth(work):
    def change(depth):
        depth[~synthetic_mask().astype(bool)] = np.nan  # outside the basin: no matter

    write_depth(work, change)
    assert check(work, "SOIL-003").outcome == Outcome.PASS

    def change(depth):
        depth[3, 4], depth[7, 7] = np.nan, np.inf

    write_depth(work, change)
    res = check(work, "SOIL-003")
    (f,) = res.findings
    assert (f.severity, f.level) == (Severity.ERROR, "L1") and f.where["cells"] == [[3, 4], [7, 7]]
    assert "2 of 188 basin cells have no soil depth" in f.message and "row 3, column 4" in f.message
    # MAP-003 cannot compare them with the root depth, and says where they are reported
    res = check(work, "MAP-003")
    assert res.outcome == Outcome.PASS and res.metrics["min_margin_m"] == pytest.approx(0.75)
    (f,) = res.findings
    assert f.severity == Severity.INFO and "see DHSVM-SOIL-003" in f.message

    write_depth(work, lambda depth: depth.fill(np.nan))
    assert "no cell has a depth" in check(work, "SOIL-003").summary
    assert "no basin cell has a soil depth" in check(work, "MAP-003").summary


def test_a_soil_depth_in_centimetres(work):
    write_depth(work, lambda depth: depth.fill(135))
    res = check(work, "SOIL-003")
    (f,) = res.findings
    assert (f.severity, f.level) == (Severity.WARNING, "L2") and f.where["n_cells"] == BASIN
    assert "(the median of the basin is 135)" in f.message and "centimetres" in f.message
    assert check(work, "SOIL-003", max_soil_depth_m="200").outcome == Outcome.PASS


# ---------------------------------------------------------------- mutations
@pytest.mark.parametrize("name", SOIL_MUTATIONS)
def test_soil_mutations_are_caught_by_their_rule_only(work, short_tmp, name):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, m = mutate_case(case, name, short_tmp / "mut")
    res = {r.rule.id: r for r in dhsvm.check(mutated, work).results}
    assert {i for i, r in res.items() if r.outcome == Outcome.FAIL} == set(m.info.targets)
    # DHSVM-STA-003 compares the soil state with the soil, if DHSVM takes that as it is meant
    skipped = {i for i, r in res.items() if r.outcome == Outcome.SKIP}
    assert skipped == ({"DHSVM-STA-003"} if name in NO_GOOD_SOIL else set())


def test_soil_layer_mutations_keep_table_and_state_together(work, short_tmp):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    states = np.arange(10, dtype="<f4").repeat(NROWS * NCOLS)  # data set k holds the number k
    states.tofile(work / "state" / "Soil.State.10.01.1970.00.00.00.bin")
    # moisture 0-2 and, below the root zones, 3; surface 4; temperatures 5-7; heat 8, water 9
    for name, layers, sets, porosity in (
        ("extra-soil-layer", 4, [0, 1, 2, 3, 3, 4, 5, 6, 7, 7, 8, 9], "0.45 0.43 0.4 0.4"),
        ("missing-soil-layer", 2, [0, 1, 3, 4, 5, 6, 8, 9], "0.45 0.43"),
    ):
        mutated, _ = mutate_case(case, name, short_tmp / name)
        mutant = DhsvmCase(mutated, work)
        assert mutant.soil_layers == [layers]
        assert mutant.config.get("SOILS", "Porosity 1") == porosity
        got = np.fromfile(short_tmp / name / "state" / "Soil.State.10.01.1970.00.00.00.bin",
                          dtype="<f4").reshape(-1, NROWS * NCOLS)
        assert (got == got[:, :1]).all() and got[:, 0].tolist() == sets
    edit(work, {"Number of Soil Layers 1": "1"})
    with pytest.raises(MutationError, match="too few layers"):
        mutate_case(DhsvmCase(work / "INPUT.synthetic", work), "missing-soil-layer",
                    short_tmp / "x")


def test_soil_table_mutations_need_a_table_that_can_be_read(work, tmp_path):
    edit(work, {"Porosity 1": "0.45"})
    with pytest.raises(MutationError, match="one number per layer"):
        mutate_case(DhsvmCase(work / "INPUT.synthetic", work), "porosity-at-field-capacity",
                    tmp_path / "x")


def test_every_soil_rule_names_its_mutations():
    targets = {t for name in SOIL_MUTATIONS for t in MUTATIONS[name][0].targets}
    assert targets == {"DHSVM-SOIL-001", "DHSVM-SOIL-002", "DHSVM-SOIL-003", "DHSVM-NET-008"}
