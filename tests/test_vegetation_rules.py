"""VEG rules on the synthetic case: the vegetation table (VEG-001), the leaf area (VEG-002)
and the roots (VEG-003) in it, glacier classes (VEG-004), impervious area (VEG-005), the wind
profile (VEG-006) and canopy gaps (VEG-007)."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import (
    CELL,
    NCOLS,
    NROWS,
    PREPARE,
    make_synthetic_case,
    open_the_canopy,
    synthetic_mask,
)

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.mutate import MUTATIONS, MutationError, mutate_case
from wader.models.dhsvm.rules.vegetation import _peak, _when

BASIN = int(synthetic_mask().sum())
VEG_MUTATIONS = ("cover-in-percent", "vpd-in-kpa", "leafless-overstory", "lai-from-october",
                 "cumulative-root-fractions", "glacier-class", "impervious-without-file",
                 "canopy-height-cm", "gap-wider-than-its-cell")
ROUTING = "Impervious Surface Routing File"
ERROR, WARNING, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule="VEG-001", **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def edit(work, values, section="VEGETATION"):
    """Give entries of the INPUT new text."""
    cfg = DhsvmConfig.read(work / "INPUT.synthetic")
    for key, text in values.items():
        cfg = cfg.with_value(section, key, text)
    cfg.write(work / "INPUT.synthetic")


def insert(work, *lines, section="VEGETATION"):
    """Put new lines at the start of a section."""
    text = (work / "INPUT.synthetic").read_text()
    head = f"[{section}]\n"
    assert head in text
    (work / "INPUT.synthetic").write_text(text.replace(head, head + "\n".join(lines) + "\n"))


def drop(work, *keys):
    """Remove entries from the INPUT."""
    text = (work / "INPUT.synthetic").read_text()
    for key in keys:
        text, n = re.subn(rf"(?m)^{re.escape(key)}\s*=.*\n", "", text)
        assert n == 1, key
    (work / "INPUT.synthetic").write_text(text)


def write_veg_map(work, classes):
    np.asarray(classes, dtype="u1").tofile(work / "input" / "veg.bin")


def grass_everywhere(work):
    write_veg_map(work, np.full((NROWS, NCOLS), 2))


def months(*numbers):
    return " ".join(map(str, numbers * 12 if len(numbers) == 1 else numbers))


# ------------------------------------------------------------------ VEG-001
def test_a_plausible_table(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert "2 vegetation classes, 1 of them in the basin: DHSVM accepts the" in res.summary
    assert res.metrics["classes_in_basin"] == [1]
    assert res.metrics["ranges"]["Fractional Coverage"] == pytest.approx([0.8, 0.8])
    assert "Detention Fraction" not in res.metrics["ranges"]  # no impervious area


@pytest.mark.parametrize(("text", "words"), [
    ("", "is missing; DHSVM stops ('Key not found or invalid entry', exit 51)"),
    ("two", "is 'two', not an integer"),
    ("0", "'No types defined in file', exit 8"),
    ("-1", "'Cannot allocate enough memory', exit 1"),
])
def test_the_number_of_vegetation_types(work, text, words):
    edit(work, {"Number of Vegetation Types": text})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (ERROR, "L0") and words in f.message
    for rule in ("VEG-002", "VEG-003", "VEG-004", "VEG-005", "VEG-006"):
        res = check(work, rule)
        assert res.outcome == Outcome.ERROR and "see DHSVM-VEG-001" in res.summary


@pytest.mark.parametrize(("key", "text", "words"), [
    ("Vegetation Description 1", "", "is missing or empty"),
    ("Overstory Present 1", "True", "= 'True' is not TRUE or FALSE"),
    ("Understory Present 2", "", "is missing or empty"),
    ("Number of Root Zones 2", "3.0", "= '3.0' is not an integer"),
    ("Number of Root Zones 1", "-1", "= -1 is below 0; DHSVM stops ('Cannot allocate"),
    ("Fractional Coverage 1", "80 %", "= '80 %' is not one number"),
    ("Height 1", "20.0", "= '20.0' is not 2 numbers, one per canopy layer"),
    ("Rpc 2", "0.108 0.108", "= '0.108 0.108' is not 1 number, one per canopy layer"),
    ("Root Zone Depths 2", "0.10 0.20", "= '0.10 0.20' is not 3 numbers, one per root zone"),
    ("Understory Monthly LAI 2", months(*range(1, 12)), "is not 12 numbers, one per month"),
    ("Overstory Monthly Alb 1", "", "is missing or empty"),
    ("Impervious Fraction 1", "none", "= 'none' is not one number"),
])
def test_entries_that_dhsvm_rejects(work, key, text, words):
    edit(work, {key: text})
    res = check(work)
    entry, cls = key.rsplit(" ", 1)
    (f,) = res.findings
    assert (f.severity, f.level) == (ERROR, "L0") and "DHSVM rejects the table" in res.summary
    assert f.where == {"entry": entry, "classes": [int(cls)]}
    assert f"[VEGETATION] {entry} of vegetation class {cls} " in f.message and words in f.message


def test_which_entries_dhsvm_reads_depends_on_the_canopy(work):
    # a class without a canopy needs none of the entries of a canopy
    edit(work, {"Understory Present 2": "FALSE"})
    drop(work, "Height 2", "Understory Monthly LAI 2", "Maximum Resistance 2", "Rpc 2",
         "Understory Root Fraction 2", "Understory Monthly Alb 2", "Minimum Resistance 2",
         "Moisture Threshold 2", "Vapor Pressure Deficit 2")
    assert check(work).outcome == Outcome.PASS
    drop(work, "Root Zone Depths 2", "Impervious Fraction 2")  # these two it needs
    found = {f.where["entry"]: f.message for f in check(work).findings}
    assert set(found) == {"Root Zone Depths", "Impervious Fraction"}


@pytest.mark.parametrize(("mode", "variable_light", "missing"), [
    ("FIXED", "FALSE", ()),
    ("FIXED", "TRUE", ("Diffuse Radiation Attenuation", "Monthly Light Extinction",
                       "Canopy View Adj Factor")),
    ("VARIABLE", "FALSE", ("Hemi Fract Coverage", "Clumping Factor", "Leaf Angle A",
                           "Leaf Angle B", "Scattering Parameter")),
    ("VARIABLE", "TRUE", ("Hemi Fract Coverage", "Clumping Factor", "Leaf Angle A",
                          "Leaf Angle B", "Scattering Parameter", "Monthly Light Extinction",
                          "Canopy View Adj Factor")),
])
def test_which_entries_dhsvm_reads_depends_on_the_radiation_scheme(work, mode, variable_light,
                                                                   missing):
    edit(work, {"Canopy radiation attenuation mode": mode,
                "Variable Light Transmittance": variable_light}, section="OPTIONS")
    findings = check(work).findings
    assert [f.where["entry"] for f in findings] == list(missing)
    assert all(f.where["classes"] == [1] and f.level == "L0" for f in findings)  # overstory only
    drop(work, "Radiation Attenuation 1")  # read with FIXED and FALSE only
    more = {f.where["entry"] for f in check(work).findings} - set(missing)
    assert more == (set() if missing else {"Radiation Attenuation"})


def test_detention_is_read_with_impervious_area_only(work):
    edit(work, {"Detention Fraction 1": "50", "Detention Decay 1": ""})
    assert check(work).outcome == Outcome.PASS
    edit(work, {"Impervious Fraction 1": "0.2"})
    decay, share = check(work).findings
    assert decay.level == "L0" and decay.where["entry"] == "Detention Decay"
    assert share.level == "L1" and "Detention Fraction of vegetation class 1 is 50" in share.message


@pytest.mark.parametrize(("key", "text", "words"), [
    ("Fractional Coverage 1", "80", "is 80, above 1, which a fraction cannot be (a percentage?)"),
    ("Fractional Coverage 1", "0", "is 0, which is not possible: DHSVM divides the intercepted"),
    ("Fractional Coverage 1", "nan", "is nan, not a finite number; DHSVM takes it"),
    ("Impervious Fraction 1", "-0.1", "is -0.1, below 0, which is not possible"),
    ("Trunk Space 1", "40", "is 40, above 1"),
    ("Aerodynamic Attenuation 1", "0", "is 0, which is not possible: DHSVM divides the resist"),
    ("Snow Interception Eff 1", "60", "is 60, above 1"),
    ("Overstory Monthly Alb 1", months(20), "is 20, above 1"),
    ("Minimum Resistance 1", "0 200", "is 0 s/m, which is not possible: DHSVM gets NaN"),
    ("Moisture Threshold 1", "33 13", "is 13 to 33, above 1"),
    ("Vapor Pressure Deficit 1", "0 4000", "is 0 Pa, which is not possible: the plants never"),
    ("Rpc 1", "0.108 0", "is 0 W/m2, which is not possible: DHSVM divides the light by it"),
    ("Root Zone Depths 1", "0.1 0 0.65", "is 0 m, which is not possible: DHSVM divides the"),
    ("Root Zone Depths 1", "0.1 -0.25 0.4", "is -0.25 m, below 0"),
])
def test_impossible_values(work, key, text, words):
    edit(work, {key: text})
    res = check(work)
    (f,) = res.findings
    assert (f.severity, f.level) == (ERROR, "L1") and words in f.message
    assert f.where["entry"] == key.removesuffix(" 1")
    assert "1 of its entries is impossible or implausible" in res.summary


@pytest.mark.parametrize(("key", "text", "words"), [
    ("Vapor Pressure Deficit 1", "4 4", "is 4 Pa, below 100. DHSVM wants Pa; tables often give"),
    ("Vapor Pressure Deficit 1", "40 40", "is 40 Pa, below 100"),
    ("Max Snow Int Capacity 1", "20", "is 20 m, above 0.1. DHSVM wants metres of water"),
    ("Mass Release Drip Ratio 1", "40", "is 40, above 5. PNNL's cases have 0.4"),
])
def test_implausible_values(work, key, text, words):
    edit(work, {key: text})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (WARNING, "L2") and words in f.message


def test_a_bound_is_a_parameter(work):
    edit(work, {"Max Snow Int Capacity 1": "0.2"})
    assert check(work).outcome == Outcome.FAIL
    assert check(work, max_snow_interception_m=0.3).outcome == Outcome.PASS


def test_where_a_finding_is(work):
    edit(work, {"Root Zone Depths 1": "0.1 0 0", "Overstory Monthly Alb 1": months(
        *[0.2] * 10, 20, 20), "Rpc 1": "0.108 0"})
    found = {f.where["entry"]: f.where for f in check(work).findings}
    assert found["Root Zone Depths"]["zones"] == [2, 3]
    assert found["Overstory Monthly Alb"]["months"] == [11, 12]
    assert found["Rpc"]["layers"] == [2]


def test_classes_outside_the_basin_are_not_judged(work):
    edit(work, {"Vapor Pressure Deficit 2": "4", "Moisture Threshold 2": "13"})
    assert check(work).outcome == Outcome.PASS
    write_veg_map(work, np.where(synthetic_mask() > 0, 1, 2))  # class 2 outside the basin only
    assert check(work).outcome == Outcome.PASS
    grass_everywhere(work)
    assert {f.where["entry"] for f in check(work).findings} == {"Vapor Pressure Deficit",
                                                                "Moisture Threshold"}


def test_a_minimum_resistance_above_the_maximum(work):
    edit(work, {"Minimum Resistance 1": "660 3001"})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (ERROR, "L1")
    assert "of vegetation class 1 (3001 s/m) is above the maximum (3000 s/m)" in f.message
    edit(work, {"Minimum Resistance 1": "660 3000"})
    assert check(work).outcome == Outcome.PASS


def test_a_class_without_root_zones(work):
    edit(work, {"Number of Root Zones 1": "0"})
    (f,) = check(work).findings
    assert (f.severity, f.level) == (ERROR, "L1")
    assert "vegetation class 1 has no root zone" in f.message
    assert check(work, "VEG-003").outcome == Outcome.SKIP
    edit(work, {"Number of Root Zones 1": "3", "Number of Root Zones 2": "0"})
    assert check(work).outcome == Outcome.PASS  # not in the basin


def test_the_table_is_not_used_where_a_map_gives_the_cover(work):
    edit(work, {"Fractional Coverage 1": "0"})
    insert(work, "Vegetation FC Map File = input/cover.bin")
    res = check(work)
    (f,) = res.findings
    assert res.outcome == Outcome.PASS and f.severity == INFO
    assert "only where the map of the cover (Vegetation FC Map File) has no value" in f.message
    edit(work, {"Vegetation FC Map File": "none"})
    assert check(work).outcome == Outcome.FAIL


# ------------------------------------------------------------------ VEG-002
def test_leaf_area_of_the_synthetic_case(work):
    res = check(work, "VEG-002")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == ("leaf area index in the basin: overstory 0.5 to 5.4, understory "
                           "0.7 to 2.1")
    peaks = res.metrics["peak_months_from_january"]
    assert peaks["Overstory"][1] == pytest.approx(6.74, abs=0.01)  # the end of July
    assert res.metrics["highest"] == pytest.approx({"Overstory": 5.4, "Understory": 2.1})


@pytest.mark.parametrize(("lai", "words"), [
    (months(0, 0, 0, 1, 3, 5, 5, 5, 4, 2, 1, 0), "is 0 in January, February, March, December;"),
    (months(5, 5, 5, 5, 5, 5, 0, 5, 5, 5, 5, 5), "is 0 in July;"),
    (months(0), "is 0 in every month;"),
])
def test_dhsvm_stops_on_trees_without_leaves(work, lai, words):
    edit(work, {"Overstory Monthly LAI 1": lai})
    (f,) = check(work, "VEG-002").findings
    assert (f.severity, f.level) == (ERROR, "L0") and words in f.message
    assert "'Overstory LAI must be > 0', exit 255" in f.message
    assert check(work).outcome == Outcome.PASS  # not a matter of VEG-001
    grass_everywhere(work)  # DHSVM looks at the classes in the basin only
    assert check(work, "VEG-002").outcome == Outcome.PASS


@pytest.mark.parametrize(("key", "lai", "severity", "words"), [
    ("Overstory Monthly LAI 1", months(-1), ERROR, "is -1, below 0, which is not possible"),
    ("Understory Monthly LAI 1", months("nan"), ERROR, "is nan, not a finite number"),
    ("Overstory Monthly LAI 1", months(50), WARNING, "is 50, above 12. A leaf area index is"),
    ("Understory Monthly LAI 1", months(7, 7, 10, 17, 21, 21, 21, 21, 17, 14, 10, 7), WARNING,
     "is 14 to 21, above 12"),
])
def test_impossible_and_implausible_leaf_area(work, key, lai, severity, words):
    edit(work, {key: lai})
    (f,) = check(work, "VEG-002").findings
    assert f.severity == severity and words in f.message
    assert f.level == ("L1" if severity == ERROR else "L2")


def test_an_understory_that_never_has_leaves(work):
    edit(work, {"Understory Monthly LAI 1": months(0)})
    (f,) = check(work, "VEG-002").findings
    assert (f.severity, f.level) == (WARNING, "L2") and "is 0 in every month" in f.message
    edit(work, {"Understory Monthly LAI 1": months(0, 0, 0, 1, 2, 2, 2, 2, 1, 0, 0, 0)})
    assert check(work, "VEG-002").outcome == Outcome.PASS


def test_a_leaf_area_that_starts_in_october(work):
    lai = [0.5, 0.5, 0.6, 1.0, 3.5, 5.2, 5.4, 5.2, 4.6, 2.0, 0.7, 0.5]
    edit(work, {"Overstory Monthly LAI 1": months(*lai[9:], *lai[:9])})
    (f,) = check(work, "VEG-002").findings
    assert (f.severity, f.level) == (WARNING, "L2") and f.where["classes"] == [1]
    assert "is highest around late October, at latitude 45.16. DHSVM reads the 12" in f.message
    # the same list is right on the other side of the equator only half a year away
    for latitude, outcome in (("-45", Outcome.PASS), ("29.9", Outcome.PASS), ("", Outcome.PASS),
                              ("30.1", Outcome.FAIL)):
        edit(work, {"Center Latitude": latitude}, section="AREA")
        got = check(work, "VEG-002")
        late = [f for f in got.findings if f.where["entry"] == "Overstory Monthly LAI"]
        assert bool(late) == (outcome == Outcome.FAIL), latitude


def test_a_northern_leaf_area_in_the_southern_hemisphere(work):
    edit(work, {"Center Latitude": "-38"}, section="AREA")
    found = check(work, "VEG-002").findings
    assert [f.where["entry"] for f in found] == ["Overstory Monthly LAI",
                                                 "Understory Monthly LAI"]
    assert "highest around late July, at latitude -38" in found[0].message
    lai = [0.5, 0.5, 0.6, 1.0, 3.5, 5.2, 5.4, 5.2, 4.6, 2.0, 0.7, 0.5]
    south = months(*lai[6:], *lai[:6])
    edit(work, {"Overstory Monthly LAI 1": south, "Understory Monthly LAI 1": south})
    assert check(work, "VEG-002").outcome == Outcome.PASS


@pytest.mark.parametrize(("name", "lai"), [
    ("grass that dries out in summer", [1.0, 1.5, 2.5, 3, 1.5, .5, .2, .2, .2, .2, .3, .6]),
    ("winter wheat", [.5, .6, 1.5, 3.5, 4.5, 2, .3, .2, .2, .3, .4, .5]),
    ("maize", [.1, .1, .1, .1, .3, 1.8, 4.8, 5, 3, .5, .1, .1]),
    ("monsoon", [.4, .4, .4, .4, .5, .8, 1.6, 2.4, 2.3, 1.4, .7, .5]),
    ("evergreen conifers", [4.5, 4.5, 4.6, 4.8, 5.2, 5.6, 5.8, 5.6, 5.3, 5.0, 4.7, 4.5]),
    ("hardly any season, highest in November", [5, 5, 5, 5, 5, 5, 5, 5, 5.2, 5.4, 5.4, 5.2]),
])
def test_natural_seasons_pass(work, name, lai):
    edit(work, {"Overstory Monthly LAI 1": months(*lai)})
    assert check(work, "VEG-002").outcome == Outcome.PASS


def test_the_season_measure():
    wave = [1 + np.cos(2 * np.pi * (m + 0.5 - 7.25) / 12) / 2 for m in range(12)]
    assert _peak(wave) == pytest.approx((7.25, 0.5))
    assert _peak([3.0] * 12)[1] == pytest.approx(0) and _peak([0.0] * 12)[1] == 0
    assert [_when(p) for p in (0.1, 6.5, 9.9, 11.99)] == [
        "early January", "mid-July", "late October", "late December"]


def test_the_leaf_area_of_the_table_where_a_map_gives_it(work):
    insert(work, "Vegetation LAI Map File = input/lai.bin")
    edit(work, {"Overstory Monthly LAI 1": months(50), "Understory Monthly LAI 1": months(50)})
    over, under = check(work, "VEG-002").findings
    assert over.severity == INFO and "Vegetation LAI Map File) has no value above 0" in over.message
    assert under.severity == WARNING  # the map holds the overstory only


def test_no_leaf_area_without_a_canopy(work):
    edit(work, {"Understory Present 2": "FALSE"})
    grass_everywhere(work)
    res = check(work, "VEG-002")
    assert res.outcome == Outcome.SKIP and check(work, "VEG-003").outcome == Outcome.SKIP
    assert check(work, "VEG-006").outcome == Outcome.PASS


# ------------------------------------------------------------------ VEG-003
def test_root_fractions_of_the_synthetic_case(work):
    res = check(work, "VEG-003")
    assert res.outcome == Outcome.PASS and res.metrics["sums"] == {
        "Overstory": {1: 1.0}, "Understory": {1: 1.0}}


@pytest.mark.parametrize(("shares", "words"), [
    ("0.2 0.6 1.0", "adds up to 1.8, not 1. The list looks cumulative; DHSVM wants the share"),
    ("0.1 0.2 0.2", "adds up to 0.5, not 1. DHSVM does not test the sum: it multiplies"),
    ("20 40 40", "adds up to 100, not 1. Are these percentages?"),
    ("0.4 0.4 0.4", "adds up to 1.2, not 1. DHSVM"),
    ("0 0 0", "adds up to 0, not 1. DHSVM"),
    ("-0.2 0.6 0.6", "is -0.2 0.6 0.6. A share of the roots cannot be below 0"),
    ("0.2 nan 0.4", "is 0.2 nan 0.4. A share"),
])
def test_wrong_root_fractions(work, shares, words):
    edit(work, {"Overstory Root Fraction 1": shares})
    (f,) = check(work, "VEG-003").findings
    assert (f.severity, f.level) == (ERROR, "L1") and words in f.message
    assert f.where == {"entry": "Overstory Root Fraction", "classes": [1]}


def test_root_fractions_may_be_rounded(work):
    for shares, outcome in (("0.33 0.33 0.33", Outcome.PASS), ("0.33 0.33 0.32", Outcome.FAIL)):
        edit(work, {"Understory Root Fraction 1": shares})
        assert check(work, "VEG-003").outcome == outcome
    assert check(work, "VEG-003", tolerance=0.03).outcome == Outcome.PASS


# ------------------------------------------------------------------ VEG-004
@pytest.mark.parametrize(("name", "glacier"), [
    ("Glacier", True), ("glacier/ice", True), ("GLACIERS", True), ("Glaciated terrain", False),
    ("Perennial Ice/Snow", False), ("Old glacier forefield", False),
])
def test_a_class_becomes_a_glacier_by_its_name(work, name, glacier):
    edit(work, {"Vegetation Description 1": name})
    res = check(work, "VEG-004")
    assert res.metrics["glacier_cells"] == (BASIN if glacier else 0)
    if glacier:
        (f,) = res.findings
        assert (f.severity, f.level or res.rule.level) == (WARNING, "L1")
        assert f"{BASIN} of {BASIN} basin cells have vegetation class 1" in f.message
    else:
        assert res.outcome == Outcome.PASS and not res.findings


def test_a_glacier_class_matters_on_the_map_only(work):
    edit(work, {"Vegetation Description 2": "Glacier"})
    res = check(work, "VEG-004")
    assert res.outcome == Outcome.PASS
    assert res.summary == f"0 of {BASIN} basin cells are a glacier to DHSVM"
    classes = np.ones((NROWS, NCOLS))
    classes[0, 0], classes[5, 3:5] = 2, 2  # one cell outside the basin, two inside
    write_veg_map(work, classes)
    (f,) = check(work, "VEG-004").findings
    assert f.where == {"classes": [2], "n_cells": 2}
    assert check(work, "VEG-004", max_glacier_share=0.02).outcome == Outcome.PASS  # it is one


# ------------------------------------------------------------------ VEG-005
def routing_records():
    """A record for every basin cell; its runoff goes to the outlet cell (15, 6)."""
    return [[int(r), int(c), 15, 6] for r, c in np.argwhere(synthetic_mask() > 0)]


def write_routing(work, records):
    (work / "input" / "impervious.txt").write_text(
        "".join(" ".join(map(str, r)) + " \n" for r in records))


@pytest.fixture
def paved(work):
    edit(work, {"Impervious Fraction 1": "0.05"})
    insert(work, f"{ROUTING} = input/impervious.txt")
    write_routing(work, routing_records())
    return work


def test_no_impervious_area(work):
    res = check(work, "VEG-005")
    assert res.outcome == Outcome.PASS and "no vegetation class has impervious" in res.summary


def test_impervious_area_with_a_routing_file(paved):
    res = check(paved, "VEG-005")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.metrics == {"basin_cells": BASIN, "impervious_cells": BASIN}
    assert check(paved).outcome == Outcome.PASS


def test_impervious_area_without_a_routing_file(paved):
    (paved / "input" / "impervious.txt").unlink()
    (f,) = check(paved, "VEG-005").findings
    assert f.level == "L0" and "cannot be opened; DHSVM stops ('This file was not" in f.message
    edit(paved, {ROUTING: ""})
    (f,) = check(paved, "VEG-005").findings
    assert f.level == "L0" and f"[VEGETATION] {ROUTING} is missing or empty; DHSVM" in f.message
    # a class that is not on the map needs the file too
    edit(paved, {"Impervious Fraction 1": "0", "Impervious Fraction 2": "0.05"})
    (f,) = check(paved, "VEG-005").findings
    assert "vegetation class 2 has an impervious fraction" in f.message


@pytest.mark.parametrize(("change", "words"), [
    (lambda r: r[:-1], f"has {BASIN - 1} records for {BASIN} basin cells; DHSVM stops (exit 63)"),
    (lambda r: [], f"has 0 records for {BASIN} basin cells"),
    (lambda r: r[:3] + [r[4], r[3]] + r[5:], "record 4 of input/impervious.txt is for row 0, "
     "column 5, but basin cell 4 is at row 0, column 4. The file needs"),
    (lambda r: [[c, w, a, b] for w, c, a, b in r], "Row and column look swapped."),
    (lambda r: [[w + 1, c + 1, a, b] for w, c, a, b in r], "record 1 of input/impervious.txt"),
    (lambda r: [["row", "col", "row", "col"], *r], "record 1 of input/impervious.txt is not four "
     "whole numbers ('row'); DHSVM stops (exit 64)"),
    (lambda r: r[:7] + [[*r[7][:3], "6.0"]] + r[8:], "record 8 of input/impervious.txt is not"),
])
def test_routing_files_that_dhsvm_rejects(paved, change, words):
    write_routing(paved, change(routing_records()))
    (f,) = check(paved, "VEG-005").findings
    assert (f.severity, f.level) == (ERROR, "L0") and words in f.message


@pytest.mark.parametrize(("target", "words"), [
    ((15, 0), "go to a cell outside the basin; DHSVM accepts that, and the water is lost"),
    ((5, 0), "go to a cell without a channel"),
    ((NROWS, 6), "go to a cell outside the grid"),
    ((-1, 6), "go to a cell outside the grid"),
])
def test_runoff_that_does_not_reach_a_channel(paved, target, words):
    records = routing_records()
    places = [(r, c) for r, c, *_ in records]
    for cell in ((5, 0), (7, 1), (15, 6)):  # the last one has a channel and keeps its runoff
        records[places.index(cell)][2:] = target
    write_routing(paved, records)
    (f,) = check(paved, "VEG-005").findings
    assert f.level == "L1" and words in f.message
    assert f.where == {"n_cells": 2, "cells": [[5, 0], [7, 1]]}
    assert f"First: row 5, column 0, to row {target[0]}, column {target[1]}" in f.message
    # cells whose class has no impervious area do not use the file
    classes = np.ones((NROWS, NCOLS))
    classes[5, 0] = classes[7, 1] = 2
    write_veg_map(paved, classes)
    assert check(paved, "VEG-005").outcome == Outcome.PASS


def test_impervious_area_without_a_stream_network(paved):
    records = [[r, c, 15, 0] for r, c, *_ in routing_records()]
    write_routing(paved, records)
    assert check(paved, "VEG-005").outcome == Outcome.FAIL
    edit(paved, {"Flow Routing": "UNIT_HYDROGRAPH"}, section="OPTIONS")
    res = check(paved, "VEG-005")
    assert res.outcome == Outcome.PASS and "without a stream network" in res.summary


def test_a_negative_impervious_fraction_needs_the_entry_but_no_file(work):
    edit(work, {"Impervious Fraction 1": "-0.1"})
    (f,) = check(work, "VEG-005").findings
    assert f.level == "L0" and "is missing or empty" in f.message
    insert(work, f"{ROUTING} = nowhere.txt")
    assert check(work, "VEG-005").outcome == Outcome.PASS


# ------------------------------------------------------------------ VEG-006
def test_the_wind_profile_of_the_synthetic_case(work):
    res = check(work, "VEG-006")
    assert res.outcome == Outcome.PASS and res.metrics == {
        "reference_height_m": 40.0, "canopy_heights_m": [20.0]}


@pytest.mark.parametrize(("values", "words"), [
    ({"Height 1": "20 11"}, "ends 8 m above the ground (0.4 times 20 m), below 0.76 times the "
                            "height of the understory (11 m); DHSVM stops"),
    ({"Height 1": "0.5 20"}, "ends 0.2 m above the ground"),  # the two layers swapped
    ({"Trunk Space 1": "0"}, "ends 0 m above the ground (0 times 20 m)"),
    ({"Trunk Space 1": "-0.4"}, "ends -8 m above the ground"),
    ({"Height 1": "0 0.5"}, "ends 0 m above the ground (0.4 times 0 m)"),
])
def test_dhsvm_stops_when_the_trunk_space_is_too_low(work, values, words):
    edit(work, values)
    (f,) = check(work, "VEG-006").findings
    assert (f.severity, f.level) == (ERROR, "L0") and words in f.message and "48)" in f.message
    assert check(work).outcome == Outcome.PASS  # not a matter of VEG-001
    grass_everywhere(work)  # DHSVM computes the profile of every class of the table
    assert check(work, "VEG-006").outcome == Outcome.FAIL


def test_the_trunk_space_without_an_understory(work):
    edit(work, {"Understory Present 1": "FALSE", "Height 1": "20", "Trunk Space 1": "0.0009",
                "Maximum Resistance 1": "5000", "Minimum Resistance 1": "660",
                "Moisture Threshold 1": "0.33", "Vapor Pressure Deficit 1": "4000",
                "Rpc 1": "0.108"})
    (f,) = check(work, "VEG-006").findings
    assert "ends 0.018 m above the ground" in f.message and "roughness of the ground" in f.message
    edit(work, {"Trunk Space 1": "0.0011"})
    assert check(work, "VEG-006").outcome == Outcome.PASS


@pytest.mark.parametrize(("height", "reference", "level", "words"), [
    ("20 0.5", "20", None, ""),
    ("20 0.5", "19.9", "L2", "is 20 m high, above the wind reference height of 19.9 m"),
    ("20 0.5", "15.3", "L2", "above the wind reference height"),
    ("20 0.5", "15.2", "L1", "too high for the wind reference height of 15.2 m"),
    ("20 0.5", "10", "L1", "too high for the wind reference height of 10 m"),
    ("2000 50", "40", "L1", "is 2000 m high, too high for the wind reference height of 40 m"),
    ("20 0", "40", "L1", "the height of vegetation class 1 is 20 and 0 m"),
    ("20 -0.5", "40", "L1", "is 20 and -0.5 m"),
    ("nan 0.5", "40", "L1", "is nan and 0.5 m"),
])
def test_canopy_and_reference_height(work, height, reference, level, words):
    edit(work, {"Height 1": height})
    edit(work, {"Reference Height": reference}, section="CONSTANTS")
    res = check(work, "VEG-006")
    if level is None:
        assert res.outcome == Outcome.PASS and not res.findings
        return
    (f,) = res.findings
    assert f.level == level and words in f.message
    assert f.severity == (WARNING if level == "L2" else ERROR)
    grass_everywhere(work)  # 0.5 m high
    assert check(work, "VEG-006").outcome == Outcome.PASS


def test_the_reference_height_must_be_a_number(work):
    edit(work, {"Reference Height": "40 m"}, section="CONSTANTS")
    res = check(work, "VEG-006")
    assert res.outcome == Outcome.SKIP
    assert "Reference Height is not a number (see DHSVM-CFG-005)" in res.summary


# ---------------------------------------------------------------- mutations
# ----------------------------------------------------------------- VEG-007
def test_a_setup_without_canopy_gaps(work):
    res = check(work, "VEG-007")
    assert res.outcome == Outcome.PASS and res.summary.startswith("the setup has no canopy gaps")


@pytest.mark.parametrize("diameter", [2, 20, 33.85])  # 33.8514 m have the area of a cell
def test_canopy_gaps_that_fit(work, diameter):
    open_the_canopy(work, diameter)
    res = check(work, "VEG-007")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == (f"12 of {BASIN} basin cells have a canopy gap, of {diameter:g} m; 33.85 "
                           "m fit into a cell")
    assert {r.outcome for r in dhsvm.check(work / "INPUT.synthetic", work).results} == {
        Outcome.PASS}  # and the case is a clean one for every other rule


@pytest.mark.parametrize(("diameter", "severity", "level", "words"), [
    (33.86, ERROR, "L1", "are larger than their cell: 33.86 m in diameter, where 33.85 m have the "
                         "area of a cell of 30 m. DHSVM crashes in its first time step"),
    (np.inf, ERROR, "L1", "are larger than their cell: inf m"),
    (1, WARNING, "L2", "have a diameter of 1 m. DHSVM wants metres: a map with 1 where there is a "
                       "gap has next to no effect; first at row 4, column 1"),
])
def test_canopy_gaps_that_do_not_fit(work, diameter, severity, level, words):
    open_the_canopy(work, diameter)
    [f] = check(work, "VEG-007").findings
    assert (f.severity, f.level) == (severity, level)
    assert f.message.startswith("12 of 12 canopy gaps ") and words in f.message
    assert f.values["n_cells"] == 12 and f.where["cells"][0] == [4, 1]


def test_what_is_no_canopy_gap(work):
    """Numbers that are not above 0, cells outside the basin and cells without an overstory."""
    open_the_canopy(work)
    path = work / "input" / "gap.bin"
    gaps = np.fromfile(path, "<f4").reshape(NROWS, NCOLS)
    gaps[4, 1:4] = 0, -9999, np.nan
    gaps[synthetic_mask() == 0] = 100
    gaps.tofile(path)
    res = check(work, "VEG-007")
    assert not res.findings and res.metrics["cells_with_a_gap"] == 9
    classes = np.ones((NROWS, NCOLS), dtype="u1")
    classes[5, 1:4] = 2  # grass
    write_veg_map(work, classes)
    res = check(work, "VEG-007")
    [f] = res.findings
    assert res.outcome == Outcome.PASS and f.severity == INFO
    assert f.message.startswith("3 of 9 canopy gaps lie in cells whose vegetation has no overstory")
    assert res.metrics["cells_with_a_gap"] == 6
    gaps[:] = 0
    gaps.tofile(path)
    assert check(work, "VEG-007").summary == "no basin cell has a canopy gap"
    path.write_bytes(path.read_bytes()[:100])  # DHSVM-MAP-001 has this
    res = check(work, "VEG-007")
    assert res.outcome == Outcome.SKIP and "DHSVM-MAP-001" in res.summary


@pytest.mark.parametrize("name", VEG_MUTATIONS)
def test_vegetation_mutations_are_caught_by_their_rule_only(work, tmp_path, name):
    PREPARE.get(name, lambda work: None)(work)
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, m = mutate_case(case, name, tmp_path / "mut")
    res = {r.rule.id: r for r in dhsvm.check(mutated, work).results}
    assert {i for i, r in res.items() if r.outcome != Outcome.PASS} == set(m.info.targets)


def test_what_the_vegetation_mutations_write(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)

    def entries(name, params=None):
        mutated, m = mutate_case(case, name, tmp_path / "mut", params)
        cfg = DhsvmConfig.read(mutated)
        return {key: cfg.get("VEGETATION", key) for _, key in m.values}

    assert entries("cover-in-percent") == {"Fractional Coverage 1": "80"}
    assert entries("vpd-in-kpa") == {"Vapor Pressure Deficit 1": "4 4",
                                     "Vapor Pressure Deficit 2": "4"}
    assert entries("leafless-overstory") == {
        "Overstory Monthly LAI 1": "0 0 0 1 3.5 5.2 5.4 5.2 4.6 2 0.7 0"}
    october = entries("lai-from-october")
    assert october["Overstory Monthly LAI 1"] == "2 0.7 0.5 0.5 0.5 0.6 1 3.5 5.2 5.4 5.2 4.6"
    assert set(october) == {"Overstory Monthly LAI 1", "Understory Monthly LAI 1",
                            "Understory Monthly LAI 2"}
    assert entries("cumulative-root-fractions") == {
        "Overstory Root Fraction 1": "0.2 0.6 1", "Understory Root Fraction 1": "0.4 1 1",
        "Understory Root Fraction 2": "0.4 1 1"}
    assert entries("glacier-class") == {"Vegetation Description 1": "Glacier"}
    assert entries("impervious-without-file", {"fraction": 0.3}) == {"Impervious Fraction 1": "0.3"}
    assert entries("canopy-height-cm") == {"Height 1": "2000 50", "Height 2": "50"}
    open_the_canopy(work)
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, m = mutate_case(case, "gap-wider-than-its-cell", tmp_path / "mut", {"cells": 1.5})
    gaps = np.fromfile(DhsvmCase(mutated, work).path("VEGETATION", "Canopy Gap Map File"), "<f4")
    assert sorted(set(gaps.tolist())) == [0, 45] and m.changes == ["12 canopy gaps: diameter 45 m"]


def test_vegetation_mutations_need_something_to_change(work, tmp_path):
    def fails(name, words, params=None):
        with pytest.raises(MutationError, match=words):
            mutate_case(DhsvmCase(work / "INPUT.synthetic", work), name, tmp_path / "x", params)

    fails("impervious-without-file", "not above 0", {"fraction": 0})
    fails("gap-wider-than-its-cell", "the setup has no canopy gaps")
    edit(work, {"Overstory Monthly LAI 1": months(5), "Understory Monthly LAI 1": months(3),
                "Understory Monthly LAI 2": months(3)})
    fails("lai-from-october", "no class changes over the year")
    edit(work, {"Overstory Present 1": "FALSE"})
    fails("cover-in-percent", "no vegetation class has the canopy layer")
    fails("canopy-height-cm", "does not hold 1 numbers")
    insert(work, f"{ROUTING} = input/impervious.txt")
    fails("impervious-without-file", "names an Impervious Surface Routing File")


def test_every_vegetation_rule_has_a_mutation():
    targets = {t for name in VEG_MUTATIONS for t in MUTATIONS[name][0].targets}
    assert targets == {f"DHSVM-VEG-00{k}" for k in range(1, 8)}
    assert CELL == 30.0  # the grid the routing records are written for
