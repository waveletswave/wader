"""STA-003 and STA-004 on the synthetic case: what its state files hold.

What DHSVM does with such numbers is tested in ``test_dhsvm_states.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import (
    FIELD_CAPACITY,
    INPUT_TEMPLATE,
    NCOLS,
    NROWS,
    PREPARE,
    ROOT_DEPTH,
    SOIL_DEPTH,
    STAMP,
    changed,
    lay_snow,
    make_synthetic_case,
    synthetic_dem,
    synthetic_mask,
    wet_the_canopy,
    write_state,
)

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.mutate import MUTATIONS, MutationError, mutate_case
from wader.models.dhsvm.rules.stored import STA_003, STA_004
from wader.models.dhsvm.states import SOIL, read_state, soil_table, start_of_soil

ERROR, WARNING, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO
BASIN = int((synthetic_mask() != 0).sum())
INSIDE, OUTSIDE = (5, 5), (0, 0)
WILTING, PORES = 0.10, (0.45, 0.43, 0.40)  # of the three soil layers, each as thick as
THICK = (0.10, 0.25, 0.40)  # its root zone, m
SOIL_SETS = ["root 1", "root 2", "root 3", "below", "surface temperature", "temperature 1",
             "temperature 2", "temperature 3", "heat", "ground"]
SNOW = {"HasSnow": 1, "LastSnow": 5, "Swq": 0.1, "PackWater": 0, "TPack": -1, "SurfWater": 0.001,
        "TSurf": -2, "ColdContent": 0}
CANOPY_SETS = ["rain 1", "rain 2", "snow 1", "snow 2", "storage"]


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule, **params):
    path = work / "INPUT.synthetic"
    return dhsvm.check(path, work, rules=[rule], params=params).results[0]


def cell(value, elsewhere=0.0, at=INSIDE):
    """A data set with another number in one cell, or in some."""
    out = np.full((NROWS, NCOLS), elsewhere, dtype="<f4")
    out[at] = value
    return out


def soil(work, **sets):
    """Write the soil state: field capacity, but for the data sets that are given."""
    usual = dict.fromkeys(SOIL_SETS, 0.0) | dict.fromkeys(SOIL_SETS[:4], FIELD_CAPACITY)
    given = {name.replace("_", " "): v for name, v in sets.items()}
    assert given.keys() <= usual.keys()
    write_state(work, "Soil", list((usual | given).values()))


def snow(work, **sets):
    assert sets.keys() <= SNOW.keys()
    write_state(work, "Snow", list((SNOW | sets).values()))


def canopy(work, **sets):
    usual = dict.fromkeys(CANOPY_SETS, 0.0)
    given = {name.replace("_", " "): v for name, v in sets.items()}
    assert given.keys() <= usual.keys()
    write_state(work, "Interception", list((usual | given).values()))


def said(res):
    """(severity, level, number of cells) of each finding."""
    return [(f.severity, f.level, f.where.get("n_cells")) for f in res.findings]


# ------------------------------------------------------------------------ STA-003
def test_a_soil_at_field_capacity(work):
    res = check(work, "STA-003")
    assert res.outcome == Outcome.PASS and not res.findings
    water = 1000 * FIELD_CAPACITY * SOIL_DEPTH
    assert res.summary == (f"DHSVM starts with {water:.0f} mm of water in the soil and 0 mm on "
                           f"the ground, as a mean over {BASIN} basin cells")
    assert res.metrics["soil_water_mm"] == pytest.approx(water, abs=1e-3)
    assert res.metrics["basin_cells"] == res.metrics["cells_with_a_known_soil"] == BASIN
    assert not any(res.metrics[k] for k in (
        "cells_without_a_number", "dropped_mm", "lacking_below_the_roots_mm",
        "added_to_the_roots_mm", "ground_water_mm"))


@pytest.mark.parametrize("name", ["root 1", "root 3", "below", "ground"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_cell_without_a_number(work, name, value):
    usual = 0 if name == "ground" else FIELD_CAPACITY
    soil(work, **{name: cell(value, usual)})
    res = check(work, "STA-003")
    assert said(res) == [(ERROR, "L1", 1)]
    [f] = res.findings
    assert f.message.startswith(f"1 of {BASIN} basin cells has no number for the water in the soil "
                                "or on the ground (nan or infinite), first at row 5, column 5.")
    assert res.metrics["cells_without_a_number"] == 1
    assert all(abs(v) < 400 for v in res.metrics.values())  # no nan, and no infinite sum


def test_numbers_that_dhsvm_does_not_use(work):
    """Temperatures and the heat storage, and all numbers outside the basin."""
    for value in (np.nan, -9999, 1e4):
        soil(work, **dict.fromkeys(SOIL_SETS[4:9], value))
        assert check(work, "STA-003").outcome == Outcome.PASS
        soil(work, **{name: cell(value, FIELD_CAPACITY if k < 4 else 0, OUTSIDE)
                      for k, name in enumerate(SOIL_SETS)})
        assert check(work, "STA-003").outcome == Outcome.PASS


def test_the_surface_temperature_counts_with_a_heat_flux(work):
    path = work / "INPUT.synthetic"
    path.write_text(changed({("OPTIONS", "Sensible Heat Flux"): "TRUE"}))
    soil(work, surface_temperature=cell(np.nan))
    [f] = check(work, "STA-003").findings
    assert (f.severity, f.level) == (ERROR, "L1") and "temperature of the soil surface" in f.message
    soil(work, temperature_1=np.nan, heat=np.nan, surface_temperature=-9999)
    assert not check(work, "STA-003").findings  # DHSVM computes the first anew


def test_a_negative_water_content(work):
    soil(work, **dict.fromkeys(SOIL_SETS[:4], -9999))
    res = check(work, "STA-003")
    negative, _ = res.findings
    assert said(res) == [(ERROR, "L1", BASIN), (WARNING, "L1", BASIN)]
    assert ("down to -9,999 m3/m3 in the root zones and below the roots, first at row 0, "
            "column 1. DHSVM takes the wilting point instead") in negative.message
    assert "-9999 is the mark for missing data" in negative.message
    # what DHSVM starts with: the wilting point in the root zones, and nothing below them
    assert res.metrics["soil_water_mm"] == pytest.approx(1000 * WILTING * ROOT_DEPTH, abs=1e-3)
    assert res.metrics["lacking_below_the_roots_mm"] == pytest.approx(
        1000 * FIELD_CAPACITY * (SOIL_DEPTH - ROOT_DEPTH), abs=1e-3)

    soil(work, root_2=cell(-0.5, FIELD_CAPACITY))
    [f] = check(work, "STA-003").findings
    assert f.where["cells"] == [list(INSIDE)] and f.values["lowest"] == -0.5
    assert "down to -0.5 m3/m3 in root zone 2, first" in f.message and "9999" not in f.message
    soil(work, below=cell(-1e-7, FIELD_CAPACITY))
    assert not check(work, "STA-003").findings


def test_a_negative_depth_of_water_on_the_ground(work):
    soil(work, ground=cell(-0.1))
    [f] = check(work, "STA-003").findings
    assert (f.severity, f.level) == (ERROR, "L1")
    assert "a negative depth of water on the ground, down to -0.1 m" in f.message


def test_more_water_than_the_pores_can_hold(work):
    # below the roots 0.02 too much: 15 mm, for which the root zones have room
    soil(work, below=PORES[2] + 0.02)
    res = check(work, "STA-003")
    assert said(res) == [(WARNING, "L1", BASIN)] and res.metrics["dropped_mm"] == 0
    assert ("up to 0.42 m3/m3 below the roots, where the porosity is 0.4 (row 0, column 1)"
            in res.findings[0].message)
    assert "The state was made for a soil with more pores" in res.findings[0].message
    # full root zones as well: all of the 15 mm are lost
    full = dict(zip(SOIL_SETS, PORES, strict=False))
    soil(work, **full, below=PORES[2] + 0.02)
    res = check(work, "STA-003")
    assert said(res) == [(ERROR, "L1", BASIN)]
    assert res.metrics["dropped_mm"] == pytest.approx(15, abs=1e-3)
    assert "drops what finds no room in the soil of its cell, 15 mm over the" in (
        res.findings[0].message)
    assert check(work, "STA-003", max_change_mm="16").findings[0].severity == WARNING
    soil(work, root_2=0.45)  # less than the porosity of the first layer
    [f] = check(work, "STA-003").findings
    assert "up to 0.45 m3/m3 in root zone 2, where the porosity is 0.43" in f.message
    # in one cell: less than 1 mm over the basin
    soil(work, **full, below=cell(PORES[2] + 0.02, PORES[2]))
    assert said(check(work, "STA-003")) == [(WARNING, "L1", 1)]
    soil(work, **full, below=PORES[2])
    assert not check(work, "STA-003").findings
    # percent
    soil(work, **dict.fromkeys(SOIL_SETS[:4], 21))
    [f] = check(work, "STA-003").findings
    assert f.severity == ERROR and "is this percent, or mm of water?" in f.message


def test_less_water_than_the_field_capacity_below_the_roots(work):
    thick = SOIL_DEPTH - ROOT_DEPTH
    for lack, found in ((0.9, []), (1.1, [(WARNING, "L1", BASIN)])):  # mm
        soil(work, below=FIELD_CAPACITY - lack / 1000 / thick)
        res = check(work, "STA-003")
        assert said(res) == found
        assert res.metrics["lacking_below_the_roots_mm"] == pytest.approx(lack, abs=1e-3)
    assert "1.1 mm over the basin. DHSVM does not make up for it" in res.findings[0].message
    assert check(work, "STA-003", max_change_mm="2").outcome == Outcome.PASS
    soil(work, root_3=WILTING)  # a root zone may be drier than that
    assert not check(work, "STA-003").findings


def test_root_zones_drier_than_the_wilting_point(work):
    """DHSVM raises them to the wilting point of the lowest one."""
    for lack, found in ((0.9, []), (1.1, [(WARNING, "L1", BASIN)])):  # mm in the lowest
        soil(work, root_3=WILTING - lack / 1000 / THICK[2])
        res = check(work, "STA-003")
        assert said(res) == found
        assert res.metrics["added_to_the_roots_mm"] == pytest.approx(lack, abs=1e-3)
    assert res.findings[0].message.endswith(
        "DHSVM raises them to it, which adds 1.1 mm of water over the basin. The limit is 1 mm "
        "(max_change_mm)")


def test_water_on_the_ground_that_runs_off(work):
    for depth, found in ((0.009, []), (0.011, [(WARNING, "L2", None)])):
        soil(work, ground=depth)
        res = check(work, "STA-003")
        assert said(res) == found
        assert res.metrics["ground_water_mm"] == pytest.approx(1000 * depth, abs=1e-3)
    assert res.metrics["ground_water_that_runs_off_mm"] == pytest.approx(11, abs=1e-3)
    assert res.findings[0].message.startswith(
        "11 mm of water stand on the ground, as a mean over the basin, and 11 mm of them have a "
        "way to a channel")
    assert check(work, "STA-003", max_ground_water_mm="12").outcome == Outcome.PASS
    [f] = check(work, "STA-003", max_ground_water_mm="0.5").findings
    assert "The limit is 0.5 mm (max_ground_water_mm)" in f.message


def test_water_that_stands_in_a_dead_end(work):
    """A hole in the ground that has all of the water keeps it."""
    dem = synthetic_dem()
    dem[4:7, 1:4] -= 100
    dem[5, 2] -= 10
    dem.tofile(work / "input" / "dem.bin")
    soil(work, ground=cell(100.0, at=(5, 2)))
    res = check(work, "STA-003")
    assert check(work, "NET-014").metrics["n_places"] == 1
    assert res.outcome == Outcome.PASS and res.metrics["ground_water_mm"] > 500
    assert res.metrics["ground_water_that_runs_off_mm"] == pytest.approx(0, abs=1e-3)
    soil(work, ground=cell(100.0, at=(4, 9)))  # on a slope
    [f] = check(work, "STA-003").findings
    assert f.where == {"cells": [[4, 9]]} and "The deepest of them stand 100 m deep" in f.message


def test_soils_that_other_rules_report_are_left_out(work):
    """One cell each with a class that no table has, and with roots down to the bottom."""
    (work / "input" / "veg.bin").write_bytes(cell(7, 1).astype("u1").tobytes())
    cell(ROOT_DEPTH, SOIL_DEPTH, at=(6, 6)).tofile(work / "input" / "soild.bin")
    soil(work, below=cell(np.nan, cell(5, FIELD_CAPACITY, at=(6, 6))))
    res = check(work, "STA-003")
    assert res.metrics["cells_with_a_known_soil"] == BASIN - 2 and not res.findings
    np.full((NROWS, NCOLS), 7, "u1").tofile(work / "input" / "veg.bin")
    res = check(work, "STA-003")
    assert res.outcome == Outcome.SKIP and "see DHSVM-MAP-002" in res.summary


@pytest.mark.parametrize(("kind", "rule"), [("Soil", "STA-003"), ("Snow", "STA-004"),
                                            ("Interception", "STA-004")])
def test_a_file_that_dhsvm_cannot_read_belongs_to_another_rule(work, kind, rule):
    path = work / "state" / f"{kind}.State.{STAMP}.bin"
    path.write_bytes(path.read_bytes()[:-4])
    res = check(work, rule)
    assert res.outcome == Outcome.SKIP and "see DHSVM-STA-001" in res.summary
    path.unlink()
    assert "there is no " in check(work, rule).summary


def test_a_state_for_more_layers_with_the_same_numbers(work):
    """DHSVM takes the right numbers from it, and so do the rules."""
    write_state(work, "Soil", [FIELD_CAPACITY] * 5 + [0] * 7)
    assert check(work, "STA-003").outcome == Outcome.SKIP  # 0.21 is now a temperature
    write_state(work, "Soil", [0] * 12)
    res = check(work, "STA-003")
    assert res.outcome == Outcome.FAIL and res.metrics["lacking_below_the_roots_mm"] > 100


def test_maps_of_the_field_capacity_and_the_porosity(work):
    """They count where they are above 0."""
    path = work / "INPUT.synthetic"
    path.write_text(changed({("SOILS", "Soil Field Capacity File"): "input/capacity.bin",
                             ("SOILS", "Soil Porosity Map File"): "input/pores.bin"}))
    layers = np.stack([cell(0.3, 0)] * 3)
    layers.tofile(work / "input" / "capacity.bin")
    np.stack([cell(0.22, 0, at=(8, 8))] * 3).tofile(work / "input" / "pores.bin")
    soil(work, below=cell(0.23, FIELD_CAPACITY, at=(8, 8)))
    case = DhsvmCase(path, work)
    table = soil_table(case)
    k, j = (int(np.flatnonzero((np.argwhere(case.mask) == at).all(axis=1))[0])
            for at in (INSIDE, (8, 8)))
    assert table.field_capacity[:, k] == pytest.approx([0.3] * 3)
    assert table.field_capacity[:, j] == pytest.approx([FIELD_CAPACITY] * 3)
    assert table.porosity[:, j] == pytest.approx([0.22] * 3)
    assert table.porosity[:, k] == pytest.approx(PORES)
    res = check(work, "STA-003")
    assert [f.where["cells"] for f in res.findings] == [[[8, 8]]]
    assert res.metrics["lacking_below_the_roots_mm"] == pytest.approx(
        1000 * (0.3 - FIELD_CAPACITY) * (SOIL_DEPTH - ROOT_DEPTH) / BASIN, abs=1e-3)
    layers[:2].tofile(work / "input" / "capacity.bin")
    assert "see DHSVM-MAP-001" in check(work, "STA-003").summary


def test_the_water_moves_up_from_below(work):
    """What DHSVM makes of the water contents of one cell (WaterTableDepth.c:84-113)."""
    table = soil_table(DhsvmCase(work / "INPUT.synthetic", work))
    count = table.layers.size
    below = SOIL_DEPTH - ROOT_DEPTH

    def start(*water):
        got = start_of_soil(np.repeat(np.array(water, "<f4")[:, None], count, axis=1), table)
        return [float(v[0]) for v in (*got.roots_taken, got.deep_taken, got.lost)]

    assert start(0.2, 0.2, 0.2, 0.3) == pytest.approx([0.2, 0.2, 0.2, 0.3, 0])
    assert start(-1, 0.05, 0.2, -1) == pytest.approx([0.1, 0.1, 0.2, 0, 0])
    # 30 mm too much below: into the lowest root zone, which gets 0.075 more
    assert start(0.2, 0.2, 0.2, 0.40 + 0.03 / below) == pytest.approx(
        [0.2, 0.2, 0.275, 0.40, 0], abs=1e-5)
    # 100 mm: 80 fill the lowest, and 20 come into the next one
    assert start(0.2, 0.2, 0.2, 0.40 + 0.1 / below) == pytest.approx(
        [0.2, 0.28, 0.40, 0.40, 0], abs=1e-5)
    # too much above, and room below: nothing moves
    assert start(0.6, 0.2, 0.2, 0.3) == pytest.approx([0.6, 0.2, 0.2, 0.3, 0])
    # full below, too much above: that is lost, 0.15 of 100 mm
    assert start(0.6, 0.43, 0.40, 0.40) == pytest.approx([0.45, 0.43, 0.40, 0.40, 0.015], abs=1e-5)


# ------------------------------------------------------------------------ STA-004
def test_snow_and_a_wet_canopy(work):
    res = check(work, "STA-004")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == (f"0 mm of water in the snow, which lies in 0 of {BASIN} basin cells, "
                           "and 0 mm on the canopy, as means over the basin")
    lay_snow(work)
    wet_the_canopy(work)
    res = check(work, "STA-004")
    assert res.outcome == Outcome.PASS and not res.findings
    m = res.metrics
    assert (m["cells_with_snow"], m["coldest_c"]) == (BASIN, -2)
    assert (m["snow_water_mm"], m["liquid_water_mm"], m["canopy_water_mm"]) == pytest.approx(
        (100, 1, 1.3), abs=1e-3)


@pytest.mark.parametrize("name", ["Swq", "PackWater", "TPack", "SurfWater", "TSurf"])
def test_snow_without_a_number(work, name):
    for value in (np.nan, -np.inf):
        snow(work, **{name: cell(value, SNOW[name])})
        [f] = check(work, "STA-004").findings
        assert (f.severity, f.level, f.where["n_cells"]) == (ERROR, "L1", 1)
        assert f"for {name} (" in f.message and "exit 47" in f.message
        snow(work, **{name: cell(value, SNOW[name], OUTSIDE)})
        assert check(work, "STA-004").outcome == Outcome.PASS


def test_numbers_of_the_snow_that_hardly_count(work):
    for value in (np.nan, -9999, 1e6):
        snow(work, LastSnow=value, ColdContent=value, HasSnow=value)
        assert not check(work, "STA-004").findings
    snow(work, HasSnow=0)
    [f] = check(work, "STA-004").findings
    assert f.severity == INFO and "a flag for snow (HasSnow) that does not agree" in f.message
    snow(work, HasSnow=1, Swq=0, SurfWater=0)
    assert [f.severity for f in check(work, "STA-004").findings] == [INFO]


def test_water_in_the_snow_that_cannot_be(work):
    for name in ("Swq", "PackWater", "SurfWater"):
        snow(work, **{name: cell(-9999, SNOW[name])})
        [f] = check(work, "STA-004").findings
        assert (f.severity, f.level, f.where["n_cells"]) == (ERROR, "L1", 1)
        assert "a negative amount of water in the snow, down to -9,999 m" in f.message
    snow(work, PackWater=0.06, SurfWater=0.05)
    [f] = check(work, "STA-004").findings
    assert (f.severity, f.level, f.where["n_cells"]) == (ERROR, "L1", BASIN)
    assert "0.11 m of 0.1 m (PackWater and SurfWater, Swq)" in f.message
    # more than 3% of the ice (Snow Water Capacity) runs off
    for pack, found in ((0.05, True), (0.005, True), (0.002, False)):
        snow(work, PackWater=pack, SurfWater=0.001)
        got = check(work, "STA-004").findings
        assert [f.severity for f in got] == [WARNING] * found
        assert [f.values["runs_off_mm"] for f in got] == pytest.approx(
            [1000 * (pack + 0.001 - 0.03 * (0.1 - pack - 0.001))] * found, abs=1e-3)


def test_temperatures_of_the_snow(work):
    # the surface layer has 125 mm of ice at most: this snow has no lower layer
    snow(work, TPack=5)
    assert not check(work, "STA-004").findings
    snow(work, Swq=0.3, TPack=5)
    [f] = check(work, "STA-004").findings
    assert f.severity == ERROR and f.values["melts_mm"] == pytest.approx(
        0.0062931 * 5 * (299 - 125), abs=1e-2)
    assert "snow warmer than 0 degC, up to 5 degC" in f.message and "kelvin" not in f.message
    snow(work, TSurf=0.5)
    [f] = check(work, "STA-004").findings
    assert f.severity == WARNING and f.values["melts_mm"] < 1
    assert check(work, "STA-004", max_change_mm="0.1").findings[0].severity == ERROR
    snow(work, TPack=272.15, TSurf=271.15)
    [f] = check(work, "STA-004").findings
    assert f.severity == ERROR and f.message.endswith("It wants degC, not kelvin")
    snow(work, TSurf=-81)
    [f] = check(work, "STA-004").findings
    assert (f.severity, f.level) == (ERROR, "L1") and "snow of -81 degC" in f.message
    assert not check(work, "STA-004", min_snow_temperature_c="-90").findings


def test_a_temperature_that_is_in_no_table_of_dhsvm(work):
    """It stops DHSVM as soon as there is snow, so it counts without snow as well."""
    for swq in (0.0, 0.1):
        for value in (-9999, 301):
            snow(work, Swq=swq, HasSnow=int(swq > 0), SurfWater=0, TSurf=cell(value))
            [f] = check(work, "STA-004").findings
            assert (f.severity, f.level, f.where["n_cells"]) == (ERROR, "L0", 1)
            assert f"a snow surface of {value:,} degC (TSurf)" in f.message
    snow(work, Swq=0, HasSnow=0, SurfWater=0, TSurf=280, TPack=-9999)
    assert not check(work, "STA-004").findings


def test_snow_in_mm(work):
    snow(work, Swq=100, SurfWater=1)
    [f] = check(work, "STA-004").findings
    assert (f.severity, f.level) == (WARNING, "L2") and f.values == {"median_m": 100}
    assert "DHSVM wants metres of water, not mm" in f.message
    assert not check(work, "STA-004", max_snow_water_m="200").findings
    snow(work, Swq=cell(80, 0.1))  # where it never melts
    assert not check(work, "STA-004").findings


def test_a_canopy_without_a_number(work):
    for name in CANOPY_SETS[:4]:
        canopy(work, **{name: cell(np.nan)})
        [f] = check(work, "STA-004").findings
        assert (f.severity, f.level, f.where["n_cells"]) == (ERROR, "L1", 1)
    canopy(work, storage=np.nan)
    assert not check(work, "STA-004").findings


def test_more_on_the_canopy_than_it_can_hold(work):
    canopy(work, rain_1=0.2, snow_1=1.0)
    [f] = check(work, "STA-004").findings
    assert (f.severity, f.level) == (ERROR, "L1")
    assert f.values["falls_mm"] == pytest.approx(190 + 900, abs=1e-2)
    assert "up to 0.2 m of water and 1 m of snow" in f.message
    assert not check(work, "STA-004", max_intercepted_rain_mm="201",
                     max_intercepted_snow_mm="1001").findings
    canopy(work, rain_2=cell(0.1))
    [f] = check(work, "STA-004").findings
    assert f.severity == WARNING and f.values["falls_mm"] == pytest.approx(90 / BASIN, abs=1e-3)
    canopy(work, rain_1=0.009, snow_1=0.09)
    assert not check(work, "STA-004").findings
    # the storage of melted snow drips from trees with snow on them only
    canopy(work, storage=0.5)
    assert not check(work, "STA-004").findings
    canopy(work, storage=0.5, snow_1=0.001)
    assert check(work, "STA-004").findings[0].values["falls_mm"] == pytest.approx(490, abs=1e-2)


def test_canopy_layers_come_from_the_class_of_the_cell(work):
    """Class 2 has no overstory, so DHSVM does not look at the second layer of its cells. It
    writes -9999 for it."""
    (work / "input" / "veg.bin").write_bytes(cell(2, 1, at=np.s_[:8]).astype("u1").tobytes())
    upper = cell(-9999, 0, at=np.s_[:8])
    canopy(work, rain_2=upper, snow_2=upper)
    assert not check(work, "STA-004").findings
    canopy(work, rain_2=cell(np.nan, 0, at=np.s_[:8]), snow_2=cell(5, 0, at=np.s_[:8]))
    assert not check(work, "STA-004").findings
    canopy(work, rain_2=-9999, snow_2=-9999)
    [f] = check(work, "STA-004").findings
    assert f.severity == INFO and f.where["n_cells"] == int((synthetic_mask()[8:] != 0).sum())
    assert "The state was made with another vegetation" in f.message


# ---------------------------------------------------------------------- both rules
@pytest.mark.parametrize("name", [n for rule in (STA_003, STA_004) for n in rule.mutations])
def test_mutations_of_a_state_are_caught_by_their_rule_only(work, short_tmp, name):
    PREPARE.get(name, lambda work: None)(work)
    case = DhsvmCase(work / "INPUT.synthetic", work)
    assert {r.outcome for r in dhsvm.check(case.input_path, work).results} == {Outcome.PASS}
    path, m = mutate_case(case, name, short_tmp / "m")
    results = dhsvm.check(path, work).results
    assert {r.rule.id for r in results if r.outcome != Outcome.PASS} == set(m.info.targets)
    assert m.info.targets == MUTATIONS[name][0].targets and len(m.info.targets) == 1


def test_mutations_that_need_water(work, short_tmp):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    for name in ("snow-state-in-kelvin", "canopy-state-in-mm"):
        with pytest.raises(MutationError, match="has no "):
            mutate_case(case, name, short_tmp / "m")
    soil(work, **dict.fromkeys(SOIL_SETS[:4], 0.0))
    with pytest.raises(MutationError, match="no water in the soil state"):
        mutate_case(case, "soil-state-in-percent", short_tmp / "m")


def test_the_number_of_cells_of_a_mutation(work, short_tmp):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    for cells in (1, 20):
        path, _ = mutate_case(case, "nan-in-soil-state", short_tmp / str(cells), {"cells": cells})
        water = read_state(DhsvmCase(path, work), SOIL)
        assert np.isnan(water).sum(axis=1).tolist() == [0, 0, 0, cells, *[0] * 6]


def test_the_limits_have_reasons():
    """The rules are asked to say why each limit is what it is."""
    for rule in (STA_003, STA_004):
        assert rule.reasons.keys() == rule.params.keys()
        assert all(len(why) > 40 for why in rule.reasons.values())
    assert (STA_003.params["max_change_mm"], STA_003.params["max_ground_water_mm"]) == (1, 10)
    assert STA_004.params["max_change_mm"] == STA_003.params["max_change_mm"]
    assert INPUT_TEMPLATE.count("Field Capacity 1     = 0.21 0.21 0.21") == 1  # see conftest
