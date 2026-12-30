"""What EF5 itself makes of the setups that the rules are about.

Each mutation is run on the small case and on Camp Branch, and each statement of a finding on what
EF5 does is tested here. EF5 is chrimerss/EF5@ac5b513, as ``scripts/build_ef5.sh`` builds it."""

from __future__ import annotations

import csv
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ef5_setups import (
    CAMP_BRANCH,
    NODATA,
    SMALL,
    Got,
    accumulated,
    at_place,
    change,
    conus_case,
    mass_balance_cases,
    run_ef5,
    small_case,
    small_dem,
    steepest,
)

from wader.models import ef5
from wader.models.ef5.grids import read_asc, write_asc, write_tif
from wader.models.ef5.mutate import MUTATIONS, mutate_case

SMALL_CELLS, CAMP_CELLS, CAMP_CELL = 117, 4276, 28.15774

# mm at the outlet, highest flow there in m3/s, cells that EF5 finds, missingQPE
CLEAN = {"small": (9.352, 0.4214, 117, 0), "camp": (3.908, 0.1890, 4276, 0)}
MUTANTS = {
    "grass-directions": {"small": (0, 0, 1, 0), "camp": (0, 0, 1, 0)},
    "whitebox-directions": {"small": (0, 0, 1, 0), "camp": (0, 0, 1, 0)},
    "hole-in-the-directions": {"small": (1.923, 0.0886, 34, 0), "camp": (1.077, 0.0530, 1082, 0)},
    "missing-rain-file": {"small": (6.649, 0.3021, 117, 1), "camp": (3.046, 0.1551, 4276, 1)},
    "missing-pet-file": {"small": (9.653, 0.4364, 117, 0), "camp": (3.922, 0.1898, 4276, 0)},
    "rain-named-after-the-beginning": {"small": (9.374, 0.4223, 117, 1),
                                       "camp": (3.941, 0.1900, 4276, 1)},
    "impervious-grid-in-percent": {"small": (19.43, 1.267, 117, 0),
                                   "camp": (45.09, 6.067, 4276, 0)},
    "impervious-share-as-number": {"small": (9.026, 0.4239, 117, 0),
                                   "camp": (3.948, 0.1899, 4276, 0)},
    "soil-water-as-grid": {"small": (2.582, 0.0907, 117, 0), "camp": (1.040, 0.0548, 4276, 0)},
    "interflow-in-mm": {"small": (3209, 192.2, 117, 0), "camp": (635.5, 2.689, 4276, 0)},
    "soil-capacity-in-m": {"small": (19.40, 0.9159, 117, 0), "camp": (7.925, 0.4132, 4276, 0)},
    "conductivity-in-m-per-s": {"small": (9.320, 0.5109, 117, 0),
                                "camp": (22.16, 2.746, 4276, 0)},
    "whole-capacity-beside-a-grid": {"small": (7.698, 0.3333, 117, 0),
                                     "camp": (3.495, 0.1778, 4276, 0)},
}


def compare(got: Got, which: str, wanted: tuple) -> None:
    cells, cell = (SMALL_CELLS, 100.0) if which == "small" else (CAMP_CELLS, CAMP_CELL)
    depth, highest, found, missing = wanted
    assert got.ended, got.log[-2000:]
    assert got.depth("outlet", cells, cell) == pytest.approx(depth, rel=2e-3, abs=2e-3)
    assert max(got.flow["outlet"]) == pytest.approx(highest, rel=2e-3, abs=2e-4)
    assert got.walked[0][:2] == ("outlet", found) and got.results["missingQPE"] == missing


@pytest.fixture
def cases(small_ef5, camp_branch) -> dict[str, tuple[Path, str]]:
    """The control files and what they have as CO_FILE."""
    return {"small": (small_ef5, "out/flow.csv"), "camp": (camp_branch, "output/discharge.csv")}


# ------------------------------------------------------------------------ clean cases
def test_ef5_runs_the_clean_cases(ef5_bin, cases, tmp_path):
    for which, (control, flow) in cases.items():
        got = run_ef5(ef5_bin, control.parent, co_file=flow)
        compare(got, which, CLEAN[which])
        assert not got.errors


def test_camp_branch_gives_the_flow_that_came_with_it(ef5_bin, camp_branch):
    """All 39 gauges and 240 steps, as the preprocessor's own run left them."""
    got = run_ef5(ef5_bin, camp_branch.parent, co_file="output/discharge.csv")
    with open(CAMP_BRANCH / "flow.csv", newline="") as f:
        (_, *gauges), *lines = csv.reader(f)
    assert len(gauges) == 39 and set(gauges) == got.flow.keys() and len(lines) == 240
    litres = np.array([line[1:] for line in lines], "f8")
    for gauge, values in zip(gauges, litres.T, strict=True):
        assert got.flow[gauge] == pytest.approx(values / 1000, rel=1e-3, abs=1e-6), gauge


def test_ef5s_own_basins(ef5_bin, tmp_path):
    """The setups of EF5's mass-balance test are clean but for the files of rain: they have the
    one of the first hour, because EF5 takes no rain for the others."""
    controls = mass_balance_cases(ef5_bin, tmp_path / "balance")
    assert len(controls) == 4
    for name, control in controls.items():
        results = {r.rule.id: r for r in ef5.check(control, control.parent).results}
        assert [i for i, r in results.items() if r.findings] == ["EF5-MET-001"], name
        if "60_min" in name:  # the others take EF5 up to a minute
            got = run_ef5(ef5_bin, control.parent, control, co_file="none.csv")
            missing = results["EF5-MET-001"].metrics["precip"]["missing"]
            assert got.ended and got.results["missingQPE"] == missing > 700
            assert got.walked == [("out", 10_000, 10_000)]


def test_ef5s_own_domain(ef5_bin, tmp_path):
    """The other test of EF5, in small: CRESTPHYS on a geographic grid with hundreds of gauges at
    the coast. It is clean, and EF5 finds the same cells above each gauge."""
    control = conus_case(ef5_bin, tmp_path / "conus")
    case = ef5.Case(control, control.parent)
    for result in ef5.check(control, control.parent).results:
        assert result.outcome == "pass" and not result.findings, result
    got = run_ef5(ef5_bin, control.parent)
    assert got.ended and not got.errors and got.results["missingQPE"] == 0
    # EF5 does not say in which order it takes gauges with the same flow accumulation
    theirs, before = {}, (0, 0)
    for name, count, room in got.walked:
        theirs[name] = (count - before[0], room - before[1])
        before = count, room
    [task] = case.tasks
    mine = {w.gauge.gauge.name: (w.cells, w.gauge.accumulation) for w in case.carved(task).walks}
    assert theirs == mine and len(mine) > 500


# ------------------------------------------------------------------------ the mutations
def test_every_ef5_mutation_has_an_experiment():
    assert MUTANTS.keys() == MUTATIONS.keys()
    for name, (info, _) in MUTATIONS.items():
        assert "exit status 0" in info.ef5, name


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_ef5_runs_every_mutant(ef5_bin, cases, tmp_path, name):
    """EF5 ends every one with exit status 0, and gives other numbers."""
    for which, (control, flow) in cases.items():
        case = ef5.Case(control, control.parent)
        mutant, _ = mutate_case(case, name, tmp_path / "mutants" / which)
        got = run_ef5(ef5_bin, control.parent, mutant, flow)
        compare(got, which, MUTANTS[name][which])
        # with fewer cells other gauges lie above none, and lack parameters; else no error at all
        assert all("lacks a water balance parameter set" in e for e in got.errors)
        assert not got.errors or name.endswith("directions")
        assert (got.missing("PET") != []) == (name == "missing-pet-file")


def test_with_one_gauge_ef5_says_nothing_of_wrong_directions(ef5_bin, small_ef5, tmp_path):
    small_ef5.write_text(SMALL.replace("GAUGE=outlet\nGAUGE=inner\n", "GAUGE=outlet\n"))
    for name in ("grass-directions", "whitebox-directions", "hole-in-the-directions"):
        mutant, _ = mutate_case(ef5.Case(small_ef5, small_ef5.parent), name, tmp_path / "mutants")
        got = run_ef5(ef5_bin, small_ef5.parent, mutant)
        assert got.ended and not got.errors and "WARNING" not in got.log


# ------------------------------------------------------------------------ crashes and stops
def terrain(control: Path, **grids: np.ndarray) -> None:
    for name, data in grids.items():
        write_asc(control.parent / f"{name}.asc", data, at_place(data))


def test_ef5_crashes_as_the_rule_says(ef5_bin, small_ef5):
    """A gauge on a cell without a value, in a loop, or with LAT and LON beside the grid and no
    other gauge; and a flow accumulation that makes too little room."""
    alone = SMALL.replace("GAUGE=outlet\nGAUGE=inner\n", "GAUGE=outlet\n")
    dem, ddm = small_dem(), steepest(small_dem())
    fam = accumulated(ddm)
    loop = ddm.copy()
    loop[11, 5] = 64
    outlet = "CELLX=5\nCELLY=11\n"
    for text, grids in (
            (alone.replace(outlet, "CELLX=0\nCELLY=11\n"), {}),
            (alone.replace(outlet, "LAT=35.17\nLON=-83.55\n"), {}),
            (SMALL, {"ddm": loop}),
            (SMALL, {"ddm": ddm, "fam": np.where(fam > 0, fam - 1, fam)}),
            (SMALL, {"fam": np.where(fam > 0, fam * 0.01, fam).astype("f4")})):
        small_ef5.write_text(text)
        terrain(small_ef5, **grids)
        got = run_ef5(ef5_bin, small_ef5.parent)
        assert got.status < 0 and not got.results
        [net] = [r for r in ef5.check(small_ef5, small_ef5.parent).results
                 if r.rule.id == "EF5-NET-001"]
        assert "crashes" in net.findings[0].message
    terrain(small_ef5, dem=dem, ddm=ddm, fam=np.where(fam > 0, fam - 1, fam))
    small_ef5.write_text(change(SMALL, SELFFAM="false", TH="7"))  # TH counts the same way
    compare(run_ef5(ef5_bin, small_ef5.parent), "small", CLEAN["small"])


def test_a_loop_cuts_off_what_is_above_it(ef5_bin, small_ef5):
    """Two cells of the main stem drain into each other. EF5 does not see it, and finds the cells
    below them."""
    loop = steepest(small_dem())
    loop[8, 5] = 64  # to the north, where its water comes from
    terrain(small_ef5, ddm=loop)
    got = run_ef5(ef5_bin, small_ef5.parent)
    assert got.ended and got.walked == [("outlet", 54, 117)]


def test_a_gauge_beside_the_grid(ef5_bin, camp_branch):
    """One of 39 by LAT and LON: EF5 leaves it out. The outlet by CELLX and CELLY: EF5 crashes, or
    goes on with what it finds in its memory."""
    text = camp_branch.read_text()
    first = text[text.index("[Gauge reach_1]"): text.index("[Gauge reach_2]")]
    camp_branch.write_text(text.replace(first, "[Gauge reach_1]\nLAT=35.17\nLON=-83.55\n"
                                               "WANTCO=true\n\n"))
    got = run_ef5(ef5_bin, camp_branch.parent, co_file="output/discharge.csv")
    assert "Gauge reach_1 is outside the basic grid domain!" in got.log
    compare(got, "camp", CLEAN["camp"])
    for column, row in ((84, 69), (69, 76), (69, 5000)):
        camp_branch.write_text(text.replace("CELLX=69 ", f"CELLX={column} ", 1).replace(
            "CELLY=69 ", f"CELLY={row} ", 1))
        got = run_ef5(ef5_bin, camp_branch.parent, co_file="output/discharge.csv")
        assert got.status < 0 or got.walked != [("outlet", CAMP_CELLS, CAMP_CELLS)]


def test_ef5_stops_and_ends_with_exit_status_0(ef5_bin, small_ef5):
    """Codes of the other coding, and rain that comes more often than the time steps: no flow is
    written at all."""
    for change_, error in (
            ({"ESRIDDM": "false"}, "Was expecting a simple Drainage Direction Map and got invalid "
                                   "values!"),
            ({"TIMESTEP": "2h"}, "The time step for precipitation must be greater or equal to the "
                                 "overall time step.")):
        small_ef5.write_text(change(SMALL, **change_))
        got = run_ef5(ef5_bin, small_ef5.parent)
        assert got.status == 0 and got.errors == [error] and not got.flow and not got.results


def test_a_refused_control_file_is_the_only_exit_status_1(ef5_bin, small_ef5):
    small_ef5.write_text(change(SMALL, KE=None))
    got = run_ef5(ef5_bin, small_ef5.parent)
    assert got.status == 1 and not got.flow


# ------------------------------------------------------------------------ weather
def test_files_that_ef5_cannot_read_are_missing_files(ef5_bin, small_ef5):
    """An empty file and one in another format: 'Missing precip file', and no rain."""
    rain = small_ef5.parent / "rain"
    wet = [rain / f"rain_20200228{hour:02}.tif" for hour in (5, 6, 7, 8)]
    whole = wet[0].read_bytes()
    wet[0].write_bytes(b"")
    shutil.copy(small_ef5.parent / "pet" / "pet_20200229.asc", wet[1])
    wet[2].write_bytes(whole[:100])
    got = run_ef5(ef5_bin, small_ef5.parent)
    [met] = [r for r in ef5.check(small_ef5, small_ef5.parent).results
             if r.rule.id == "EF5-MET-001"]
    assert got.missing("precip") == met.findings[0].where["files"] == [
        f"rain/{p.name}" for p in wet[:3]]
    assert got.results["missingQPE"] == 3


def test_ef5_falls_behind_with_a_long_range_step(ef5_bin, small_ef5):
    """Six hours a step, and a file for each hour: EF5 opens the next file at each step, not the
    one of the time that it has reached. Rain of the fifth to eighth hour comes on the next day."""
    small_ef5.write_text(change(SMALL, TIMESTEP="1h\nTIMESTEP_LR=6h\nTIME_BEGIN_LR=2020022802"))
    for path in (small_ef5.parent / "rain").iterdir():
        path.unlink()
    got = run_ef5(ef5_bin, small_ef5.parent)
    assert got.missing("precip")[:4] == [f"rain/rain_202002280{hour}.tif" for hour in (1, 2, 3, 4)]
    assert "2020-02-28 08:00" in got.log and len(got.missing("precip")) == 9


# ------------------------------------------------------------------------ parameters
def test_camp_branch_with_other_numbers(ef5_bin, cases):
    """10% of impervious area, no water in the soil at the start, a comma for the decimals, and 3.6
    mm of interflow."""
    control, name = cases["camp"]
    text = control.read_text()
    for entry, depth in (("IM=10", 7.968), ("IWU=0", 1.040), ("KE=0,8", 4.338), ("KE=0", 4.338),
                         ("ISU=0.001", 4.537)):
        control.write_text(change(text, **dict([entry.split("=")])))
        got = run_ef5(ef5_bin, control.parent, co_file=name)
        assert got.ended and not got.errors
        assert got.depth("outlet", CAMP_CELLS, CAMP_CELL) == pytest.approx(depth, rel=1e-3), entry


def test_camp_branch_with_an_impervious_grid(ef5_bin, cases):
    """What EF5 makes of IM beside a grid in shares of 1 and beside one in percent."""
    control, name = cases["camp"]
    text = control.read_text()
    dem = read_asc(control.parent / "terrain" / "dem.asc")
    for number, value, depth in ((0.01, 0.1, 3.948), (1, 0.1, 7.968), (1, 0.7, 32.589),
                                 (0.01, 0.7, 4.192)):
        write_tif(control.parent / "im.tif", np.where(dem.there, value, NODATA), dem)
        control.write_text(change(text, IM=f"{number}\nIM_GRID=im.tif"))
        got = run_ef5(ef5_bin, control.parent, co_file=name)
        assert got.ended and not got.errors
        assert got.depth("outlet", CAMP_CELLS, CAMP_CELL) == pytest.approx(depth, rel=1e-3)
    # over the upper 40 rows only, and beside the basin: IM=1 alone is all of a cell there
    for east, depth in ((0, 22.721), (100_000, 45.090)):
        write_tif(control.parent / "im.tif", np.full((40, 84), 0.1, "f4"),
                  replace(dem, left=dem.left + east))
        control.write_text(change(text, IM="1\nIM_GRID=im.tif"))
        got = run_ef5(ef5_bin, control.parent, co_file=name)
        assert got.ended and not got.errors
        assert got.depth("outlet", CAMP_CELLS, CAMP_CELL) == pytest.approx(depth, rel=1e-3)


def test_without_routing_there_is_no_flow(ef5_bin, small_ef5):
    """EF5 ends as after a good run. The rule says it in its summary only, so far."""
    linear = ("[LRParamSet linear]\nGAUGE=outlet\nCOEM=50\nRIVER=100\nUNDER=5\nLEAKO=0.5\n"
              "LEAKI=0.1\nTH=50\nISO=0\nISU=0\n\n[Task ")
    for text, says in (
            (change(SMALL, ROUTING=None, ROUTING_PARAM_SET=None), "without ROUTING"),
            (change(SMALL, ROUTING="LR", ROUTING_PARAM_SET="linear").replace("[Task ", linear, 1),
             "with ROUTING=LR")):
        small_ef5.write_text(text)
        got = run_ef5(ef5_bin, small_ef5.parent)
        assert got.ended and not got.errors and max(got.flow["outlet"]) == 0
        [result] = ef5.check(small_ef5, small_ef5.parent, ["EF5-PAR-001"]).results
        assert result.summary.endswith(f"; {says} EF5 gives no flow")


def test_a_grid_without_a_value_in_some_cells(ef5_bin, cases):
    """The rule does not judge them yet. For KE it is the worst mistake of all."""
    control, name = cases["camp"]
    dem = read_asc(control.parent / "terrain" / "dem.asc")
    whole = np.where(dem.there, 1.0, NODATA)
    whole[50:] = NODATA
    write_tif(control.parent / "ke.tif", whole, dem)
    control.write_text(change(control.read_text(), KE="1\nKE_GRID=ke.tif"))
    got = run_ef5(ef5_bin, control.parent, co_file=name)
    assert got.ended and not got.errors
    assert got.depth("outlet", CAMP_CELLS, CAMP_CELL) == pytest.approx(70_104, rel=1e-3)
    [result] = ef5.check(control, control.parent, ["EF5-PAR-001"]).results
    assert result.outcome == "pass" and "KE_GRID has no value in 1,078" in result.summary


def flow(ef5_bin: Path, control: Path, **values: str) -> list[float]:
    control.write_text(change(SMALL, **values))
    got = run_ef5(ef5_bin, control.parent)
    assert got.ended
    return got.flow["outlet"]


@pytest.mark.parametrize("wrong, same", [
    ({"IM": "-5"}, {"IM": "0"}), ({"IM": "200"}, {"IM": "100"}), ({"IM": "5%"}, {}),
    ({"IM": "1\nIM_GRID=ten.tif"}, {"IM": "100"}), ({"IM": "0.01\nIM_GRID=ten.tif"}, {"IM": "10"}),
    ({"IM": "1\nIM_GRID=zero.tif"}, {"IM": "1"}),
    ({"WM": "-1", "WM_GRID": None}, {"WM": "100", "WM_GRID": None, "IWU": "0"}),
    ({"B": "-1"}, {}), ({"B": "3"}, None), ({"FC": "-1"}, {"FC": "1"}),
    ({"KE": "0,8"}, {"KE": "0"}), ({"FC": "2mm/h"}, {"FC": "2"}),
    ({"IWU": "-10"}, {"IWU": "0"}), ({"IWU": "60\nIWU_GRID=one.tif"}, {"IWU": "0"}),
    ({"ISU": "1\nISU_GRID=one.tif"}, {}),
    ({"LEAKI": "-1"}, {"LEAKI": "0"}), ({"LEAKI": "20"}, {"LEAKI": "1"}),
    ({"ALPHA": "-3"}, {}), ({"ALPHA0": "-3"}, {}), ({"BETA": "-1"}, {}),
    ({"TH": "-1"}, {"TH": "0"}),
])
def test_ef5_replaces_a_value(ef5_bin, small_ef5, wrong, same):
    """EF5 gives the same flow, digit for digit, as with the value that a finding names. ``same``
    is empty if that is the value of the small case, and None for a value that EF5 takes."""
    for name, value in (("ten", 10), ("zero", 0), ("one", 1)):
        write_tif(small_ef5.parent / f"{name}.tif",
                  np.where(small_dem() == NODATA, NODATA, value).astype("f4"),
                  at_place(small_dem()))
    clean, got = flow(ef5_bin, small_ef5), flow(ef5_bin, small_ef5, **wrong)
    if same is None:
        assert got != clean
    else:
        assert got == flow(ef5_bin, small_ef5, **same)
        assert (got == clean) == (not same)


def test_ef5_loses_the_interflow_without_a_channel(ef5_bin, cases):
    """In Camp Branch all flow is interflow. Without a channel nothing of it comes out; if every
    cell is a channel, all of it runs off at once."""
    control, name = cases["camp"]
    text = control.read_text()
    grid = "TH_GRID=parameters/th.tif"
    assert text.count("\nTH=1 ") == text.count(grid) == 1
    for number, depth in ((1_000_000, 0), (0, 22.157)):
        control.write_text(text.replace("\nTH=1 ", f"\nTH={number} ").replace(grid, "#"))
        got = run_ef5(ef5_bin, control.parent, co_file=name)
        assert got.ended and not got.errors
        assert got.depth("outlet", CAMP_CELLS, CAMP_CELL) == pytest.approx(depth, rel=1e-3,
                                                                           abs=1e-6)


def test_a_flood_gets_slower_if_beta_is_above_1(ef5_bin, small_ef5):
    """EF5 has the area of the water as ALPHA x flow^BETA. With the 5/3 of its manual, where the
    flow is a power of the area, the peak comes later and lower than with 3/5."""
    right = flow(ef5_bin, small_ef5, TH="2")
    wrong = flow(ef5_bin, small_ef5, TH="2", BETA="1.67", ALPHA="5")
    assert max(wrong) < max(right) and wrong.index(max(wrong)) >= right.index(max(right))


def test_crestphys_takes_hmaxaq_in_mm(ef5_bin, tmp_path):
    """0 gives nan and no flow; -1 is replaced by 0.1. EF5's manual has HMAXAQ in metres."""
    more = "KSOIL=0.01\nIGW=20\nHMAXAQ={}\nGWC=0.5\nGWE=2\n"
    flows = {}
    for value in ("0", "-1", "0.1", "50"):
        control = small_case(tmp_path / f"h{value}")
        text = SMALL.replace("[CrestParamSet soil]", "[CrestPhysParamSet soil]").replace(
            "MODEL=CREST\n", "MODEL=CRESTPHYS\n").replace("IWU=60            # %\n",
                                                          "IWU=60\n" + more.format(value))
        control.write_text(text)
        got = run_ef5(ef5_bin, control.parent)
        assert got.ended
        flows[value] = got.flow["outlet"]
        [par] = [r for r in ef5.check(control, control.parent).results
                 if r.rule.id == "EF5-PAR-001"]
        assert (par.outcome == "pass") == (value in ("0.1", "50"))
        assert not par.findings or "HMAXAQ" in par.findings[0].message
    assert not np.nan_to_num(flows["0"]).any()
    # IGW is taken before HMAXAQ is replaced, so the start differs
    assert flows["-1"] != flows["50"] and flows["0.1"] != flows["50"]


def test_a_gauge_without_parameters_ends_the_search(ef5_bin, small_ef5):
    """The outlet leads to no other gauge and has no parameters: EF5 logs an error and has no flow,
    with exit status 0. DEFAULTPARAMSGAUGE helps."""
    text = SMALL.replace("[CrestParamSet soil]\nGAUGE=outlet", "[CrestParamSet soil]\nGAUGE=inner")
    small_ef5.write_text(text)
    got = run_ef5(ef5_bin, small_ef5.parent)
    assert got.status == 0 and got.errors[0] == (
        'Independent basin "outlet" lacks a water balance parameter set!')
    assert not got.walked and not got.results
    small_ef5.write_text(text.replace("CO_FILE=", "DEFAULTPARAMSGAUGE=inner\nCO_FILE="))
    compare(run_ef5(ef5_bin, small_ef5.parent), "small", CLEAN["small"])
