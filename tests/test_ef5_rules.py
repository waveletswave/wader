"""The rules for EF5, on the small case and on Camp Branch. What EF5 itself makes of such setups is
the matter of ``test_ef5_runs.py``."""

from __future__ import annotations

import gzip
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ef5_setups import (
    COLUMNS,
    NODATA,
    SMALL,
    accumulated,
    at_place,
    change,
    small_dem,
    steepest,
    write_weather,
)

from wader.core import InputProblem, MutationError, Severity, registered_rules
from wader.models import ef5
from wader.models.ef5.control import Control, scan_time
from wader.models.ef5.grids import read_asc, write_asc, write_tif
from wader.models.ef5.mutate import MUTATIONS, mutate_case
from wader.models.ef5.network import CODINGS, ESRI

RULES = ("EF5-MET-001", "EF5-NET-001", "EF5-PAR-001")
OUTLET = "CELLX=5\nCELLY=11\n"  # of the small case


def judged(control: Path, text: str | None = None, **params) -> dict[str, object]:
    """The results of all rules, by their names, with another control file if there is one."""
    if text is not None:
        control.write_text(text)
    report = ef5.check(control, control.parent, None, params)
    return {r.rule.id: r for r in report.results}


def said(results: dict, rule: str) -> list[tuple[str, str, str]]:
    """Severity, level and text of the findings of a rule, which has to be the only one with
    some."""
    assert not any(r.findings for name, r in results.items() if name != f"EF5-{rule}"), results
    return [(f.severity.label, f.level, f.message) for f in results[f"EF5-{rule}"].findings]


def only(results: dict, rule: str) -> tuple[str, str, str]:
    [finding] = said(results, rule)
    return finding


# ---------------------------------------------------------------- all rules together
def test_clean_cases_pass(small_ef5, camp_branch):
    for control in (small_ef5, camp_branch):
        results = judged(control)
        assert tuple(results) == RULES
        for result in results.values():
            assert result.outcome == "pass" and not result.findings, result
    assert results["EF5-NET-001"].summary == (
        "the directions are read as the codes of ESRI; 4,276 of 4,276 cells lead to gauge outlet")
    assert results["EF5-MET-001"].summary == (
        "240 of 240 files of precipitation; 240 of 240 files of evapotranspiration")
    assert results["EF5-PAR-001"].summary == (
        "CREST in 4,276 cells, 0% of them impervious; KW in 4,276 cells")


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_every_mutation_is_caught_by_its_rule_alone(small_ef5, camp_branch, tmp_path, name):
    targets = set(MUTATIONS[name][0].targets)
    for control in (small_ef5, camp_branch):
        case = ef5.Case(control, control.parent)
        path, mutated = mutate_case(case, name, tmp_path / "mutants" / control.parent.name)
        report = ef5.check(path, control.parent)
        assert {r.rule.id for r in report.results if r.outcome != "pass"} == targets, name
        assert {r.rule.id for r in report.results if r.findings} == targets
        assert mutated.changes
        # nothing else in the control file is another one
        old, new = (Control.read(p.read_bytes().decode("latin-1")) for p in (control, path))
        lines = {(h.kind, h.name, e.key, e.value) for h, es in old.sections for e in es}
        others = {(h.kind, h.name, e.key, e.value) for h, es in new.sections for e in es} - lines
        assert 1 <= len(others) <= 2, others


def test_the_rules_say_what_they_rest_on():
    rules = registered_rules("ef5")
    assert tuple(r.info.id for r in rules) == RULES
    caught = {}
    for name, (info, _) in MUTATIONS.items():
        for target in info.targets:
            caught.setdefault(target, []).append(name)
    for rule in rules:
        info = rule.info
        assert info.rationale and info.evidence and all(e.source for e in info.evidence)
        assert set(info.mutations) == set(caught[info.id])
        assert info.reasons.keys() == info.params.keys()


def test_what_cannot_be_judged(small_ef5):
    text = small_ef5.read_text()
    for changed, message in (
            (change(text, KE=None), r"EF5 refuses .* ends with exit status 1; line \d+: .* KE"),
            (text.replace("[Execute]\nTASK=run\n", ""), "has no section .Execute."),
            (text.replace(text[text.index("[Basic]"): text.index("[Prec")], ""), "no section .Ba"),
    ):
        with pytest.raises(InputProblem, match=message):
            judged(small_ef5, changed)
    results = judged(small_ef5, change(text, DEM="none.asc"))
    assert [r.outcome for r in results.values()] == ["pass", "error", "error"]
    assert results["EF5-NET-001"].summary == (
        "EF5 computes nothing and ends with exit status 0: none.asc does not exist")
    results = judged(small_ef5, change(text, STYLE="MAKE_BASIC"))
    assert [r.outcome for r in results.values()] == ["skip", "pass", "skip"]


def test_mutations_that_do_not_fit(small_ef5, tmp_path):
    case = ef5.Case(small_ef5, small_ef5.parent)
    with pytest.raises(MutationError, match="unknown mutation 'none'"):
        mutate_case(case, "none", tmp_path)
    with pytest.raises(MutationError, match="has no parameter count"):
        mutate_case(case, "missing-rain-file", tmp_path, {"count": 2})
    with pytest.raises(MutationError, match="EF5 cannot read the path"):
        mutate_case(case, "missing-rain-file", tmp_path / "a b")
    small_ef5.write_text(small_ef5.read_text().replace(OUTLET, "CELLX=0\nCELLY=11\n"))
    with pytest.raises(MutationError, match="EF5 finds no cells above a gauge"):
        mutate_case(ef5.Case(small_ef5, small_ef5.parent), "hole-in-the-directions", tmp_path)
    small_ef5.write_text(SMALL)
    # a mutant of a mutant could take the place of its files
    mutant, _ = mutate_case(case, "missing-rain-file", tmp_path)
    folder = tmp_path / "precip.missing-rain-file"
    assert len(list(folder.iterdir())) == 47
    with pytest.raises(MutationError, match="is a file of the setup itself; choose another output"):
        mutate_case(ef5.Case(mutant, small_ef5.parent), "missing-rain-file", tmp_path)
    assert len(list(folder.iterdir())) == 47
    text = small_ef5.read_text().replace("WM_GRID=wm.tif\n", "").replace("WM=1 ", "WM=50 ")
    small_ef5.write_text(text)
    assert judged(small_ef5)["EF5-PAR-001"].outcome == "pass"
    case = ef5.Case(small_ef5, small_ef5.parent)
    with pytest.raises(MutationError, match="the case has no grid for WM"):
        mutate_case(case, "whole-capacity-beside-a-grid", tmp_path)


# ----------------------------------------------------------------------- EF5-NET-001
def regrid(control: Path, name: str, data: np.ndarray, nodata: float = -9999) -> None:
    grid = at_place(data)
    grid.nodata = np.float32(nodata)
    write_asc(control.parent / f"{name}.asc", data, grid)


def test_the_wrong_switch(small_ef5):
    severity, level, message = only(judged(small_ef5, change(SMALL, ESRIDDM="false")), "NET-001")
    assert (severity, level) == ("error", "L0")
    assert message == (
        "The directions hold 16 at row 11, column 6, which is no code with ESRIDDM=false; that "
        "goes for 4 cells. EF5 computes nothing and ends with exit status 0. They are the codes of "
        "ESRI. Write ESRIDDM=true.")
    ddm = steepest(small_dem())
    ddm[0, 1] = 0  # a pit, which is one in every coding
    regrid(small_ef5, "ddm", ddm)
    assert "They are the codes of ESRI." in only(judged(small_ef5), "NET-001")[2]


def test_the_minus_of_grass(small_ef5):
    """r.watershed writes a direction with a minus if the water leaves the map there, and the flow
    accumulation with one if water can come from beyond the map."""
    ddm = steepest(small_dem())
    fam = accumulated(ddm)
    codes = {way: code for code, way in CODINGS["GRASS"].items()}
    grass = np.vectorize(lambda code: codes[ESRI[int(code)]] if code in ESRI else NODATA)(ddm)
    grass[11, 5] *= -1  # the outlet
    regrid(small_ef5, "ddm", grass.astype("f4"))
    severity, level, message = only(judged(small_ef5, change(SMALL, ESRIDDM="false")), "NET-001")
    assert (severity, level) == ("error", "L0") and message == (
        "The directions hold -6 at row 11, column 5, which is no code with ESRIDDM=false; that "
        "goes for 1 cell. EF5 computes nothing and ends with exit status 0. They are the codes of "
        "GRASS. No ESRIDDM fits them: turn them into the codes of ESRI, with ESRIDDM=true.")
    # a cell beside the basin of the gauge, which nothing else drains into
    regrid(small_ef5, "ddm", ddm)
    assert fam[0, 1] == 1
    ddm[0, 1] = 64  # to the north, out of the grid
    fam = accumulated(ddm)
    fam[0, 1] = -1
    regrid(small_ef5, "ddm", ddm)
    regrid(small_ef5, "fam", fam)
    result = judged(small_ef5, SMALL)["EF5-NET-001"]
    assert not result.findings and result.summary.endswith(
        "116 of 116 cells lead to gauge outlet")


def test_directions_that_are_no_directions(small_ef5):
    """Numbers that EF5 accepts, and that say nothing: all eight codes at random."""
    ddm = steepest(small_dem())
    some = np.random.default_rng(1).choice([1, 2, 4, 8, 16, 32, 64, 128], ddm.shape)
    regrid(small_ef5, "ddm", np.where(ddm == NODATA, ddm, some).astype("f4"))
    severity, level, message = said(judged(small_ef5), "NET-001")[0]
    assert (severity, level) == ("error", "L1")
    assert "do not belong together" in message and "no coding that wader knows" in message


def test_a_hole_and_a_loop(small_ef5):
    ddm = steepest(small_dem())
    for at, code, end in (((8, 5), NODATA, "which has no value in the directions."),
                          ((8, 5), 64, "whose way leads into a loop."),
                          ((8, 5), 0, "which has no direction (it holds 0).")):
        changed = ddm.copy()
        changed[at] = code
        regrid(small_ef5, "ddm", changed)
        severity, level, message = only(judged(small_ef5), "NET-001")
        assert (severity, level) == ("error", "L1") and message.endswith(end), message
        assert message.startswith(
            "63 of the 117 cells that the flow accumulation has above gauge outlet do not lead to "
            "it (53.8%). EF5 leaves them out, and their water too. They should come in at row 9, "
            "column 5, from row 8, column 5, ")


def test_a_hole_beside_another_basin(small_ef5):
    """Two valleys side by side, with one gauge. The other valley ends beside the cells that EF5
    finds, and its cells are lost to nobody."""
    row, column = np.mgrid[0:30, 0:20]
    middle = np.where(column < 10, 3, 13)
    ddm = np.select([column < middle, column > middle], [1, 16], 4).astype("f4")
    fam = accumulated(ddm)
    place = replace(at_place(small_dem()), data=ddm)
    for name, data in (("dem", 500.0 - 5 * row), ("fam", fam), ("ddm", ddm)):
        write_asc(small_ef5.parent / f"{name}.asc", data, place)
    write_tif(small_ef5.parent / "wm.tif", np.full(ddm.shape, 50, "f4"), place)
    text = SMALL.replace(OUTLET, "CELLX=3\nCELLY=29\n").replace("GAUGE=inner\n", "")
    write_weather(small_ef5.parent, text)
    assert not judged(small_ef5, text)["EF5-NET-001"].findings
    for (r, c), code, end in (((15, 3), 0, "row 16, column 3, from row 15, column 3, which has no "
                               "direction (it holds 0)"),
                              ((15, 1), 0, "row 15, column 2, from row 15, column 1, which has no "
                               "direction (it holds 0)"),
                              ((15, 9), 1, "row 15, column 8, from row 15, column 9, which leads "
                               "to row 15, column 10 instead")):
        changed = ddm.copy()
        changed[r, c] = code
        write_asc(small_ef5.parent / "ddm.asc", changed, place)
        n = int(fam[r, c])
        assert only(judged(small_ef5), "NET-001")[2].endswith(
            f" leave{'s it' if n == 1 else 's them'} out, and {'its' if n == 1 else 'their'} water "
            f"too. {'It' if n == 1 else 'They'} should come in at {end}.")


def test_a_loop_through_a_gauge_that_is_shut(small_ef5):
    """The outlet leads back to the gauge above it. EF5 does not go on above that one, and so it
    never comes back to the outlet. Neither does the search for the lost cells."""
    ddm = steepest(small_dem())
    ddm[11, 5], ddm[11, 3] = 64, 0
    regrid(small_ef5, "ddm", ddm)
    text = SMALL.replace("[Gauge inner]\nCELLX=5\nCELLY=6\n",
                         "[Gauge inner]\nCELLX=5\nCELLY=10\nCONTINUEUPSTREAM=false\n")
    assert text != SMALL
    results = judged(small_ef5, text)
    assert "26 of 35 cells lead to gauge outlet" in results["EF5-NET-001"].summary
    assert only(results, "NET-001")[2].endswith(
        "should come in at row 11, column 4, from row 11, column 3, which has no direction (it "
        "holds 0).")


def test_a_flow_accumulation_that_spreads(small_ef5):
    """One that hands the flow of a cell to several others, as r.watershed of GRASS does without
    -s, belongs to the directions only roughly. No cell is lost, but the numbers do not say so."""
    fam = accumulated(steepest(small_dem()))
    row, column = np.mgrid[0:12, 0:10]
    regrid(small_ef5, "fam", np.where((fam > 1) & ((row + column) % 2 == 0), fam + 1, fam))
    message = only(judged(small_ef5), "NET-001")[2]
    assert message.startswith("1 of the 118 cells") and "come in at" not in message
    assert "Look first whether the 117 cells that EF5 finds are the whole basin." in message


def test_a_few_lost_cells_are_a_warning(small_ef5):
    ddm = steepest(small_dem())
    assert accumulated(ddm)[1, 0] == 1  # a cell at the edge that nothing drains into
    ddm[1, 0] = NODATA
    regrid(small_ef5, "ddm", ddm)
    severity, _, message = only(judged(small_ef5), "NET-001")
    assert severity == "warning" and message == (
        "1 of the 117 cells that the flow accumulation has above gauge outlet does not lead to it "
        "(0.9%). EF5 leaves it out, and its water too. It should come in at row 2, column 1, from "
        "row 1, column 0, which has no value in the directions.")
    assert only(judged(small_ef5, most_lost_share=0.005), "NET-001")[0] == "error"


def test_a_basin_that_the_grid_cuts(small_ef5):
    """The flow accumulation comes from a larger map: it counts cells that are not there."""
    fam = accumulated(steepest(small_dem()))
    regrid(small_ef5, "fam", np.where(fam > 50, fam + 1000, fam))
    severity, _, message = only(judged(small_ef5), "NET-001")
    assert severity == "error" and message == (
        "1,000 of the 1,117 cells that the flow accumulation has above gauge outlet do not lead to "
        "it (89.5%). EF5 leaves them out, and their water too. They should come in at row 7, "
        "column 5, and nothing beside it explains that: the flow accumulation may come from a "
        "larger map, or from other directions.")


def test_no_room_for_the_cells(small_ef5):
    """The flow accumulation is in km2, or does not count the cell itself. EF5 crashes."""
    fam = accumulated(steepest(small_dem()))
    regrid(small_ef5, "fam", np.where(fam > 0, fam * 0.01, fam).astype("f4"))
    crash, unit = said(judged(small_ef5), "NET-001")
    assert crash[:2] == ("error", "L1") and crash[2].startswith(
        "EF5 finds 117 cells up to gauge outlet, and makes room for 1, the flow accumulation at "
        "the gauge. It writes the others beyond its memory, and crashes.")
    assert unit[0] == "info" and "its least value is 0.01, not 0 or 1" in unit[2]

    regrid(small_ef5, "fam", np.where(fam > 0, fam - 1, fam))
    assert "makes room for 116" in only(judged(small_ef5), "NET-001")[2]
    text = change(SMALL, SELFFAM="false")
    assert judged(small_ef5, text)["EF5-NET-001"].outcome == "pass"


LAEA = (" With PROJ=LAEA it turns LAT and LON into its own projection, with the centre at 45 N, "
        "100 W; on another grid give CELLX and CELLY.")


@pytest.mark.parametrize("place, alone, message", [
    ("CELLX=5\nCELLY=12\n", False, "is at column 5, row 12, and the grid has 10 columns and 12 "
     "rows, counted from 0. EF5 does not test that: it takes what lies in its memory there, and "
     "crashes or goes on with it."),
    ("LAT=35.17\nLON=-83.55\n", False, "is not on the grid, by its LAT and LON. EF5 leaves it out, "
     "with a warning, and stops at gauge inner, which has no parameters, and computes nothing."
     + LAEA),
    ("LAT=35.17\nLON=-83.55\n", True, "is not on the grid, by its LAT and LON. EF5 has no other "
     "gauge, and crashes." + LAEA),
    ("CELLX=0\nCELLY=11\n", True, "is on a cell without a value, at row 11, column 0. EF5 "
     "crashes."),
    ("CELLX=0\nCELLY=11\n", False, "is on a cell without a value, at row 11, column 0. Before it "
     "gets there, EF5 stops at gauge inner, which has no parameters, and computes nothing."),
])
def test_gauges_that_are_nowhere(small_ef5, place, alone, message):
    """The outlet is beside the grid, or on a corner without a value."""
    text = SMALL.replace(OUTLET, place)
    if alone:
        text = text.replace("GAUGE=outlet\nGAUGE=inner\n", "GAUGE=outlet\n")
    assert only(judged(small_ef5, text), "NET-001") == ("error", "L1", f"Gauge outlet {message}")


def test_an_outlet_beside_the_grid_and_other_parameters(small_ef5):
    """EF5 computes the cells above the other gauge, and nothing is said of them."""
    text = SMALL.replace(OUTLET, "LAT=35.17\nLON=-83.55\n").replace(
        "CO_FILE=", "DEFAULTPARAMSGAUGE=outlet\nCO_FILE=")
    result = judged(small_ef5, text)["EF5-NET-001"]
    assert result.summary.endswith("43 of 43 cells lead to gauge inner")
    assert [f.message for f in result.findings] == [
        "Gauge outlet is not on the grid, by its LAT and LON. EF5 leaves it out, with a warning."
        + LAEA]


def test_a_gauge_in_a_loop(small_ef5):
    ddm = steepest(small_dem())
    ddm[11, 5] = 64  # the outlet drains to the north, where its water comes from
    regrid(small_ef5, "ddm", ddm)
    results = judged(small_ef5)
    assert only(results, "NET-001")[2] == (
        "The way from gauge outlet leads back to it. EF5 follows it round and round until it "
        "leaves its memory, and crashes.")
    assert results["EF5-NET-001"].summary == "the directions are read as the codes of ESRI"


def test_many_gauges(small_ef5):
    """Nine gauges along the lowest row, none above another: the summary stays short."""
    ddm = steepest(small_dem())
    ddm[11, 1:] = 4  # every one of them leaves the grid to the south
    regrid(small_ef5, "ddm", ddm)
    regrid(small_ef5, "fam", accumulated(ddm))
    gauges = "".join(f"[Gauge g{c}]\nCELLX={c}\nCELLY=11\n" for c in range(1, 10) if c != 5)
    names = "".join(f"GAUGE=g{c}\n" for c in range(1, 10) if c != 5)
    text = SMALL.replace("[Gauge outlet]", gauges + "[Gauge outlet]").replace(
        "GAUGE=outlet\nGAUGE=inner\n", "GAUGE=outlet\nGAUGE=inner\n" + names).replace(
        "CO_FILE=", "DEFAULTPARAMSGAUGE=outlet\nCO_FILE=")
    result = judged(small_ef5, text)["EF5-NET-001"]
    assert not result.findings
    assert result.summary.endswith(
        "93 of 93 cells lead to gauge outlet; 5 of 5 cells lead to gauge g4; 4 of 4 cells lead to "
        "gauge g3; and 6 more gauges")


def test_a_gauge_that_ends_the_search(small_ef5):
    """CONTINUEUPSTREAM=false: nobody asks for the cells above that gauge."""
    text = SMALL.replace("CELLY=6\n", "CELLY=6\nCONTINUEUPSTREAM=false\n")
    results = judged(small_ef5, text)
    assert not results["EF5-NET-001"].findings
    assert results["EF5-NET-001"].summary.endswith("75 of 75 cells lead to gauge outlet")


# ----------------------------------------------------------------------- EF5-MET-001
def test_a_forcing_that_is_nowhere(small_ef5):
    assert only(judged(small_ef5, SMALL.replace("LOC=rain", "LOC=rains")), "MET-001") == (
        "error", "L1", "48 of the 48 files of precipitation are missing: "
        "rains/rain_2020022801.tif does not exist; there is no folder 'rains'. EF5 takes no rain "
        "for 48 of 48 time steps and goes on. Its log names them, and `missingQPE` in results.json "
        "counts them.")


def test_files_that_ef5_cannot_read(small_ef5):
    """GeoTIFFs of 8-byte numbers, which most programs write by default."""
    for path in (small_ef5.parent / "rain").iterdir():
        path.write_bytes(path.read_bytes().replace(struct.pack("<HHIHH", 258, 3, 1, 32, 0),
                                                   struct.pack("<HHIHH", 258, 3, 1, 64, 0)))
    why = ("rain/rain_2020022801.tif is not Float32 with one band, but 64-bit floating point with "
           "1 band. EF5 takes no rain")
    message = only(judged(small_ef5), "MET-001")[2]
    assert message.startswith(f"48 of the 48 files of precipitation cannot be read: {why}")
    (small_ef5.parent / "rain" / "rain_2020022802.tif").unlink()
    message = only(judged(small_ef5), "MET-001")[2]
    assert message.startswith("48 of the 48 files of precipitation are missing or cannot be read: "
                              + why)


def test_one_file_for_a_day(small_ef5):
    (small_ef5.parent / "pet" / "pet_20200301.asc").unlink()
    severity, _, message = only(judged(small_ef5), "MET-001")
    assert severity == "error" and message == (
        "1 of the 2 files of evapotranspiration is missing: pet/pet_20200301.asc does not exist; "
        "the folder holds pet_20200229.asc. EF5 takes no evapotranspiration for 24 of 48 time "
        "steps and goes on. Only its log names it: `missingQPE` in results.json counts files of "
        "precipitation.")
    assert only(judged(small_ef5, most_missing_files=1), "MET-001")[0] == "warning"


def test_rain_more_often_than_the_time_step(small_ef5):
    assert only(judged(small_ef5, change(SMALL, TIMESTEP="2h")), "MET-001") == (
        "error", "L0", "The precipitation comes every 1 hour, and the time step is 2 hours. EF5 "
        "takes no files that come more often than its time steps: it computes nothing and ends "
        "with exit status 0.")


def test_files_that_fall_behind(small_ef5):
    text = change(SMALL, TIMESTEP="1h\nTIMESTEP_LR=6h\nTIME_BEGIN_LR=2020022902")
    severity, level, message = only(judged(small_ef5, text), "MET-001")
    assert (severity, level) == ("error", "L1") and message == (
        "The files of precipitation fall behind: at each time step EF5 goes on by one file (1 "
        "hour) at most, however long the step is. At 2020-02-29 08:00 it opens "
        "rain/rain_2020022903.tif, the file of 2020-02-29 03:00. That holds for 3 of 29 steps.")


def test_a_forecast_fills_the_gaps(small_ef5):
    folder = small_ef5.parent
    gone = folder / "rain" / "rain_2020022812.tif"
    forecast = """[PrecipForcing later]
TYPE=TIF
UNIT=mm/h
FREQ=1h
LOC=later
NAME=rain_YYYYMMDDHH.tif

[Task run]
"""
    text = SMALL.replace("[Task run]\n", forecast).replace(
        "PRECIP=rain\n", "PRECIP=rain\nPRECIPFORECAST=later\n")
    (folder / "later").mkdir()
    gone.rename(folder / "later" / gone.name)
    assert judged(small_ef5, text)["EF5-MET-001"].outcome == "pass"
    (folder / "later" / gone.name).unlink()
    assert "1 of the 48 files" in only(judged(small_ef5), "MET-001")[2]


def test_snow_needs_temperatures(small_ef5):
    text = SMALL.replace("[Task run]\n", """[TempForcing air]
TYPE=ASC
UNIT=C
FREQ=1h
LOC=air
NAME=t_YYYYMMDDHH.asc

[Snow17ParamSet snow]
GAUGE=outlet
UADJ=0.1 MBASE=1 MFMAX=1.5 MFMIN=0.5 TIPM=0.1 NMF=0.15 PLWHC=0.04 SCF=1

[Task run]
SNOW=SNOW17
SNOW_PARAM_SET=snow
TEMP=air
""")
    assert "EF5 takes 0 degC for 48 of 48 time steps and goes on. Only its log names them." in only(
        judged(small_ef5, text), "MET-001")[2]


def test_weather_of_an_earlier_run(small_ef5):
    """EF5 looks at the period and the number of steps of the file, and at nothing else."""
    text = SMALL.replace("CO_FILE=", "PRELOAD_FILE=weather.bin\nCO_FILE=")
    path = small_ef5.parent / "out" / "weather.bin"
    for path_ in (small_ef5.parent / "rain").iterdir():
        path_.unlink()
    begin, end = scan_time("2020022800"), scan_time("2020030100")
    for steps, severity in ((48, "info"), (47, "error")):
        with gzip.open(path, "wb") as f:
            f.write(struct.pack("<3q", begin, end, steps))
        got = only(judged(small_ef5, text), "MET-001")
        assert got[0] == severity
    assert got[2].startswith("48 of the 48 files of precipitation are missing")


def test_files_named_after_the_beginning(small_ef5, tmp_path):
    """The last file is missing, and the one of TIME_BEGIN is there: the finding says why."""
    mutant, _ = mutate_case(ef5.Case(small_ef5, small_ef5.parent),
                            "rain-named-after-the-beginning", tmp_path / "mutants")
    report = ef5.check(mutant, small_ef5.parent, ["MET"])
    message = report.results[0].findings[0].message
    assert message.endswith(
        " It never opens rain_2020022800.tif: for EF5 the time in a name is the end of the "
        "interval. If these files are named after its beginning, all of them come one interval (1 "
        "hour) too early.")
    # no such hint if another file is missing, or if the file of TIME_BEGIN is in use
    (small_ef5.parent / "rain" / "rain_2020022805.tif").unlink()
    assert "interval" not in only(judged(small_ef5), "MET-001")[2]


def test_two_tasks(small_ef5):
    """Each task has its own period; what is said names the task."""
    again = SMALL[SMALL.index("[Task run]"): SMALL.index("[Execute]")].replace("run]", "later]")
    again = again.replace("TIME_END=2020030100", "TIME_END=2020030200")
    text = SMALL.replace("[Execute]\nTASK=run\n", f"{again}[Execute]\nTASK=run\nTASK=later\n")
    message = said(judged(small_ef5, text), "MET-001")[0][2]
    assert message.startswith("24 of the 72 files of precipitation of task later are missing: "
                              "rain/rain_2020030101.tif")
    write_weather(small_ef5.parent, text)
    assert all(r.outcome == "pass" for r in judged(small_ef5).values())


# ----------------------------------------------------------------------- EF5-PAR-001
@pytest.mark.parametrize("entry, severity, level, message", [
    ("IM=0.3", "warning", "L1", "IM = 0.3 (line 43) is 0.3% of each cell: without a grid EF5 "
     "divides IM by 100. If it is meant as a share of 1, write IM=30."),
    ("IM=200", "error", "L1", "IM = 200 (line 43) is above 100%, in all 117 cells: EF5 takes 1, "
     "all of the cell."),
    ("IM=-1", "error", "L1", "IM = -1 (line 43) is below 0, in all 117 cells: EF5 takes 0."),
    ("IWU=0.6", "warning", "L1", "IWU = 0.6 (line 46) is 0.6% of WM: without a grid EF5 divides "
     "IWU by 100. If it is meant as a share of 1, write IWU=60."),
    ("IWU=150", "error", "L1", "IWU = 150 (line 46) is above 100, in all 117 cells: EF5 lets the "
     "water above WM run off in the first step."),
    ("WM=0", "error", "L1", "WM = 0 (line 40) takes the effect from WM_GRID: EF5 multiplies the "
     "two. Write WM=1 to take the grid as it is."),
    ("WM=-1", "error", "L1", "WM x WM_GRID (line 41) is -50 mm in all 117 cells, below 0: EF5 "
     "takes 100 mm and starts with dry soil."),
    ("WM=0.001", "warning", "L2", "WM x WM_GRID (line 41) has a median of 0.05 mm: such a soil "
     "holds next to no water. EF5 takes WM in mm; if it is in metres here, make it 1,000 times as "
     "large."),
    ("WM=150", "warning", "L2", "WM x WM_GRID (line 41) has a median of 7,500 mm, more water than "
     "10 m of soil can hold. EF5 multiplies WM by WM_GRID: beside a grid that has the capacity in "
     "mm write WM=1."),
    ("FC=1e-6", "warning", "L2", "FC = 1e-6 (line 45) has a median of 1e-06 mm/h, much less than "
     "clay lets through. EF5 takes FC in mm/h; if it is in m/s here, make it 3,600,000 times as "
     "large."),
    ("KE=0,8", "error", "L1", "EF5 reads KE = 0,8 (line 44) as 0: it takes a text as far as it is "
     "a number, with a point for the decimals."),
    ("WM=0,1", "error", "L1", "EF5 reads WM = 0,1 (line 40) as 0: it takes a text as far as it is "
     "a number, with a point for the decimals."),
    ("KE=nan", "error", "L1", "EF5 reads KE = nan (line 44) as nan: it takes a text as far as it "
     "is a number, with a point for the decimals."),
    ("FC=5mm/h", "warning", "L1", "EF5 reads FC = 5mm/h (line 45) as 5: it takes a text as far as "
     "it is a number, with a point for the decimals."),
    ("KE=-1", "error", "L1", "KE = -1 (line 44) is below 0, in all 117 cells: EF5 makes rain of "
     "the evapotranspiration."),
    ("ISU=1", "error", "L1", "ISU = 1 (line 53) is 3,600 mm of water in every cell at the start: "
     "EF5 takes it for mm per second, over a time step of 1 hour. For x mm write x / 3,600."),
    ("LEAKI=20", "error", "L1", "LEAKI = 20 (line 51) is above 1, in all 117 cells: EF5 takes 1."),
    ("BETA=1.67", "error", "L1", "BETA = 1.67 (line 55) is above 1, in all 117 cells: EF5 lets a "
     "flood get slower as it rises. It has the area of the water as ALPHA x flow^BETA, not the "
     "flow as ALPHA x area^BETA, as its manual says; for that one take the inverse of BETA, and "
     "ALPHA^(-1/BETA) for ALPHA."),
    ("TH=-1", "error", "L1", "TH = -1 (line 52) is below 0, in all 117 cells: EF5 makes a channel "
     "of every cell."),
    ("TH=117", "error", "L1", "TH = 117 (line 52) leaves no channel: the flow accumulation is 117 "
     "cells at most. EF5 loses all interflow then: what comes to a gauge through the ground is in "
     "no output."),
    ("TH=0.5", "warning", "L1", "TH = 0.5 (line 52) makes a channel of all 117 cells: TH is a "
     "number of cells. All interflow is in a channel after one time step then, whatever LEAKI and "
     "UNDER are."),
])
def test_parameters_that_cannot_be(small_ef5, entry, severity, level, message):
    name, _, value = entry.partition("=")
    assert only(judged(small_ef5, change(SMALL, **{name: value})), "PAR-001") == (
        severity, level, message)


@pytest.mark.parametrize("entry", ["IM=0", "IM=1", "IM=100", "IWU=0", "IWU=100", "ISU=0.0277",
                                   "WM=0.02", "WM=100", "FC=0.0011", "FC=0", "KE=0", "TH=116",
                                   "TH=1", "LEAKI=1", "BETA=1", "B=0"])
def test_parameters_at_the_edge(small_ef5, entry):
    name, _, value = entry.partition("=")
    assert judged(small_ef5, change(SMALL, **{name: value}))["EF5-PAR-001"].outcome == "pass"


@pytest.mark.parametrize("entry, message", [
    ("KSOIL=5", "is above 1, in all 117 cells: EF5 takes 1."),
    ("KSOIL=-1", "is below 0, in all 117 cells: EF5 takes 0."),
    ("IGW=0.2", "is 0.2% of HMAXAQ: without a grid EF5 divides IGW by 100."),
    ("IGW=150", "is above 100, in all 117 cells: EF5 lets the water above HMAXAQ run off in the"),
    ("HMAXAQ=0", "in all 117 cells: EF5 divides by it and gets nan for the groundwater, and no "
                 "flow."),
    ("HMAXAQ=-5", "is below 0, in all 117 cells: EF5 takes 0.1 mm."),
    ("GWE=-1", "is below 0, in all 117 cells: EF5 takes 0."),
])
def test_parameters_of_crestphys(small_ef5, entry, message):
    text = SMALL.replace("[CrestParamSet soil]", "[CrestPhysParamSet soil]").replace(
        "MODEL=CREST\n", "MODEL=CRESTPHYS\n").replace(
        "IWU=60            # %\n", "IWU=60\nKSOIL=0.1\nIGW=25\nHMAXAQ=50\nGWC=1\nGWE=1\n")
    assert judged(small_ef5, text)["EF5-PAR-001"].outcome == "pass"
    name, _, value = entry.partition("=")
    found = only(judged(small_ef5, change(text, **{name: value})), "PAR-001")[2]
    assert found.startswith(f"{name} = {value} (line ") and message in found


def grid_of(control: Path, name: str, data: np.ndarray) -> None:
    write_tif(control.parent / f"{name}.tif", data.astype("f4"), at_place(data))


def test_the_impervious_share_as_a_grid(small_ef5):
    """Beside a grid IM is a factor: 0.01 for a grid in percent, and 1 for one in shares."""
    share = np.where(small_dem() == NODATA, NODATA, 0.05)
    share[3:6, 2:8] = 0.4
    percent = np.where(share == NODATA, share, share * 100)
    for name, number, passes in (("percent", 0.01, True), ("share", 1, True),
                                 ("percent", 1, False), ("share", 100, False)):
        grid_of(small_ef5, "im", percent if name == "percent" else share)
        results = judged(small_ef5, change(SMALL, IM=f"{number}\nIM_GRID=im.tif"))
        assert (results["EF5-PAR-001"].outcome == "pass") == passes, (name, number)
        if name == "percent" and not passes:
            assert only(results, "PAR-001")[2] == (
                "IM x IM_GRID (line 44) is 5 to 40 in all 117 cells, above 1: EF5 takes 1, all of "
                "the cell. IM is a percentage only without a grid. Beside one it is a factor, and "
                "the grid has shares of 1: for a grid in percent write IM=0.01.")
    assert only(results, "PAR-001")[2].endswith("the grid has shares of 1: write IM=1.")
    # one factor too many, or one too few: only the size of the numbers can tell
    results = judged(small_ef5, change(SMALL, IM="0.01\nIM_GRID=im.tif"))
    assert only(results, "PAR-001") == (
        "warning", "L1", "IM = 0.01 (line 43) stands beside IM_GRID (line 44), which has 0.4 at "
        "most: 0.104% of the basin is impervious then. IM=0.01 is right for a grid in percent. If "
        "this one has shares of 1, write IM=1.")
    assert "CREST in 117 cells, 0.104% of them impervious" in results["EF5-PAR-001"].summary
    assert judged(small_ef5, change(SMALL, IM="0.5\nIM_GRID=im.tif"))[
        "EF5-PAR-001"].outcome == "pass"
    grid_of(small_ef5, "im", np.where(share == NODATA, NODATA, 0))  # a forest, in percent
    assert judged(small_ef5, change(SMALL, IM="0.01\nIM_GRID=im.tif"))[
        "EF5-PAR-001"].outcome == "pass"
    grid_of(small_ef5, "im", np.where(share == NODATA, NODATA, 0.7))
    assert only(judged(small_ef5, change(SMALL, IM="1\nIM_GRID=im.tif")), "PAR-001") == (
        "warning", "L1", "IM x IM_GRID (line 44) makes 70% of the basin impervious, which only a "
        "city has. If the grid is in percent, with less than 1% in every cell, write IM=0.01.")
    # cells where the grid has no value are the matter of another rule
    grid_of(small_ef5, "im", np.where(share == 0.4, NODATA, share))
    assert judged(small_ef5, change(SMALL, IM="1\nIM_GRID=im.tif"))[
        "EF5-PAR-001"].outcome == "pass"


def test_the_whole_grid_tells_percent_from_shares(small_ef5):
    """EF5's own parameters of the United States are in percent, and its manual has IM=0.01 beside
    them. A small basin can have less than 1% in every cell, and a city more than 40%."""
    basin = small_dem() != NODATA

    def said_of(number: str, inside, outside: float):
        grid_of(small_ef5, "im", np.where(basin, inside, outside))
        return judged(small_ef5, change(SMALL, IM=f"{number}\nIM_GRID=im.tif"))

    forest = np.linspace(0.1, 0.78, basin.size).reshape(basin.shape)
    for number, inside, outside in (("0.01", forest, 45), ("0.01", 53, 45), ("0.012", 53, 45),
                                    ("1", forest / 10, 1.05),  # shares, resampled
                                    ("1", forest / 10, 255)):  # shares, and no value outside
        assert said_of(number, inside, outside)["EF5-PAR-001"].outcome == "pass", (number, outside)
    assert only(said_of("1", 0.236, 45), "PAR-001") == (
        "error", "L1", "IM = 1 (line 43) stands beside IM_GRID (line 44), which is in percent: it "
        "has 45 at most, and 0.236 in these cells. EF5 takes the product for a share of 1, so "
        "23.6% of the basin is impervious instead of 0.236%. Write IM=0.01.")
    # a grid that has been cut to the basin does not tell
    assert only(said_of("0.01", forest, 0.9), "PAR-001")[0] == "warning"
    assert only(said_of("100", 0.007, NODATA), "PAR-001")[2] == (
        "IM x IM_GRID (line 44) makes 70% of the basin impervious, which only a city has. Write "
        "IM=1 if the grid has shares of 1, and IM=0.01 if it is in percent.")


def test_a_grid_that_does_not_reach_all_cells(small_ef5):
    """EF5 takes the number alone beside a grid, which is a factor."""
    place = at_place(small_dem())

    def upper(name: str, rows: int, value: float, east: float = 0) -> None:
        write_tif(small_ef5.parent / f"{name}.tif", np.full((rows, COLUMNS), value, "f4"),
                  replace(place, left=place.left + east))

    upper("im", 6, 0.05)
    text = change(SMALL, IM="1\nIM_GRID=im.tif")
    results = judged(small_ef5, text)
    assert only(results, "PAR-001") == (
        "error", "L1", "IM_GRID (line 44) does not reach 49 of 117 cells. EF5 takes IM = 1 "
        "alone there and does not divide it by 100: 100% of such a cell is impervious.")
    assert "CREST in 117 cells, 44.8% of them impervious" in results["EF5-PAR-001"].summary
    upper("im", 6, 0.05, east=5000)
    assert only(judged(small_ef5, text), "PAR-001")[2].startswith(
        "IM_GRID (line 44) reaches none of the cells. EF5 takes IM = 1 alone there")
    upper("wm", 6, 50)  # WM=1 in the other rows
    severity, _, message = only(judged(small_ef5, SMALL), "PAR-001")
    assert severity == "error" and message == (
        "WM_GRID (line 41) does not reach 49 of 117 cells. EF5 takes WM = 1 mm alone there.")
    upper("wm", 6, 1)  # factors around the number itself
    assert only(judged(small_ef5, change(SMALL, WM="50")), "PAR-001")[0] == "warning"


def test_cells_without_a_value_are_named(small_ef5):
    data = np.where(small_dem() == NODATA, NODATA, 50)
    data[4:6, 3:7] = NODATA
    grid_of(small_ef5, "wm", data)
    result = judged(small_ef5)["EF5-PAR-001"]
    assert result.summary.startswith("CREST in 117 cells, 5% of them impervious, WM_GRID has no "
                                     "value in 8 of them and is not judged there; KW in 117")


def test_a_zero_in_a_grid(small_ef5):
    """EF5 takes 0.01 for it, so it does not divide by 0, and the median tells what is meant."""
    data = np.where(small_dem() == NODATA, NODATA, 50)
    data[4:6, 3:7] = 0
    grid_of(small_ef5, "wm", data)
    assert judged(small_ef5)["EF5-PAR-001"].outcome == "pass"


def test_grids_that_ef5_does_not_use(small_ef5):
    grid_of(small_ef5, "one", np.ones(small_dem().shape))
    for name, line, lack in (("IWU", 47, "the soil starts dry"),
                             ("ISU", 54, "there is no interflow at the start")):
        text = change(SMALL, **{name: f"0\n{name}_GRID=one.tif"})
        assert only(judged(small_ef5, text), "PAR-001") == (
            "error", "L1", f"EF5 uses neither {name}_GRID (line {line}) nor the number beside it: "
            f"{lack}. Give the number alone, or a state file.")


def test_a_state_takes_the_place_of_the_start(small_ef5):
    """With a state of TIME_BEGIN in STATES neither IWU nor ISU matters."""
    text = change(SMALL, IWU="0.5", ISU="1").replace("CO_FILE=", "STATES=states\nCO_FILE=")
    (small_ef5.parent / "states").mkdir()
    assert len(said(judged(small_ef5, text), "PAR-001")) == 2
    for name in ("crest_SM", "kwr_IR"):
        write_tif(small_ef5.parent / "states" / f"{name}_20200228_0000.tif", small_dem(),
                  at_place(small_dem()))
    assert judged(small_ef5)["EF5-PAR-001"].outcome == "pass"


CREST = SMALL[SMALL.index("[CrestParamSet soil]"): SMALL.index("[KWParamSet kw]")]


def test_gauges_with_numbers_of_their_own(small_ef5):
    """The cells above the inner gauge have its parameters, all others those of the outlet."""
    inner = CREST.partition("\n")[2].replace("GAUGE=outlet", "GAUGE=inner").replace("IM=5", "IM=-5")
    text = SMALL.replace(CREST, CREST.rstrip() + "\n" + inner.rstrip().replace(
        "WM_GRID=wm.tif\n", "") + "\n\n")
    severity, _, message = only(judged(small_ef5, text), "PAR-001")
    line = text.split("\n").index("IM=-5              # %") + 1
    assert message == (f"IM = 5 and 1 other numbers (line {line - 7}) is below 0, in 43 of 117 "
                       "cells: EF5 takes 0.")


def test_a_gauge_without_parameters(small_ef5):
    """Two gauges side by side, and numbers for one of them."""
    beside = "[Gauge beside]\nCELLX=0\nCELLY=5\n\n[Gauge inner]"
    ddm = steepest(small_dem())
    ddm[5, 0] = 16  # leaves the grid to the west
    fam = accumulated(ddm)
    regrid(small_ef5, "ddm", ddm)
    regrid(small_ef5, "fam", fam)
    text = SMALL.replace("[Gauge inner]", beside).replace("GAUGE=inner\n\n",
                                                          "GAUGE=inner\nGAUGE=beside\n\n")
    message = only(judged(small_ef5, text), "PAR-001")[2]
    assert message == (
        "Gauge beside lies upstream of no other gauge and has no parameters in [crestParamSet "
        "soil]. EF5 logs an error, looks for no more cells and computes the cells that it has "
        "found until then, with exit status 0. Give the gauge its own parameters or name another "
        "one in DEFAULTPARAMSGAUGE.")
    # it has some for the water balance, and none for the routing
    lines = CREST.rstrip().replace("WM_GRID=wm.tif\n", "")
    both = text.replace(CREST, f"{lines}\n{lines.partition(chr(10))[2]}\n\n".replace(
        "GAUGE=outlet", "GAUGE=beside", 1))
    assert "has no parameters in [kwParamSet kw]." in only(judged(small_ef5, both), "PAR-001")[2]
    text = text.replace("CO_FILE=", "DEFAULTPARAMSGAUGE=outlet\nCO_FILE=")
    assert all(r.outcome == "pass" for r in judged(small_ef5, text).values())


def test_models_that_wader_does_not_know(small_ef5):
    text = SMALL.replace(CREST, "[HPParamSet soil]\nGAUGE=outlet\nPRECIP=1\nSPLIT=0.5\n\n")
    result = judged(small_ef5, change(text, MODEL="HP"))["EF5-PAR-001"]
    assert result.outcome == "pass"
    assert result.summary == "KW in 117 cells; not looked at: HP"


def test_severities_are_those_of_the_core(small_ef5):
    [finding] = judged(small_ef5, change(SMALL, IM="-1"))["EF5-PAR-001"].findings
    assert finding.severity is Severity.ERROR
    assert finding.where == {"set": "crest soil", "parameter": "IM"}
    assert finding.values["cells"] == 117
    assert read_asc(small_ef5.parent / "dem.asc").shape == (12, 10)
