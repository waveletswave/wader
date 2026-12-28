"""MET rules on the synthetic case: the stations (MET-001), the numbers in their files
(MET-002), the elevation (MET-003) and the time of the records (MET-004)."""

from __future__ import annotations

import re
from datetime import timedelta

import numpy as np
import pytest
from conftest import (
    NCOLS,
    NROWS,
    POINTS,
    START,
    STATIONS,
    STEP,
    forcing_records,
    grid_the_forcing,
    make_synthetic_case,
    station_entries,
    station_places,
    synthetic_dem,
    synthetic_mask,
    write_records,
)

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.mutate import MutationError, mutate_case

ERROR, WARNING = Severity.ERROR, Severity.WARNING
RULES = ("MET-001", "MET-002", "MET-003", "MET-004")
T, WIND, RH, SW, LW, P = range(1, 7)  # places in a record, after its date


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


@pytest.fixture
def gridded(work):
    grid_the_forcing(work)
    return work


def check(work, rule="MET-001", **params):
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def edit(work, section, **values):
    """Give entries of the INPUT new text; a value of None takes the entry out."""
    path = work / "INPUT.synthetic"
    for key, value in values.items():
        key = key if key.isupper() else key.replace("_", " ")
        cfg = DhsvmConfig.read(path)
        if value is None:
            lines = cfg.text.split("\n")
            del lines[cfg.entry(section, key).lineno - 1]
            path.write_text("\n".join(lines))
        elif cfg.entry(section, key) is None:
            path.write_text(cfg.text.replace(f"[{section}]", f"[{section}]\n{key} = {value}"))
        else:
            cfg.with_value(section, key, str(value)).write(path)


def stations(work, places):
    """List other stations; all get the same weather."""
    path = work / "INPUT.synthetic"
    text = path.read_text()
    old = station_entries(station_places())
    assert old in text
    path.write_text(text.replace(old, station_entries(places)))
    for name in places:
        write_records(work / "input" / f"{name.lower()}.txt", forcing_records())


def records(work, change, names=tuple(STATIONS), days=8):
    """Write station files anew, with ``change`` applied to each record."""
    for name in names:
        rows = forcing_records(days)
        for k, row in enumerate(rows):
            change(k, row)
        write_records(work / "input" / f"{name.lower()}.txt", rows)


def column(i, text, at=None):
    """Set a number in every record, or only in that of step ``at``."""
    def change(k, row):
        if at is None or k == at:
            row[i] = text(float(row[i])) if callable(text) else text
    return change


def only(res):
    assert len(res.findings) == 1, [f.message for f in res.findings]
    f = res.findings[0]
    return f.severity, f.level, f.message


# ----------------------------------------------------------------- MET-001
def test_a_setup_with_stations(work):
    res = check(work)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == "DHSVM uses 3 stations"
    assert res.metrics == {"stations": 3, "left_out": 0, "interpolation": "INVDIST"}


def test_stations_beside_the_grid(work):
    places = station_places()
    places["Valley"] = (5000200.0, 499000.0, 128.0)
    stations(work, places)
    severity, level, message = only(check(work))
    assert (severity, level) == (WARNING, "L1")
    assert message.startswith("station 2 (Valley) of 3 lies beside the grid, and with Outside = ")
    # none left: DHSVM runs without weather, and the other rules have nothing to look at
    stations_text = (work / "INPUT.synthetic").read_text()
    for swapped in (True, False):
        (work / "INPUT.synthetic").write_text(stations_text)
        for i in (1, 2, 3):
            cfg = DhsvmConfig.read(work / "INPUT.synthetic")
            north, east = (cfg.get("METEOROLOGY", f"{k} Coordinate {i}") for k in
                           ("North", "East"))
            new = (east, north) if swapped else ("45.15", "-123.0")
            if swapped and i == 2:
                new = ("500195.0", "5000225.0")
            edit(work, "METEOROLOGY", **{f"North_Coordinate_{i}": new[0],
                                         f"East_Coordinate_{i}": new[1]})
        res = check(work)
        severity, level, message = only(res)
        assert (severity, level) == (ERROR, "L1") and res.summary == (
            "DHSVM uses 0 stations and leaves out 3")
        assert "none of the 3 stations lies on the grid" in message
        assert ("coordinates look swapped" if swapped else "look like degrees") in message
        for rule in RULES[1:]:
            res = check(work, rule)
            assert res.outcome == Outcome.SKIP and "see DHSVM-MET-001" in res.summary


def test_a_setup_with_one_station(work):
    places = station_places()
    stations(work, {"Valley": places["Valley"]})
    assert check(work).summary == "DHSVM uses 1 station"
    assert check(work, "MET-004").summary.startswith("1 of 1 station file has a record for each")
    stations_text = (work / "INPUT.synthetic").read_text()
    (work / "INPUT.synthetic").write_text(stations_text.replace("= 500195.0", "= 400195.0"))
    message = only(check(work))[2]
    assert message.startswith("station 1 (Valley), the only one, does not lie on the grid, and ")
    assert "DHSVM leaves it out without a warning" in message


def test_a_coordinate_that_is_not_finite(work):
    """DHSVM takes nan for a number, and the station then lies beside the grid. It stops on one
    that gives a cell too far away for an integer."""
    edit(work, "METEOROLOGY", North_Coordinate_2="nan")
    severity, level, message = only(check(work))
    assert (severity, level) == (WARNING, "L1")
    assert message.startswith("station 2 (Valley) of 3 lies beside the grid")
    assert message.endswith("A coordinate is nan, which DHSVM takes for a number.")
    edit(work, "METEOROLOGY", North_Coordinate_2="-1e30", East_Coordinate_2="inf")
    found = check(work).findings
    assert [(f.severity, f.level) for f in found] == [(ERROR, "L0")] * 2
    assert sorted(f.message for f in found) == [
        f"[METEOROLOGY] {key} of station 2 = {text!r}, more than 2,147,483,647 cells from the "
        "grid; DHSVM stops ('Absolute value of number larger than MAX_INT', exit 16)"
        for key, text in (("East Coordinate", "inf"), ("North Coordinate", "-1e30"))]
    assert "see DHSVM-MET-001" in check(work, "MET-002").summary


@pytest.mark.parametrize(("north", "words"), [
    (4999999.0, "lies in the row of cells just south of the grid. DHSVM reads that row of its"),
    (4999969.0, None),  # a row further south DHSVM does not look for in its mask
    (4850000.0, "lies up to 150 km from the grid"),
    (45.2, "Their coordinates look like degrees"),
])
def test_stations_beside_the_grid_that_dhsvm_uses(work, north, words):
    places = station_places()
    places["Valley"] = (north, -123.0 if north < 90 else 500200.0, 128.0)
    stations(work, places)
    edit(work, "OPTIONS", Outside="TRUE")
    res = check(work)
    assert res.metrics["stations"] == 3
    if words is None:
        assert not res.findings
        return
    severity, level, message = only(res)
    assert (severity, level) == ((ERROR, "L1") if "south" in words else (WARNING, "L2"))
    assert words in message


@pytest.mark.parametrize(("values", "words"), [
    ({"Number_of_Stations": "0"}, "Number of Stations is 0; DHSVM stops ('No met locations"),
    ({"Number_of_Stations": "three"}, "Number of Stations = 'three' is not an integer; DHSVM st"),
    ({"Number_of_Stations": "4"}, "Station Name, Station File, North Coordinate, East Coordinate "
                                  "and Elevation of station 4 are missing or empty; DHSVM"),
    ({"East_Coordinate_2": "500195 m"}, "East Coordinate of station 2 = '500195 m' is not a num"),
    ({"Elevation_1": None, "Elevation_3": ""}, "Elevation of stations 1, 3 is missing or empty"),
    ({"Station_File_3": "input/nowhere.txt"}, "the file of station 3 (Mouth) does not exist "
                                              "(Station File = 'input/nowhere.txt')"),
    ({"Station_File_3": "input"}, "the file of station 3 (Mouth) is a folder (Station File = "
                                  "'input'); DHSVM stops ('Invalid date specified in', exit 23)"),
])
def test_dhsvm_stops_before_it_has_its_stations(work, values, words):
    edit(work, "METEOROLOGY", **values)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L0") and words in message


def test_a_missing_file_belongs_to_the_rule_on_stations(work):
    (work / "input" / "ridge.txt").unlink()
    assert "'Cannot open file', exit 3" in only(check(work))[2]
    res = check(work, "MET-004")
    assert res.outcome == Outcome.PASS and res.summary.startswith("2 of 2 station files")
    assert check(work, "MET-002").outcome == Outcome.PASS


def test_without_any_file(work):
    for name in STATIONS:
        (work / "input" / f"{name.lower()}.txt").unlink()
    assert "stations 1 (Ridge), 2 (Valley) and 3 (Mouth) does not exist" in only(check(work))[2]
    for rule in ("MET-002", "MET-004", "CFG-001"):
        res = check(work, rule)
        assert res.outcome == Outcome.SKIP and "see DHSVM-MET-001" in res.summary


def test_a_file_that_cannot_be_read(work, monkeypatch):
    monkeypatch.setattr("os.access", lambda path, mode: "ridge" not in str(path))
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L0")
    assert "the file of station 1 (Ridge) cannot be read" in message and "exit 3" in message


def test_missing_entries_and_missing_files_are_reported_together(work):
    edit(work, "METEOROLOGY", Station_Name_3="", Station_File_1="input/nowhere.txt")
    found = check(work).findings
    assert [f.level for f in found] == ["L0", "L0"]
    assert "Station Name of station 3 is missing or empty" in found[0].message
    assert "the file of station 1 (Ridge) does not exist" in found[1].message


def test_the_cressman_scheme_needs_two(work):
    edit(work, "OPTIONS", Interpolation="VARCRESS", Cressman_radius="wide", Cressman_stations=4)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L0")
    assert "[OPTIONS] Cressman radius must be an integer; DHSVM stops ('Key not found" in message
    edit(work, "OPTIONS", Interpolation="VARCRESS", Cressman_radius=1, Cressman_stations=4)
    severity, level, message = only(check(work))
    assert (severity, level) == (ERROR, "L0") and "[OPTIONS] Cressman radius must be 2" in message
    edit(work, "OPTIONS", Cressman_radius=2)
    assert check(work).outcome == Outcome.PASS


def test_too_many_stations_leave_no_weights(work):
    """With INVDIST a weight is a whole number up to 255: 510 stations at one place have a
    weight of 0 everywhere."""
    north, east, z = station_places()["Valley"]
    dem = synthetic_dem()
    path = work / "INPUT.synthetic"
    text = path.read_text()
    for n, how, empty in ((509, "INVDIST", False), (510, "INVDIST", True), (510, "NEAREST", False)):
        entries = [f"Number of Stations = {n}"]
        for i in range(1, n + 1):
            entries += [f"Station Name {i} = s{i}", f"North Coordinate {i} = {north}",
                        f"East Coordinate {i} = {east}", f"Elevation {i} = {z}",
                        f"Station File {i} = input/valley.txt"]
        path.write_text(text.replace(station_entries(station_places()), "\n".join(entries))
                        .replace("= INVDIST", f"= {how}"))
        res = check(work, max_files=600)
        if empty:
            severity, level, message = only(res)
            assert (severity, level) == (ERROR, "L1")
            # the cell of the stations takes the first of them alone
            cells = int((np.ones(dem.shape).sum() - 4) - 1)
            assert f"in {cells} basin cells every one of the 510 stations has a wei" in message
        else:
            assert not res.findings, (n, how)
    severity, level, message = only(check(work, max_files=500))
    assert (severity, level) == (WARNING, "L0") and "of all 510 stations open" in message


# --------------------------------------------- MET-001 with gridded forcing
def test_a_folder_of_forcing_files(gridded):
    res = check(gridded)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == "DHSVM uses 3 points of a grid"
    for rule in RULES:
        assert check(gridded, rule).outcome == Outcome.PASS


@pytest.mark.parametrize(("values", "words"), [
    ({"Met_File_Path": "input/nowhere/"}, "Met File Path = 'input/nowhere/' is no folder"),
    ({"Met_File_Path": "input/forcing"}, "3 files lie in the basin, but DHSVM looks for names tha"),
    ({"File_Prefix": "met"}, "no name in it has the form met_<latitude>_<longitude>"),
    ({"GRID_DECIMAL": "4"}, "GRID_DECIMAL = 4, such as 'data_45.1539_-122.9968' for "),
    ({"UTM_Zone": "11"}, "no file lies in the basin with UTM Zone = 11 (0 of 3 files on the gr"),
    ({"UTM_Zone": ""}, "[METEOROLOGY] UTM Zone is missing or empty"),
    ({"Number_of_Grids": "many"}, "[METEOROLOGY] Number of Grids = 'many' is not an integer"),
])
def test_dhsvm_finds_no_gridded_forcing(gridded, values, words):
    edit(gridded, "METEOROLOGY", **values)
    severity, level, message = only(check(gridded))
    assert (severity, level) == (ERROR, "L0") and words in message


def test_gridded_forcing_and_outside(gridded):
    edit(gridded, "OPTIONS", Outside="TRUE")
    severity, level, message = only(check(gridded))
    assert (severity, level) == (ERROR, "L0") and "DHSVM finds no file, whatever the" in message


def test_the_number_of_grids_is_the_size_of_a_table(gridded):
    edit(gridded, "METEOROLOGY", Number_of_Grids="3")
    assert not check(gridded).findings
    edit(gridded, "METEOROLOGY", Number_of_Grids="2")
    severity, level, message = only(check(gridded))
    assert (severity, level) == (ERROR, "L1") and "= 2 is too small for the 3 files that" in message
    # DHSVM writes the coordinates of a file that it does not use behind those that it uses
    (gridded / "input" / "forcing" / "data_46.0_-120.0").write_text("")
    edit(gridded, "METEOROLOGY", Number_of_Grids="3")
    assert "the 3 files and one place more that DHSVM needs" in only(check(gridded))[2]
    edit(gridded, "METEOROLOGY", Number_of_Grids="4")
    assert not check(gridded).findings


def test_other_files_in_the_folder(gridded):
    folder = gridded / "input" / "forcing"
    (folder / "README").write_text("")
    (folder / f"{POINTS['Mouth']}.bak").write_text("")
    severity, level, message = only(check(gridded))
    assert (severity, level) == (WARNING, "L1")
    assert f"also holds 'README', '{POINTS['Mouth']}.bak'. For a name without coor" in message


def test_a_file_that_dhsvm_makes_another_name_for(gridded):
    folder = gridded / "input" / "forcing"
    (folder / POINTS["Ridge"]).rename(folder / "data_45.157124_-122.999041")
    severity, level, message = only(check(gridded))
    assert (severity, level) == (WARNING, "L1") and "passes over 1 file that lies in" in message
    assert f"such as '{POINTS['Ridge']}' for 'data_45.157124_-122.999041'" in message


def test_the_other_sources_of_weather(work):
    edit(work, "OPTIONS", MM5="TRUE")
    for rule in (*RULES, "CFG-001"):
        res = check(work, rule)
        assert res.outcome == Outcome.SKIP and "MM5" in res.summary


# ----------------------------------------------------------------- MET-002
def test_plausible_weather(work):
    res = check(work, "MET-002")
    assert res.outcome == Outcome.PASS and not res.findings
    assert "relative humidity 70 %, shortwave 192.5 W/m2" in res.summary
    assert res.metrics["means"]["wind speed"] == [2, 2]


@pytest.mark.parametrize(("place", "text", "level", "words"), [
    (T, "-999", "L0", "air temperature of all 3 stations is down to -999 degC (10/03/1970-12), b"),
    (T, "-99", "L1", "below -60; DHSVM takes it as it is. A mark for missing data?"),
    (T, "99", "L1", "is up to 99 degC (10/03/1970-12), above 60; DHSVM takes it as it is."),
    (T, "299", "L1", "DHSVM takes it as it is, or stops where a surface leaves its table ('Table"),
    (T, "300", "L0", "above 60; DHSVM stops where a cell is beyond 300 degC ('Table index out of"),
    (WIND, "-999", "L1", "wind speed of all 3 stations is down to -999 m/s"),
    (WIND, "110", "L1", "is up to 110 m/s (10/03/1970-12), above 75"),
    (RH, "-999", "L1", "relative humidity of all 3 stations is down to -999 %"),
    (RH, "120", "L1", "above 110; DHSVM sets it to 0 or 100."),
    (SW, "-999", "L1", "below -50; DHSVM sets it to 0 or 1380. A mark for missing data?"),
    (SW, "9999", "L1", "shortwave of all 3 stations is up to 9999 W/m2"),
    (LW, "0", "L1", "longwave of all 3 stations is down to 0 W/m2 (10/03/1970-12), below 40"),
    (P, "-999", "L1", "precipitation of all 3 stations is down to -999 m"),
    (P, "1.2", "L1", "above 0.88 m, more than ever fell in 3 hours; DHSVM takes it. DHSVM wants"),
    (P, "nan", "L1", "precipitation is not a finite number in 3 records of all 3 stations, first"),
    (T, "inf", "L0", "DHSVM reads nan and inf as numbers and stops where a cell gets them ('Tab"),
    (WIND, "inf", "L1", "computes with them. Its water balance becomes NaN, or it stops ('Table"),
])
def test_one_number_that_cannot_be(work, place, text, level, words):
    records(work, column(place, text, at=20))
    severity, got, message = only(check(work, "MET-002"))
    assert (severity, got) == (ERROR, level) and words in message


@pytest.mark.parametrize(("place", "text"), [
    (T, "-59"), (T, "59"), (WIND, "0"), (WIND, "74"), (RH, "0"), (RH, "105"), (SW, "-9"),
    (SW, "1400"), (LW, "100"), (LW, "790"), (P, "0.8"), (P, "-0.00005"),
])
def test_one_number_that_may_be(work, place, text):
    records(work, column(place, text, at=20), names=["Ridge"])
    assert not check(work, "MET-002").findings


@pytest.mark.parametrize(("place", "change", "severity", "words"), [
    (T, lambda v: f"{v + 273.15:.2f}", ERROR, "'Root not bracketed', exit 34). Kelvin?"),
    (T, lambda v: f"{(v + 15) * 1.8 + 32:.2f}", ERROR, "Degrees Fahrenheit?"),
    (WIND, "0", WARNING, "wind speed of all 3 stations is 0 in every record"),
    (WIND, "20", WARNING, "is 20 m/s on average. Another unit, or the humidity?"),
    (RH, "0.7", ERROR, "never exceeds 1.5 %: a share from 0 to 1? DHSVM wants percent"),
    (SW, lambda v: f"{v * 0.0108:.4f}", ERROR, "too little for W/m2"),  # MJ/m2 in 3 hours
    (SW, lambda v: f"{v * 2.2:.2f}", ERROR, "too much for W/m2"),
    (LW, "100", WARNING, "% of what a black body at the air temperature radiates; the sky gives"),
    (P, lambda v: f"{v * 1000:.3f}", ERROR, "adds up to as much as 9.6 m in 7 days, more than"),
])
def test_numbers_in_another_unit(work, place, change, severity, words):
    records(work, column(place, change))
    got, _, message = only(check(work, "MET-002"))
    assert got == severity and words in message


def test_a_station_is_judged_alone(work):
    records(work, column(RH, "0.7"), names=["Valley"])
    _, _, message = only(check(work, "MET-002"))
    assert message.startswith("relative humidity of station 2 (Valley) never exceeds 1.5 %")
    records(work, column(RH, "70"))
    records(work, column(RH, "0.7"), names=["Valley", "Mouth"])
    f = check(work, "MET-002").findings[0]
    assert "of stations 2 (Valley) and 3 (Mouth) never" in f.message
    assert f.where == {"variable": "relative humidity", "stations": ["Valley", "Mouth"]}


def test_the_records_that_the_run_does_not_use_do_not_count(work):
    records(work, column(T, "-999", at=60))  # the run ends with step 56
    assert not check(work, "MET-002").findings


def test_the_sum_of_a_long_run(work):
    """What only shows in the precipitation of months."""
    edit(work, "TIME", Model_End="06/01/1971-00")

    def rain(amount):
        def change(k, row):
            row[P] = amount if k % 8 == 0 else "0"
        records(work, change, days=250)
        return check(work, "MET-002", max_dark_share=1)

    assert not rain("0.002").findings
    severity, level, message = only(rain("0.000002"))  # metres written for millimetres
    assert (severity, level) == (WARNING, "L2")
    assert "never exceeds 0.002 mm in a step of 3 hours, in 243 days" in message
    assert "adds up to 9.164 mm a year, next to nothing" in only(rain("0.000025"))[2]
    assert "adds up to 14,663 mm a year, more than almost any" in only(rain("0.04"))[2]
    assert "more than ever fell" in only(rain("0.3"))[2]


def test_a_dry_run_is_not_an_error(work):
    records(work, column(P, "0"))
    assert not check(work, "MET-002").findings


# ----------------------------------------------------------------- MET-003
def test_a_plausible_elevation(work):
    res = check(work, "MET-003")
    assert res.outcome == Outcome.PASS and not res.findings
    assert "cells lie -18 to 43 m above their nearest station" in res.summary
    assert res.metrics == {"temperature_lapse_rate": -0.0065, "precipitation_lapse_rate": 0.001}


@pytest.mark.parametrize(("key", "text", "severity", "level", "words"), [
    ("Temperature_Lapse_Rate", "0.0065", WARNING, "L2", "it gets warmer with height, by up to"),
    ("Temperature_Lapse_Rate", "-6.5", ERROR, "L0", "not per kilometre, and stops where the res"),
    ("Temperature_Lapse_Rate", "-0.65", ERROR, "L1", "by up to 28 degC between a station and a"),
    ("Temperature_Lapse_Rate", "-3", ERROR, "L1", "without a message, or stops where a surface"),
    ("Temperature_Lapse_Rate", "nan", ERROR, "L0", "= nan is not finite, and so are the temper"),
    ("Precipitation_Lapse_Rate", "inf", ERROR, "L1", "Precipitation Lapse Rate = inf is not fin"),
    ("Snow_Threshold", "nan", ERROR, "L1", "Snow Threshold = nan: DHSVM takes them, but no tem"),
    ("Temperature_Lapse_Rate", "", ERROR, "L0", "Lapse Rate = '' is not a number; DHSVM stops"),
    ("Precipitation_Lapse_Rate", "0.6", ERROR, "L1", "multiplies precipitation by up to 26.8 in"),
    ("Precipitation_Lapse_Rate", "-0.03", ERROR, "L1", "of the basin without any precipitation"),
    ("Precipitation_Lapse_Rate", "x", ERROR, "L0", "Precipitation Lapse Rate = 'x' is not a num"),
    ("Precipitation_Multiplier_Map", "1", ERROR, "L1", "multiplies precipitation by up to 7"),
    ("Precipitation_Multiplier_Map", "-0.1", ERROR, "L1", "and 0 for no change"),
    ("Precipitation_Multiplier_Map", "-9998", ERROR, "L1", "without any precipitation: DHSVM se"),
    ("Precipitation_Multiplier_Map", "-9999", ERROR, "L0", "stops ('No valid input of precipita"),
    ("Precipitation_Multiplier_Map", "nan", ERROR, "L0", "not above -9999 for none and stops"),
    ("Precipitation_Multiplier_Map", "inf", ERROR, "L1", "= inf is not finite, and so is the p"),
    ("Snow_Threshold", "273.6", ERROR, "L1", "Even at 10 degC 96% of the precipitation is snow"),
    ("Snow_Threshold", "-40", ERROR, "L1", "Precipitation stays rain down to -40 degC"),
    ("Rain_Threshold", "-9999", ERROR, "L1", "At -10 degC only 0.11% of the precipitation is sn"),
    ("Rain_Threshold", "1.5", WARNING, "L1", "DHSVM then divides snow from rain at 0.5 degC alo"),
])
def test_entries_that_give_other_weather(work, key, text, severity, level, words):
    edit(work, "CONSTANTS", **{key: text})
    got = only(check(work, "MET-003"))
    assert got[:2] == (severity, level) and words in got[2]


def test_a_lapse_rate_of_0_and_the_air_pressure(work):
    """No remark on the low hills of the synthetic case, one on a basin 2,000 m higher."""
    edit(work, "CONSTANTS", Temperature_Lapse_Rate="0")
    assert not check(work, "MET-003").findings
    (synthetic_dem() + 2000).tofile(work / "input" / "dem.bin")
    stations(work, {n: (a, b, z + 2000) for n, (a, b, z) in station_places().items()})
    severity, level, message = only(check(work, "MET-003"))
    assert (severity, level) == (Severity.INFO, "L2")
    assert "takes that of sea level now. At 2,175 m, the highest basin cell, that is 30% too much" \
        in message


@pytest.mark.parametrize(("key", "text"), [
    ("Temperature_Lapse_Rate", "0"), ("Temperature_Lapse_Rate", "-0.0098"),
    ("Precipitation_Lapse_Rate", "0"), ("Precipitation_Multiplier_Map", "0"),
    ("Precipitation_Multiplier_Map", "0.00015"), ("Rain_Threshold", "0.5"),
    ("Rain_Threshold", "input/rain.bin"),  # a map
])
def test_entries_that_give_plausible_weather(work, key, text):
    edit(work, "CONSTANTS", **{key: text})
    assert not check(work, "MET-003").findings


@pytest.mark.parametrize(("key", "usual", "odd", "severity", "words"), [
    ("Snow_Threshold", 0.5, -9999, ERROR, "Rain Threshold = -0.5, Snow Threshold = -9999: DHSVM"),
    ("Snow_Threshold", 0.5, 273.65, ERROR, "96% of the precipitation is snow"),
    ("Snow_Threshold", 0.5, np.nan, ERROR, "Snow Threshold = nan: DHSVM takes them, but no te"),
    ("Snow_Threshold", 0.5, -1.0, WARNING, "divides snow from rain at -1 degC alone"),
    ("Rain_Threshold", -0.5, -9999, ERROR, "Rain Threshold = -9999, Snow Threshold = 0.5: DHSV"),
    ("Precipitation_Multiplier_Map", 0.0, -9999, ERROR, "sets a result below 0 to 0"),
    ("Precipitation_Multiplier_Map", 0.0, np.nan, ERROR, "a map with nan in the basin, is not"),
    ("Precipitation_Multiplier_Map", 0.0, 1.0, ERROR, "a map with 0 to 1 in the basin, multiplies"),
])
def test_a_map_counts_in_the_cells_of_the_basin(work, key, usual, odd, severity, words):
    edit(work, "CONSTANTS", **{key: "input/constant.bin"})
    cells = np.full((NROWS, NCOLS), usual, "<f4")
    cells[synthetic_mask() == 0] = odd
    path = work / "input" / "constant.bin"
    cells.tofile(path)
    assert not check(work, "MET-003").findings
    cells[4:6, 3] = odd
    cells.tofile(path)
    got = only(check(work, "MET-003"))
    assert got[:2] == (severity, "L1") and words in got[2]
    if "Threshold" in key:
        assert got[2].startswith(f"in 2 of {(synthetic_mask() != 0).sum()} basin cells, ")
    [f] = check(work, "MET-003").findings
    assert f.where["entry"] == key.replace("_", " ")


def test_a_multiplier_as_a_map_gives_the_factor_of_each_cell(work):
    edit(work, "CONSTANTS", Precipitation_Multiplier_Map="input/constant.bin")
    dem, inside = synthetic_dem(), synthetic_mask() != 0
    height = dem - dem[inside].min()
    np.where(height > 0, 0.5 / np.maximum(height, 1), 7).astype("<f4").tofile(
        work / "input" / "constant.bin")  # one half more everywhere but in the lowest cell
    res = check(work, "MET-003")
    assert not res.findings and "multiplies precipitation by 1 to 1.5" in res.summary


def test_dhsvm_reads_the_lapse_rates_only_with_constant(work):
    edit(work, "OPTIONS", Temperature_lapse_rate="VARIABLE", Precipitation_lapse_rate="MAP")
    edit(work, "CONSTANTS", Temperature_Lapse_Rate="-6.5", Precipitation_Lapse_Rate="0.6")
    assert not check(work, "MET-003").findings
    # with a map of lapse rates the multiplier counts from an elevation of 1 m
    edit(work, "CONSTANTS", Precipitation_Multiplier_Map="0.02")
    message = only(check(work, "MET-003"))[2]
    assert "Multiplier Map = 0.02 leaves 100.0% of the basin without any precipitation" in message


@pytest.mark.parametrize(("change", "severity", "level", "words"), [
    (lambda z, k: 0.0, ERROR, "L1", None),
    (lambda z, k: z / 0.3048, ERROR, "L1", "They look like feet."),
    (lambda z, k: -9999.0 if k == 1 else z, ERROR, "L1",
     "station 2 (Valley): an elevation of -9,999 m, which no place on land has"),
    (lambda z, k: 60000.0 if k == 1 else z, ERROR, "L0",
     "beyond its table: it stops ('Table index out of bounds', exit 47, or 'Root not bracketed'"),
    (lambda z, k: z + 1500 if k == 1 else z, WARNING, "L2",
     "station 2 (Valley): an elevation of 1,628 m where the DEM has 128 m"),
])
def test_station_elevations(work, change, severity, level, words):
    # the hills of the synthetic case are low, so the limits are lower here too
    places = {n: (north, east, change(z, k)) for k, (n, (north, east, z)) in
              enumerate(station_places().items())}
    stations(work, places)
    res = check(work, "MET-003", max_elevation_offset_m=100)
    got = only(res)
    assert got[:2] == (severity, level) and (words is None or words in got[2])


@pytest.mark.parametrize(("value", "level", "words"), [
    (-9999, "L1", "the DEM holds -9,999 there, first at row 6, column 2. DHSVM takes it as it is, "
                  "and moves the temperature of the stations to that height; the water of the cel"),
    (32767, "L1", "the DEM holds 32,767 there"),
    (np.nan, "L0", "the DEM holds nan there, first at row 6, column 2. DHSVM gets no temperature"),
    (-np.inf, "L0", "the DEM holds -inf there"),
])
def test_basin_cells_without_an_elevation(work, value, level, words):
    clean = check(work, "MET-003")
    dem, path = synthetic_dem(), work / "input" / "dem.bin"
    dem[6, 2:4] = value
    dem.tofile(path)
    res = check(work, "MET-003")
    severity, found, message = only(res)
    assert (severity, found) == (ERROR, level) and words in message
    assert message.startswith(f"2 of {(synthetic_mask() != 0).sum()} basin cells have no elevation")
    assert res.summary == clean.summary  # the other entries are judged by the other cells
    dem[:] = value
    dem.tofile(path)
    res = check(work, "MET-003")
    assert only(res)[0] == ERROR and res.summary.startswith("no basin cell has an elevation")


def test_a_station_beside_the_basin_where_the_dem_has_no_elevation(work):
    """Listed stations have their own elevation, and a DEM often holds -9999 outside the basin."""
    dem = synthetic_dem()
    dem[synthetic_mask() == 0] = -9999
    dem.tofile(work / "input" / "dem.bin")
    places = station_places()
    north, east, _ = places["Ridge"]
    places["Ridge"] = (north + 2 * 30, east - 2 * 30, 170.0)  # from row 2, column 2 to the corner
    stations(work, places)
    assert not check(work, "MET-003").findings


def test_elevations_near_the_dem_pass(work):
    stations(work, {n: (a, b, z + 90) for n, (a, b, z) in station_places().items()})
    assert not check(work, "MET-003").findings


# ----------------------------------------------------------------- MET-004
def test_a_record_for_each_step(work):
    res = check(work, "MET-004")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == ("3 of 3 station files have a record for each of the 57 steps from "
                           "10/01/1970-00 to 10/08/1970-00")


def lines(work, change, names=tuple(STATIONS)):
    for name in names:
        path = work / "input" / f"{name.lower()}.txt"
        path.write_text("".join(change(path.read_text().splitlines(keepends=True))))


@pytest.mark.parametrize(("change", "words"), [
    (lambda t: t[:20] + t[21:], "has no record for 10/03/1970-12; DHSVM stops at the step of "
                                "10/03/1970-12 ('Invalid date specified in', exit 23)"),
    (lambda t: t[:30], "ends on 10/04/1970-15, before the step of 10/04/1970-18"),
    (lambda t: t[8:], "begins on 10/02/1970-00, after the first step, 10/01/1970-00; DHSVM stops "
                      "at its first step"),
    (lambda t: ["date T W RH SW LW P\n", *t], "has 'date' in line 1 where DHSVM reads a date"),
    (lambda t: [], "holds no record; DHSVM stops at its first step"),
    (lambda t: [*t[:20], "10/03/19"], "is cut off after a date in line 21; DHSVM stops at the step "
                                      "of 10/03/1970-12 ('Date in met file does not correspond "
                                      "to current model time', exit 28)"),
    (lambda t: t[::2], "The records are 6 hours apart, the steps 3 hours."),
    (lambda t: [*t[:9], t[10], t[9], *t[11:]], "has its record of 10/02/1970-06 before that of"),
    (lambda t: [line.replace("\n", " 0\n") for line in t], "has 7 numbers after the date in line "
                                                           "1, and DHSVM reads 6"),
    (lambda t: [line.rsplit(" ", 1)[0] + "\n" for line in t], "has 5 numbers after the date in "
                                                              "line 1, and DHSVM reads 6"),
])
def test_a_step_without_a_record(work, change, words):
    lines(work, change)
    severity, level, message = only(check(work, "MET-004"))
    assert (severity, level) == (ERROR, "L0") and words in message
    assert "The files of 2 more stations have the same fault." in message


def test_what_a_record_holds_is_said_where_it_does_not_fit(work):
    lines(work, lambda t: [line.replace("\n", " 0\n") for line in t], names=["Ridge"])
    message = only(check(work, "MET-004"))[2]
    assert message.endswith("A record is a date and 6 numbers here: air temperature, wind speed, "
                            "relative humidity, shortwave, longwave, precipitation.")
    # the numbers mean nothing then, so the rules on them have nothing to say
    lines(work, lambda t: [line.replace("\n", " 0\n") for line in t], names=["Valley", "Mouth"])
    for rule in ("MET-002", "CFG-001"):
        res = check(work, rule)
        assert res.outcome == Outcome.SKIP and "see DHSVM-MET-004" in res.summary


def test_every_fault_gets_a_finding(work):
    lines(work, lambda t: t[:30], names=["Ridge"])
    lines(work, lambda t: t[:20] + t[21:], names=["Mouth"])
    found = check(work, "MET-004").findings
    assert [f.where["stations"] for f in found] == [["Mouth"], ["Ridge"]]  # the first to stop it
    assert check(work, "MET-004").summary.startswith("1 of 3 station files have")


def test_records_that_dhsvm_passes_over(work):
    def hourly(k, row):
        begin = START + timedelta(hours=k)
        row[0] = f"{begin:%m/%d/%Y-%H}"
    for name in STATIONS:
        rows = forcing_records(8, 1)
        write_records(work / "input" / f"{name.lower()}.txt", rows)
    severity, level, message = only(check(work, "MET-004"))
    assert (severity, level) == (ERROR, "L1")
    assert message == ("DHSVM passes over 112 records in each file of all 3 stations, with 67% of "
                       "the precipitation, without a message. It uses one record for each step of "
                       "3 hours, and the records are 1 hour apart")
    edit(work, "TIME", Time_Step=1)
    assert not check(work, "MET-004").findings


def test_a_time_that_is_there_twice(work):
    lines(work, lambda t: [*t[:9], t[8].replace(" 0.00060", " 0.00100"), *t[9:]], names=["Ridge"])
    _, _, message = only(check(work, "MET-004"))
    assert message.startswith("DHSVM passes over 1 record in the file of station 1 (Ridge), with ")
    assert message.endswith("and some times are there twice")


def test_records_before_and_after_the_run_do_no_harm(work):
    edit(work, "TIME", Model_Start="10/02/1970-00", Model_End="10/07/1970-21")
    res = check(work, "MET-004")
    assert not res.findings and "each of the 48 steps" in res.summary


# --------------------------------------------------------------- mutations
@pytest.mark.parametrize(("name", "rule", "severity", "level", "words"), [
    ("stations-beside-the-grid", "MET-001", ERROR, "L1", "north and east coordinates look swap"),
    ("rain-in-mm", "MET-002", ERROR, "L1", "DHSVM wants metres per time step, not millimetres"),
    ("temperature-in-kelvin", "MET-002", ERROR, "L1", "Kelvin?"),
    ("lapse-rate-sign", "MET-003", WARNING, "L2", "Temperature Lapse Rate = 0.0065: it gets war"),
    ("gap-in-forcing", "MET-004", ERROR, "L0", "has no record for 10/01/1970-12"),
    ("finer-forcing", "MET-004", ERROR, "L1", "the records are 1 hour apart"),
])
def test_mutations_are_caught(work, tmp_path, name, rule, severity, level, words):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    mutated, m = mutate_case(case, name, tmp_path / "mut")
    assert m.info.targets == (f"DHSVM-{rule}",)
    for r in dhsvm.check(mutated, work).results:
        if r.rule.id == f"DHSVM-{rule}":
            got = only(r)
            assert got[:2] == (severity, level) and words in got[2]
        else:
            assert r.outcome != Outcome.FAIL, (r.rule.id, r.summary)


@pytest.mark.parametrize(("name", "words"), [
    ("stations-beside-the-grid", "no file lies in the basin with UTM Zone = 11 (0 of 3 files"),
    ("stray-forcing-file", f"the folder of the forcing also holds '{POINTS['Mouth']}~'"),
])
def test_mutations_of_gridded_forcing(gridded, tmp_path, name, words):
    case = DhsvmCase(gridded / "INPUT.synthetic", gridded)
    mutated, _ = mutate_case(case, name, tmp_path / "mut")
    res = dhsvm.check(mutated, gridded, rules=["MET-001"]).results[0]
    assert words in only(res)[2]


def test_the_mutants_of_station_files(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)

    def files(name, params=None):
        mutated, _ = mutate_case(case, name, tmp_path / name, params)
        f = DhsvmCase(mutated, work).forcing
        assert [s.path.parent.name for s in f.used] == ["forcing"] * 3
        return [re.split(r"\s+", line) for line in f.used[0].path.read_text().splitlines()]

    old = forcing_records()
    new = files("rain-in-mm")
    assert [float(r[P]) for r in new] == pytest.approx([1000 * float(r[P]) for r in old])
    assert [r[:P] for r in new] == [r[:P] for r in old]
    assert float(files("temperature-in-kelvin")[0][T]) == pytest.approx(float(old[0][T]) + 273.15)
    assert files("gap-in-forcing", {"step": 7}) == [r for k, r in enumerate(old) if k != 7]
    new = files("finer-forcing", {"parts": 6})
    assert len(new) == 6 * len(old) and new[1][0] == "10/01/1970-00:30"
    assert sum(float(r[P]) for r in new) == pytest.approx(sum(float(r[P]) for r in old))
    for name, params, words in (("gap-in-forcing", {"step": 57}, "the steps 0 to 56"),
                                ("finer-forcing", {"parts": 7}, "does not have 7 parts"),
                                ("stray-forcing-file", None, "listed in the INPUT")):
        with pytest.raises(MutationError, match=words):
            mutate_case(case, name, tmp_path / "x", params)
    assert STEP * 3600 % 6 == 0
