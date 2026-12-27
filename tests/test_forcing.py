"""What DHSVM reads from the station files (ReadMetRecord.c) and which stations it takes."""

from __future__ import annotations

import math
import re
from datetime import datetime

import numpy as np
import pytest
from conftest import POINTS, START, STATIONS, forcing_records, grid_the_forcing, write_records

from wader.core import NotApplicable
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.forcing import _follow, _scan_records, _seconds, parse_records

SIX = "1.5 2 70 100 300 0.001"
FIRST = "10/01/1970-00"


def parse(text, width=6):
    return parse_records(text.encode("latin-1"), width)


@pytest.fixture
def work(synthetic):
    return synthetic[1]


def forcing(work, **values):
    """The forcing of the synthetic case with entries of [OPTIONS] or [METEOROLOGY] changed."""
    text = (work / "INPUT.synthetic").read_text()
    for key, value in values.items():
        key = key if key.isupper() else key.replace("_", " ")  # GRID_DECIMAL has one
        text, n = re.subn(rf"(?m)^({re.escape(key)}\s*=).*$", rf"\g<1> {value}", text)
        assert n == 1, key
    (work / "INPUT.synthetic").write_text(text)
    return DhsvmCase(work / "INPUT.synthetic", work).forcing


# ----------------------------------------------------------------- records
def test_a_record_is_a_date_and_numbers():
    times, numbers, stop, kind = parse(f"{FIRST} {SIX}\n10/01/1970-03 {SIX}\n")
    assert (stop, kind) == ("", "") and numbers.dtype == np.float32
    assert times.tolist() == [_seconds(datetime(1970, 10, 1, h)) for h in (0, 3)]
    assert numbers[1].tolist() == pytest.approx([1.5, 2, 70, 100, 300, 0.001])


@pytest.mark.parametrize("text", [
    f"{FIRST} {SIX}\r\n10/01/1970-03 {SIX}\r\n",  # from Windows
    f"\n\n{FIRST} {SIX}\n\n   10/01/1970-03\t{SIX}",  # empty lines, tabs, no end of line
    f"{FIRST} {SIX} 10/01/1970-03 {SIX}",  # all in one line
    f"{FIRST}\n{SIX.replace(' ', chr(10))}\n10/01/1970-03 {SIX}",  # one number a line
    f"{FIRST}:00 {SIX}\n10/01/1970-03:00:00 {SIX}",  # minutes and seconds
    f"{FIRST} {SIX}\n10/01/1970-03 +1.5 2. 7e1 0x64 300 .1e-2",  # other ways to write them
])
def test_dhsvm_does_not_look_at_the_ends_of_lines(text):
    times, numbers, stop, _ = parse(text)
    assert not stop and len(times) == 2
    assert numbers[1].tolist() == pytest.approx([1.5, 2, 70, 100, 300, 0.001])


def test_words_that_are_numbers_to_dhsvm():
    _, numbers, stop, _ = parse(f"{FIRST} nan inf -INF infinity 1e99 NaN")
    assert not stop and [str(v) for v in numbers[0]] == ["nan", "inf", "-inf", "inf", "inf", "nan"]


@pytest.mark.parametrize(("text", "records", "kind", "words"), [
    ("date t w h s l p\n" + f"{FIRST} {SIX}\n", 0, "date", "'date' in line 1 where DHSVM reads a"),
    (f"{FIRST} {SIX}\n1970-10-01-03 {SIX}", 1, "date", "'1970-10-01-03' in line 2 where DHSVM"),
    (f"{FIRST} {SIX}\n10/01/1970-24 {SIX}", 1, "date", "'10/01/1970-24' in line 2"),
    (f"{FIRST} {SIX} 0\n10/01/1970-03 {SIX} 0", 1, "date", "has 7 numbers after the date in li"),
    # a date without an hour is midnight, so the hour is the first number
    (f"10/01/1970 00 {SIX}\n10/01/1970 03 {SIX}", 1, "date", "has 7 numbers after the date in l"),
    (f"{FIRST},{SIX.replace(' ', ',')}\n", 0, "date", "'10/01/1970-00,1.5,2,70,100,300,0.001'"),
    (f"{FIRST} 1,5 2 70 100 300 0,001\n", 0, "numbers", "',5' in line 1 where DHSVM reads a num"),
    (f"{FIRST} {SIX}\n10/01/1970-03 1.5 M 70 100 300 0\n", 1, "numbers", "'M' in line 2 where"),
    (f"{FIRST} {SIX}\n10/01/1970-03 1.5 2 70", 1, "numbers", "has 3 numbers after the date in li"),
    (f"{FIRST} {SIX}\n10/01/19", 1, "cut", "is cut off after a date in line 2"),
    (f"{FIRST} {SIX}\n10/", 1, "date", "'10/' in line 2 where DHSVM reads a date"),
])
def test_what_dhsvm_cannot_read(text, records, kind, words):
    times, numbers, stop, got = parse(text)
    assert (len(times), len(numbers), got) == (records, records, kind) and words in stop


def test_a_number_too_few_takes_the_month_of_the_next_date():
    # "10" is a number, and the rest of the date is then none
    text = "\n".join(f"10/0{d}/1970-00 1.5 2 70 100 300" for d in (1, 2, 3))
    times, numbers, stop, kind = parse(text)
    assert len(times) == 1 and numbers[0].tolist() == [1.5, 2, 70, 100, 300, 10]
    assert (stop, kind) == ("has 5 numbers after the date in line 1, and DHSVM reads 6", "date")


def test_a_number_can_be_a_date_to_dhsvm(work):
    """A number broken in two leaves the last one of its record for the next date. DHSVM takes any
    word of three to six numbers with something between them: "7.5e-06" is July 5th of the year 0,
    06 h, so it goes on to the numbers and stops there."""
    text = f"{FIRST} 1.5 2 7\n0 100 300 7.5e-06\n10/01/1970-03 {SIX}"
    times, _, stop, kind = parse(text)
    assert len(times) == 1 and kind == "numbers"
    assert stop == "has 3 numbers after the date in line 1, and DHSVM reads 6"


def test_a_file_that_is_cut_off(work):
    """At the end of the file DHSVM compares the last date once more. If that is the time of the
    step, it goes on to the numbers."""
    rows = [" ".join(r) for r in forcing_records()]
    path = work / "input" / "ridge.txt"
    for end, kind in (("10/04/1970-0", "cut"), (rows[20].split()[0], "numbers"),
                      (rows[20][:-3], ""), (rows[20][:-9], "numbers")):
        path.write_text("\n".join([*rows[:20], end]))
        s = forcing(work).series[0]
        assert (s.used, s.kind) == ((20, kind) if kind else (21, "end")), end


def test_both_ways_to_read_agree():
    rng = np.random.default_rng(1)
    rows = [f"10/{d:02d}/1970-{h:02d} " + " ".join(f"{v:.6g}" for v in rng.normal(0, 1e3, 6))
            for d in range(1, 32) for h in range(24)]
    data = "\n".join(rows).encode()
    quick, slow = parse_records(data, 6), _scan_records(data, 6)
    assert quick[2:] == slow[2:] == ("", "")
    assert (quick[0] == slow[0]).all() and quick[1].tobytes() == slow[1].tobytes()
    assert len(quick[0]) == 31 * 24


# --------------------------------------------- the record that each step gets
@pytest.mark.parametrize(("times", "wanted", "places"), [
    ([0, 3, 6, 9], [0, 3, 6], [0, 1, 2]),
    ([-3, 0, 3], [0, 3], [1, 2]),  # records before the start are passed over
    ([0, 1, 2, 3, 4, 5, 6], [0, 3, 6], [0, 3, 6]),  # and so are those between two steps
    ([0, 3, 9], [0, 3, 6, 9], [0, 1]),  # at a gap DHSVM reads to the end of the file
    ([3, 6], [0, 3], []),
    ([0, 3], [0, 3, 6], [0, 1]),
    ([0, 6, 3, 9], [0, 3, 6, 9], [0, 2]),  # it never looks back
    ([0, 3, 3, 6], [0, 3, 6], [0, 1, 3]),  # the first of two with the same time
    ([], [0], []),
])
def test_dhsvm_only_reads_on(times, wanted, places):
    assert _follow(np.array(times, dtype=np.int64), np.array(wanted)).tolist() == places


# ---------------------------------------------------------------- stations
def test_a_station_becomes_a_cell(work):
    f = forcing(work)
    assert [(s.name, s.row, s.col) for s in f.used] == [(n, *rc) for n, rc in STATIONS.items()]
    assert str(f.used[1]) == "2 (Valley)" and f.used[1].elevation == 128.0
    assert f.columns == ("air temperature", "wind speed", "relative humidity", "shortwave",
                         "longwave", "precipitation")
    assert f.steps.count == 57 and f.steps.time(56) == datetime(1970, 10, 8)
    # The grid begins at north 5000480, and Round() goes away from zero at a half. The
    # coordinates are C floats, half a metre apart here.
    for north, row in ((5000480.0, -1), (5000479.9, -1), (5000479.5, 0), (5000450.5, 0),
                       (5000450.0, 1), (5000000.0, 16), (5000000.5, 15)):
        assert forcing(work, North_Coordinate_1=north).stations[0].row == row, north


def test_which_stations_dhsvm_uses(work):
    f = forcing(work, East_Coordinate_2=499000)
    assert [s.name for s in f.used] == ["Ridge", "Mouth"] and len(f.stations) == 3
    assert len(forcing(work, Outside="TRUE").used) == 3
    f = forcing(work, MM5="TRUE")
    with pytest.raises(NotApplicable, match="MM5"):
        _ = f.used
    f = forcing(work, MM5="FALSE", Wind_Source="MODEL")
    with pytest.raises(NotApplicable, match="wind model"):
        _ = f.used


def test_the_options_say_which_numbers_a_record_has(work):
    f = forcing(work, Sensible_Heat_Flux="TRUE", Precipitation_Separation="TRUE",
                Temperature_lapse_rate="VARIABLE", Precipitation_lapse_rate="VARIABLE")
    assert f.columns[5:] == ("soil temperature 1", "soil temperature 2", "soil temperature 3",
                             "precipitation", "rain", "snow", "precipitation lapse rate",
                             "temperature lapse rate")
    f = forcing(work, Sensible_Heat_Flux="FALSE", Precipitation_Separation="FALSE",
                Temperature_lapse_rate="MAP", Precipitation_lapse_rate="CONSTANT",
                Precipitation_Source="RADAR")
    assert f.columns[4:] == ("longwave",)


def test_the_summary_of_a_station(work):
    records = forcing_records()
    records[3][1], records[7][5], records[9][2] = "-40", "nan", "31"
    write_records(work / "input" / "ridge.txt", records)
    ridge, valley, _ = forcing(work).series
    assert (ridge.records, ridge.used, ridge.stop, ridge.spacing) == (64, 57, "", 3.0)
    assert (ridge.first, ridge.last) == (START, datetime(1970, 10, 8, 21))
    assert ridge.low["air temperature"] == -40 and ridge.when["air temperature", "low"] == 3
    assert ridge.high["wind speed"] == 31 and ridge.when["wind speed", "high"] == 9
    assert ridge.broken == {"longwave": 1} and ridge.when["longwave", "broken"] == 7
    assert valley.total["precipitation"] == pytest.approx(2 * 0.0048)  # two days of rain
    assert valley.warmth / valley.used == pytest.approx(5.67e-8 * 283.1 ** 4, rel=0.01)
    assert valley.bright == valley.total["shortwave"] and valley.dark == 0
    # records after the last step do not count
    assert ridge.total["precipitation"] == valley.total["precipitation"]


def test_numbers_beyond_the_limits_of_dhsvm_do_not_move_the_light(work):
    """ReadMetRecord sets the shortwave to 0 to 1380 W/m2, so a mark for missing data in the
    middle of a night or of a day hardly changes the hour around which the light lies."""
    records = forcing_records()
    records[8][4], records[12][4] = "-9999", "99999"
    write_records(work / "input" / "ridge.txt", records)
    ridge, valley, _ = forcing(work).series
    assert ridge.bright == pytest.approx(valley.bright + 1380 - float(records[4][4]), abs=0.1)
    at = [math.atan2(s.light.imag, s.light.real) * 12 / math.pi % 24 for s in (ridge, valley)]
    assert at[0] == pytest.approx(at[1], abs=0.5)


# ---------------------------------------------------------- gridded forcing
def test_gridded_forcing_is_the_same_weather(work):
    listed = forcing(work)
    want = {s.station.name: (s.station.row, s.station.col, s.total) for s in listed.series}
    grid_the_forcing(work)
    f = forcing(work)
    assert f.gridded and not f.problems and not f.strangers and not f.missing
    got = {s.station.name: (s.station.row, s.station.col, s.total) for s in f.series}
    assert got == {POINTS[name]: values for name, values in want.items()}
    assert str(f.used[0]) == f.used[0].name  # gridded stations have no number


def test_the_folder_of_gridded_forcing(work):
    grid_the_forcing(work)
    folder = work / "input" / "forcing"
    for name in ("README", ".hidden", "data_45.15", f"{POINTS['Ridge']}~", "data_46_-120.1"):
        (folder / name).write_text("")
    f = forcing(work)
    assert f.strangers == [".hidden", "README", "data_45.15"]
    # the copy lies where the original does, and DHSVM opens the original for it
    assert [s.name for s in f.used].count(f"{POINTS['Ridge']}~") == 1 and len(f.used) == 4
    assert {s.path.name for s in f.used} == set(POINTS.values())
    # DHSVM makes the names anew, with GRID_DECIMAL digits
    f = forcing(work, GRID_DECIMAL=4)
    assert not f.used and len(f.missing) == 4
    assert not forcing(work, GRID_DECIMAL=5, Outside="TRUE").used


def test_the_basin_mask_limits_gridded_forcing(work):
    grid_the_forcing(work)
    mask = np.fromfile(work / "input" / "mask.bin", dtype="u1").reshape(16, 12)
    mask[STATIONS["Valley"]] = 0
    mask.tofile(work / "input" / "mask.bin")
    assert {s.name for s in forcing(work).used} == {POINTS["Ridge"], POINTS["Mouth"]}


def test_paths_start_where_dhsvm_starts(work):
    cfg = DhsvmConfig.read(work / "INPUT.synthetic")
    path = work / "input" / "ridge.txt"
    cfg.with_value("METEOROLOGY", "Station File 1", str(path)).write(work / "INPUT.absolute")
    f = DhsvmCase(work / "INPUT.absolute", work).forcing
    assert f.used[0].path == path and not f.series[0].stop
