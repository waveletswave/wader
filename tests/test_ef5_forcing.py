"""The files of weather that EF5 opens, and when. The last test lets EF5 ask for them."""

from __future__ import annotations

import itertools
import random
import re
from datetime import datetime, timedelta

import pytest
from ef5_setups import FULL, SMALL, change, run_ef5, small_case

from wader.core import InputProblem
from wader.models.ef5.control import Control, Rejected, Step, scan_time
from wader.models.ef5.forcing import Clock, files, steps, too_fine


def names(text: str, key: str = "precip") -> dict[str, int]:
    """The files of a forcing and for how many time steps each one serves."""
    [task] = Control.read(text).runs
    return {name: len(use.steps) for name, use in files(task, key).items()}


def test_the_time_in_a_name_is_the_end_of_the_interval():
    rain = names(SMALL)
    assert len(rain) == 48 and set(rain.values()) == {1}
    assert list(rain)[0] == "rain/rain_2020022801.tif"  # TIME_BEGIN is 2020022800
    assert list(rain)[-1] == "rain/rain_2020030100.tif"  # TIME_END
    assert names(SMALL, "pet") == {"pet/pet_20200229.asc": 24, "pet/pet_20200301.asc": 24}


def test_monthly_evapotranspiration_comes_a_month_ahead():
    """A run that begins in June opens the file of July first."""
    text = change(SMALL, TIME_BEGIN="2020060100", TIME_END="2020070200", TIMESTEP="1d")
    text = text.replace("FREQ=1h", "FREQ=1d").replace("FREQ=1d\nLOC=pet", "FREQ=1m\nLOC=pet")
    text = text.replace("pet_YYYYMMDD.asc", "pet_MM.asc")
    assert names(text, "pet") == {"pet/pet_07.asc": 30, "pet/pet_08.asc": 1}


def test_a_long_range_step_leaves_the_files_behind():
    text = change(SMALL, TIMESTEP="1h\nTIMESTEP_LR=6h\nTIME_BEGIN_LR=2020022802")
    [task] = Control.read(text).runs
    late = [(name[-6:-4], step) for name, use in files(task, "precip").items()
            for step in use.steps if use.until < step]
    # from 02 h on EF5 goes on by 6 hours at a step, and by one file
    assert late[0] == ("03", scan_time("2020022808"))


def test_periods_without_an_end():
    [task] = Control.read(change(SMALL, TIMESTEP="0h")).runs
    with pytest.raises(InputProblem, match="EF5 never ends"):
        next(steps(task))
    [task] = Control.read(change(SMALL, TIME_END="|")).runs
    with pytest.raises(InputProblem, match="without a time"):
        next(steps(task))


# ------------------------------------------------------------------------ random clocks
COUNTS = (1, 1, 1, 2, 3, 5, 6, 7, 12, 15, 24, 30, 60, 90)


def clocks(rng: random.Random) -> str:
    """A control file with other time steps, another period, and other frequencies and names."""
    def every() -> str:
        return f"{rng.choice(COUNTS)}{rng.choice('uuhhhddmys')}"

    def name(ending: str) -> str:
        parts = ["YYYY", "MM", "DD", "HH", "UU", "SS"][:6 if rng.random() < 0.8
                                                       else rng.randrange(1, 7)]
        if rng.random() < 0.5:
            rng.shuffle(parts)
        for _ in range(rng.randrange(4)):
            parts.insert(rng.randrange(len(parts) + 1),
                         rng.choice(["x", "_", ".", "rain", "-", "DD", "YYYY", "MM"]))
        return "".join(parts) + ending

    def stamp(when: int) -> str:
        return f"{datetime(1970, 1, 1) + timedelta(seconds=when):%Y%m%d%H%M%S}"

    text = FULL.replace("STYLE=CALI_DREAM\nMODEL", "STYLE=SIMU\nMODEL").replace(
        "ENSEMBLETASK=several\n", "")
    for key in ("TEMPFORECAST", "PRECIPFORECAST", "INUNDATION", "INUNDATION_PARAM_SET",
                "OUTPUT_GRIDS", "SCF_GRID"):
        text = change(text, **{key: None})
    if rng.random() < 0.5:
        text = change(text, SNOW=None, SNOW_PARAM_SET=None, TEMP=None, SNOW_CALI_PARAM=None)
    text = text.replace("TYPE=TIF\nUNIT=C", "TYPE=ASC\nUNIT=C").replace("DEM=air.tif\n", "")
    step = every()
    seconds = Step.read(step).seconds
    begin = scan_time(f"{rng.choice([1979, 1999, 2000, 2016, 2019, 2023])}{rng.randrange(1, 13):02}"
                      f"{rng.randrange(1, 29):02}{rng.randrange(24):02}")
    begin += rng.choice([0, 0, rng.randrange(3600)])
    end = begin + min(seconds * rng.randrange(1, 60) + rng.randrange(seconds), 86_400 * 365 * 40)
    long = {"TIMESTEP_LR": None, "TIME_BEGIN_LR": None}
    if rng.random() < 0.35:
        long = {"TIMESTEP_LR": every(), "TIME_BEGIN_LR": stamp(rng.randrange(begin, end + 1))}
    text = change(text, TIMESTEP=step, TIME_BEGIN=stamp(begin), TIME_END=stamp(end), **long)
    for section, ending in (("PrecipForcing rain", ".tif"), ("PETForcing pet", ".asc"),
                            ("TempForcing air", ".asc")):
        at = text.index(f"[{section}]")
        block = text[at: text.index("\n\n", at)]
        often = next((f for f in (every() for _ in range(20)) if Step.read(f).seconds >= seconds
                      or rng.random() < 0.02), step)
        new = re.sub(r"FREQ=\S+", f"FREQ={often}", re.sub(r"NAME=\S+", f"NAME={name(ending)}",
                                                          block))
        text = text.replace(block, new)
    return text


def test_ef5_asks_for_the_same_files(ef5_bin, tmp_path):
    """150 random clocks: time steps, periods, frequencies and names of all kinds, and no file at
    all. EF5 asks for the files that wader names, in the same order, and ``missingQPE`` counts
    those of precipitation. 4,000 more have been compared by hand."""
    rng = random.Random(8)
    work = small_case(tmp_path / "small").parent
    for folder in ("rain", "pet"):
        for path in (work / folder).iterdir():
            path.unlink()
    compared = asked = fine = 0
    while compared < 150:
        text = clocks(rng)
        try:
            [task] = Control.read(text).runs
        except Rejected as exc:
            assert "lacks a part of the time" in str(exc)
            continue
        times = list(itertools.islice(steps(task), 3001))
        if len(times) > 3000:
            continue  # a long-range step of seconds
        (work / "control.txt").write_text(text)
        got = run_ef5(ef5_bin, work)
        if too_fine(task):
            assert any("must be greater or equal to the overall time step" in e
                       for e in got.errors) and not got.ended, text
            fine += 1
            continue
        for key, word in (("precip", "precip"), ("pet", "PET"), ("temp", "Temp")):
            if key == "temp" and not task.snow:
                assert not got.missing(word)
                continue
            clock = Clock(task.forcing[key], task.begin)
            mine = [name for name, _ in itertools.groupby(clock.at(t) for t in times)]
            assert got.missing(word) == mine, text
            assert list(files(task, key)) == list(dict.fromkeys(mine))
            asked += len(mine)
            if key == "precip":
                assert got.results["missingQPE"] + got.results["missingQPF"] == len(mine)
        compared += 1
    assert asked > 1500 and fine, (asked, fine)
