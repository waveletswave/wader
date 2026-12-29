"""EF5's control file, read as EF5 reads it. The last tests ask EF5's own parser."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest
from ef5_setups import FULL, SMALL, change, described, mass_balance_cases, read_with

from wader.models.ef5.control import (
    Control,
    DatedName,
    Rejected,
    Step,
    atof,
    atoi,
    say_time,
    scan_time,
)


def test_the_small_control_file():
    c = Control.read(SMALL)
    [task] = c.runs
    assert (c.basic.dem, c.basic.projection, c.basic.esri) == ("dem.asc", "laea", True)
    assert [(g.name, g.column, g.row) for g in task.basin.gauges] == [("outlet", 5, 11),
                                                                      ("inner", 5, 6)]
    rain = task.forcing["precip"]
    assert (rain.type, rain.folder, str(rain.every), rain.per.seconds) == ("tif", "rain", "1 hour",
                                                                           3600)
    [numbers] = task.sets["water"].numbers.values()
    assert {name: float(n.value) for name, n in numbers.items()} == {
        "wm": 1, "b": 1, "im": 5, "ke": 1, "fc": 5, "iwu": 60}
    assert task.sets["water"].grids["wm"].value == "wm.tif"
    assert (say_time(task.begin), say_time(task.end)) == ("2020-02-28 00:00", "2020-03-01 00:00")
    assert SMALL.split("\n")[numbers["wm"].line - 1].startswith("WM=1 ")


@pytest.mark.parametrize("text, value", [
    ("LOC=rain folder", None),  # a value ends at a space, and "folder" is no entry
    ("LOC=rain#folder", "rain#folder"),  # not at a "#"
    ("LOC=rain\tfolder", "rain\tfolder"),  # nor at a tab
    ("LOC=rain # folder", "rain"), ("LOC=rain // folder", "rain"), ("LOC=/* here: */rain", None),
    ("loc=rain", "rain"), ("LOC=RAIN", "RAIN"),
])
def test_where_a_value_ends(text, value):
    changed = SMALL.replace("LOC=rain", text)
    if value is None:
        with pytest.raises(Rejected):
            Control.read(changed)
    else:
        assert Control.read(changed).runs[0].forcing["precip"].folder == value


@pytest.mark.parametrize("text, said", [
    ("2017040105", "2017-04-01 05:00"), ("201704010530", "2017-04-01 05:30"),
    ("20170401", "2017-04-01 00:00"), ("2017-04-01", "2016-12-04 00:01"),
    ("201713", "2018-01-00"),
])
def test_what_ef5_makes_of_a_time(text, said):
    got = scan_time(text)
    assert say_time(got) == said if len(said) > 10 else got is not None


def test_a_file_that_ends_in_a_comment():
    """Without a line break behind it; nor does one that is never closed trouble EF5."""
    for end in ("# the end", "// the end", "/* the end", "/* the end */", "the end", "[the end"):
        assert [t.name for t in Control.read(SMALL + end).runs] == ["run"], end
    with pytest.raises(Rejected, match="there is no '=' after 'the end'"):
        Control.read(SMALL + "the end\n")


def test_steps_of_time():
    assert [Step.read(t).seconds for t in ("30u", "1h", "h", "2d", "1m", "1y")] == [
        1800, 3600, 3600, 172_800, 30 * 86_400, 365 * 86_400]
    assert Step.read("1 h") is None and Step.read("60") is None
    january = scan_time("2020013100")
    assert say_time(Step.read("1m").after(january)) == "2020-03-02 00:00"  # 31 February


def test_numbers_are_read_as_far_as_they_go():
    assert [atof(t) for t in ("0,8", "5%", "abc", "", "1e3", ".5", "0x10")] == [
        0, 5, 0, 0, 1000, 0.5, 16]
    assert [atoi(t) for t in ("12abc", "x", "-7", "4294967297")] == [12, 0, -7, 1]


def test_the_name_of_a_file():
    name = DatedName.read("rain_YYYYMMDDHH.tif", "h")
    assert name.at(scan_time("2017040105")) == "rain_2017040105.tif"
    assert DatedName.read("rain_YYYYMMDD.tif", "h") is None  # no hour, but a file for each
    # each part of the time is written once, where it stands first
    assert DatedName.read("MM/YYYYMMDD.tif", "d").at(scan_time("20170401")) == "04/2017MM01.tif"


@pytest.mark.parametrize("change_, message", [
    (("[Gauge inner]", "[Gage inner]"), r"line 29: EF5 knows no section 'Gage'"),
    (("GAUGE=inner\n\n", "GAUGE=upper\n\n"), r"line 36: GAUGE=upper: there is no gauge of"),
    (("DDM=ddm.asc\n", ""), r"lacks DDM"),
    (("KE=1\n", ""), r"lacks KE for gauge outlet"),
    (("KE=1\n", "KE=1\nKE=1\n"), r"KE"),
    (("FREQ=1h\n", "FREQ=60\n"), r"FREQ"),
    (("rain_YYYYMMDDHH.tif", "rain_YYYYMMDD.tif"), r"the NAME of \[PrecipForcing rain\] lacks"),
    (("STYLE=SIMU\n", ""), r"STYLE"),
    (("TASK=run", "TASK=runs"), r"TASK=runs"),
    (("DEM=dem.asc", "DEM=" + "x" * 256), r"longer than 255 characters"),
])
def test_what_ef5_refuses(change_, message):
    assert change_[0] in SMALL
    with pytest.raises(Rejected, match=message):
        Control.read(SMALL.replace(*change_, 1))


def test_other_values_for_entries():
    c = Control.read(SMALL)
    [wm] = c.find("crestparamset", "soil", "wm")
    text = c.with_values({wm: "2\nB_GRID=b.tif"})
    assert text == SMALL.replace("WM=1 ", "WM=2\nB_GRID=b.tif ")
    assert Control.read(text).runs[0].sets["water"].grids["b"].value == "b.tif"


# ------------------------------------------------------------------- EF5's own parser
VALUES = """1h|3u|0h|h|60|1y|2m|TRUE|False|yes|-5|1e3|0x10|nan|inf|abc||2017040105|20170401
2017-04-01|2017|201713|20170230|mm/h|m/d|cm/3h|MM/2D|c|tif|ASC|bif|trmmv7|geographic|laea|outlet|inner|Outlet
run|soil|kw|crest|crestphys|sac|lr|snow17|simu|clip_basin|make_basic|1,2|0.1,0.2,0.3|a|b""".replace(
    "\n", "|").split("|") + ["2020022800|2020030100", "||", "rain_MM_YYYYMMDD.tif", "none|pet",
                             "1.5abc", "x" * 255, "x" * 256, "a\tb"]
MARKS = ["/*", "*/", "//", "#", " ", "  ", "\t", "\r\n", "\r", "\n", "]", "[", "=", "\0", "/", "==",
         "[Basic]", "[execute]", "[Task run]", "[Foo]", "[Gauge outlet]", "\xe9",
         "[gauge new]\ncellx=1\ncelly=2\n"]


def damaged(rng: random.Random, text: str) -> str:
    """One line lost, twice there, or in another place; another key or value; or a mark that EF5
    could stumble over."""
    lines, what = text.split("\n"), rng.random()
    i, j = rng.randrange(len(lines)), rng.randrange(len(lines))
    entries = [k for k, line in enumerate(lines) if "=" in line]
    key, _, value = lines[e := rng.choice(entries)].partition("=")
    if what < 0.12:
        del lines[i]
    elif what < 0.2:
        lines.insert(j, lines[i])
    elif what < 0.28:
        lines[i], lines[j] = lines[j], lines[i]
    elif what < 0.6:
        lines[e] = f"{key}={rng.choice(VALUES)} {value.partition(' ')[2]}"
    elif what < 0.72:
        lines[e] = f"{lines[rng.choice(entries)].partition('=')[0]}={value}"
    elif what < 0.8:
        lines[e] = f"{key.swapcase()}={value}"
    else:
        at = rng.randrange(len(text))
        return text[:at] + rng.choice(MARKS) + text[at + rng.choice((0, 0, 0, 1)):]
    return "\n".join(lines)


def said(text: str) -> list[str]:
    try:
        return described(Control.read(text))
    except Rejected:
        return ["@refused"]


def test_ef5_reads_the_same(ef5_bin, ef5_reads, camp_branch, tmp_path):
    """Camp Branch, the two files of these tests, and those of EF5's own mass-balance test."""
    paths = [camp_branch, *mass_balance_cases(ef5_bin, tmp_path / "balance").values()]
    assert len(paths) == 5
    ends = {f"end {k}": SMALL + end for k, end in enumerate(("# a", "// a", "/* a", "a", "[a"))}
    for name, text in {"small": SMALL, "full": FULL, **ends}.items():
        paths.append(tmp_path / f"{name}.txt")
        paths[-1].write_text(text)
    for path, theirs in zip(paths, read_with(ef5_reads, "control", paths), strict=True):
        assert theirs[0] == "@accepted" and said(path.read_bytes().decode("latin-1")) == theirs


def test_ef5_reads_damaged_files_the_same(ef5_reads, camp_branch, tmp_path):
    """1,500 control files with one to three things wrong. EF5 refuses most of them, and takes
    from the others what wader takes. 43,000 more have been compared by hand."""
    rng = random.Random(21)
    text = camp_branch.read_text()  # with 5 of its 39 gauges, to give the rest more weight
    text = re.sub(r"(?s)\[Gauge reach_5\].*?\[Basin basin\]", "[Basin basin]", text)
    text = re.sub(r"GAUGE=reach_([5-9]|[1-3]\d)\n", "", text)
    paths: list[Path] = []
    for k in range(1500):
        changed = rng.choice((SMALL, FULL, text))
        for _ in range(rng.choice((1, 1, 2, 3))):
            changed = damaged(rng, changed)
        paths.append(tmp_path / f"{k}.txt")
        paths[-1].write_bytes(changed.encode("latin-1"))
    accepted = 0
    for path, theirs in zip(paths, read_with(ef5_reads, "control", paths), strict=True):
        assert said(path.read_bytes().decode("latin-1")) == theirs, path.read_bytes()
        accepted += theirs[0] == "@accepted"
    assert 200 < accepted < 1300


def test_a_change_of_the_tests_is_one_change():
    assert change(SMALL, KE="2") == SMALL.replace("KE=1", "KE=2")
    assert Control.read(change(SMALL, TIMESTEP="2h")).runs[0].step.seconds == 7200
