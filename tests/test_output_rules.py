"""RUN rules on what DHSVM writes, on the synthetic case: the room for the paths (RUN-001), the
files of an earlier run (RUN-003), and what [OUTPUT] asks for (RUN-004). ``test_dhsvm_input``
compares most of this with DHSVM itself."""

from __future__ import annotations

import os
from datetime import datetime

import pytest
from conftest import CELL, INPUT_TEMPLATE, START, changed, make_synthetic_case

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.forcing import Steps
from wader.models.dhsvm.mutate import MutationError, mutate_case
from wader.models.dhsvm.outputs import VARIABLES, images, when_written

ERROR, WARNING, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO
OPTIONS, OUT = "OPTIONS", "OUTPUT"
RUN = Steps(START, 3 * 3600, 57)  # the run of the synthetic case


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def check(work, rule, text=INPUT_TEMPLATE, **params):
    (work / "INPUT.synthetic").write_text(text)
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def found(res):
    return [(f.severity, f.level, f.message) for f in res.findings]


def only(res):
    assert len(res.findings) == 1, found(res)
    return found(res)[0]


def output(**entries):
    """The INPUT with entries of [OUTPUT], such as State_Date_1."""
    return changed({(OUT, k.replace("_", " ")): str(v) for k, v in entries.items()})


# ------------------------------------------------------------------ RUN-001
def test_paths_with_room(work):
    res = check(work, "RUN-001")
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == ("Output Directory has 7 of 78 characters, Initial State Directory 6 "
                           "of 85")


@pytest.mark.parametrize(("key", "room", "words"), [
    ("Output_Directory", 78, "At the end of its first time step it writes beyond that text, and"),
    ("Initial_State_Directory", 85, "It writes beyond that text when it restores the model state"),
])
def test_the_room_for_a_path(work, key, room, words):
    assert not check(work, "RUN-001", output(**{key: "x" * (room - 1) + "/"})).findings
    severity, _, message = only(check(work, "RUN-001", output(**{key: "x" * room + "/"})))
    assert severity == ERROR
    assert f"has {room + 1} characters, and DHSVM has room for {room}:" in message
    assert words in message
    if room == 78:  # from 81 on DHSVM fails before that
        message = only(check(work, "RUN-001", output(**{key: "x" * 80 + "/"})))[2]
        assert "When it sets up its output it writes beyond that text" in message


def test_the_path_counts_as_it_stands_in_the_input(work):
    """Where DHSVM is started has no part in it."""
    deep = work / ("d" * 60) / ("e" * 60)
    make_synthetic_case(deep)
    assert not dhsvm.check(deep / "INPUT.synthetic", deep, rules=["RUN-001"]).results[0].findings


# ------------------------------------------------------------------ RUN-003
def test_an_output_directory_that_has_not_been_used(work):
    res = check(work, "RUN-003")
    assert res.outcome == Outcome.PASS and res.summary == (
        "there is no output/saturation_extent.txt yet")
    (work / "output" / "saturation_extent.txt").write_text("")
    assert check(work, "RUN-003").summary.endswith("output/saturation_extent.txt is empty")
    (work / "output" / "Mass.Balance").write_text("DHSVM writes this one anew")
    assert check(work, "RUN-003").outcome == Outcome.PASS


def test_an_output_directory_with_an_earlier_run(work):
    path = work / "output" / "saturation_extent.txt"
    lines = "10.01.1970-00:00:00  0.0000 \n10.02.1970-03:00:00  1.2500 \n"
    path.write_text(lines)
    severity, level, message = only(check(work, "RUN-003"))
    assert (severity, level) == (WARNING, "L1") and message == (
        f"{path} has 2 lines of an earlier run, from 10/01/1970-00 to 10/02/1970-03. DHSVM writes "
        "its other files anew, but adds to this one, so it will hold both runs")
    path.write_text(3 * lines + "10.01.1970-00:00:00  0.0000 \n")  # the last run stopped
    res = check(work, "RUN-003")
    assert res.findings[0].values == {"lines": 7, "runs": 4} and only(res)[2] == (
        f"{path} has 7 lines of 4 earlier runs, from 10/01/1970-00 to 10/02/1970-03. DHSVM writes "
        "its other files anew, but adds to this one, so it will hold 5 runs")
    # another directory, or another beginning of the names of the files
    assert not check(work, "RUN-003", output(Output_Directory="output/b.")).findings


def test_a_saturation_extent_that_cannot_be_written(work, monkeypatch):
    path = work / "output" / "saturation_extent.txt"
    path.mkdir()
    severity, level, message = only(check(work, "RUN-003"))
    assert (severity, level) == (ERROR, "L0") and "with exit status 0" in message
    path.rmdir()
    path.write_text("")
    # (a test running as root can write anywhere, so the answer is put in os.access's mouth)
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    assert only(check(work, "RUN-003"))[1] == "L0"


def test_without_an_output_directory(work):
    res = check(work, "RUN-003", changed({(OUT, "Output Directory"): None}))
    assert res.outcome == Outcome.SKIP and "see DHSVM-RUN-002" in res.summary


# ------------------------------------------------------------------ RUN-004: states and maps
def test_what_the_input_asks_for(work):
    res = check(work, "RUN-004")
    assert res.outcome == Outcome.PASS and res.summary == (
        "the INPUT asks for no states, maps, images or pixels")
    text = output(Number_of_Model_States=2, State_Date_1="10/02/1970-00",
                  State_Date_2="10/08/1970-03", Number_of_Map_Variables=1, Map_Variable_1=404,
                  Number_of_Maps_1=1, Map_Date_1_1="10/02/1970-03")
    res = check(work, "RUN-004", text)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == (
        "the INPUT asks for 2 states, 1 map variable. DHSVM writes a state at the end of the step "
        "that begins at its date, one step late, except for the date after the last step")
    assert res.metrics == {"pixels": 0, "states": 2, "map_variables": 1, "image_variables": 0,
                           "graphics": 0}


@pytest.mark.parametrize(("date", "why"), [
    (datetime(1970, 10, 1), ""),
    (datetime(1970, 10, 8), ""),  # the last step
    (datetime(1970, 10, 8, 3), ""),  # one step after it
    (datetime(1970, 10, 8, 6), "after the end of the run"),
    (datetime(1970, 9, 30, 21), "before Model Start"),
    (datetime(1970, 10, 2, 1), "not at the start of a time step of 3 hours"),
    (datetime(1970, 10, 2, 0, 30), "not at the start of a time step of 3 hours"),
])
def test_the_dates_at_which_dhsvm_writes(date, why):
    assert when_written(RUN, date) == why


def test_states_that_are_never_written(work):
    dates = ("09/30/1970-00", "10/02/1970-01", "10/08/1970-06", "10/02/1970-02", "10/02/1970-03")
    res = check(work, "RUN-004", output(Number_of_Model_States=5, **{
        f"State_Date_{i}": d for i, d in enumerate(dates, 1)}))
    before, off, after = found(res)
    assert {f[:2] for f in (before, off, after)} == {(ERROR, "L1")}
    assert before[2] == ("[OUTPUT] State Date 1 = 09/30/1970-00 is before Model Start: DHSVM never "
                         "writes this state, and does not say so")
    assert off[2] == ("[OUTPUT] State Date 2 = 10/02/1970-01 and 1 more are not at the start of a "
                      "time step of 3 hours: DHSVM never writes these states, and does not say so")
    assert after[2].endswith("The last date for which it writes is 10/08/1970-03, one step after "
                             "Model End")


def test_a_state_after_every_step(work):
    severity, level, message = only(check(work, "RUN-004", output(Number_of_Model_States=-1)))
    assert (severity, level) == (WARNING, "L1")
    assert message.endswith("DHSVM writes its state after every time step, 58 times in this run")


def a_map(number, *dates, layer=None):
    entries = {"Number_of_Map_Variables": 1, "Map_Variable_1": number,
               "Number_of_Maps_1": len(dates)}
    entries |= {f"Map_Date_{j}_1": d for j, d in enumerate(dates, 1)}
    return output(**entries, **({} if layer is None else {"Map_Layer_1": layer}))


def test_which_variables_dhsvm_can_write(work):
    """All of its numbers go in, and 36 of them leave an empty file."""
    silent = []
    for number, v in VARIABLES.items():
        res = check(work, "RUN-004", changed({(OPTIONS, "Infiltration"): "DYNAMIC"}, a_map(
            number, "10/02/1970-00", layer=1)))
        if res.findings:
            severity, level, message = only(res)
            assert (severity, level) == (ERROR, "L1") and "leaves it empty" in message
            assert f"= {number} ({v.meaning}): DHSVM knows" in message
            silent.append(number)
    assert len(VARIABLES) == 74 and len(silent) == 36
    assert "It creates Map.Soil.Runoff.bin and" in only(check(
        work, "RUN-004", a_map(512, "10/02/1970-00")))[2]
    assert "It creates Map.2.Soil.Temp.bin and" in only(check(
        work, "RUN-004", a_map(511, "10/02/1970-00", layer=2)))[2]


@pytest.mark.parametrize(("number", "layers"), [
    (501, 3), (102, 3), (202, 2)])  # 3 soil layers; 2 canopy layers and the soil below them
def test_layers(work, number, layers):
    for layer in (1, layers):
        assert not check(work, "RUN-004", a_map(number, "10/02/1970-00", layer=layer)).findings
    for layer in (0, layers + 1):
        severity, level, message = only(check(
            work, "RUN-004", a_map(number, "10/02/1970-00", layer=layer)))
        assert (severity, level) == (ERROR, "L0")
        assert f"has the layers 1 to {layers} here; DHSVM stops ('Wrong layer" in message


@pytest.mark.parametrize(("entries", "words"), [
    ({"Number_of_Map_Variables": "one"}, "Number of Map Variables = 'one' is not an integer"),
    ({"Number_of_Output_Pixels": -1}, "Number of Output Pixels is -1; DHSVM stops"),
    ({"Number_of_Model_States": 1}, "State Date 1 is missing or empty; DHSVM stops"),
    ({"Map_Variable_1": 600}, "= 600 is none of DHSVM's variables; DHSVM stops ('Not a valid ID"),
    ({"Map_Variable_1": 501}, "Map Layer 1 is missing or empty"),
    ({"Number_of_Maps_1": 0}, "= 0; DHSVM stops ('Invalid number of single maps"),
    ({"Map_Date_1_1": "1970-10-02"}, "= '1970-10-02' is not a date (MM/DD/YYYY-HH)"),
])
def test_requests_on_which_dhsvm_stops(work, entries, words):
    start = {"Number_of_Map_Variables": 1, "Map_Variable_1": 404, "Number_of_Maps_1": 1,
             "Map_Date_1_1": "10/02/1970-00"}
    severity, level, message = only(check(work, "RUN-004", output(**start | entries)))
    assert (severity, level) == (ERROR, "L0") and words in message


def test_infiltration_needs_its_option(work):
    text = a_map(514, "10/02/1970-00")
    assert only(check(work, "RUN-004", text))[1] == "L0"
    # DHSVM stops when the map is due, and here it never is
    assert "never writes this map" in only(check(work, "RUN-004", a_map(514, "10/02/1970-01")))[2]
    dynamic = changed({(OPTIONS, "Infiltration"): "DYNAMIC"}, text)
    assert not check(work, "RUN-004", dynamic).findings


def test_two_maps_in_one_file(work):
    two = {"Number_of_Map_Variables": 2, "Number_of_Maps_1": 1, "Number_of_Maps_2": 1,
           "Map_Date_1_1": "10/02/1970-00", "Map_Date_1_2": "10/03/1970-00"}
    severity, _, message = only(check(work, "RUN-004", output(
        **two, Map_Variable_1=404, Map_Variable_2=404)))
    assert severity == WARNING and "DHSVM writes both into Map.Snow.Swq.bin" in message
    # two layers of a variable have two files
    assert not check(work, "RUN-004", output(**two, Map_Variable_1=501, Map_Layer_1=1,
                                             Map_Variable_2=501, Map_Layer_2=2)).findings


# ------------------------------------------------------------------ RUN-004: images
def an_image(hours, first="10/01/1970-00", last="10/02/1970-00", number=404, **entries):
    return output(**{"Number_of_Image_Variables": 1, "Image_Variable_1": number,
                     "Image_Start_1": first, "Image_End_1": last, "Image_Interval_1": hours,
                     "Image_Upper_Limit_1": 1, "Image_Lower_Limit_1": 0} | entries)


@pytest.mark.parametrize(("step", "hours", "days", "asked", "written"), [
    (3, 3, 7, 57, 57),  # an eighth of a day is a binary fraction, and adds up exactly
    (3, 6, 7, 29, 29),
    (3, 24, 7, 8, 8),
    (3, 9, 4, 11, 9),  # 2 a day, but 9 hours apart
    (3, 48, 6, 4, 1),  # 0 a day, and one more
    (1, 1, 7, 169, 5),  # the clock multiplies and the images add, and the last digit differs
    (1, 2, 7, 85, 5),
    (1, 4, 7, 43, 5),
    (1, 8, 7, 22, 5),
])
def test_how_many_images_dhsvm_writes(step, hours, days, asked, written):
    """The numbers are those of DHSVM (test_dhsvm_input.py)."""
    steps = Steps(START, step * 3600, 7 * 24 // step + 1)
    last = datetime(1970, 10, 1 + days)
    assert images(steps, START, last, hours * 3600) == (asked, written)


def test_images_that_dhsvm_does_not_write(work):
    assert not check(work, "RUN-004", an_image(3)).findings
    severity, level, message = only(check(work, "RUN-004", an_image(9, last="10/05/1970-00")))
    assert (severity, level) == (ERROR, "L1") and message == (
        "[OUTPUT] DHSVM writes 9 of the 11 images of Image Variable 1, every 9 hours from "
        "10/01/1970-00, and does not say so. It takes the number of images in a day, a whole "
        "number, times the days, and one more: 2 a day here")
    hourly = changed({("TIME", "Time Step"): "1"}, an_image(1))
    message = only(check(work, "RUN-004", hourly))[2]
    assert "writes 5 of the 25 images" in message and "soon differ in the last digit" in message
    message = only(check(work, "RUN-004", an_image(3, "10/01/1970-01")))[2]
    assert "every 3 hours from 10/01/1970-01, fall on no time at which a step" in message


@pytest.mark.parametrize(("text", "level", "words"), [
    (an_image(1), "L0", "= 1 hour is not a whole number of time steps; DHSVM stops ('Invalid"),
    (an_image(-3), "L0", "= -3 hours is not a whole number of time steps"),
    (an_image(3, last="09/30/1970-00"), "L0", "lies before Image Start; DHSVM stops"),
    (an_image(3, Image_Upper_Limit_1="high"), "L0", "Image Upper Limit 1 = 'high' is not a num"),
    (an_image(3, Image_Upper_Limit_1=0), "L1", "and DHSVM divides by the difference"),
    (an_image(3, number=102, Image_Layer_1=1), "L1", "a memory of one byte for each cell"),
    (an_image(3, number=701), "L1", "It creates Image.MetMap.accum_precip.bin and leaves it"),
])
def test_images_that_do_not_work(work, text, level, words):
    severity, got, message = only(check(work, "RUN-004", text))
    assert (severity, got) == (ERROR, level) and words in message


# ------------------------------------------------------------------ RUN-004: pixels and the rest
def pixels(*places):
    entries = {"Number_of_Output_Pixels": len(places)}
    for i, (north, east, name) in enumerate(places, 1):
        entries |= {f"North_Coordinate_{i}": north, f"East_Coordinate_{i}": east,
                    f"Name_{i}": name}
    return output(**entries)


NORTH, EAST = 5000480 - 8.5 * CELL, 500000 + 6.5 * CELL  # the middle of cell (8, 6)


def test_pixels(work):
    # DHSVM rounds to the nearest middle of a cell
    assert not check(work, "RUN-004", pixels((NORTH + 14, EAST - 14, "a"),
                                             (NORTH - 60, EAST, "b"))).findings
    severity, level, message = only(check(work, "RUN-004", pixels(
        (NORTH, EAST, "a"), (5000480, 500000, "corner"), (0, 0, "far"))))
    assert (severity, level) == (WARNING, "L1") and message == (
        "[OUTPUT] pixels 2 (corner), 3 (far) lie outside the basin. DHSVM ignores such a pixel, "
        "and says so only in a line among its messages")
    message = only(check(work, "RUN-004", pixels((EAST, NORTH, "a"))))[2]
    assert message.startswith("[OUTPUT] pixel 1 (a) lies outside the basin.")
    assert message.endswith("The north and east coordinates look swapped")
    severity, _, message = only(check(work, "RUN-004", pixels((NORTH, EAST, "a"),
                                                              (NORTH - 60, EAST, "a"))))
    assert severity == ERROR and "pixels 1 and 2 have the same name, 'a'" in message
    severity, level, message = only(check(work, "RUN-004", pixels((NORTH, EAST, "a/b"))))
    assert (severity, level) == (ERROR, "L0") and "there is no such directory" in message
    (work / "output" / "Pixel.a").mkdir()
    assert not check(work, "RUN-004", pixels((NORTH, EAST, "a/b"))).findings
    assert "Name 1 is missing or empty" in only(check(work, "RUN-004", changed(
        {(OUT, "Name 1"): None}, pixels((NORTH, EAST, "a")))))[2]


def test_graphics_need_a_screen(work):
    severity, level, message = only(check(work, "RUN-004", output(
        Number_of_Graphics=1, Graphics_ID_1=1)))
    assert (severity, level) == (ERROR, "L1") and "Built without X11, as wader builds it" in message


def test_a_point_has_no_maps(work):
    point = {(OPTIONS, "Extent"): "POINT", ("AREA", "Point North"): str(NORTH),
             ("AREA", "Point East"): str(EAST)}
    assert not check(work, "RUN-004", changed(point)).findings
    severity, level, message = only(check(work, "RUN-004", changed(
        point, output(Number_of_Model_States=1))))  # DHSVM does not look for its date either
    assert (severity, level) == (WARNING, "L1") and "no states, maps, images or pixels" in message


def test_without_a_period_the_dates_are_left_alone(work):
    text = changed({("TIME", "Model Start"): "tomorrow"}, output(
        Number_of_Model_States=1, State_Date_1="10/02/1970-01"))
    assert check(work, "RUN-004", text).outcome == Outcome.PASS
    assert check(work, "CFG-002", text).outcome == Outcome.FAIL


# ------------------------------------------------------------------ the mutations
@pytest.mark.parametrize(("name", "rule", "params", "severity", "words"), [
    ("long-output-path", "RUN-001", {}, ERROR, "has 100 characters, and DHSVM has room for 78"),
    ("long-output-path", "RUN-001", {"characters": 79}, ERROR, "has 79 characters"),
    ("used-output-directory", "RUN-003", {}, WARNING,
     "has 2 lines of an earlier run, from 10/01/1970-00 to 10/01/1970-03"),
    ("state-off-the-steps", "RUN-004", {}, ERROR,
     "State Date 1 = 10/01/1970-04 is not at the start of a time step of 3 hours"),
    ("map-that-stays-empty", "RUN-004", {}, ERROR, "Map Variable 1 = 512 (water on the ground)"),
])
def test_mutations_are_caught(work, short_tmp, name, rule, params, severity, words):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    path, m = mutate_case(case, name, short_tmp / "mut", params)
    report = dhsvm.check(path, work)
    [res] = [r for r in report.results if r.rule.id == f"DHSVM-{rule}"]
    assert found(res)[0][0] == severity and words in only(res)[2]
    assert m.info.targets == (f"DHSVM-{rule}",) and m.changes
    # nothing else changes: the new directory is there, and the states are where they were
    assert {r.rule.id for r in report.results if r.outcome != Outcome.PASS} == {f"DHSVM-{rule}"}


def test_a_state_mutation_needs_a_date_between_two_steps(work, tmp_path):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    with pytest.raises(MutationError, match="a step begins 180 minutes later"):
        mutate_case(case, "state-off-the-steps", tmp_path / "mut", {"minutes": 180})
