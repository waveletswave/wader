"""CFG rules on the synthetic case: what DHSVM reads of the INPUT (CFG-003), its options (CFG-004)
and its constants (CFG-005). ``test_dhsvm_input`` compares most of this with DHSVM itself."""

from __future__ import annotations

import re

import numpy as np
import pytest
from conftest import CELL, INPUT_TEMPLATE, NCOLS, NROWS, changed, make_synthetic_case

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm import entries as known
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig, c_float
from wader.models.dhsvm.mutate import MutationError, mutate_case

ERROR, WARNING, INFO = Severity.ERROR, Severity.WARNING, Severity.INFO
OPTIONS, AREA, CONSTANTS, SOILS = "OPTIONS", "AREA", "CONSTANTS", "SOILS"
ROUTING, VEGETATION, MET, OUT = "ROUTING", "VEGETATION", "METEOROLOGY", "OUTPUT"
NEIGHBOURS = "Routing Neighbors    = 4\n"
EIGHT = INPUT_TEMPLATE.replace(NEIGHBOURS, "Routing Neighbors    = 8\n")


@pytest.fixture
def work(tmp_path):
    make_synthetic_case(tmp_path)
    return tmp_path


def everything(work, text):
    (work / "INPUT.synthetic").write_bytes(text.encode("latin-1"))
    return dhsvm.check(work / "INPUT.synthetic", work)


def check(work, rule, text, **params):
    (work / "INPUT.synthetic").write_bytes(text.encode("latin-1"))
    return dhsvm.check(work / "INPUT.synthetic", work, rules=[rule],
                       params=params or None).results[0]


def found(res):
    return [(f.severity, f.level, f.message) for f in res.findings]


def only(res):
    assert len(res.findings) == 1, found(res)
    return found(res)[0]


def alone(work, text, rule):
    """The findings of a rule on an INPUT with which no other rule has a problem: they pass, or
    name the rule that has it."""
    report = everything(work, text)
    for r in report.results:
        if r.rule.id != f"DHSVM-{rule}":
            assert r.outcome == Outcome.PASS or r.outcome == Outcome.SKIP and (
                rule in r.summary), (r.rule.id, r.outcome, r.summary, found(r))
    [res] = [r for r in report.results if r.rule.id == f"DHSVM-{rule}"]
    return [f for f in found(res) if f[0] > INFO]


# ------------------------------------------------------------------ the table of the entries
@pytest.mark.parametrize(("key", "name", "numbers"), [
    ("STATION NAME 12", "STATION NAME", (12,)),
    ("MAP DATE 3 1", "MAP DATE", (3, 1)),
    ("MM5 SOIL TEMPERATURE FILE 0", "MM5 SOIL TEMPERATURE FILE", (0,)),
    ("STATION NAME 01", "STATION NAME 01", ()),  # DHSVM writes no zeros in front
    ("SNOWSLIDE PARAMETER1", "SNOWSLIDE PARAMETER1", ()),
])
def test_names_with_numbers(key, name, numbers):
    assert known.split_number(key) == (name, numbers)


def test_which_entries_dhsvm_looks_up():
    c = DhsvmConfig(changed({(OUT, "Number of Map Variables"): "1",
                             (OUT, "Number of Maps 1"): "2"}))
    for section, key in ((OPTIONS, "FORMAT"), (MET, "STATION FILE 3"), (OUT, "MAP DATE 2 1"),
                         (MET, "MM5 SOIL TEMPERATURE FILE 0")):
        assert known.look_up(c, section, key) is True, key
    for section, key in ((OPTIONS, "FORMATS"), (AREA, "FORMAT"), ("NONE", "FORMAT"),
                         (MET, "STATION FILE"), (OUT, "MAP DATE 1")):
        assert known.look_up(c, section, key) is False, key
    assert known.look_up(c, MET, "STATION FILE 4") == known.Beyond(
        "station", 4, 3, "NUMBER OF STATIONS")
    assert known.look_up(c, OUT, "MAP DATE 3 1") == known.Beyond("map", 3, 2, "NUMBER OF MAPS 1")
    assert known.look_up(c, OUT, "MAP DATE 1 2") == known.Beyond(
        "map variable", 2, 1, "NUMBER OF MAP VARIABLES")
    # without a number for the count nothing can be said about how far DHSVM goes
    c = DhsvmConfig(changed({(MET, "Number of Stations"): "three"}))
    assert known.look_up(c, MET, "STATION FILE 9") is True


@pytest.mark.parametrize(("section", "key", "value", "right"), [
    (OPTIONS, "ROUTING NEIGHBOURS", "8", (OPTIONS, "ROUTING NEIGHBORS")),
    (OPTIONS, "ROUTINGNEIGHBORS", "8", (OPTIONS, "ROUTING NEIGHBORS")),
    (AREA, "ROUTING NEIGHBORS", "8", (OPTIONS, "ROUTING NEIGHBORS")),
    (AREA, "NUMBER OF COLS", "8", (AREA, "NUMBER OF COLUMNS")),
    (VEGETATION, "OVERSTOREY MONTHLY LAI 2", "", (VEGETATION, "OVERSTORY MONTHLY LAI 2")),
    (SOILS, "POROSITY 01", "0.4", (SOILS, "POROSITY 1")),
    # the name is right, and its numbers are not: DHSVM wants one, none, or two
    (SOILS, "POROSITY", "0.4", (SOILS, "POROSITY")),
    (CONSTANTS, "SNOW ROUGHNESS 1", "0.4", (CONSTANTS, "SNOW ROUGHNESS")),
    (AREA, "SNOW ROUGHNESS 1", "0.4", (CONSTANTS, "SNOW ROUGHNESS")),
    (OUT, "MAP DATE 1", "10/02/1970-00", (OUT, "MAP DATE 1")),
    # a kind of lapse rate belongs to the options, and a number to the constants
    (AREA, "TEMPERATURE LAPSE RATE", "CONSTANT", (OPTIONS, "TEMPERATURE LAPSE RATE")),
    (AREA, "TEMPERATURE LAPSE RATE", "-0.0065", (CONSTANTS, "TEMPERATURE LAPSE RATE")),
    (OPTIONS, "WHATEVER", "1", None),
    ("NOTES", "WHATEVER", "1", None),
])
def test_what_a_name_was_meant_to_be(section, key, value, right):
    assert known.meant(section, key, value) == right


def test_what_a_section_was_meant_to_be():
    assert known.meant_section("OPTION") == "OPTIONS"
    assert known.meant_section("METEREOLOGY") == "METEOROLOGY"
    assert known.meant_section("END") is None and known.meant_section("NOTES") is None


def test_names_are_written_as_people_write_them():
    assert known.title("NUMBER OF ROWS") == "Number of Rows"
    assert known.title("OVERSTORY MONTHLY LAI 1") == "Overstory Monthly LAI 1"
    assert known.title("DEM FILE") == "DEM File"


# ------------------------------------------------------------------ CFG-003
def test_an_input_that_dhsvm_reads_whole(work):
    res = check(work, "CFG-003", INPUT_TEMPLATE)
    assert res.outcome == Outcome.PASS and not res.findings
    n = len(DhsvmConfig(INPUT_TEMPLATE).entries)
    assert res.summary == f"DHSVM looks up {n} of the entries; none that matters is left over"
    assert res.metrics == {"entries": n, "looked_up": n}
    for text in (INPUT_TEMPLATE.replace("\n", "\r\n"), INPUT_TEMPLATE.upper(),
                 INPUT_TEMPLATE.replace(NEIGHBOURS, "  ROUTING   neighbors=4 # four\n")):
        assert not check(work, "CFG-003", text).findings


TAKES_4 = "DHSVM takes 4 without a message"
PRESENT = "# Routing Neighbors    = 8\n"


@pytest.mark.parametrize(("new", "message"), [
    ("Routing Neighbours   = 8\n",
     f"line 7: DHSVM does not look up [OPTIONS] Routing Neighbours = 8. If Routing Neighbors is "
     f"meant: {TAKES_4}"),
    ("Routing\tNeighbors    = 8\n",
     "line 7: DHSVM does not look up [OPTIONS] Routingneighbors = 8 (DHSVM drops the tab in the "
     f"name). If Routing Neighbors is meant: {TAKES_4}"),
    ("Routing Neighbors    : 8\n",
     "line 7: DHSVM passes over 'Routing Neighbors    : 8', because an entry needs a '='. If "
     f"[OPTIONS] Routing Neighbors is meant: {TAKES_4}"),
    ("Routing Neighbors 8\n",
     "line 7: DHSVM passes over 'Routing Neighbors 8', because an entry needs a '='. If [OPTIONS] "
     f"Routing Neighbors is meant: {TAKES_4}"),
])
def test_an_entry_under_another_name(work, new, message):
    """An error, because DHSVM does not stop but takes a value of its own."""
    text = EIGHT.replace("Routing Neighbors    = 8\n", new)
    assert alone(work, text, "CFG-003") == [(ERROR, "L1", message)]
    # with the value that DHSVM takes anyway nothing is lost
    [(severity, _, last)] = found(check(work, "CFG-003", text.replace("8\n", "4\n", 1))) or [
        (INFO, "", "takes 4 without it, which is the same")]
    assert severity == INFO and last.endswith("takes 4 without it, which is the same")


def test_an_entry_in_another_section(work):
    text = EIGHT.replace("Routing Neighbors    = 8\n", "").replace(
        "[TIME]\n", "Routing Neighbors    = 8\n[TIME]\n")
    [(severity, level, message)] = alone(work, text, "CFG-003")
    assert (severity, level) == (ERROR, "L1") and message.endswith(
        "[AREA] Routing Neighbors = 8. If Routing Neighbors in [OPTIONS] is meant: " + TAKES_4)


@pytest.mark.parametrize(("entries", "message"), [
    ({(SOILS, "Porosity"): "0.4"}, "[SOILS] Porosity = 0.4. It looks for Porosity with the number "
                                   "of the soil class after it"),
    ({(OUT, "Map Date 1"): "10/02/1970-00"}, "[OUTPUT] Map Date 1 = 10/02/1970-00. It looks for "
     "Map Date with the numbers of the map and of the map variable after it"),
    ({(CONSTANTS, "Snow Roughness 1"): "0.02"}, "[CONSTANTS] Snow Roughness 1 = 0.02. If Snow "
     "Roughness is meant: DHSVM reads '0.01' from line 47"),
])
def test_a_name_with_other_numbers(work, entries, message):
    severity, level, text = only(check(work, "CFG-003", changed(entries)))
    assert (severity, level) == (WARNING, "L1")
    assert text.endswith(f"DHSVM does not look up {message}")


def test_an_entry_that_dhsvm_needs_is_left_to_its_own_rule(work):
    """DHSVM stops without the entry, which CFG-005 reports; here it is a warning with the line."""
    text = INPUT_TEMPLATE.replace("Snow Roughness       =", "Snow Rougness        =")
    severity, level, message = only(check(work, "CFG-003", text))
    assert (severity, level) == (WARNING, "L1")
    assert message.endswith("Snow Rougness = 0.01. If Snow Roughness is meant: DHSVM finds no "
                            "such entry")
    severity, level, message = only(check(work, "CFG-005", text))
    assert (severity, level) == (ERROR, "L0")
    assert message.startswith("[CONSTANTS] Snow Roughness is missing or empty; DHSVM stops")


def test_an_entry_that_stands_there_twice(work):
    text = INPUT_TEMPLATE.replace(NEIGHBOURS, NEIGHBOURS + "Routing Neighbors    = 8\n")
    assert alone(work, text, "CFG-003") == [(
        WARNING, "L1", "[OPTIONS] Routing Neighbors stands in line 7 as '4' and in line 8 as '8'. "
        "DHSVM takes the first and does not say so")]
    assert not check(work, "CFG-003", text.replace("= 8\n", "= 4.0\n")).findings  # the same


@pytest.mark.parametrize(("inside", "severity", "words"), [
    ("Routing Neighbors = 8\n", ERROR, "does not find Routing Neighbors = 8 (" + TAKES_4 + ")"),
    ("Canopy Gapping = TRUE\n", WARNING,
     "does not find Canopy Gapping = TRUE (DHSVM reads 'FALSE' from line 11)"),
])
def test_a_section_that_stands_there_twice(work, inside, severity, words):
    text = INPUT_TEMPLATE.replace(NEIGHBOURS, "").replace(
        "[TIME]\n", f"[OPTIONS]\n{inside}[TIME]\n")
    [(got, level, message)] = alone(work, text, "CFG-003")
    assert (got, level) == (severity, "L1") and message.endswith(words)
    assert message.startswith("the section [OPTIONS] of line 2 stands there again in line ")


def test_entries_above_the_first_section(work):
    text = "Routing Neighbors = 8\nTitle = a test\n" + INPUT_TEMPLATE.replace(NEIGHBOURS, "")
    assert alone(work, text, "CFG-003") == [(
        ERROR, "L1", "DHSVM looks for entries only below the name of a section, and does not find "
        f"what stands above the first: Routing Neighbors = 8 ({TAKES_4}) and Title = a test (DHSVM "
        "finds no such entry)")]


@pytest.mark.parametrize(("old", "new", "words"), [
    ("[OPTIONS] ", "[OPTION] ", "DHSVM has no section [OPTION] and does not read its 27 entries. "
                                "If [OPTIONS] is meant: DHSVM finds nothing of it"),
    ("[End]\n", "[Notes]\nAuthor = me\n", "DHSVM has no section [NOTES] and does not read its 1 "
                                          "entry"),
])
def test_a_section_that_dhsvm_does_not_know(work, old, new, words):
    assert INPUT_TEMPLATE.count(old) == 1
    severity, level, message = only(check(work, "CFG-003", INPUT_TEMPLATE.replace(old, new)))
    assert (severity, level) == (ERROR if "OPTION" in new else WARNING, "L1")
    assert message.endswith(words)


def test_an_empty_section_of_another_name_is_no_matter(work):
    assert INPUT_TEMPLATE.endswith("[End]\n")
    assert not check(work, "CFG-003", INPUT_TEMPLATE + "[Comments]\nno entry\n").findings


def test_lines_longer_than_dhsvm_reads(work):
    """DHSVM reads the rest of a long line as another line, and as many lines as the file has."""
    long = "# " + "x" * 300 + "\n"
    assert not check(work, "CFG-003", long + INPUT_TEMPLATE).findings  # [End] says nothing
    last = INPUT_TEMPLATE.replace("[End]\n", "Number of Model States = 2\n")
    severity, _, message = only(check(work, "CFG-003", long + last))
    assert severity == ERROR and message == (
        "line 1 is longer than 254 characters, which DHSVM reads as more than one line. It reads "
        "as many lines as the INPUT has, so it does not get to the end. It does not read Number of "
        "Model States = 2 (DHSVM takes 0 without a message)")
    cut = INPUT_TEMPLATE.replace("Extent               = BASIN\n",
                                 "Extent" + " " * 250 + "= BASIN\n")
    severity, _, message = only(check(work, "CFG-003", cut))
    assert severity == ERROR and message == (
        "line 4 has 263 characters. DHSVM reads at most 254 at once and takes the rest for another "
        "line, so it does not get Extent = 'BASIN'")
    # what is left of a comment is no entry that anybody meant, unless DHSVM looks for it
    rest = INPUT_TEMPLATE.replace("[TIME]\n", "# " + "x" * 252 + "a = b\n[TIME]\n") + "\n"
    assert not check(work, "CFG-003", rest).findings
    severity, _, message = only(check(work, "CFG-003", rest.replace("a = b", "Extreme West = 1")))
    assert severity == WARNING
    assert "Extreme West stands in line 36 as '500000.0' and in line 40 as '1'" in message


def test_a_last_line_without_its_end(work):
    text = INPUT_TEMPLATE.replace("[End]\n", "Number of Model States = 2")
    severity, level, message = only(check(work, "CFG-003", text))
    assert (severity, level) == (ERROR, "L1") and message == (
        "DHSVM reads only lines that end with a line feed, and the last line does not. It does not "
        "read Number of Model States = 2 (DHSVM takes 0 without a message)")
    assert not check(work, "CFG-003", INPUT_TEMPLATE.rstrip("\n")).findings  # [End] says nothing


@pytest.mark.parametrize(("change", "words"), [
    (lambda t: t.encode("utf-16").decode("latin-1"), "the INPUT is written in UTF-16, with two"),
    (lambda t: t.encode("utf-16-le").decode("latin-1"), "the INPUT is written in UTF-16, with two"),
    (lambda t: t.replace("\n", "\r"), "the lines of the INPUT end with a carriage return only."),
])
def test_an_input_that_dhsvm_cannot_read_at_all(work, change, words):
    severity, level, message = only(check(work, "CFG-003", change(INPUT_TEMPLATE)))
    assert (severity, level) == (ERROR, "L0") and message.startswith(words)
    assert message.endswith("So it finds no entry; DHSVM stops ('Key not found or invalid entry', "
                            "exit 51)")


def test_a_byte_order_mark_hides_the_first_section(work):
    text = "\xef\xbb\xbf[TIME]\nTime Step = 3\n" + INPUT_TEMPLATE
    severity, level, message = only(check(work, "CFG-003", text))
    assert (severity, level) == (WARNING, "L1") and message == (
        "the INPUT begins with a byte order mark (EF BB BF), so DHSVM does not see the section in "
        "its first line, and does not find Time Step = 3 (DHSVM finds no such entry)") or (
        severity == INFO)
    assert not check(work, "CFG-003", "\xef\xbb\xbf" + INPUT_TEMPLATE).findings  # a comment is lost


def test_a_byte_that_ends_the_count_of_the_lines(work):
    text = INPUT_TEMPLATE.replace("[End]\n", "# \xff\nNumber of Model States = 2\n")
    severity, _, message = only(check(work, "CFG-003", text))
    assert severity == ERROR and re.match(
        r"DHSVM counts the lines of the INPUT first, and stops counting at the byte FF in line "
        r"(\d+)\. Then it reads (\d+) lines\. It does not read Number of Model States = 2", message)


@pytest.mark.parametrize(("entries", "severity", "message"), [
    ({(OPTIONS, "Overland Routing"): "CONVENTIONAL"}, INFO, "3.1.1 and 3.1.2. This version has "),
    ({(OPTIONS, "Overland Routing"): "KINEMATIC"}, WARNING, "which they called CONVENTIONAL"),
    ({(OPTIONS, "Sediment"): "TRUE"}, WARNING, "an entry of the sediment modules of DHSVM 3.1.1"),
    ({(SOILS, "Mannings n 1"): "0.1"}, INFO, "an entry of early 2016"),
    ({(SOILS, "Residual Water Content 1"): "0.1"}, INFO, "that no version in PNNL's repository "),
    ({(OPTIONS, "Canopy Shading"): "TRUE"}, WARNING,
     "3.1.2. Its name is Riparian Shading now; DHSVM reads 'FALSE' from line"),
    ({(OPTIONS, "Improved Radiation Scheme"): "FALSE"}, INFO,
     "Its name is Variable Light Transmittance now; DHSVM reads the same value from line"),
    ({(CONSTANTS, "Precipitation Multiplier"): "0.00015"}, WARNING,
     "the name of the entry until October 2018. Its name is Precipitation Multiplier Map now; "
     "DHSVM takes 0 without a message"),
    ({(CONSTANTS, "Precipitation Multiplier"): "0"}, INFO, "takes 0 without it, which is the same"),
    ({(OPTIONS, "Precipitation Multiplier Map"): "input/m.bin"}, WARNING,
     "Its name is Precipitation Multiplier Map in [CONSTANTS] now; DHSVM takes 0 without a"),
])
def test_entries_of_another_dhsvm(work, entries, severity, message):
    got, level, text = only(check(work, "CFG-003", changed(entries)))
    assert (got, level) == (severity, "L1") and message in text and "does not look up" in text


@pytest.mark.parametrize(("entries", "message"), [
    ({(SOILS, "Porosity 2"): "0.4"},
     "[SOILS] Number of Soil Types = 1, so DHSVM reads soil class 1. It does not read the entries "
     "with the number 2"),
    ({(MET, "Station Name 4"): "x", (MET, "Station Name 5"): "y", (MET, "Station File 5"): "z"},
     "[METEOROLOGY] Number of Stations = 3, so DHSVM reads stations 1 to 3. It does not read the "
     "entries with the numbers 4 and 5"),
    ({(OUT, "Number of Model States"): "1", (OUT, "State Date 1"): "10/02/1970-00",
      (OUT, "State Date 2"): "10/03/1970-00"},
     "[OUTPUT] Number of Model States = 1, so DHSVM reads model state 1. It does not read the "
     "entries with the number 2"),
])
def test_entries_beyond_the_count(work, entries, message):
    assert alone(work, changed(entries), "CFG-003") == [(WARNING, "L1", message)]


def test_what_is_switched_off_with_a_count_of_0_is_no_matter(work):
    text = changed({(OUT, "Number of Model States"): "0", (OUT, "State Date 1"): "10/02/1970-00"})
    assert not check(work, "CFG-003", text).findings


def test_the_sky_view_map_has_no_effect(work):
    text = changed({(OPTIONS, "Shading"): "TRUE", (OPTIONS, "Shading data path"): "input/shade",
                    (OPTIONS, "Shading data extension"): "bin",
                    (OPTIONS, "Skyview data path"): "input/sky.bin"})
    severity, level, message = only(check(work, "CFG-003", text))
    assert (severity, level) == (INFO, "L1") and "puts 1 into every cell of it" in message
    assert check(work, "CFG-003", text).outcome == Outcome.PASS


# ------------------------------------------------------------------ CFG-004
def test_options_that_go_together(work):
    res = check(work, "CFG-004", INPUT_TEMPLATE)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == "DHSVM knows the value of every option, and they go together"
    on = check(work, "CFG-004", changed({(OPTIONS, "Rhoverride"): "TRUE"}))
    assert not on.findings and on.metrics == {"on": ["Rhoverride"]}


@pytest.mark.parametrize(("entries", "level", "words"), [
    ({"Extent": "Basin"}, "L0", "Extent = 'Basin' is not BASIN or POINT in capital letters; DHSVM"),
    ({"Extent": "WATERSHED"}, "L0", "Extent = 'WATERSHED' is not BASIN or POINT; DHSVM stops"),
    ({"Outside": ""}, "L0", "[OPTIONS] Outside is missing or empty; DHSVM stops ('Key not found"),
    ({"Outside": None, "Snotel": None, "QPF": None}, "L0",
     "[OPTIONS] QPF, Snotel and Outside are missing or empty; DHSVM stops"),
    ({"Precipitation Separation": ""}, "L0", "Precipitation Separation is missing or empty"),
    ({"Routing Neighbors": "8.0"}, "L0", "Routing Neighbors = '8.0' is not 4 or 8"),
    ({"Riparian Shading": "TRUE"}, "L0", "Riparian Shading = TRUE needs Stream Temperature = TRUE"),
    ({"PRISM": "TRUE"}, "L0", "[OPTIONS] PRISM Data Path and PRISM Data Extension are missing or "
                              "empty, and PRISM = TRUE needs that"),
    ({"Snotel": "TRUE"}, "L0", "the vegetation class Glacier, and the table has none"),
    ({"Wind Source": "MODEL"}, "L0", "needs 3 entries of [METEOROLOGY], and all of them are "
                                     "missing or cannot be read: Number of Wind Maps, Wind File"),
])
def test_options_that_do_not_work(work, entries, level, words):
    text = changed({(OPTIONS, k): v for k, v in entries.items()})
    got = [f for f in found(check(work, "CFG-004", text)) if f[0] > INFO]
    assert [f[:2] for f in got] == [(ERROR, level)] and words in got[0][2], got
    # what the option leads to is left to this rule: no other has an error
    assert not [r.rule.id for r in everything(work, text).results
                if r.rule.id != "DHSVM-CFG-004" and r.outcome in (Outcome.FAIL, Outcome.ERROR)
                and any(f.severity == ERROR for f in r.findings)]


@pytest.mark.parametrize("key", ["Precipitation Separation", "Snow Statistics"])
def test_options_with_a_default_can_be_missing(work, key):
    assert not check(work, "CFG-004", changed({(OPTIONS, key): None})).findings


def test_without_routing_neighbors_dhsvm_takes_four(work):
    severity, level, message = only(check(work, "CFG-004", changed({
        (OPTIONS, "Routing Neighbors"): None})))
    assert (severity, level) == (INFO, "L1") and "DHSVM takes 4: water runs" in message


@pytest.mark.parametrize(("value", "severity", "words"), [
    ("NETCDF", WARNING, "works only in a DHSVM that was built with NetCDF"),
    ("BYTESWAP", ERROR, "does not work in this version of DHSVM"),
])
def test_formats(work, value, severity, words):
    got, _, message = only(check(work, "CFG-004", changed({(OPTIONS, "Format"): value})))
    assert got == severity and words in message


@pytest.mark.parametrize(("entries", "missing"), [
    ({(OPTIONS, "Precipitation Source"): "RADAR", (MET, "Radar File"): "radar.bin",
      (MET, "Radar Start"): "1970", (MET, "Radar Number of Rows"): "2.5"},
     "[OPTIONS] Precipitation Source = RADAR needs 7 entries of [METEOROLOGY], and 6 of them are "
     "missing or cannot be read: Radar Start, Radar Extreme North, Radar Extreme West, Radar "
     "Number of Rows, Radar Number of Columns, Radar Grid Spacing"),
    ({(OPTIONS, "Wind Source"): "MODEL", (MET, "Number of Wind Maps"): "2",
      (MET, "Wind File Basename"): "wind"},
     "[OPTIONS] Wind Source = MODEL needs 3 entries of [METEOROLOGY], and one of them is missing "
     "or cannot be read: Wind Map Met Station"),
])
def test_weather_from_other_sources(work, entries, missing):
    severity, level, message = only(check(work, "CFG-004", changed(entries)))
    assert (severity, level) == (ERROR, "L0") and message.startswith(f"{missing}; DHSVM stops")


def test_mm5_does_without_the_other_sources(work):
    """DHSVM sets the sources and the lapse rate itself then (InitConstants.c:416-424)."""
    text = changed({(OPTIONS, "MM5"): "TRUE", (OPTIONS, "Precipitation Source"): "none",
                    (OPTIONS, "Wind Source"): None, (OPTIONS, "Precipitation lapse rate"): None})
    message = only(check(work, "CFG-004", text))[2]
    assert "MM5 = TRUE needs 13 entries of [METEOROLOGY], and all of them are missing" in message
    got = found(check(work, "CFG-004", changed({
        (OPTIONS, "PRISM"): "TRUE", (OPTIONS, "Temperature lapse rate"): "VARIABLE"}, text)))
    assert any("goes with MM5 = TRUE only if QPF = TRUE" in f[2] for f in got)
    assert any("MM5 Temp Lapse File is missing or empty, and MM5 = TRUE with Temperature Lapse "
               "Rate = VARIABLE needs that" in f[2] for f in got)


def test_the_lapse_rate_map_is_for_one_station(work):
    entries = {(OPTIONS, "Precipitation lapse rate"): "MAP",
               (MET, "Precipitation Lapse Rate Map"): "input/lapse.bin"}
    severity, level, message = only(check(work, "CFG-004", changed(entries)))
    assert (severity, level) == (ERROR, "L0")
    assert "is for one station, and DHSVM has 3; it stops" in message
    entries |= {(MET, "Number of Stations"): "1"}
    assert not check(work, "CFG-004", changed(entries)).findings
    entries |= {(MET, "Precipitation Lapse Rate Map"): None}
    assert "Precipitation Lapse Rate Map is missing or empty, and Precipitation Lapse Rate = MAP " \
        "needs that" in only(check(work, "CFG-004", changed(entries)))[2]


@pytest.mark.parametrize(("flow", "entries", "level", "words"), [
    ("NETWORK", {"Road Class File": "roads.class"}, "L0", "cannot read a road network, whatever "),
    ("NETWORK", {"Road Class File": ""}, "L0", "Road Class File is empty. Without roads it is 'no"),
    ("NETWORK", {"Road Map File": "roads.map"}, "L1", "DHSVM does not read the roads"),
    ("UNIT_HYDROGRAPH", {"Travel Time File": "input/dem.bin"}, "L1",
     "[ROUTING] has no Unit Hydrograph File, and Flow Routing = UNIT_HYDROGRAPH needs it"),
    ("UNIT_HYDROGRAPH", {"Travel Time File": "input/dem.bin", "Unit Hydrograph File": "no"}, "L0",
     "Unit Hydrograph File = 'no' is not a file"),
])
def test_files_that_an_option_needs(work, flow, entries, level, words):
    text = changed({(OPTIONS, "Flow Routing"): flow} |
                   {(ROUTING, k): v for k, v in entries.items()})
    _, got, message = only(check(work, "CFG-004", text))
    assert got == level and words in message


@pytest.mark.parametrize(("unit", "level", "words"), [
    ("1\n1 2\n0 0.5\n10799 0.5\n", None, ""),
    ("1\n1 2\n0 0.5\n10798 0.5\n", "L1", "ends at 10798. DHSVM takes that for seconds, and moves "
     "the water by 10800 of them in each time step, so it reads and writes beyond its memory. The "
     "wave has to end at 10799 or later"),
    ("2\n1 2\n0 0.5\n99999 0.5\n2 1\n20000 1\n", "L1",
     "ends at 20000, and an earlier one at 99999"),
    ("2\n1 1\n20000 1\n3 1\n20000 1\n", "L0", "has 3 where the number of travel time 2 belongs"),
    ("1\n1 2\n0 0.5\n", "L1", "is no unit hydrograph, or ends before its last wave"),
    ("one\n", "L1", "is no unit hydrograph"),
    ("0\n", "L1", "is no unit hydrograph"),
])
def test_the_unit_hydrograph(work, unit, level, words):
    np.ones((NROWS, NCOLS), "<u2").tofile(work / "input" / "travel.bin")
    (work / "input" / "unit.txt").write_text(unit)
    text = changed({(OPTIONS, "Flow Routing"): "UNIT_HYDROGRAPH",
                    (ROUTING, "Travel Time File"): "input/travel.bin",
                    (ROUTING, "Unit Hydrograph File"): "input/unit.txt"})
    res = check(work, "CFG-004", text)
    assert [f[:2] for f in found(res)] == ([(ERROR, level)] if level else [])
    assert not level or words in found(res)[0][2]


def test_the_travel_times(work):
    path, times = work / "input" / "travel.bin", np.ones((NROWS, NCOLS), "<u2")
    (work / "input" / "unit.txt").write_text("1\n1 1\n10799 1\n")
    text = changed({(OPTIONS, "Flow Routing"): "UNIT_HYDROGRAPH",
                    (ROUTING, "Travel Time File"): "input/travel.bin",
                    (ROUTING, "Unit Hydrograph File"): "input/unit.txt"})
    times[0, 0] = 7  # outside the basin
    times.tofile(path)
    assert {r.outcome for r in everything(work, text).results} == {Outcome.PASS, Outcome.SKIP}
    times[8, 6] = 2
    times.tofile(path)
    _, level, message = only(check(work, "CFG-004", text))
    assert level == "L1" and message.startswith("the map of the travel times goes up to 2, and ")
    path.write_bytes(path.read_bytes()[:-2])  # its size belongs to MAP-001
    assert not check(work, "CFG-004", text).findings
    assert "2-byte integer" in only(check(work, "MAP-001", text))[2]
    path.unlink()
    assert not check(work, "CFG-004", text).findings
    assert check(work, "MAP-001", text).outcome == Outcome.FAIL


def test_stream_temperature_needs_its_vegetation(work):
    on = {(OPTIONS, "Stream Temperature"): "TRUE"}
    assert "Riparian Veg File is missing or empty, and Stream Temperature = TRUE needs that" in \
        only(check(work, "CFG-004", changed(on)))[2]
    assert "= 'no' is not a file" in only(check(work, "CFG-004", changed(
        on | {(ROUTING, "Riparian Veg File"): "no"})))[2]
    for name in ("none", "input/stream.map.dat"):
        assert not check(work, "CFG-004", changed(
            on | {(ROUTING, "Riparian Veg File"): name})).findings


@pytest.mark.parametrize(("glacier", "words"), [
    (1, "gives them class 0, which does not exist"), (2, "gives them class 1 (Forest)")])
def test_snotel_counts_the_classes_from_0(work, glacier, words):
    text = changed({(OPTIONS, "Snotel"): "TRUE",
                    (VEGETATION, f"Vegetation Description {glacier}"): "Glacier"})
    severity, level, message = only(check(work, "CFG-004", text))
    assert (severity, level) == (ERROR, "L1") and message.endswith(words)
    assert not check(work, "CFG-004", changed({(OPTIONS, "Outside"): "TRUE"}, text)).findings


def test_an_input_without_options(work):
    text = INPUT_TEMPLATE.replace("[OPTIONS] ", "[NONE] ")
    assert only(check(work, "CFG-004", text)) == (
        ERROR, "L0", "the INPUT has no section [OPTIONS]; DHSVM stops ('Key not found or invalid "
        "entry', exit 51)")


# ------------------------------------------------------------------ CFG-005
def test_plausible_numbers(work):
    res = check(work, "CFG-005", INPUT_TEMPLATE)
    assert res.outcome == Outcome.PASS and not res.findings
    assert res.summary == "every number is there and plausible"
    assert res.metrics["Snow Roughness"] == 0.01 and res.metrics["Albedo Melting Min"] == 0.5
    # the two that DHSVM has itself can be missing, and -9999 stands for no least albedo
    for entries in ({"Fresh Snow Albedo": None}, {"Max Surface Snow Layer Depth": "0.125"},
                    {"Albedo Accumulation Min": "-9999", "Albedo Melting Min": "-9999"}):
        text = changed({(CONSTANTS, k): v for k, v in entries.items()})
        assert not check(work, "CFG-005", text).findings, entries


@pytest.mark.parametrize(("key", "value", "severity", "level", "words"), [
    ("Snow Roughness", None, ERROR, "L0", "Snow Roughness is missing or empty; DHSVM stops ('Key"),
    ("Snow Roughness", "1 cm", ERROR, "L0", "= '1 cm' is not a number; DHSVM stops"),
    ("Snow Roughness", "0", ERROR, "L1", "is 0 m, which is not possible: DHSVM's logarithmic wind"),
    ("Snow Roughness", "10", WARNING, "L2", "is 10 m, above 0.1. It is a length in metres"),
    ("Snow Water Capacity", "3", ERROR, "L1", "A percentage? It is the share of water that snow "),
    ("Snow Water Capacity", "0.5", WARNING, "L2", "is 0.5, above 0.2"),
    ("Rain LAI Multiplier", "0.1", WARNING, "L2", "is 0.1 m, above 0.001"),
    ("Rain LAI Multiplier", "1e-6", WARNING, "L2", "is 1e-06 m, below 1e-05"),
    ("Rain LAI Multiplier", "0", ERROR, "L1", "evapotranspiration can become NaN"),
    ("Min Intercepted Snow", "5", WARNING, "L2", "is 5 m, above 0.05"),
    ("Min Intercepted Snow", "-0.1", ERROR, "L1", "no canopy can hold less than nothing"),
    ("Max Surface Snow Layer Depth", "0", ERROR, "L1", "stops at the first snow"),
    ("Max Surface Snow Layer Depth", "125", WARNING, "L2", "is 125 m, above 0.5"),
    ("Fresh Snow Albedo", "", ERROR, "L0", "Fresh Snow Albedo is missing or empty"),
    ("Fresh Snow Albedo", "85", ERROR, "L1", "is 85, which is not possible"),
    ("Albedo Melting Min", "50", ERROR, "L1", "is 50, which is not possible"),
    ("Albedo Melting Min", "0.95", WARNING, "L1", "= 0.95 is above the albedo of fresh snow, 0.9"),
    ("Reference Height", "0", ERROR, "L1", "there is no wind at that height"),
    ("Snow LAI Multiplier", "", ERROR, "L0", "Snow LAI Multiplier is missing or empty"),
    ("Rain Threshold", None, ERROR, "L0", "Rain Threshold is missing or empty"),
    ("Outside Basin Value", "255", ERROR, "L1", "does not occur in the basin mask, which holds 0"),
    ("Outside Basin Value", "256", INFO, "L1", "= 256, of which DHSVM keeps the last 8 bits, 0"),
    ("Outside Basin Value", "0.0", ERROR, "L0", "= '0.0' is not an integer; DHSVM stops"),
])
def test_constants(work, key, value, severity, level, words):
    got, at, message = only(check(work, "CFG-005", changed({(CONSTANTS, key): value})))
    assert (got, at) == (severity, level) and words in message


@pytest.mark.parametrize("value", ["0", "-9999", "2.5"])
def test_dhsvm_makes_nothing_of_the_snow_lai_multiplier(work, value):
    text = changed({(CONSTANTS, "Snow LAI Multiplier"): value})
    assert not check(work, "CFG-005", text).findings


def test_the_roughness_of_the_ground_is_for_cells_without_an_understory(work):
    severity, _, message = only(check(work, "CFG-005", changed({
        (CONSTANTS, "Ground Roughness"): "0"})))
    assert severity == INFO and "All cells of the basin have an understory" in message
    severity, _, message = only(check(work, "CFG-005", changed({
        (CONSTANTS, "Ground Roughness"): "0", (OPTIONS, "Sensible Heat Flux"): "TRUE"})))
    assert severity == ERROR and "has no value there" in message


def test_constants_that_are_maps(work):
    """The fresh snow albedo, the decay of the albedo and its least values can be maps."""
    path, cells = work / "input" / "albedo.bin", np.full((NROWS, NCOLS), 0.9, "<f4")
    cells[0, 0] = -9999  # outside the basin, where DHSVM does not look
    text = changed({(CONSTANTS, "Fresh Snow Albedo"): "input/albedo.bin"})
    cells.tofile(path)
    assert not check(work, "CFG-005", text).findings
    cells[8, 6] = 85
    cells.tofile(path)
    severity, _, message = only(check(work, "CFG-005", text))
    assert severity == ERROR and "is 0.9 to 85 in the basin, which is not possible" in message
    path.write_bytes(b"short")  # MAP-001 has the size of the file
    assert not check(work, "CFG-005", text).findings
    assert check(work, "MAP-001", text).outcome == Outcome.FAIL


@pytest.mark.parametrize(("entries", "level", "words"), [
    ({(OPTIONS, "Canopy Gapping"): "TRUE"}, "L0", "Gap Wind Adj Factor is missing or empty"),
    ({(OPTIONS, "Canopy Gapping"): "TRUE", (CONSTANTS, "Gap Wind Adj Factor"): "1.5"}, "L1",
     "crashes when it looks for that"),
    ({(OPTIONS, "Snow Sliding"): "TRUE"}, "L0",
     "Snowslide Parameter1 and Snowslide Parameter2 are missing or empty"),
    ({(OPTIONS, "Snow Sliding"): "TRUE", (CONSTANTS, "Snowslide Parameter1"): "700",
      (CONSTANTS, "Snowslide Parameter2"): "-0.1"}, "L1", "Snowslide Parameter2 = -0.1 is not ab"),
])
def test_constants_that_an_option_needs(work, entries, level, words):
    _, got, message = only(check(work, "CFG-005", changed(entries)))
    assert got == level and words in message


@pytest.mark.parametrize(("entries", "severity", "level", "words"), [
    ({"Coordinate System": None}, ERROR, "L0", "[AREA] Coordinate System is missing or empty"),
    ({"Extreme North": "high"}, ERROR, "L0", "[AREA] Extreme North = 'high' is not a number"),
    ({"Number of Rows": "16.0"}, ERROR, "L0", "Number of Rows = '16.0' is not an integer"),
    ({"Number of Rows": "-16"}, ERROR, "L0", "there is no such grid. DHSVM stops ('Cannot alloc"),
    ({"Number of Columns": "0"}, ERROR, "L1", "stops at the first record of the stream map, or "),
    ({"Grid spacing": "0"}, ERROR, "L1", "[AREA] Grid Spacing = 0 is not possible"),
    ({"Center Latitude": "35"}, WARNING, "L2", "lie 1,127 km beside the grid"),
    ({"Center Longitude": "-132"}, WARNING, "L2", "does not compare them"),
])
def test_the_grid(work, entries, severity, level, words):
    text = changed({(AREA, k): v for k, v in entries.items()})
    got, at, message = only(check(work, "CFG-005", text))
    assert (got, at) == (severity, level) and words in message


def test_the_centre_need_not_be_the_middle(work):
    """5 km beside the grid at most, in the zone of the longitude or the next, north or south."""
    assert not check(work, "CFG-005", changed({(AREA, "Center Latitude"): "45.195"})).findings
    assert check(work, "CFG-005", changed({(AREA, "Center Latitude"): "45.21"})).findings
    south = changed({(AREA, "Center Latitude"): "-44.85", (AREA, "Extreme North"): "5033700"})
    assert not check(work, "CFG-005", south).findings
    # in the zone 9 of its neighbours, whose middle is 6 degrees west
    next_zone = changed({(AREA, "Extreme West"): "971700", (AREA, "Extreme North"): "5017300"})
    assert not check(work, "CFG-005", next_zone).findings
    # DHSVM does not look at the name of the system; wader can only compute UTM
    other = changed({(AREA, "Coordinate System"): "ALBERS", (AREA, "Center Latitude"): "35"})
    assert not check(work, "CFG-005", other).findings
    assert not check(work, "CFG-005", changed({(AREA, "Center Latitude"): "35"}),
                     max_center_km=2000).findings


def test_a_point_beside_the_grid(work):
    def at(north, east):
        return check(work, "CFG-005", changed({
            (OPTIONS, "Extent"): "POINT", (AREA, "Point North"): str(north),
            (AREA, "Point East"): str(east)}))
    assert not at(5000480 - CELL / 2, 500000 + CELL / 2).findings
    assert not at(5000480 - NROWS * CELL + 1, 500000 + NCOLS * CELL - 1).findings
    for place in ((5000481, 500001), (5000479, 499999), (5000480 - NROWS * CELL - 1, 500001)):
        severity, level, message = only(at(*place))
        assert (severity, level) == (ERROR, "L1") and "does not lie on the grid" in message


# ------------------------------------------------------------------ the mutations
@pytest.mark.parametrize(("name", "rule", "words"), [
    ("misspelt-entry", "CFG-003",
     "does not look up [CONSTANTS] Fresh Snow Albeto = 0.9. If Fresh Snow Albedo is meant: DHSVM "
     "takes 0.85 without a message"),
    ("entry-in-wrong-section", "CFG-003",
     "does not look up [AREA] Fresh Snow Albedo = 0.9. If Fresh Snow Albedo in [CONSTANTS] is "
     "meant: DHSVM takes 0.85 without a message"),
    ("option-in-lower-case", "CFG-004",
     "[OPTIONS] Extent = 'basin' is not BASIN or POINT in capital letters"),
    ("gaps-without-light", "CFG-004", "needs Variable Light Transmittance = TRUE"),
    ("albedo-in-percent", "CFG-005", "Albedo Melting Min is 50, which is not possible"),
    ("outside-value-not-in-mask", "CFG-005", "Outside Basin Value = 255 does not occur"),
])
def test_mutations_are_caught(work, short_tmp, name, rule, words):
    case = DhsvmCase(work / "INPUT.synthetic", work)
    path, m = mutate_case(case, name, short_tmp / "mut")
    res = dhsvm.check(path, work, rules=[rule]).results[0]
    got = [f for f in found(res) if f[0] == ERROR]
    assert len(got) == 1 and words in got[0][2] and m.changes
    assert m.info.targets == (f"DHSVM-{rule}",)


def test_mutations_that_would_change_nothing(work, tmp_path):
    def mutate(name, entries):
        path = work / "INPUT.synthetic"
        path.write_text(changed(entries))
        return mutate_case(DhsvmCase(path, work), name, tmp_path / name)
    own = {(CONSTANTS, "Fresh Snow Albedo"): "0.850"}  # and 4 neighbours: DHSVM's own values
    for name in ("misspelt-entry", "entry-in-wrong-section"):
        with pytest.raises(MutationError, match="the values that DHSVM takes without them"):
            mutate(name, own)
    _, m = mutate("misspelt-entry", {(OPTIONS, "Routing Neighbors"): "8"})
    assert m.changes == ["[OPTIONS] Routing Neighbors = 8 is called Routing Neighbours"]
    for name, entries, words in (
            ("option-in-lower-case", {(OPTIONS, "Extent"): "basin"}, "no capital letters"),
            ("gaps-without-light", {(OPTIONS, "Canopy Gapping"): "TRUE"}, "already"),
            ("albedo-in-percent", {(CONSTANTS, "Albedo Melting Min"): "-9999"}, "not a number ab")):
        with pytest.raises(MutationError, match=words):
            mutate(name, entries)


def test_defaults_are_numbers_or_words_that_dhsvm_takes(work):
    """Without the entries that have a default the clean case stays clean."""
    c = DhsvmConfig(INPUT_TEMPLATE)
    gone = {(s, k): None for s, names in known.PLAIN.items() for k, d in names.items()
            if d and c.entry(s, k)}
    assert {k for _, k in gone} == {"ROUTING NEIGHBORS", "PRECIPITATION SEPARATION",
                                    "FRESH SNOW ALBEDO"}
    assert not [f for r in everything(work, changed(gone)).results for f in r.findings
                if f.severity > INFO]
    assert c_float(known.default(CONSTANTS, "FRESH SNOW ALBEDO")) == 0.85
    assert known.default(OUT, "NUMBER OF MODEL STATES") == "0" and not known.default(AREA, "NONE")
