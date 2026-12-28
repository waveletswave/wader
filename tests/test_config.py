"""The INPUT reader follows GetInit.c (DHSVM-PNNL@e6f333d)."""

from __future__ import annotations

from datetime import datetime

import pytest

from wader.models.dhsvm.config import (
    ConfigError,
    DhsvmConfig,
    c_float,
    c_floats,
    c_int,
    make_key_string,
    scan_date,
    scan_seconds,
    strip_line,
)


def test_make_key_string_matches_dhsvm():
    # GetInit.c:263-291: upper-case, a tab is deleted, other whitespace runs collapse
    assert make_key_string("Number of Rows") == "NUMBER OF ROWS"
    assert make_key_string("Number  of   Rows") == "NUMBER OF ROWS"
    assert make_key_string("Number of\tGrids") == "NUMBER OFGRIDS"
    assert make_key_string("Number \t of Grids") == "NUMBER OF GRIDS"


def test_strip_line_removes_comment_and_whitespace():
    assert strip_line("  Key = value   # comment\r\n") == "Key = value"
    assert strip_line("# only a comment") == ""


def test_lookup_rules():
    text = (
        "Key = before any section\n"
        "[AREA]  # model area\n"
        "Number of Rows = 0425   # leading zero: octal for strtol(..., 0)\n"
        "number  of rows = 7\n"
        "Grid spacing = 90\n"
        "[TERRAIN]\n"
        "DEM File = dem.bin\n"
        "[AREA]\n"
        "Grid spacing = 30\n"
        "[End]\n"
    )
    c = DhsvmConfig(text)
    assert c.get("AREA", "Number of Rows") == "0425"  # first key wins
    assert c.get_int("AREA", "Number of Rows") == 277  # octal
    assert c.get_float("AREA", "Grid spacing") == 90.0  # first [AREA] section wins
    assert c.get("terrain", "dem file") == "dem.bin"  # case-insensitive names
    assert c.get("AREA", "Key") is None


def test_last_line_without_newline_is_not_read():
    c = DhsvmConfig("[AREA]\nGrid spacing = 90\nNumber of Rows = 10")
    assert c.get("AREA", "Number of Rows") is None and c.last_line == 2
    assert DhsvmConfig(c.text + "\n").get("AREA", "Number of Rows") == "10"


def test_long_line_is_split():
    c = DhsvmConfig("[AREA]\nGrid spacing = " + "9" * 300 + "\nNumber of Rows = 10\n")
    assert c.get("AREA", "Grid spacing") == "9" * (254 - len("Grid spacing = "))
    # the rest of the line counts as a line, so the last one is not read (GetInit.c:434-438)
    assert c.get("AREA", "Number of Rows") is None and c.last_line == 2
    assert c.dropped == [(2, "9" * (300 + len("Grid spacing = ") - 254))]


def test_the_rest_of_a_long_comment_is_no_comment():
    c = DhsvmConfig("[AREA]\n#" + "x" * 253 + "Grid spacing = 30\nGrid spacing = 90\n\n")
    assert c.get("AREA", "Grid spacing") == "30"


def test_a_byte_ff_ends_the_count_of_lines():
    # CountLines (GetInit.c:485-496) keeps the characters in a char, and there 0xFF is EOF
    c = DhsvmConfig("[AREA]  # \xff\nGrid spacing = 90\nNumber of Rows = 10\n")
    assert not c.sections and c.last_line == 0
    c = DhsvmConfig("[AREA]\nGrid spacing = 90\nNumber of Rows = 10  # \xff\n")
    assert c.get("AREA", "Grid spacing") == "90" and c.get("AREA", "Number of Rows") is None


def test_what_dhsvm_reads_and_drops():
    c = DhsvmConfig("Format = BIN\n[OPTIONS]\nExtent : BASIN  # no '='\n\n# a comment\n"
                    "Shading = TRUE\0 or not\n")
    assert [(e.section, e.key) for e in c.headless] == [("", "FORMAT")]
    assert c.get("OPTIONS", "Format") is None
    assert c.dropped == [(3, "Extent : BASIN")]
    assert c.get("OPTIONS", "Shading") == "TRUE"  # a zero byte ends the text


def test_c_int_and_c_float_follow_strtol_strtod():
    assert c_int("42") == 42
    assert c_int("0x1A") == 26
    assert c_int("010") == 8
    assert c_int("08") is None  # strtol stops at '8', so CopyInt fails
    assert c_int("-5") == -5
    assert c_int("12 m") is None
    assert c_float("1e3") == 1000.0
    assert c_float("90.") == 90.0
    assert c_float("ninety") is None
    assert (c_float("0x10"), c_float("-0X1.8p1"), c_float("0x")) == (16.0, -3.0, None)


def test_with_value_keeps_everything_else():
    text = "[TIME]\nModel End            = 10/01/1971-00     # Model end time\n[End]\n"
    c = DhsvmConfig(text).with_value("TIME", "Model End", "11/01/1970-00")
    assert c.get("TIME", "Model End") == "11/01/1970-00"
    assert c.text.splitlines()[1] == (
        "Model End            = 11/01/1970-00     # Model end time")
    assert c.text.splitlines()[0] == "[TIME]"


def test_an_entry_can_be_renamed_or_added():
    text = "[OPTIONS]\nRouting Neighbors   = 8  # or 4\n[TIME]\r\nTime Step = 3\r\n"
    c = DhsvmConfig(text)
    assert c.with_name("OPTIONS", "Routing Neighbors", "Routing Neighbours").text.split("\n")[1] \
        == "Routing Neighbours   = 8  # or 4"
    assert c.with_name("OPTIONS", "Routing Neighbors", "Routing").text.split("\n")[1] \
        == "Routing             = 8  # or 4"
    assert c.with_entry("OPTIONS", "Routing Neighbors", "4").text == text.replace("8", "4")
    more = c.with_entry("TIME", "Model Start", "10/01/1970-00")
    assert more.text.split("\n")[3] == "Model Start = 10/01/1970-00\r"
    assert more.get("TIME", "Model Start") == "10/01/1970-00"
    with pytest.raises(ConfigError, match="not found"):
        c.with_name("TIME", "Routing Neighbors", "x")
    with pytest.raises(ConfigError, match="no section"):
        c.with_entry("AREA", "Grid spacing", "90")


def test_scan_date_follows_sscandate():
    # Calendar.c:100-167: numbers split at every non-digit, read as month day year [h [m [s]]]
    assert scan_date("10/01/1970-00") == datetime(1970, 10, 1, 0)
    assert scan_date("2/29/1972-21") == datetime(1972, 2, 29, 21)
    assert scan_date("10.01.1970 03:30:15") == datetime(1970, 10, 1, 3, 30, 15)
    assert scan_date("10/01/1970") == datetime(1970, 10, 1)
    assert scan_date("2/29/1971-00") is None  # not a leap year
    assert scan_date("13/01/1970-00") is None
    assert scan_date("10/01/1970-24") is None  # hours are 0..23
    assert scan_date("1970-10") is None  # fewer than three numbers
    assert scan_date("1970-10-01") is None  # read as month 1970


def test_a_date_in_seconds():
    for when in (datetime(1970, 1, 1), datetime(1999, 12, 31, 23, 59, 59), datetime(1, 3, 1),
                 datetime(2000, 2, 29, 6), datetime(1900, 3, 1), datetime(9999, 12, 31)):
        text = f"{when.month}/{when.day}/{when.year}-{when.hour}:{when.minute}:{when.second}"
        assert scan_seconds(text) == (when - datetime(1970, 1, 1)).total_seconds(), when
    # years that Python does not have
    assert scan_date("7.5e-06") is None  # July 5th of the year 0, 06 h
    assert scan_seconds("7.5e-06") == scan_seconds("07/05/400-06") - 146097 * 86400
    assert scan_seconds("1/1/10000-00") - scan_seconds("12/31/9999-00") == 86400
    assert scan_seconds("2/30/0-00") is None and scan_seconds("5") is None


def test_c_floats_reads_like_copyfloat():
    # GetInit.c:311-327: n numbers, one strtod after another
    assert c_floats("0.060 0.130 0.210", 3) == [0.06, 0.13, 0.21]
    assert c_floats("1e-1\t2", 2) == [0.1, 2.0]
    assert c_floats("0x10 2", 2) == [16.0, 2.0]  # DHSVM reads hexadecimal numbers too
    assert c_floats("0.1 0.2", 3) is None  # a number is missing
    assert c_floats("0.1 0.2 0.3", 2) is None  # something follows the last one
    assert c_floats("0.1, 0.2", 2) is None
    assert c_floats("anything", 0) == []  # nothing is read and nothing is checked
