"""Experiments with DHSVM itself on the INPUT: how it reads the text, what it does with its options
and constants, and what it writes of what [OUTPUT] asks for.

They are the evidence (status ``verified-experiment``) of DHSVM-CFG-003 to 005 and of
DHSVM-RUN-001, -003 and -004, and part of that of DHSVM-MET-003 and -STA-001. Most of them use the
synthetic case of ``conftest``, which DHSVM computes in a few hundredths of a second. Those that
say how large an effect is use Chiwawa.
"""

from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    CELL,
    INPUT_TEMPLATE,
    NCOLS,
    NROWS,
    REPO,
    START,
    STATIONS,
    Entries,
    _missing,
    changed,
    forcing_records,
    make_synthetic_case,
    open_the_canopy,
    synthetic_dem,
    write_records,
)
from test_dhsvm_runs import INPUT_MUTATIONS, run_any, variant

from wader.core import Outcome, Severity
from wader.models import dhsvm
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.entries import GROUPS, MAP_DATE, MM5_SOIL, PLAIN
from wader.models.dhsvm.forcing import Steps
from wader.models.dhsvm.mutate import mutate_case
from wader.models.dhsvm.outputs import VARIABLES, images

pytestmark = pytest.mark.dhsvm
OPTIONS, AREA, TIME, CONSTANTS = "OPTIONS", "AREA", "TIME", "CONSTANTS"
ROUTING, VEGETATION, OUT = "ROUTING", "VEGETATION", "OUTPUT"
CRASH = "crash"  # DHSVM ends with a signal
CELLS = NROWS * NCOLS
STEPS = 57  # of the synthetic case, from 10/01/1970-00 to 10/08/1970-00


# ------------------------------------------------------------------ the synthetic case
@dataclass
class Got:
    status: int
    log: str
    files: dict[str, bytes]
    report: object  # of wader, on the same INPUT

    @property
    def ended(self) -> bool:
        return self.status == 0 and "END OF MODEL RUN" in self.log

    def found(self, rule: str) -> list:
        [result] = [r for r in self.report.results if r.rule.id == f"DHSVM-{rule}"]
        return [f for f in result.findings if f.severity > Severity.INFO]

    @property
    def errors(self) -> list:
        return [f for r in self.report.results for f in r.findings if f.severity == Severity.ERROR]

    def balance(self, key: str) -> float:
        """A number of Mass.Final.Balance, mm."""
        text = self.files["Mass.Final.Balance"].decode()
        return float(re.search(rf"{re.escape(key)} \.+\s+(\S+)", text)[1])


@pytest.fixture
def quick(dhsvm_bin, short_tmp) -> Callable[..., Got]:
    """Run DHSVM and wader on the synthetic case with another INPUT."""
    count = iter(range(10**6))

    def run(text: str = INPUT_TEMPLATE, prepare: Callable[[Path], None] | None = None) -> Got:
        work = short_tmp / str(next(count))
        path = make_synthetic_case(work)
        path.write_bytes(text.encode("latin-1"))
        if prepare:
            prepare(work)
        report = dhsvm.check(path, work)
        got = subprocess.run([str(dhsvm_bin), path.name], cwd=work, capture_output=True,
                             timeout=120)
        out = work / "output"
        files = {p.name: p.read_bytes() for p in sorted(out.iterdir()) if p.is_file()}
        shutil.rmtree(work)
        return Got(got.returncode, (got.stdout + got.stderr).decode("latin-1"), files, report)

    return run


def stops(got: Got, status: int | str, message: str = "") -> None:
    assert (got.status < 0 if status == CRASH else got.status == status), got.log[-1500:]
    assert message in got.log


def weather(warmer: float, rain: float) -> Callable[[Path], None]:
    """The weather of the case, warmer by some degrees and with a multiple of its rain."""
    def prepare(work: Path) -> None:
        rows = forcing_records()
        for row in rows:
            row[1], row[6] = f"{float(row[1]) + warmer:.3f}", f"{float(row[6]) * rain:.5f}"
        for name in STATIONS:
            write_records(work / "input" / f"{name.lower()}.txt", rows)
    return prepare


COLD = weather(-14, 8)  # snow falls and stays
WET = weather(0, 40)  # water runs from cell to cell


def test_dhsvm_runs_the_synthetic_case(quick):
    got = quick()
    assert got.ended and got.balance("Precip/Inflow") > 5
    assert set(got.files) == {"Aggregated.Values", "Mass.Balance", "Mass.Final.Balance",
                              "Stream.Flow", "Streamflow.Only", "saturation_extent.txt"}
    assert {r.outcome for r in got.report.results} == {Outcome.PASS}, got.report.to_text()
    snow = quick(prepare=COLD)
    assert snow.ended and snow.balance("Final SWQ") > 0.01 and not snow.errors


# ------------------------------------------------------------------ CFG-003: the source
@pytest.fixture(scope="session")
def source(dhsvm_bin) -> Path:
    folder = dhsvm_bin.resolve().parents[1] / "src" / "DHSVM" / "sourcecode"
    if not (folder / "GetInit.c").is_file():
        _missing("DHSVM's source beside its executable (scripts/build_dhsvm.sh)")
    return folder


def test_the_entries_are_those_that_dhsvm_looks_up(source):
    """Every name and every default in the tables of DHSVM's source, and nothing else."""
    plain: dict[str, dict[str, str]] = {}
    numbered = set()
    for path in source.glob("Init*.c"), source.glob("DHSVMChannel.c"):
        for file in path:
            text = re.sub(r"/\*.*?\*/", "", file.read_text(errors="replace"), flags=re.S)
            for section, name, default in re.findall(
                    r'\{ *"([A-Z]+)", *"([^"]+)", *"", *(?:"([^"]*)"|NULL) *\}', text):
                plain.setdefault(section, {})[name] = default
            for table in re.findall(r"KeyStr\[\] = \{(.*?)\};", text, flags=re.S):
                numbered |= set(re.findall(r'"([^"]+)"', table))
            numbered |= set(re.findall(r'char \*KeyStr = "([^"]+)"', text))
            for section, name in re.findall(r'GetInitString\("?(\w+)"?, "([^"]+)"', text):
                known = {"SectionName": {"NUMBER OF STATIONS": "METEOROLOGY",
                                         "NUMBER OF SOIL TYPES": "SOILS"}.get(name, VEGETATION)}
                plain.setdefault(known.get(section, section), {})[name] = ""
            numbered |= set(re.findall(r'sprintf\(KeyName, "(MM5 [A-Z ]+) %d"', text))
    assert plain == PLAIN
    assert numbered == {n for g in GROUPS for n in g.names} | {MAP_DATE, MM5_SOIL}


def test_the_reader_is_that_of_dhsvm(source, short_tmp):
    """DHSVM's own reader, called without the model, on five hundred INPUT files with something
    odd in their text: the same value for each of its names, or none."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        _missing("a C compiler")
    program = short_tmp / "entries"
    subprocess.run([compiler, "-O2", "-w", "-fsigned-char", f"-I{source}", "-o", str(program),
                    str(REPO / "tests" / "dhsvm_entries.c"),
                    *(str(source / f"{name}.c") for name in ("GetInit", "Files", "ReportError"))],
                   check=True, capture_output=True, text=True)
    names = [(s, k) for s, keys in PLAIN.items() for k in keys] + [
        (g.section, f"{n} {i}") for g in GROUPS for n in g.names for i in (1, 2, 3)]
    asked = "".join(f"{s}\t{k}\n" for s, k in names).encode()
    clean, rng = DhsvmConfig(INPUT_TEMPLATE), random.Random(1)
    as_it_is = [clean.get(*name) for name in names]
    odd = 0
    for _ in range(500):
        text = damaged(rng, INPUT_TEMPLATE)
        (short_tmp / "INPUT").write_bytes(text.encode("latin-1"))
        got = subprocess.run([str(program), "INPUT"], cwd=short_tmp, input=asked,
                             capture_output=True, check=True, timeout=60)
        c = DhsvmConfig(text)
        mine = [c.get(*name) for name in names]
        assert ["-" if v is None else f"={v}" for v in mine] == \
            got.stdout.decode("latin-1").split("\n")[:-1]
        odd += mine != as_it_is
    assert odd > 200


def damaged(rng: random.Random, text: str) -> str:
    """The text with up to six things changed that DHSVM's reader treats in its own way."""
    lines, pick = text.split("\n"), rng.choice
    for _ in range(rng.randint(1, 6)):
        i = rng.randrange(len(lines))
        line = lines[i]
        lines[i] = pick([
            line.replace(" ", pick(["\t", "  ", " \t ", "\v", "\f", "\r"]), 1),
            "#" + "x" * rng.randint(200, 800) + pick(["", line, " " + line]),
            line + " " * rng.randint(100, 400) + pick(["", "# c", "= 3"]),
            pick(["[", " ", ""]) + line,
            f"{pick(lines)}\n{line}",
            line.swapcase(),
            line.replace("=", pick([":", "==", " = = ", "", "=#", "=\t"]), 1),
            line + pick(["\xff", "\xfe", "\0", "\xe9", "\r"]) + pick(["", "x = 3"]),
            pick(["[OPTIONS]", "[ AREA ]", "[time] x = 2", "[CONSTANTS", "[OUT]PUT]",
                  "x [SOILS]", "[#OPTIONS]", "[OPTIONS] # c"]),
            line[: rng.randint(0, len(line))],
            line.replace("]", pick([" ]", "]]", "", "] ]"])),
            "y" * rng.randint(240, 270) + pick(["[TIME]", "Time Step = 1", "=", "#"]),
        ])
    text = "\n".join(lines)
    return pick([text] * 6 + [text.rstrip("\n"), "\xef\xbb\xbf" + text,
                              text.replace("\n", "\r\n")])


def test_the_clean_case_loses_nothing_when_an_entry_is_taken_out(quick):
    """Each entry of the synthetic INPUT taken out, emptied, or given a text: DHSVM stops when
    wader has an error, and runs to the end when it has none."""
    c, n = DhsvmConfig(INPUT_TEMPLATE), 0
    for e in c.entries:
        for value in (None, "", "x y"):
            got = quick(changed({(e.section, e.key): value}))
            said = [f.message for f in got.errors] + [
                r.summary for r in got.report.results if r.outcome == Outcome.ERROR]
            assert got.ended == (not said), (e, value, got.status, said)
            n += 1
    assert n > 400


# ------------------------------------------------------------------ CFG-003: names and places
def four_and_eight(quick) -> tuple[Got, Got, str]:
    """The case with four neighbours and with eight, which DHSVM says and which give other
    output, and the INPUT with eight."""
    eight = changed({(OPTIONS, "Routing Neighbors"): "8"})
    a, b = quick(prepare=WET), quick(eight, WET)
    assert "Using 4 neighbors" in a.log and "Using 8 neighbors" in b.log
    assert a.files != b.files and not a.errors and not b.errors
    return a, b, eight


OPTION = "Routing Neighbors    = 8\n"


@pytest.mark.parametrize(("change", "words"), [
    (lambda t: t.replace(OPTION, "Routing Neighbours   = 8\n"),
     "If Routing Neighbors is meant: DHSVM takes 4 without a message"),
    (lambda t: t.replace(OPTION, "Routing\tNeighbors    = 8\n"), "DHSVM drops the tab in the name"),
    (lambda t: t.replace(OPTION, "Routing Neighbors    : 8\n"), "because an entry needs a '='"),
    (lambda t: t.replace(OPTION, "").replace("[TIME]\n", f"{OPTION}[TIME]\n"),
     "If Routing Neighbors in [OPTIONS] is meant: DHSVM takes 4"),
    (lambda t: t.replace(OPTION, "").replace("[TIME]\n", f"[OPTIONS]\n{OPTION}[TIME]\n"),
     "the section [OPTIONS] of line 2 stands there again"),
    (lambda t: OPTION + t.replace(OPTION, ""), "does not find what stands above the first"),
    (lambda t: t.replace(OPTION, f"Routing Neighbors = 4\n{OPTION}"),
     "stands in line 7 as '4' and in line 8 as '8'. DHSVM takes the first"),
    (lambda t: t.replace(OPTION, "").replace("[End]\n", f"[NUMBERS]\n{OPTION}"),
     "DHSVM has no section [NUMBERS]"),
    (lambda t: t.replace(OPTION, "Routing Neighbors = " + " " * 240 + "8\n") + "\n",
     "DHSVM reads at most 254 at once"),
])
def test_an_entry_that_dhsvm_does_not_find(quick, change, words):
    """Eight neighbours written in a way that DHSVM does not read: it takes four, and its output
    is that of four, byte for byte."""
    four, _, eight = four_and_eight(quick)
    text = change(eight)
    assert text != eight
    got = quick(text, WET)
    if "254" in words:  # the value is empty then, and DHSVM stops
        stops(got, 51, "ROUTING NEIGHBORS")
    else:
        assert got.ended and got.files == four.files and "Using 4 neighbors" in got.log
    assert any(words in f.message for f in got.found("CFG-003")), \
        [f.message for f in got.found("CFG-003")]


def test_lines_that_dhsvm_does_not_get_to(quick):
    """The end of the INPUT, with the neighbours as its last entry."""
    four, _, eight = four_and_eight(quick)
    head, options, *rest = re.split(r"(?m)^(?=\[)", eight.replace(OPTION, "").replace(
        "[End]\n", ""))
    assert options.startswith("[OPTIONS]")
    text = head + "".join(rest) + options + "Routing Neighbors = 8"
    assert quick(text + "\n", WET).files == quick(eight, WET).files
    for other, words in (
            (text, "the last line does not"),  # it ends without a line feed
            ("# " + "long " * 70 + "\n" + text + "\n", "longer than 254 characters"),
            (text.replace("setup", "set\xffup", 1) + "\n", None)):
        got = quick(other, WET)
        if words is None:  # the count of the lines ends in the first line: DHSVM reads none
            stops(got, 51, "FORMAT")
            continue
        assert got.ended and got.files == four.files, words
        [f] = got.found("CFG-003")
        assert f.severity == Severity.ERROR and words in f.message
        assert "Routing Neighbors = 8 (DHSVM takes 4 without a message)" in f.message


@pytest.mark.parametrize(("change", "words"), [
    (lambda t: "\xef\xbb\xbf" + t.partition("\n")[2], "begins with a byte order mark"),
    (lambda t: t.replace("\n", "\r"), "end with a carriage return only"),
    (lambda t: t.encode("utf-16").decode("latin-1"), "is written in UTF-16"),
])
def test_an_input_that_dhsvm_cannot_read_at_all(quick, change, words):
    text = change(INPUT_TEMPLATE.replace("# Synthetic", "[OPTIONS] # Synthetic").replace(
        "[OPTIONS]                     # Model options\n", ""))
    got = quick(text)
    stops(got, 51, "Key not found or invalid entry: FORMAT")
    assert any(words in f.message for f in got.found("CFG-003"))


def test_where_char_has_no_sign_dhsvm_reads_for_ever(source, short_tmp):
    """CountLines keeps what fgetc returns in a char. Where that has no sign, as on Linux for ARM,
    the end of the file is never found."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        _missing("a C compiler")
    (short_tmp / "INPUT").write_text("[OPTIONS]\nFormat = BIN\n")
    for sign, ends in (("-fsigned-char", True), ("-funsigned-char", False)):
        program = short_tmp / f"entries{sign}"
        subprocess.run([compiler, "-O2", "-w", sign, f"-I{source}", "-o", str(program),
                        str(REPO / "tests" / "dhsvm_entries.c"),
                        *(str(source / f"{n}.c") for n in ("GetInit", "Files", "ReportError"))],
                       check=True, capture_output=True, text=True)
        call = [str(program), str(short_tmp / "INPUT")]
        if ends:
            got = subprocess.run(call, input=b"OPTIONS\tFORMAT\n", capture_output=True, timeout=60)
            assert got.stdout == b"=BIN\n"
        else:
            with pytest.raises(subprocess.TimeoutExpired):
                subprocess.run(call, input=b"OPTIONS\tFORMAT\n", capture_output=True, timeout=2)


# ------------------------------------------------------------------ CFG-004: options
@pytest.mark.parametrize(("entries", "status", "message", "words"), [
    ({(OPTIONS, "Shading"): "true"}, 51, "invalid entry: SHADING",
     "is not TRUE or FALSE in capital letters"),
    ({(OPTIONS, "Shading"): None}, 51, "invalid entry: SHADING", "is missing or empty"),
    ({(OPTIONS, "Routing Neighbors"): "6"}, 51, "ROUTING NEIGHBORS", "'6' is not 4 or 8"),
    ({(OPTIONS, "Routing Neighbors"): ""}, 51, "ROUTING NEIGHBORS", "'' is not 4 or 8"),
    ({(OPTIONS, "Riparian Shading"): "TRUE"}, 255, "Stream temp module must be turned on",
     "needs Stream Temperature = TRUE"),
    ({(OPTIONS, "Canopy Gapping"): "TRUE"}, 71, "(null) CANOPY GAPPING", "exit 71"),
    ({(OPTIONS, "Precipitation lapse rate"): "MAP",
      ("METEOROLOGY", "Precipitation Lapse Rate Map"): "input/dem.bin"}, 54,
     "Cannot use precipitation lapse rate map", "is for one station, and DHSVM has 3"),
    ({(OPTIONS, "Format"): "NETCDF"}, 56, "HAVE_NETCDF undefined", "built with NetCDF"),
    ({(OPTIONS, "Snotel"): "TRUE"}, 62, "No GLACIER land use class defined", "the table has none"),
    ({(OPTIONS, "MM5"): "TRUE", (OPTIONS, "PRISM"): "TRUE", (OPTIONS, "PRISM data path"): "x",
      (OPTIONS, "PRISM data extension"): "x"}, 51, "invalid entry: PRISM", "only if QPF = TRUE"),
    ({(OPTIONS, "PRISM"): "TRUE"}, 51, "PRISM DATA PATH", "and PRISM = TRUE needs that"),
    ({(OPTIONS, "Shading"): "TRUE"}, 51, "SHADING DATA PATH", "and Shading = TRUE needs that"),
    ({(OPTIONS, "MM5"): "TRUE"}, 51, "MM5 START", "MM5 = TRUE needs 13 entries"),
    ({(OPTIONS, "Precipitation Source"): "RADAR"}, 51, "RADAR START", "RADAR needs 7 entries"),
    ({(OPTIONS, "Wind Source"): "MODEL"}, 51, "NUMBER OF WIND MAPS", "MODEL needs 3 entries"),
    ({(OPTIONS, "Stream Temperature"): "TRUE"}, 51, "RIPARIAN VEG FILE",
     "and Stream Temperature = TRUE needs that"),
    ({(OPTIONS, "Stream Temperature"): "TRUE", (ROUTING, "Riparian Veg File"): "nofile"}, 3,
     'can not open file "nofile"', "'nofile' is not a file"),
    ({(OPTIONS, "Flow Routing"): "UNIT_HYDROGRAPH"}, CRASH, "", "a default text that does not"),
    ({(OPTIONS, "Flow Routing"): "UNIT_HYDROGRAPH", (ROUTING, "Travel Time File"): "nofile",
      (ROUTING, "Unit Hydrograph File"): "nofile"}, 3, "Cannot open file: nofile",
     "'nofile' is not a file"),
    ({(ROUTING, "Road Class File"): "input/stream.class.dat"}, 5, "Reading Road data",
     "cannot read a road network"),
    ({(ROUTING, "Road Class File"): ""}, 51, "ROAD CLASS FILE", "Road Class File is empty"),
])
def test_options_that_dhsvm_does_not_accept(quick, entries, status, message, words):
    got = quick(changed(entries))
    stops(got, status, message)
    assert any(words in f.message for f in got.found("CFG-004")), \
        [f.message for f in got.found("CFG-004")]
    if status != CRASH and "NetCDF" not in words:
        assert "L0" in {f.level for f in got.found("CFG-004")}


@pytest.mark.parametrize(("last", "runs"), [(10799, True), (23, False)])
def test_a_unit_hydrograph_counts_in_seconds(quick, last, runs):
    """DHSVM moves the wave by 10800 of its steps in a time step of three hours. One that ends at
    23, as a wave of a day in hours does, is too short for that."""
    def prepare(work: Path) -> None:
        np.ones((NROWS, NCOLS), "<u2").tofile(work / "input" / "travel.bin")
        (work / "input" / "unit.txt").write_text(f"1\n1 2\n0 0.5\n{last} 0.5\n")
        (work / "state" / "Hydrograph.State.10.01.1970.00.00.00").write_text("0\n" * (last + 1))
    got = quick(changed({
        (OPTIONS, "Flow Routing"): "UNIT_HYDROGRAPH",
        (ROUTING, "Travel Time File"): "input/travel.bin",
        (ROUTING, "Unit Hydrograph File"): "input/unit.txt"}), prepare)
    assert got.ended == runs
    if runs:
        assert not got.errors
    else:
        stops(got, CRASH)
        [f] = got.found("CFG-004")
        assert f.level == "L1" and "ends at 23. DHSVM takes that for seconds" in f.message


def test_only_the_beginning_of_an_option_counts(quick):
    base = quick()
    got = quick(changed({(OPTIONS, "Format"): "BINARY", (OPTIONS, "Extent"): "BASIN1",
                         (OPTIONS, "Shading"): "FALSEHOOD", (OPTIONS, "Interpolation"): "INVDISTX",
                         (OPTIONS, "Canopy radiation attenuation mode"): "FIX"}))
    assert got.files == base.files and got.report.exit_code(strict=True) == 0
    # three options are left out without a stop
    got = quick(changed({(OPTIONS, "Precipitation Separation"): None,
                         (OPTIONS, "Snow Statistics"): None, (OPTIONS, "Routing Neighbors"): None}))
    assert got.files == base.files and got.report.exit_code(strict=True) == 0


def test_maps_with_swapped_bytes_do_not_work(quick):
    """BYTESWAP turns the bytes of each number of the DEM, but takes eight of them for a number
    on a 64-bit system. With a small map DHSVM gets to the point where it stops."""
    got = quick(changed({(OPTIONS, "Format"): "BYTESWAP"}))
    assert got.status == 57 or got.status < 0, got.log[-500:]
    assert "does not work" in got.found("CFG-004")[0].message


def test_snotel_gives_the_class_before_the_glacier(quick):
    """Snotel = TRUE is meant to give the cells of the stations the vegetation class Glacier.
    MainDHSVM.c:192-205 counts the classes from 0 and stores that number, which counts from 1
    everywhere else."""
    table = "".join(line.replace(" 2 ", " 3 ", 1) + "\n" for line in INPUT_TEMPLATE.split("\n")
                    if re.match(r"[A-Z][A-Za-z ]+ 2 ", line)).replace("Grass", "Glacier")
    text = INPUT_TEMPLATE.replace("[METEOROLOGY]", table + "[METEOROLOGY]")
    text = changed({(VEGETATION, "Number of Vegetation Types"): "3"}, text)

    def stations(cls: int) -> Callable[[Path], None]:
        def prepare(work: Path) -> None:
            path = work / "input" / "veg.bin"
            veg = np.fromfile(path, dtype="u1").reshape(NROWS, NCOLS)
            for cell in STATIONS.values():
                veg[cell] = cls
            veg.tofile(path)
        return prepare

    base, grass = quick(text), quick(text, stations(2))
    got = quick(changed({(OPTIONS, "Snotel"): "TRUE"}, text))
    assert base.ended and grass.ended and got.ended
    assert got.log.count("setting to glacier type (assumed bare class): 2") == len(STATIONS)
    assert got.files != base.files
    [f] = got.found("CFG-004")
    assert f.message.endswith("DHSVM counts from 0 there, and gives them class 2 (Grass)")
    # the leaf area stays that of the class on the map, and the rest is that of class 2
    lai = "Understory Monthly LAI"
    same = changed({(VEGETATION, f"{lai} 2"): DhsvmConfig(text).get(VEGETATION, f"{lai} 1")}, text)
    assert "class 2 (Grass)" in quick(changed({(OPTIONS, "Snotel"): "TRUE"}, same)).found(
        "CFG-004")[0].message


# ------------------------------------------------------------------ CFG-005: numbers
@pytest.mark.parametrize(("entries", "status", "message", "words"), [
    ({(AREA, "Coordinate System"): ""}, 51, "COORDINATE SYSTEM", "is missing or empty"),
    ({(AREA, "Extreme North"): "x"}, 51, "EXTREME NORTH", "'x' is not a number"),
    ({(AREA, "Number of Rows"): "16.0"}, 51, "NUMBER OF ROWS", "'16.0' is not an integer"),
    ({(AREA, "Number of Rows"): "-16"}, 1, "Cannot allocate enough memory", "no such grid"),
    ({(OPTIONS, "Extent"): "POINT"}, 51, "POINT NORTH",
     "Point North and Point East are missing or empty"),
    ({(OPTIONS, "Extent"): "POINT", (AREA, "Point North"): "6000000",
      (AREA, "Point East"): "500195"}, CRASH, "", "does not lie on the grid"),
    ({(CONSTANTS, "Rain Threshold"): ""}, 51, "RAIN THRESHOLD", "Rain Threshold is missing"),
    ({(CONSTANTS, "Snow LAI Multiplier"): "none"}, 51, "SNOW LAI MULTIPLIER", "is not a number"),
    ({(CONSTANTS, "Outside Basin Value"): "0.0"}, 51, "OUTSIDE BASIN VALUE", "not an integer"),
    ({(OPTIONS, "Snow Sliding"): "TRUE"}, 51, "SNOWSLIDE PARAMETER1",
     "Snowslide Parameter1 and Snowslide Parameter2 are missing"),
    ({(OPTIONS, "Canopy Gapping"): "TRUE", (OPTIONS, "Variable Light Transmittance"): "TRUE"}, 51,
     "GAP WIND ADJ FACTOR", "is missing or empty"),
    ({(OPTIONS, "Canopy Gapping"): "TRUE", (OPTIONS, "Variable Light Transmittance"): "TRUE",
      (CONSTANTS, "Gap Wind Adj Factor"): "1.5"}, CRASH, "", "for which it has no text"),
])
def test_numbers_that_dhsvm_does_not_accept(quick, entries, status, message, words):
    got = quick(changed(entries))
    stops(got, status, message)
    assert any(words in f.message for f in got.found("CFG-005")), \
        [f.message for f in got.found("CFG-005")]


@pytest.mark.parametrize(("entry", "value", "status", "words"), [
    ("Rain LAI Multiplier", "0", 0, "DHSVM divides by the water"),
    ("Snow Roughness", "-0.01", 0, "logarithmic wind profile"),
    ("Snow Water Capacity", "3", 0, "A percentage?"),
    ("Albedo Melting Min", "50", 0, "A percentage?"),
    ("Fresh Snow Albedo", "90", 0, "A percentage?"),
    ("Albedo Accumulation Min", "70", 0, "A percentage?"),
    ("Max Surface Snow Layer Depth", "0", 47, "stops at the first snow"),
])
def test_impossible_constants(quick, entry, value, status, words):
    """In cold weather, with snow on the ground. DHSVM accepts all of them."""
    base = quick(prepare=COLD)
    got = quick(changed({(CONSTANTS, entry): value}), COLD)
    assert got.status == status and got.files != base.files, got.log[-500:]
    assert any(words in f.message and f.severity == Severity.ERROR for f in got.found("CFG-005"))


@pytest.mark.parametrize(("value", "status"), [("-9998", 0), ("-9999", 88), ("nan", 88)])
def test_a_multiplier_that_dhsvm_takes_for_none(quick, value, status):
    """-9999 is its own mark for a multiplier that is a map."""
    got = quick(changed({(CONSTANTS, "Precipitation Multiplier Map"): value}))
    assert got.status == status and got.ended == (status == 0)
    assert ("No valid input of precipitation multiplier" in got.log) == (status == 88)
    [f] = got.found("MET-003")
    assert (f.severity, f.level) == (Severity.ERROR, "L0" if status else "L1")


def at_the_end(got: Got, column: str) -> float:
    """The number of a column of Aggregated.Values in the last step. The heading names three
    layers for NetShort and for LongIn. Each has room for two (ExecDump.c:1223-1226, 1295-1301;
    data.h:281-282), and as wader builds DHSVM the rows have two. So Tair, the last column, stands
    under the name of another one if the canopy has two layers."""
    head, *rows = [line.split() for line in got.files["Aggregated.Values"].decode().splitlines()]
    assert head[-1] == "Tair" and len(head) == len(rows[0]) + 2
    k = -1 if column == "Tair" else head.index(column)
    assert k <= head.index("NetShort.Story2")
    return float(rows[STEPS - 1][k])


def upper_rows(key: str, usual: float, value: float, rows: int = 6) -> tuple[Entries, Callable]:
    """A constant as a map with another value in the upper rows: entries, and how to write it."""
    def prepare(work: Path) -> None:
        cells = np.full((NROWS, NCOLS), usual, "<f4")
        cells[:rows] = value
        cells.tofile(work / "input" / "constant.bin")
    return {(CONSTANTS, key): "input/constant.bin"}, prepare


def test_a_multiplier_map_counts_in_each_cell(quick):
    """A mark for missing data gives a cell no precipitation, unless it is the lowest one."""
    flat = {(CONSTANTS, "Precipitation Lapse Rate"): "0"}
    entries, prepare = upper_rows("Precipitation Multiplier Map", 0, -9999)
    base, got = quick(changed(flat)), quick(changed(flat | entries), prepare)
    assert base.ended and got.ended
    [f] = got.found("MET-003")
    dry = f.values["share"]
    assert dry == pytest.approx((6 * NCOLS - 2) / (CELLS - 4)) and f"leaves {dry:.1%}" in f.message
    assert got.balance("Precip/Inflow") == pytest.approx(
        (1 - dry) * base.balance("Precip/Inflow"), rel=0.01)


@pytest.mark.parametrize(("key", "usual"), [("Snow Threshold", 0.5), ("Rain Threshold", -0.5)])
def test_a_threshold_map_counts_in_each_cell(quick, key, usual):
    """In cold weather. With a Snow Threshold of -9999 a cell has no snow. A Rain Threshold of -9999
    makes about a thousandth of its precipitation snow, and here that does not last."""
    entries, prepare = upper_rows(key, usual, -9999)

    def cold(work: Path) -> None:
        COLD(work)
        prepare(work)

    base, got = quick(prepare=COLD), quick(changed(entries), cold)
    assert base.ended and got.ended
    [f] = got.found("MET-003")
    assert (f.severity, f.level) == (Severity.ERROR, "L1") and f.values == {"n_cells": 70}
    assert at_the_end(got, "Swq") == pytest.approx(0.5 * at_the_end(base, "Swq"), rel=0.01)


def test_two_constants_have_no_effect(quick):
    """Snow LAI Multiplier is read into a variable that nothing uses, and Ground Roughness is for
    cells without an understory."""
    base = quick(prepare=COLD)
    got = quick(changed({(CONSTANTS, "Snow LAI Multiplier"): "0.5",
                         (CONSTANTS, "Ground Roughness"): "0.0001"}), COLD)
    assert got.ended and got.files == base.files
    got = quick(changed({(CONSTANTS, "Ground Roughness"): "0"}))
    assert got.ended and not got.found("CFG-005")
    [r] = [r for r in got.report.results if r.rule.id == "DHSVM-CFG-005"]
    assert "All cells of the basin have an understory" in r.findings[0].message


def test_an_outside_value_that_the_mask_does_not_hold(quick):
    """DHSVM then computes the corners of the grid too."""
    base, got = quick(), quick(changed({(CONSTANTS, "Outside Basin Value"): "255"}))
    assert got.ended and got.files != base.files
    [f] = got.found("CFG-005")
    assert "does not occur in the basin mask, which holds 0, 1" in f.message
    # the last 8 bits count
    assert quick(changed({(CONSTANTS, "Outside Basin Value"): "256"})).files == base.files


def test_a_basin_cell_without_an_elevation(quick):
    """With -9999 in one basin cell, 9,999 m and more below the others, DHSVM runs, with the
    temperature that the lapse rate gives there. With nan it stops and does not name the DEM."""
    def dem(value: float) -> Callable[[Path], None]:
        def prepare(work: Path) -> None:
            path = work / "input" / "dem.bin"
            cells = np.fromfile(path, "<f4").reshape(NROWS, NCOLS)
            cells[6, 2] = value
            cells.tofile(path)
        return prepare

    base, got = quick(), quick(prepare=dem(-9999))
    assert got.ended and got.log.lower().count("warning") == base.log.lower().count("warning")
    [f] = got.found("MET-003")
    assert (f.severity, f.level) == (Severity.ERROR, "L1") and "the DEM holds -9,999" in f.message
    warmer = 0.0065 * (synthetic_dem()[6, 2] + 9999) / (CELLS - 4)  # the mean of the basin
    assert at_the_end(got, "Tair") - at_the_end(base, "Tair") == pytest.approx(warmer, rel=0.01)
    got = quick(prepare=dem(math.nan))
    stops(got, 47, "Table index out of bounds")
    [f] = got.found("MET-003")
    assert (f.severity, f.level) == (Severity.ERROR, "L0") and "the DEM holds nan" in f.message


def test_a_mask_without_a_basin(quick):
    """DHSVM divides by the number of basin cells, 0, and ends as after a run that went well."""
    got = quick(prepare=lambda work: np.zeros(CELLS, "u1").tofile(work / "input" / "mask.bin"))
    assert got.ended and b"nan" in got.files["Mass.Final.Balance"]
    [f] = got.found("CFG-005")
    assert (f.severity, f.level) == (Severity.ERROR, "L1") and "there is no basin" in f.message
    # the rules that look at basin cells have nothing to say, and none of them fails to run
    assert not [r for r in got.report.results if r.outcome == Outcome.ERROR]
    skipped = {r.rule.id for r in got.report.results if "DHSVM-CFG-005" in r.summary}
    assert skipped == {"DHSVM-MET-003", "DHSVM-NET-006", "DHSVM-SOIL-003"}


@pytest.mark.parametrize(("latitude", "longitude", "light"), [
    ("45.155", "-122.998", True),
    ("-122.998", "45.155", False),  # the wrong way round
    ("45.155", "500195", False),  # in metres
    ("90", "-122.998", False),  # where the sun does not rise in October
])
def test_a_place_that_is_not_on_the_earth(quick, latitude, longitude, light):
    """DHSVM runs whatever the place of its sun is."""
    got = quick(changed({(AREA, "Center Latitude"): latitude,
                         (AREA, "Center Longitude"): longitude}))
    head, *rows = [line.split() for line in got.files["Aggregated.Values"].decode().splitlines()]
    columns = [head.index(f"NetShort.Story{k}") for k in (1, 2)]
    assert got.ended and len(rows) == STEPS + 1
    assert any(float(row[k]) > 0 for row in rows for k in columns) == light
    assert [f.level for f in got.found("CFG-001")] == ([] if light else ["L1"])


# ------------------------------------------------------------------ STA-001: states for more layers
CANOPY = {"rain": (0, 0.0005), "snow": (0, 0.005), "storage": (0, 0.0005)}  # m; what can be there
GROUND = {"water": (0.2, 0.35), "water below": (0.25, 0.35), "surface temperature": (0, 5),
          "temperature": (0, 5), "heat": (0, 0), "surface water": (0, 0.002)}


@pytest.mark.parametrize(("kind", "layers", "written"), [("Interception", 2, 3),
                                                         ("Interception", 2, 4), ("Soil", 3, 4),
                                                         ("Soil", 3, 5)])
def test_a_state_that_is_written_for_more_layers(quick, kind, layers, written):
    """Where the rule reports only a warning, DHSVM gives the same output as with a state of the
    right size. Each variable has one number in all cells."""
    order = (["rain", "snow", "storage*"] if kind == "Interception" else
             ["water", "water below*", "surface temperature*", "temperature", "heat*",
              "surface water*"])  # * once, the others for each layer
    values = CANOPY if kind == "Interception" else GROUND

    def state(numbers: dict, n: int) -> Callable[[Path], None]:
        """The state for ``n`` layers of a file that has these numbers."""
        sets = [numbers[v.strip("*"), k] for v in order for k in range(1 if "*" in v else n)]

        def prepare(work: Path) -> None:
            np.repeat(np.array(sets, "<f4"), CELLS).tofile(
                work / "state" / f"{kind}.State.10.01.1970.00.00.00.bin")
        return prepare

    rng = random.Random(4)
    seen = set()
    for trial in range(12):
        # in every other trial few variables differ, so that some files hold the same numbers
        numbers = {(v.strip("*"), k): (rng.uniform if trial % 2 else lambda low, high: rng.choice(
            [low] * 9 + [high]))(*values[v.strip("*")]) for v in order for k in range(written)}
        if kind == "Interception" and trial % 4 == 0:
            numbers = dict.fromkeys(numbers, 0.0)
        got, right = quick(prepare=state(numbers, written)), quick(prepare=state(numbers, layers))
        [f] = got.found("STA-001")
        assert got.ended and right.ended and not right.found("STA-001")
        seen.add((f.severity, got.files == right.files))
    assert (Severity.WARNING, False) not in seen and (Severity.ERROR, False) in seen
    assert kind == "Soil" or (Severity.WARNING, True) in seen


# ------------------------------------------------------------------ VEG-007: canopy gaps
def test_a_canopy_gap_needs_an_overstory(quick):
    """DHSVM drops the gap of a cell whose vegetation has none, and does not say so."""
    def prepare(diameter: float, first: int = 1) -> Callable[[Path], None]:
        def write(work: Path) -> None:
            COLD(work)
            open_the_canopy(work, diameter)
            gaps = np.fromfile(work / "input" / "gap.bin", "<f4").reshape(NROWS, NCOLS)
            gaps[:, :first] = 0
            gaps.tofile(work / "input" / "gap.bin")
            classes = np.ones((NROWS, NCOLS), "u1")
            classes[4:8, 1] = 2  # grass in the first of the three columns with a gap
            classes.tofile(work / "input" / "veg.bin")
        return write

    none, all_, forest = (quick(prepare=write) for write in (prepare(0), prepare(20),
                                                             prepare(20, first=2)))
    assert none.ended and all_.ended and all_.files == forest.files != none.files
    [r] = [r for r in all_.report.results if r.rule.id == "DHSVM-VEG-007"]
    assert r.metrics["without_overstory"] == 4 and r.metrics["cells_with_a_gap"] == 8


# ------------------------------------------------------------------ RUN-001: paths
@pytest.mark.parametrize(("entry", "room"), [("Output Directory", 78),
                                             ("Initial State Directory", 85)])
def test_the_room_for_a_path(quick, entry, room):
    """With one character more DHSVM writes beyond its text; as wader builds it, it crashes."""
    for length, fits in ((room, True), (room + 1, False)):
        name = "o" * (length - 1)

        def prepare(work: Path, name=name) -> None:
            (work / ("output" if entry[0] == "O" else "state")).rename(work / name)
            (work / "output").mkdir(exist_ok=True)

        got = quick(changed({(OUT, entry): f"{name}/"}), prepare)
        assert got.ended == fits, (length, got.log[-300:])
        if fits:
            assert not got.found("RUN-001")
            continue
        assert got.status < 0 and "END OF MODEL RUN" not in got.log
        [f] = got.found("RUN-001")
        assert f"has {length} characters, and DHSVM has room for {room}" in f.message


# ------------------------------------------------------------------ RUN-003: a second run
def test_a_second_run_adds_to_the_saturation_extent(dhsvm_bin, short_tmp):
    path = make_synthetic_case(short_tmp)

    def run() -> dict[str, bytes]:
        got = subprocess.run([str(dhsvm_bin), path.name], cwd=short_tmp, capture_output=True)
        assert got.returncode == 0 and b"END OF MODEL RUN" in got.stdout
        return {p.name: p.read_bytes() for p in (short_tmp / "output").iterdir()}

    first, second = run(), run()
    extent = first.pop("saturation_extent.txt")
    assert second.pop("saturation_extent.txt") == 2 * extent and second == first
    assert extent.count(b"\n") == STEPS
    [r] = dhsvm.check(path, short_tmp, rules=["RUN-003"]).results
    assert f"has {2 * STEPS} lines of 2 earlier runs, from 10/01/1970-00 to 10/08/1970-00" in \
        r.findings[0].message


def test_a_saturation_extent_that_cannot_be_written(quick):
    """DHSVM stops after its first time step, with the exit status of a run that went well."""
    got = quick(prepare=lambda work: (work / "output" / "saturation_extent.txt").mkdir())
    stops(got, 0, "Cannot open saturation extent output file.")
    assert not got.ended
    [f] = got.found("RUN-003")
    assert (f.severity, f.level) == (Severity.ERROR, "L0") and "exit status 0" in f.message


# ------------------------------------------------------------------ RUN-004: what it writes
def test_the_variables_are_those_of_dhsvm(source):
    """The table of VarID.c, whose numbers with a 0 in front are octal, and the variables for which
    DumpMap has code."""
    text = (source / "VarID.c").read_text(errors="replace")
    table = text[text.index("varinfo[] = {"):text.index("ENDOFLIST,")]
    rows = re.findall(r'(\d{3}),\s*"([^"]+)",\s*"[^"]*",\s*"[^"]*",\s*"[^"]*",\s*"[^"]*",\s*NC_\w+,'
                      r"\s*(\w+),\s*(\w+),\s*(\w+)(?:,\s*(\d))?", table)
    dump = (source / "ExecDump.c").read_text(errors="replace")
    written = {int(n) for n in re.findall(r"case (\d+):", dump)}
    assert len(rows) == len(VARIABLES) == 74 and len(written) == 38
    for number, name, several, plants, soil, more in rows:
        v = VARIABLES[int(number, 8 if number[0] == "0" else 10)]
        assert (v.name, bool(v.layers)) == (name, several == "TRUE")
        assert (v.layers == "vegetation", v.layers == "soil") == (plants == "TRUE", soil == "TRUE")
        assert v.more == int(more or 0)
    assert {n for n, v in VARIABLES.items() if v.written} == written


def asked(**entries: object) -> Entries:
    """Entries of [OUTPUT]; an underscore is a blank."""
    return {(OUT, key.replace("_", " ")): str(value) for key, value in entries.items()}


def a_map(number: int, dates: list[str], layer: int = 1, i: int = 1) -> Entries:
    return asked(**{f"Map_Variable_{i}": number, f"Map_Layer_{i}": layer,
                    f"Number_of_Maps_{i}": len(dates),
                    **{f"Map_Date_{j}_{i}": d for j, d in enumerate(dates, 1)}})


def an_image(number: int, interval: object, start: str = "10/01/1970-00",
             end: str = "10/05/1970-00") -> Entries:
    return asked(Number_of_Image_Variables=1, Image_Variable_1=number, Image_Layer_1=1,
                 Image_Start_1=start, Image_End_1=end, Image_Interval_1=interval,
                 Image_Upper_Limit_1=1, Image_Lower_Limit_1=0)


def test_every_variable_as_a_map(quick):
    """All 74 at once: DHSVM writes the 37 that wader says it can, creates the other files empty,
    and stops for one."""
    second = "10/01/1970-03"
    numbers = [n for n in VARIABLES if n != 514]
    entries = asked(Number_of_Map_Variables=len(numbers))
    for i, n in enumerate(numbers, 1):
        entries |= a_map(n, [second], i=i)
    got = quick(changed(entries))
    assert got.ended
    for n in numbers:
        v = VARIABLES[n]
        file = f"Map.{'1.' * bool(v.layers)}{v.name}.bin"
        sets = 3 if n == 104 else 1  # one for each soil layer
        assert len(got.files[file]) == (4 * CELLS * sets if v.written else 0), file
    silent = [f for f in got.found("RUN-004") if "leaves it empty" in f.message]
    assert len(silent) == sum(not v.written for v in VARIABLES.values()) == 36
    got = quick(changed(asked(Number_of_Map_Variables=1) | a_map(514, [second])))
    stops(got, 67, "do not support plotting variable ID: 514")
    assert "needs Infiltration = DYNAMIC" in got.found("RUN-004")[0].message


@pytest.mark.parametrize(("entries", "status", "message", "words"), [
    (asked(Number_of_Map_Variables=1) | a_map(999, ["10/02/1970-00"]), 19, "Not a valid ID",
     "= 999 is none of DHSVM's variables"),
    (asked(Number_of_Map_Variables=1) | a_map(501, ["10/02/1970-00"], 4), 20, "Wrong layer number",
     "has the layers 1 to 3 here"),
    (asked(Number_of_Map_Variables=1) | a_map(404, []), 22, "Invalid number of single maps",
     "Number of Maps 1 = 0"),
    (asked(Number_of_Map_Variables=1) | a_map(404, ["1970-10-02"]), 51, "MAP DATE 1 1",
     "is not a date"),
    (asked(Number_of_Map_Variables=-1), 51, "NUMBER OF MAP VARIABLES", "is -1"),
    (an_image(404, 1), 24, "Invalid time interval", "is not a whole number of time steps"),
    (an_image(404, 3, "10/03/1970-00", "10/02/1970-00"), 25, "Invalid period",
     "lies before Image Start"),
    (asked(Number_of_Model_States=1), 51, "STATE DATE 1", "State Date 1 is missing or empty"),
    (asked(Number_of_Output_Pixels=1, North_Coordinate_1=5000240, East_Coordinate_1=500195,
           Name_1="a/b"), 3, "Cannot open file: output/Pixel.a/b", "has a '/' in it"),
    (asked(Number_of_Graphics=1, Graphics_ID_1=404), CRASH, "", "draws them on an X11 screen"),
])
def test_requests_on_which_dhsvm_stops(quick, entries, status, message, words):
    got = quick(changed(entries))
    stops(got, status, message)
    assert any(words in f.message for f in got.found("RUN-004")), \
        [f.message for f in got.found("RUN-004")]


def state(date: datetime) -> str:
    return f"Soil.State.{date:%m.%d.%Y.%H.%M.%S}.bin"


def test_which_states_dhsvm_writes(quick):
    """One for each start of a step, and one more after the last step; none for another date."""
    end = START + timedelta(hours=3 * STEPS)
    good = [START, START + timedelta(hours=27), end - timedelta(hours=3), end]
    bad = [START - timedelta(hours=3), START + timedelta(hours=4), end + timedelta(hours=3)]
    dates = [f"{d:%m/%d/%Y-%H}" for d in good + bad]
    got = quick(changed(asked(Number_of_Model_States=len(dates), **{
        f"State_Date_{i}": d for i, d in enumerate(dates, 1)})))
    assert got.ended
    assert {n for n in got.files if n.startswith("Soil.State")} == {state(d) for d in good}
    said = [f.message for f in got.found("RUN-004")]
    assert len(said) == 3 and all("DHSVM never writes this state" in m for m in said)
    assert any(m.endswith("is 10/08/1970-03, one step after Model End") for m in said)


def test_a_state_is_that_of_the_end_of_its_step(quick):
    """The state with the date of a step holds what the step leaves behind, so it belongs to the
    start of the next. That after the last step has the right date."""
    date = "10/02/1970-03"
    ask = asked(Number_of_Model_States=1, State_Date_1=date)
    whole = quick(changed(ask))  # goes on after this date
    ends = quick(changed(ask | {(TIME, "Model End"): "10/02/1970-00"}))  # one step before it
    later = quick(changed(ask | {(TIME, "Model End"): date}))
    name = state(datetime(1970, 10, 2, 3))
    assert whole.files[name] == later.files[name] != ends.files[name]


@pytest.mark.parametrize(("step", "interval", "n"), [
    (3, 3, 33), (6, 6, 17), (1, 24, 5),  # as many as the INPUT asks for
    (1, 1, 5), (1, 2, 5), (0.5, 1, 5), (8, 8, 5),  # not a binary fraction of a day
    (3, 9, 9), (3, 36, 1), (3, 48, 1)])  # not a whole number in a day
def test_how_many_images_dhsvm_writes(quick, step, interval, n):
    """Images of four days."""
    def records(work: Path) -> None:
        for name in STATIONS:
            write_records(work / "input" / f"{name.lower()}.txt", forcing_records(8, step))

    got = quick(changed(an_image(404, interval) | {(TIME, "Time Step"): str(step)}), records)
    assert got.ended and len(got.files["Image.Snow.Swq.bin"]) == n * CELLS
    end = datetime(1970, 10, 5)
    steps = Steps(START, round(3600 * step), round(168 / step) + 1)
    want = int(96 / interval) + 1
    assert images(steps, START, end, round(3600 * interval)) == (want, n)
    said = [f.message for f in got.found("RUN-004")]
    assert not said if n == want else f"writes {n} of the {want} images" in said[0]


def test_pixels(quick):
    def place(row: float, col: float) -> tuple[float, float]:
        return 5000480 - (row + 0.5) * CELL, 500000 + (col + 0.5) * CELL

    def pixels(*places: tuple[str, float, float]) -> Entries:
        e = asked(Number_of_Output_Pixels=len(places))
        for i, (name, row, col) in enumerate(places, 1):
            north, east = place(row, col)
            e |= asked(**{f"Name_{i}": name, f"North_Coordinate_{i}": north,
                          f"East_Coordinate_{i}": east})
        return e

    got = quick(changed(pixels(("hill", 3, 3), ("corner", 0, 0), ("far", -9, 2))))
    assert got.ended and "Pixel.hill" in got.files and "Pixel.corner" not in got.files
    assert "Ignoring dump command for pixel named corner" in got.log
    [f] = got.found("RUN-004")
    assert "[OUTPUT] pixels 2 (corner), 3 (far) lie outside the basin" in f.message
    alone = quick(changed(pixels(("hill", 3, 3)))).files["Pixel.hill"]
    assert got.files["Pixel.hill"] == alone
    # two pixels of one name share a file, and one writes over the other
    got = quick(changed(pixels(("hill", 3, 3), ("hill", 12, 6))))
    assert got.ended and len(got.files["Pixel.hill"]) < 1.5 * len(alone)
    assert "have the same name, 'hill'" in got.found("RUN-004")[0].message


# ------------------------------------------------------------------ Chiwawa
@pytest.fixture(scope="module")
def case(chiwawa_input, chiwawa_workdir) -> DhsvmCase:
    return DhsvmCase(chiwawa_input, chiwawa_workdir)


@pytest.fixture(scope="module")
def base(chiwawa_input, dhsvm_bin) -> dict:
    got = run_any(chiwawa_input, "pytest-input", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    return got


INPUT_STOPS = {  # mutation -> exit status and message; None: a crash
    "option-in-lower-case": (51, "Key not found or invalid entry: EXTENT"),
    "gaps-without-light": (71, "(null) CANOPY GAPPING"),
    "outside-value-not-in-mask": (255, "Soil depth is -9999.000000"),
    "long-output-path": (None, ""),
}


@pytest.mark.case_data
@pytest.mark.parametrize("mutation", sorted(INPUT_MUTATIONS))
def test_dhsvm_and_the_mutants_of_the_input(mutation, case, base, dhsvm_bin, short_tmp):
    path = case.config.with_value(TIME, "Model End", "10/03/1970-00").write(short_tmp / "INPUT")
    mutated, _ = mutate_case(DhsvmCase(path, case.workdir), mutation, short_tmp / "m")
    keep = mutation in ("long-output-path", "used-output-directory")
    got = run_any(mutated, f"pytest-{mutation}", dhsvm_bin, keep_output=keep)
    if mutation in INPUT_STOPS:
        status, message = INPUT_STOPS[mutation]
        assert (got["exit_code"] < 0 if status is None else got["exit_code"] == status)
        assert message in got["log"] and "END OF MODEL RUN" not in got["log"]
        return
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"], got["log"][-1000:]
    assert got["warning_lines"] == base["warning_lines"]
    if mutation in ("misspelt-entry", "entry-in-wrong-section"):
        assert "Using 8 neighbors" in base["log"] and "Using 4 neighbors" in got["log"]
        four = run_any(variant(case, short_tmp / "4", values={(OPTIONS, "Routing Neighbors"): "4"}),
                       "pytest-four", dhsvm_bin)
        assert got["outputs"] == four["outputs"] != base["outputs"]
    elif mutation == "albedo-in-percent":
        assert got["outputs"] != base["outputs"]
    elif mutation == "used-output-directory":
        text = (short_tmp / "m" / "used" / "saturation_extent.txt").read_text()
        assert text.count("10.01.1970-00:00:00") == 2 and len(text.splitlines()) == 2 + 17
    elif mutation == "state-off-the-steps":
        assert got["outputs"] == base["outputs"]  # no file more, and none that is different
    else:
        assert mutation == "map-that-stays-empty"
        assert "Dumping Maps at 10/01/1970-03:00:00" in got["log"]
        assert got["outputs"].pop("Map.Soil.Runoff.bin") == b""
        assert got["outputs"] == base["outputs"]


@pytest.mark.case_data
def test_an_entry_of_an_older_dhsvm_has_no_effect(case, dhsvm_bin, short_tmp):
    """Precipitation Multiplier, which Chiwawa's INPUT still has, is Precipitation Multiplier Map
    now. The rule finds the first, and the second changes the weather."""
    old, new = (CONSTANTS, "Precipitation Multiplier"), (CONSTANTS, "Precipitation Multiplier Map")
    assert case.config.get(*old) == "0.00015" and case.config.entry(*new) is None
    configs = {"as-it-is": case.config, "without-it": case.config.without(*old),
               "read": case.config.with_entry(*new, "0.00015")}
    got = {}
    for name, config in configs.items():  # it rains on the fourth day
        path = config.write(short_tmp / f"INPUT.{name}")
        got[name] = run_any(path, f"pytest-multiplier-{name}", dhsvm_bin, end="10/05/1970-00")
        assert got[name]["exit_code"] == 0
    assert got["as-it-is"]["outputs"] == got["without-it"]["outputs"] != got["read"]["outputs"]


@pytest.mark.case_data
def test_images_beside_their_memory(case, dhsvm_bin, short_tmp):
    """An image of variable 102 writes four bytes for each cell outside the basin into a memory of
    one byte for each cell (ExecDump.c:250). It ends well here, by chance."""
    entries = an_image(102, 3, end="10/01/1970-03")
    config = case.config
    for (section, key), value in entries.items():
        config = config.with_entry(section, key, value)
    got = run_any(config.write(short_tmp / "INPUT"), "pytest-image-102", dhsvm_bin,
                  end="10/01/1970-03")
    if got["exit_code"] == 0:
        assert len(got["outputs"]["Image.1.Evap.EPot.bin"]) == 2 * 425 * 300
    else:
        assert got["exit_code"] < 0
