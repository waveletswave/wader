"""The rule on [OPTIONS], and on the entries and files that an option needs (DHSVM-CFG-004).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

from collections.abc import Iterator

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    InputProblem,
    NotApplicable,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_float, c_int, scan_date
from wader.models.dhsvm.entries import title
from wader.models.dhsvm.io import MapReadError, read_bin_map
from wader.models.dhsvm.maps import U2
from wader.models.dhsvm.rules.table import EXIT_51, joined, missing, text

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_input.py::"
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"

# ------------------------------------------------------------------ CFG-004
CFG_004 = RuleInfo(
    id="DHSVM-CFG-004",
    title="DHSVM knows the value of every option, and the options go together",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM needs all its options, compares the beginning of each with words in capital "
        "letters, and stops at the first that it does not know (L0). Some options need others, or "
        "entries and files besides. And some do not work in this version whatever the setup is: "
        "maps with swapped bytes, a road network, and Snotel = TRUE, which gives the stations "
        "another vegetation class than it says. A unit hydrograph works only if its time steps "
        "are seconds. The rule lists all of these at once. Of the weather from MM5, radar or a "
        "wind model it looks only at the entries, not at the files."
    ),
    evidence=(
        Evidence(
            "InitConstants compares each option with strncmp and calls ReportError(name, 51) if no "
            "word fits. Only Routing Neighbors (4), Precipitation Separation and Snow Statistics "
            "(FALSE) have a default. It then tests MM5 with PRISM, the riparian shading and the "
            "canopy gaps, and asks for the paths of the PRISM and the shading maps.",
            Status.VERIFIED_SOURCE,
            SRC + "InitConstants.c:68-102, 142-452",
        ),
        Evidence(
            "Each of these stops as this rule says: with exit status 51, 54, 56, 62, 71 or 255 for "
            "the options, 3 or 5 for the files, or a crash. Text after the known word does not "
            "matter: Format = BINARY gives the same output as BIN.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_options_that_dhsvm_does_not_accept, "
                   "::test_only_the_beginning_of_an_option_counts (2026-12-27)",
        ),
        Evidence(
            "ReportError has texts for 70 errors. Error 71, canopy gaps without the variable light "
            "transmittance, prints '(null)'.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "ReportError.c:23-101; InitConstants.c:364-367; "
            + RUNS + "test_dhsvm_and_the_mutants_of_the_input[gaps-without-light] (2026-12-27)",
        ),
        Evidence(
            "byte_swap_long takes the 4-byte numbers of a map for C longs, which have 8 bytes on "
            "64-bit Linux and macOS, so it reads and writes as much again beyond the map: Chiwawa "
            "crashes. InitTopoMap then has a branch for BIN and for NETCDF only, and calls "
            "ReportError(..., 57).",
            Status.VERIFIED_EXPERIMENT,
            SRC + "FileIOBin.c:88-131, 221-231; InitTerrainMaps.c:97-113; "
            + RUNS + "test_maps_with_swapped_bytes_do_not_work; Chiwawa with AddressSanitizer by "
            "hand (2026-12-27)",
        ),
        Evidence(
            "InitChannel keeps the result of a comparison in the place of the table of the road "
            "classes, so every road segment fails to find its class. It reads roads if Road Class "
            "File does not begin with 'none', and looks at nothing else.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "DHSVMChannel.c:103-124; "
            "tests/test_dhsvm_runs.py::test_road_network_cannot_be_read (2026-11-10)",
        ),
        Evidence(
            "With Snotel = TRUE main looks for the class Glacier with an index from 0 and stores "
            "that as the class of the cells, which count from 1. The stations get the class before "
            "it: Chiwawa with three classes has the same output as with class 2 on the map at its "
            "stations, and not as with class 3, the glacier.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MainDHSVM.c:181-208; "
            + RUNS + "test_snotel_gives_the_class_before_the_glacier; Chiwawa by hand (2026-12-27)",
        ),
        Evidence(
            "The entries Travel Time File and Unit Hydrograph File have NULL as their default, "
            "which GetInitString copies with strncpy: without them DHSVM crashes.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitUnitHydrograph.c:60-75; GetInit.c:65-73; "
            + RUNS + "test_options_that_dhsvm_does_not_accept (2026-12-27)",
        ),
        Evidence(
            "RouteSurface moves the unit hydrograph by as many of its steps as a time step has "
            "seconds, although VarID.c has hours for the travel time. A wave that ends before that "
            "is read and written beyond its memory: with time steps of three hours DHSVM runs if "
            "the last wave ends at 10799 or later, and crashes if it ends at 23.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "RouteSurface.c:117-150; InitUnitHydrograph.c:92-131; VarID.c:64-66; "
            + RUNS + "test_a_unit_hydrograph_counts_in_seconds; with AddressSanitizer by hand "
            "(2026-12-27)",
        ),
        Evidence(
            "On 3,500 random sets of options DHSVM stopped or crashed 2,901 times, always where a "
            "rule of wader reports it. It ran to its end 599 times, and no rule said of any of "
            "these that it stops.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("option-in-lower-case", "gaps-without-light"),
)

# How DHSVM's values begin (InitConstants.c:142-450). It compares capital letters, and nothing
# after them: BINARY is BIN, and true is not TRUE.
_VALUES: dict[str, tuple[tuple[str, ...], str]] = {
    "FORMAT": (("BIN", "NET", "BYT"), "BIN, NETCDF or BYTESWAP"),
    "EXTENT": (("POINT", "BASIN"), "BASIN or POINT"),
    "GRADIENT": (("TOPO", "WATER"), "TOPOGRAPHY or WATERTABLE"),
    "INTERPOLATION": (("INVDIST", "NEAREST", "VARCRESS"), "INVDIST, NEAREST or VARCRESS"),
    "FLOW ROUTING": (("NETWORK", "UNIT"), "NETWORK or UNIT_HYDROGRAPH"),
    "INFILTRATION": (("STATIC", "DYNAMIC"), "STATIC or DYNAMIC"),
    "CANOPY RADIATION ATTENUATION MODE": (("FIX", "VAR"), "FIXED or VARIABLE"),
    "TEMPERATURE LAPSE RATE": (("CONSTANT", "VARIABLE"), "CONSTANT or VARIABLE"),
    "PRECIPITATION SOURCE": (("RADAR", "STATION"), "STATION or RADAR"),
    "WIND SOURCE": (("MODEL", "STATION"), "STATION or MODEL"),
    "PRECIPITATION LAPSE RATE": (("CONSTANT", "MAP", "VARIABLE"), "CONSTANT, MAP or VARIABLE"),
} | {key: (("TRUE", "FALSE"), "TRUE or FALSE") for key in (
    "SENSIBLE HEAT FLUX", "MM5", "QPF", "PRISM", "GRIDDED MET DATA", "SHADING", "SNOTEL",
    "STREAM TEMPERATURE", "RIPARIAN SHADING", "VARIABLE LIGHT TRANSMITTANCE", "CANOPY GAPPING",
    "SNOW SLIDING", "SNOW STATISTICS", "PRECIPITATION SEPARATION", "OUTSIDE", "RHOVERRIDE")}
_DEFAULTED = ("SNOW STATISTICS", "PRECIPITATION SEPARATION")  # FALSE without the entry
_NOT_IN_A_POINT = ("GRADIENT", "FLOW ROUTING")  # InitConstants.c:181, 213
_NOT_WITH_MM5 = ("PRECIPITATION SOURCE", "WIND SOURCE", "PRECIPITATION LAPSE RATE")  # :416


def _finding(message: str, entry: str, level: str = "L0",
             severity: Severity = Severity.ERROR) -> Finding:
    return Finding(CFG_004.id, severity, message, where={"entry": entry}, level=level)


def _values(case: DhsvmCase) -> Iterator[Finding]:
    """Options that DHSVM does not find or does not know."""
    point, mm5 = case.option("Extent")[:5] == "POINT", case.flag("MM5")
    for key, (begins, wanted) in _VALUES.items():
        entry, value = case.config.entry("OPTIONS", key), case.option(key)
        if (key in _DEFAULTED and entry is None or point and key in _NOT_IN_A_POINT
                or mm5 and key in _NOT_WITH_MM5):
            continue
        if not value:
            yield missing(CFG_004.id, "OPTIONS", key)
        elif not value.startswith(begins):
            capital = " in capital letters" if value.upper().startswith(begins) else ""
            yield _finding(f"[OPTIONS] {title(key)} = {value!r} is not {wanted}{capital}; "
                           f"{EXIT_51}", title(key))


def _neighbours(case: DhsvmCase) -> Iterator[Finding]:
    entry = case.config.entry("OPTIONS", "Routing Neighbors")
    if entry is None:
        yield _finding(
            "[OPTIONS] has no Routing Neighbors, and DHSVM takes 4: water runs from a cell to its "
            "neighbours in the north, east, south and west, but not across a corner",
            "Routing Neighbors", "L1", Severity.INFO)
    elif c_int(entry.value) not in (4, 8):
        yield _finding(f"[OPTIONS] Routing Neighbors = {entry.value!r} is not 4 or 8; {EXIT_51}",
                       "Routing Neighbors")


def _paths(case: DhsvmCase) -> Iterator[Finding]:
    """Paths that an option asks for."""
    for option, keys in (("Shading", ("Shading data path", "Shading data extension",
                                      "Skyview data path")),
                         ("PRISM", ("PRISM data path", "PRISM data extension"))):
        for key in keys if case.flag(option) else ():
            if not case.option(key):
                yield missing(CFG_004.id, "OPTIONS", key.upper(),
                               f", and {title(option.upper())} = TRUE needs that")


def _together(case: DhsvmCase) -> Iterator[Finding]:
    """Options that exclude each other, or that this version of DHSVM cannot do."""
    on = case.flag
    if case.option("Format")[:3] == "NET":
        yield _finding(
            "[OPTIONS] Format = NETCDF works only in a DHSVM that was built with NetCDF. As wader "
            "builds it, DHSVM stops ('HAVE_NETCDF undefined during build, cannot read NetCDF "
            "format', exit 56)", "Format", severity=Severity.WARNING)
    elif case.option("Format")[:3] == "BYT":
        yield _finding(
            "[OPTIONS] Format = BYTESWAP does not work in this version of DHSVM. On a 64-bit "
            "system it turns 8 bytes at a time instead of 4, reads beyond the DEM and crashes. If "
            "it does not, it stops because it has no use for a map in this format ('NETCDF "
            "error', exit 57)", "Format", "L1")
    if on("MM5") and on("PRISM") and not on("QPF"):
        yield _finding("[OPTIONS] PRISM = TRUE goes with MM5 = TRUE only if QPF = TRUE; "
                       f"{EXIT_51}", "PRISM")
    if on("Riparian Shading") and not on("Stream Temperature"):
        yield _finding(
            "[OPTIONS] Riparian Shading = TRUE needs Stream Temperature = TRUE; DHSVM stops "
            "('Stream temp module must be turned on to allow canopy shading options', exit 255)",
            "Riparian Shading")
    if on("Canopy Gapping") and not on("Variable Light Transmittance"):
        yield _finding(
            "[OPTIONS] Canopy Gapping = TRUE needs Variable Light Transmittance = TRUE; DHSVM "
            "stops, and says '(null) CANOPY GAPPING', because it has no text for this error "
            "(exit 71)", "Canopy Gapping")
    if not on("MM5") and case.option("Precipitation lapse rate")[:3] == "MAP":
        try:
            stations = len(case.forcing.used)
        except (InputProblem, NotApplicable):
            stations = 0
        if stations > 1:
            yield _finding(
                "[OPTIONS] Precipitation Lapse Rate = MAP is for one station, and DHSVM has "
                f"{stations}; it stops ('Cannot use precipitation lapse rate map if there is more "
                "than one met station', exit 54)", "Precipitation Lapse Rate")
        if not text(case.config, "METEOROLOGY", "Precipitation Lapse Rate Map"):
            yield missing(CFG_004.id, "METEOROLOGY", "PRECIPITATION LAPSE RATE MAP",
                           ", and Precipitation Lapse Rate = MAP needs that")


# Entries of [METEOROLOGY] that other sources of weather need, and how DHSVM reads them
_WEATHER = {
    "MM5": ("MM5 = TRUE", {  # InitMetSources.c:426-443, 452-580
        "MM5 START": scan_date, "MM5 TEMPERATURE FILE": str, "MM5 TERRAIN FILE": str,
        "MM5 HUMIDITY FILE": str, "MM5 WIND SPEED FILE": str, "MM5 SHORTWAVE FILE": str,
        "MM5 LONGWAVE FILE": str, "MM5 PRECIPITATION FILE": str, "MM5 ROWS": c_int,
        "MM5 COLS": c_int, "MM5 EXTREME NORTH": c_float, "MM5 EXTREME WEST": c_float,
        "MM5 DY": c_float}),
    "RADAR": ("Precipitation Source = RADAR", {  # :658-664, 673-700
        "RADAR START": scan_date, "RADAR FILE": str, "RADAR EXTREME NORTH": c_float,
        "RADAR EXTREME WEST": c_float, "RADAR NUMBER OF ROWS": c_int,
        "RADAR NUMBER OF COLUMNS": c_int, "RADAR GRID SPACING": c_float}),
    "MODEL": ("Wind Source = MODEL", {  # :738-742, 750-759
        "NUMBER OF WIND MAPS": c_int, "WIND FILE BASENAME": str, "WIND MAP MET STATION": c_int}),
}


def _weather(case: DhsvmCase) -> Iterator[Finding]:
    """Entries on weather that does not come from stations. wader reads none of its files."""
    mm5 = case.flag("MM5")
    wanted = {"MM5": mm5}
    if not mm5:  # with MM5 both sources are fixed (InitConstants.c:416-424)
        wanted |= {"RADAR": case.option("Precipitation Source")[:5] == "RADAR",
                   "MODEL": case.option("Wind Source")[:5] == "MODEL"}
    for source in (name for name, on in wanted.items() if on):
        option, entries = _WEATHER[source]
        bad = [title(key) for key, read in entries.items()
               if not text(case.config, "METEOROLOGY", key)
               or read(text(case.config, "METEOROLOGY", key)) is None]
        if bad:
            some = {1: "one of them is", len(entries): "all of them are"}.get(
                len(bad), f"{len(bad)} of them are")
            yield _finding(
                f"[OPTIONS] {option} needs {len(entries)} entries of [METEOROLOGY], and {some} "
                f"missing or cannot be read: {', '.join(bad)}; {EXIT_51}", bad[0])
    if mm5 and case.option("Temperature lapse rate")[:8] == "VARIABLE" and text(
            case.config, "METEOROLOGY", "MM5 Temp Lapse File")[:4] in ("", "none"):
        yield missing(CFG_004.id, "METEOROLOGY", "MM5 TEMP LAPSE FILE",
                       ", and MM5 = TRUE with Temperature Lapse Rate = VARIABLE needs that")


def _files(case: DhsvmCase) -> Iterator[Finding]:
    """Files that an option asks for and that no other rule looks at."""
    c = case.config
    try:
        network = case.network_reason
    except NotApplicable:
        return
    if case.unit_hydrograph:
        for key in ("Travel Time File", "Unit Hydrograph File"):
            if c.entry("ROUTING", key) is None:
                yield _finding(
                    f"[ROUTING] has no {key}, and Flow Routing = UNIT_HYDROGRAPH needs it. DHSVM "
                    "copies a default text that does not exist, and crashes", key, "L1")
        yield from _unit_hydrograph(case)
    if case.option("Extent")[:5] == "POINT" or case.option("Flow Routing")[:7] != "NETWORK":
        return
    key = "Riparian Veg File"
    if case.flag("Stream Temperature"):
        name = text(c, "ROUTING", key)
        if not name:
            yield missing(CFG_004.id, "ROUTING", key.upper(),
                           ", and Stream Temperature = TRUE needs that")
        elif name[:4] != "none" and not network and not case.path("ROUTING", key).is_file():
            yield _no_file(case, key, "Stream Temperature = TRUE")
    roads = {k: c.get("ROUTING", f"Road {k} File", "none") for k in ("Network", "Map", "Class")}
    empty = [k for k, name in roads.items() if not name]
    if empty:
        yield _finding(f"[ROUTING] Road {empty[0]} File is empty. Without roads it is 'none', or "
                       f"there is no such entry; {EXIT_51}", f"Road {empty[0]} File")
    elif roads["Class"][:4] != "none":
        yield _finding(
            f"[ROUTING] Road Class File = {roads['Class']!r}: this version of DHSVM cannot read a "
            "road network, whatever is in its files. It loses the table of the classes and then "
            "stops at the first road segment ('channel class not found', exit 5)",
            "Road Class File")
    elif roads["Network"][:4] != "none" or roads["Map"][:4] != "none":
        yield _finding(
            "[ROUTING] names a road network, but Road Class File is 'none', and that alone "
            "decides: DHSVM does not read the roads", "Road Class File", "L1", Severity.WARNING)


def _unit_hydrograph(case: DhsvmCase) -> Iterator[Finding]:
    """The unit hydrograph: how many travel times there are, and for each its number, how many
    steps its wave has, and the time and the share of each step (InitUnitHydrograph.c:92-131).
    RouteSurface moves the wave by as many of its steps as the time step has seconds, and does not
    ask how many there are (RouteSurface.c:117-150)."""
    key = "Unit Hydrograph File"
    if case.config.entry("ROUTING", key) is None:
        return
    path = case.path("ROUTING", key)
    if not path.is_file():
        yield _no_file(case, key, "Flow Routing = UNIT_HYDROGRAPH")
        return
    words = iter(path.read_text(encoding="latin-1").split())
    ends, wave = [], [0]
    try:
        for number in range(1, max(1, int(next(words))) + 1):
            got, length = int(next(words)), int(next(words))
            if got != number:
                yield _finding(
                    f"{path} has {got} where the number of travel time {number} belongs; DHSVM "
                    "stops ('Incorrect travel times in hydrograph file', exit 46)", key)
                return
            wave = [(int(next(words)), float(next(words)))[0] for _ in range(length)]
            ends.append(max(wave))
    except (StopIteration, ValueError):
        yield _finding(f"{path} is no unit hydrograph, or ends before its last wave. DHSVM does "
                       "not notice, and works with whatever is in its memory", key, "L1")
        return
    try:
        seconds = 86400 // case.steps_per_day
    except InputProblem:
        seconds = 0  # DHSVM-CFG-002 has the time step
    last, longest, beyond = wave[-1], _longest_travel(case), "so it reads and writes beyond its " \
        "memory"
    if last + 1 < seconds:
        yield _finding(
            f"the last wave of {path} ends at {last}. DHSVM takes that for seconds, and moves the "
            f"water by {seconds} of them in each time step, {beyond}. The wave has to end at "
            f"{seconds - 1} or later", key, "L1")
    elif max(ends) > last:
        yield _finding(
            f"the last wave of {path} ends at {last}, and an earlier one at {max(ends)}. DHSVM "
            f"has room for the last, {beyond}", key, "L1")
    if longest > len(ends):
        yield _finding(
            f"the map of the travel times goes up to {longest}, and {path} has {len(ends)}. DHSVM "
            f"does not compare the two, {beyond}", "Travel Time File", "L1")


def _longest_travel(case: DhsvmCase) -> int:
    """The greatest travel time in the basin, or 0 for a map that DHSVM-MAP-001 reports."""
    try:
        g = case.grid
        cells = read_bin_map(case.path("ROUTING", "Travel Time File"), g.nrows, g.ncols, U2)
        return int(cells.data[case.mask].max(initial=0))
    except (InputProblem, NotApplicable, MapReadError):
        return 0


def _no_file(case: DhsvmCase, key: str, option: str) -> Finding:
    return _finding(f"[ROUTING] {key} = {text(case.config, 'ROUTING', key)!r} is not a file, and "
                    f"{option} needs it; DHSVM stops ('Cannot open file', exit 3)", key)


def _snotel(case: DhsvmCase) -> Iterator[Finding]:
    """Snotel = TRUE is a tool of its authors (MainDHSVM.c:181-207)."""
    if not case.flag("Snotel") or case.flag("Outside"):
        return
    count = c_int(text(case.config, "VEGETATION", "Number of Vegetation Types")) or 0
    names = [text(case.config, "VEGETATION", f"Vegetation Description {i}")
             for i in range(1, count + 1)]
    ice = next((i for i, name in enumerate(names) if name[:7].upper() == "GLACIER"), None)
    if ice is None:
        yield _finding(
            "[OPTIONS] Snotel = TRUE gives the cells of all stations the vegetation class Glacier, "
            "and the table has none; DHSVM stops ('No GLACIER land use class defined', exit 62)",
            "Snotel")
    else:
        got = f"class {ice} ({names[ice - 1]})" if ice else "class 0, which does not exist"
        yield _finding(
            "[OPTIONS] Snotel = TRUE is meant to give the cells of all stations the vegetation "
            f"class Glacier. DHSVM counts from 0 there, and gives them {got}", "Snotel", "L1")


@register(MODEL, CFG_004)
def check_cfg_004(case: DhsvmCase, params: dict) -> CheckOutput:
    if not any(name == "OPTIONS" for name, _ in case.config.sections):
        return CheckOutput("DHSVM finds no options", [_finding(
            f"the INPUT has no section [OPTIONS]; {EXIT_51}", "[OPTIONS]")])
    findings = joined([*_values(case), *_neighbours(case), *_paths(case), *_together(case),
                        *_weather(case), *_files(case), *_snotel(case)])
    bad = [f for f in findings if f.severity > Severity.INFO]
    return CheckOutput(
        f"DHSVM does not get along with {len(bad)} of the options" if bad else
        "DHSVM knows the value of every option, and they go together", findings,
        {"on": sorted(title(k) for k, (_, wanted) in _VALUES.items()
                      if wanted.startswith("TRUE") and case.flag(k))})
