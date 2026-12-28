"""Which entries of the INPUT DHSVM looks up, and what it takes for one that is missing.

DHSVM asks for its entries by section and name (``GetInitString``, GetInit.c:59-76). What it
does not ask for it never sees, and it does not say so. An entry that is not there gets the
default that stands in the source beside the name. For most entries that is an empty text, on
which DHSVM stops ("Key not found or invalid entry", exit 51). For a few it is a value, and
then nothing tells the user that the entry was not found.

``PLAIN`` and ``GROUPS`` hold every name that DHSVM-PNNL@e6f333d looks up, and
``tests/test_dhsvm_input.py`` compares them with its source. ``FORMER`` holds names that
other versions in PNNL's repository looked up, or that PNNL's own INPUT files carry although no
version ever did.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from wader.models.dhsvm.config import DhsvmConfig, Entry, c_float, c_int


def _names(text: str) -> dict[str, str]:
    """``NAME; NAME = default; ...`` as a dictionary."""
    out = {}
    for item in " ".join(text.split()).split(";"):
        name, _, default = item.partition("=")
        out[name.strip()] = default.strip()
    return out


# section -> name -> what DHSVM takes without the entry ("": nothing, and most often it stops)
PLAIN: dict[str, dict[str, str]] = {
    # InitConstants.c:68-102
    "OPTIONS": _names("""
        FORMAT; EXTENT; GRADIENT; FLOW ROUTING; SENSIBLE HEAT FLUX; INFILTRATION; INTERPOLATION;
        MM5; QPF; PRISM; GRIDDED MET DATA; CANOPY RADIATION ATTENUATION MODE; SHADING; SNOTEL;
        OUTSIDE; RHOVERRIDE; PRECIPITATION SOURCE; WIND SOURCE; TEMPERATURE LAPSE RATE;
        PRECIPITATION LAPSE RATE; CRESSMAN RADIUS; CRESSMAN STATIONS; PRISM DATA PATH;
        PRISM DATA EXTENSION; SHADING DATA PATH; SHADING DATA EXTENSION; SKYVIEW DATA PATH;
        STREAM TEMPERATURE; RIPARIAN SHADING; VARIABLE LIGHT TRANSMITTANCE; CANOPY GAPPING;
        SNOW SLIDING; PRECIPITATION SEPARATION = FALSE; SNOW STATISTICS = FALSE;
        ROUTING NEIGHBORS = 4"""),
    # InitConstants.c:103-113
    "AREA": _names("""
        COORDINATE SYSTEM; EXTREME NORTH; EXTREME WEST; CENTER LATITUDE; CENTER LONGITUDE;
        TIME ZONE MERIDIAN; NUMBER OF ROWS; NUMBER OF COLUMNS; GRID SPACING; POINT NORTH;
        POINT EAST"""),
    # InitConstants.c:114-116
    "TIME": _names("TIME STEP; MODEL START; MODEL END"),
    # InitConstants.c:117-130, 598-605
    "CONSTANTS": _names("""
        GROUND ROUGHNESS; SNOW ROUGHNESS; SNOW WATER CAPACITY; REFERENCE HEIGHT;
        RAIN LAI MULTIPLIER; SNOW LAI MULTIPLIER; MIN INTERCEPTED SNOW; OUTSIDE BASIN VALUE;
        TEMPERATURE LAPSE RATE; PRECIPITATION LAPSE RATE; MAX SURFACE SNOW LAYER DEPTH = 0.125;
        SNOWSLIDE PARAMETER1; SNOWSLIDE PARAMETER2; GAP WIND ADJ FACTOR; RAIN THRESHOLD;
        SNOW THRESHOLD; FRESH SNOW ALBEDO = 0.85; ALBEDO ACCUMULATION LAMBDA;
        ALBEDO MELTING LAMBDA; ALBEDO ACCUMULATION MIN; ALBEDO MELTING MIN;
        PRECIPITATION MULTIPLIER MAP"""),
    # InitTerrainMaps.c:66-67
    "TERRAIN": _names("DEM FILE; BASIN MASK FILE"),
    # DHSVMChannel.c:35-41; InitUnitHydrograph.c:61-62
    "ROUTING": _names("""
        STREAM NETWORK FILE; STREAM MAP FILE; STREAM CLASS FILE; RIPARIAN VEG FILE;
        ROAD NETWORK FILE = none; ROAD MAP FILE = none; ROAD CLASS FILE = none;
        TRAVEL TIME FILE; UNIT HYDROGRAPH FILE"""),
    # InitMetSources.c:143, 245-253, 426-443, 658-664, 739-741, 790
    "METEOROLOGY": _names("""
        NUMBER OF STATIONS; EXTREME NORTH LAT; EXTREME SOUTH LAT; EXTREME EAST LON;
        EXTREME WEST LON; NUMBER OF GRIDS; GRID_DECIMAL; MET FILE PATH; FILE PREFIX; UTM ZONE;
        MM5 START; MM5 TEMPERATURE FILE; MM5 HUMIDITY FILE; MM5 WIND SPEED FILE;
        MM5 SHORTWAVE FILE; MM5 LONGWAVE FILE; MM5 PRECIPITATION FILE; MM5 TERRAIN FILE;
        MM5 TEMP LAPSE FILE = none; MM5 TEMP LAPSE FREQUENCY = single; MM5 ROWS; MM5 COLS;
        MM5 EXTREME NORTH; MM5 EXTREME WEST; MM5 DY;
        MM5 PRECIPITATION DISTRIBUTION FILE = none;
        MM5 PRECIPITATION DISTRIBUTION FREQUENCY = single; RADAR START; RADAR FILE;
        RADAR EXTREME NORTH; RADAR EXTREME WEST; RADAR NUMBER OF ROWS; RADAR NUMBER OF COLUMNS;
        RADAR GRID SPACING; NUMBER OF WIND MAPS; WIND FILE BASENAME; WIND MAP MET STATION;
        PRECIPITATION LAPSE RATE MAP"""),
    # InitTerrainMaps.c:193-197; InitTables.c:105
    "SOILS": _names("""
        SOIL MAP FILE; SOIL DEPTH FILE; SOIL CONDUCTIVITY MAP FILE = none;
        SOIL POROSITY MAP FILE = none; SOIL FIELD CAPACITY FILE = none; NUMBER OF SOIL TYPES"""),
    # InitTerrainMaps.c:547-549, 836; InitTables.c:313, 619
    "VEGETATION": _names("""
        VEGETATION MAP FILE; VEGETATION FC MAP FILE = none; VEGETATION LAI MAP FILE = none;
        NUMBER OF VEGETATION TYPES; IMPERVIOUS SURFACE ROUTING FILE; CANOPY GAP MAP FILE"""),
    # InitDump.c:74-80
    "OUTPUT": _names("""
        OUTPUT DIRECTORY; INITIAL STATE DIRECTORY; NUMBER OF OUTPUT PIXELS;
        NUMBER OF MODEL STATES; NUMBER OF MAP VARIABLES; NUMBER OF IMAGE VARIABLES;
        NUMBER OF GRAPHICS"""),
}


@dataclass(frozen=True)
class Group:
    """Entries that DHSVM looks up once for each of several things, by a name with a number."""

    section: str
    count: str  # the entry that says how many there are
    thing: str
    names: tuple[str, ...]


GROUPS = (
    # InitTables.c:81-99, 126-130
    Group("SOILS", "NUMBER OF SOIL TYPES", "soil class", tuple(_names("""
        SOIL DESCRIPTION; LATERAL CONDUCTIVITY; EXPONENTIAL DECREASE; DEPTH THRESHOLD;
        MAXIMUM INFILTRATION; CAPILLARY DRIVE; SURFACE ALBEDO; NUMBER OF SOIL LAYERS; POROSITY;
        PORE SIZE DISTRIBUTION; BUBBLING PRESSURE; FIELD CAPACITY; WILTING POINT; BULK DENSITY;
        VERTICAL CONDUCTIVITY; THERMAL CONDUCTIVITY; THERMAL CAPACITY"""))),
    # InitTables.c:271-307, 334-338
    Group("VEGETATION", "NUMBER OF VEGETATION TYPES", "vegetation class", tuple(_names("""
        VEGETATION DESCRIPTION; OVERSTORY PRESENT; UNDERSTORY PRESENT; FRACTIONAL COVERAGE;
        HEMI FRACT COVERAGE; TRUNK SPACE; AERODYNAMIC ATTENUATION; RADIATION ATTENUATION;
        DIFFUSE RADIATION ATTENUATION; CLUMPING FACTOR; LEAF ANGLE A; LEAF ANGLE B;
        SCATTERING PARAMETER; MAX SNOW INT CAPACITY; MASS RELEASE DRIP RATIO;
        SNOW INTERCEPTION EFF; IMPERVIOUS FRACTION; DETENTION FRACTION; DETENTION DECAY; HEIGHT;
        MAXIMUM RESISTANCE; MINIMUM RESISTANCE; MOISTURE THRESHOLD; VAPOR PRESSURE DEFICIT; RPC;
        NUMBER OF ROOT ZONES; ROOT ZONE DEPTHS; OVERSTORY ROOT FRACTION;
        UNDERSTORY ROOT FRACTION; MONTHLY LIGHT EXTINCTION; CANOPY VIEW ADJ FACTOR;
        OVERSTORY MONTHLY LAI; UNDERSTORY MONTHLY LAI; OVERSTORY MONTHLY ALB;
        UNDERSTORY MONTHLY ALB"""))),
    # InitMetSources.c:129-135, 164-169
    Group("METEOROLOGY", "NUMBER OF STATIONS", "station", tuple(_names(
        "STATION NAME; NORTH COORDINATE; EAST COORDINATE; ELEVATION; STATION FILE"))),
    # InitDump.c:258-277, 303-337, 419-449, 516-548, 218-233
    Group("OUTPUT", "NUMBER OF MODEL STATES", "model state", ("STATE DATE",)),
    Group("OUTPUT", "NUMBER OF MAP VARIABLES", "map variable",
          ("MAP VARIABLE", "MAP LAYER", "NUMBER OF MAPS")),
    Group("OUTPUT", "NUMBER OF IMAGE VARIABLES", "image variable", tuple(_names("""
        IMAGE VARIABLE; IMAGE LAYER; IMAGE START; IMAGE END; IMAGE INTERVAL; IMAGE UPPER LIMIT;
        IMAGE LOWER LIMIT"""))),
    Group("OUTPUT", "NUMBER OF OUTPUT PIXELS", "output pixel",
          ("NORTH COORDINATE", "EAST COORDINATE", "NAME")),
    Group("OUTPUT", "NUMBER OF GRAPHICS", "graphic", ("GRAPHICS ID",)),
)
MAP_DATE = "MAP DATE"  # then the number of the map and that of the variable (InitDump.c:484)
MM5_SOIL = "MM5 SOIL TEMPERATURE FILE"  # and then a soil layer, from 0 (InitMetSources.c:539-545)


# What DHSVM works with if it does not find one of these, or finds it empty, although the source has
# no default for it (InitConstants.c:731-735; InitDump.c:106-133)
_WITHOUT = {("CONSTANTS", "PRECIPITATION MULTIPLIER MAP"): "0"} | {
    ("OUTPUT", f"NUMBER OF {what}"): "0"
    for what in ("OUTPUT PIXELS", "MODEL STATES", "MAP VARIABLES", "IMAGE VARIABLES", "GRAPHICS")}


@dataclass(frozen=True)
class Former:
    """An entry that this version of DHSVM does not look up, but another did, or that PNNL's
    own INPUT files carry."""

    about: str
    now: tuple[str, str] | None = None  # the entry that has its place in this version
    harmless: tuple[str, ...] | None = ()  # what a value begins with that asks for nothing this
    # version does not do; None: any value


_SEDIMENT = "an entry of the sediment modules of DHSVM 3.1.1, which this version does not have"
_GLACIER = "an entry of the glacier model of DHSVM 3.3, which this version does not have"
_DYNAMIC = ("an entry of a version with maps of the vegetation that change during the run, which "
            "this version does not have")
_PARALLEL = "an entry of the parallel version of DHSVM"
_TEMPLATE = ("an entry in PNNL's own INPUT files that no version in PNNL's repository has looked "
             "up")
# The dates are those of the commits in pnnl/DHSVM-PNNL that added and removed the lookup.
FORMER: dict[tuple[str, str], Former] = {
    ("OPTIONS", "OVERLAND ROUTING"): Former(
        "an option of DHSVM 3.1.1 and 3.1.2. This version has only one way to route water over "
        "the ground, which they called CONVENTIONAL", harmless=("CONVENTIONAL",)),
    ("OPTIONS", "SEDIMENT"): Former(_SEDIMENT, harmless=("FALSE",)),
    ("OPTIONS", "SEDIMENT INPUT FILE"): Former(_SEDIMENT, harmless=None),
    ("SOILS", "MANNINGS N"): Former("an entry of early 2016", harmless=None),
    ("OPTIONS", "CANOPY SHADING"): Former(
        "the name of an option in DHSVM 3.1.2", now=("OPTIONS", "RIPARIAN SHADING")),
    ("OPTIONS", "IMPROVED RADIATION SCHEME"): Former(
        "the name of an option from 2016 to 2018",
        now=("OPTIONS", "VARIABLE LIGHT TRANSMITTANCE")),
    ("VEGETATION", "CANOPY GAP DIAMETER"): Former(
        "an entry of 2018. This version takes the diameter of a canopy gap from the map that "
        "Canopy Gap Map File names", harmless=None),
    ("CONSTANTS", "PRECIPITATION MULTIPLIER"): Former(
        "the name of the entry until October 2018",
        now=("CONSTANTS", "PRECIPITATION MULTIPLIER MAP")),
    ("OPTIONS", "PRECIPITATION MULTIPLIER MAP"): Former(
        "the place of the entry from October 2018 to March 2019",
        now=("CONSTANTS", "PRECIPITATION MULTIPLIER MAP")),
    ("OUTPUT", "SATURATION EXTENT"): Former(
        "an entry of 2017 and 2018. This version always writes saturation_extent.txt",
        harmless=None),
    ("OPTIONS", "GLACIER"): Former(_GLACIER, harmless=("NO_GLACIER",)),
    ("CONSTANTS", "GLACIER ALBEDO"): Former(_GLACIER, harmless=None),
    ("OPTIONS", "DYNAMIC VEGETATION"): Former(_DYNAMIC, harmless=("FALSE",)),
    ("VEGETATION", "DYNAMIC VEGETATION MAP PATH"): Former(_DYNAMIC, harmless=None),
    ("VEGETATION", "NUMBER OF DYNAMIC VEGETATION MAPS"): Former(_DYNAMIC, harmless=("0",)),
    ("VEGETATION", "VEGETATION HEIGHT MAP FILE"): Former(_DYNAMIC, harmless=("none",)),
    ("TERRAIN", "DECOMPOSITION"): Former(_PARALLEL, harmless=None),
    ("TERRAIN", "DUMP TOPO"): Former(_PARALLEL, harmless=None),
    ("SOILS", "RESIDUAL WATER CONTENT"): Former(_TEMPLATE, harmless=None),
    ("METEOROLOGY", "MM5 PRESSURE FILE"): Former(_TEMPLATE, harmless=None),
}
_NUMBERS = re.compile(r"((?: \d+)+)$")


def split_number(key: str) -> tuple[str, tuple[int, ...]]:
    """``MAP DATE 2 1`` as its name and its numbers; numbers that DHSVM does not write this
    way, as in ``STATION NAME 01``, belong to the name."""
    m = _NUMBERS.search(key)
    if not m or any(n != "0" and n.startswith("0") for n in m.group(1).split()):
        return key, ()
    return key[: m.start()], tuple(int(n) for n in m.group(1).split())


def group_of(section: str, name: str) -> Group | None:
    return next((g for g in GROUPS if g.section == section and name in g.names), None)


def default(section: str, key: str) -> str:
    """What DHSVM works with if it does not find the entry, "" for nothing."""
    return PLAIN.get(section, {}).get(key, "") or _WITHOUT.get((section, key), "")


def count_of(config: DhsvmConfig, section: str, key: str) -> int | None:
    """How many things DHSVM looks for. The counts of [OUTPUT] can be left out
    (InitDump.c:106-133). None if the entry is not an integer."""
    text = config.get(section, key, "") or ""
    return 0 if not text and section == "OUTPUT" else c_int(text)


@dataclass(frozen=True)
class Beyond:
    """An entry with a number that DHSVM does not get to."""

    group: str  # what the entries are numbered by
    number: int
    count: int  # how many of them DHSVM reads
    count_entry: str


def look_up(config: DhsvmConfig, section: str, key: str) -> bool | Beyond:
    """Whether DHSVM looks for an entry of this name, or how far its number is out."""
    if key in PLAIN.get(section, {}):
        return True
    name, numbers = split_number(key)
    group = group_of(section, name)
    if group and len(numbers) == 1:
        count, [number] = count_of(config, section, group.count), numbers
        if count is None or 1 <= number <= count:
            return True
        return Beyond(group.thing, number, max(count, 0), group.count)
    if section == "OUTPUT" and name == MAP_DATE and len(numbers) == 2:
        [date, variable] = numbers
        variables = count_of(config, section, "NUMBER OF MAP VARIABLES")
        if variables is not None and not 1 <= variable <= variables:
            return Beyond("map variable", variable, max(variables, 0), "NUMBER OF MAP VARIABLES")
        dates = c_int(config.get(section, f"NUMBER OF MAPS {variable}", "") or "")
        if dates is not None and not 1 <= date <= dates:
            return Beyond("map", date, max(dates, 0), f"NUMBER OF MAPS {variable}")
        return True
    return section == "METEOROLOGY" and name == MM5_SOIL and len(numbers) == 1


def numbered_by(section: str, name: str) -> str:
    """What the numbers after a name mean."""
    if section == "OUTPUT" and name == MAP_DATE:
        return "the numbers of the map and of the map variable"
    group = group_of(section, name)
    return f"the number of the {group.thing}" if group else "a number"


def former(section: str, key: str) -> Former | None:
    return FORMER.get((section, key)) or FORMER.get((section, split_number(key)[0]))


def _all_names(section: str) -> list[str]:
    grouped = [n for g in GROUPS if g.section == section for n in g.names]
    return [*PLAIN.get(section, {}), *grouped, *([MAP_DATE] if section == "OUTPUT" else []),
            *([MM5_SOIL] if section == "METEOROLOGY" else [])]


def meant(section: str, key: str, value: str = "") -> tuple[str, str] | None:
    """The entry that a name was most likely meant to be: the same name in another section, or
    one of this section that is spelt almost the same. It is the entry itself if only its numbers
    are not those of a name that DHSVM looks for."""
    name, numbers = split_number(key)
    tail = "".join(f" {n}" for n in numbers)
    if name in PLAIN.get(section, {}):
        return section, name  # with a number that does not belong there
    homes = [other for other in PLAIN if other != section and name in _all_names(other)]
    if homes and name not in _all_names(section):
        # the lapse rates are in two sections: a kind in one, a number in the other
        number = c_float(value) is not None
        home = next((h for h in homes if (h == "OPTIONS") != number), homes[0])
        return home, name if name in PLAIN[home] else name + tail
    if section not in PLAIN:
        return None
    names = _all_names(section)
    found = difflib.get_close_matches(name, names, 1, 0.85)
    if not found:  # without blanks the names may be alike, as with a tab, which DHSVM drops
        short = {n.replace(" ", ""): n for n in names}
        near = difflib.get_close_matches(name.replace(" ", ""), short, 1, 0.9)
        found = [short[n] for n in near]
    if found:
        return section, found[0] + tail
    zeros = re.fullmatch(r"(.*) 0+([1-9]\d*)", key)  # DHSVM writes its numbers without zeros
    if zeros and group_of(section, zeros.group(1)):
        return section, f"{zeros.group(1)} {zeros.group(2)}"
    return None


def meant_section(name: str) -> str | None:
    """The section that a name was most likely meant to be."""
    found = difflib.get_close_matches(name, list(PLAIN), 1, 0.75)
    return found[0] if found else None


# ------------------------------------------------------------------ writing names
_KEEP = {"DEM", "FC", "LAI", "MM5", "QPF", "PRISM", "UTM", "GRID_DECIMAL", "DY", "ID"}
_SMALL = {"OF"}


def title(key: str) -> str:
    """A name as people write it: ``Number of Rows``."""
    words = [w if w in _KEEP else w.lower() if w in _SMALL else w.capitalize()
             for w in key.split(" ")]
    return " ".join(words)


def shown(entry: Entry) -> str:
    return f"[{entry.section}] {title(entry.key)}"
