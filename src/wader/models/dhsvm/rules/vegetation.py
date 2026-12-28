"""Vegetation rules (DHSVM-VEG-*): the vegetation table, the leaf area and the roots in it,
glacier classes, impervious area, the canopy heights against the wind reference height, and the
gaps in the canopy.

The class numbers of the vegetation map belong to DHSVM-MAP-002, root zones deeper than the
soil to DHSVM-MAP-003, and root zones without a soil layer to DHSVM-SOIL-002.

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

import cmath
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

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
from wader.models.dhsvm.config import c_float, c_int, make_key_string
from wader.models.dhsvm.io import MapReadError, read_bin_map
from wader.models.dhsvm.maps import F4
from wader.models.dhsvm.rules.table import (
    CAP,
    EXIT_51,
    Entry,
    Table,
    classes_in_basin,
    names,
    ranges,
    read_numbers,
    rejections,
    span,
    table_summary,
    text,
    type_count,
    value_findings,
)

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_runs.py::"
LAYERS = ("Overstory", "Understory")  # the canopy layers, in DHSVM's order
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
ROUTING_FILE = "Impervious Surface Routing File"
INTEGER = re.compile(rb"[+-]?[0-9]+")  # what fscanf reads with %d
COVER_MAP, LAI_MAP = "Vegetation FC Map File", "Vegetation LAI Map File"

ZONE, MONTH, LAYER = "root zone", "month", "canopy layer"
# The entries of a class, in the order DHSVM reads them (InitTables.c:376-605). ``when``
# holds the conditions under which it reads one: see ``_conditions``.
ENTRIES = (
    Entry("Impervious Fraction", fraction=True),
    Entry("Detention Fraction", when="impervious", fraction=True),
    Entry("Detention Decay", when="impervious", fraction=True),
    Entry("Fractional Coverage", when="overstory", fraction=True, positive=True,
          zero="DHSVM divides the intercepted water by it and gets NaN"),
    Entry("Hemi Fract Coverage", when="overstory variable", fraction=True),
    Entry("Clumping Factor", when="overstory variable", positive=True,
          zero="DHSVM divides the leaf area by it"),
    Entry("Leaf Angle A", when="overstory variable", signed=True),
    Entry("Leaf Angle B", when="overstory variable", signed=True),
    Entry("Scattering Parameter", when="overstory variable", fraction=True),
    Entry("Radiation Attenuation", when="overstory fixed"),
    Entry("Diffuse Radiation Attenuation", when="overstory diffuse", fraction=True),
    Entry("Trunk Space", when="overstory", fraction=True),
    Entry("Aerodynamic Attenuation", when="overstory", positive=True,
          zero="DHSVM divides the resistance of the canopy air by it and gets NaN"),
    Entry("Max Snow Int Capacity", "m", when="overstory", bound="max_snow_interception_m",
          units="DHSVM wants metres of water; tables often give mm"),
    Entry("Mass Release Drip Ratio", when="overstory", bound="max_mass_release_drip_ratio",
          units="PNNL's cases have 0.4; is this a percentage?"),
    Entry("Snow Interception Eff", when="overstory", fraction=True),
    Entry("Overstory Root Fraction", per=ZONE, when="overstory"),
    Entry("Overstory Monthly LAI", per=MONTH, when="overstory"),
    Entry("Overstory Monthly Alb", per=MONTH, when="overstory", fraction=True),
    Entry("Understory Root Fraction", per=ZONE, when="understory"),
    Entry("Understory Monthly LAI", per=MONTH, when="understory"),
    Entry("Understory Monthly Alb", per=MONTH, when="understory", fraction=True),
    Entry("Height", "m", per=LAYER),
    Entry("Maximum Resistance", "s/m", per=LAYER),
    Entry("Minimum Resistance", "s/m", per=LAYER, positive=True,
          zero="DHSVM gets NaN for the resistance at night"),
    Entry("Moisture Threshold", per=LAYER, fraction=True),
    Entry("Vapor Pressure Deficit", "Pa", per=LAYER, positive=True,
          bound="min_vapor_pressure_deficit_pa",
          units="DHSVM wants Pa; tables often give kPa or hPa. Above the deficit given here "
                "the plants do not transpire",
          zero="the plants never transpire"),
    Entry("Rpc", "W/m2", per=LAYER, positive=True, zero="DHSVM divides the light by it"),
    Entry("Root Zone Depths", "m", per=ZONE, positive=True,
          zero="DHSVM divides the soil water by it and gets NaN"),
    Entry("Monthly Light Extinction", per=MONTH, when="overstory improved"),
    Entry("Canopy View Adj Factor", when="overstory improved"),
)
# entries whose numbers a rule of their own judges
OWNED = {"Overstory Root Fraction", "Understory Root Fraction",  # VEG-003
         "Overstory Monthly LAI", "Understory Monthly LAI",  # VEG-002
         "Height"}  # VEG-006


# ------------------------------------------------------------------- reading
@dataclass(frozen=True)
class _Class:
    index: int
    description: str
    overstory: bool | None  # None if the entry is neither TRUE nor FALSE
    understory: bool | None
    zones: int | None  # None if the entry is not an integer

    @property
    def layers(self) -> int | None:
        if self.overstory is None or self.understory is None:
            return None
        return self.overstory + self.understory


@dataclass
class _Vegetation:
    classes: list[_Class]
    table: Table
    problems: list[tuple[str, str, int]]  # entry, why DHSVM stops on it, class
    used: set[int]  # the classes in the basin

    def rows(self, key: str, used: bool = True) -> dict[int, list[float]]:
        """The numbers of an entry by class, of the classes in the basin only or of all."""
        out: dict[int, list[float]] = defaultdict(list)
        for v in self.table[key]:
            if v.cls in self.used or not used:
                out[v.cls].append(v.number)
        return dict(out)


def _conditions(case: DhsvmCase, c: _Class, impervious: float) -> set[str]:
    """The conditions of ``Entry.when`` that hold for a class. How DHSVM treats radiation in
    the canopy decides which entries it reads (InitConstants.c:277-282, 325-330;
    InitTables.c:467-497, 597-604)."""
    improved = case.flag("Variable Light Transmittance")
    if case.option("Canopy radiation attenuation mode")[:3] == "VAR":
        light = "variable"
    else:
        light = "diffuse" if improved else "fixed"
    return {light, *(word for word, holds in (("improved", improved),
                                              ("impervious", impervious > 0),
                                              ("overstory", c.overstory),
                                              ("understory", c.understory)) if holds)}


def _read(case: DhsvmCase) -> _Vegetation:
    """The vegetation table as DHSVM reads it, class by class (InitTables.c:332-605)."""
    cfg = case.config
    n_types, problem = type_count(cfg, "VEGETATION", "Number of Vegetation Types")
    if problem:
        raise InputProblem(f"[VEGETATION] Number of Vegetation Types {problem} "
                           "(see DHSVM-VEG-001)")
    out = _Vegetation([], {e.key: [] for e in ENTRIES}, [],
                      classes_in_basin(case, "veg_type", n_types))
    for cls in range(1, n_types + 1):
        description = text(cfg, "VEGETATION", f"Vegetation Description {cls}")
        if not description:
            out.problems.append(("Vegetation Description",
                                 f"is missing or empty; {EXIT_51}", cls))
        present: list[bool | None] = []
        for layer in LAYERS:
            word = text(cfg, "VEGETATION", f"{layer} Present {cls}")
            present.append(True if word[:4] == "TRUE" else
                           False if word[:5] == "FALSE" else None)
            if present[-1] is None:
                what = f"= {word!r} is not TRUE or FALSE" if word else "is missing or empty"
                out.problems.append((f"{layer} Present", f"{what}; {EXIT_51}", cls))
        content = text(cfg, "VEGETATION", f"Number of Root Zones {cls}")
        zones = c_int(content)
        if zones is None:
            what = f"= {content!r} is not an integer" if content else "is missing or empty"
            out.problems.append(("Number of Root Zones", f"{what}; {EXIT_51}", cls))
        elif zones < 0:
            out.problems.append(("Number of Root Zones", f"= {zones} is below 0; DHSVM stops "
                                 "('Cannot allocate enough memory', exit 1)", cls))
        c = _Class(cls, description, *present, zones)
        out.classes.append(c)
        impervious = c_float(text(cfg, "VEGETATION", f"Impervious Fraction {cls}")) or 0.0
        conditions = _conditions(case, c, impervious)
        for e in ENTRIES:
            count = {ZONE: zones, MONTH: 12, LAYER: c.layers}.get(e.per, 1)
            if count is None or count < 0 or not conditions.issuperset(e.when.split()):
                continue
            numbers, problem = read_numbers(cfg, "VEGETATION", e, cls, count)
            out.table[e.key] += numbers
            if problem:
                out.problems.append((e.key, problem, cls))
    return out


def _grouped(problems: Iterable[tuple[Severity, str, str, int, float]], rule_id: str,
             entry: str) -> list[Finding]:
    """One finding for each (severity, level, message), with all its classes. ``{}`` in the
    message stands for the classes, the number is the one to report."""
    groups: dict[tuple[Severity, str, str], list[tuple[int, float]]] = defaultdict(list)
    for severity, level, message, cls, number in problems:
        groups[severity, level, message].append((cls, number))
    return [Finding(rule_id, severity, message.format(names([c for c, _ in rows])),
                    where={"entry": entry, "classes": [c for c, _ in rows]},
                    values={"min": min(v for _, v in rows), "max": max(v for _, v in rows)},
                    level=level)
            for (severity, level, message), rows in groups.items()]


def _map_given(case: DhsvmCase, key: str) -> bool:
    """Whether an optional map of [VEGETATION] is given (InitTerrainMaps.c:546-551, 599,
    694)."""
    return text(case.config, "VEGETATION", key)[:4] not in ("", "none")


# ------------------------------------------------------------------ VEG-001
VEG_001 = RuleInfo(
    id="DHSVM-VEG-001",
    title="DHSVM accepts the vegetation table, and its values are possible and plausible",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM reads one class after the other from the [VEGETATION] section. Which entries "
        "it reads depends on the canopy layers of the class and on how it computes radiation "
        "in the canopy. It stops if one of them is missing or is not the right number of "
        "numbers (L0), and tests nothing else. Fractions in percent pass, and so do zeros that "
        "it divides by and a minimum canopy resistance above the maximum (L1). So does a table "
        "in other units (L2): DHSVM wants the vapour pressure deficit in Pa, and plants do not "
        "transpire while the air is drier than the deficit in the table. L1 and L2 are judged "
        "for the classes in the basin. Leaf area, root fractions, glaciers, impervious area "
        "and canopy heights have rules of their own: DHSVM-VEG-002 to 006."
    ),
    evidence=(
        Evidence(
            "InitVegTable reads the number of types (0 types: error 8) and then the entries of "
            "each class. An empty description, a canopy layer that is neither TRUE nor FALSE, "
            "and an entry that is not a number or does not hold exactly one number per root "
            "zone, canopy layer or month are error 51.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTables.c:49-50, 306-316, 335-605; GetInit.c:311-345",
        ),
        Evidence(
            "Radiation Attenuation is read with Canopy radiation attenuation mode = FIXED and "
            "Variable Light Transmittance = FALSE only. With TRUE, DHSVM reads the diffuse "
            "attenuation, the monthly light extinction and the canopy view factor instead, "
            "with VARIABLE five other entries. For a class without a canopy, the entries of "
            "the canopy may be empty.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:277-282, 325-330; InitTables.c:460-586, 599-616; "
            + RUNS + "test_which_vegetation_entries_dhsvm_reads, "
            "::test_a_class_without_a_canopy_needs_no_canopy_entries (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with 11 monthly leaf areas, with 'True' for TRUE or with one height for "
            "two canopy layers stops with exit status 51, with no vegetation type with 8.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_stops_on_vegetation_entries, "
            "::test_dhsvm_needs_a_vegetation_type (2026-12-26)",
        ),
        Evidence(
            "DHSVM divides by the fractional coverage, the aerodynamic attenuation, Rpc and "
            "the thickness of the root zones, and multiplies the minimum resistance with a "
            "factor that is infinite at night if it is 0. On Chiwawa a 0 in one of them, or a "
            "class without root zones, gives NaN. The run then ends with exit status 0 and a "
            "water balance of NaN, or stops with exit status 47, 'Table index out of bounds', "
            "when DHSVM looks up the vapour pressure for a temperature that is not in its "
            "table. The same setup can do the one or the other from run to run.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "SnowInterception.c:129-130; CalcAerodynamic.c:131-133; "
            "CanopyResistance.c:60, 73; EvapoTranspiration.c:162-171; LookupTable.c:75-83; "
            + RUNS + "test_vegetation_values_that_end_in_nan (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with a fractional coverage of 15 for 0.15 runs two days with exit status "
            "0 and the same warnings, while its trees transpire over 50 times as much. After "
            "five days the mass balance error is 6.8 mm. In a run over a year DHSVM stops on "
            "October 24, with 'Table index out of bounds' (exit 47).",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_cover_in_percent; the year by hand (2026-12-26)",
        ),
        Evidence(
            "The canopy resistance is infinite while the vapour pressure deficit of the air is "
            "not below the one in the table. Chiwawa with 4 for 4000 Pa runs to the end with "
            "exit status 0 and the same warnings, and nothing transpires. Over a year, from "
            "1970-10-01, the outlet has 8.3% more flow, from November to March 19% more.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CanopyResistance.c:51-56; " + RUNS
            + "test_a_vapour_pressure_deficit_in_kpa_stops_transpiration; the year by hand "
            "(2026-12-26)",
        ),
        Evidence(
            "With minimum and maximum resistance swapped, Chiwawa runs to the end with exit "
            "status 0 and the same warnings and transpires about half as much in two days. Over "
            "a year the outlet has 3.4% more flow, from November to March 8.4% more.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CanopyResistance.c:60, 73; " + RUNS
            + "test_resistances_in_the_wrong_order_go_unnoticed; the year by hand (2026-12-26)",
        ),
        Evidence(
            "DHSVM takes fractions above 1 and other units without a message. On Chiwawa an "
            "impervious fraction of 5 multiplies the outlet flow of two days by more than 1000. "
            "A trunk space of 33 for 0.33 doubles it, and in a run over a year DHSVM stops on "
            "October 7 (exit 47). A moisture threshold in percent gives 6.0% more flow over a "
            "year and 17% more from November to March, albedos in percent 7.3% and 12% more, "
            "and a snow interception capacity of 20 for 0.02 m 4.7% less over the year.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_an_impervious_fraction_in_percent; the others by hand, not part of "
            "the test suite (2026-12-26)",
        ),
        Evidence(
            "PNNL's cases Chiwawa and Lawler have a vapour pressure deficit of 4000 Pa, a snow "
            "interception capacity of 0.02 and 0.03 m and a mass release drip ratio of 0.4.",
            Status.VERIFIED_SOURCE,
            "DHSVM-PNNL@e6f333d TestCase/Chiwawa/INPUT.Chiwawa.Baseline, "
            "TestCase/Lawler/Input.Lawler.Gap",
        ),
        Evidence(
            "The most snow that a conifer canopy was seen to hold was about 40 mm of water.",
            Status.REPORTED,
            "Storck, Lettenmaier and Bolton (2002), Water Resour. Res. 38(11): 1223, abstract",
        ),
    ),
    mutations=("cover-in-percent", "vpd-in-kpa"),
    params={
        "max_snow_interception_m": 0.1,
        "max_mass_release_drip_ratio": 5.0,
        "min_vapor_pressure_deficit_pa": 100.0,
    },
)


@register(MODEL, VEG_001)
def check_veg_001(case: DhsvmCase, params: dict) -> CheckOutput:
    n_types, problem = type_count(case.config, "VEGETATION", "Number of Vegetation Types")
    if problem:
        return CheckOutput("DHSVM rejects the vegetation table", [Finding(
            VEG_001.id, Severity.ERROR, f"[VEGETATION] Number of Vegetation Types {problem}",
            where={"entry": "Number of Vegetation Types"}, level="L0")])
    veg = _read(case)
    findings = list(rejections(VEG_001.id, "VEGETATION", "vegetation", veg.problems))
    bare = [c.index for c in veg.classes if c.zones == 0 and c.index in veg.used]
    if bare:
        findings.append(Finding(
            VEG_001.id, Severity.ERROR,
            f"vegetation {names(bare)} has no root zone. DHSVM accepts that and has no soil to "
            "put the water in: the water balance becomes NaN",
            where={"entry": "Number of Root Zones", "classes": bare}, level="L1"))
    findings += _resistances(veg)
    table = dict(veg.table)
    # a trunk space of 0 or less stops DHSVM (VEG-006)
    table["Trunk Space"] = [v for v in table["Trunk Space"] if not v.number <= 0]
    unused = {}
    if _map_given(case, COVER_MAP):
        unused["Fractional Coverage"] = ("DHSVM uses it only where the map of the cover "
                                         f"({COVER_MAP}) has no value above 0")
    findings += value_findings(VEG_001.id, "vegetation",
                               [e for e in ENTRIES if e.key not in OWNED], table, veg.used,
                               params, unused)
    return CheckOutput(summary=table_summary("vegetation", n_types, veg.used, findings),
                       findings=findings,
                       metrics={"classes": n_types, "classes_in_basin": sorted(veg.used),
                                "ranges": ranges(veg.table)})


def _resistances(veg: _Vegetation) -> list[Finding]:
    """The minimum canopy resistance must not be above the maximum."""
    low, high = veg.rows("Minimum Resistance"), veg.rows("Maximum Resistance")
    problems = []
    for cls in sorted(low.keys() & high.keys()):
        for smallest, largest in zip(low[cls], high[cls], strict=False):
            if 0 < largest < smallest:
                problems.append((
                    Severity.ERROR, "L1",
                    f"the minimum canopy resistance of vegetation {{}} ({smallest:g} s/m) is "
                    f"above the maximum ({largest:g} s/m); DHSVM takes it without a message, "
                    "and the leaves open in the dark and close in the light", cls, smallest))
    return _grouped(problems, VEG_001.id, "Minimum Resistance")


# ------------------------------------------------------------------ VEG-002
VEG_002 = RuleInfo(
    id="DHSVM-VEG-002",
    title="The leaf area is above 0 for trees, plausible, and in step with the seasons",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "The table gives the leaf area index of each canopy layer for each month, January "
        "first. DHSVM stops if the overstory of a class in the basin has none in some month "
        "(L0), which is how one would describe deciduous trees. It takes all other numbers: "
        "negative ones and NaN (L1), MODIS values without their scale factor of 0.1, and lists "
        "in the order of the water year (L2), which are out of step by three months. The "
        "season is judged poleward of 30 degrees, for lists that change over the year, by the "
        "time at which their yearly cycle is highest: it should not be between mid-September "
        "and the end of January (half a year later in the south). An understory that never has "
        "leaves is reported because DHSVM lets no water evaporate from the soil below it."
    ),
    evidence=(
        Evidence(
            "CheckOut stops if the leaf area of the overstory is 0 in a month, for every class "
            "that occurs in the basin. Chiwawa with leafless trees from December to March "
            "stops before the first time step: 'Overstory LAI must be > 0', exit status 255.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CheckOut.c:95-107; " + RUNS
            + "test_dhsvm_stops_on_mutant[leafless-overstory] (2026-12-26)",
        ),
        Evidence(
            "At the start of a month DHSVM takes the number at the place of that month, "
            "January first, whatever month the run starts in.",
            Status.VERIFIED_SOURCE,
            SRC + "InitNewMonth.c:117-126",
        ),
        Evidence(
            "Chiwawa with the leaf area of a deciduous forest written from October to "
            "September runs to the end with exit status 0 and the same warnings. Against the "
            "right order the outlet has 0.5% more flow over a year, and 2.7% less from November "
            "to March.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_leaf_area_from_october_goes_unnoticed; the year by hand (2026-12-26)",
        ),
        Evidence(
            "DHSVM computes evaporation from the soil only for classes without an understory. "
            "Chiwawa with an understory leaf area of 0 runs to the end with exit status 0, and "
            "neither its understory nor its soil loses any water to the air. Over a year the "
            "outlet has 8.1% more flow, from November to March 23% more.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MassEnergyBalance.c:398-422; " + RUNS
            + "test_an_understory_without_leaves_keeps_the_soil_from_evaporating; the year by "
            "hand (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with an overstory leaf area of -5 or 50 runs to the end with exit status 0 "
            "and the same warnings; with 50 the outlet has 3.6% less flow from November to "
            "March. With NaN the water balance becomes NaN.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_vegetation_values_that_end_in_nan; -5 and 50 by hand (2026-12-26)",
        ),
        Evidence(
            "Of about 1000 published leaf area indices 14% are above 8, and 18 is the highest "
            "without the outliers. MODIS files store the leaf area index times 10.",
            Status.REPORTED,
            "ORNL DAAC data set 584 (Scurlock, Asner and Gower 2001) and its synthesis, Asner, "
            "Scurlock and Hicke (2003), Glob. Ecol. Biogeogr. 12: 191-205; the variable table "
            "of NASA's MCD15A2H product page",
        ),
    ),
    mutations=("leafless-overstory", "lai-from-october"),
    params={"max_lai": 12.0, "min_seasonal_amplitude": 0.1, "min_latitude_deg": 30.0},
)


def _peak(lai: list[float]) -> tuple[float, float]:
    """Where the yearly cycle of 12 monthly numbers is highest, in months from the start of
    January (0 to 12), and its amplitude as a fraction of the mean: the first harmonic."""
    z = sum(v * cmath.exp(2j * math.pi * (m + 0.5) / 12) for m, v in enumerate(lai))
    mean = sum(lai) / 12
    return (cmath.phase(z) * 6 / math.pi) % 12, abs(z) / 6 / mean if mean > 0 else 0.0


def _off_season(peak: float, latitude: float) -> bool:
    """Whether a leaf area that is highest at ``peak`` months after the start of the year is
    out of step: highest between mid-September and the end of January north of the equator,
    between mid-March and the end of July south of it. Grass that dries out in summer is
    highest in spring, monsoon vegetation in August."""
    start = 8.5 if latitude >= 0 else 2.5
    return (peak - start) % 12 < 4.5


def _when(peak: float) -> str:
    part = ("early ", "mid-", "late ")[min(int(peak % 1 * 3), 2)]
    return part + MONTHS[int(peak) % 12]


@register(MODEL, VEG_002)
def check_veg_002(case: DhsvmCase, params: dict) -> CheckOutput:
    veg = _read(case)
    keys = {layer: f"{layer} Monthly LAI" for layer in LAYERS}
    rows = {layer: veg.rows(key) for layer, key in keys.items()}
    if not any(rows.values()):
        raise NotApplicable("no vegetation class in the basin has a canopy with a leaf area")
    entries = [Entry(key, per=MONTH, bound="max_lai",
                     units="A leaf area index is leaf area per ground area; MODIS files store "
                           "it times 10")
               for key in keys.values()]
    unused = {}
    if _map_given(case, LAI_MAP):
        unused[keys["Overstory"]] = ("DHSVM uses it only where the map of the leaf area "
                                     f"({LAI_MAP}) has no value above 0")
    findings = _leafless(rows, keys)
    findings += value_findings(VEG_002.id, "vegetation", entries, veg.table, veg.used, params,
                               unused)
    latitude = c_float(text(case.config, "AREA", "Center Latitude"))
    peaks: dict[str, dict[int, float]] = {layer: {} for layer in LAYERS}
    for layer, by_class in rows.items():
        late = []
        for cls, lai in by_class.items():
            if not all(0 <= v < math.inf for v in lai) or (layer == "Overstory" and 0 in lai):
                continue  # reported above
            peak, amplitude = _peak(lai)
            if amplitude < params["min_seasonal_amplitude"]:
                continue
            peaks[layer][cls] = round(peak, 2)
            if (latitude is not None and abs(latitude) >= params["min_latitude_deg"]
                    and _off_season(peak, latitude)):
                late.append((Severity.WARNING, "L2",
                             f"{keys[layer]} of vegetation {{}} is highest around {_when(peak)}, "
                             f"at latitude {latitude:.4g}. DHSVM reads the 12 numbers from "
                             "January to December. Does the list start in another month?",
                             cls, peak))
        findings += _grouped(late, VEG_002.id, keys[layer])
    highest = {layer: max((max(v) for v in by_class.values()), default=None)
               for layer, by_class in rows.items()}
    known = ", ".join(f"{layer.lower()} {span([min(map(min, r.values())), highest[layer]])}"
                      for layer, r in rows.items() if r)
    return CheckOutput(
        summary=f"leaf area index in the basin: {known}",
        findings=findings,
        metrics={"classes_in_basin": sorted(veg.used), "highest": highest,
                 "peak_months_from_january": peaks})


def _leafless(rows: dict[str, dict[int, list[float]]], keys: dict[str, str]) -> list[Finding]:
    """Months without leaves: DHSVM stops on one in the overstory, and an understory that
    never has leaves only keeps the soil from evaporating."""
    trees = []
    for cls, lai in rows["Overstory"].items():
        months = [MONTHS[m] for m, v in enumerate(lai) if v == 0]
        if months:
            when = "every month" if len(months) == 12 else ", ".join(months)
            trees.append((Severity.ERROR, "L0",
                          f"{keys['Overstory']} of vegetation {{}} is 0 in {when}; DHSVM stops "
                          "('Overstory LAI must be > 0', exit 255). Bare trees need a small "
                          "number, for their stems and branches", cls, 0.0))
    ground = [(Severity.WARNING, "L2",
               f"{keys['Understory']} of vegetation {{}} is 0 in every month. DHSVM lets no "
               "water evaporate from the soil below an understory, and an understory without "
               "leaves uses none itself. For open ground, set Understory Present to FALSE",
               cls, 0.0)
              for cls, lai in rows["Understory"].items() if not any(lai)]
    return (_grouped(trees, VEG_002.id, keys["Overstory"])
            + _grouped(ground, VEG_002.id, keys["Understory"]))


# ------------------------------------------------------------------ VEG-003
VEG_003 = RuleInfo(
    id="DHSVM-VEG-003",
    title="The root fractions of every canopy layer are shares that add up to 1",
    level="L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM multiplies the transpiration that a canopy layer would have by the root "
        "fraction of each root zone and takes that much from the zone. The fractions of a "
        "layer are therefore shares that add up to 1. DHSVM does not test the sum. Root "
        "distributions are often given as cumulative fractions, and with those (0.2 0.6 1.0 "
        "for 0.2 0.4 0.4) the plants transpire about twice as much as they should."
    ),
    evidence=(
        Evidence(
            "The transpiration from a root zone is the potential rate times the canopy's "
            "conductance term times the root fraction of the zone; the layer's transpiration "
            "is the sum over the zones. The fractions are read as they are.",
            Status.VERIFIED_SOURCE,
            SRC + "EvapoTranspiration.c:148-179; InitTables.c:524-526, 544-546, 558-560",
        ),
        Evidence(
            "Chiwawa with cumulative root fractions, which add up to 1.8 and 2.4, runs to the "
            "end with exit status 0 and the same warnings, and transpires over twice as much "
            "in two days: 8.5% less flow at the outlet over a year, 13% less from November to "
            "March. With half of every fraction it transpires half as much, for 3.5% and 6.6% "
            "more flow.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_root_fractions_scale_the_transpiration; the years by hand (2026-12-26)",
        ),
    ),
    mutations=("cumulative-root-fractions",),
    params={"tolerance": 0.01},
)


@register(MODEL, VEG_003)
def check_veg_003(case: DhsvmCase, params: dict) -> CheckOutput:
    veg = _read(case)
    sums: dict[str, dict[int, float]] = {}
    findings = []
    for layer in LAYERS:
        key = f"{layer} Root Fraction"
        sums[layer], problems = {}, []
        for cls, shares in veg.rows(key).items():
            total = sum(shares)
            sums[layer][cls] = round(total, 4)
            listed = " ".join(f"{v:g}" for v in shares)
            if not all(0 <= v < math.inf for v in shares):
                problems.append((Severity.ERROR, "L1",
                                 f"{key} of vegetation {{}} is {listed}. A share of the roots "
                                 "cannot be below 0 or NaN; DHSVM takes it without a message",
                                 cls, min(shares)))
            elif abs(total - 1) > params["tolerance"] + 1e-6:
                hint = ""
                if total > 1 and sorted(shares) == shares and abs(shares[-1] - 1) < 1e-3:
                    hint = " The list looks cumulative; DHSVM wants the share of each root zone."
                elif abs(total - 100) <= 1:
                    hint = " Are these percentages?"
                problems.append((Severity.ERROR, "L1",
                                 f"{key} of vegetation {{}} ({listed}) adds up to {total:g}, not "
                                 f"1.{hint} DHSVM does not test the sum: it multiplies the "
                                 f"transpiration from the root zones by {total:g} in all",
                                 cls, total))
        findings += _grouped(problems, VEG_003.id, key)
    n = sum(map(len, sums.values()))
    if not n:
        raise NotApplicable("no vegetation class in the basin has roots")
    return CheckOutput(
        summary=f"the root fractions of {n} canopy layer{'s' if n > 1 else ''} in the basin add "
                "up to " + span([v for by_class in sums.values() for v in by_class.values()]),
        findings=findings,
        metrics={"classes_in_basin": sorted(veg.used), "sums": sums})


# ------------------------------------------------------------------ VEG-004
VEG_004 = RuleInfo(
    id="DHSVM-VEG-004",
    title="No basin cell becomes a glacier by the name of its vegetation class",
    level="L1",
    severity=Severity.WARNING,
    rationale=(
        "DHSVM recognizes glaciers by the name of the vegetation class: a description that "
        "begins with 'Glacier', in capitals or not. Whenever a cell of such a class has less "
        "than 1 m of snow water, DHSVM puts 5 m there. That suits a glacier. It does not suit "
        "the ice and snow class of a land cover map if that stands for patches of snow, or a "
        "class that got the name by chance: it adds water to the basin that is in no forcing "
        "file. For a basin with glaciers, set max_glacier_share to their share of the basin."
    ),
    evidence=(
        Evidence(
            "InitVegTable compares the first letters of the description, in capitals, with "
            "GLACIER. For cells of such a class MassEnergyBalance sets the snow water to 5 m "
            "whenever it is below 1 m. The final mass balance prints the water added, but does "
            "not take it off the mass balance error.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTables.c:345-350; MassEnergyBalance.c:313-320; "
                  "FinalMassBalance.c:56-59, 79-81",
        ),
        Evidence(
            "Chiwawa with its class called 'Glacier' runs to the end with exit status 0 and the "
            "same warnings, but fills 53,983 of its 55,046 cells with 5 m of snow water on the "
            "first day: a mass balance error of 4,899 mm. Over a year the outlet has 4.2 times "
            "the flow. Called 'Perennial Ice/Snow' the class gives the same output as before.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_class_called_glacier_gets_five_metres_of_snow; the year by hand "
            "(2026-12-26)",
        ),
    ),
    mutations=("glacier-class",),
    params={"max_glacier_share": 0.0},
)


@register(MODEL, VEG_004)
def check_veg_004(case: DhsvmCase, params: dict) -> CheckOutput:
    called = [c.index for c in _read(case).classes
              if make_key_string(c.description).startswith("GLACIER")]
    if not called:
        return CheckOutput("no vegetation class is a glacier to DHSVM",
                           metrics={"glacier_cells": 0})
    basin = int(case.mask.sum())
    cells = {cls: int((case.mask & (case.veg_type == cls)).sum()) for cls in called}
    total = sum(cells.values())
    findings = []
    if total > params["max_glacier_share"] * basin:
        there = [cls for cls, n in cells.items() if n]
        findings.append(Finding(
            VEG_004.id, Severity.WARNING,
            f"{total} of {basin} basin cells have vegetation {names(there)}, whose name begins "
            "with 'Glacier'. DHSVM puts 5 m of snow water into such a cell whenever it has less "
            "than 1 m, and that water ends up in the mass balance error. Ground that is no "
            "glacier needs another name",
            where={"classes": there, "n_cells": total}))
    return CheckOutput(
        summary=f"{total} of {basin} basin cells are a glacier to DHSVM",
        findings=findings,
        metrics={"basin_cells": basin, "glacier_cells": total})


# ------------------------------------------------------------------ VEG-005
VEG_005 = RuleInfo(
    id="DHSVM-VEG-005",
    title="Impervious area has a routing file that sends its runoff to channels",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "If any class of the table has impervious area, on the map or not, DHSVM needs a file "
        "that says where its runoff goes: for every basin cell, row by row, the row and column "
        "of the cell and then of the channel cell that gets the water. It stops if the entry, "
        "the file or a record is missing, or if the records are in another order (L0). It does "
        "not test where the runoff goes (L1). Outside the basin the water is lost, in a cell "
        "without a channel it runs on over the land, and outside the grid DHSVM writes to "
        "memory that holds something else."
    ),
    evidence=(
        Evidence(
            "InitVegTable asks for the entry if the impervious fractions of all classes do not "
            "add up to 0 (error 51). InitNetwork then opens the file (error 3) and reads four "
            "integers for every basin cell, row by row; a missing record is error 63, a row or "
            "column of another cell error 64.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTables.c:380-382, 618-623; InitNetwork.c:150-196",
        ),
        Evidence(
            "RouteSurface adds the runoff of the impervious part of a cell without a channel to "
            "the surface water of the cell that the file names, without a test of its row and "
            "column. A cell with a channel does not use the file.",
            Status.VERIFIED_SOURCE,
            SRC + "RouteSurface.c:66-99",
        ),
        Evidence(
            "Chiwawa with an impervious fraction of 0.05 stops with exit status 51 without the "
            "entry, with 3 without the file, with 63 if the last record is missing and with 64 "
            "if two records or the columns are swapped. With PNNL's routing file, which sends "
            "every cell's runoff to a channel, the outlet has 5% more flow in two days; if the "
            "runoff stays in its own cell instead, 0.2% less; if it goes to a cell outside the "
            "basin, 16% less, with a mass balance error of -11 mm. All three end with exit "
            "status 0.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_stops_on_mutant[impervious-without-file], "
            "::test_dhsvm_stops_on_the_routing_file, "
            "::test_impervious_area_sends_its_runoff_to_channels (2026-12-26)",
        ),
        Evidence(
            "With every record pointing to row 5000, column 5000, DHSVM crashes (SIGSEGV).",
            Status.VERIFIED_EXPERIMENT,
            "run by hand, not part of the test suite (2026-12-26)",
        ),
    ),
    mutations=("impervious-without-file",),
)


@register(MODEL, VEG_005)
def check_veg_005(case: DhsvmCase, params: dict) -> CheckOutput:
    veg = _read(case)
    fractions = {cls: v[0] for cls, v in veg.rows("Impervious Fraction", used=False).items()}
    paved = sorted(cls for cls, v in fractions.items() if v != 0)
    if not paved:
        return CheckOutput("no vegetation class has impervious area")

    def stops(message: str, **where: object) -> CheckOutput:
        return CheckOutput(f"DHSVM rejects the routing of impervious area in {names(paved)}",
                           [Finding(VEG_005.id, Severity.ERROR, message, where=dict(where),
                                    level="L0")])

    what = f"vegetation {names(paved)} has an impervious fraction"
    name = text(case.config, "VEGETATION", ROUTING_FILE)
    if not name:
        return stops(f"{what}, but [VEGETATION] {ROUTING_FILE} is missing or empty; {EXIT_51}",
                     entry=ROUTING_FILE)
    if not any(v > 0 for v in fractions.values()):
        return CheckOutput("DHSVM reads no routing file: no impervious fraction is above 0")
    path = case.start_path(name)
    try:
        content = path.read_bytes()
    except OSError:
        return stops(f"{what}, but {name} cannot be opened; DHSVM stops ('This file was not "
                     "found', exit 3)", entry=ROUTING_FILE)
    return _routing(case, fractions, name, content, stops)


def _routing(case: DhsvmCase, fractions: dict[int, float], name: str, content: bytes,
             stops: Callable[..., CheckOutput]) -> CheckOutput:
    """The records of the routing file: row and column of a basin cell, row and column of the
    cell that gets its runoff (InitNetwork.c:176-196)."""
    tokens = content.split()
    bad = next((k for k, t in enumerate(tokens) if not INTEGER.fullmatch(t)), None)
    numbers = [int(t) for t in tokens[:bad]]
    records = np.array(numbers[: len(numbers) // 4 * 4], dtype=np.int64).reshape(-1, 4)
    cells = np.argwhere(case.mask)
    n = min(len(records), len(cells))
    wrong = np.flatnonzero((records[:n, :2] != cells[:n]).any(axis=1))
    if len(wrong):
        k = int(wrong[0])
        row, col = cells[k].tolist()
        hint = ""
        if (records[:n, 1::-1] == cells[:n]).all():
            hint = " Row and column look swapped."
        return stops(f"record {k + 1} of {name} is for row {records[k, 0]}, column "
                     f"{records[k, 1]}, but basin cell {k + 1} is at row {row}, column {col}."
                     f"{hint} The file needs one record for every basin cell, row by row; DHSVM "
                     "stops (exit 64)", record=k + 1)
    if len(records) < len(cells):
        if bad is not None:
            return stops(f"record {bad // 4 + 1} of {name} is not four whole numbers "
                         f"({tokens[bad].decode('latin-1')!r}); DHSVM stops (exit 64)",
                         record=bad // 4 + 1)
        return stops(f"{name} has {len(records)} records for {len(cells)} basin cells; DHSVM "
                     "stops (exit 63)", records=len(records))
    share = np.zeros(256)
    for cls, v in fractions.items():
        if 0 < cls < 256:
            share[cls] = v
    paved = share[case.veg_type[case.mask]] > 0
    metrics = {"basin_cells": len(cells), "impervious_cells": int(paved.sum())}
    summary = f"{int(paved.sum())} of {len(cells)} basin cells have impervious area"
    if case.network_reason is not None:
        return CheckOutput(f"{summary}; without a stream network DHSVM does not route its "
                           "runoff", metrics=metrics)
    g = case.grid
    channel = np.zeros((g.nrows, g.ncols), dtype=bool)
    for rc in case.cells.values():
        channel[rc[:, 0], rc[:, 1]] = True
    paved &= ~channel[case.mask]  # a cell with a channel keeps its runoff
    source, target = cells[paved], records[: len(cells)][paved][:, 2:]
    inside = ((target >= 0) & (target < (g.nrows, g.ncols))).all(axis=1)
    lost, dry = np.zeros(len(target), bool), np.zeros(len(target), bool)
    rows, cols = target[inside].T
    lost[inside] = ~case.mask[rows, cols]
    dry[inside] = case.mask[rows, cols] & ~channel[rows, cols]
    findings = []
    for bad, message in (
        (~inside, "go to a cell outside the grid; DHSVM writes there without a test, and "
                  "crashes or damages other data"),
        (lost, "go to a cell outside the basin; DHSVM accepts that, and the water is lost"),
        (dry, "go to a cell without a channel; DHSVM accepts that, and the water runs over the "
              "land from there"),
    ):
        if bad.any():
            first, there = source[bad][0].tolist(), target[bad][0].tolist()
            findings.append(Finding(
                VEG_005.id, Severity.ERROR,
                f"in {name} the runoff of {int(bad.sum())} of {len(target)} impervious cells "
                f"without a channel would {message}. First: row {first[0]}, column {first[1]}, "
                f"to row {there[0]}, column {there[1]}",
                where={"n_cells": int(bad.sum()),
                       "cells": source[bad][:CAP].tolist()}, level="L1"))
    return CheckOutput(summary=summary, findings=findings, metrics=metrics)


# ------------------------------------------------------------------ VEG-006
VEG_006 = RuleInfo(
    id="DHSVM-VEG-006",
    title="The canopy fits DHSVM's wind profile, from the ground to the reference height",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM computes the wind in and below a canopy from the wind at the reference height, "
        "with a displacement height of 0.63 and a roughness length of 0.13 times the height of "
        "the canopy. It stops if the trunk space of a class ends below 0.76 times the height "
        "of its understory (L0), and that is all it tests. A canopy too high for the reference "
        "height makes the wind 0, negative or NaN (L1). Heights in centimetres do that, and so "
        "does a reference height of 10 m, for which gridded forcing usually gives the wind, "
        "over trees of 14 m or more. An understory of height 0 has no roughness, and the "
        "resistance of the air above it is infinite (L1). The reference height belongs above "
        "the canopy (L2)."
    ),
    evidence=(
        Evidence(
            "CalcAerodynamic takes the logarithm of (reference height - 0.63 h) / (0.13 h) for "
            "a canopy of height h: 0 where the reference height is 0.76 h, negative below that "
            "and NaN below 0.63 h. It is error 48 if trunk space times h is below 0.76 times "
            "the height of the understory, or below the roughness of the ground if there is "
            "none. This happens for every class of the table when DHSVM reads it.",
            Status.VERIFIED_SOURCE,
            SRC + "CalcAerodynamic.c:78-204; constants.h:26, 56; InitTables.c:587-595",
        ),
        Evidence(
            "Chiwawa with a trunk space that ends 0.375 m above the ground, over an understory "
            "of 0.5 m, or with an overstory of height 0 stops with exit status 48.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_dhsvm_stops_on_vegetation_entries (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with its heights in centimetres, or with trees of 20 m and a reference "
            "height of 10 m, gives NaN: a water balance of NaN with exit status 0, or a stop "
            "with exit status 47, 'Table index out of bounds'. With trees of 20 m and a "
            "reference height of 15 m, 0.75 times as high, DHSVM runs to the end without a new "
            "warning and computes negative transpiration: against 75 m the outlet has 8.4% more "
            "flow over a year, from November to March 21% more. With 18 m two days have nearly "
            "the same evapotranspiration as with 75 m, but a year has 7.3% less flow.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_canopy_above_the_reference_height; the years by hand (2026-12-26)",
        ),
        Evidence(
            "With an understory of height 0 Chiwawa runs to the end with exit status 0 and the "
            "same warnings. The resistance of the air is infinite, so the canopy resistance no "
            "longer matters, and the understory transpires over 20% more in two days. Over a "
            "year the outlet has 0.9% less flow, from November to March 6.9% less.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CalcAerodynamic.c:119-122, 146-172; EvapoTranspiration.c:151-153; " + RUNS
            + "test_an_understory_of_height_0_transpires_too_much; the year by hand "
            "(2026-12-26)",
        ),
    ),
    mutations=("canopy-height-cm",),
)


def _lowest_wind(height: float) -> np.float32:
    """0.76 times the height of a canopy, where DHSVM's logarithmic wind profile is 0: its
    displacement height plus its roughness length, two C floats (constants.h:26, 56)."""
    return np.float32(0.63 * height) + np.float32(0.13 * height)


@register(MODEL, VEG_006)
def check_veg_006(case: DhsvmCase, params: dict) -> CheckOutput:
    veg = _read(case)
    content = text(case.config, "CONSTANTS", "Reference Height")
    reference = c_float(content)
    if reference is None:
        raise NotApplicable("[CONSTANTS] Reference Height is not a number (see DHSVM-CFG-005)")
    ground = c_float(text(case.config, "CONSTANTS", "Ground Roughness")) or 0.0
    heights = veg.rows("Height", used=False)
    trunks = veg.rows("Trunk Space", used=False)
    problems: list[tuple[Severity, str, str, int, float]] = []
    tallest = []
    for c in veg.classes:
        if not c.layers or len(heights.get(c.index, [])) != c.layers:
            continue
        height = heights[c.index]
        top, listed = height[0], " and ".join(f"{h:g}" for h in height)
        if c.overstory and c.index in trunks:
            lower = _lowest_wind(height[1]) if c.understory else np.float32(ground)
            free = np.float32(trunks[c.index][0]) * np.float32(top)
            if free < lower:
                below = (f"0.76 times the height of the understory ({height[1]:g} m)"
                         if c.understory else "the roughness of the ground")
                problems.append((
                    Severity.ERROR, "L0",
                    f"the trunk space of vegetation {{}} ends {free:g} m above the ground "
                    f"({trunks[c.index][0]:g} times {top:g} m), below {below}; DHSVM stops "
                    "('Trunk space height below \"center\" of lower boundary', exit 48)",
                    c.index, float(free)))
                continue
        if c.index not in veg.used:
            continue
        if not all(0 < h < math.inf for h in height):
            problems.append((
                Severity.ERROR, "L1",
                f"the height of vegetation {{}} is {listed} m. DHSVM takes it without a "
                "message, but its wind profile needs a height above 0: the resistance of the "
                "air becomes infinite or NaN", c.index, min(height)))
            continue
        tallest.append(top)
        if np.float32(reference) <= _lowest_wind(top):
            problems.append((
                Severity.ERROR, "L1",
                f"the canopy of vegetation {{}} is {top:g} m high, too high for the wind "
                f"reference height of {reference:g} m: DHSVM's profile gives a wind of 0 at "
                "0.76 times the canopy height, a negative one below it and NaN below 0.63 "
                "times", c.index, top))
        elif reference < top:
            problems.append((
                Severity.WARNING, "L2",
                f"the canopy of vegetation {{}} is {top:g} m high, above the wind reference "
                f"height of {reference:g} m. DHSVM takes the wind of the forcing as the wind at "
                "the reference height, above the canopy", c.index, top))
    findings = _grouped(problems, VEG_006.id, "Height")
    return CheckOutput(
        summary=(f"wind reference height {reference:g} m; canopies in the basin "
                 f"{span(tallest)} m high" if tallest else
                 f"wind reference height {reference:g} m; no canopy to compare it with"),
        findings=findings,
        metrics={"reference_height_m": reference, "canopy_heights_m": sorted(tallest)})


# ------------------------------------------------------------------ VEG-007
GAP_MAP = "Canopy Gap Map File"
VEG_007 = RuleInfo(
    id="DHSVM-VEG-007",
    title="Canopy gaps fit into their cells, and their map holds diameters in metres",
    level="L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "With Canopy Gapping = TRUE DHSVM reads the diameter of a round gap for each cell, in "
        "metres, and computes the snow and the water of the gap beside those of the forest around "
        "it. The area of the gap must not exceed that of the cell. DHSVM tests that in its first "
        "time step, for an error that it has no text for, and crashes without a word on gaps "
        "(L1). It takes 1 for a gap of 1 m, so a map that marks the cells with a gap by 1 has "
        "next to no effect (L2). A number that is not above 0 is no gap, and a cell without an "
        "overstory has none whatever the map says. Applies with Canopy Gapping = TRUE only."
    ),
    evidence=(
        Evidence(
            "InitCanopyGapMap reads one 4-byte float for each cell, and sets it to 0 where the "
            "vegetation class has no overstory. MassEnergyBalance calls ReportError with 72 if "
            "the area of the gap is above that of the cell. ReportError has texts up to 70.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTerrainMaps.c:819-862; MassEnergyBalance.c:120-138; ReportError.c:23-101",
        ),
        Evidence(
            "PNNL's Lawler case has a gap of 60 m in a cell of 90 m. With 101.5 m, 0.999 times "
            "the area of the cell, DHSVM runs to the end. With 101.6 m, or 197 for 60 m in feet, "
            "it crashes (SIGSEGV). The gap matters: the snow water reaches 175 mm with 60 m, 233 "
            "mm with 80 m, and 103 mm without a gap.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_lawler.py::test_the_diameter_of_a_canopy_gap (2026-12-27)",
        ),
        Evidence(
            "With 1 in the map, as in a map of ones and zeros, the snow water of that case is the "
            "same as without a gap, to 0.1 mm, and -9999 and nan are no gap. In the synthetic case "
            "of the tests a gap in a cell without an overstory changes no output.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_lawler.py::test_the_diameter_of_a_canopy_gap; "
            "tests/test_dhsvm_input.py::test_a_canopy_gap_needs_an_overstory (2026-12-27)",
        ),
    ),
    mutations=("gap-wider-than-its-cell",),
    params={"min_gap_m": 2.0},
)


@register(MODEL, VEG_007)
def check_veg_007(case: DhsvmCase, params: dict) -> CheckOutput:
    if not case.flag("Canopy Gapping"):
        return CheckOutput("the setup has no canopy gaps (Canopy Gapping is not TRUE)")
    g = case.grid
    try:
        diameter = read_bin_map(case.path("VEGETATION", GAP_MAP), g.nrows, g.ncols, F4).data
    except MapReadError as e:
        raise NotApplicable(f"{e} (see DHSVM-MAP-001)") from e
    trees = {t.index for t in case.veg_types
             if text(case.config, "VEGETATION", f"Overstory Present {t.index}")[:4] == "TRUE"}
    with np.errstate(invalid="ignore"):
        gap = case.mask & (diameter > 0)
    forest = np.isin(case.veg_type, sorted(trees))
    bare, gap = gap & ~forest, gap & forest
    most = 2 * math.sqrt(g.cellsize**2 / math.pi)
    findings = []

    def report(cells: np.ndarray, severity: Severity, level: str, message: str) -> None:
        """``{}`` in the message stands for the diameters."""
        if not cells.any():
            return
        places, there = np.argwhere(cells), [float(v) for v in diameter[cells]]
        findings.append(Finding(
            VEG_007.id, severity,
            f"{len(places)} of {int((gap | bare).sum())} canopy gaps "
            f"{message.format(span(there))}; first at row {places[0][0]}, column {places[0][1]}",
            where={"entry": GAP_MAP, "cells": places[:CAP].tolist()},
            values={"n_cells": len(places), "min": min(there), "max": max(there)}, level=level))

    wide = gap & (math.pi * (diameter.astype(float) / 2) ** 2 > g.cellsize**2)
    report(wide, Severity.ERROR, "L1",
           f"are larger than their cell: {{}} m in diameter, where {most:.2f} m have the area of a "
           f"cell of {g.cellsize:g} m. DHSVM crashes in its first time step, because it has no "
           "text for its error 72")
    report(gap & (diameter < params["min_gap_m"]), Severity.WARNING, "L2",
           "have a diameter of {} m. DHSVM wants metres: a map with 1 where there is a gap has "
           "next to no effect")
    report(bare, Severity.INFO, "L1",
           "lie in cells whose vegetation has no overstory. DHSVM drops them and does not say so")
    n = int(gap.sum())
    return CheckOutput(
        summary=(f"{n} of {int(case.mask.sum())} basin cells have a canopy gap, of "
                 f"{span([float(v) for v in diameter[gap]])} m; {most:.2f} m fit into a cell"
                 if n else "no basin cell has a canopy gap"),
        findings=findings,
        metrics={"cells_with_a_gap": n, "without_overstory": int(bare.sum()),
                 "largest_that_fits_m": most})
