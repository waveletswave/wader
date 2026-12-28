"""The rule on the numbers of [AREA] and [CONSTANTS] (DHSVM-CFG-005).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/). Percentages are the
change of the flow at the outlet of Chiwawa, over the year from October 1970 without its first
five days; the second number of a pair is that of November to March.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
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
from wader.models.dhsvm.config import c_float, c_int
from wader.models.dhsvm.entries import default
from wader.models.dhsvm.maps import constant_in_basin
from wader.models.dhsvm.met import deg2utm
from wader.models.dhsvm.rules.table import EXIT_51, joined, missing, span, text

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_input.py::"
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"

CFG_005 = RuleInfo(
    id="DHSVM-CFG-005",
    title="The numbers of [AREA] and [CONSTANTS] are there, possible and in DHSVM's units",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM stops if a number is missing or is no number (L0), but what the numbers are it "
        "hardly looks at. Shares of 1 in percent and lengths in millimetres it takes as they are "
        "(L1, or L2 if the number is only unlikely). With the least albedo of melting snow in "
        "percent the snow of Chiwawa hardly melts, and DHSVM ends as after a run that went well. "
        "The rule also asks whether the centre of the basin, from which DHSVM has its sun, lies on "
        "the grid, and whether the basin mask holds the value that means 'outside', and another "
        "one: DHSVM also runs without a single basin cell. The rules on "
        "the clock (DHSVM-CFG-001) and on the weather (DHSVM-MET-003) have the other numbers of "
        "these sections. `Snow LAI Multiplier` has to be there, and has no effect."
    ),
    evidence=(
        Evidence(
            "InitConstants and InitMappedConstants read each number with CopyFloat, CopyDouble, "
            "CopyInt or CopyUChar, which only ask whether it is one. The one value that they test "
            "is Gap Wind Adj Factor.",
            Status.VERIFIED_SOURCE,
            SRC + "InitConstants.c:456-585, 593-743; GetInit.c:311-399",
        ),
        Evidence(
            "The limits for a warning are wider than what PNNL's INPUT files have: roughness of "
            "snow 0.01 and 0.03 m, water capacity 0.01 and 0.06, rain LAI multiplier 0.0001 m, "
            "least intercepted snow 0.001 and 0.005 m, surface layer 0.125 m.",
            Status.VERIFIED_SOURCE,
            "DHSVM-PNNL@e6f333d TestCase/Chiwawa/INPUT.Chiwawa.Baseline, "
            "TestCase/Lawler/config/Input.Lawler.Gap",
        ),
        Evidence(
            "Chiwawa over a year: Albedo Melting Min = 30 for 0.3 leaves 1,437 mm of snow water at "
            "the end instead of 138 mm, and the outlet has -95.7% / -24.1%. Snow Water Capacity = "
            "6 for 0.06 gives -4.7% / -23.8%, Rain LAI Multiplier = 0.1 for 0.0001 -1.3% / -17.4%, "
            "Snow Roughness = 30 for 0.03 +1.8% / +14.0%. Exit status 0 and the same warnings each "
            "time. With Rain LAI Multiplier = 0 evapotranspiration is NaN after 22 days.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_impossible_constants, "
            "::test_dhsvm_and_the_mutants_of_the_input[albedo-in-percent]; the years by hand "
            "(2026-12-27)",
        ),
        Evidence(
            "Fresh Snow Albedo = 85, Albedo Accumulation Lambda = 95 and Albedo Accumulation Min = "
            "40 stop Chiwawa within its first month, with exit status 47 and 'Table index out of "
            "bounds', which names a temperature.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
        Evidence(
            "DHSVM's snow model divides by the water of the surface layer. With Max Surface Snow "
            "Layer Depth = 0 it stops at the first snow, exit status 47.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "SnowMelt.c:112-145; " + RUNS + "test_impossible_constants (2026-12-27)",
        ),
        Evidence(
            "Nothing uses the variable that Snow LAI Multiplier goes into. Ground Roughness is for "
            "cells without an understory, and for the heat flux of the soil.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "globals.c:21; InitConstants.c:542; CalcAerodynamic.c:89-119; "
            "MassEnergyBalance.c:558-566; " + RUNS + "test_two_constants_have_no_effect "
            "(2026-12-27)",
        ),
        Evidence(
            "A cell belongs to the basin if its value in the mask is not Outside Basin Value, of "
            "which DHSVM keeps 8 bits. With a value that the mask does not hold it computes the "
            "whole grid. Chiwawa stops then, exit status 255, because the soil depth outside its "
            "basin is -9999. If all cells hold it, DHSVM ends with exit status 0 and a water "
            "balance of NaN.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "settings.h:27; GetInit.c:383-399; "
            + RUNS + "test_a_mask_without_a_basin, "
            "::test_an_outside_value_that_the_mask_does_not_hold, "
            "::test_dhsvm_and_the_mutants_of_the_input[outside-value-not-in-mask] (2026-12-27)",
        ),
        Evidence(
            "With canopy gaps and a Gap Wind Adj Factor that is not above 0 and at most 1 DHSVM "
            "asks for the text of error 74, beyond the 70 that there are, and crashes. With Extent "
            "= POINT it marks the cell of the point in the mask without asking whether it is on "
            "the grid, and crashes too.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitConstants.c:496-505, 573-578; ReportError.c:94-101; "
            + RUNS + "test_numbers_that_dhsvm_does_not_accept (2026-12-27)",
        ),
        Evidence(
            "With 6,000 random sets of constants on a small case, at three temperatures, DHSVM "
            "stopped or gave NaN only where this rule has an error.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
    ),
    mutations=("albedo-in-percent", "outside-value-not-in-mask"),
    params={"max_roughness_m": 0.1, "max_snow_water_capacity": 0.2,
            "min_rain_lai_multiplier_m": 1e-5, "max_rain_lai_multiplier_m": 1e-3,
            "max_min_intercepted_snow_m": 0.05, "max_surface_layer_m": 0.5,
            "min_fresh_albedo": 0.5, "max_center_km": 5.0},
)


@dataclass(frozen=True)
class Constant:
    """One number of [CONSTANTS] and what it can be."""

    key: str
    unit: str = ""
    low: float = 0.0  # what is not above it is impossible
    zero: bool = False  # 0 itself is possible
    high: float = math.inf  # what is above it is impossible
    does: str = ""  # what DHSVM does with an impossible one
    least: str = ""  # the parameters that bound the plausible values
    most: str = ""
    want: str = ""
    mapped: bool = False  # can be a map


_STOPS = ("DHSVM takes it, and stops with an unrelated error 47 ('Table index out of bounds') when "
          "the snow gets colder or warmer than its table goes")
_CONSTANTS = (
    Constant("Snow Roughness", "m", does="DHSVM's logarithmic wind profile over snow has no value "
             "there", most="max_roughness_m", want="It is a length in metres, about 0.001 to "
             "0.03"),
    Constant("Snow Water Capacity", zero=True, high=1, does=_STOPS,
             most="max_snow_water_capacity",
             want="It is the share of water that snow holds, about 0.01 to 0.1"),
    Constant("Rain LAI Multiplier", "m", does="DHSVM divides by the water that the canopy can "
             "hold, and evapotranspiration can become NaN",
             least="min_rain_lai_multiplier_m", most="max_rain_lai_multiplier_m",
             want="It is the water that a leaf area of 1 holds, about 0.0001 m"),
    Constant("Min Intercepted Snow", "m", zero=True, does="no canopy can hold less than nothing",
             most="max_min_intercepted_snow_m",
             want="It is a depth of water in metres, about 0.001 to 0.005"),
    Constant("Max Surface Snow Layer Depth", "m", does="DHSVM divides by the water of that "
             "layer and stops at the first snow ('Table index out of bounds', exit 47)",
             most="max_surface_layer_m", want="It is a depth of water in metres, 0.125 by default"),
    Constant("Fresh Snow Albedo", high=1, does=_STOPS, least="min_fresh_albedo",
             want="Fresh snow reflects about 0.8 to 0.95 of the light", mapped=True),
    Constant("Albedo Accumulation Lambda", high=1, does=_STOPS, mapped=True),
    Constant("Albedo Melting Lambda", high=1, does="DHSVM takes it, and the albedo of melting snow "
             "is no number from 0 to 1", mapped=True),
    # below 0 there is no least albedo, and PNNL's INPUT files give -9999 for that
    Constant("Albedo Accumulation Min", low=-math.inf, zero=True, high=1, does=_STOPS,
             mapped=True),
    Constant("Albedo Melting Min", low=-math.inf, zero=True, high=1, does="DHSVM takes it, and old "
             "snow gives off more light than it gets, so it hardly melts", mapped=True),
)


def _issue(message: str, entry: str, level: str, severity: Severity = Severity.ERROR,
           **values: float) -> Finding:
    return Finding(CFG_005.id, severity, message, where={"entry": entry}, values=values,
                   level=level)


def _number(case: DhsvmCase, section: str, key: str,
            whole: bool = False) -> tuple[float | None, Finding | None]:
    """A number of the INPUT as DHSVM stores it, or the finding that it has none."""
    content = text(case.config, section, key)
    value = c_int(content) if whole else c_float(content)
    if value is not None:
        with np.errstate(over="ignore"):
            return (value if whole else float(np.float32(value))), None
    if not content:
        return None, missing(CFG_005.id, section, key.upper())
    return None, _issue(f"[{section}] {key} = {content!r} is not "
                        f"{'an integer' if whole else 'a number'}; {EXIT_51}", key, "L0")


# ------------------------------------------------------------------ the grid
def _area(case: DhsvmCase, params: dict) -> Iterator[Finding]:
    system = text(case.config, "AREA", "Coordinate System")
    if not system:
        yield missing(CFG_005.id, "AREA", "COORDINATE SYSTEM")
    got: dict[str, float] = {}
    for key, whole in (("Extreme North", False), ("Extreme West", False),
                       ("Number of Rows", True), ("Number of Columns", True),
                       ("Grid Spacing", False)):
        value, problem = _number(case, "AREA", key, whole)
        if problem:
            yield problem
        elif whole and value <= 0:
            does = ("stops ('Cannot allocate enough memory', exit 1)" if value < 0 else
                    "stops at the first record of the stream map, or crashes")
            yield _issue(f"[AREA] {key} = {value}: there is no such grid. DHSVM {does}", key,
                         "L0" if value < 0 else "L1")
        elif not math.isfinite(value) or key == "Grid Spacing" and value <= 0:
            yield _issue(f"[AREA] {key} = {value:g} is not possible. DHSVM takes it, and finds no "
                         "place for its weather stations on such a grid", key, "L1")
        else:
            got[key] = value
    if case.option("Extent")[:5] == "POINT":
        yield from _point(case, got)
    if len(got) == 5 and system[:3].upper() == "UTM":
        yield from _center(case, got, params["max_center_km"])


def _point(case: DhsvmCase, area: dict[str, float]) -> Iterator[Finding]:
    """The one cell that DHSVM computes with Extent = POINT (InitConstants.c:496-505)."""
    place = []
    for key in ("Point North", "Point East"):
        value, problem = _number(case, "AREA", key)
        if problem:
            yield problem
        else:
            place.append(value)
    if len(place) < 2 or len(area) < 5:
        return
    size = area["Grid Spacing"]
    row = math.floor((area["Extreme North"] - place[0]) / size)
    col = math.floor((place[1] - area["Extreme West"]) / size)
    if not (0 <= row < area["Number of Rows"] and 0 <= col < area["Number of Columns"]):
        yield _issue(
            f"the point of [AREA], {place[0]:.0f} north and {place[1]:.0f} east, does not lie on "
            "the grid. DHSVM does not test that and writes into memory that is not its own",
            "Point North", "L1")


def _center(case: DhsvmCase, area: dict[str, float], most: float) -> Iterator[Finding]:
    """Whether the place of the sun is that of the grid, in a UTM zone around it."""
    where = [c_float(text(case.config, "AREA", f"Center {k}")) for k in ("Latitude", "Longitude")]
    if None in where or not (abs(where[0]) < 84 and abs(where[1]) <= 360):
        return  # DHSVM-CFG-001 has these entries, and UTM ends at 84 degrees
    zone = math.floor((where[1] + 180) / 6) + 1
    south = area["Extreme North"] - area["Number of Rows"] * area["Grid Spacing"]
    east = area["Extreme West"] + area["Number of Columns"] * area["Grid Spacing"]
    away = []
    for z in (zone - 1, zone, zone + 1):
        x, y = deg2utm(*where, z)
        away.append(math.hypot(max(0.0, area["Extreme West"] - x, x - east),
                               max(0.0, south - y, y - area["Extreme North"])) / 1000)
    if min(away) > most:
        yield _issue(
            f"Center Latitude = {where[0]:g} and Center Longitude = {where[1]:g} lie "
            f"{min(away):,.0f} km beside the grid that the other entries of [AREA] describe. "
            "DHSVM takes its sun from the first two and its stations from the others, and does "
            "not compare them", "Center Latitude", "L2", Severity.WARNING, distance_km=min(away))


# ------------------------------------------------------------------ the constants
def _values_of(case: DhsvmCase, k: Constant) -> tuple[list[float], Finding | None]:
    """The least and the greatest value of a constant in the basin."""
    content = text(case.config, "CONSTANTS", k.key)
    if not k.mapped or not content or c_float(content) is not None:
        value, problem = _number(case, "CONSTANTS", k.key)
        # an entry with a default may be missing, but not empty (GetInit.c:59-76)
        default = case.config.entry("CONSTANTS", k.key) is None and default_of(k.key)
        return ([] if value is None else [value]), None if default else problem
    cells = constant_in_basin(case, k.key)
    if cells is None or not cells.size:
        return [], None
    return [float(cells.min()), float(cells.max())], None


def default_of(key: str) -> str:
    return default("CONSTANTS", key.upper())


def _constants(case: DhsvmCase, params: dict) -> tuple[list[Finding], dict[str, list[float]]]:
    findings, got = [], {}
    for k in _CONSTANTS:
        values, problem = _values_of(case, k)
        if problem:
            findings.append(problem)
        if not values:
            continue
        got[k.key] = values
        low, high = values[0], values[-1]
        said = (f"[CONSTANTS] {k.key} is {span(values)}{' ' + k.unit if k.unit else ''}"
                + (" in the basin" if len(values) > 1 else ""))
        out = not (math.isfinite(low) and math.isfinite(high))
        if out or low < k.low or low == k.low and not k.zero or high > k.high:
            hint = " A percentage?" if k.high == 1 < high <= 100 else ""
            findings.append(_issue(f"{said}, which is not possible: {k.does}.{hint}"
                                   + (f" {k.want}" if k.want else ""), k.key, "L1",
                                   min=low, max=high))
        elif k.most and high > params[k.most]:
            findings.append(_issue(f"{said}, above {params[k.most]:g}. {k.want}", k.key, "L2",
                                   Severity.WARNING, min=low, max=high))
        elif k.least and low < params[k.least]:
            findings.append(_issue(f"{said}, below {params[k.least]:g}. {k.want}", k.key, "L2",
                                   Severity.WARNING, min=low, max=high))
    return findings, got


def _least_albedo(got: dict[str, list[float]]) -> Iterator[Finding]:
    fresh = got.get("Fresh Snow Albedo") or [float(default_of("Fresh Snow Albedo"))]
    for key in ("Albedo Accumulation Min", "Albedo Melting Min"):
        if key in got and fresh[0] <= 1 and fresh[-1] < got[key][0] <= 1:
            yield _issue(
                f"[CONSTANTS] {key} = {got[key][0]:g} is above the albedo of fresh snow, "
                f"{fresh[-1]:g}: the snow is brightest when it is old", key, "L1",
                Severity.WARNING)


def _other(case: DhsvmCase) -> Iterator[Finding]:
    """Constants that depend on something else, or that only have to be there."""
    c = case.config
    for key in ("Rain Threshold", "Snow Threshold"):  # their values: DHSVM-MET-003
        if not text(c, "CONSTANTS", key):
            yield missing(CFG_005.id, "CONSTANTS", key.upper())
    for key in ("Reference Height", "Snow LAI Multiplier"):
        value, problem = _number(case, "CONSTANTS", key)
        if problem:
            yield problem
        elif key == "Reference Height" and not (value > 0 and math.isfinite(value)):
            yield _issue(f"[CONSTANTS] {key} = {value:g} m is not possible: there is no wind at "
                         "that height", key, "L1")
    value, problem = _number(case, "CONSTANTS", "Ground Roughness")
    if problem:
        yield problem
    elif not (value > 0 and math.isfinite(value)):
        yield _ground(case, value)
    if case.flag("Canopy Gapping"):
        key = "Gap Wind Adj Factor"
        value, problem = _number(case, "CONSTANTS", key)
        if problem:
            yield problem
        elif not 0 < value <= 1:
            yield _issue(
                f"[CONSTANTS] {key} = {value:g} is not above 0 and at most 1. DHSVM wants to stop "
                "with error 74, for which it has no text, and crashes when it looks for that"
                if math.isfinite(value) else
                f"[CONSTANTS] {key} = {value:g} is not a number that DHSVM can use, but it takes "
                "it", key, "L1")
    if case.flag("Snow Sliding"):
        for key in ("Snowslide Parameter1", "Snowslide Parameter2"):
            value, problem = _number(case, "CONSTANTS", key)
            if problem:
                yield problem
            elif not (value > 0 and math.isfinite(value)):
                yield _issue(f"[CONSTANTS] {key} = {value:g} is not above 0, and a slope then "
                             "holds no snow, or the more snow the steeper it is", key, "L1")


def _ground(case: DhsvmCase, value: float) -> Finding:
    """Ground Roughness is for cells without an understory (CalcAerodynamic.c:89-93, 115-118)
    and for the heat flux of the soil (MassEnergyBalance.c:558-566)."""
    key = "Ground Roughness"
    said = (f"[CONSTANTS] {key} = {value:g} m is not possible: the logarithmic wind profile over "
            "the ground has no value there")
    try:
        bare = {t.index for t in case.veg_types if not _understory(case, t.index)}
        used = bool(bare & {int(v) for v in np.unique(case.veg_type[case.mask])})
    except (InputProblem, NotApplicable):
        used = True
    if used or case.flag("Sensible Heat Flux"):
        return _issue(said, key, "L1")
    return _issue(f"{said}. All cells of the basin have an understory, so DHSVM does not use it "
                  "here", key, "L1", Severity.INFO)


def _understory(case: DhsvmCase, cls: int) -> bool:
    return text(case.config, "VEGETATION", f"Understory Present {cls}")[:4] == "TRUE"


def _outside(case: DhsvmCase) -> Iterator[Finding]:
    """The value of the mask that means "outside the basin" (settings.h:27)."""
    key = "Outside Basin Value"
    value, problem = _number(case, "CONSTANTS", key, whole=True)
    if problem:
        yield problem
        return
    kept = value & 0xFF
    said = f"[CONSTANTS] {key} = {value}" + (
        "" if kept == value else f", of which DHSVM keeps the last 8 bits, {kept},")
    try:
        values = sorted(int(v) for v in np.unique(case.mask_values))
    except (InputProblem, NotApplicable):
        return
    if values == [kept]:
        yield _issue(f"{said} is the value of every cell of the basin mask, so there is no basin. "
                     "DHSVM runs to the end with exit status 0, and its water balance is NaN", key,
                     "L1")
    elif kept not in values and len(values) > 1:
        has = ", ".join(map(str, values[:6])) + (" and more" if len(values) > 6 else "")
        yield _issue(f"{said} does not occur in the basin mask, which holds {has}. DHSVM takes "
                     "every cell of the grid for basin", key, "L1")
    elif kept != value:
        yield _issue(said.rstrip(","), key, "L1", Severity.INFO)


@register(MODEL, CFG_005)
def check_cfg_005(case: DhsvmCase, params: dict) -> CheckOutput:
    found, got = _constants(case, params)
    findings = joined([*_area(case, params), *found, *_least_albedo(got), *_other(case),
                        *_outside(case)])
    bad = [f for f in findings if f.severity > Severity.INFO]
    stops = sum(len(f.where.get("entries", [1])) for f in bad if f.level == "L0")
    if stops:
        summary = f"DHSVM does not accept {stops} of the numbers"
    elif bad:
        summary = f"DHSVM accepts the numbers, but {len(bad)} of them are impossible or odd"
    else:
        summary = "every number is there and plausible"
    numbers = {k: [float(f"{x:.6g}") for x in v] for k, v in got.items()}
    return CheckOutput(summary, findings,
                       {k: v[0] if len(v) == 1 else v for k, v in numbers.items()})
