"""What the state files hold: the water in the soil and on the ground (DHSVM-STA-003), and the
snow with the water on the canopy (DHSVM-STA-004).

Whether the files are there and have the right size is the matter of DHSVM-STA-001 (``sta.py``).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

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
from wader.models.dhsvm.config import c_float
from wader.models.dhsvm.flow import dead_ends
from wader.models.dhsvm.rules.drainage import ways_and_channels
from wader.models.dhsvm.rules.met import IN_TABLE, TABLE
from wader.models.dhsvm.states import (
    CANOPY,
    SNOW,
    SNOW_SETS,
    SOIL,
    SoilStart,
    read_state,
    soil_table,
    start_of_soil,
)

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_states.py::"
CAP = 20  # cells listed per finding
TINY = 1e-6  # m, or m3/m3: less than this is no water
MISSING = -9999  # what DHSVM itself writes where a state has no number (StoreModelState.c)
ANY_NUMBER = np.errstate(invalid="ignore", over="ignore")  # a state can hold any bytes

# ------------------------------------------------------------------ STA-003
STA_003 = RuleInfo(
    id="DHSVM-STA-003",
    title="The soil state holds water that the soil of each basin cell can hold",
    level="L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM starts from the water contents in Soil.State, one for each root zone and one for "
        "the soil below the roots, and from the water on the ground. Whatever these numbers are, "
        "it runs to the end with exit status 0. With nan its water balance is NaN. A water "
        "content below 0, such as the mark -9999 for missing data, becomes the wilting point in a "
        "root zone and 0 below the roots, and water below 0 on the ground is taken out of the "
        "uppermost root zone. Water that does not fit into the pores is dropped: that happens to "
        "a state in percent or in mm, and to one that was made for a soil with more pores. If the "
        "soil below the roots holds less than its field capacity, it gives no water to the "
        "neighbours of the cell or to a channel until rain has made up for that. The source means "
        "to fill it up at the start, but does not. DHSVM never writes such a state itself, unless "
        "it started from one. Water on the ground that is not in one of the dead ends of "
        "DHSVM-NET-014 runs off in the first days. The rule judges all this with the soil tables "
        "and maps of this setup. `max_change_mm` is the water, as a mean over the basin, from "
        "which on it is an error that DHSVM drops it, and a warning that the soil lacks it or "
        "that DHSVM adds it to root zones drier than the wilting point. States that DHSVM writes "
        "itself have a little of the last. Not judged are the temperatures of the soil layers and "
        "the heat storage, which DHSVM never uses, and the water in the channels (Channel.State)."
    ),
    evidence=(
        Evidence(
            "InitModelState sets water contents below 0 to 0, and those of root zones below the "
            "wilting point of the lowest root zone to that. For the soil below the roots it "
            "compares with FCap[NSoil] of the cell, to raise it to the field capacity. Nothing "
            "ever gives that a value: the arrays are filled up to the last root zone, and the "
            "rest of their memory is 0.",
            Status.VERIFIED_SOURCE,
            SRC + "InitModelState.c:308-341; InitTerrainMaps.c:331-337, 338-403",
        ),
        Evidence(
            "Chiwawa with 0 in place of the 3,130 numbers below 0 that PNNL's state has for the "
            "soil below the roots gives the same output, byte for byte. With the field capacity "
            "in their place it gives another one.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_less_than_no_water_below_the_roots_counts_as_none (2026-12-28)",
        ),
        Evidence(
            "WaterTableDepth moves the water for which the soil below the roots has no room up "
            "into the root zones. What is left on top is dropped, and InitModelState only prints "
            "'WARNING:excess water in soil profile is ... m^3'. A state in percent gives the same "
            "output as one with a water content of 1 everywhere.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "WaterTableDepth.c:84-119; InitModelState.c:402-426; " + RUNS
            + "test_a_soil_state_in_percent (2026-12-28)",
        ),
        Evidence(
            "The water that this rule says DHSVM starts with is what DHSVM prints as its initial "
            "storage, and the water that it says is dropped is what DHSVM prints as excess water, "
            "for 400 random states of the synthetic case with channels that take no soil away. For "
            "23 changed states of Chiwawa the difference is 0.4 mm at most, of up to 1,081: the "
            "rule does not subtract the soil that a channel takes away from its cell.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_the_water_that_dhsvm_starts_with; Chiwawa by hand (2026-12-28)",
        ),
        Evidence(
            "With nan for the water below the roots in the only basin cell of PNNL's Lawler case "
            "DHSVM ends with exit status 0 and a water balance of NaN, and the channel gets "
            "0.1 mm or less where it got 163 to 240 mm over the winter, or NaN if the water on the "
            "ground is nan. On Chiwawa nan in a few cells makes the balance of the basin NaN, and "
            "the hydrograph does not show it.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_a_soil_state_without_a_number and "
            "::test_dhsvm_and_the_mutants_of_the_states (2026-12-28)",
        ),
        Evidence(
            "With -0.1 m of water on the ground the uppermost root zone of the Lawler case is left "
            "with -0.78 m3 in each m3 of soil after the first step, and two of its three setups "
            "end with a water balance of NaN.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MassEnergyBalance.c:481-534; UnsaturatedFlow.c:153-161; " + RUNS
            + "test_less_than_no_water_on_the_ground (2026-12-28)",
        ),
        Evidence(
            "Runs over one year on Chiwawa, all with exit status 0, and the flow at the outlet in "
            "the year and from November to March, without the first five days. PNNL's state lacks "
            "19.6 mm below the roots: made up for, it gives 1.6% and 6.0% more, 19.5 mm in the "
            "year. A soil at field capacity but for 1 mm below the roots gives 0.08% and 4.0% "
            "less, and but for 5 mm 0.42% and 18% less. With -9999 for all water contents the flow "
            "is 18% and 99.6% less, and with all of them in percent 25% and 306% more.",
            Status.VERIFIED_EXPERIMENT,
            "run by hand, not part of the test suite (2026-12-28)",
        ),
        Evidence(
            "States that DHSVM writes itself: 72 over a year on Chiwawa, from PNNL's state and "
            "from two others, and 44 over the winter of each Lawler setup. No root zone is above "
            "its porosity, and nothing is below 0. Root zones are below the wilting point by up to "
            "0.01, for which DHSVM adds 0.13 mm at most. Only the states that go back to PNNL's "
            "lack water below the roots: 19.3 mm in October, and still 15 mm in April.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_states_that_dhsvm_writes_pass (Lawler); Chiwawa by hand (2026-12-28)",
        ),
        Evidence(
            "The temperatures of the soil layers and the heat storage are written anew in every "
            "step before anything reads them. With nan, -9999 or 10,000 there the output is the "
            "same, byte for byte, with Sensible Heat Flux = TRUE and without. The surface "
            "temperature counts with TRUE only: nan there gives a water balance of NaN.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MainDHSVM.c:326-341; SensibleHeatFlux.c:49-59, 112, 141-153; " + RUNS
            + "test_what_dhsvm_uses_of_the_soil_state (2026-12-28)",
        ),
    ),
    mutations=("nan-in-soil-state", "nodata-in-soil-state", "soil-state-in-percent"),
    params={"max_change_mm": 1.0, "max_ground_water_mm": 10.0},
    reasons={
        "max_change_mm": (
            "Water that the soil lacks at the start is missing from the flow later. A year on "
            "Chiwawa with 1 mm less below the roots has 1.0 mm less flow. That is 0.08% of it, but "
            "4% of the 10 mm from November to March: take less for a study of low flow. States "
            "that DHSVM writes itself need 0.13 mm at most, so 1 mm is no false alarm"),
        "max_ground_water_mm": (
            "DHSVM's own runs have less on the ground that can run off, but at the height of a "
            "snowmelt: over a year on Chiwawa 1.5% of the time steps have more, all of them in "
            "May, and up to 22 mm. Raise it for a state of such a day. 10 mm more at the start of "
            "that year make 16% more flow in the first five days, 5% more from November to March "
            "and 0.5% more in all. PNNL's state of Chiwawa has 57.9 mm, and 53 of them run off in "
            "five days"),
    },
)


def _cells(case: DhsvmCase, some: np.ndarray) -> tuple[str, dict]:
    """``3 of 55046 basin cells have`` and the places of the first of them."""
    places = np.argwhere(case.mask)[some]
    n, total = len(places), len(some)
    said = f"{n} of {total} basin cell{'s' * (total != 1)} {'has' if n == 1 else 'have'}"
    return said, {"n_cells": n, "cells": places[:CAP].tolist()}


def _first(where: dict) -> str:
    row, column = where["cells"][0]
    return f"first at row {row}, column {column}"


def _mm(metres: np.ndarray) -> float:
    """A depth of water in each basin cell as a mean over the basin, in mm. A cell without a
    number counts as 0."""
    return float(np.where(np.isfinite(metres), metres, 0).mean(dtype="f8")) * 1000


def _said(number: float) -> str:
    return f"{number:,.0f}" if abs(number) >= 1000 else f"{number:.3g}"


def _in_layers(rows: np.ndarray) -> str:
    """Where in the soil something is; ``rows`` has True or False for each root zone from the
    top, and for the soil below them."""
    *roots, below = rows.tolist()
    zones = [str(k) for k, some in enumerate(roots, 1) if some]
    said = [] if not zones else ["in the root zones" if len(zones) == len(roots) > 1 else
                                 f"in root zone{'s' * (len(zones) > 1)} {' and '.join(zones)}"]
    return " and ".join([*said, *["below the roots"] * below])


@register(MODEL, STA_003)
@ANY_NUMBER
def check_sta_003(case: DhsvmCase, params: dict) -> CheckOutput:
    sets = read_state(case, SOIL)
    soil = soil_table(case)
    below = len(sets) // 2 - 2  # the soil below the roots, in a cell with the most root zones
    start = start_of_soil(sets[: below + 1], soil)
    surface, ground = sets[below + 1], sets[-1]
    # the data sets that DHSVM takes for the water of a cell; it ignores the rest
    water = np.where(np.arange(below + 1)[:, None] <= soil.layers, sets[: below + 1], 0)
    water[:, ~soil.known] = 0
    limit = float(params["max_change_mm"])

    findings = []
    none = ~np.isfinite(water).all(axis=0) | ~np.isfinite(ground)
    if none.any():
        said, where = _cells(case, none)
        findings.append(Finding(
            STA_003.id, Severity.ERROR,
            f"{said} no number for the water in the soil or on the ground (nan or infinite), "
            f"{_first(where)}. DHSVM computes with it: with nan the water balance of the whole "
            "basin is NaN from the first time step on, and the exit status is 0", where=where,
            level="L1"))
    if case.flag("Sensible Heat Flux") and not np.isfinite(surface).all():
        said, where = _cells(case, ~np.isfinite(surface))
        findings.append(Finding(
            STA_003.id, Severity.ERROR,
            f"{said} no number for the temperature of the soil surface (nan or infinite), "
            f"{_first(where)}. DHSVM uses it with Sensible Heat Flux = TRUE, and the water balance "
            "of the basin is NaN", where=where, level="L1"))
    water, ground = (np.where(np.isfinite(v), v, 0) for v in (water, ground))
    findings += _negative(case, water, ground)
    findings += _too_much(case, start, limit)
    findings += _too_little(case, start, limit)
    found, ground_metrics = _on_the_ground(case, ground, float(params["max_ground_water_mm"]))
    findings += found

    taken = _mm(start.metres(start.roots_taken, start.deep_taken))
    standing = ground_metrics["ground_water_mm"]
    return CheckOutput(
        summary=f"DHSVM starts with {_said(taken)} mm of water in the soil and {_said(standing)} "
                f"mm on the ground, as a mean over {len(ground)} basin "
                f"cell{'s' * (len(ground) != 1)}",
        findings=findings,
        metrics={"basin_cells": len(ground), "cells_with_a_known_soil": int(soil.known.sum()),
                 "cells_without_a_number": int(none.sum()), "soil_water_mm": taken,
                 "dropped_mm": _mm(start.lost), **_changes(start), **ground_metrics})


def _changes(start: SoilStart) -> dict[str, float]:
    """What the soil lacks to its field capacity below the roots, and what DHSVM adds to root
    zones drier than the wilting point, in mm. Numbers below 0 count as 0 water."""
    soil = start.soil
    lack = np.maximum(soil.lowest(soil.field_capacity) - start.deep_taken, 0) * soil.below
    wilting = soil.lowest(soil.wilting_point)
    dry = np.where(np.isfinite(start.roots), np.maximum(start.roots, 0), np.inf)
    add = (np.maximum(wilting - dry, 0) * soil.thickness).sum(axis=0)
    return {"lacking_below_the_roots_mm": _mm(lack), "added_to_the_roots_mm": _mm(add)}


def _negative(case: DhsvmCase, water: np.ndarray, ground: np.ndarray) -> list[Finding]:
    findings = []
    negative = water < -TINY
    if negative.any():
        said, where = _cells(case, negative.any(axis=0))
        lowest = float(water.min())
        marks = (". -9999 is the mark for missing data, and what DHSVM writes outside the basin: "
                 "the state may be that of another basin mask"
                 if (water[negative] == MISSING).all() else "")
        findings.append(Finding(
            STA_003.id, Severity.ERROR,
            f"{said} a negative water content in the soil, down to {_said(lowest)} m3/m3 "
            f"{_in_layers(negative.any(axis=1))}, {_first(where)}. DHSVM takes the wilting point "
            f"instead in a root zone, and 0 below the roots{marks}", where=where,
            values={"lowest": lowest}, level="L1"))
    if (negative := ground < -TINY).any():
        said, where = _cells(case, negative)
        findings.append(Finding(
            STA_003.id, Severity.ERROR,
            f"{said} a negative depth of water on the ground, down to "
            f"{_said(float(ground.min()))} m, {_first(where)}. DHSVM takes it out of the uppermost "
            "root zone, where the water content can become negative, and the water balance NaN",
            where=where,
            values={"lowest_m": float(ground.min())}, level="L1"))
    return findings


def _too_much(case: DhsvmCase, start: SoilStart, limit: float) -> list[Finding]:
    """Water contents above the porosity."""
    soil = start.soil
    zones = np.arange(len(soil.porosity))[:, None] < soil.layers
    held = np.concatenate([np.where(zones, start.roots, 0), start.deep[None]])
    pores = np.concatenate([np.where(zones, soil.porosity, 0), soil.lowest(soil.porosity)[None]])
    over = np.where(np.isfinite(held), held - pores, 0)
    if not (over > 1e-4).any():
        return []
    said, where = _cells(case, (over > 1e-4).any(axis=0))
    k, j = np.unravel_index(int(over.argmax()), over.shape)
    row, column = np.argwhere(case.mask)[j]
    most, lost = float(held[k, j]), _mm(start.lost)
    why = ("No share of a volume is above 1: is this percent, or mm of water?" if most > 1 else
           "The state was made for a soil with more pores")
    return [Finding(
        STA_003.id, Severity.ERROR if lost > limit else Severity.WARNING,
        f"{said} more water in the soil than its pores can hold, up to {_said(most)} m3/m3 "
        f"{_in_layers(np.arange(len(over)) == k)}, where the porosity is {float(pores[k, j]):.3g} "
        f"(row {row}, column {column}). DHSVM drops what finds no room in the soil of its cell, "
        f"{_said(lost)} mm over the basin. {why}", where=where,
        values={"highest": most, "dropped_mm": lost}, level="L1")]


def _too_little(case: DhsvmCase, start: SoilStart, limit: float) -> list[Finding]:
    """Less than the field capacity below the roots, or than the wilting point in them."""
    soil, change = start.soil, _changes(start)
    findings = []
    lack = change["lacking_below_the_roots_mm"]
    if lack > limit:
        said, where = _cells(case, start.deep_taken < soil.lowest(soil.field_capacity))
        findings.append(Finding(
            STA_003.id, Severity.WARNING,
            f"{said} less water below the roots than the field capacity, {_said(lack)} mm over the "
            "basin. DHSVM does not make up for it, and the soil of such a cell gives no water to "
            f"its neighbours or to a channel until rain has. The limit is {limit:g} mm "
            "(max_change_mm)", where=where, values={"lacking_mm": lack}, level="L1"))
    with np.errstate(invalid="ignore"):  # a finding of its own has the numbers below 0
        short = np.where(start.roots >= -TINY, soil.lowest(soil.wilting_point) - start.roots, 0)
    dry = (short > 0) & (np.arange(len(short))[:, None] < soil.layers)
    add = _mm(np.where(dry, short * soil.thickness, 0).sum(axis=0))
    if add > limit:
        said, where = _cells(case, dry.any(axis=0))
        findings.append(Finding(
            STA_003.id, Severity.WARNING,
            f"{said} root zones that are drier than the wilting point. DHSVM raises them to it, "
            f"which adds {_said(add)} mm of water over the basin. The limit is {limit:g} mm "
            "(max_change_mm)", where=where, values={"added_mm": add}, level="L1"))
    return findings


def _on_the_ground(case: DhsvmCase, ground: np.ndarray,
                   limit: float) -> tuple[list[Finding], dict[str, float]]:
    """Water that stands on the ground, and how much of it comes to a channel."""
    mean = _mm(ground)
    metrics = {"ground_water_mm": mean}
    if not mean > limit:
        return [], metrics
    stays, stuck = np.zeros(len(ground), dtype=bool), 0.0
    try:
        ways, channel = ways_and_channels(case)
        for end in dead_ends(ways, channel, np.maximum(ground, 0)):
            stays[end.cells] = True
            stuck += end.water
    except (InputProblem, NotApplicable):  # no network, or one that other rules report
        pass
    runs = mean - 1000 * stuck / len(ground)
    metrics["ground_water_that_runs_off_mm"] = runs
    if not runs > limit:
        return [], metrics
    deep = np.where(stays, 0, ground)
    row, column = np.argwhere(case.mask)[int(deep.argmax())]
    return [Finding(
        STA_003.id, Severity.WARNING,
        f"{_said(mean)} mm of water stand on the ground, as a mean over the basin, and "
        f"{_said(runs)} mm of them have a way to a channel: they come out in the first days, on "
        f"top of the flow. The deepest of them stand {_said(float(deep.max()))} m deep at row "
        f"{row}, column {column}. The limit is {limit:g} mm (max_ground_water_mm); in a year on "
        "Chiwawa DHSVM's own states pass 10 mm at the height of the snowmelt only",
        where={"cells": [[int(row), int(column)]]},
        values={"ground_water_mm": mean, "runs_off_mm": runs}, level="L2")], metrics


# ------------------------------------------------------------------ STA-004
STA_004 = RuleInfo(
    id="DHSVM-STA-004",
    title="The snow and canopy states hold snow and water that can be",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM takes the numbers of Snow.State as they are, and those of Interception.State but "
        "for numbers below 0, which count as 0. With nan it stops in a time step with snow, or "
        "goes on with a water balance of NaN. With numbers that cannot be it runs to the end with "
        "another winter: more liquid water than snow, or snow above 0 degC as in kelvin, and the "
        "snow is gone after the first step; -9999 for the liquid water, and there are kilometres "
        "of snow; -9999 for the temperature of the lower layer, and the snow never melts. Snow or "
        "rain on the canopy that it cannot hold falls down in the first step, as water from "
        "nowhere. Temperatures are judged where there is snow, but for those that stop DHSVM. "
        "`max_change_mm` is the water, as a mean over the basin, from which on it is an error "
        "that warm snow melts or that water falls from the canopy, and not a warning, and a "
        "warning that liquid water runs off which the snow cannot hold. The other parameters "
        "bound what can be. DHSVM does not use the cold content of the snow, takes the "
        "flag HasSnow and the time since the last snowfall for the brightness of the snow only, "
        "and counts the canopy layers of a cell from its own class: numbers below 0 there are "
        "information."
    ),
    evidence=(
        Evidence(
            "InitModelState sets rain and snow on the canopy and the storage of melted snow to 0 "
            "where they are below 0, and takes those of a canopy layer that the class of the cell "
            "does not have for 0. DHSVM itself writes -9999 for such a layer. It takes all eight "
            "data sets of the snow state as they are.",
            Status.VERIFIED_SOURCE,
            SRC + "InitModelState.c:89-159, 168-273; StoreModelState.c:189-196, 211-218",
        ),
        Evidence(
            "The snow model gets the ice as all water less the liquid water, and the cold in it "
            "from the temperatures, of a surface layer of at most Max Surface Snow Layer Depth and "
            "of the rest. Nothing asks whether these can be. The surface temperature goes into a "
            "table that ends at -300 and 300 degC.",
            Status.VERIFIED_SOURCE,
            SRC + "SnowMelt.c:112-155, 160-165, 230-236, 287-308; SatVaporPressure.c:40-43",
        ),
        Evidence(
            "PNNL's Lawler case, started again on 02/14/2008 from the state that DHSVM writes of "
            "that day: 101 mm of snow in the opening and 147 mm in the forest. With nan for one of "
            "the five numbers that count DHSVM stops with exit status 47, or ends with exit status "
            "0 and a water balance of NaN. With the surface temperature in kelvin all snow of the "
            "opening is gone after the first step. With more liquid water than there is snow the "
            "snow is gone too, and with half as much half of it. -9999 for the surface temperature "
            "gives exit status 47, and for the lower layer snow that is still there in May.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_numbers_that_snow_cannot_have (2026-12-28)",
        ),
        Evidence(
            "There, 0.5 m of rain on the trees, as for 0.5 mm in the wrong unit, make 490 mm more "
            "flow, and 0.5 m of snow on them 470 mm more snow on the ground.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InterceptionStorage.c:38-46; SnowInterception.c:173-196; " + RUNS
            + "test_more_on_the_trees_than_they_hold (2026-12-28)",
        ),
        Evidence(
            "With other numbers for HasSnow, the steps since the last snowfall and the cold "
            "content the snow cover reaches the same depth to 1.4 mm of 101, and it is gone within "
            "eight hours of the same time.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "MakeLocalMetData.c:330-339; MassEnergyBalance.c:306-311; " + RUNS
            + "test_what_dhsvm_uses_of_the_snow_state (2026-12-28)",
        ),
        Evidence(
            "States that DHSVM writes itself, the same as for DHSVM-STA-003. No snow is above 0 "
            "degC, and the coldest had -35 degC. Liquid water is at most the Snow Water Capacity "
            "of the ice. Trees held up to 8 mm of snow and 0.4 mm of rain. Where snow never melts "
            "it grows from year to year: PNNL's state of Chiwawa has up to 12.4 m of water in it, "
            "and 14.5 m are there a year later.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_states_that_dhsvm_writes_pass (Lawler); Chiwawa by hand (2026-12-28)",
        ),
    ),
    mutations=("nan-in-snow-state", "snow-state-in-kelvin", "canopy-state-in-mm"),
    params={"max_change_mm": 1.0, "min_snow_temperature_c": -80.0, "max_snow_water_m": 10.0,
            "max_intercepted_rain_mm": 10.0, "max_intercepted_snow_mm": 100.0},
    reasons={
        "max_change_mm": "The same as in DHSVM-STA-003, where runs show what 1 mm does to the "
                         "flow of a year and of a dry season",
        "min_snow_temperature_c": "The marks for missing data that are in use, -99, -999 and "
                                  "-9999, lie below it. The coldest snow that DHSVM wrote had -35 "
                                  "degC, over a winter on Chiwawa",
        "max_snow_water_m": "It is compared with the median of the cells with snow, because snow "
                            "that never melts grows without end in DHSVM. A snow cover of 10 mm "
                            "that is given in mm reaches it",
        "max_intercepted_rain_mm": "Leaves hold about 0.1 mm for each unit of leaf area (Rain LAI "
                                   "Multiplier), 1.2 mm for a leaf area of 12, which is the most "
                                   "that DHSVM-VEG-002 takes for plausible. In metres, 10 mm are "
                                   "0.01: a number in mm is above that",
        "max_intercepted_snow_mm": "The bound of DHSVM-VEG-001 for Max Snow Int Capacity, 0.1 m",
    },
)
# The share of the ice that melts with the heat it gives off per degC (constants.h:21, 36)
MELT_PER_DEGREE = 2100.0e3 / (333.7e3 * 1000)
SAID = {"Swq": "all water in it", "PackWater": "the liquid water of its lower layer",
        "TPack": "the temperature of its lower layer", "SurfWater": "the liquid water on top",
        "TSurf": "its surface temperature"}


@register(MODEL, STA_004)
@ANY_NUMBER
def check_sta_004(case: DhsvmCase, params: dict) -> CheckOutput:
    state = dict(zip(SNOW_SETS, read_state(case, SNOW), strict=True))
    findings, snow = _snow(case, state, params)
    found, canopy = _canopy(case, params)
    total = int(case.mask.sum())
    return CheckOutput(
        summary=f"{_said(snow['snow_water_mm'])} mm of water in the snow, which lies in "
                f"{snow['cells_with_snow']} of {total} basin cell{'s' * (total != 1)}, and "
                f"{_said(canopy['canopy_water_mm'])} mm on the canopy, as means over the basin",
        findings=findings + found, metrics={"basin_cells": total, **snow, **canopy})


def _snow(case: DhsvmCase, state: dict[str, np.ndarray],
          params: dict) -> tuple[list[Finding], dict]:
    findings = []
    broken = {name: ~np.isfinite(state[name]) for name in SAID}
    none = np.any(list(broken.values()), axis=0)
    if none.any():
        said, where = _cells(case, none)
        what = " and ".join(f"{name} ({SAID[name]})" for name, bad in broken.items() if bad.any())
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} no number in the snow state (nan or infinite) for {what}, {_first(where)}. "
            f"DHSVM stops in a time step with snow there ({TABLE}), or goes on with it, and then "
            "the water balance of the basin is NaN", where=where, level="L1"))
    water, pack, surface = (np.where(none, 0, state[k]) for k in ("Swq", "PackWater", "SurfWater"))
    lower, top = (np.where(none, 0, state[k]) for k in ("TPack", "TSurf"))

    least = np.minimum(np.minimum(water, pack), surface)
    if (negative := least < -TINY).any():
        said, where = _cells(case, negative)
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} a negative amount of water in the snow, down to {_said(float(least.min()))} "
            f"m, {_first(where)}. DHSVM takes it as it is: the snow vanishes, or there are "
            f"kilometres of it, or DHSVM stops ({TABLE})", where=where,
            values={"lowest_m": float(least.min())}, level="L1"))
    liquid = pack + surface
    if (wet := ~negative & (liquid > water + TINY)).any():
        said, where = _cells(case, wet)
        k = int(np.where(wet, liquid - water, 0).argmax())
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} more liquid water in the snow than all water in it: {_said(float(liquid[k]))} "
            f"m of {_said(float(water[k]))} m (PackWater and SurfWater, Swq), {_first(where)}. "
            "DHSVM lets the liquid water run off, more than there is, and the snow is gone",
            where=where, level="L1"))

    ice = np.where(negative | wet, 0, water - liquid)
    snow = ice > TINY
    holds, depth = (c_float(case.config.get("CONSTANTS", key) or "") for key in (
        "Snow Water Capacity", "Max Surface Snow Layer Depth"))
    much = np.where(negative | wet, 0, np.maximum(liquid - (holds or 0) * ice, 0))
    if (off := _mm(much)) > params["max_change_mm"]:
        said, where = _cells(case, much > TINY)
        findings.append(Finding(
            STA_004.id, Severity.WARNING,
            f"{said} more liquid water in the snow than it can hold (Snow Water Capacity = "
            f"{holds or 0:g} of the ice), {_first(where)}. DHSVM lets it run off in the first time "
            f"step, {_said(off)} mm over the basin. The limit is {params['max_change_mm']:g} mm "
            "(max_change_mm)", where=where, values={"runs_off_mm": off}, level="L1"))
    upper = np.minimum(ice, 0.125 if depth is None else depth)  # InitConstants.c:122, 568
    findings += _temperatures(case, lower, top, ice, upper, params)
    typical = float(np.median(water[snow])) if snow.any() else 0.0
    if typical > params["max_snow_water_m"]:
        findings.append(Finding(
            STA_004.id, Severity.WARNING,
            f"Swq, the water in the snow, is {_said(typical)} m in the median of the {snow.sum()} "
            "basin cells with snow. DHSVM wants metres of water, not mm", where={"set": "Swq"},
            values={"median_m": typical}, level="L2"))
    flag = ~(none | negative) & ((state["HasSnow"] == 0) == (water > 0))
    if flag.any():
        said, where = _cells(case, flag)
        findings.append(Finding(
            STA_004.id, Severity.INFO,
            f"{said} a flag for snow (HasSnow) that does not agree with the water in it (Swq). "
            "DHSVM corrects it in the first time step, but takes snow without the flag for fresh",
            where=where, level="L1"))
    water = np.where(broken["Swq"], 0, state["Swq"])  # that DHSVM starts with
    return findings, {
        "cells_with_snow": int((water > TINY).sum()), "snow_water_mm": _mm(water),
        "liquid_water_mm": _mm(liquid), "median_snow_water_m": typical,
        "coldest_c": float(np.minimum(lower, top)[snow].min()) if snow.any() else None}


def _temperatures(case: DhsvmCase, lower: np.ndarray, top: np.ndarray, ice: np.ndarray,
                  upper: np.ndarray, params: dict) -> list[Finding]:
    """Snow that is too warm or too cold. ``upper`` is the ice of the surface layer; the lower
    layer has the rest, and without one its temperature does not count."""
    findings = []
    beyond = (top < IN_TABLE[0]) | (top > IN_TABLE[1])
    if beyond.any():
        said, where = _cells(case, beyond)
        worst = float(top[beyond][np.abs(top[beyond]).argmax()])
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} a snow surface of {worst:,.6g} degC (TSurf), {_first(where)}. DHSVM stops in "
            f"the first time step with snow there ({TABLE})", where=where,
            values={"temperature_c": worst}, level="L0"))
    here, rest = (ice > TINY) & ~beyond, np.maximum(ice - upper, 0)
    counts = here & (rest > TINY)
    warmest = np.maximum(np.where(here, top, -np.inf), np.where(counts, lower, -np.inf))
    if (warm := warmest > 0.01).any():
        said, where = _cells(case, warm)
        # no more than there is on top, but any amount below (SnowMelt.c:217-218, 303-307)
        heat = (np.minimum(MELT_PER_DEGREE * np.maximum(top, 0), 1) * upper
                + MELT_PER_DEGREE * np.maximum(lower, 0) * rest)
        melt, hottest = _mm(np.where(warm, heat, 0)), float(warmest.max())
        findings.append(Finding(
            STA_004.id,
            Severity.ERROR if melt > params["max_change_mm"] else Severity.WARNING,
            f"{said} snow warmer than 0 degC, up to {hottest:.4g} degC, {_first(where)}. DHSVM "
            f"takes it as it is, and the heat in it melts {_said(melt)} mm over the basin in the "
            f"first time step, where there are {_said(_mm(ice))} mm of ice"
            + (". It wants degC, not kelvin" if hottest > 100 else ""),
            where=where, values={"temperature_c": hottest, "melts_mm": melt}, level="L1"))
    coldest = np.minimum(np.where(here, top, np.inf), np.where(counts, lower, np.inf))
    if (cold := coldest < params["min_snow_temperature_c"]).any():
        said, where = _cells(case, cold)
        worst = float(coldest.min())
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} snow of {worst:,.6g} degC, {_first(where)}. DHSVM takes it as it is, and has "
            "to warm such snow to 0 degC before it melts", where=where,
            values={"temperature_c": worst}, level="L1"))
    return findings


def _canopy(case: DhsvmCase, params: dict) -> tuple[list[Finding], dict]:
    sets = read_state(case, CANOPY)
    most = len(sets) // 2  # canopy layers of the class that has the most
    veg = case.veg_type[case.mask].astype(int)
    known = np.where((veg >= 1) & (veg <= len(case.veg_types)), veg, 0)  # 0 for DHSVM-MAP-002
    layers = np.array([0, *(t.layers for t in case.veg_types)])[known]
    has = np.arange(most)[:, None] < layers  # the overstory first (InitModelState.c:97-109)
    held = np.where(np.concatenate([has, has]), sets[:2 * most], 0)
    findings = []
    none = ~np.isfinite(held).all(axis=0)
    if none.any():
        said, where = _cells(case, none)
        findings.append(Finding(
            STA_004.id, Severity.ERROR,
            f"{said} no number for the rain or the snow on the canopy (nan or infinite), "
            f"{_first(where)}. DHSVM computes with it: it stops ({TABLE}), or the water balance of "
            "the basin is NaN", where=where, level="L1"))
    held = np.where(np.isfinite(held), held, 0)
    # DHSVM lets the storage of melted snow drip only from trees that have snow on them
    # (MassEnergyBalance.c:192-224; MassRelease.c:41-59)
    trees = np.array([False, *(t.overstory for t in case.veg_types)])[known]
    rain, snow = held[:most], held[most:]
    if trees.any():
        melted = np.where(trees & (snow[0] > 0) & np.isfinite(sets[-1]), sets[-1], 0)
        rain = np.concatenate([rain, melted[None]])
    most_rain, most_snow = (float(params[f"max_intercepted_{k}_mm"]) / 1000
                            for k in ("rain", "snow"))
    excess = (np.maximum(rain - most_rain, 0).sum(axis=0)
              + np.maximum(snow - most_snow, 0).sum(axis=0))
    if (much := excess > TINY).any():
        said, where = _cells(case, much)
        falls = _mm(excess)
        findings.append(Finding(
            STA_004.id,
            Severity.ERROR if falls > params["max_change_mm"] else Severity.WARNING,
            f"{said} more on the canopy than it can hold, up to {_said(float(rain.max()))} m of "
            f"water and {_said(float(snow.max()))} m of snow, {_first(where)}. DHSVM lets "
            f"it fall in the first time step, {_said(falls)} mm over the basin. It wants metres of "
            "water, not mm", where=where, values={"falls_mm": falls}, level="L1"))
    dry = (held < -TINY).any(axis=0)
    if dry.any():
        said, where = _cells(case, dry)
        findings.append(Finding(
            STA_004.id, Severity.INFO,
            f"{said} a number below 0 for a canopy layer that the class of the cell has, as DHSVM "
            "writes it for one that the class does not have. The state was made with another "
            "vegetation. DHSVM starts with nothing on that layer", where=where, level="L1"))
    return findings, {"canopy_water_mm": _mm(np.maximum(held, 0).sum(axis=0)),
                      "cells_with_a_negative_canopy_layer": int(dry.sum())}
