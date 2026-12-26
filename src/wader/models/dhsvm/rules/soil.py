"""Soil rules (DHSVM-SOIL-*): the soil table, its layers against the root zones, and the
soil depth map.

The class numbers of the soil map belong to DHSVM-MAP-002, a soil too shallow for the
roots to DHSVM-MAP-003, and channels cut deeper than the soil to DHSVM-NET-008.

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

import math
from collections import defaultdict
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
from wader.models.dhsvm.config import DhsvmConfig, c_floats, c_int

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
CAP = 20  # cells listed per finding
EXIT_51 = "DHSVM stops ('Key not found or invalid entry', exit 51)"

# ----------------------------------------------------------------- SOIL-001
SOIL_001 = RuleInfo(
    id="DHSVM-SOIL-001",
    title="DHSVM accepts the soil table, and its values are possible and plausible",
    level="L0/L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM reads one class after the other from the [SOILS] section. It stops if an entry "
        "is missing or is not the right number of numbers, and if a layer does not have "
        "porosity >= field capacity >= wilting point (L0). It tests nothing else. A porosity "
        "equal to the field capacity passes, and then the water table depth is 0/0: NaN, on "
        "which lateral flow stops. Negative numbers, fractions above 1 and the text 'nan' "
        "pass too (L1). So does a table in other units (L2): DHSVM wants m/s, metres of water "
        "and kg/m3, while the usual texture tables give cm/h, cm and g/cm3, and some give "
        "Clapp and Hornberger's exponent b, about 1/lambda, where DHSVM wants the Brooks-Corey "
        "index lambda. The bounds lie between the values that soils have and those that the "
        "same soils have in the other unit. L1 and L2 are judged for the classes in the basin. "
        "Bulk density and the thermal properties matter only with Sensible Heat Flux = TRUE; "
        "without it, findings on them are information. The optional maps of porosity, field "
        "capacity and lateral conductivity are not checked."
    ),
    evidence=(
        Evidence(
            "InitSoilTable reads the number of types (0 types: error 8) and then the entries "
            "of each class. An entry that is missing, is not a number or does not hold exactly "
            "one number per layer is error 51. Capillary Drive is read only with Infiltration "
            "= DYNAMIC. Error 11 follows if porosity < field capacity, porosity < wilting "
            "point or field capacity < wilting point in a layer, in any class of the table.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTables.c:45-47, 80-98, 104-117, 130-237; GetInit.c:311-345; "
                  "InitConstants.c:233-243",
        ),
        Evidence(
            "Chiwawa with the field capacity of one layer above its porosity stops with 'Soil "
            "Porosity, Field Capacity, Wilting Point mismatch' and exit status 11; with two "
            "or four numbers for three layers it stops with exit status 51.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_dhsvm_stops_on_mutant[field-capacity-above-"
            "porosity], ::test_dhsvm_stops_on_soil_entries (2026-12-26)",
        ),
        Evidence(
            "The water table depth divides by the layer's porosity minus its field capacity. "
            "Lateral flow is computed only where 'water table depth < soil depth', which is "
            "false for NaN.",
            Status.VERIFIED_SOURCE,
            SRC + "WaterTableDepth.c:128-160; RouteSubSurface.c:198-221",
        ),
        Evidence(
            "Chiwawa with the field capacity equal to the porosity runs to the end with exit "
            "status 0 and the same warnings; only the log fills with 'TableDepth = -nan'. A "
            "build with assertions stops: \"Assertion `TableDepth <= TotalDepth' failed\".",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_porosity_equal_to_field_capacity_gives_nan; the "
            "build with assertions by hand (2026-12-26)",
        ),
        Evidence(
            "Runs over a whole year, from 1970-10-01, all with exit status 0. With the field "
            "capacity equal to the porosity the outlet has 18% less flow, from November to March "
            "99% less. With porosity, field capacity and wilting point in percent the river runs "
            "dry. With the vertical conductivity in cm/h, or Clapp and Hornberger's b for "
            "lambda, the year is right within 0.4%, but November to March has 8% more flow.",
            Status.VERIFIED_EXPERIMENT,
            "run by hand, not part of the test suite (2026-12-26)",
        ),
        Evidence(
            "DHSVM takes impossible values without a message. On Chiwawa a negative maximum "
            "infiltration multiplies the outlet flow by more than 100, a negative lateral "
            "conductivity multiplies the mass balance error by more than 10, and a porosity "
            "written as 'nan' gives a mass balance error of NaN, all with exit status 0.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_impossible_soil_values_run_to_the_end (2026-12-26)",
        ),
        Evidence(
            "The sorptivity of bare soil is the square root of a product with the bubbling "
            "pressure, so a negative pressure gives NaN where soil evaporates, which is where "
            "a class has no understory and no snow lies. Chiwawa without its understory and "
            "with a bubbling pressure of -0.09 m has a mass balance error of NaN.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "Desorption.c:43-46; MassEnergyBalance.c:400-418; run by hand (2026-12-26)",
        ),
        Evidence(
            "Bulk density, thermal conductivity and thermal capacity are used only in the "
            "sensible heat flux. With Sensible Heat Flux = FALSE other values, zeros among "
            "them, give the same output.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "CalcKhDry.c:39-46; SensibleHeatFlux.c:58-122; MassEnergyBalance.c:558-577; "
                  "tests/test_dhsvm_runs.py::test_thermal_properties_are_not_used (2026-12-26)",
        ),
        Evidence(
            "Texture tables: from sand to clay the bubbling pressure is 7 to 37 cm (geometric "
            "means), the pore size index 0.69 to 0.15 and the saturated conductivity 24 to "
            "0.06 cm/h; Clapp and Hornberger's b is 4.05 for sand and larger for finer soils.",
            Status.REPORTED,
            "Rawls, Brakensiek and Saxton (1982), Trans. ASAE 25: 1316-1320, and Clapp and "
            "Hornberger (1978), both as copied in secondary tables, not in the originals",
        ),
    ),
    mutations=("field-capacity-above-porosity", "porosity-at-field-capacity",
               "soil-table-units"),
    params={
        "max_lateral_conductivity_m_s": 0.1,
        "max_infiltration_m_s": 0.01,
        "max_capillary_drive_m": 3.0,
        "max_pore_size_distribution": 2.0,
        "max_bubbling_pressure_m": 3.0,
        "min_bulk_density_kg_m3": 50.0,
        "max_vertical_conductivity_m_s": 0.001,
        "min_thermal_capacity_j_m3_k": 1e5,
    },
)


@dataclass(frozen=True)
class _Entry:
    """One entry of a soil class, in the order DHSVM reads them (InitTables.c:139-227)."""

    key: str  # followed by the class number in the INPUT
    unit: str
    layered: bool = True  # one number per soil layer, or one per class
    fraction: bool = False  # cannot be above 1
    positive: bool = False  # 0 is not possible either
    signed: bool = False  # a negative number is odd, not impossible
    bound: str = ""  # the parameter that bounds the plausible values: "max_..." or "min_..."
    units: str = ""  # what DHSVM wants and what tables give
    zero: str = ""  # what 0 means, if DHSVM can use it
    used_with: str = ""  # the option that decides whether DHSVM reads or uses the entry


_CONDUCTIVITY = "DHSVM wants m/s; tables often give cm/h, mm/h or um/s"
HEAT, INFILTRATION = "Sensible Heat Flux", "Infiltration"
ENTRIES = (
    _Entry("Lateral Conductivity", "m/s", layered=False, bound="max_lateral_conductivity_m_s",
           units=_CONDUCTIVITY, zero="no water moves downslope in the soil"),
    _Entry("Exponential Decrease", "1/m", layered=False, signed=True),
    _Entry("Depth Threshold", "m", layered=False, signed=True),
    _Entry("Maximum Infiltration", "m/s", layered=False, bound="max_infiltration_m_s",
           units=_CONDUCTIVITY, zero="no water enters the soil"),
    _Entry("Capillary Drive", "m", layered=False, bound="max_capillary_drive_m",
           units="DHSVM wants metres; tables often give cm or mm", used_with=INFILTRATION),
    _Entry("Surface Albedo", "", layered=False, fraction=True),
    _Entry("Porosity", "", fraction=True),
    _Entry("Pore Size Distribution", "", positive=True, bound="max_pore_size_distribution",
           units="DHSVM wants the Brooks-Corey index lambda; Clapp and Hornberger's b, which "
                 "many tables give, is about 1/lambda"),
    _Entry("Bubbling Pressure", "m", bound="max_bubbling_pressure_m",
           units="DHSVM wants metres of water, as a positive number; tables often give cm",
           zero="bare soil does not evaporate"),
    _Entry("Field Capacity", "", fraction=True),
    _Entry("Wilting Point", "", fraction=True),
    _Entry("Bulk Density", "kg/m3", bound="min_bulk_density_kg_m3",
           units="DHSVM wants kg/m3; tables often give g/cm3", used_with=HEAT),
    _Entry("Vertical Conductivity", "m/s", bound="max_vertical_conductivity_m_s",
           units=_CONDUCTIVITY, zero="no water percolates"),
    _Entry("Thermal Conductivity", "W/(m K)", positive=True, used_with=HEAT),
    _Entry("Thermal Capacity", "J/(m3 K)", positive=True, bound="min_thermal_capacity_j_m3_k",
           units="DHSVM wants J/(m3 K), which is about 1e6 for soil", used_with=HEAT),
)


@dataclass(frozen=True)
class _Value:
    """One number of the table, as DHSVM stores it (a C float)."""

    cls: int
    layer: int  # from 1; 0 for an entry with one number per class
    number: float


def _text(config: DhsvmConfig, key: str) -> str:
    return config.get("SOILS", key, "") or ""


def _names(classes: list[int]) -> str:
    """``class 3``, ``classes 1, 2 and 5``; a long list is cut."""
    if len(classes) == 1:
        return f"class {classes[0]}"
    shown = [str(c) for c in classes[:CAP]]
    if len(classes) > CAP:
        return f"classes {', '.join(shown)} and {len(classes) - CAP} more"
    return f"classes {', '.join(shown[:-1])} and {shown[-1]}"


def _grouped(problems: list[tuple[str, str, int]]) -> Iterator[tuple[str, str, list[int]]]:
    """(entry, problem, classes) of problems given class by class."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for entry, problem, cls in problems:
        groups[entry, problem].append(cls)
    for (entry, problem), classes in groups.items():
        yield entry, problem, classes


def _read_table(case: DhsvmCase, n_types: int) -> tuple[dict[str, list[_Value]], list[Finding]]:
    """The numbers of every entry DHSVM reads, and a finding for each one it rejects."""
    cfg = case.config
    dynamic = case.option(INFILTRATION)[:7] == "DYNAMIC"
    table: dict[str, list[_Value]] = {e.key: [] for e in ENTRIES}
    problems: list[tuple[str, str, int]] = []
    for cls in range(1, n_types + 1):
        if not _text(cfg, f"Soil Description {cls}"):
            problems.append(("Soil Description", f"is missing or empty; {EXIT_51}", cls))
        text = _text(cfg, f"Number of Soil Layers {cls}")
        layers = c_int(text)
        if layers is None:
            what = f"= {text!r} is not an integer" if text else "is missing or empty"
            problems.append(("Number of Soil Layers", f"{what}; {EXIT_51}", cls))
        elif layers < 0:
            problems.append(("Number of Soil Layers", f"= {layers} is below 0; DHSVM stops "
                             "('Cannot allocate enough memory', exit 1)", cls))
        for e in ENTRIES:
            count = layers if e.layered else 1
            if count is None or count < 0 or (e.used_with == INFILTRATION and not dynamic):
                continue
            text = _text(cfg, f"{e.key} {cls}")
            numbers = c_floats(text, count)
            if numbers is None:
                want = f"{count} numbers, one per soil layer" if e.layered else "one number"
                what = f"= {text!r} is not {want}" if text else "is missing or empty"
                problems.append((e.key, f"{what}; {EXIT_51}", cls))
                continue
            with np.errstate(over="ignore"):
                table[e.key] += [_Value(cls, k + 1 if e.layered else 0, float(np.float32(v)))
                                 for k, v in enumerate(numbers)]
    findings = [Finding(SOIL_001.id, Severity.ERROR,
                        f"[SOILS] {entry} of soil {_names(classes)} {problem}",
                        where={"entry": entry, "classes": classes}, level="L0")
                for entry, problem, classes in _grouped(problems)]
    return table, findings


def _order(table: dict[str, list[_Value]], used: set[int]) -> list[Finding]:
    """Porosity >= field capacity >= wilting point (L0), and porosity not equal to field
    capacity (L1)."""
    columns = [{(v.cls, v.layer): v.number for v in table[key]}
               for key in ("Porosity", "Field Capacity", "Wilting Point")]
    mismatch, equal = [], []
    for at in columns[0]:
        if at not in columns[1] or at not in columns[2]:
            continue  # DHSVM rejects that entry anyway
        porosity, capacity, wilting = (c[at] for c in columns)
        if porosity < capacity or porosity < wilting or capacity < wilting:
            mismatch.append((*at, porosity, capacity, wilting))
        elif porosity == capacity and at[0] in used:
            equal.append((*at, porosity, capacity, wilting))
    out = []
    for rows, level, text in (
        (mismatch, "L0", "porosity >= field capacity >= wilting point does not hold in soil {}; "
                         "DHSVM stops ('Soil Porosity, Field Capacity, Wilting Point mismatch', "
                         "exit 11)"),
        (equal, "L1", "the porosity equals the field capacity in soil {}. DHSVM accepts it and "
                      "divides by their difference: the water table depth becomes NaN and "
                      "lateral flow stops, without an error"),
    ):
        if rows:
            cls, layer, *numbers = rows[0]
            more = f" and in {len(rows) - 1} more layers" if len(rows) > 1 else ""
            place = (f"class {cls}, layer {layer} ("
                     + ", ".join(f"{v:g}" for v in numbers) + f"){more}")
            out.append(Finding(SOIL_001.id, Severity.ERROR, text.format(place),
                               where={"layers": [list(r[:2]) for r in rows]},
                               values={"first": numbers}, level=level))
    return out


def _judge(e: _Entry, v: float, bound: float | None) -> tuple[Severity, str] | None:
    """What is wrong with one number: impossible (an error), or implausible (a warning)."""
    if not math.isfinite(v):
        return Severity.ERROR, "not a finite number"
    if v < 0 and not e.signed:
        return Severity.ERROR, "below 0, which is not possible"
    if e.positive and v == 0:
        return Severity.ERROR, "which is not possible"
    if e.fraction and v > 1:
        return Severity.ERROR, "above 1, which a fraction cannot be (a percentage?)"
    if v < 0:
        return Severity.WARNING, "below 0"
    if e.zero and v == 0:
        return Severity.WARNING, f"so {e.zero}. Was a small number rounded away?"
    if bound is not None and e.bound.startswith("max_") and v > bound:
        return Severity.WARNING, f"above {bound:g}. {e.units}"
    if bound is not None and e.bound.startswith("min_") and v < bound:
        return Severity.WARNING, f"below {bound:g}. {e.units}"
    return None


def _value_findings(case: DhsvmCase, table: dict[str, list[_Value]], used: set[int],
                    params: dict) -> list[Finding]:
    heat = case.flag(HEAT)
    out = []
    for e in ENTRIES:
        bound = float(params[e.bound]) if e.bound else None
        groups: dict[tuple[Severity, str], list[_Value]] = defaultdict(list)
        for v in table[e.key]:
            problem = _judge(e, v.number, bound) if v.cls in used else None
            if problem:
                groups[problem].append(v)
        for (severity, text), values in groups.items():
            numbers = [v.number for v in values]
            low, high = min(numbers), max(numbers)
            span = f"{low:g}" if low == high or low != low else f"{low:g} to {high:g}"
            unused = e.used_with == HEAT and not heat
            tail = (f". DHSVM does not use it here ({HEAT} is not TRUE)" if unused else
                    "; DHSVM takes it without a message" if severity == Severity.ERROR else "")
            out.append(Finding(
                SOIL_001.id, Severity.INFO if unused else severity,
                f"{e.key} of soil {_names(sorted({v.cls for v in values}))} is {span}"
                f"{' ' + e.unit if e.unit else ''}, {text}{tail}",
                where={"entry": e.key, "classes": sorted({v.cls for v in values}),
                       "layers": sorted({v.layer for v in values if v.layer})},
                values={"min": low, "max": high},
                level="L1" if severity == Severity.ERROR else "L2"))
    return out


def _classes_in_basin(case: DhsvmCase, n_types: int) -> set[int]:
    """The classes that occur in the basin; all of them if the maps cannot be read (they
    have rules of their own)."""
    every = set(range(1, n_types + 1))
    try:
        return every & {int(c) for c in np.unique(case.soil_type[case.mask])}
    except InputProblem:
        return every


@register(MODEL, SOIL_001)
def check_soil_001(case: DhsvmCase, params: dict) -> CheckOutput:
    text = _text(case.config, "Number of Soil Types")
    n_types = c_int(text)
    if n_types is None or n_types < 1:
        if n_types is None:
            what = f"is {text!r}, not an integer; {EXIT_51}" if text else f"is missing; {EXIT_51}"
        elif n_types == 0:
            what = "is 0; DHSVM stops ('No types defined in file', exit 8)"
        else:
            what = f"is {n_types}; DHSVM stops ('Cannot allocate enough memory', exit 1)"
        return CheckOutput("DHSVM rejects the soil table", [Finding(
            SOIL_001.id, Severity.ERROR, f"[SOILS] Number of Soil Types {what}",
            where={"entry": "Number of Soil Types"}, level="L0")])
    table, findings = _read_table(case, n_types)
    used = _classes_in_basin(case, n_types)
    findings += _order(table, used)
    findings += _value_findings(case, table, used, params)

    rejected = sum(f.level == "L0" for f in findings)
    odd = sum(f.level != "L0" and f.severity > Severity.INFO for f in findings)
    kinds = f"{n_types} soil class" + ("es" if n_types > 1 else "")
    if len(used) < n_types:
        kinds += f", {len(used)} of them in the basin"
    if rejected:
        summary = f"{kinds}: DHSVM rejects the table"
    elif odd:
        summary = (f"{kinds}: DHSVM accepts the table, but {odd} of its entries "
                   f"{'is' if odd == 1 else 'are'} impossible or implausible")
    else:
        summary = f"{kinds}: DHSVM accepts the table, and its values are plausible"
    ranges = {key: [min(v.number for v in values), max(v.number for v in values)]
              for key, values in table.items() if values}
    return CheckOutput(summary=summary, findings=findings,
                       metrics={"classes": n_types, "classes_in_basin": sorted(used),
                                "ranges": ranges})


# ----------------------------------------------------------------- SOIL-002
SOIL_002 = RuleInfo(
    id="DHSVM-SOIL-002",
    title="Every cell's soil class has as many layers as its vegetation class has root zones",
    level="L1",
    severity=Severity.ERROR,
    rationale=(
        "The soil layers of DHSVM are the root zones: their thickness comes from the "
        "vegetation class of the cell, everything else from its soil class. The two numbers "
        "come from two tables, and DHSVM does not compare them. With more soil layers than "
        "root zones it reads the thickness of the extra layers from memory behind the root "
        "zones. With fewer it lets the roots draw on the layer below them as if that were a "
        "root zone, and takes its wilting point from memory behind the soil class. The run "
        "ends with exit status 0 either way. Cells whose class is not in its table are left "
        "to DHSVM-MAP-002."
    ),
    evidence=(
        Evidence(
            "The percolation, the water table and the redistribution of lateral flow loop over "
            "the soil class's layers and take their thickness from the vegetation class's "
            "root zones. The transpiration and the available water loop over the root zones "
            "and take moisture, temperature and wilting point from the soil layers. The arrays "
            "are allocated for one of the two numbers each.",
            Status.VERIFIED_SOURCE,
            SRC + "MassEnergyBalance.c:105-108, 544-551; UnsaturatedFlow.c:134-218; "
                  "EvapoTranspiration.c:142-172; RouteSubSurface.c:212-215; "
                  "InitTables.c:167-197, 440-445; InitTerrainMaps.c:501-513; "
                  "InitNetwork.c:66-72; InitMetMaps.c:144-148",
        ),
        Evidence(
            "Chiwawa with a fourth soil layer over three root zones, and a state file to "
            "match, runs to the end with exit status 0 and a mass balance error of NaN. A "
            "build with assertions stops: \"Assertion `TableDepth <= TotalDepth' failed\".",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_soil_layer_without_a_root_zone_gives_nan; the "
            "build with assertions by hand (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with two soil layers for three root zones, and a state file to match, runs "
            "to the end with exit status 0, the same warnings and a small mass balance error, "
            "but with another water balance. Over a year the outlet has 13% less flow, from "
            "November to March 97% less, with a mass balance error of 0.06 mm.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_root_zone_without_a_soil_layer_goes_unnoticed; "
            "the year by hand (2026-12-26)",
        ),
    ),
    mutations=("extra-soil-layer", "missing-soil-layer"),
)


@register(MODEL, SOIL_002)
def check_soil_002(case: DhsvmCase, params: dict) -> CheckOutput:
    layers, zones = case.soil_layers, [len(t.root_depths) for t in case.veg_types]
    soil, veg = case.soil_type.astype(int), case.veg_type.astype(int)
    known = (case.mask & (soil >= 1) & (soil <= len(layers))
             & (veg >= 1) & (veg <= len(zones)))
    if not known.any():
        raise NotApplicable("no basin cell has both a soil class and a vegetation class of "
                            "the tables (see DHSVM-MAP-002)")
    pairs, counts = np.unique(np.stack([soil[known], veg[known]], axis=1), axis=0,
                              return_counts=True)
    findings, wrong = [], 0
    for (s, v), n in zip(pairs.tolist(), counts.tolist(), strict=True):
        n_layers, n_zones = layers[s - 1], zones[v - 1]
        if n_layers == n_zones or n_layers < 0:  # DHSVM stops on a negative number (SOIL-001)
            continue
        wrong += n
        what = ("reads the thickness of the extra layers from memory behind the root zones"
                if n_layers > n_zones else
                "lets the roots draw on the layer below them and takes its wilting point from "
                "memory behind the soil class")
        findings.append(Finding(
            SOIL_002.id, Severity.ERROR,
            f"soil class {s} has {n_layers} layers, but vegetation class {v} has {n_zones} root "
            f"zones, in {n} basin cells. DHSVM does not compare the two numbers; it {what}",
            where={"soil_class": s, "vegetation_class": v, "n_cells": n},
            values={"soil_layers": n_layers, "root_zones": n_zones}))
    total = int(known.sum())
    if wrong:
        summary = (f"in {wrong} of {total} basin cells the soil layers and the root zones do "
                   "not match")
    else:
        numbers = sorted({layers[s - 1] for s in pairs[:, 0].tolist()})
        summary = (f"{total} basin cells: as many soil layers as root zones everywhere "
                   f"({', '.join(map(str, numbers))})")
    return CheckOutput(summary=summary, findings=findings,
                       metrics={"tested_cells": total, "cells_that_do_not_match": wrong,
                                "combinations": len(pairs)})


# ----------------------------------------------------------------- SOIL-003
SOIL_003 = RuleInfo(
    id="DHSVM-SOIL-003",
    title="The soil depth is a plausible number of metres in every basin cell",
    level="L1/L2",
    severity=Severity.ERROR,
    rationale=(
        "The only thing DHSVM asks of the soil depth is that it is not <= the total root "
        "depth. NaN passes that test, because every comparison with NaN is false, and so does "
        "infinity. Maps get NaN where a data source has no value, and DHSVM then computes "
        "with it: the water balance of the basin becomes NaN, with exit status 0. A depth map "
        "in centimetres passes as well, and gives a soil that is 100 times as deep. Cells "
        "outside the basin do not matter, and cells with too little soil belong to "
        "DHSVM-MAP-003."
    ),
    evidence=(
        Evidence(
            "CheckOut stops if 'Depth <= TotalDepth' holds in a basin cell; nothing else looks "
            "at the soil depth.",
            Status.VERIFIED_SOURCE,
            SRC + "CheckOut.c:136-148; InitTerrainMaps.c:248-275",
        ),
        Evidence(
            "Chiwawa with a soil depth of NaN in nine basin cells runs to the end with exit "
            "status 0, the same warnings and a mass balance error of NaN. The hydrograph does "
            "not show it: over a year the outlet flow is 0.02% lower. With NaN in all cells "
            "outside the basin the output is the same as without. A build with assertions stops "
            "on the first: \"Assertion `DeepExcessFCap >= 0.0' failed\".",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_soil_depth_of_nan_gives_nan; the year and the "
            "build with assertions by hand (2026-12-26)",
        ),
        Evidence(
            "Chiwawa with its soil depth in centimetres runs to the end with exit status 0 and "
            "the same warnings, and gives another outlet flow. In the first year, from "
            "1970-10-01, the deep soil takes up the water: the outlet has 92% less flow, with a "
            "mass balance error of 0.6 mm.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_soil_depth_in_centimetres_goes_unnoticed; the "
            "year by hand (2026-12-26)",
        ),
    ),
    mutations=("nan-soil-depth", "soil-depth-cm"),
    params={"max_soil_depth_m": 50.0},
)


@register(MODEL, SOIL_003)
def check_soil_003(case: DhsvmCase, params: dict) -> CheckOutput:
    limit = float(params["max_soil_depth_m"])
    basin, depth = case.mask, case.soil_depth
    n = int(basin.sum())
    if not n:
        raise NotApplicable("the mask has no basin cell")
    finite = np.isfinite(depth)
    missing, deep = basin & ~finite, basin & finite & (depth > limit)
    known = depth[basin & finite]
    median = float(np.median(known)) if known.size else math.nan
    findings = []
    for cells, severity, level, text in (
        (missing, Severity.ERROR, "L1",
         "have no soil depth (NaN or infinity). DHSVM accepts them and computes with them: "
         "the water balance becomes NaN, without an error"),
        (deep, Severity.WARNING, "L2",
         f"have more than {limit:g} m of soil (the median of the basin is {median:.4g}). DHSVM "
         "wants metres; a map in centimetres looks like this"),
    ):
        places = np.argwhere(cells)
        if len(places):
            row, col = (int(v) for v in places[0])
            findings.append(Finding(
                SOIL_003.id, severity,
                f"{len(places)} of {n} basin cells {text}; first at row {row}, column {col}",
                where={"n_cells": len(places),
                       "cells": [[int(r), int(c)] for r, c in places[:CAP]]},
                values={"depth_there": float(depth[row, col]), "median_m": median},
                level=level))
    span = (f"{float(known.min()):.3g} to {float(known.max()):.3g} m, median {median:.3g} m"
            if known.size else "no cell has a depth")
    return CheckOutput(
        summary=f"{n} basin cells: {span}"
                + (f"; {int(missing.sum())} without a depth" if missing.any() else ""),
        findings=findings,
        metrics={"basin_cells": n, "cells_without_depth": int(missing.sum()),
                 "cells_above_limit": int(deep.sum()),
                 "soil_depth_m": [float(known.min()), median, float(known.max())]
                 if known.size else None})
