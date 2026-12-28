"""Mutation operators for the vegetation: see ``mutate``, which holds the others.

All but the last change numbers or words of [VEGETATION] entries and no file.
"""

from __future__ import annotations

import numpy as np

from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_floats
from wader.models.dhsvm.mutate import MUTATIONS, Mutated, MutationError, MutationInfo, _operator

VEGETATION = "VEGETATION"
CANOPY = ("Overstory", "Understory")


def _classes(case: DhsvmCase, layer: str = "") -> list[int]:
    """The classes of the table; with ``layer``, those that have that canopy layer."""
    return [t.index for t in case.veg_types if not layer or (
        case.config.get(VEGETATION, f"{layer} Present {t.index}") or "")[:4] == "TRUE"]


def _numbers(case: DhsvmCase, key: str, cls: int, count: int) -> list[float]:
    text = case.config.get(VEGETATION, f"{key} {cls}", "") or ""
    numbers = c_floats(text, count)
    if not numbers:
        raise MutationError(f"[VEGETATION] {key} {cls} = {text!r} does not hold {count} numbers")
    return numbers


def _mutant(name: str, values: dict[str, list[float]], changes: list[str]) -> Mutated:
    """A mutant with new numbers for some entries."""
    if not values:
        raise MutationError("no vegetation class has the canopy layer that this mutation needs")
    return Mutated(MUTATIONS[name][0], {}, changes,
                   values={(VEGETATION, key): " ".join(f"{v:.9g}" for v in numbers)
                           for key, numbers in values.items()})


def _largest_class(case: DhsvmCase) -> int:
    """The class that covers most of the basin."""
    cells = np.bincount(case.veg_type[case.mask], minlength=2)
    return int(cells.argmax())


@_operator(MutationInfo(
    name="cover-in-percent",
    title="Write the fractional coverage of the overstory in percent",
    targets=("DHSVM-VEG-001",),
    description="Multiply the Fractional Coverage of every class with an overstory by 100.",
    dhsvm="runs two days on Chiwawa with exit status 0 and the same warnings, while the trees "
          "transpire over 50 times as much; in a run over a year it stops on October 24 with an "
          "unrelated error, 'Table index out of bounds', exit 47",
))
def cover_in_percent(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for i in _classes(case, "Overstory"):
        (cover,) = _numbers(case, "Fractional Coverage", i, 1)
        values[f"Fractional Coverage {i}"] = [100 * cover]
        changes.append(f"vegetation class {i}: fractional coverage {cover:g} -> {100 * cover:g}")
    return _mutant("cover-in-percent", values, changes)


@_operator(MutationInfo(
    name="vpd-in-kpa",
    title="Write the vapour pressure deficit that closes the leaves in kPa",
    targets=("DHSVM-VEG-001",),
    description=(
        "Divide the Vapor Pressure Deficit of every canopy layer by 1000. DHSVM wants Pa."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, but nothing transpires: "
          "over a year on Chiwawa the outlet has 8.3% more flow, and 19% more from November to "
          "March",
))
def vpd_in_kpa(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for t in case.veg_types:
        if t.layers:
            old = _numbers(case, "Vapor Pressure Deficit", t.index, t.layers)
            values[f"Vapor Pressure Deficit {t.index}"] = [v / 1000 for v in old]
            changes.append(f"vegetation class {t.index}: vapour pressure deficit in kPa")
    return _mutant("vpd-in-kpa", values, changes)


@_operator(MutationInfo(
    name="leafless-overstory",
    title="Give the overstory no leaves in winter",
    targets=("DHSVM-VEG-002",),
    description=(
        "Set the Overstory Monthly LAI of every class to 0 from December to March, as one "
        "would for deciduous trees."
    ),
    dhsvm="stops before the first time step: 'Overstory LAI must be > 0', exit 255",
))
def leafless_overstory(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for i in _classes(case, "Overstory"):
        lai = _numbers(case, "Overstory Monthly LAI", i, 12)
        values[f"Overstory Monthly LAI {i}"] = [0.0] * 3 + lai[3:11] + [0.0]
        changes.append(f"vegetation class {i}: overstory leaf area 0 from December to March")
    return _mutant("leafless-overstory", values, changes)


@_operator(MutationInfo(
    name="lai-from-october",
    title="Write the monthly leaf area from October to September",
    targets=("DHSVM-VEG-002",),
    description=(
        "Write every Monthly LAI list in the order of the water year. DHSVM reads January "
        "first. Needs a leaf area that changes over the year."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings; over a year on Chiwawa, "
          "with the leaf area of a deciduous forest, the outlet has 2.7% less flow from November "
          "to March",
))
def lai_from_october(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for layer in CANOPY:
        for i in _classes(case, layer):
            lai = _numbers(case, f"{layer} Monthly LAI", i, 12)
            if min(lai) == max(lai):
                continue
            values[f"{layer} Monthly LAI {i}"] = lai[9:] + lai[:9]
            changes.append(f"vegetation class {i}: {layer.lower()} leaf area from October to "
                           "September")
    if not values:
        raise MutationError("the leaf area of no class changes over the year")
    return _mutant("lai-from-october", values, changes)


@_operator(MutationInfo(
    name="cumulative-root-fractions",
    title="Write the root fractions as cumulative fractions",
    targets=("DHSVM-VEG-003",),
    description=(
        "Replace the root fractions of every canopy layer by their running sum: the share of "
        "the roots above the bottom of each zone, as root distributions are often given."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, but on Chiwawa it transpires "
          "over twice as much: over a year the outlet has 8.5% less flow, from November to March "
          "13% less",
))
def cumulative_root_fractions(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for layer in CANOPY:
        for i in _classes(case, layer):
            zones = len(case.veg_types[i - 1].root_depths)
            old = _numbers(case, f"{layer} Root Fraction", i, zones)
            new = np.cumsum(old).tolist()
            values[f"{layer} Root Fraction {i}"] = new
            changes.append(f"vegetation class {i}: {layer.lower()} root fractions add up to "
                           f"{sum(new):g}")
    return _mutant("cumulative-root-fractions", values, changes)


@_operator(MutationInfo(
    name="glacier-class",
    title="Call the largest vegetation class of the basin 'Glacier'",
    targets=("DHSVM-VEG-004",),
    description=(
        "Change the Vegetation Description of the class that covers most of the basin to "
        "'Glacier', as the ice and snow class of a land cover map may be called."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings; on Chiwawa it puts 5 m of "
          "snow water into 53,983 of 55,046 cells, and the mass balance error is 4,899 mm",
))
def glacier_class(case: DhsvmCase, params: dict) -> Mutated:
    cls = _largest_class(case)
    old = case.config.get(VEGETATION, f"Vegetation Description {cls}")
    return Mutated(MUTATIONS["glacier-class"][0], {},
                   [f"vegetation class {cls}: description {old!r} -> 'Glacier'"],
                   values={(VEGETATION, f"Vegetation Description {cls}"): "Glacier"})


@_operator(MutationInfo(
    name="impervious-without-file",
    title="Give a vegetation class impervious area without a routing file",
    targets=("DHSVM-VEG-005",),
    description=(
        "Set the Impervious Fraction of the class that covers most of the basin to 0.05 "
        "(parameter: fraction). DHSVM then needs an Impervious Surface Routing File."
    ),
    dhsvm="stops when it has read the vegetation table: 'Key not found or invalid entry: "
          "IMPERVIOUS SURFACE ROUTING FILE', exit 51",
))
def impervious_without_file(case: DhsvmCase, params: dict) -> Mutated:
    if case.config.get(VEGETATION, "Impervious Surface Routing File"):
        raise MutationError("the INPUT names an Impervious Surface Routing File")
    cls = _largest_class(case)
    fraction = float(params.get("fraction", 0.05))
    if not 0 < fraction <= 1:
        raise MutationError(f"fraction {fraction} is not above 0 and at most 1")
    return _mutant("impervious-without-file", {f"Impervious Fraction {cls}": [fraction]},
                   [f"vegetation class {cls}: impervious fraction {fraction:g}, no routing file"])


@_operator(MutationInfo(
    name="canopy-height-cm",
    title="Write the canopy heights in centimetres",
    targets=("DHSVM-VEG-006",),
    description="Multiply the Height of every canopy layer by 100.",
    dhsvm="gets NaN for the wind: it runs to the end with exit status 0 and a water balance of "
          "NaN, or stops with 'Table index out of bounds', exit 47",
))
def canopy_height_cm(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for t in case.veg_types:
        if t.layers:
            old = _numbers(case, "Height", t.index, t.layers)
            values[f"Height {t.index}"] = [100 * v for v in old]
            changes.append(f"vegetation class {t.index}: heights "
                           + " and ".join(f"{100 * v:g}" for v in old))
    return _mutant("canopy-height-cm", values, changes)


@_operator(MutationInfo(
    name="gap-wider-than-its-cell",
    title="Make the canopy gaps larger than their cells",
    targets=("DHSVM-VEG-007",),
    description=(
        "Give every canopy gap a diameter of 1.2 times the cell size (parameter: `cells`), as "
        "with diameters in feet. The area of a round gap is that of its cell at 1.128 times."
    ),
    dhsvm="crashes in its first time step without a message: it asks for the text of error 72, "
          "beyond the 70 that there are",
))
def gap_wider_than_its_cell(case: DhsvmCase, params: dict) -> Mutated:
    if not case.flag("Canopy Gapping"):
        raise MutationError("the setup has no canopy gaps (Canopy Gapping is not TRUE)")
    entry = (VEGETATION, "Canopy Gap Map File")
    old = np.fromfile(case.path(*entry), "<f4")
    if not (old > 0).any():
        raise MutationError("no cell of the canopy gap map has a gap")
    wide = float(params.get("cells", 1.2)) * case.grid.cellsize
    new = np.where(old > 0, wide, old).astype("<f4")
    return Mutated(MUTATIONS["gap-wider-than-its-cell"][0], {entry: new.tobytes()},
                   [f"{int((old > 0).sum())} canopy gaps: diameter {wide:g} m"])
