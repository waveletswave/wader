"""What DHSVM starts with: the numbers of its gridded state files, and what it makes of them.

``InitModelState`` takes one data set after the other from the states of the canopy, the snow and
the soil (InitModelState.c:72-398) and changes some of the numbers on the way. ``read_state`` has
them as DHSVM takes them, for the cells of the basin, and ``start_of_soil`` repeats what becomes of
the water in the soil: at the start (InitModelState.c:308-341, 400-426) and in WaterTableDepth
(WaterTableDepth.c:76-119), which DHSVM calls for every cell right after that.

What this gives for the water in the soil is what DHSVM prints as the initial storage
(tests/test_dhsvm_states.py), but for the soil that a channel takes away from its cell. That is not
subtracted here: on Chiwawa it holds 0.4 mm of water at most.

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wader.core.rules import InputProblem, NotApplicable
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import c_floats
from wader.models.dhsvm.io import MapReadError
from wader.models.dhsvm.maps import F4, MapSpec, max_soil_layers, soil_maps, state_files

CANOPY, SNOW, SOIL = "canopy interception state", "snow state", "soil state"
# The data sets of the snow state (InitModelState.c:168-273): whether there is snow, time steps
# since the last snowfall, all water in the snow (m), liquid water in the lower layer (m) and the
# temperature of that layer (degC), the same two of the surface layer, and the cold content.
SNOW_SETS = ("HasSnow", "LastSnow", "Swq", "PackWater", "TPack", "SurfWater", "TSurf",
             "ColdContent")
ZERO = np.float32(0)


# ---------------------------------------------------------------------- the files
def layers_of(spec: MapSpec, held: int) -> int | None:
    """The number of canopy or soil layers for which DHSVM writes a state with ``held`` data
    sets, or None if there is none."""
    extra = {CANOPY: 1, SOIL: 4}.get(spec.label)
    return None if extra is None or held < extra or (held - extra) % 2 else (held - extra) // 2


def same_numbers(case: DhsvmCase, spec: MapSpec, size: int) -> bool:
    """Whether DHSVM takes the numbers it should from a state written for more layers, although
    it takes most of them from the data sets of other variables: whether these are the same in
    the basin. False if the file is no such state."""
    g = case.grid
    held, rest = divmod(size, spec.layer_bytes(g.nrows, g.ncols))
    layers, written = layers_of(spec, spec.layers), layers_of(spec, held)
    if rest or layers is None or written is None:
        return False
    upper = list(range(layers))
    if spec.label == CANOPY:  # rain and snow in each layer, then one that is for all
        right = [*upper, *(written + k for k in upper), 2 * written]
    else:  # water in each layer and below them; temperature on top and in each layer; two more
        right = [*upper, written, written + 1, *(written + 2 + k for k in upper),
                 2 * written + 2, 2 * written + 3]
    try:
        inside = case.mask
    except (InputProblem, NotApplicable, MapReadError):
        return False
    cells = np.fromfile(spec.path, "<f4").reshape(held, g.nrows, g.ncols)[:, inside]
    return bool((cells[: spec.layers] == cells[right]).all())


def read_state(case: DhsvmCase, label: str) -> np.ndarray:
    """What DHSVM takes from one state file: a row for each data set, a column for each basin
    cell. Files that it cannot read, or in which it would find another variable than it takes
    the numbers for, belong to DHSVM-STA-001."""
    [spec] = [s for s in state_files(case) if s.label == label]
    g = case.grid
    size = spec.path.stat().st_size if spec.path.is_file() else -1
    need = spec.expected_bytes(g.nrows, g.ncols)
    if size < need or size > need and not same_numbers(case, spec, size):
        what = "there is no" if size < 0 else "DHSVM does not get what it needs from the"
        raise NotApplicable(f"{what} {label} ({spec.path.name}; see DHSVM-STA-001)")
    if not case.mask.any():
        raise NotApplicable("the mask has no basin cell (see DHSVM-CFG-005)")
    cells = np.fromfile(spec.path, F4, count=need // 4)
    return cells.reshape(spec.layers, g.nrows, g.ncols)[:, case.mask]


# ---------------------------------------------------------------------- the soil
@dataclass(frozen=True)
class SoilTable:
    """The soil of the basin cells as DHSVM holds it, in single precision. ``thickness``,
    ``porosity``, ``field_capacity`` and ``wilting_point`` have a row for each root zone, from
    the top, and a column for each cell; a zone that the class of a cell does not have is 0 thick.
    The soil below the roots takes its values from the lowest zone (WaterTableDepth.c:76-77)."""

    layers: np.ndarray  # number of root zones of each cell
    thickness: np.ndarray  # m
    below: np.ndarray  # m of soil below the roots
    porosity: np.ndarray
    field_capacity: np.ndarray
    wilting_point: np.ndarray
    known: np.ndarray  # cells whose soil the tables and maps describe; the others hold zeros

    def lowest(self, values: np.ndarray) -> np.ndarray:
        """Of a row for each root zone, what the lowest zone of each cell has."""
        return np.take_along_axis(values, np.maximum(self.layers - 1, 0)[None], axis=0)[0]


def soil_table(case: DhsvmCase) -> SoilTable:
    """The soil of each basin cell, from the [SOILS] and [VEGETATION] tables and the maps. Cells
    that other rules report are not known: those with a class that is in no table (DHSVM-MAP-002),
    with another number of soil layers than of root zones (DHSVM-SOIL-002), with a soil that DHSVM
    rejects or whose porosity is its field capacity (DHSVM-SOIL-001), and without soil below the
    roots (DHSVM-MAP-003, DHSVM-SOIL-003)."""
    soil, veg = (m[case.mask].astype(int) for m in (case.soil_type, case.veg_type))
    counts, zones = case.soil_layers, [t.root_depths for t in case.veg_types]
    most = max_soil_layers(case)
    if most < 1:
        raise NotApplicable("no soil class has a layer (see DHSVM-SOIL-001)")
    shape = most, len(soil)
    known = (soil >= 1) & (soil <= len(counts)) & (veg >= 1) & (veg <= len(zones))
    layers = np.zeros(len(soil), dtype=int)
    thickness = np.zeros(shape, F4)
    numbers = {key: np.zeros(shape, F4) for key in ("Porosity", "Field Capacity", "Wilting Point")}
    for v, depths in enumerate(zones, 1):
        thickness[: len(depths), known & (veg == v)] = np.array(depths, F4)[:most, None]
        layers[known & (veg == v)] = len(depths)
    for s, count in enumerate(counts, 1):
        here = known & (soil == s)
        rows = [c_floats(case.config.get("SOILS", f"{key} {s}") or "", count) if count > 0 else None
                for key in numbers]
        if None in rows or not all(p > f >= w for p, f, w in zip(*rows, strict=True)):
            known &= ~here
            continue
        known &= ~(here & (layers != count))
        for values, row in zip(numbers.values(), rows, strict=True):
            with np.errstate(over="ignore"):
                values[:count, here] = np.array(row, F4)[:, None]
    # A map of field capacity or of porosity counts where it is above 0 (InitTerrainMaps.c:356-359)
    for spec in soil_maps(case):
        g = case.grid
        if not spec.path.is_file() or spec.path.stat().st_size < spec.expected_bytes(
                g.nrows, g.ncols):
            raise NotApplicable(f"DHSVM cannot read the map of {spec.label} (see DHSVM-MAP-001)")
        held = np.fromfile(spec.path, F4, count=most * g.nrows * g.ncols)
        held = held.reshape(most, g.nrows, g.ncols)[:, case.mask]
        there = (held > 0) & (np.arange(most)[:, None] < layers)
        numbers["Porosity" if spec.label == "soil porosity" else "Field Capacity"][there] = (
            held[there])
    below = case.soil_depth[case.mask].astype(F4)
    for row in thickness:
        below = below - row
    with np.errstate(invalid="ignore"):
        known &= np.isfinite(below) & (below > 0) & (layers > 0)
        for values in numbers.values():
            known &= np.isfinite(values).all(axis=0)
    if not known.any():
        raise NotApplicable("no basin cell has a soil that the tables and maps describe (see "
                            "DHSVM-MAP-002, DHSVM-MAP-003 and the DHSVM-SOIL rules)")
    layers[~known] = 0
    for values in (thickness, *numbers.values()):
        values[:, ~known] = 0
    below[~known] = 0
    return SoilTable(layers, thickness, below, numbers["Porosity"], numbers["Field Capacity"],
                     numbers["Wilting Point"], known)


@dataclass(frozen=True)
class SoilStart:
    """The water in the soil of the basin cells, m3 for each m3: as the state has it and as DHSVM
    goes on with it. Root zones have a row each; what a cell does not have is 0."""

    soil: SoilTable
    roots: np.ndarray  # in the file
    deep: np.ndarray
    roots_taken: np.ndarray  # by DHSVM
    deep_taken: np.ndarray
    lost: np.ndarray  # m of water that DHSVM drops, because the soil has no room for it

    def metres(self, roots: np.ndarray, deep: np.ndarray) -> np.ndarray:
        """Water contents as metres of water in each cell."""
        return ((roots.astype("f8") * self.soil.thickness).sum(axis=0)
                + deep.astype("f8") * self.soil.below)


def start_of_soil(moisture: np.ndarray, soil: SoilTable) -> SoilStart:
    """What DHSVM makes of the first data sets of the soil state, the water contents.

    A number below 0 counts as 0. A root zone that is drier than the wilting point of the lowest
    zone gets that. The source means to raise the soil below the roots to its field capacity as
    well (InitModelState.c:328-332), but reads a field capacity that nothing has set, and that is
    0 (InitTerrainMaps.c:332-333, 393-400). Then, if the soil below the roots is full, water that
    is too much for it moves up from one zone to the next, and what is left on top is dropped
    (WaterTableDepth.c:84-113; InitModelState.c:409-416).
    """
    zones = np.arange(len(soil.thickness))[:, None] < soil.layers
    roots = np.where(zones, moisture[:-1], 0).astype(F4)
    deep = np.take_along_axis(moisture, soil.layers[None], axis=0)[0].astype(F4)
    deep = np.where(soil.known, deep, ZERO)
    with np.errstate(invalid="ignore", over="ignore"):
        wilting = soil.lowest(soil.wilting_point)
        taken = np.where(roots < 0, ZERO, roots)
        taken = np.where(zones & (taken < wilting), wilting, taken)
        filled = np.where(deep < 0, ZERO, deep)
        room = soil.lowest(soil.porosity)
        full = soil.known & (filled >= room)
        up = np.where(full, (filled - room) * soil.below, ZERO)
        filled = np.where(full, room, filled)
        for k in range(len(taken) - 1, -1, -1):
            here = full & zones[k]
            thick = np.where(here, soil.thickness[k], np.float32(1))
            raised = taken[k] + up / thick
            over = here & (raised >= soil.porosity[k])
            taken[k] = np.where(over, soil.porosity[k], np.where(here, raised, taken[k]))
            up = np.where(over, (raised - soil.porosity[k]) * soil.thickness[k],
                          np.where(here, ZERO, up))
            full = np.where(here, over, full)
        lost = np.where(full, up, ZERO)
    return SoilStart(soil, roots, deep, taken, filled, lost)
