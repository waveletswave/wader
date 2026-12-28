"""Mutation operators for what the state files hold: see ``mutate``, which holds the others, and
those that change the size of these files.
"""

from __future__ import annotations

import numpy as np

from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.maps import max_soil_layers, max_veg_layers
from wader.models.dhsvm.mutate import (
    Mutated,
    MutationError,
    MutationInfo,
    _basin_cells,
    _operator,
    _state_mutant,
    _state_spec,
)
from wader.models.dhsvm.states import CANOPY, SNOW, SNOW_SETS, SOIL

SWQ, LOWER, SURFACE = (SNOW_SETS.index(name) for name in ("Swq", "TPack", "TSurf"))


def _sets(case: DhsvmCase, label: str) -> np.ndarray:
    """All data sets of a state file: set, row, column."""
    spec, g = _state_spec(case, label), case.grid
    data = np.fromfile(spec.path, dtype="<f4")
    if data.size < spec.layers * g.nrows * g.ncols or data.size % (g.nrows * g.ncols):
        raise MutationError(f"{spec.path} does not hold {spec.layers} data sets of {g.nrows} x "
                            f"{g.ncols} 4-byte floats")
    return data.reshape(-1, g.nrows, g.ncols)


def _mutant(case: DhsvmCase, name: str, label: str, sets: np.ndarray, change: str) -> Mutated:
    path = _state_spec(case, label).path
    return _state_mutant(case, name, label, sets.tobytes(), f"{label} ({path.name}): {change}")


def _some(case: DhsvmCase, params: dict, cells: np.ndarray | None = None) -> np.ndarray:
    """9 basin cells, or as many as ``cells`` says, of ``cells`` if there are that many."""
    n = int(params.get("cells", 9))
    return cells[:n] if cells is not None and 0 < n <= len(cells) else _basin_cells(case, n)


@_operator(MutationInfo(
    name="nan-in-soil-state",
    title="Leave a few basin cells without a number for the water below the roots",
    targets=("DHSVM-STA-003",),
    description=(
        "Write nan for the water content below the roots of a few basin cells (9, or `cells`), as "
        "a program does that divides by the area of a cell without data."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings; the mass balance error is "
          "NaN, and on Chiwawa the hydrograph does not show it",
))
def nan_in_soil_state(case: DhsvmCase, params: dict) -> Mutated:
    sets, cells = _sets(case, SOIL), _some(case, params)
    row, column = cells[:, 0], cells[:, 1]
    layers = np.array([0, *case.soil_layers])[case.soil_type[row, column]]
    sets[layers, row, column] = np.nan
    return _mutant(case, "nan-in-soil-state", SOIL, sets,
                   f"the water content below the roots of {len(cells)} basin cells from row "
                   f"{row[0]}, column {column[0]} set to nan")


@_operator(MutationInfo(
    name="nodata-in-soil-state",
    title="Write -9999 for the water in the soil",
    targets=("DHSVM-STA-003",),
    description=(
        "Write -9999, the mark for missing data, for every water content in the soil of the "
        "basin, as in the state of a run with another basin mask."
    ),
    dhsvm="runs to the end with exit status 0 and one warning less, from root zones at the wilting "
          "point and no water below them; over a year on Chiwawa the outlet has 18% less flow, and "
          "99.6% less from November to March",
))
def nodata_in_soil_state(case: DhsvmCase, params: dict) -> Mutated:
    sets, water = _sets(case, SOIL), max_soil_layers(case) + 1
    sets[:water, case.mask] = -9999
    return _mutant(case, "nodata-in-soil-state", SOIL, sets,
                   f"the {water} water contents of every basin cell set to -9999")


@_operator(MutationInfo(
    name="soil-state-in-percent",
    title="Write the water in the soil in percent",
    targets=("DHSVM-STA-003",),
    description="Multiply every water content of the soil state by 100.",
    dhsvm="fills all pores, drops the rest of the water and runs to the end with exit status 0; it "
          "prints 'WARNING:excess water in soil profile'. Over a year on Chiwawa the outlet has "
          "25% more flow, and four times the flow from November to March",
))
def soil_state_in_percent(case: DhsvmCase, params: dict) -> Mutated:
    sets, water = _sets(case, SOIL), max_soil_layers(case) + 1
    wet = sets[:water] > 0
    sets[:water][wet] *= 100
    if not wet[:, case.mask].any():
        raise MutationError("there is no water in the soil state")
    return _mutant(case, "soil-state-in-percent", SOIL, sets,
                   f"the {water} water contents of every basin cell times 100")


@_operator(MutationInfo(
    name="nan-in-snow-state",
    title="Leave a few basin cells without a temperature of the snow surface",
    targets=("DHSVM-STA-004",),
    description=(
        "Write nan for the surface temperature of the snow (TSurf) in a few basin cells (9, or "
        "`cells`), with snow if there are that many."
    ),
    dhsvm="stops in the first time step with snow in one of these cells: 'Table index out of "
          "bounds', exit 47",
))
def nan_in_snow_state(case: DhsvmCase, params: dict) -> Mutated:
    sets = _sets(case, SNOW)
    cells = _some(case, params, np.argwhere(case.mask & (sets[SWQ] > 0)))
    sets[SURFACE, cells[:, 0], cells[:, 1]] = np.nan
    return _mutant(case, "nan-in-snow-state", SNOW, sets,
                   f"TSurf of {len(cells)} basin cells from row {cells[0, 0]}, column "
                   f"{cells[0, 1]} set to nan")


@_operator(MutationInfo(
    name="snow-state-in-kelvin",
    title="Write the temperatures of the snow in kelvin",
    targets=("DHSVM-STA-004",),
    description="Add 273.15 to both temperatures of the snow state (TPack and TSurf).",
    dhsvm="runs to the end with exit status 0 and the same warnings, and melts more snow than "
          "there is: on Chiwawa 77 mm become -52 mm in the first time step, and the channels get "
          "107 mm more in two days",
))
def snow_state_in_kelvin(case: DhsvmCase, params: dict) -> Mutated:
    sets = _sets(case, SNOW)
    if not (sets[SWQ, case.mask] > 0).any():
        raise MutationError("the snow state has no snow in the basin")
    sets[[LOWER, SURFACE]] += np.float32(273.15)
    return _mutant(case, "snow-state-in-kelvin", SNOW, sets, "TPack and TSurf plus 273.15")


@_operator(MutationInfo(
    name="canopy-state-in-mm",
    title="Write the rain and snow on the canopy in mm",
    targets=("DHSVM-STA-004",),
    description="Multiply all of the canopy interception state by 1000.",
    dhsvm="runs to the end with exit status 0 and the same warnings; in the first time step the "
          "water falls from the canopy: on Chiwawa 240 mm over the basin, where there were 0.24",
))
def canopy_state_in_mm(case: DhsvmCase, params: dict) -> Mutated:
    sets, held = _sets(case, CANOPY), 2 * max_veg_layers(case) + 1
    wet = sets[:held] > 0
    if not wet[:, case.mask].any():
        raise MutationError("the canopy state has no water in the basin")
    sets[:held][wet] *= 1000
    return _mutant(case, "canopy-state-in-mm", CANOPY, sets, "every number above 0 times 1000")
