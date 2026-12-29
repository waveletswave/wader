"""What EF5 makes of its parameters.

A parameter is a number in the control file, and it can have a grid besides, ``WM`` and
``WM_GRID``. EF5 multiplies the two in every cell (e.g. CRESTModel.cpp:309-327). Then it looks at
some of the products and replaces those that cannot be, without a message or with one that names
neither the parameter nor the cell (CRESTModel.cpp:334-371, KinematicRoute.cpp:467-493).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from wader.models.ef5.control import Gauge, Number, ParameterSet
from wader.models.ef5.grids import Grid

INF = math.inf
ZERO = np.float32(0.01)  # what EF5 puts for a 0 in a grid (CRESTModel.cpp:314-316)


@dataclass(frozen=True)
class Meaning:
    """The unit of a parameter, the values that it can have, and what EF5 does with others."""

    unit: str
    least: float = 0.0
    most: float = INF
    below: str = ""  # what happens to a smaller value
    above: str = ""  # and to a greater one
    source: str = ""
    zero: str = ""  # what 0 does, where 0 cannot be


_CREST = {
    "wm": Meaning("mm", zero="divides by it and gets nan for the water in the soil, and no flow",
                  below="takes 100 mm and starts with dry soil",
                  source="CRESTModel.cpp:171-197, 329-341"),
    "b": Meaning("", below="takes 1", source="CRESTModel.cpp:357-360"),
    "im": Meaning("share", most=1.0, below="takes 0", above="takes 1, all of the cell",
                  source="CRESTModel.cpp:304-307, 347-355"),
    "ke": Meaning("", below="makes rain of the evapotranspiration",
                  source="CRESTModel.cpp:139-151"),
    "fc": Meaning("mm/h", below="takes 1 mm/h", source="CRESTModel.cpp:367-371"),
    "iwu": Meaning("% of WM", most=100.0, below="takes 0",
                   above="lets the water above WM run off in the first step",
                   source="CRESTModel.cpp:161-169, 329-332, 338-341"),
}
MEANINGS: dict[str, dict[str, Meaning]] = {
    "crest": _CREST,
    "crestphys": {
        **{name: _CREST[name] for name in ("wm", "b", "im", "ke", "fc", "iwu")},
        "ksoil": Meaning("share per hour", most=1.0, below="takes 0", above="takes 1",
                         source="CRESTPhysModel.cpp:297-298, 460-464"),
        "igw": Meaning("% of HMAXAQ", most=100.0, below="starts with less than no groundwater",
                       above="lets the water above HMAXAQ run off in the first step",
                       source="CRESTPhysModel.cpp:317-325, 401-404"),
        "hmaxaq": Meaning("mm", zero="divides by it and gets nan for the groundwater, and no flow",
                          below="takes 0.1 mm",
                          source="CRESTPhysModel.cpp:317-328, 448-450"),
        "gwc": Meaning("mm/h", below="takes 0", source="CRESTPhysModel.cpp:326-328, 456-458"),
        "gwe": Meaning("", below="takes 0", source="CRESTPhysModel.cpp:327-328, 452-454"),
    },
    "kw": {
        "under": Meaning("m/s on a slope of 1",
                         below="sends the interflow of a cell to the next channel in one step",
                         source="KinematicRoute.cpp:517-522, 535-559"),
        "leaki": Meaning("share per time step", most=1.0, below="takes 0", above="takes 1",
                         source="KinematicRoute.cpp:310-317, 467-475"),
        "th": Meaning("cells", below="makes a channel of every cell",
                      source="KinematicRoute.cpp:495-501"),
        "isu": Meaning("mm/s", below="starts with less than no interflow",
                       source="KinematicRoute.cpp:309-317, 440-442"),
        "alpha": Meaning("m2 at 1 m3/s", below="takes 1", source="KinematicRoute.cpp:477-481"),
        "beta": Meaning("", most=1.0, below="takes 0.6",
                        above="lets a flood get slower as it rises. It has the area of the water "
                              "as ALPHA x flow^BETA, not the flow as ALPHA x area^BETA, as its "
                              "manual says; for that one take the inverse of BETA, and "
                              "ALPHA^(-1/BETA) for ALPHA",
                        source="KinematicRoute.cpp:381-405, 489-493"),
        "alpha0": Meaning("m at 1 m2/s", below="takes 1", source="KinematicRoute.cpp:483-487"),
    },
}
# The water at the start. With a grid for one of these EF5 passes over the number and the grid
# alike, and starts without that water.
STARTS = {
    "crest": {"iwu": "CRESTModel.cpp:329-332"},
    "crestphys": {"iwu": "CRESTPhysModel.cpp:396-399", "igw": "CRESTPhysModel.cpp:401-404"},
    "kw": {"isu": "KinematicRoute.cpp:440-442"},
}


@dataclass
class InCells:
    """One parameter in the cells that EF5 computes."""

    values: np.ndarray  # float32, as EF5 has them before it replaces any
    given: np.ndarray  # False where the grid has no value, or does not reach
    reached: np.ndarray  # False beside the grid, where EF5 takes the number alone


def numbers_for(sets: ParameterSet, gauge: Gauge | None, default: Gauge | None,
                above: dict[Gauge, Gauge | None]) -> dict[str, Number] | None:
    """The numbers for the cells of a gauge: its own, those of the next gauge downstream that has
    some, or those of ``DEFAULTPARAMSGAUGE`` (BasicGrids.cpp:853-885, 990-1015)."""
    while gauge is not None:
        if gauge in sets.numbers:
            return sets.numbers[gauge]
        gauge = above.get(gauge)
    return sets.numbers.get(default)


def in_cells(name: str, water: bool, numbers: np.ndarray, grid: Grid | None, dem: Grid,
             cells: np.ndarray) -> InCells:
    """``InitializeParameters`` for one parameter: the number of each cell, times its grid."""
    values = numbers.astype("f4")
    given = np.ones(len(cells), bool)
    if grid is None:
        if name == "im" and water:  # a percentage, but only without a grid
            values = (values.astype("f8") / 100.0).astype("f4")
        return InCells(values, given, given)
    row, column = np.divmod(cells, dem.shape[1])
    if grid.shape != dem.shape:  # EF5 looks up the upper left corner of each cell
        column, row, given = grid.at(*dem.corner(column, row))
    factor = grid.data[row, column]
    has = given & (factor != grid.nodata) & ~np.isnan(factor)
    factor = np.where(factor == 0, ZERO, factor)
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.where(given, values * factor, values)
    return InCells(values, has, given)
