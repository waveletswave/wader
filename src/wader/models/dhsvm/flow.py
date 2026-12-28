"""Where DHSVM sends the water on the ground: its own flow directions.

DHSVM reads no map of flow directions. At start-up it finds for every basin cell the
neighbours that take its water, from the DEM and the basin mask alone (SlopeAspect.c:236-312).
A cell without a channel hands all its surface water to them, one cell further in every time
step (RouteSurface.c:58-114), and with ``Gradient = TOPOGRAPHY`` the water that moves in its
soil as well (RouteSubSurface.c:176-181, 258-270). Only a cell with a channel gives water to
the channel (DHSVMChannel.c:240-251). So where these directions lead round among cells without
a channel, the water never leaves.

``flow_directions`` repeats what SlopeAspect.c computes, in single precision where the C code
has it; tests/test_dhsvm_runs.py compares it with that function itself. ``dead_ends`` then
follows the water. Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Steps in (row, column) to the neighbours of a cell, in DHSVM's order (globals.c:14-17;
# SlopeAspect.c:49-55 has the eight once more, for the slope).
EIGHT = np.array([(1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1)])
FOUR = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])
STEPS = {4: FOUR, 8: EIGHT}
OUTSIDE = -1  # target of water that leaves the basin
MOST_STEPS = 20_000  # for which water is followed: over two years of hourly steps
F4 = np.float32


@dataclass(frozen=True)
class Directions:
    """Which neighbours take the water of each basin cell.

    ``cells`` has the row and the column of every basin cell; the other two arrays have a row
    for each of them and a column for each of its four or eight neighbours. ``share`` is the
    part of the water that the neighbour takes and ``target`` is the neighbour's place in
    ``cells``, or OUTSIDE. The shares of a cell add up to 1, or to 0 where no neighbour lies in
    the basin.
    """

    cells: np.ndarray
    target: np.ndarray
    share: np.ndarray


def flow_directions(dem: np.ndarray, mask_values: np.ndarray, outside: int, cellsize: float,
                    neighbours: int) -> Directions:
    """The directions that ElevationSlopeAspect stores in TopoMap.Dir and TotalDir, for
    ``Routing Neighbors`` of 4 or 8. ``mask_values`` is the mask as it is in the file and
    ``outside`` the ``Outside Basin Value``."""
    dem = dem.astype(F4)
    basin = mask_values != outside
    cells = np.argwhere(basin)
    number = np.full(dem.shape, OUTSIDE)
    number[basin] = np.arange(len(cells))

    def around(steps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row and column of the neighbours, and whether they lie on the grid."""
        at = cells[:, None, :] + steps
        on_grid = ((at >= 0) & (at < dem.shape)).all(axis=2)
        return np.where(on_grid, at[..., 0], 0), np.where(on_grid, at[..., 1], 0), on_grid

    # A neighbour off the grid, or one where the mask holds 0 (not the outside value), gets the
    # outside value for its elevation, and DHSVM knows it by that (SlopeAspect.c:261-269, 187).
    row, col, on_grid = around(EIGHT)
    inside = on_grid & (mask_values[row, col] != 0)
    elevation = np.where(inside, dem[row, col], F4(outside))
    if neighbours == 8:
        takes = _steepest(dem[basin], elevation, F4(outside), F4(cellsize))
    else:
        takes = _by_aspect(dem[basin], elevation, F4(outside), F4(cellsize))
        row, col, on_grid = around(FOUR)
    target = np.where(on_grid, number[row, col], OUTSIDE)

    # A cell that none of them takes water from gives it to its lowest neighbour in the basin,
    # higher or lower than itself (SlopeAspect.c:282-309).
    height = np.where((target != OUTSIDE) & ~np.isnan(dem[row, col]), dem[row, col], np.inf)
    lowest = height.argmin(axis=1)
    left = np.flatnonzero((takes.sum(axis=1) == 0) & np.isfinite(height.min(axis=1)))
    takes[left, lowest[left]] = 255
    total = takes.sum(axis=1, keepdims=True)
    share = np.divide(takes, total, out=np.zeros(takes.shape), where=total > 0)
    return Directions(cells, target, share)


def _steepest(here: np.ndarray, around: np.ndarray, outside: np.float32,
              dx: np.float32) -> np.ndarray:
    """All to the neighbour with the largest drop per distance, the first of equal ones. A rise
    of less than 0.001 counts as no drop at all (SlopeAspect.c:178-227)."""
    diagonal = np.sqrt(np.float64(dx * dx + dx * dx))
    fall = here[:, None] - around
    drop = np.where(EIGHT.all(axis=1), fall.astype("f8") / diagonal, fall / dx).astype(F4)
    drop[(drop < 0) & (drop.astype("f8") > -0.001)] = 0
    drop[(around == outside) | ~(drop >= 0)] = -1
    best = drop.argmax(axis=1)
    takes = np.zeros(around.shape, dtype=int)
    found = np.flatnonzero(drop[np.arange(len(best)), best] >= 0)
    takes[found, best[found]] = 1
    return takes


def _by_aspect(here: np.ndarray, around: np.ndarray, outside: np.float32,
               dx: np.float32) -> np.ndarray:
    """Down the slope of the plane through the eight neighbours, divided between the one or two
    of the four that lie on that side (SlopeAspect.c:69-109, 135-177). DHSVM does not look
    whether these are lower than the cell. What would leave the basin goes to nobody."""
    e = np.where(around == outside, here[:, None], around).T
    two, eight = F4(2), F4(8)
    east = ((e[0] + two * e[7] + e[6]) - (e[2] + two * e[3] + e[4])) / (eight * dx)
    north = ((e[0] + two * e[1] + e[2]) - (e[4] + two * e[5] + e[6])) / (eight * dx)
    aspect = np.arctan2(east.astype("f8"), north.astype("f8")).astype(F4)
    aspect[(east == 0) & (north == 0)] = 0
    cosine = np.cos(aspect.astype("f8")).astype(F4)
    sine = np.sin(aspect.astype("f8")).astype(F4)
    # to the north, east, south and west; the neighbour there is number 5, 3, 1 and 7 of EIGHT
    width = np.maximum(np.stack([cosine, sine, -cosine, -sine], axis=1), 0) * dx
    width[around[:, [5, 3, 1, 7]] == outside] = 0
    whole = (np.abs(sine.astype("f8")) * dx + np.abs(cosine.astype("f8")) * dx).astype(F4)
    with np.errstate(invalid="ignore"):
        parts = (width / whole[:, None]).astype("f8") * 255 + 0.5
    return np.where(np.isnan(parts), 0, parts).astype(int)


@dataclass(frozen=True)
class DeadEnd:
    """Cells without a channel that pass their water round among themselves.

    ``cells`` and ``sources`` are places in ``Directions.cells``: the cells of the dead end,
    and all from which some water gets there, these included. ``water`` is the amount that ends
    there of what the basin cells start with.
    """

    cells: np.ndarray
    sources: np.ndarray
    water: float


def dead_ends(directions: Directions, channel: np.ndarray,
              water: np.ndarray | None = None) -> list[DeadEnd]:
    """Where water ends that reaches no channel, the place with the most water first.
    ``channel`` says for every basin cell whether it has a channel, and ``water`` what it
    starts with: 1 if there is nothing given."""
    count = len(directions.cells)
    giver, k = np.nonzero((directions.share > 0) & ~channel[:, None])
    taker = directions.target[giver, k]
    share = directions.share[giver, k]
    feeds: list[list[int]] = [[] for _ in range(count + 1)]  # the last one: beyond the basin
    gives: list[list[int]] = [[] for _ in range(count)]
    for a, b in zip(giver.tolist(), taker.tolist(), strict=True):
        feeds[b].append(a)  # OUTSIDE = -1 is the last one
        gives[a].append(b)

    def upstream(starts: list[int]) -> set[int]:
        seen, todo = set(starts), list(starts)
        while todo:
            new = [cell for cell in feeds[todo.pop()] if cell not in seen]
            seen.update(new)
            todo += new
        return seen

    fine = upstream(np.flatnonzero(channel).tolist())
    rest = [cell for cell in range(count) if cell not in fine]
    ends = _closed_sets(rest, gives)

    # Follow the water of all cells, one cell further at a time as DHSVM does, until it is in a
    # channel, in a dead end or outside. With eight neighbours that has an end. With four, less
    # and less is left on the way: out of some loops only one part in 255 gets in each round.
    stops = np.append(channel, True)
    for end in ends:
        stops[end] = True
    amount = np.append(np.ones(count) if water is None else water.astype("f8"), 0.0)
    little = 1e-6 * amount.sum()
    settled = np.where(stops, amount, 0.0)
    moving = amount - settled
    onto = np.where(taker == OUTSIDE, count, taker)
    for _ in range(MOST_STEPS):
        if moving.sum() <= little:
            break
        moving = np.bincount(onto, weights=moving[giver] * share, minlength=count + 1)
        settled += np.where(stops, moving, 0.0)
        moving[stops] = 0.0
    found = [DeadEnd(np.array(end), np.array(sorted(upstream(end))),
                     float(settled[end].sum())) for end in ends]
    if feeds[OUTSIDE]:
        found.append(DeadEnd(np.array([], dtype=int),
                             np.array(sorted(upstream([OUTSIDE]) - {OUTSIDE})),
                             float(settled[OUTSIDE])))
    return sorted(found, key=lambda end: -end.water)


def _closed_sets(cells: list[int], gives: list[list[int]]) -> list[list[int]]:
    """Of ``cells``, whose water goes only to each other or out of the basin, the groups that
    water cannot leave: the strongly connected ones without a way out (Tarjan 1972)."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    group: dict[int, int] = {}
    groups: list[list[int]] = []
    trail: list[int] = []
    for start in cells:
        if start in index:
            continue
        work = [(start, iter(gives[start]))]
        index[start] = low[start] = len(index)
        trail.append(start)
        while work:
            cell, others = work[-1]
            for other in others:
                if other == OUTSIDE:
                    continue
                if other not in index:
                    index[other] = low[other] = len(index)
                    trail.append(other)
                    work.append((other, iter(gives[other])))
                    break
                if other not in group:
                    low[cell] = min(low[cell], index[other])
            else:
                work.pop()
                if work:
                    above = work[-1][0]
                    low[above] = min(low[above], low[cell])
                if low[cell] == index[cell]:
                    members = []
                    while not members or members[-1] != cell:
                        members.append(trail.pop())
                        group[members[-1]] = len(groups)
                    groups.append(sorted(members))
    return [members for number, members in enumerate(groups)
            if all(other != OUTSIDE and group[other] == number
                   for cell in members for other in gives[cell])]
