"""DHSVM's own flow directions (SlopeAspect.c), and where the water ends that follows them.

The cases here are small enough to check by hand. tests/test_dhsvm_runs.py compares the same
functions with DHSVM's own.
"""

from __future__ import annotations

import numpy as np
import pytest

from wader.models.dhsvm.flow import EIGHT, FOUR, OUTSIDE, dead_ends, flow_directions


def ways(dem, neighbours=8, mask=None, outside=0, cell=10.0):
    dem = np.array(dem, dtype=float)
    mask = np.ones(dem.shape, dtype="u1") if mask is None else np.array(mask, dtype="u1")
    return flow_directions(dem, mask, outside, cell, neighbours)


def takers(found, row, col):
    """{(row, column) of a neighbour, or OUTSIDE: its share} for one cell."""
    here = np.flatnonzero((found.cells == (row, col)).all(axis=1))[0]
    return {OUTSIDE if t == OUTSIDE else tuple(found.cells[t].tolist()): pytest.approx(s)
            for t, s in zip(found.target[here].tolist(), found.share[here].tolist(), strict=True)
            if s > 0}


def ends_of(found, channels=()):
    channel = np.array([tuple(c) in set(channels) for c in found.cells.tolist()])
    return dead_ends(found, channel)


# ------------------------------------------------------------ eight neighbours
def test_the_largest_drop_per_distance_takes_the_water():
    # 14 m down over the diagonal of 14.1 m is less steep than 10 m down over 10 m
    assert takers(ways([[90, 90, 90], [90, 50, 40], [90, 90, 36]]), 1, 1) == {(1, 2): 1}
    assert takers(ways([[90, 90, 90], [90, 50, 40], [90, 90, 35]]), 1, 1) == {(2, 2): 1}


def test_the_first_of_equal_neighbours_takes_the_water():
    for first in range(8):
        dem = np.full((3, 3), 50.0)
        for row, col in 1 + EIGHT[:first]:
            dem[row, col] = 60  # these come first and rise
        assert takers(ways(dem), 1, 1) == {tuple((1 + EIGHT[first]).tolist()): 1}


def test_a_small_rise_counts_as_level():
    # 0.009 m in 10 m is less than 0.001, and 0.011 m is more: the cell is then a pit
    level = [[90, 90, 90], [90, 50, 50.009], [90, 90, 90]]
    assert takers(ways(level), 1, 1) == {(1, 2): 1}
    assert takers(ways([[90, 90, 90], [50.011, 50, 50.013], [90, 90, 90]]), 1, 1) == {(1, 0): 1}


def test_a_pit_gives_to_its_lowest_neighbour():
    pit = [[70, 65, 70], [70, 50, 61], [60.5, 70, 70]]
    assert takers(ways(pit), 1, 1) == {(2, 0): 1}  # the lowest, although 61 is less steep


def test_water_does_not_leave_through_the_edge_or_the_mask():
    slope = np.arange(9.0).reshape(3, 3) + 10
    assert takers(ways(slope), 0, 0) == {(0, 1): 1}  # the lowest cell, on the edge of the grid
    mask = [[0, 1, 1], [0, 1, 1], [1, 1, 1]]
    found = ways(slope, mask=mask)
    assert len(found.cells) == 7 and (found.target[found.share > 0] != OUTSIDE).all()
    assert takers(found, 1, 1) == {(0, 1): 1}


def test_a_neighbour_at_the_outside_value_is_passed_over():
    # DHSVM knows a cell outside the basin by its elevation, which it sets to that value
    dem = [[9, 9, 9], [9, 5, 0], [9, 4, 9]]
    assert takers(ways(dem), 1, 1) == {(2, 1): 1}
    assert takers(ways([[9, 9, 9], [9, 5, 0], [9, 9, 9]]), 1, 1) == {(1, 2): 1}  # as for a pit
    # an outside value of 255 and a mask that holds it: the cells there count as neighbours
    mask = [[1, 1, 255], [1, 1, 255], [1, 1, 255]]
    high, low = [[900, 900, 900], [900, 500, 400], [900, 450, 900]], [450, 255]
    assert takers(ways(high, mask=mask, outside=255), 1, 1) == {OUTSIDE: 1}
    high[1][2] = low[1]  # but not at 255 m
    assert takers(ways(high, mask=mask, outside=255), 1, 1) == {(2, 1): 1}


def test_elevations_are_single_precision():
    # two floats of 4 bytes apart by one step at 5000 m; in 8 bytes the second is lower
    dem = np.full((3, 3), 9000.0)
    dem[1, 1], dem[1, 2], dem[2, 1] = 6000, 5000.0001, 5000
    assert np.float32(5000.0001) == np.float32(5000)
    assert takers(ways(dem), 1, 1) == {(2, 1): 1}


# ------------------------------------------------------------- four neighbours
def test_four_neighbours_divide_the_water_by_the_aspect():
    rows, cols = np.mgrid[0:3, 0:3]
    assert takers(ways(100 - 5 * rows, 4), 1, 1) == {(2, 1): 1}
    # three parts south to one east: 191 and 64 of 255
    south_east = takers(ways(100 - 6 * rows - 2 * cols, 4), 1, 1)
    assert south_east == {(2, 1): 191 / 255, (1, 2): 64 / 255}


def test_four_neighbours_on_a_flat_send_the_water_north():
    assert takers(ways(np.full((3, 3), 7.0), 4), 1, 1) == {(0, 1): 1}
    # at the northern edge nothing is left of that, and the first of the lowest takes it
    assert takers(ways(np.full((3, 3), 7.0), 4), 0, 1) == {(0, 2): 1}


def test_four_neighbours_do_not_ask_who_is_lower():
    # the plane falls to the east, where the next cell is a dam
    dem = [[9, 7, 1], [9, 7, 30], [9, 7, 1]]
    assert (1, 2) not in takers(ways([[9, 7, 5], [9, 7, 60], [9, 7, 5]], 4), 1, 1)
    dem[1][2] = 9
    assert takers(ways(dem, 4), 1, 1) == {(1, 2): 1}


def test_what_would_leave_the_basin_goes_to_nobody():
    rows, cols = np.mgrid[0:3, 0:4]
    dem = 100 - 5 * rows - 5 * cols
    mask = np.ones((3, 4))
    mask[2, 1] = 0  # south of the cell; the east takes all
    assert takers(ways(dem, 4, mask), 1, 1) == {(1, 2): 1}


# ------------------------------------------------------------------- dead ends
def test_a_pit_on_a_slope():
    rows, _ = np.mgrid[0:7, 0:3]
    dem = 100.0 - 10 * rows
    valley = [(6, 0), (6, 1), (6, 2)]
    assert ends_of(ways(dem), valley) == []
    dem[3, 1] = 20  # lower than all around it
    found = ways(dem)
    (end,) = ends_of(found, valley)
    # its lowest neighbour is the first of the next row, which gives the water back
    assert found.cells[end.cells].tolist() == [[3, 1], [4, 0]]
    # the two take the water of their row and of the rows above; below, all goes on to the valley
    behind = {tuple(c) for c in found.cells[end.sources].tolist()}
    assert behind >= {(0, 1), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (4, 0)}
    assert end.water == len(behind) and not behind & {(5, 0), (5, 1), (5, 2), *valley}
    # a channel in one of the two is enough
    assert ends_of(found, [*valley, (3, 1)]) == [] == ends_of(found, [*valley, (4, 0)])


def test_level_ground_without_a_channel():
    flat = np.full((4, 4), 3.0)
    found = ways(flat)
    ends = ends_of(found)
    assert sum(end.water for end in ends) == pytest.approx(16)
    # the first of equal neighbours is the one to the south-west
    assert sum(len(end.sources) for end in ends) == 16
    for end in ends:
        assert set(end.cells.tolist()) <= set(end.sources.tolist())
    # one channel cell in every loop is enough
    channels = [found.cells[end.cells[0]].tolist() for end in ends]
    assert ends_of(found, [tuple(c) for c in channels]) == []


@pytest.mark.parametrize("neighbours", [4, 8])
def test_the_water_is_all_accounted_for(neighbours):
    """The water of every dead end against the solution of the linear equations for it."""
    rng = np.random.default_rng(11)
    with_dead_ends = 0
    for _ in range(80):
        shape = rng.integers(3, 14, 2)
        dem = np.round(rng.random(shape) * rng.choice([5, 40, 400]))
        found = flow_directions(dem, (rng.random(shape) < 0.9).astype("u1"), 0, 30.0, neighbours)
        count = len(found.cells)
        channel = rng.random(count) < 0.15
        ends = dead_ends(found, channel)
        inside = [int(cell) for end in ends for cell in end.cells]
        assert len(set(inside)) == len(inside) and not channel[inside].any()
        # one step of the water as a matrix, and how often water is in each cell on its way.
        # A closed group of cells that was missed would leave these equations without a solution
        step = np.zeros((count, count + 1))
        np.add.at(step, (np.arange(count)[:, None], found.target), found.share)
        way = ~channel
        way[inside] = False
        assert step[way].sum(axis=1) == pytest.approx(np.ones(way.sum()))
        visits = np.linalg.solve(np.eye(way.sum()) - step[np.ix_(way, np.append(way, False))].T,
                                 np.ones(way.sum()))
        gets = visits @ step[way]
        for end in ends:
            assert end.water == pytest.approx(len(end.cells) + gets[end.cells].sum(), abs=1e-3)
            feeding = np.zeros(count, dtype=bool)
            feeding[end.sources] = True
            assert feeding[end.cells].all()
            # nothing outside of the sources gives them water, channels aside
            others = ~feeding & ~channel
            assert not step[others][:, np.append(feeding, False)].any()
        assert sum(end.water for end in ends) == pytest.approx(
            count - channel.sum() - gets[np.append(channel, False)].sum(), abs=1e-3)
        with_dead_ends += bool(ends)
    assert with_dead_ends > 20


def test_a_cell_without_a_neighbour():
    mask = np.zeros((5, 5))
    mask[1, 1] = mask[3, 3] = mask[3, 4] = 1
    dem = np.full((5, 5), 10.0)
    dem[3, 4] = 9
    for neighbours in (4, 8):
        found = ways(dem, neighbours, mask)
        ends = ends_of(found, [(3, 4)])
        assert [found.cells[end.cells].tolist() for end in ends] == [[[1, 1]]]
        assert ends[0].water == 1 and ends[0].sources.tolist() == ends[0].cells.tolist()


def test_water_that_leaves_through_an_outside_value_above_zero():
    dem = np.array([[30, 20, 10.0]] * 3)
    mask = np.where(np.arange(3) < 2, 1, 255) * np.ones((3, 1))
    found = ways(dem, 8, mask, outside=255)
    (end,) = ends_of(found)
    assert not len(end.cells) and end.water == 6 and len(end.sources) == 6


def test_the_steps_are_dhsvms():
    assert FOUR.tolist() == [[-1, 0], [0, 1], [1, 0], [0, -1]]
    assert sorted(EIGHT.tolist()) == sorted(
        [r, c] for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0))
