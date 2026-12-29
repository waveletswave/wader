"""Mutation operators: write a copy of a DHSVM setup with one known error injected.

Each operator names the rules that must catch it and says what DHSVM itself
does with the mutant (``MutationInfo.dhsvm``); ``tests/test_dhsvm_runs.py``
checks that statement by running DHSVM on the Chiwawa case.

A mutant replaces one or more of the files the INPUT names and keeps every
other byte: the topology operators rewrite only the order and outlet fields of
the stream network and recompute routing orders as 1 + max(order of upstream
segments), so the result still satisfies DHSVM's routing-order requirement
(channel.c:538-549) and DHSVM reads and runs it.

Two kinds of mutant do not replace a file the INPUT names. Some change the
text of an INPUT entry (the output directory). Others change a state file,
which DHSVM finds through a directory entry and a name it builds itself; they
bring their own state directory, with links to the files they leave alone.
"""

from __future__ import annotations

import re
import shutil
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wader.core.rules import MutationError, spare
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig, c_floats
from wader.models.dhsvm.flow import EIGHT, MOST_STEPS, dead_ends, flow_directions
from wader.models.dhsvm.io import replace_token, rewrite_network
from wader.models.dhsvm.maps import (
    STATE_DIRECTORY,
    MapSpec,
    expected_maps,
    state_files,
    state_stamp,
)

NETWORK = ("ROUTING", "Stream Network File")
STREAM_MAP = ("ROUTING", "Stream Map File")
CLASSES = ("ROUTING", "Stream Class File")
DEM = ("TERRAIN", "DEM File")
SOIL_DEPTH = ("SOILS", "Soil Depth File")
SOIL_TYPE = ("SOILS", "Soil Map File")
VEG_TYPE = ("VEGETATION", "Vegetation Map File")
OUTPUT_DIRECTORY = ("OUTPUT", "Output Directory")

# DHSVM builds state file names in char[NAMESIZE + 1] (InitModelState.c:57; settings.h:94).
# The longest, "Interception.State.MM.DD.YYYY.HH.MM.SS.bin", has 42 characters.
STATE_PREFIX_MAX = 127 - 42


@dataclass(frozen=True)
class MutationInfo:
    name: str
    title: str
    targets: tuple[str, ...]
    description: str
    dhsvm: str = "runs to the end without an error"  # what DHSVM does with the mutant


@dataclass
class Mutated:
    """A mutant: new contents for some of the files the INPUT names, new text for some
    INPUT entries, and files of its own."""

    info: MutationInfo
    files: dict[tuple[str, str], bytes]  # INPUT (section, key) -> new file content
    changes: list[str] = field(default_factory=list)
    downstream: dict[int, int | None] | None = None  # topology operators only
    order: dict[int, int] | None = None
    # INPUT (section, key) -> new text; "{out}" stands for the mutant's directory, and
    # "{fill:N}" for as many letters as make the whole text N characters long
    values: dict[tuple[str, str], str] = field(default_factory=dict)
    # other changes of the INPUT, made after those
    edits: list[Callable[[DhsvmConfig], DhsvmConfig]] = field(default_factory=list)
    # files of the mutant's own, by path below its directory: new content, or an
    # existing file to link to
    tree: dict[str, bytes] = field(default_factory=dict)
    links: dict[str, Path] = field(default_factory=dict)


Operator = Callable[[DhsvmCase, dict], Mutated]
MUTATIONS: dict[str, tuple[MutationInfo, Operator]] = {}


def _operator(info: MutationInfo) -> Callable[[Operator], Operator]:
    def deco(fn: Operator) -> Operator:
        MUTATIONS[info.name] = (info, fn)
        return fn
    return deco


def _text(lines: list[str]) -> bytes:
    return "\n".join(lines).encode("latin-1")


# ------------------------------------------------------------------ helpers
def routing_orders(down: dict[int, int | None]) -> dict[int, int]:
    """order = 1 + max(order of upstream segments); headwaters get 1."""
    children: dict[int, list[int]] = defaultdict(list)
    for s, d in down.items():
        if d is not None:
            children[d].append(s)
    order: dict[int, int] = {}
    for start in down:
        if start in order:
            continue
        stack, on_path = [(start, False)], set()
        while stack:
            node, done = stack.pop()
            if done:
                order[node] = 1 + max((order[c] for c in children[node]), default=0)
                on_path.discard(node)
                continue
            if node in order:
                continue
            if node in on_path:
                raise MutationError(f"links form a cycle through segment {node}")
            on_path.add(node)
            stack.append((node, True))
            stack.extend((c, False) for c in children[node] if c not in order)
    return order


def _tree(case: DhsvmCase) -> tuple[dict[int, int | None], dict[int, list[int]], int]:
    """Intended downstream map, children lists, and the outlet with the largest tree."""
    down = case.network.intended_downstream()
    children: dict[int, list[int]] = defaultdict(list)
    for s, d in down.items():
        if d is not None:
            children[d].append(s)
    outlets = [s for s, d in down.items() if d is None]
    if not outlets:
        raise MutationError("the network has no outlet")
    main = max(outlets, key=lambda o: (_size(children, o), -o))
    return down, children, main


def _size(children: dict[int, list[int]], root: int) -> int:
    """Number of segments in the tree that drains through ``root`` (itself included)."""
    n, todo, seen = 0, [root], {root}
    while todo:
        x = todo.pop()
        n += 1
        for c in children[x]:
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return n


def _path_lengths(case: DhsvmCase, children: dict[int, list[int]], root: int) -> dict[int, float]:
    """Channel length from each segment of the tree down to ``root`` (both included)."""
    by_id = case.network.by_id()
    dist = {root: by_id[root].length}
    todo = deque([root])
    while todo:
        x = todo.popleft()
        for c in children[x]:
            if c not in dist:
                dist[c] = dist[x] + by_id[c].length
                todo.append(c)
    return dist


def _finish(case: DhsvmCase, info: MutationInfo, down: dict[int, int | None],
            changes: list[str]) -> Mutated:
    order = routing_orders(down)
    text = rewrite_network(case.network, down, order)
    return Mutated(info, {NETWORK: text.encode("latin-1")}, changes, down, order)


def _keep_orders(case: DhsvmCase, info: MutationInfo, down: dict[int, int | None],
                 changes: list[str], outlet_sentinel: str | None = None) -> Mutated:
    """Rewrite outlet fields only; routing orders stay as they are."""
    order = {s.id: s.order for s in case.network.segments}
    text = rewrite_network(case.network, down, order, outlet_sentinel=outlet_sentinel)
    return Mutated(info, {NETWORK: text.encode("latin-1")}, changes, down, order)


# ------------------------------------------------- topology (network links)
@_operator(MutationInfo(
    name="reverse-network",
    title="Reverse the flow direction of the main stem",
    targets=("DHSVM-NET-004", "DHSVM-NET-006"),
    description=(
        "Treat the network as an undirected tree and re-root it at the headwater segment "
        "farthest (by channel length) from the outlet: every link on the path between the two "
        "flips direction and that headwater becomes the outlet (outlet ID 0). Orders are "
        "recomputed. Slopes, lengths, classes and the stream map are unchanged."
    ),
))
def reverse_network(case: DhsvmCase, params: dict) -> Mutated:
    down, children, main = _tree(case)
    dist = _path_lengths(case, children, main)
    leaves = [n for n in dist if not children[n] and n != main]
    if not leaves:
        raise MutationError("the outlet has no upstream segments")
    new_root = max(leaves, key=lambda n: (dist[n], -n))
    adj: dict[int, list[int]] = defaultdict(list)
    for n in dist:
        if down[n] is not None:
            adj[n].append(down[n])
            adj[down[n]].append(n)
    parent: dict[int, int | None] = {new_root: None}
    todo = deque([new_root])
    while todo:
        x = todo.popleft()
        for y in adj[x]:
            if y not in parent:
                parent[y] = x
                todo.append(y)
    new_down = dict(down)
    new_down.update(parent)
    flipped = [n for n in dist if new_down[n] != down[n]]
    changes = [f"segment {n}: drains to {down[n] or 'outside'} -> {new_down[n] or 'outside'}"
               for n in flipped]
    info = MUTATIONS["reverse-network"][0]
    out = _finish(case, info, new_down, changes)
    out.changes.insert(0, f"re-rooted at headwater segment {new_root} "
                          f"({dist[new_root] / 1000:.1f} km of channel from outlet {main}); "
                          f"{len(flipped)} links changed")
    return out


def _leaf_gaps(case: DhsvmCase, children: dict[int, list[int]],
               main: int) -> list[tuple[float, int]]:
    cells = case.cells
    if main not in cells:
        raise MutationError(f"outlet segment {main} has no stream-map cells")
    oc = cells[main]
    out = []
    for n in _path_lengths(case, children, main):
        if children[n] or n == main or n not in cells or n in children[main]:
            continue
        a = cells[n]
        gap = float(np.sqrt(((a[:, None, :] - oc[None, :, :]) ** 2).sum(-1).min()))
        out.append((gap, n))
    return sorted(out, key=lambda t: (-t[0], t[1]))


@_operator(MutationInfo(
    name="jump",
    title="Connect headwater segments to a distant outlet",
    targets=("DHSVM-NET-005",),
    description=(
        "Rewire the `count` (default 1) headwater segments farthest from the outlet segment "
        "(by distance between stream-map cells) so that they drain directly into the outlet. "
        "The outlet is the lowest segment, so no link rises; the links jump across the basin."
    ),
))
def jump(case: DhsvmCase, params: dict) -> Mutated:
    count = int(params.get("count", 1))
    down, children, main = _tree(case)
    picks = [(g, n) for g, n in _leaf_gaps(case, children, main) if g > 1.5][:count]
    if len(picks) < count:
        raise MutationError("not enough headwater segments away from the outlet")
    new_down = dict(down)
    changes = []
    for gap, n in picks:
        new_down[n] = main
        changes.append(f"segment {n}: drains to {down[n]} -> {main} ({gap:.1f} cells away)")
    return _finish(case, MUTATIONS["jump"][0], new_down, changes)


@_operator(MutationInfo(
    name="force-wire",
    title="Wire many segments directly to the outlet",
    targets=("DHSVM-NET-006", "DHSVM-NET-005"),
    description=(
        "Rewire the `count` (default 8) headwater segments farthest from the outlet so that "
        "they drain directly into it, as a generator does when it attaches every segment it "
        "could not connect to one sink."
    ),
))
def force_wire(case: DhsvmCase, params: dict) -> Mutated:
    count = int(params.get("count", 8))
    down, children, main = _tree(case)
    picks = [n for _, n in _leaf_gaps(case, children, main)][:count]
    if len(picks) < count:
        raise MutationError(f"only {len(picks)} headwater segments available")
    new_down = dict(down)
    changes = [f"segment {n}: drains to {down[n]} -> {main}" for n in picks]
    for n in picks:
        new_down[n] = main
    return _finish(case, MUTATIONS["force-wire"][0], new_down, changes)


def _upstream_length(case: DhsvmCase, children: dict[int, list[int]], root: int) -> float:
    """Channel length of the tree that drains through ``root`` (itself included)."""
    return sum(case.network.by_id()[s].length for s in _path_lengths(case, children, root))


def _main_stem(case: DhsvmCase, children: dict[int, list[int]], main: int) -> list[int]:
    """The segments from the outlet up to a headwater: at each confluence the tributary with
    the most channel length."""
    stem = [main]
    while children[stem[-1]]:
        stem.append(max(children[stem[-1]],
                        key=lambda c: (_upstream_length(case, children, c), -c)))
    return stem


@_operator(MutationInfo(
    name="cut-main-stem",
    title="Cut the main stem above the outlet",
    targets=("DHSVM-NET-006",),
    description=(
        "Follow the main stem up from the outlet, at each confluence into the tributary with "
        "the most channel length, to the first segment whose cells are all more than "
        "`distance_cells` (default 5) away from the lowest cell of the outlet segment, and "
        "make that segment an outlet. The network then leaves the basin in two places. A "
        "generator does this when it routes on a DEM clipped to the basin and the river "
        "touches the basin's edge above its mouth. Orders are recomputed."
    ),
    dhsvm="runs to the end without an error; the outlet hydrograph loses the flow from above "
          "the cut, and the network's total outflow stays the same",
))
def cut_main_stem(case: DhsvmCase, params: dict) -> Mutated:
    away = float(params.get("distance_cells", 5))
    down, children, main = _tree(case)
    if main not in case.cells:
        raise MutationError(f"outlet segment {main} has no stream-map cells")
    oc = case.cells[main]
    mouth = oc[int(case.dem[oc[:, 0], oc[:, 1]].argmin())]
    for seg in _main_stem(case, children, main)[1:]:
        if seg in case.cells and np.sqrt(((case.cells[seg] - mouth) ** 2).sum(1)).min() > away:
            break
    else:
        raise MutationError(f"no main-stem segment lies more than {away:g} cells from the outlet")
    new_down = dict(down)
    new_down[seg] = None
    part = _upstream_length(case, children, seg) / _upstream_length(case, children, main)
    return _finish(case, MUTATIONS["cut-main-stem"][0], new_down,
                   [f"segment {seg}: drains to {down[seg]} -> outside ({part:.0%} of the channel "
                    "length lies above the cut)"])


@_operator(MutationInfo(
    name="negative-outlet",
    title="Write the basin outlet as -1",
    targets=("DHSVM-NET-013",),
    description=(
        "Write the outlet ID of every outlet segment as -1, the convention of some network "
        "generators. DHSVM reads it as 1."
    ),
    dhsvm="runs to the end; the network 'Totals' outflow is 0",
))
def negative_outlet(case: DhsvmCase, params: dict) -> Mutated:
    down, _, _ = _tree(case)
    outlets = [s for s, d in down.items() if d is None]
    changes = [f"segment {s}: outlet written as -1" for s in outlets]
    return _keep_orders(case, MUTATIONS["negative-outlet"][0], down, changes,
                        outlet_sentinel="-1")


@_operator(MutationInfo(
    name="dangling-outlet",
    title="Point a segment at an outlet segment that does not exist",
    targets=("DHSVM-NET-003",),
    description=(
        "Rewrite the outlet ID of one headwater segment (the first in the file, or "
        "`segment`) to an ID that no segment has."
    ),
    dhsvm="stops while reading the network: 'cannot find outlet', exit 5",
))
def dangling_outlet(case: DhsvmCase, params: dict) -> Mutated:
    down, children, main = _tree(case)
    ids = set(down)
    if "segment" in params:
        seg = int(params["segment"])
        if seg not in ids:
            raise MutationError(f"no segment {seg}")
    else:
        heads = [s.id for s in case.network.segments if not children[s.id] and s.id != main]
        if not heads:
            raise MutationError("the outlet has no upstream segments")
        seg = heads[0]
    missing = max(ids) + 1
    if missing > 65535:  # stay below the unsigned short limit (channel.h:16)
        missing = next(i for i in range(1, 65536) if i not in ids)
    new_down = dict(down)
    new_down[seg] = missing
    changes = [f"segment {seg}: drains to {down[seg] or 'outside'} -> {missing}, "
               "which names no segment"]
    return _keep_orders(case, MUTATIONS["dangling-outlet"][0], new_down, changes)


@_operator(MutationInfo(
    name="cycle",
    title="Make a segment drain into one of its own upstream segments",
    targets=("DHSVM-NET-003",),
    description=(
        "Take the segment with the largest upstream tree that is not an outlet and rewrite "
        "its outlet ID to its own largest tributary. The two then form a cycle, and "
        "everything upstream of them never reaches the outlet. Routing orders are kept."
    ),
    dhsvm="runs to the end without an error; the water that enters the cycle is lost",
))
def cycle(case: DhsvmCase, params: dict) -> Mutated:
    down, children, main = _tree(case)
    candidates = [s for s in down if down[s] is not None and children[s]]
    if not candidates:
        raise MutationError("no segment with both an upstream and a downstream segment")
    seg = max(candidates, key=lambda s: (_size(children, s), -s))
    tributary = max(children[seg], key=lambda c: (_size(children, c), -c))
    new_down = dict(down)
    new_down[seg] = tributary
    changes = [f"segment {seg}: drains to {down[seg]} -> {tributary}, its own tributary "
               f"({_size(children, seg)} of {len(down)} segments now drain into the cycle)"]
    return _keep_orders(case, MUTATIONS["cycle"][0], new_down, changes)


# ------------------------------------------------- stream network records
@_operator(MutationInfo(
    name="zero-slope",
    title="Set the slope of one segment to 0",
    targets=("DHSVM-NET-001",),
    description=(
        "Rewrite the slope of one segment (the first in the file, or `segment`) as 0.00000, "
        "as a generator does that takes the slope from a flat DEM without a lower bound."
    ),
    dhsvm="stops while reading the network: 'channel slope (0.000000) invalid', exit 5",
))
def zero_slope(case: DhsvmCase, params: dict) -> Mutated:
    net = case.network
    if not net.segments:
        raise MutationError("the network has no segments")
    seg = net.by_id().get(int(params["segment"])) if "segment" in params else net.segments[0]
    if seg is None:
        raise MutationError(f"no segment {params['segment']}")
    lines = list(net.lines)
    lines[seg.lineno - 1] = replace_token(lines[seg.lineno - 1], 2, "0.00000")
    return Mutated(MUTATIONS["zero-slope"][0], {NETWORK: _text(lines)},
                   [f"segment {seg.id}: slope {seg.slope:g} -> 0"])


@_operator(MutationInfo(
    name="missing-class",
    title="Give one segment a channel class that is not in the class file",
    targets=("DHSVM-NET-010",),
    description=(
        "Rewrite the class of one segment (the first in the file, or `segment`) to an ID "
        "the class file does not define."
    ),
    dhsvm="stops while reading the network: 'channel class N not found', exit 5",
))
def missing_class(case: DhsvmCase, params: dict) -> Mutated:
    net = case.network
    if not net.segments:
        raise MutationError("the network has no segments")
    seg = net.by_id().get(int(params["segment"])) if "segment" in params else net.segments[0]
    if seg is None:
        raise MutationError(f"no segment {params['segment']}")
    known = {c.id for c in case.classes.classes}
    new = max(known | {s.cls for s in net.segments}) + 1
    lines = list(net.lines)
    lines[seg.lineno - 1] = replace_token(lines[seg.lineno - 1], 4, str(new))
    return Mutated(MUTATIONS["missing-class"][0], {NETWORK: _text(lines)},
                   [f"segment {seg.id}: class {seg.cls} -> {new}, which the class file "
                    "does not define"])


# PNNL's unedited class template: widths by contributing area, depths by slope
# (DHSVM-PNNL@e6f333d CreateStreamNetwork_PythonV/channelclass.py:35-124).
_TEMPLATE_WIDTHS = (0.5, 1.0, 2.0, 3.0, 4.0, 4.5)
_TEMPLATE_DEPTHS = (0.03, 0.05, 0.1)


@_operator(MutationInfo(
    name="placeholder-classes",
    title="Replace class widths and depths by PNNL's template placeholders",
    targets=("DHSVM-NET-010",),
    description=(
        "Rewrite the width and bank height of every channel class with the values of PNNL's "
        "class template (widths 0.5-4.5 m, depths 0.03-0.10 m), which the template says "
        "must be edited by hand. Manning's n is kept."
    ),
    dhsvm="runs to the end without an error; the hydrograph changes (shallow depths slow "
          "the routing)",
))
def placeholder_classes(case: DhsvmCase, params: dict) -> Mutated:
    table = case.classes
    if not table.classes:
        raise MutationError("the class file defines no classes")
    lines = list(table.lines)
    changes = []
    for k, c in enumerate(table.classes):
        width = _TEMPLATE_WIDTHS[k % 6]
        depth = _TEMPLATE_DEPTHS[(k // 6) % 3]
        line = replace_token(lines[c.lineno - 1], 2, f"{depth:g}")
        lines[c.lineno - 1] = replace_token(line, 1, f"{width:.1f}")
        changes.append(f"class {c.id}: width {c.width:g} -> {width:g} m, bank height "
                       f"{c.bank_height:g} -> {depth:g} m")
    return Mutated(MUTATIONS["placeholder-classes"][0], {CLASSES: _text(lines)}, changes)


# ------------------------------------------------------------- stream map
@_operator(MutationInfo(
    name="map-swap-row-col",
    title="Swap the column and row fields of the stream map",
    targets=("DHSVM-NET-007",),
    description=(
        "Write every stream-map record as 'row column ...' instead of 'column row ...'. On "
        "a grid that is not square some records then fall outside the grid."
    ),
    dhsvm="stops while reading the stream map: 'bad coordinates', exit 5",
))
def map_swap_row_col(case: DhsvmCase, params: dict) -> Mutated:
    sm, g = case.stream_map, case.grid
    outside = int(((sm.row >= g.ncols) | (sm.col >= g.nrows)).sum())
    if not outside:
        raise MutationError("after the swap every record is still inside the grid, so "
                            "DHSVM would not reject the map")
    lines = list(sm.lines)
    for lineno, col, row in zip(sm.lineno, sm.col, sm.row, strict=True):
        line = replace_token(lines[lineno - 1], 1, str(col))
        lines[lineno - 1] = replace_token(line, 0, str(row))
    return Mutated(MUTATIONS["map-swap-row-col"][0], {STREAM_MAP: _text(lines)},
                   [f"{len(sm)} records: column and row swapped; {outside} now lie outside "
                    f"the {g.nrows} x {g.ncols} grid"])


@_operator(MutationInfo(
    name="zero-length-record",
    title="Set the channel length of one stream-map record to 0",
    targets=("DHSVM-NET-007",),
    description=(
        "Rewrite the length of the first stream-map record that is alone in an in-basin "
        "cell as 0.00000, as can happen when a segment only touches the corner of a cell."
    ),
    dhsvm="runs to the end with exit status 0; streamflow downstream of the cell is NaN",
))
def zero_length_record(case: DhsvmCase, params: dict) -> Mutated:
    sm, g = case.stream_map, case.grid
    in_grid = (sm.row >= 0) & (sm.row < g.nrows) & (sm.col >= 0) & (sm.col < g.ncols)
    per_cell = Counter(zip(sm.row[in_grid].tolist(), sm.col[in_grid].tolist(), strict=True))
    for k in np.flatnonzero(in_grid):
        r, c = int(sm.row[k]), int(sm.col[k])
        if per_cell[(r, c)] == 1 and case.mask[r, c] and sm.length[k] > 0:
            break
    else:
        raise MutationError("no in-basin cell holds exactly one stream-map record")
    lines = list(sm.lines)
    lineno = int(sm.lineno[k])
    lines[lineno - 1] = replace_token(lines[lineno - 1], 3, "0.00000")
    return Mutated(MUTATIONS["zero-length-record"][0], {STREAM_MAP: _text(lines)},
                   [f"line {lineno}: segment {int(sm.segment[k])} in cell row {r}, column {c}: "
                    f"length {sm.length[k]:g} -> 0"])


@_operator(MutationInfo(
    name="wide-channel",
    title="Make the main stem larger than the cells that hold it",
    targets=("DHSVM-NET-012",),
    description=(
        "Set the cut width of every stream-map record of the main stem so that its channel "
        "covers `share` (default 1.5) times the area of the cell, as a width formula for "
        "large rivers does on small cells. The width of the channel classes, which DHSVM "
        "never uses, is unchanged."
    ),
    dhsvm="runs to the end with exit status 0 and creates water: on Chiwawa the mass balance "
          "error reaches 32 mm in two days and the outlet flow grows by two thirds; a build "
          "with assertions stops at start-up",
))
def wide_channel(case: DhsvmCase, params: dict) -> Mutated:
    share = float(params.get("share", 1.5))
    if share <= 0:
        raise MutationError(f"share = {share:g} is not above 0")
    _, children, main = _tree(case)
    sm, g = case.stream_map, case.grid
    records = np.flatnonzero(
        np.isin(sm.segment, _main_stem(case, children, main)) & (sm.length > 0)
        & (sm.row >= 0) & (sm.row < g.nrows) & (sm.col >= 0) & (sm.col < g.ncols))
    if not len(records):
        raise MutationError("the main stem has no stream-map records inside the grid")
    cell = sm.row[records] * g.ncols + sm.col[records]
    length = np.bincount(cell, weights=sm.length[records], minlength=g.nrows * g.ncols)
    lines = list(sm.lines)
    for k, c in zip(records, cell, strict=True):
        lineno = int(sm.lineno[k])
        lines[lineno - 1] = replace_token(lines[lineno - 1], 5,
                                          f"{share * g.cellsize ** 2 / length[c]:.4f}")
    return Mutated(MUTATIONS["wide-channel"][0], {STREAM_MAP: _text(lines)},
                   [f"{len(records)} records in {len(np.unique(cell))} cells of the main stem: "
                    f"cut width set so that the channel covers {share:g} times the cell"])


@_operator(MutationInfo(
    name="deep-cut",
    title="Cut the main stem deeper than the soil",
    targets=("DHSVM-NET-008",),
    description=(
        "Set the cut height of every stream-map record of the main stem to `factor` (default "
        "2) times the soil depth of its cell, as cut heights made for another soil depth map "
        "or in another unit can be."
    ),
    dhsvm="runs to the end with exit status 0 as if 0.95 x soil depth were written there; it "
          "prints 'warning overriding cut depths with 0.95 soil depth' once per record",
))
def deep_cut(case: DhsvmCase, params: dict) -> Mutated:
    factor = float(params.get("factor", 2))
    _, children, main = _tree(case)
    sm, g = case.stream_map, case.grid
    records = np.flatnonzero(
        np.isin(sm.segment, _main_stem(case, children, main))
        & (sm.row >= 0) & (sm.row < g.nrows) & (sm.col >= 0) & (sm.col < g.ncols))
    if not len(records):
        raise MutationError("the main stem has no stream-map records inside the grid")
    lines = list(sm.lines)
    for k in records:
        lineno = int(sm.lineno[k])
        depth = float(case.soil_depth[sm.row[k], sm.col[k]])
        lines[lineno - 1] = replace_token(lines[lineno - 1], 4, f"{factor * depth:.9g}")
    return Mutated(MUTATIONS["deep-cut"][0], {STREAM_MAP: _text(lines)},
                   [f"{len(records)} records of the main stem: cut height set to {factor:g} x "
                    "the soil depth of the cell"])


# ------------------------------------------------------------ binary maps
@_operator(MutationInfo(
    name="truncate-map",
    title="Cut a binary map file short",
    targets=("DHSVM-MAP-001",),
    description=(
        "Keep only the first half of one binary map (the DEM, or the map whose label is "
        "given as `map`, e.g. 'soil depth'), as after an interrupted copy."
    ),
    dhsvm="stops when it reads the map: 'Error while reading file', exit 2",
))
def truncate_map(case: DhsvmCase, params: dict) -> Mutated:
    label = str(params.get("map", "DEM"))
    # only maps that an INPUT entry names directly (not the monthly shading files)
    specs = {s.label: s for s in expected_maps(case) if s.path == case.path(*s.entry)}
    if label not in specs:
        raise MutationError(f"no map {label!r}; choose from {', '.join(specs)}")
    spec = specs[label]
    data = spec.path.read_bytes()
    return Mutated(MUTATIONS["truncate-map"][0], {spec.entry: data[: len(data) // 2]},
                   [f"{label} ({spec.path.name}): {len(data)} -> {len(data) // 2} bytes"])


@_operator(MutationInfo(
    name="float64-dem",
    title="Write the DEM as 8-byte floats",
    targets=("DHSVM-MAP-001",),
    description=(
        "Write the DEM with 8-byte instead of 4-byte floats (numpy's default number type), "
        "which doubles the file. DHSVM reads the first half as 4-byte floats."
    ),
    dhsvm="reports no read error and computes with meaningless elevations; on Chiwawa it "
          "stops at the first time step with error 47 (table index out of bounds)",
))
def float64_dem(case: DhsvmCase, params: dict) -> Mutated:
    path = case.path(*DEM)
    dem = np.fromfile(path, dtype="<f4")
    data = dem.astype("<f8").tobytes()
    return Mutated(MUTATIONS["float64-dem"][0], {DEM: data},
                   [f"DEM ({path.name}): 4-byte -> 8-byte floats, {dem.nbytes} -> "
                    f"{len(data)} bytes"])


@_operator(MutationInfo(
    name="nodata-in-dem",
    title="Leave a basin cell of the DEM without an elevation",
    targets=("DHSVM-MET-003",),
    description=(
        "Write -9999 (or `value`, e.g. nan), a mark for missing data, into the basin cell in the "
        "middle of those without a channel, as where a DEM does not cover the whole basin."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings. On Chiwawa the air over that "
          "cell is 72 degC warmer, and the outlet of the first five days does not show it. With "
          "nan it stops at the first time step, 'Table index out of bounds', exit 47",
))
def nodata_in_dem(case: DhsvmCase, params: dict) -> Mutated:
    value = float(params.get("value", -9999))
    dem = case.dem.astype("<f4").copy()
    hillside = case.mask.copy()
    sm = case.stream_map
    on_grid = (sm.row >= 0) & (sm.row < dem.shape[0]) & (sm.col >= 0) & (sm.col < dem.shape[1])
    hillside[sm.row[on_grid], sm.col[on_grid]] = False
    places = np.argwhere(hillside if hillside.any() else case.mask)
    if not len(places):
        raise MutationError("the mask has no basin cell")
    row, col = (int(v) for v in places[len(places) // 2])
    before, dem[row, col] = float(dem[row, col]), value
    return Mutated(MUTATIONS["nodata-in-dem"][0], {DEM: dem.tobytes()},
                   [f"DEM: row {row}, column {col} from {before:.6g} to {value:g} m"])


@_operator(MutationInfo(
    name="pit-in-dem",
    title="Dig a hole into the DEM",
    targets=("DHSVM-NET-014",),
    description=(
        "Lower one basin cell by 10 m (or `depth`), like a pit that was never filled. By default "
        "it is, of the cells that have no channel and no neighbour with one, the one that the "
        "water of the most cells passes; `row` and `column` name another."
    ),
    dhsvm="runs with exit status 0, the same warnings and a small mass balance error, while the "
          "water that comes to the hole stays in it. Where the first floods of the Chiwawa run "
          "pass, a hole takes 36% from the outlet flow of five days",
))
def pit_in_dem(case: DhsvmCase, params: dict) -> Mutated:
    g, path = case.grid, case.path(*DEM)
    depth = float(params.get("depth", 10))
    if not depth > 0:
        raise MutationError(f"depth = {depth:g} is not above 0")
    channel = np.zeros((g.nrows, g.ncols), dtype=bool)
    sm = case.stream_map
    on_grid = (sm.row >= 0) & (sm.row < g.nrows) & (sm.col >= 0) & (sm.col < g.ncols)
    channel[sm.row[on_grid], sm.col[on_grid]] = True
    if "row" in params or "column" in params:
        row, col = int(params.get("row", -1)), int(params.get("column", -1))
        if not (0 <= row < g.nrows and 0 <= col < g.ncols and case.mask[row, col]):
            raise MutationError(f"row {row}, column {col} is no cell of the basin")
    else:
        row, col = _hillslope_cell(case, channel)
    dem = np.fromfile(path, dtype="<f4").reshape(g.nrows, g.ncols)
    before = float(dem[row, col])
    dem[row, col] -= np.float32(depth)
    return Mutated(MUTATIONS["pit-in-dem"][0], {DEM: dem.tobytes()},
                   [f"DEM ({path.name}): row {row}, column {col} lowered from {before:.6g} to "
                    f"{float(dem[row, col]):.6g} m"])


def _hillslope_cell(case: DhsvmCase, channel: np.ndarray) -> tuple[int, int]:
    """Of the basin cells that have no channel, and no neighbour with one, the cell that the
    water of the most cells passes on DHSVM's own flow directions."""
    ways = flow_directions(case.dem, case.mask_values, case.outside_basin_value,
                           case.grid.cellsize, case.routing_neighbours)
    here = channel[case.mask]
    stops = here.copy()
    for end in dead_ends(ways, here):
        stops[end.sources] = True
    away = ~stops
    around = ways.cells[:, None, :] + EIGHT
    on_grid = ((around >= 0) & (around < channel.shape)).all(axis=2)
    rows, cols = (np.where(on_grid, around[..., k], 0) for k in (0, 1))
    away &= ~(on_grid & channel[rows, cols]).any(axis=1)
    if not away.any():
        raise MutationError("every basin cell has a channel or a neighbour with one")
    count = len(ways.cells)
    onto = np.where(ways.target < 0, count, ways.target)
    passed = np.ones(count)
    moving = np.where(stops, 0.0, 1.0)
    for _ in range(MOST_STEPS):
        if moving.sum() <= 1e-6 * count:
            break
        moving = np.bincount(onto.ravel(), weights=(ways.share * moving[:, None]).ravel(),
                             minlength=count + 1)[:count]
        passed += moving
        moving[stops] = 0.0
    row, col = ways.cells[int(np.where(away, passed, 0).argmax())]
    return int(row), int(col)


@_operator(MutationInfo(
    name="shallow-soil",
    title="Make the soil as shallow as the root zones in a few cells",
    targets=("DHSVM-MAP-003",),
    description=(
        "Set the soil depth of a few basin cells (9, or `cells`) to exactly the total root "
        "depth of their vegetation class, as a soil depth map made without looking at the "
        "vegetation table can."
    ),
    dhsvm="stops before it reads the network: it prints the first such cell ('Soil depth "
          "is ..., Root depth is ...') and exits with status 255",
))
def shallow_soil(case: DhsvmCase, params: dict) -> Mutated:
    n = int(params.get("cells", 9))
    g = case.grid
    path = case.path(*SOIL_DEPTH)
    depth = np.fromfile(path, dtype="<f4")
    if depth.size != g.nrows * g.ncols:
        raise MutationError(f"{path} does not hold {g.nrows} x {g.ncols} 4-byte floats")
    depth = depth.reshape(g.nrows, g.ncols)
    types, veg = case.veg_types, case.veg_type
    cells = np.argwhere(case.mask & (veg >= 1) & (veg <= len(types)))
    if n < 1 or len(cells) < n:
        raise MutationError(f"the basin has {len(cells)} cells with a vegetation class of "
                            f"the table; cannot change {n}")
    first = (len(cells) - n) // 2
    totals = np.array([0.0] + [t.total_root_depth for t in types], dtype="<f4")
    for row, col in cells[first:first + n]:
        depth[row, col] = totals[veg[row, col]]
    row, col = (int(v) for v in cells[first])
    return Mutated(MUTATIONS["shallow-soil"][0], {SOIL_DEPTH: depth.tobytes()},
                   [f"soil depth ({path.name}): {n} basin cells from row {row}, column {col} "
                    "set to the total root depth of their vegetation class "
                    f"({float(totals[veg[row, col]]):.6g} m there)"])


def _basin_cells(case: DhsvmCase, n: int) -> np.ndarray:
    """(row, column) of ``n`` cells in the middle of the basin."""
    cells = np.argwhere(case.mask)
    if n < 1 or len(cells) < n:
        raise MutationError(f"the basin has {len(cells)} cells; cannot change {n}")
    first = (len(cells) - n) // 2
    return cells[first:first + n]


@_operator(MutationInfo(
    name="nan-soil-depth",
    title="Leave a few basin cells without a soil depth",
    targets=("DHSVM-SOIL-003",),
    description=(
        "Set the soil depth of a few basin cells (9, or `cells`) to NaN, as in a map from a "
        "source that has no value there."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings; the mass balance error is "
          "NaN; a build with assertions stops at the first time step",
))
def nan_soil_depth(case: DhsvmCase, params: dict) -> Mutated:
    cells = _basin_cells(case, int(params.get("cells", 9)))
    depth = case.soil_depth.astype("<f4")
    depth[cells[:, 0], cells[:, 1]] = np.nan
    row, col = (int(v) for v in cells[0])
    return Mutated(MUTATIONS["nan-soil-depth"][0], {SOIL_DEPTH: depth.tobytes()},
                   [f"soil depth ({case.path(*SOIL_DEPTH).name}): {len(cells)} basin cells from "
                    f"row {row}, column {col} set to NaN"])


@_operator(MutationInfo(
    name="soil-depth-cm",
    title="Write the soil depth in centimetres",
    targets=("DHSVM-SOIL-003",),
    description=(
        "Multiply the soil depth map by 100. Soil surveys give depths in centimetres; DHSVM "
        "wants metres."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, with a soil that is 100 "
          "times as deep; in the first year on Chiwawa the outlet has 92% less flow",
))
def soil_depth_cm(case: DhsvmCase, params: dict) -> Mutated:
    depth = case.soil_depth.astype("<f4") * np.float32(100)
    return Mutated(MUTATIONS["soil-depth-cm"][0], {SOIL_DEPTH: depth.tobytes()},
                   [f"soil depth ({case.path(*SOIL_DEPTH).name}): every value times 100"])


# ------------------------------------------------------------- soil table
_PER_LAYER = ("Porosity", "Pore Size Distribution", "Bubbling Pressure", "Field Capacity",
              "Wilting Point", "Bulk Density", "Vertical Conductivity", "Thermal Conductivity",
              "Thermal Capacity")  # InitTables.c:199-227


def _soil_numbers(case: DhsvmCase, key: str, cls: int) -> list[float]:
    """The numbers of one [SOILS] entry with a number per layer."""
    text = case.config.get("SOILS", f"{key} {cls}", "") or ""
    numbers = c_floats(text, case.soil_layers[cls - 1])
    if not numbers:
        raise MutationError(f"[SOILS] {key} {cls} = {text!r} does not hold one number per layer")
    return numbers


def _soil_values(name: str, values: dict[str, list[float]], changes: list[str],
                 case: DhsvmCase) -> Mutated:
    """A mutant with new numbers for some [SOILS] entries."""
    return Mutated(MUTATIONS[name][0], {}, changes,
                   values={("SOILS", key): " ".join(f"{v:.9g}" for v in numbers)
                           for key, numbers in values.items()})


@_operator(MutationInfo(
    name="field-capacity-above-porosity",
    title="Give one soil layer a field capacity above its porosity",
    targets=("DHSVM-SOIL-001",),
    description=(
        "Set the field capacity of the lowest layer of soil class 1 to its porosity plus "
        "0.01, as can happen when the two come from different sources."
    ),
    dhsvm="stops when it reads the table: 'Soil Porosity, Field Capacity, Wilting Point "
          "mismatch', exit 11",
))
def field_capacity_above_porosity(case: DhsvmCase, params: dict) -> Mutated:
    porosity = _soil_numbers(case, "Porosity", 1)
    capacity = _soil_numbers(case, "Field Capacity", 1)
    old, capacity[-1] = capacity[-1], porosity[-1] + 0.01
    return _soil_values("field-capacity-above-porosity", {"Field Capacity 1": capacity},
                        [f"soil class 1, layer {len(capacity)}: field capacity {old:g} -> "
                         f"{capacity[-1]:g}, above the porosity of {porosity[-1]:g}"], case)


@_operator(MutationInfo(
    name="porosity-at-field-capacity",
    title="Give every soil class a field capacity equal to its porosity",
    targets=("DHSVM-SOIL-001",),
    description="Set the field capacity of every layer of every soil class to its porosity.",
    dhsvm="runs to the end with exit status 0 and the same warnings, but the water table depth "
          "is NaN and lateral flow stops: over a year on Chiwawa the outlet loses 18% of its "
          "flow, and 99% from November to March; a build with assertions stops",
))
def porosity_at_field_capacity(case: DhsvmCase, params: dict) -> Mutated:
    classes = range(1, case.n_soil_types + 1)
    return _soil_values(
        "porosity-at-field-capacity",
        {f"Field Capacity {i}": _soil_numbers(case, "Porosity", i) for i in classes},
        [f"soil class {i}: field capacity set to the porosity of each layer" for i in classes],
        case)


@_operator(MutationInfo(
    name="soil-table-units",
    title="Write the soil table in the units of the texture tables",
    targets=("DHSVM-SOIL-001",),
    description=(
        "Write the bubbling pressure of every soil class in centimetres and its vertical "
        "conductivity in cm/h, the units of Rawls et al. (1982). DHSVM wants m and m/s."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings; water percolates as if the "
          "soil were gravel, and over a year on Chiwawa the outlet has 8% more flow from "
          "November to March",
))
def soil_table_units(case: DhsvmCase, params: dict) -> Mutated:
    values, changes = {}, []
    for i in range(1, case.n_soil_types + 1):
        for key, factor, unit in (("Bubbling Pressure", 100, "cm"),
                                  ("Vertical Conductivity", 360000, "cm/h")):
            values[f"{key} {i}"] = [v * factor for v in _soil_numbers(case, key, i)]
            changes.append(f"soil class {i}: {key.lower()} in {unit}")
    return _soil_values("soil-table-units", values, changes, case)


def _nodata_outside(case: DhsvmCase, name: str, kind: str, entry: tuple[str, str],
                    classes: np.ndarray) -> Mutated:
    """Class 0 in every cell outside the basin."""
    outside = ~case.mask
    if not outside.any():
        raise MutationError("the basin covers the whole grid")
    if not classes[outside].any():
        raise MutationError(f"the {kind} map already holds 0 outside the basin")
    new = classes.copy()
    new[outside] = 0
    return Mutated(MUTATIONS[name][0], {entry: new.tobytes()},
                   [f"{kind} type ({case.path(*entry).name}): the {int(outside.sum())} cells "
                    "outside the basin set to 0"])


def _unknown_class(case: DhsvmCase, params: dict, name: str, kind: str,
                   entry: tuple[str, str], classes: np.ndarray, n_types: int) -> Mutated:
    """A class number that the table does not define, in a few cells in the middle of the
    basin."""
    n = int(params.get("cells", 9))
    value = int(params.get("value", n_types + 1))
    if not 0 <= value <= 255 or 1 <= value <= n_types:
        raise MutationError(f"{value} is not a value of the map outside 1 to {n_types}")
    cells = _basin_cells(case, n)
    new = classes.copy()
    new[cells[:, 0], cells[:, 1]] = value
    row, col = (int(v) for v in cells[0])
    return Mutated(MUTATIONS[name][0], {entry: new.tobytes()},
                   [f"{kind} type ({case.path(*entry).name}): {n} basin cells from row {row}, "
                    f"column {col} set to class {value}; the table has {n_types}"])


@_operator(MutationInfo(
    name="nodata-veg",
    title="Write vegetation class 0 outside the basin",
    targets=("DHSVM-MAP-002",),
    description=(
        "Set the vegetation class of every cell outside the basin mask to 0, as in a map "
        "that was clipped to the basin and holds 0 where it has no data."
    ),
    dhsvm="stops at start-up without naming the map: 'Cannot allocate enough memory in "
          "function: InitVegMap', exit 1; if nothing limits its memory, it can use up the "
          "machine's first",
))
def nodata_veg(case: DhsvmCase, params: dict) -> Mutated:
    return _nodata_outside(case, "nodata-veg", "vegetation", VEG_TYPE, case.veg_type)


@_operator(MutationInfo(
    name="nodata-soil",
    title="Write soil class 0 outside the basin",
    targets=("DHSVM-MAP-002",),
    description=(
        "Set the soil class of every cell outside the basin mask to 0, as in a map that was "
        "clipped to the basin and holds 0 where it has no data."
    ),
    dhsvm="runs to the end with the same output; it reads the conductivity of these cells "
          "from memory outside the soil table, but uses it nowhere",
))
def nodata_soil(case: DhsvmCase, params: dict) -> Mutated:
    return _nodata_outside(case, "nodata-soil", "soil", SOIL_TYPE, case.soil_type)


@_operator(MutationInfo(
    name="unknown-veg-class",
    title="Give a few basin cells a vegetation class that is not in the table",
    targets=("DHSVM-MAP-002",),
    description=(
        "Set the vegetation class of a few basin cells (9, or `cells`) to one more than the "
        "number of vegetation types, or to `value`, as when a land cover class of the map "
        "has no entry in the table."
    ),
    dhsvm="stops before it reads the network: 'veg value N out of range', exit 255",
))
def unknown_veg_class(case: DhsvmCase, params: dict) -> Mutated:
    return _unknown_class(case, params, "unknown-veg-class", "vegetation", VEG_TYPE,
                          case.veg_type, case.n_veg_types)


@_operator(MutationInfo(
    name="unknown-soil-class",
    title="Give a few basin cells a soil class that is not in the table",
    targets=("DHSVM-MAP-002",),
    description=(
        "Set the soil class of a few basin cells (9, or `cells`) to one more than the number "
        "of soil types, or to `value`."
    ),
    dhsvm="stops when it reads the map: 'Unknown soil type in file', exit 32",
))
def unknown_soil_class(case: DhsvmCase, params: dict) -> Mutated:
    return _unknown_class(case, params, "unknown-soil-class", "soil", SOIL_TYPE,
                          case.soil_type, case.n_soil_types)


_STATE_KINDS = {"canopy interception state": "Interception", "snow state": "Snow",
                "soil state": "Soil"}


def _state_mutant(case: DhsvmCase, name: str, label: str, data: bytes,
                  change: str) -> Mutated:
    """A mutant whose state directory holds ``data`` as the ``label`` state and links to
    the other state files DHSVM reads at start-up."""
    stamp = state_stamp(case)
    tree: dict[str, bytes] = {}
    links: dict[str, Path] = {}
    for spec in state_files(case):
        new_name = f"state/{_STATE_KINDS[spec.label]}.State.{stamp}.bin"
        if spec.label == label:
            tree[new_name] = data
        elif spec.path.is_file():
            links[new_name] = spec.path
    for kind in ("Channel", "Hydrograph"):  # tables DHSVM reads from the same place
        table = case.start_path(f"{case.state_prefix}{kind}.State.{stamp}")
        if table.is_file():
            links[f"state/{kind}.State.{stamp}"] = table
    return Mutated(MUTATIONS[name][0], {}, [change], values={STATE_DIRECTORY: "{out}/state/"},
                   tree=tree, links=links)


def _state_spec(case: DhsvmCase, label: str) -> MapSpec:
    specs = {s.label: s for s in state_files(case)}
    if label not in specs:
        raise MutationError(f"no state {label!r}; choose from {', '.join(specs)}")
    if not specs[label].path.is_file():
        raise MutationError(f"the setup has no {specs[label].path}")
    return specs[label]


@_operator(MutationInfo(
    name="truncate-state",
    title="Cut a state file short",
    targets=("DHSVM-STA-001",),
    description=(
        "Keep only the first half of one gridded state file (the soil state, or the one "
        "whose label is given as `state`, e.g. 'snow state'), as after an interrupted copy."
    ),
    dhsvm="stops when it restores the model state: 'Error while reading file', exit 2",
))
def truncate_state(case: DhsvmCase, params: dict) -> Mutated:
    label = str(params.get("state", "soil state"))
    spec = _state_spec(case, label)
    data = spec.path.read_bytes()
    return _state_mutant(case, "truncate-state", label, data[: len(data) // 2],
                         f"{label} ({spec.path.name}): {len(data)} -> {len(data) // 2} bytes")


@_operator(MutationInfo(
    name="state-extra-layer",
    title="Write the soil state for one more soil layer",
    targets=("DHSVM-STA-001",),
    description=(
        "Write the soil state as a setup with one more soil layer would: one more moisture "
        "data set and one more temperature data set (copies of the last layer's), which "
        "makes the file two data sets longer."
    ),
    dhsvm="reports no error and runs to the end, but takes every variable after the "
          "moisture layers from the wrong data set; on Chiwawa soil temperatures become "
          "surface water and the first flows are more than 100 times larger",
))
def state_extra_layer(case: DhsvmCase, params: dict) -> Mutated:
    return _state_mutant(case, "state-extra-layer", "soil state", *_soil_state(case, +1))


def _soil_state(case: DhsvmCase, step: int) -> tuple[bytes, str]:
    """The soil state as a setup with one more (``step`` = 1) or one less (-1) soil layer
    would have it, and what changed. The layer above the lowest moisture data set, which
    belongs to the soil below the root zones, comes or goes."""
    spec = _state_spec(case, "soil state")
    g = case.grid
    n_soil = (spec.layers - 4) // 2
    data = np.fromfile(spec.path, dtype="<f4")
    if data.size != spec.layers * g.nrows * g.ncols:
        raise MutationError(f"{spec.path} does not hold {spec.layers} data sets of "
                            f"{g.nrows} x {g.ncols} 4-byte floats")
    sets = data.reshape(spec.layers, g.nrows, g.ncols)
    moist, surface = sets[: n_soil + 1], sets[n_soil + 1: n_soil + 2]
    temps, rest = sets[n_soil + 2: 2 * n_soil + 2], sets[2 * n_soil + 2:]
    if step > 0:
        parts = [moist, moist[-1:], surface, temps, temps[-1:], rest]
    else:
        parts = [moist[:-2], moist[-1:], surface, temps[:-1], rest]
    new = np.concatenate(parts)
    return new.tobytes(), (f"soil state ({spec.path.name}): {spec.layers} -> {len(new)} data "
                           f"sets, as for {n_soil + step} soil layers")


def _soil_layer_mutant(case: DhsvmCase, name: str, step: int) -> Mutated:
    """Every soil class with one layer more or less, and a soil state that fits."""
    if min(case.soil_layers, default=0) + step < 1:
        raise MutationError("a soil class has too few layers to take one away")
    values, changes = {}, []
    for i, n in enumerate(case.soil_layers, start=1):
        values["SOILS", f"Number of Soil Layers {i}"] = str(n + step)
        for key in _PER_LAYER:
            numbers = _soil_numbers(case, key, i)
            numbers = [*numbers, numbers[-1]] if step > 0 else numbers[:-1]
            values["SOILS", f"{key} {i}"] = " ".join(f"{v:.9g}" for v in numbers)
        changes.append(f"soil class {i}: {n} -> {n + step} layers; the root zones stay")
    data, change = _soil_state(case, step)
    mutant = _state_mutant(case, name, "soil state", data, change)
    mutant.changes[:0] = changes
    mutant.values.update(values)
    return mutant


@_operator(MutationInfo(
    name="extra-soil-layer",
    title="Give every soil class one layer more than there are root zones",
    targets=("DHSVM-SOIL-002",),
    description=(
        "Add a layer to every soil class (a copy of the lowest) and to the soil state, and "
        "leave the root zones of the vegetation classes as they are."
    ),
    dhsvm="runs to the end with exit status 0; on Chiwawa the mass balance error is NaN; a "
          "build with assertions stops at the first time step",
))
def extra_soil_layer(case: DhsvmCase, params: dict) -> Mutated:
    return _soil_layer_mutant(case, "extra-soil-layer", +1)


@_operator(MutationInfo(
    name="missing-soil-layer",
    title="Give every soil class one layer less than there are root zones",
    targets=("DHSVM-SOIL-002",),
    description=(
        "Take the lowest layer from every soil class and from the soil state, and leave the "
        "root zones of the vegetation classes as they are."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, with another water "
          "balance: over a year on Chiwawa the outlet loses 13% of its flow, and 97% from "
          "November to March",
))
def missing_soil_layer(case: DhsvmCase, params: dict) -> Mutated:
    return _soil_layer_mutant(case, "missing-soil-layer", -1)


@_operator(MutationInfo(
    name="missing-output-dir",
    title="Name an output directory that does not exist",
    targets=("DHSVM-RUN-002",),
    description="Set Output Directory to no-such-directory/, which is not created.",
    dhsvm="stops when it opens its first output file, after reading the maps and the "
          "network: 'Cannot open file: no-such-directory/Aggregated.Values', exit 3",
))
def missing_output_dir(case: DhsvmCase, params: dict) -> Mutated:
    new = "no-such-directory/"
    if case.start_path(new).exists():
        raise MutationError(f"{case.start_path(new)} exists")
    return Mutated(MUTATIONS["missing-output-dir"][0], {},
                   [f"Output Directory: {case.output_prefix!r} -> {new!r}"],
                   values={OUTPUT_DIRECTORY: new})


@_operator(MutationInfo(
    name="output-no-slash",
    title="Drop the '/' at the end of the output directory",
    targets=("DHSVM-RUN-002",),
    description="Remove the '/' that ends Output Directory.",
    dhsvm="runs to the end, but writes its output next to the directory, under names that "
          "start with the directory's name (outputAggregated.Values for output)",
))
def output_no_slash(case: DhsvmCase, params: dict) -> Mutated:
    old = case.output_prefix
    new = old.rstrip("/")
    if new == old or not new:
        raise MutationError(f"Output Directory = {old!r} has no '/' at its end to remove")
    return Mutated(MUTATIONS["output-no-slash"][0], {},
                   [f"Output Directory: {old!r} -> {new!r}"], values={OUTPUT_DIRECTORY: new})


# ------------------------------------------------------------------ writing
def _filled(value: str) -> str:
    """Create the directory of a ``{fill:N}``, and return its path."""
    m = re.search(r"\{fill:(\d+)\}", value)
    if not m:
        return value
    room = int(m.group(1)) - len(value) + len(m.group(0))
    if room < 1:
        raise MutationError(f"the mutant's directory has more than {m.group(1)} characters; "
                            "choose a shorter one, or a longer path")
    value = value.replace(m.group(0), "o" * room)
    Path(value).mkdir(parents=True, exist_ok=True)
    return value


def mutate_case(case: DhsvmCase, name: str, out_dir: str | Path,
                params: dict | None = None) -> tuple[Path, Mutated]:
    """Write the mutant's files and ``out_dir/INPUT.<name>``.

    Each replaced file keeps its name and goes to ``out_dir``, as do the files of the
    mutant's own. The new INPUT differs from the original only in the entries that name
    replaced files, which point to the new files by absolute path, and in the entries the
    mutant changes, so the mutated setup runs from the same working directory as the
    original.
    """
    if name not in MUTATIONS:
        raise MutationError(f"unknown mutation {name!r}; choose from {', '.join(MUTATIONS)}")
    _, fn = MUTATIONS[name]
    mutated = fn(case, params or {})
    out_dir = Path(out_dir)
    input_path = out_dir / f"INPUT.{name}"
    old = [case.path(section, key) for section, key in mutated.files]
    spare((case.input_path, *old, *mutated.links.values()),
          (input_path, *(out_dir / path.name for path in old),
           *(out_dir / rel for rel in (*mutated.tree, *mutated.links))))
    out_dir.mkdir(parents=True, exist_ok=True)
    config = case.config
    for (section, key), content in mutated.files.items():
        new_path = (out_dir / case.path(section, key).name).resolve()
        new_path.write_bytes(content)
        config = config.with_value(section, key, str(new_path))
    root = out_dir.resolve()
    for rel, content in mutated.tree.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(content)
    for rel, source in mutated.links.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        try:
            target.symlink_to(source.resolve())
        except OSError:  # no symbolic links here: copy instead
            shutil.copyfile(source, target)
    for (section, key), value in mutated.values.items():
        value = _filled(value.replace("{out}", str(root)))
        if (section, key) == STATE_DIRECTORY and len(value) > STATE_PREFIX_MAX:
            raise MutationError(
                f"the mutant's state directory {value} has {len(value)} characters, but "
                f"DHSVM has room for {STATE_PREFIX_MAX} in front of a state file name "
                "(InitModelState.c:57); choose a shorter output directory")
        config = config.with_value(section, key, value)
    for change in mutated.edits:
        config = change(config)
    config.write(input_path)
    return input_path, mutated
