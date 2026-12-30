"""Mutation operators inject one known error and leave everything else alone."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from conftest import NCOLS, NROWS, PREPARE, STAMP

from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig
from wader.models.dhsvm.io import read_stream_classes, read_stream_map, read_stream_network
from wader.models.dhsvm.maps import state_files
from wader.models.dhsvm.mutate import MUTATIONS, MutationError, mutate_case, routing_orders

# operators that only rewire links: DHSVM must still read and route the result
TOPOLOGY = ("reverse-network", "jump", "force-wire", "cut-main-stem", "negative-outlet")
SYNTHETIC_PARAMS = {"force-wire": {"count": 2}}
# operators that take, move or add entries of the INPUT, with those that are new in it
EDITED = {
    "misspelt-entry": ["Fresh Snow Albeto"],
    "entry-in-wrong-section": ["Fresh Snow Albedo"],
    "state-off-the-steps": ["Number of Model States", "State Date 1"],
    "map-that-stays-empty": ["Map Date 1 1", "Map Layer 1", "Map Variable 1",
                             "Number of Map Variables", "Number of Maps 1"],
}


def test_routing_orders():
    assert routing_orders({1: 3, 2: 3, 3: None}) == {1: 1, 2: 1, 3: 2}
    assert routing_orders({1: 2, 2: 3, 3: None, 4: 3}) == {1: 1, 2: 2, 3: 3, 4: 1}
    with pytest.raises(MutationError, match="cycle"):
        routing_orders({1: 2, 2: 1})


def assert_routable(down: dict, order: dict) -> None:
    """What DHSVM needs to route every segment (channel.c:538-549)."""
    assert sum(d is None for d in down.values()) >= 1
    assert all(order[s] < order[d] for s, d in down.items() if d is not None)
    assert sorted(set(order.values())) == list(range(1, max(order.values()) + 1))


@pytest.mark.parametrize("name", TOPOLOGY)
def test_topology_mutations_stay_readable_and_routable(synthetic, tmp_path, name):
    path, work = synthetic
    case = DhsvmCase(path, work)
    _, m = mutate_case(case, name, tmp_path / "mut", SYNTHETIC_PARAMS.get(name))
    net = read_stream_network(tmp_path / "mut" / "stream.network.dat")
    assert not [n for n in net.notes if n.kind == "error"]
    assert [s.id for s in net.segments] == [s.id for s in case.network.segments]
    for old, new in zip(case.network.segments, net.segments, strict=True):
        assert (old.slope, old.length, old.cls, old.save) == (new.slope, new.length, new.cls,
                                                              new.save)
    assert_routable(net.intended_downstream(), {s.id: s.order for s in net.segments})
    assert m.downstream == net.intended_downstream()


def test_a_mutant_never_takes_the_place_of_a_file_of_the_setup(synthetic):
    """The folder of the stream files as output directory: the reversed network would replace the
    one that it is made of."""
    path, work = synthetic
    before = {p: p.read_bytes() for p in (work / "input").iterdir()}
    case = DhsvmCase(path, work)
    with pytest.raises(MutationError, match="stream.network.dat is a file of the setup itself"):
        mutate_case(case, "reverse-network", work / "input")
    assert {p: p.read_bytes() for p in (work / "input").iterdir()} == before
    # so would the INPUT of a mutant of a mutant
    mutant, _ = mutate_case(case, "cycle", work / "mutants")
    with pytest.raises(MutationError, match="INPUT.cycle is a file of the setup itself"):
        mutate_case(DhsvmCase(mutant, work), "cycle", work / "mutants")


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_a_mutant_differs_only_in_what_it_names(synthetic, short_tmp, name):
    path, work = synthetic
    PREPARE.get(name, lambda work: None)(work)
    case = DhsvmCase(path, work)
    new_input, m = mutate_case(case, name, short_tmp / "mut", SYNTHETIC_PARAMS.get(name))
    assert (m.files or m.values or m.edits) and m.changes and m.info.dhsvm
    assert bool(m.edits) == (name in EDITED)
    mutant = DhsvmCase(new_input, work)
    for section, key in m.files:
        assert mutant.path(section, key).read_bytes() != case.path(section, key).read_bytes()
    for section, key in m.values:
        assert mutant.config.get(section, key) != case.config.get(section, key)
    # the new INPUT differs from the original only in the entries the mutant names
    old_lines = case.config.text.splitlines()
    new_lines = DhsvmConfig.read(new_input).text.splitlines()
    if name in EDITED:
        gone, new = Counter(old_lines) - Counter(new_lines), Counter(new_lines) - Counter(old_lines)
        assert sorted(line.split("=")[0].strip() for line in new) == EDITED[name]
        assert len(gone) <= 1
        return
    changed = [b for a, b in zip(old_lines, new_lines, strict=True) if a != b]
    assert sorted(line.split("=")[0].strip() for line in changed) == sorted(
        key for _, key in [*m.files, *m.values])


def test_force_wire_needs_enough_headwaters(synthetic, tmp_path):
    path, work = synthetic
    with pytest.raises(MutationError):
        mutate_case(DhsvmCase(path, work), "force-wire", tmp_path / "mut")


def test_cut_main_stem(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    _, m = mutate_case(case, "cut-main-stem", tmp_path / "mut")
    # segment 3 holds more channel than 4 and 6 and ends seven cells above the mouth
    assert m.downstream == {1: 3, 2: 3, 3: None, 4: 5, 5: None, 6: 5}
    assert m.order == {1: 1, 2: 1, 3: 2, 4: 1, 5: 2, 6: 1}
    assert "49% of the channel length" in m.changes[0]
    net = read_stream_network(tmp_path / "mut" / "stream.network.dat")
    assert net.by_id()[3].outlet == net.by_id()[5].outlet == 0
    _, m = mutate_case(case, "cut-main-stem", tmp_path / "up", {"distance_cells": 9})
    assert m.downstream[2] is None and m.downstream[3] == 5  # the longer of the two headwaters
    with pytest.raises(MutationError, match="no main-stem segment"):
        mutate_case(case, "cut-main-stem", tmp_path / "x", {"distance_cells": 99})


def test_cycle_and_dangling_outlet_keep_the_orders(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    orders = {s.id: s.order for s in case.network.segments}
    _, m = mutate_case(case, "cycle", tmp_path / "cycle")
    assert m.downstream == {1: 3, 2: 3, 3: 1, 4: 5, 5: None, 6: 5}  # 3 now feeds its tributary 1
    assert m.order == orders
    _, m = mutate_case(case, "dangling-outlet", tmp_path / "dangling")
    net = read_stream_network(tmp_path / "dangling" / "stream.network.dat")
    assert net.by_id()[1].outlet == 7 and 7 not in net.by_id()
    assert {s.id: s.order for s in net.segments} == orders


def test_record_mutations_touch_one_field(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    mutate_case(case, "zero-slope", tmp_path / "slope")
    net = read_stream_network(tmp_path / "slope" / "stream.network.dat")
    assert [s.slope for s in net.segments] == [0.0, 0.05, 0.05, 0.05, 0.05, 0.05]
    mutate_case(case, "missing-class", tmp_path / "class")
    net = read_stream_network(tmp_path / "class" / "stream.network.dat")
    assert [s.cls for s in net.segments] == [2, 1, 1, 1, 1, 1]
    mutate_case(case, "zero-length-record", tmp_path / "length")
    sm = read_stream_map(tmp_path / "length" / "stream.map.dat")
    assert sm.length[0] == 0.0 and (sm.length[1:] == case.stream_map.length[1:]).all()
    assert (sm.row == case.stream_map.row).all() and (sm.col == case.stream_map.col).all()


def test_wide_channel_changes_only_the_width(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    mutate_case(case, "wide-channel", tmp_path / "mut", {"share": 2})
    old, new = case.stream_map, read_stream_map(tmp_path / "mut" / "stream.map.dat")
    stem = np.isin(old.segment, [2, 3, 5])
    assert (new.cut_width[stem] == 60.0).all()  # 60 m x 30 m in a cell of 900 m2
    assert (new.cut_width[~stem] == old.cut_width[~stem]).all()
    for column in ("row", "col", "segment", "length", "cut_height"):
        assert (getattr(new, column) == getattr(old, column)).all()
    with pytest.raises(MutationError, match="not above 0"):
        mutate_case(case, "wide-channel", tmp_path / "x", {"share": 0})


def test_deep_cut_changes_only_the_cut_height(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    mutate_case(case, "deep-cut", tmp_path / "mut", {"factor": 3})
    old, new = case.stream_map, read_stream_map(tmp_path / "mut" / "stream.map.dat")
    stem = np.isin(old.segment, [2, 3, 5])
    assert (new.cut_height[stem] == 4.5).all()  # 1.5 m of soil everywhere
    assert (new.cut_height[~stem] == old.cut_height[~stem]).all()
    for column in ("row", "col", "segment", "length", "cut_width"):
        assert (getattr(new, column) == getattr(old, column)).all()


def test_soil_depth_mutations(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)

    def depth(name, params=None):
        mutated, _ = mutate_case(case, name, tmp_path / "mut", params)
        return DhsvmCase(mutated, work).soil_depth

    new = depth("nan-soil-depth", {"cells": 4})
    changed = np.isnan(new)
    assert changed.sum() == 4 and case.mask[changed].all()
    assert (new[~changed] == case.soil_depth[~changed]).all()
    assert (depth("soil-depth-cm") == 100 * case.soil_depth).all()
    with pytest.raises(MutationError, match="cannot change"):
        depth("nan-soil-depth", {"cells": 0})


def test_soil_table_mutations(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)

    def entries(name):
        mutated, m = mutate_case(case, name, tmp_path / "mut")
        cfg = DhsvmConfig.read(mutated)
        return {key: [float(v) for v in cfg.get("SOILS", key).split()] for _, key in m.values}

    assert entries("field-capacity-above-porosity") == {
        "Field Capacity 1": pytest.approx([0.21, 0.21, 0.41])}
    assert entries("porosity-at-field-capacity") == {"Field Capacity 1": [0.45, 0.43, 0.40]}
    assert entries("soil-table-units") == {
        "Bubbling Pressure 1": pytest.approx([15] * 3),  # cm
        "Vertical Conductivity 1": pytest.approx([2.16] * 3)}  # cm/h


def test_map_swap_row_col(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    _, m = mutate_case(case, "map-swap-row-col", tmp_path / "mut")
    sm = read_stream_map(tmp_path / "mut" / "stream.map.dat")
    assert (sm.row == case.stream_map.col).all() and (sm.col == case.stream_map.row).all()
    assert (sm.col >= NCOLS).any() and NROWS != NCOLS
    assert "now lie outside" in m.changes[0]


def test_placeholder_classes_follow_the_pnnl_template(synthetic, tmp_path):
    path, work = synthetic
    (work / "input" / "stream.class.dat").write_text(
        "".join(f"{i} {i}.0 1.5 0.04 0.0\n" for i in range(1, 9)))
    mutate_case(DhsvmCase(path, work), "placeholder-classes", tmp_path / "mut")
    table = read_stream_classes(tmp_path / "mut" / "stream.class.dat")
    assert [c.width for c in table.classes] == [0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 0.5, 1.0]
    assert [c.bank_height for c in table.classes] == [0.03] * 6 + [0.05] * 2
    assert {c.friction for c in table.classes} == {0.04}


def test_binary_map_mutations(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    size = NROWS * NCOLS * 4
    mutate_case(case, "truncate-map", tmp_path / "short")
    assert (tmp_path / "short" / "dem.bin").stat().st_size == size // 2
    mutate_case(case, "truncate-map", tmp_path / "short2", {"map": "soil depth"})
    assert (tmp_path / "short2" / "soild.bin").stat().st_size == size // 2
    with pytest.raises(MutationError, match="choose from"):
        mutate_case(case, "truncate-map", tmp_path / "short3", {"map": "nope"})
    mutate_case(case, "float64-dem", tmp_path / "f8")
    f8 = np.fromfile(tmp_path / "f8" / "dem.bin", dtype="<f8").reshape(NROWS, NCOLS)
    assert (f8 == case.dem).all()


def test_shallow_soil_changes_the_given_number_of_basin_cells(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    new_input, m = mutate_case(case, "shallow-soil", tmp_path / "mut", {"cells": 4})
    old = np.fromfile(case.path("SOILS", "Soil Depth File"), dtype="<f4")
    new = np.fromfile(DhsvmCase(new_input, work).path("SOILS", "Soil Depth File"), dtype="<f4")
    changed = np.flatnonzero(old != new)
    assert len(changed) == 4 and case.mask.ravel()[changed].all()
    # exactly the single-precision sum that DHSVM computes (CheckOut.c:81-84)
    total = np.float32(np.float32(np.float32(0.10) + np.float32(0.25)) + np.float32(0.40))
    assert set(new[changed]) == {total}
    assert "4 basin cells" in m.changes[0]
    with pytest.raises(MutationError):
        mutate_case(case, "shallow-soil", tmp_path / "x", {"cells": NROWS * NCOLS})


def test_class_mutations_change_the_cells_they_name(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    for kind, section, key, top in (("veg", "VEGETATION", "Vegetation Map File", 2),
                                    ("soil", "SOILS", "Soil Map File", 1)):
        old = np.fromfile(case.path(section, key), dtype="u1")

        def new(name, params=None, entry=(section, key)):
            mutated, m = mutate_case(case, name, tmp_path / "mut", params)
            return np.fromfile(DhsvmCase(mutated, work).path(*entry), dtype="u1"), m

        classes, m = new(f"nodata-{kind}")
        assert (classes[~case.mask.ravel()] == 0).all()
        assert (classes == old)[case.mask.ravel()].all() and "4 cells" in m.changes[0]
        for params, value, n in ((None, top + 1, 9), ({"value": 0, "cells": 3}, 0, 3)):
            classes, m = new(f"unknown-{kind}-class", params)
            changed = np.flatnonzero(classes != old)
            assert len(changed) == n and case.mask.ravel()[changed].all()
            assert set(classes[changed]) == {value} and f"class {value}" in m.changes[0]
        for bad in (1, 256, -1):
            with pytest.raises(MutationError, match="not a value"):
                new(f"unknown-{kind}-class", {"value": bad})
        with pytest.raises(MutationError, match="cannot change"):
            new(f"unknown-{kind}-class", {"cells": NROWS * NCOLS})


def test_nodata_mutations_need_cells_outside_the_basin(synthetic, tmp_path):
    path, work = synthetic
    mutated, _ = mutate_case(DhsvmCase(path, work), "nodata-veg", tmp_path / "once")
    with pytest.raises(MutationError, match="already holds 0"):
        mutate_case(DhsvmCase(mutated, work), "nodata-veg", tmp_path / "twice")
    np.ones(NROWS * NCOLS, dtype="u1").tofile(work / "input" / "mask.bin")
    with pytest.raises(MutationError, match="whole grid"):
        mutate_case(DhsvmCase(path, work), "nodata-soil", tmp_path / "full")


def test_state_mutants_bring_their_own_state_directory(synthetic, short_tmp):
    path, work = synthetic
    case = DhsvmCase(path, work)
    original = {s.label: s.path for s in state_files(case)}
    for name, sets in (("truncate-state", 5), ("state-extra-layer", 12)):
        out = short_tmp / name
        new_input, _ = mutate_case(case, name, out)
        mutant = DhsvmCase(new_input, work)
        assert mutant.state_prefix == f"{out.resolve()}/state/"
        files = {s.label: s.path for s in state_files(mutant)}
        assert files["soil state"].stat().st_size == sets * NROWS * NCOLS * 4
        for label in ("canopy interception state", "snow state"):  # the originals, linked
            assert files[label].resolve() == original[label].resolve()
        assert (out / "state" / f"Channel.State.{STAMP}").read_text()
    # the extra data sets are copies of the last moisture and temperature layers
    longer = np.fromfile(short_tmp / "state-extra-layer" / "state" / f"Soil.State.{STAMP}.bin",
                         dtype="<f4").reshape(12, NROWS, NCOLS)
    assert (longer[4] == longer[3]).all() and (longer[9] == longer[8]).all()
    _, m = mutate_case(case, "truncate-state", short_tmp / "snow", {"state": "snow state"})
    assert m.changes[0].startswith("snow state")
    with pytest.raises(MutationError, match="choose from"):
        mutate_case(case, "truncate-state", short_tmp / "x", {"state": "ice"})


def test_a_state_directory_too_long_for_dhsvm_is_refused(synthetic, tmp_path):
    path, work = synthetic
    with pytest.raises(MutationError, match="has room for 85"):
        mutate_case(DhsvmCase(path, work), "truncate-state", tmp_path / ("d" * 90))


def test_output_directory_mutations(synthetic, tmp_path):
    path, work = synthetic
    case = DhsvmCase(path, work)
    for name, value in (("missing-output-dir", "no-such-directory/"),
                        ("output-no-slash", "output")):
        new_input, _ = mutate_case(case, name, tmp_path / name)
        assert DhsvmCase(new_input, work).output_prefix == value
    no_slash = tmp_path / "output-no-slash" / "INPUT.output-no-slash"
    with pytest.raises(MutationError, match="no '/'"):
        mutate_case(DhsvmCase(no_slash, work), "output-no-slash", tmp_path / "again")
    (work / "no-such-directory").mkdir()
    with pytest.raises(MutationError, match="exists"):
        mutate_case(case, "missing-output-dir", tmp_path / "taken")
