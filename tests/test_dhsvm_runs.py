"""Experiments with DHSVM itself: what it rejects, what it accepts, and what it does
with what it accepts.

Every run uses the Chiwawa case and differs from it in one thing. The tests are the
experimental evidence (status ``verified-experiment``) that the rules cite. The first
group runs five days (to 10/06/1970-00) and backs DHSVM-NET-004/005/006/013; the second
runs two days (to 10/03/1970-00), or stops at start-up, and backs DHSVM-NET-001/003/007/
010/012 and DHSVM-MAP-001; the third does the same for DHSVM-MAP-002/003, DHSVM-STA-001 and
DHSVM-RUN-002, the fourth for DHSVM-SOIL-001/002/003 and DHSVM-NET-008, the fifth for
DHSVM-VEG-001 to 006, and the sixth, again over five days, for DHSVM-NET-014. The last two are for
DHSVM-CFG-003 and -004. The experiments on the weather, the clock and the period are in
``test_dhsvm_forcing.py``, those on the INPUT itself in ``test_dhsvm_input.py``.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import REPO, _missing

from wader.cache import chiwawa_dir
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.flow import EIGHT, FOUR, dead_ends, flow_directions
from wader.models.dhsvm.io import replace_token, rewrite_network
from wader.models.dhsvm.maps import state_files
from wader.models.dhsvm.mutate import MUTATIONS, mutate_case

pytestmark = [pytest.mark.dhsvm, pytest.mark.case_data]
RUN = REPO / "cases" / "chiwawa" / "run.py"
END = "10/06/1970-00"
SHORT_END = "10/03/1970-00"


def run_dhsvm(input_path: Path, name: str, dhsvm_bin: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(RUN), "--input", str(input_path), "--name", name, "--end", END,
         "--dhsvm", str(dhsvm_bin)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    work = Path(proc.stdout.strip().splitlines()[-1])
    summary = json.loads((work / "summary.json").read_text())
    log = (work / "dhsvm.stdout.log").read_text(errors="replace").lower()
    summary["warning_lines"] = sum("warning" in line for line in log.splitlines())
    summary["streamflow"] = (work / "output" / "Streamflow.Only").read_bytes()
    return summary


@pytest.fixture(scope="module")
def baseline(chiwawa_input, dhsvm_bin):
    return run_dhsvm(chiwawa_input, "pytest-baseline", dhsvm_bin)


@pytest.fixture(scope="module")
def outlet_zero(chiwawa_input, chiwawa_workdir, dhsvm_bin, tmp_path_factory):
    """The Chiwawa setup with its outlet written as 0 instead of -1."""
    tmp = tmp_path_factory.mktemp("outlet0")
    case = DhsvmCase(chiwawa_input, chiwawa_workdir)
    net = case.network
    fixed = tmp / "stream.network.dat"
    fixed.write_text(rewrite_network(net, net.intended_downstream(),
                                     {s.id: s.order for s in net.segments},
                                     outlet_sentinel="0"))
    case.config.with_value("ROUTING", "Stream Network File", str(fixed)).write(tmp / "INPUT")
    return run_dhsvm(tmp / "INPUT", "pytest-outlet0", dhsvm_bin)


def test_negative_outlet_is_read_as_segment_1(baseline, outlet_zero):
    # PNNL writes the outlet as -1: DHSVM reads 1, so no water leaves the network
    assert baseline["totals_outflow_m3"] == 0.0
    assert outlet_zero["totals_outflow_m3"] > 1e6
    # ... while the saved outlet hydrograph and the mass balance are unaffected
    assert baseline["streamflow"] == outlet_zero["streamflow"]
    assert baseline["mass_error_mm"] == outlet_zero["mass_error_mm"]


@pytest.mark.parametrize("mutation", ["reverse-network", "jump", "force-wire",
                                      "cut-main-stem"])
def test_dhsvm_runs_mutants_without_complaint(mutation, baseline, outlet_zero, chiwawa_input,
                                              chiwawa_workdir, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(DhsvmCase(chiwawa_input, chiwawa_workdir), mutation,
                             tmp_path / "mut")
    got = run_dhsvm(mutated, f"pytest-{mutation}", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == baseline["warning_lines"]
    assert got["mass_error_mm"] == baseline["mass_error_mm"]
    if mutation in ("reverse-network", "cut-main-stem"):
        # the true outlet (segment 494, saved as "Chiwawa") loses almost all its water ...
        q0 = baseline["mean_flow_m3_per_step"]["Chiwawa"]
        assert got["mean_flow_m3_per_step"]["Chiwawa"] < 0.05 * q0
        # ... yet the network's total outflow hardly changes
        assert got["totals_outflow_m3"] == pytest.approx(outlet_zero["totals_outflow_m3"],
                                                         rel=0.02)


# ====================================================================================
# Two-day runs: what DHSVM does with the inputs that NET-001/003/007/010 and MAP-001
# report. ``run_any`` does not require the run to succeed.
# ====================================================================================
NETWORK = ("ROUTING", "Stream Network File")
STREAM_MAP = ("ROUTING", "Stream Map File")
CLASSES = ("ROUTING", "Stream Class File")
SOIL_DEPTH = ("SOILS", "Soil Depth File")
SOIL_TYPE = ("SOILS", "Soil Map File")
VEG_TYPE = ("VEGETATION", "Vegetation Map File")
READ_ERROR = "Error reading input in file"  # ReportError 5 (ReportError.c:28)
# A run on Chiwawa needs much less. With an undefined class DHSVM reads the size of an array
# from arbitrary memory, and without a limit it can use up the memory of the machine.
MEMORY_LIMIT = 2 * 2**30


def limit_memory() -> None:
    import resource  # POSIX only

    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))


def run_any(input_path: Path, name: str, dhsvm_bin: Path, end: str = SHORT_END,
            keep_output: bool = False) -> dict:
    """Run DHSVM whether it succeeds or not: run.py's summary, the log, the output files.
    With ``keep_output`` the INPUT's own Output Directory is used."""
    subprocess.run(
        [sys.executable, str(RUN), "--input", str(input_path), "--name", name, "--end", end,
         "--dhsvm", str(dhsvm_bin), *(["--keep-output"] if keep_output else [])],
        capture_output=True, text=True,
        preexec_fn=limit_memory if sys.platform == "linux" else None,
    )
    work = chiwawa_dir() / "run" / name
    summary = json.loads((work / "summary.json").read_text())
    summary["log"] = ((work / "dhsvm.stdout.log").read_text(errors="replace")
                      + (work / "dhsvm.stderr.log").read_text(errors="replace"))
    summary["warning_lines"] = sum("warning" in ln for ln in summary["log"].lower().splitlines())
    summary["outputs"] = {p.name: p.read_bytes()
                          for p in sorted((work / "output").iterdir()) if p.is_file()}
    summary["beside_output"] = {p.name: p.read_bytes() for p in sorted(work.iterdir())
                                if p.is_file() and p.name.startswith("output")}
    return summary


def variant(case: DhsvmCase, out_dir: Path, files: dict | None = None,
            values: dict | None = None) -> Path:
    """An INPUT that differs from the case in the given files and/or entry values."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = case.config
    for (section, key), content in (files or {}).items():
        path = out_dir / case.path(section, key).name
        path.write_bytes(content if isinstance(content, bytes) else content.encode("latin-1"))
        cfg = cfg.with_value(section, key, str(path))
    for (section, key), value in (values or {}).items():
        cfg = cfg.with_value(section, key, value)
    return cfg.write(out_dir / "INPUT")


def edit_line(lines: list[str], lineno: int, index: int, text: str) -> str:
    lines = list(lines)
    lines[lineno - 1] = replace_token(lines[lineno - 1], index, text)
    return "\n".join(lines)


@pytest.fixture(scope="module")
def case(chiwawa_input, chiwawa_workdir) -> DhsvmCase:
    return DhsvmCase(chiwawa_input, chiwawa_workdir)


@pytest.fixture(scope="module")
def short_baseline(chiwawa_input, dhsvm_bin):
    got = run_any(chiwawa_input, "pytest-short", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    return got


# mutation -> (exit status, message) when DHSVM stops at start-up
STOPS = {
    "zero-slope": (5, "segment 1: channel slope (0.000000) invalid"),
    "dangling-outlet": (5, "cannot find outlet (495) for segment 1"),
    "map-swap-row-col": (5, "bad coordinates"),
    "missing-class": (5, "segment 1: channel class 19 not found"),
    "truncate-map": (2, "Error while reading file"),
    "nodata-veg": (1, "Cannot allocate enough memory in function: InitVegMap"),
    "unknown-veg-class": (255, "veg value 2 out of range"),
    "unknown-soil-class": (32, "Unknown soil type in file"),
    "shallow-soil": (255, "Soil depth is 0.400000, Root depth is 0.400000"),
    "field-capacity-above-porosity": (
        11, "Soil Porosity, Field Capacity, Wilting Point mismatch:  LOAMY SAND"),
    "leafless-overstory": (255, "Overstory LAI must be > 0"),
    "impervious-without-file": (
        51, "Key not found or invalid entry: IMPERVIOUS SURFACE ROUTING FILE"),
    "truncate-state": (2, "Error while reading file"),
    "missing-output-dir": (3, "Cannot open file: no-such-directory/Aggregated.Values"),
}
KEEP_OUTPUT = {"missing-output-dir"}  # mutants of the Output Directory entry itself
FORCING_MUTATIONS = {  # test_dhsvm_forcing.py runs DHSVM on these
    "stations-beside-the-grid", "stray-forcing-file", "rain-in-mm", "temperature-in-kelvin",
    "gap-in-forcing", "finer-forcing", "lapse-rate-sign", "meridian-of-utc", "end-before-start",
    "nodata-in-dem"}
INPUT_MUTATIONS = {  # and test_dhsvm_input.py on these
    "misspelt-entry", "entry-in-wrong-section", "option-in-lower-case", "gaps-without-light",
    "albedo-in-percent", "outside-value-not-in-mask", "long-output-path",
    "used-output-directory", "state-off-the-steps", "map-that-stays-empty"}
STATE_MUTATIONS = {  # and test_dhsvm_states.py on these
    "nan-in-soil-state", "nodata-in-soil-state", "soil-state-in-percent", "nan-in-snow-state",
    "snow-state-in-kelvin", "canopy-state-in-mm"}
LAWLER_MUTATIONS = {"gap-wider-than-its-cell"}  # and test_lawler.py: Chiwawa has no canopy gaps


@pytest.mark.parametrize("mutation", sorted(STOPS))
def test_dhsvm_stops_on_mutant(mutation, case, dhsvm_bin, short_tmp):
    if mutation == "nodata-veg" and sys.platform != "linux":
        pytest.skip("needs a limit on the memory DHSVM can take")
    status, message = STOPS[mutation]
    mutated, _ = mutate_case(case, mutation, short_tmp / "mut")
    got = run_any(mutated, f"pytest-{mutation}", dhsvm_bin,
                  keep_output=mutation in KEEP_OUTPUT)
    assert got["exit_code"] == status, got["log"][-2000:]
    assert message in got["log"]
    assert (READ_ERROR in got["log"]) == (status == 5)
    assert "END OF MODEL RUN" not in got["log"] and not got["outputs"].get("Streamflow.Only")


@pytest.mark.parametrize(("index", "text", "message"), [
    (0, "0", "segment 0: channel id invalid"),
    (1, "0", "segment 1: channel order (0) invalid"),
    (3, "0.00000", "segment 1: channel length (0.000000) invalid"),
])
def test_dhsvm_rejects_segment_field(index, text, message, case, dhsvm_bin, tmp_path):
    net = case.network
    new = edit_line(net.lines, net.by_id()[1].lineno, index, text)
    got = run_any(variant(case, tmp_path / "v", {NETWORK: new}), f"pytest-field{index}",
                  dhsvm_bin)
    assert got["exit_code"] == 5 and message in got["log"] and READ_ERROR in got["log"]


@pytest.mark.parametrize(("index", "text", "message"), [
    (2, "999", "unable to locate segment 999"),
    (3, "-1.0", "bad length"),
    (4, "-0.5", "bad cut_depth"),
    (5, "-2.0", "bad cut_width"),
])
def test_dhsvm_rejects_map_field(index, text, message, case, dhsvm_bin, tmp_path):
    sm = case.stream_map
    new = edit_line(sm.lines, int(sm.lineno[0]), index, text)
    got = run_any(variant(case, tmp_path / "v", {STREAM_MAP: new}), f"pytest-mapfield{index}",
                  dhsvm_bin)
    assert got["exit_code"] == 5 and message in got["log"] and READ_ERROR in got["log"]


def test_dhsvm_stops_on_a_missing_map(case, dhsvm_bin, tmp_path):
    missing = tmp_path / "nowhere" / "dem.bin"
    got = run_any(variant(case, tmp_path / "v", values={("TERRAIN", "DEM File"): str(missing)}),
                  "pytest-nomap", dhsvm_bin)
    assert got["exit_code"] == 3 and f"Cannot open file: {missing}" in got["log"]


def test_unmatched_field_is_only_a_message(case, short_baseline, dhsvm_bin, tmp_path):
    net = case.network
    lines = list(net.lines)
    lines[net.by_id()[1].lineno - 1] += " 42"  # a seventh field: fits no optional field
    got = run_any(variant(case, tmp_path / "v", {NETWORK: "\n".join(lines)}), "pytest-extra",
                  dhsvm_bin)
    assert "line 1, field 6: unable to match field" in got["log"]
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_dhsvm_runs_a_cycle_and_loses_the_water(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, m = mutate_case(case, "cycle", tmp_path / "mut")
    assert m.downstream[492] == 470  # the main stem above the outlet now feeds its tributary
    got = run_any(mutated, "pytest-cycle", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["mass_error_mm"] == short_baseline["mass_error_mm"]
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] < 0.01 * q0


def test_outlet_id_above_65535_wraps(case, short_baseline, dhsvm_bin, tmp_path):
    net = case.network
    seg = net.by_id()[1]
    assert seg.outlet == 3
    new = edit_line(net.lines, seg.lineno, 5, str(3 + 65536))
    got = run_any(variant(case, tmp_path / "v", {NETWORK: new}), "pytest-wrap", dhsvm_bin)
    assert got["exit_code"] == 0
    assert got["outputs"] == short_baseline["outputs"]  # 65539 is read as segment 3


def test_zero_length_map_record_gives_nan_streamflow(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "zero-length-record", tmp_path / "mut")
    got = run_any(mutated, "pytest-zerolen", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert got["problems"] == ["Streamflow.Only contains NaN"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["mass_error_mm"] == short_baseline["mass_error_mm"]
    assert b"nan" in got["outputs"]["Streamflow.Only"].lower()


def test_a_channel_larger_than_its_cell_creates_water(case, short_baseline, dhsvm_bin,
                                                      tmp_path):
    mutated, _ = mutate_case(case, "wide-channel", tmp_path / "mut")
    got = run_any(mutated, "pytest-wide", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert abs(short_baseline["mass_error_mm"]) < 0.1 and got["mass_error_mm"] > 20
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] > 1.4 * q0


def test_a_channel_as_large_as_its_cell_gives_nan(case, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "wide-channel", tmp_path / "mut", {"share": 1})
    got = run_any(mutated, "pytest-equal", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert math.isnan(got["mass_error_mm"])
    final = got["outputs"]["Mass.Final.Balance"].decode()
    (soil,) = [ln for ln in final.splitlines() if "Final Soil Moisture" in ln]
    assert soil.split()[-1].endswith("nan")


def test_map_record_outside_the_basin(case, short_baseline, dhsvm_bin, tmp_path):
    row, col = (int(v) for v in np.argwhere(~case.mask)[0])
    assert case.soil_depth[row, col] == -9999.0  # Chiwawa's soil depth outside the basin
    extra = f"{col:8d}{row:8d}{1:8d}{90.0:12.4f}{0.5:10.4f}{2.0:10.4f}{0.0:10.4f}\n"
    new_map = "\n".join(case.stream_map.lines).rstrip("\n") + "\n" + extra
    # with the negative soil depth of that cell DHSVM stops ...
    got = run_any(variant(case, tmp_path / "a", {STREAM_MAP: new_map}), "pytest-outside-a",
                  dhsvm_bin)
    assert got["exit_code"] == 5 and "bad cut_depth" in got["log"]
    # ... and with a soil depth of 1 m there it accepts the record and never uses it
    depth = case.soil_depth.astype("<f4")
    depth[~case.mask] = 1.0
    without = run_any(variant(case, tmp_path / "b", {SOIL_DEPTH: depth.tobytes()}),
                      "pytest-outside-b", dhsvm_bin)
    with_record = run_any(variant(case, tmp_path / "c", {SOIL_DEPTH: depth.tobytes(),
                                                         STREAM_MAP: new_map}),
                          "pytest-outside-c", dhsvm_bin)
    assert with_record["exit_code"] == 0
    assert with_record["outputs"] == without["outputs"] == short_baseline["outputs"]


def test_stream_map_without_records_starves_the_network(case, short_baseline, dhsvm_bin,
                                                        tmp_path):
    got = run_any(variant(case, tmp_path / "v", {STREAM_MAP: "# no records\n"}),
                  "pytest-emptymap", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]  # DHSVM reads it without an error
    # no cell gives water to a segment; the outlet only drains the initial channel storage
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] < 0.05 * q0


def test_class_file_quirks(case, short_baseline, dhsvm_bin, tmp_path):
    lines = case.classes.lines
    by_id = case.classes.by_id()
    # a width of 0 aborts DHSVM (SIGABRT), although the width is never used ...
    zero_width = edit_line(lines, by_id[13].lineno, 1, "0.0")
    got = run_any(variant(case, tmp_path / "a", {CLASSES: zero_width}), "pytest-class-a",
                  dhsvm_bin)
    assert got["exit_code"] == -6 and "width cannot be 0.0" in got["log"]
    # ... every width set to 0.03 m changes nothing ...
    narrow = "\n".join(replace_token(ln, 1, "0.03") if ln[:1].isdigit() else ln for ln in lines)
    got = run_any(variant(case, tmp_path / "b", {CLASSES: narrow}), "pytest-class-b", dhsvm_bin)
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]
    # ... and a class with ID 0 draws a message but is accepted
    with_zero = "\n".join(lines) + "\n0 1.0 0.5 0.05 0.0\n"
    got = run_any(variant(case, tmp_path / "c", {CLASSES: with_zero}), "pytest-class-c",
                  dhsvm_bin)
    assert "class 0: class id invalid" in got["log"]
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_placeholder_classes_change_the_hydrograph(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "placeholder-classes", tmp_path / "mut")
    got = run_any(mutated, "pytest-placeholder", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    # only the channel routing changes: the hillslope water balance is the same
    assert got["outputs"]["Aggregated.Values"] == short_baseline["outputs"]["Aggregated.Values"]
    assert got["outputs"]["Mass.Balance"] == short_baseline["outputs"]["Mass.Balance"]
    assert got["outputs"]["Streamflow.Only"] != short_baseline["outputs"]["Streamflow.Only"]
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] < 0.5 * q0  # shallow depth: slow routing


def test_float64_dem_is_read_without_a_read_error(case, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "float64-dem", tmp_path / "mut")
    got = run_any(mutated, "pytest-float64", dhsvm_bin)
    assert "Error while reading file" not in got["log"] and "Cannot open" not in got["log"]
    assert "Initializing Road/Stream Networks" in got["log"]  # start-up went on past the maps
    # on Chiwawa the run then stops at its first time step, with an unrelated message
    assert got["exit_code"] == 47 and "Table index out of bounds" in got["log"]


def test_chiwawa_canopy_gap_map_is_too_short(case, dhsvm_bin, tmp_path):
    gap = case.path("VEGETATION", "Canopy Gap Map File")
    assert gap.stat().st_size == case.grid.nrows * case.grid.ncols  # 1 byte per cell
    got = run_any(variant(case, tmp_path / "v", values={("OPTIONS", "Canopy Gapping"): "TRUE"}),
                  "pytest-gap", dhsvm_bin)
    assert got["exit_code"] == 2
    assert "Error while reading file: ../../TestCase/Chiwawa/input/CanopyGap.bin" in got["log"]


# ====================================================================================
# Class values, root depth, state files and the output directory: what DHSVM does with the
# inputs that MAP-002, MAP-003, STA-001 and RUN-002 report.
# ====================================================================================
OUTPUT_DIR = ("OUTPUT", "Output Directory")
STATE_DIR = ("OUTPUT", "Initial State Directory")
STAMP = "10.01.1970.00.00.00"  # Model Start of the case, as in its state file names


def with_class(classes: np.ndarray, where: np.ndarray, value: int) -> bytes:
    new = classes.copy()
    new[where] = value
    return new.tobytes()


@pytest.mark.skipif(sys.platform != "linux", reason="needs a limit on DHSVM's memory")
def test_vegetation_classes_that_are_not_in_the_table(case, short_baseline, dhsvm_bin, tmp_path):
    """DHSVM reads the canopy layers of an unknown class from memory outside the table."""
    assert case.n_veg_types == 1
    no_memory = "Cannot allocate enough memory in function: InitVegMap"
    mutated, _ = mutate_case(case, "unknown-veg-class", tmp_path / "a", {"value": 0})
    got = run_any(mutated, "pytest-veg0", dhsvm_bin)
    assert got["exit_code"] == 1 and no_memory in got["log"]  # CheckOut is never reached
    # class 2, outside the basin only: whatever lies behind the table decides. The run stops
    # as above, or it goes on and nobody notices
    got = run_any(variant(case, tmp_path / "b",
                          {VEG_TYPE: with_class(case.veg_type, ~case.mask, 2)}),
                  "pytest-veg2", dhsvm_bin)
    if got["exit_code"] != 0:
        assert got["exit_code"] == 1 and no_memory in got["log"]
    else:
        assert got["outputs"] == short_baseline["outputs"]


def test_soil_class_0_outside_the_basin_changes_nothing(case, short_baseline, dhsvm_bin,
                                                        tmp_path):
    mutated, m = mutate_case(case, "nodata-soil", tmp_path / "mut")
    assert "72454 cells" in m.changes[0]
    got = run_any(mutated, "pytest-nodata-soil", dhsvm_bin)
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_soil_classes_that_are_not_in_the_table(case, dhsvm_bin, tmp_path):
    assert case.n_soil_types == 1
    mutated, _ = mutate_case(case, "unknown-soil-class", tmp_path / "a", {"value": 0})
    got = run_any(mutated, "pytest-soil0", dhsvm_bin)
    assert got["exit_code"] == 255 and "soil value 0 out of range" in got["log"]
    # a class above the number of types stops DHSVM outside the basin too
    got = run_any(variant(case, tmp_path / "b",
                          {SOIL_TYPE: with_class(case.soil_type, ~case.mask, 2)}),
                  "pytest-soil2", dhsvm_bin)
    assert got["exit_code"] == 32 and "Unknown soil type in file" in got["log"]


def test_soil_one_step_deeper_than_the_roots_is_accepted(case, dhsvm_bin, tmp_path):
    """The other side of ``shallow-soil``: DHSVM stops on soil depth <= root depth and
    accepts the next single-precision number (CheckOut.c:139)."""
    mutated, _ = mutate_case(case, "shallow-soil", tmp_path / "mut")
    old = np.fromfile(case.path(*SOIL_DEPTH), dtype="<f4")
    new = np.fromfile(DhsvmCase(mutated, case.workdir).path(*SOIL_DEPTH), dtype="<f4")
    changed = old != new
    assert changed.sum() == 9
    new[changed] = np.nextafter(new[changed], np.float32(np.inf))
    got = run_any(variant(case, tmp_path / "v", {SOIL_DEPTH: new.tobytes()}), "pytest-deeper",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]


def linked_states(case: DhsvmCase, directory: Path, skip: tuple = ()) -> Path:
    """Links in ``directory`` to the state files DHSVM reads when it starts the case."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [s.path for s in state_files(case) if s.label not in skip]
    paths.append(case.start_path(f"{case.state_prefix}Channel.State.{STAMP}"))
    for path in paths:
        (directory / path.name).symlink_to(path.resolve())
    return directory


def test_dhsvm_stops_on_a_missing_state_file(case, dhsvm_bin, short_tmp):
    states = linked_states(case, short_tmp / "state", skip=("snow state",))
    got = run_any(variant(case, short_tmp / "v", values={STATE_DIR: f"{states}/"}),
                  "pytest-nostate", dhsvm_bin)
    assert got["exit_code"] == 3
    assert f"Cannot open file: {states}/Snow.State.{STAMP}.bin" in got["log"]


def first_flow(streamflow: bytes) -> float:
    """Outlet flow of the first time step in Streamflow.Only (m3 per step)."""
    for line in streamflow.decode().splitlines()[1:]:
        fields = line.split()
        if len(fields) > 1:
            return float(fields[1])
    raise AssertionError("Streamflow.Only has no flow record")


def test_state_written_for_more_soil_layers_floods_the_basin(case, short_baseline, dhsvm_bin,
                                                             short_tmp):
    """Soil.State with 12 data sets where DHSVM reads 10: it reads the first 10 and says
    nothing. Moisture is right; the surface temperature is the lowest layer's moisture,
    the layer temperatures are shifted by one, and the ground heat storage and the
    surface water are soil temperatures (InitModelState.c:308-390)."""
    mutated, _ = mutate_case(case, "state-extra-layer", short_tmp / "mut")
    got = run_any(mutated, "pytest-state-extra-layer", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert first_flow(got["outputs"]["Streamflow.Only"]) > 100 * first_flow(
        short_baseline["outputs"]["Streamflow.Only"])


def run_directly(name: str, config, dhsvm_bin: Path, setup) -> subprocess.CompletedProcess:
    """Run DHSVM in ``<case>/run/<name>/`` after ``setup(work)`` has put files there
    (run.py always starts from an empty run directory)."""
    work = chiwawa_dir() / "run" / name
    shutil.rmtree(work, ignore_errors=True)
    (work / "output").mkdir(parents=True)
    setup(work)
    config = config.with_value("TIME", "Model End", SHORT_END)
    config.with_value(*OUTPUT_DIR, "output/").write(work / "INPUT")
    return subprocess.run([str(dhsvm_bin), "INPUT"], cwd=work, capture_output=True, text=True,
                          errors="replace")


def test_empty_state_directory_means_the_start_directory(case, dhsvm_bin):
    """InitDump.c:101-103 falls back to the output directory when Initial State Directory
    is empty, and then overwrites the fallback with the empty text."""
    config = case.config.with_value(*STATE_DIR, "")
    proc = run_directly("pytest-state-in-output", config, dhsvm_bin,
                        lambda work: linked_states(case, work / "output"))
    assert proc.returncode == 3
    assert f"Cannot open file: Channel.State.{STAMP}" in proc.stdout + proc.stderr  # bare name
    proc = run_directly("pytest-state-in-start-dir", config, dhsvm_bin,
                        lambda work: linked_states(case, work))
    assert proc.returncode == 0 and "END OF MODEL RUN" in proc.stdout


def test_dhsvm_stops_on_an_empty_output_directory(case, dhsvm_bin, tmp_path):
    got = run_any(variant(case, tmp_path / "v", values={OUTPUT_DIR: ""}), "pytest-no-output",
                  dhsvm_bin, keep_output=True)
    assert got["exit_code"] == 51 and "Key not found or invalid entry" in got["log"]


def test_chiwawa_as_distributed_has_no_output_directory(chiwawa_input, dhsvm_bin):
    """The INPUT of the test case names TestCase/Chiwawa/output/, which the repository
    does not contain: DHSVM stops until someone creates it."""
    assert not (chiwawa_dir() / "TestCase" / "Chiwawa" / "output").exists()
    got = run_any(chiwawa_input, "pytest-as-distributed", dhsvm_bin, keep_output=True)
    assert got["exit_code"] == 3
    assert "Cannot open file: ../../TestCase/Chiwawa/output/Aggregated.Values" in got["log"]


def test_output_directory_without_a_slash(case, short_baseline, dhsvm_bin, tmp_path):
    base = variant(case, tmp_path / "base", values={OUTPUT_DIR: "output/"})
    mutated, _ = mutate_case(DhsvmCase(base, case.workdir), "output-no-slash",
                             tmp_path / "mut")
    got = run_any(mutated, "pytest-output-no-slash", dhsvm_bin, keep_output=True)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert not got["outputs"]  # nothing in output/ ...
    # ... the same results are next to it, under names that start with "output"
    assert sorted(got["beside_output"]) == [
        "outputAggregated.Values", "outputMass.Balance", "outputMass.Final.Balance",
        "outputStream.Flow", "outputStreamflow.Only", "outputsaturation_extent.txt"]
    assert got["beside_output"]["outputStreamflow.Only"] == short_baseline["outputs"][
        "Streamflow.Only"]


# ====================================================================================
# The soil: what DHSVM does with the tables and maps that SOIL-001, SOIL-002, SOIL-003 and
# NET-008 report. All of these runs but the first group end with exit status 0.
# ====================================================================================
def soil(key: str, text: str) -> dict:
    return {("SOILS", key): text}


@pytest.mark.parametrize(("key", "text", "status", "message"), [
    ("Porosity 1", ".47 .47", 51, "Key not found or invalid entry: POROSITY 1"),
    ("Porosity 1", ".47 .47 .47 .47", 51, "Key not found or invalid entry: POROSITY 1"),
    ("Soil Description 1", "", 51, "Key not found or invalid entry: SOIL DESCRIPTION 1"),
    ("Number of Soil Types", "0", 8, "No types defined in file"),
    ("Number of Soil Layers 1", "-1", 1, "Cannot allocate enough memory in function"),
    ("Wilting Point 1", ".067 .067 .17", 11, "Field Capacity, Wilting Point mismatch"),
])
def test_dhsvm_stops_on_soil_entries(key, text, status, message, case, dhsvm_bin, tmp_path):
    got = run_any(variant(case, tmp_path / "v", values=soil(key, text)), "pytest-soil-entry",
                  dhsvm_bin)
    assert got["exit_code"] == status and message in got["log"], got["log"][-500:]


def test_porosity_equal_to_field_capacity_gives_nan(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "porosity-at-field-capacity", tmp_path / "mut")
    got = run_any(mutated, "pytest-equal-porosity", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    # the only trace: DHSVM prints a water table depth of NaN, for many cells and steps
    assert got["log"].count("TableDepth = ") > 1000 and "nan" in got["log"]
    assert "TableDepth = " not in short_baseline["log"]


@pytest.mark.parametrize(("key", "text"), [
    ("Maximum Infiltration 1", "-6.0e-5"),
    ("Lateral Conductivity 1", "-.0001848"),
    ("Porosity 1", "nan nan nan"),
])
def test_impossible_soil_values_run_to_the_end(key, text, case, short_baseline, dhsvm_bin,
                                               tmp_path):
    got = run_any(variant(case, tmp_path / "v", values=soil(key, text)), "pytest-impossible",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    if key.startswith("Maximum"):
        q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
        assert got["mean_flow_m3_per_step"]["Chiwawa"] > 100 * q0
    elif key.startswith("Lateral"):
        assert abs(got["mass_error_mm"]) > 10 * abs(short_baseline["mass_error_mm"])
    else:
        assert math.isnan(got["mass_error_mm"])


def test_a_soil_table_in_other_units_goes_unnoticed(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "soil-table-units", tmp_path / "mut")
    got = run_any(mutated, "pytest-soil-units", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["outputs"]["Aggregated.Values"] != short_baseline["outputs"]["Aggregated.Values"]


def test_thermal_properties_are_not_used(case, short_baseline, dhsvm_bin, tmp_path):
    assert not case.flag("Sensible Heat Flux")
    values = {**soil("Bulk Density 1", "1.52 1.52 1.52"),  # g/cm3
              **soil("Thermal Conductivity 1", "0 0 0"), **soil("Thermal Capacity 1", "0 0 0")}
    got = run_any(variant(case, tmp_path / "v", values=values), "pytest-thermal", dhsvm_bin)
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_a_soil_layer_without_a_root_zone_gives_nan(case, dhsvm_bin, short_tmp):
    mutated, _ = mutate_case(case, "extra-soil-layer", short_tmp / "mut")
    got = run_any(mutated, "pytest-soil4", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert math.isnan(got["mass_error_mm"])


def test_a_root_zone_without_a_soil_layer_goes_unnoticed(case, short_baseline, dhsvm_bin,
                                                        short_tmp):
    mutated, _ = mutate_case(case, "missing-soil-layer", short_tmp / "mut")
    got = run_any(mutated, "pytest-soil2layers", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["outputs"]["Mass.Balance"] != short_baseline["outputs"]["Mass.Balance"]


def test_a_soil_depth_of_nan_gives_nan(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "nan-soil-depth", tmp_path / "mut")
    got = run_any(mutated, "pytest-nan-depth", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert math.isnan(got["mass_error_mm"])
    # outside the basin NaN changes nothing
    depth = case.soil_depth.astype("<f4")
    depth[~case.mask] = np.nan
    got = run_any(variant(case, tmp_path / "v", {SOIL_DEPTH: depth.tobytes()}),
                  "pytest-nan-outside", dhsvm_bin)
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_a_soil_depth_in_centimetres_goes_unnoticed(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "soil-depth-cm", tmp_path / "mut")
    got = run_any(mutated, "pytest-depth-cm", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["outputs"]["Streamflow.Only"] != short_baseline["outputs"]["Streamflow.Only"]


def test_a_cut_deeper_than_the_soil_is_replaced(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, m = mutate_case(case, "deep-cut", tmp_path / "mut")
    got = run_any(mutated, "pytest-deep-cut", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    new = DhsvmCase(mutated, case.workdir).stream_map
    soil_depth = case.soil_depth[new.row, new.col].astype("f4")
    deeper = np.flatnonzero(new.cut_height.astype("f4") > soil_depth)
    message = "warning overriding cut depths with 0.95 soil depth"
    assert got["log"].count(message) == len(deeper) > 100 and f"{len(deeper)} " in m.changes[0]
    assert message not in short_baseline["log"]
    # DHSVM ran 0.95 x soil depth: writing that number instead gives the same output
    lines = list(new.lines)
    for k in deeper:
        i = int(new.lineno[k]) - 1
        lines[i] = replace_token(lines[i], 4, f"{float(np.float32(soil_depth[k] * 0.95)):.9g}")
    same = run_any(variant(case, tmp_path / "v", {STREAM_MAP: "\n".join(lines)}),
                   "pytest-cut095", dhsvm_bin)
    assert message not in same["log"] and same["outputs"] == got["outputs"]


# ====================================================================================
# The vegetation: what DHSVM does with the tables that VEG-001 to VEG-006 report. Chiwawa has
# one class, with an overstory 2.5 m and an understory 0.5 m high.
# ====================================================================================
def veg(key: str, text: str) -> dict:
    return {("VEGETATION", f"{key} 1"): text}


def monthly(*numbers: float) -> str:
    return " ".join(map(str, numbers * 12 if len(numbers) == 1 else numbers))


def basin_total(run: dict, *columns: str) -> float:
    """The sum of columns of Aggregated.Values over the run, in mm."""
    head, *rows = run["outputs"]["Aggregated.Values"].decode().splitlines()
    at = [head.split().index(name) for name in columns]
    return 1000 * sum(float(row.split()[i]) for row in rows if row.strip() for i in at)


TRANSPIRATION = ("ActTransp.Story0", "ActTransp.Story1")


def ends_in_nan(run: dict) -> bool:
    """NaN in the energy balance ends a run in one of two ways, and not always the same one:
    DHSVM finishes with a water balance of NaN, or it stops when it looks up a vapour pressure
    for a temperature that is not in its table."""
    if run["exit_code"] == 47:
        return "Table index out of bounds" in run["log"]
    return run["exit_code"] == 0 and math.isnan(run["mass_error_mm"])


@pytest.mark.parametrize(("key", "text", "status", "message"), [
    ("Overstory Monthly LAI", "5 5 5 5 5 5 5 5 5 5 5", 51, "OVERSTORY MONTHLY LAI 1"),
    ("Overstory Monthly LAI", "5 5 5 5 5 5 0 5 5 5 5 5", 255, "Overstory LAI must be > 0"),
    ("Overstory Present", "True", 51, "OVERSTORY PRESENT 1"),
    ("Vegetation Description", "", 51, "VEGETATION DESCRIPTION 1"),
    ("Height", "2.5", 51, "HEIGHT 1"),
    ("Height", "0 0.5", 48, "Trunk space height below"),
    ("Trunk Space", "0.15", 48, "Trunk space height below"),  # 0.375 m < 0.76 x 0.5 m
    ("Number of Root Zones", "-1", 1, "Cannot allocate enough memory in function"),
])
def test_dhsvm_stops_on_vegetation_entries(key, text, status, message, case, dhsvm_bin,
                                           tmp_path):
    got = run_any(variant(case, tmp_path / "v", values=veg(key, text)), "pytest-veg-entry",
                  dhsvm_bin)
    assert got["exit_code"] == status and message in got["log"], got["log"][-500:]


CANOPY = ("Fractional Coverage", "Trunk Space", "Aerodynamic Attenuation",
          "Diffuse Radiation Attenuation", "Max Snow Int Capacity", "Mass Release Drip Ratio",
          "Snow Interception Eff", "Height", "Overstory Monthly LAI", "Understory Monthly LAI",
          "Overstory Monthly Alb", "Understory Monthly Alb", "Overstory Root Fraction",
          "Understory Root Fraction", "Maximum Resistance", "Minimum Resistance",
          "Moisture Threshold", "Vapor Pressure Deficit", "Rpc", "Monthly Light Extinction",
          "Canopy View Adj Factor")


@pytest.mark.parametrize(("options", "empty", "missing"), [
    ({}, ["Radiation Attenuation", "Detention Fraction"], None),
    ({}, ["Diffuse Radiation Attenuation"], "DIFFUSE RADIATION ATTENUATION 1"),
    ({"Variable Light Transmittance": "FALSE"},
     ["Diffuse Radiation Attenuation", "Monthly Light Extinction", "Canopy View Adj Factor"],
     None),
    ({"Variable Light Transmittance": "FALSE"}, ["Radiation Attenuation"],
     "RADIATION ATTENUATION 1"),
    ({"Canopy radiation attenuation mode": "VARIABLE"}, [], "HEMI FRACT COVERAGE 1"),
])
def test_which_vegetation_entries_dhsvm_reads(options, empty, missing, case, dhsvm_bin,
                                              tmp_path):
    values = {("OPTIONS", key): text for key, text in options.items()}
    for key in empty:
        values |= veg(key, "")
    got = run_any(variant(case, tmp_path / "v", values=values), "pytest-veg-read", dhsvm_bin)
    if missing is None:
        assert got["exit_code"] == 0 and not got["problems"]
    else:
        assert got["exit_code"] == 51
        assert f"Key not found or invalid entry: {missing}" in got["log"]


def test_a_class_without_a_canopy_needs_no_canopy_entries(case, dhsvm_bin, tmp_path):
    values = {**veg("Overstory Present", "FALSE"), **veg("Understory Present", "FALSE")}
    for key in CANOPY:
        values |= veg(key, "")
    got = run_any(variant(case, tmp_path / "v", values=values), "pytest-veg-bare", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]


def test_dhsvm_needs_a_vegetation_type(case, dhsvm_bin, tmp_path):
    values = {("VEGETATION", "Number of Vegetation Types"): "0"}
    got = run_any(variant(case, tmp_path / "v", values=values), "pytest-veg-entry", dhsvm_bin)
    assert got["exit_code"] == 8 and "No types defined in file" in got["log"]


@pytest.mark.parametrize(("key", "text"), [
    ("Fractional Coverage", "0"),
    ("Aerodynamic Attenuation", "0"),
    ("Minimum Resistance", "0 0"),
    ("Rpc", "0 0"),
    ("Root Zone Depths", ".06 0 .34"),
    ("Number of Root Zones", "0"),
    ("Overstory Monthly LAI", monthly(math.nan)),
    ("Overstory Root Fraction", ".2 nan .4"),
])
def test_vegetation_values_that_end_in_nan(key, text, case, dhsvm_bin, tmp_path):
    got = run_any(variant(case, tmp_path / "v", values=veg(key, text)), "pytest-veg-nan",
                  dhsvm_bin)
    assert ends_in_nan(got), got["log"][-500:]


def test_cover_in_percent(case, baseline, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "cover-in-percent", tmp_path / "mut")
    got = run_any(mutated, "pytest-cover", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    trees = basin_total(got, "ActTransp.Story0")
    assert trees > 50 * basin_total(short_baseline, "ActTransp.Story0")
    # the water balance shows it after five days
    longer = run_any(mutated, "pytest-cover5", dhsvm_bin, end=END)
    assert abs(longer["mass_error_mm"]) > 100 * abs(baseline["mass_error_mm"])


def test_a_vapour_pressure_deficit_in_kpa_stops_transpiration(case, short_baseline, dhsvm_bin,
                                                             tmp_path):
    mutated, _ = mutate_case(case, "vpd-in-kpa", tmp_path / "mut")
    got = run_any(mutated, "pytest-vpd", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert basin_total(short_baseline, *TRANSPIRATION) > 2  # mm in two days
    assert basin_total(got, *TRANSPIRATION) < 0.01


def test_resistances_in_the_wrong_order_go_unnoticed(case, short_baseline, dhsvm_bin, tmp_path):
    low, high = (case.config.get("VEGETATION", f"{k} Resistance 1") for k in ("Minimum",
                                                                             "Maximum"))
    values = {**veg("Minimum Resistance", high), **veg("Maximum Resistance", low)}
    got = run_any(variant(case, tmp_path / "v", values=values), "pytest-resist", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert basin_total(got, *TRANSPIRATION) < 0.6 * basin_total(short_baseline, *TRANSPIRATION)


SEASON = monthly(1.4, 1.4, 1.75, 2.8, 3.85, 3.85, 3.85, 3.85, 3.5, 2.45, 1.75, 1.4)


def test_a_leaf_area_from_october_goes_unnoticed(case, dhsvm_bin, tmp_path):
    # Chiwawa's leaf area is the same in every month, so give it a season first
    season = variant(case, tmp_path / "season", values={
        **veg("Overstory Monthly LAI", SEASON), **veg("Understory Monthly LAI", SEASON)})
    right = run_any(season, "pytest-season", dhsvm_bin)
    mutated, _ = mutate_case(DhsvmCase(season, case.workdir), "lai-from-october",
                             tmp_path / "mut")
    got = run_any(mutated, "pytest-season-oct", dhsvm_bin)
    assert got["exit_code"] == right["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == right["warning_lines"]
    # October has the leaf area of July: more transpiration
    assert basin_total(got, *TRANSPIRATION) > 1.02 * basin_total(right, *TRANSPIRATION)


def test_an_understory_without_leaves_keeps_the_soil_from_evaporating(case, short_baseline,
                                                                      dhsvm_bin, tmp_path):
    bare = run_any(variant(case, tmp_path / "v", values=veg("Understory Monthly LAI",
                                                            monthly(0))),
                   "pytest-leafless", dhsvm_bin)
    assert bare["exit_code"] == 0 and not bare["problems"]
    assert basin_total(bare, "ActTransp.Story1", "SoilEvap") < 1e-9
    assert basin_total(short_baseline, "ActTransp.Story1") > 2  # mm in two days


def test_root_fractions_scale_the_transpiration(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "cumulative-root-fractions", tmp_path / "mut")
    got = run_any(mutated, "pytest-roots", dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    right = basin_total(short_baseline, *TRANSPIRATION)
    assert basin_total(got, *TRANSPIRATION) > 2 * right  # the fractions add up to 1.8 and 2.4
    values = {**veg("Overstory Root Fraction", ".1 .2 .2"),
              **veg("Understory Root Fraction", ".2 .3 0")}
    half = run_any(variant(case, tmp_path / "v", values=values), "pytest-roots05", dhsvm_bin)
    assert basin_total(half, *TRANSPIRATION) == pytest.approx(right / 2, rel=0.1)


def test_a_class_called_glacier_gets_five_metres_of_snow(case, short_baseline, dhsvm_bin,
                                                         tmp_path):
    mutated, _ = mutate_case(case, "glacier-class", tmp_path / "mut")
    got = run_any(mutated, "pytest-glacier", dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert got["log"].count("resetting glacier swe") > 0.9 * case.mask.sum()
    assert got["mass_error_mm"] > 4000
    other = run_any(variant(case, tmp_path / "v", values=veg("Vegetation Description",
                                                             "Perennial Ice/Snow")),
                    "pytest-ice", dhsvm_bin)
    assert other["outputs"] == short_baseline["outputs"]


def impervious(case: DhsvmCase, out_dir: Path, records: np.ndarray, fraction: str) -> Path:
    """Chiwawa with impervious area and a routing file."""
    out_dir.mkdir()
    np.savetxt(out_dir / "routing.txt", records, fmt="%d")
    path = variant(case, out_dir, values=veg("Impervious Fraction", fraction))
    text = path.read_text(encoding="latin-1")
    anchor = "Number of Vegetation Types"
    assert text.count(anchor) == 1
    path.write_text(text.replace(
        anchor, f"Impervious Surface Routing File = {out_dir / 'routing.txt'}\n{anchor}"),
        encoding="latin-1")
    return path


@pytest.fixture(scope="module")
def pnnl_routing(chiwawa) -> np.ndarray:
    """The routing file that PNNL ships with Chiwawa, although the case does not use it."""
    path = chiwawa / "TestCase" / "Chiwawa" / "input" / "surface.routing.txt"
    return np.loadtxt(path, dtype=int)


def test_impervious_area_sends_its_runoff_to_channels(case, pnnl_routing, short_baseline,
                                                      dhsvm_bin, tmp_path):
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    got = run_any(impervious(case, tmp_path / "a", pnnl_routing, "0.05"), "pytest-paved",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] > 1.03 * q0
    here = pnnl_routing.copy()
    here[:, 2:] = here[:, :2]  # every cell keeps its own runoff
    got = run_any(impervious(case, tmp_path / "b", here, "0.05"), "pytest-paved-here",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] < q0
    lost = pnnl_routing.copy()
    assert not case.mask[0, 0]
    lost[:, 2:] = 0  # to a cell outside the basin
    got = run_any(impervious(case, tmp_path / "c", lost, "0.05"), "pytest-paved-lost",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and got["mass_error_mm"] < -5


@pytest.mark.parametrize(("change", "status", "message"), [
    (lambda r: r[:-1], 63, "Ran out of data in surface routing file"),
    (lambda r: r[[1, 0, *range(2, len(r))]], 64, "Row column mismatch in surface routing file"),
    (lambda r: r[:, [1, 0, 2, 3]], 64, "Row column mismatch in surface routing file"),
])
def test_dhsvm_stops_on_the_routing_file(change, status, message, case, pnnl_routing, dhsvm_bin,
                                         tmp_path):
    path = impervious(case, tmp_path / "v", change(pnnl_routing), "0.05")
    got = run_any(path, "pytest-paved-file", dhsvm_bin)
    assert got["exit_code"] == status and message in got["log"]
    (tmp_path / "v" / "routing.txt").unlink()
    got = run_any(path, "pytest-paved-none", dhsvm_bin)
    assert got["exit_code"] == 3 and "This file was not found" in got["log"]


def test_an_impervious_fraction_in_percent(case, pnnl_routing, short_baseline, dhsvm_bin,
                                           tmp_path):
    got = run_any(impervious(case, tmp_path / "v", pnnl_routing, "5"), "pytest-paved5",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and "END OF MODEL RUN" in got["log"]
    q0 = short_baseline["mean_flow_m3_per_step"]["Chiwawa"]
    assert got["mean_flow_m3_per_step"]["Chiwawa"] > 1000 * q0


def test_a_canopy_above_the_reference_height(case, short_baseline, dhsvm_bin, tmp_path):
    mutated, _ = mutate_case(case, "canopy-height-cm", tmp_path / "mut")
    assert ends_in_nan(run_any(mutated, "pytest-height-cm", dhsvm_bin))

    def trees_of_20_m(reference: str) -> dict:
        values = {**veg("Height", "20 0.5"), ("CONSTANTS", "Reference Height"): reference}
        return run_any(variant(case, tmp_path / reference, values=values), "pytest-reference",
                       dhsvm_bin)

    assert ends_in_nan(trees_of_20_m("10"))  # as when the wind is given for 10 m
    right, inside, negative = (trees_of_20_m(z) for z in ("75", "18", "15"))
    for got in (right, inside, negative):
        assert got["exit_code"] == 0 and not got["problems"]
        assert got["warning_lines"] == short_baseline["warning_lines"]
    assert basin_total(right, "TotalET") == pytest.approx(basin_total(inside, "TotalET"),
                                                          rel=0.05)
    assert basin_total(negative, "TotalET") < 0.1 * basin_total(right, "TotalET")
    assert basin_total(negative, "ActTransp.Story1") < 0  # below 0.76 x 20 m


def test_an_understory_of_height_0_transpires_too_much(case, short_baseline, dhsvm_bin,
                                                      tmp_path):
    got = run_any(variant(case, tmp_path / "v", values=veg("Height", "2.5 0")), "pytest-flat",
                  dhsvm_bin)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == short_baseline["warning_lines"]
    assert (basin_total(got, "ActTransp.Story1")
            > 1.2 * basin_total(short_baseline, "ActTransp.Story1"))


# ====================================================================================
# Five days: where the water stands that reaches no channel (NET-014).
# ====================================================================================
DEM = ("TERRAIN", "DEM File")


@pytest.fixture(scope="module")
def dhsvm_directions(dhsvm_bin, tmp_path_factory):
    """DHSVM's own function for the flow directions, as a program: returns for a DEM and a mask
    the share that each neighbour takes, (rows, columns, neighbours)."""
    source = dhsvm_bin.resolve().parents[1] / "src" / "DHSVM" / "sourcecode"
    compiler = shutil.which("cc") or shutil.which("gcc")
    if not (source / "SlopeAspect.c").is_file() or compiler is None:
        _missing("DHSVM's source beside its executable (scripts/build_dhsvm.sh) or a C compiler")
    tmp = tmp_path_factory.mktemp("directions")
    program = tmp / "directions"
    subprocess.run([compiler, "-O3", "-w", f"-I{source}", "-o", str(program),
                    str(REPO / "tests" / "dhsvm_directions.c"),
                    *(str(source / f"{name}.c") for name in ("SlopeAspect", "globals",
                                                             "ReportError", "equal")), "-lm"],
                   check=True, capture_output=True, text=True)

    def run(dem, mask_values, outside, cellsize, neighbours):
        dem.astype("<f4").tofile(tmp / "dem")
        mask_values.astype("u1").tofile(tmp / "mask")
        subprocess.run([str(program), str(tmp / "dem"), str(tmp / "mask"),
                        *map(str, dem.shape), repr(float(cellsize)), str(neighbours),
                        str(outside), str(tmp / "out")], check=True, stdout=subprocess.DEVNULL)
        numbers = np.fromfile(tmp / "out", dtype="<i4").reshape(*dem.shape, 9)
        total = numbers[..., 8:]
        return np.divide(numbers[..., :neighbours], total,
                         out=np.zeros((*dem.shape, neighbours)), where=total > 0)
    return run


@pytest.mark.parametrize("neighbours", [4, 8])
def test_flow_directions_are_those_of_dhsvm(neighbours, case, dhsvm_directions):
    """In every cell, on Chiwawa and on random DEMs: rough ones, whole metres with flats and
    ties, rises around 0.001, cells at sea level, and a mask that holds 255 outside."""
    steps = {4: FOUR, 8: EIGHT}[neighbours]

    def compare(dem, mask_values, outside, cellsize):
        ours = flow_directions(dem, mask_values, outside, cellsize, neighbours)
        theirs = dhsvm_directions(dem, mask_values, outside, cellsize, neighbours)
        assert (np.abs(theirs[ours.cells[:, 0], ours.cells[:, 1]] - ours.share) < 1e-12).all()
        return len(ours.cells)

    assert compare(case.dem, case.mask_values, 0, 90.0) == 55046
    rng = np.random.default_rng(5)
    compared = 0
    for k in range(240):
        shape = rows, cols = tuple(rng.integers(4, 26, 2))
        dem = rng.random(shape) * (300, 6, 0.3, 40)[k % 4]
        if k % 4 in (1, 3):
            dem = np.round(dem) - (20 if k % 4 == 3 else 0)
        elif k % 4 == 2:
            dem += 1000 + 0.02 * np.add.outer(np.arange(rows), np.arange(cols))
        basin = rng.random(shape) < (1, 0.9, 0.75)[k % 3]
        # DHSVM writes outside its array for a basin cell without a neighbour in the basin
        around = np.pad(basin, 1)
        near = sum(around[1 + r:1 + r + rows, 1 + c:1 + c + cols] for r, c in steps.tolist())
        basin &= near > 0
        near = sum(np.pad(basin, 1)[1 + r:1 + r + rows, 1 + c:1 + c + cols]
                   for r, c in steps.tolist())
        if (basin & (near == 0)).any() or not basin.any():
            continue
        outside = (0, 0, 255)[k // 4 % 3]
        compared += compare(dem, np.where(basin, 1, outside).astype("u1"), outside,
                            float(rng.choice([10, 28.15774, 30, 90])))
    assert compared > 20_000


def with_state(input_path: Path, workdir: Path, out_dir: Path) -> Path:
    """The same setup, with the model state written after five days."""
    return variant(DhsvmCase(input_path, workdir), out_dir, values={
        ("OUTPUT", "Number of Model States"): "1", ("OUTPUT", "State Date 1"): END})


def water_on_the_ground(got: dict, case: DhsvmCase) -> np.ndarray:
    """The last data set of the soil state: surface water in m, in the cells of the basin."""
    [data] = [b for name, b in got["outputs"].items() if name.startswith("Soil.State.10.06")]
    maps = np.frombuffer(data, dtype="<f4").reshape(-1, case.grid.nrows, case.grid.ncols)
    return maps[-1][case.mask]


def cells_of_dead_ends(case: DhsvmCase) -> np.ndarray:
    channel = np.zeros(case.mask.shape, dtype=bool)
    channel[case.stream_map.row, case.stream_map.col] = True
    ways = flow_directions(case.dem, case.mask_values, case.outside_basin_value,
                           case.grid.cellsize, case.routing_neighbours)
    found = np.zeros(len(ways.cells), dtype=bool)
    for end in dead_ends(ways, channel[case.mask]):
        found[end.cells] = True
    return found


@pytest.fixture(scope="module")
def five_days(case, chiwawa_input, chiwawa_workdir, dhsvm_bin, tmp_path_factory):
    path = with_state(chiwawa_input, chiwawa_workdir, tmp_path_factory.mktemp("five"))
    got = run_any(path, "pytest-five-days", dhsvm_bin, end=END)
    assert got["exit_code"] == 0 and not got["problems"]
    return got


def outlet_flow(got: dict) -> float:
    return got["mean_flow_m3_per_step"]["Chiwawa"] / (3 * 3600)


def test_water_stands_in_the_dead_ends(case, five_days, chiwawa_workdir, dhsvm_bin, tmp_path):
    """The case starts with 57.9 mm of water on the ground, in the dead ends of four routing
    neighbours (tests/test_chiwawa.py). With the eight of its INPUT most of that runs off in
    five days; what stays is in dead ends of eight neighbours. With four it stays in place."""
    after = water_on_the_ground(five_days, case)
    assert 1000 * after.mean() == pytest.approx(4.9, abs=0.1)
    assert (after > 0.1).sum() == 2 and cells_of_dead_ends(case)[after > 0.1].all()
    assert after.max() > 180
    assert outlet_flow(five_days) == pytest.approx(55.9, abs=0.1)

    path = case.config.with_value("OPTIONS", "Routing Neighbors", "4").write(tmp_path / "INPUT")
    four = DhsvmCase(path, chiwawa_workdir)
    got = run_any(with_state(path, chiwawa_workdir, tmp_path / "v"), "pytest-four-neighbours",
                  dhsvm_bin, end=END)
    assert got["exit_code"] == 0 and got["warning_lines"] == five_days["warning_lines"]
    after = water_on_the_ground(got, case)
    assert 1000 * after.mean() == pytest.approx(57.8, abs=0.1)
    assert ((after > 0.1) == cells_of_dead_ends(four)).all()
    assert outlet_flow(got) == pytest.approx(1.33, abs=0.05)


def test_a_pit_keeps_its_water(case, five_days, chiwawa_workdir, dhsvm_bin, tmp_path):
    """A hole of 10 m where the water of the first days runs off."""
    mutated, _ = mutate_case(case, "pit-in-dem", tmp_path / "mut", {"row": 314, "column": 188})
    pit = DhsvmCase(mutated, chiwawa_workdir)
    got = run_any(with_state(mutated, chiwawa_workdir, tmp_path / "v"), "pytest-pit", dhsvm_bin,
                  end=END)
    assert got["exit_code"] == 0 and not got["problems"]
    assert got["warning_lines"] == five_days["warning_lines"]
    assert abs(got["mass_error_mm"]) < 0.05
    assert outlet_flow(got) == pytest.approx(0.64 * outlet_flow(five_days), rel=0.02)
    after = water_on_the_ground(got, case)
    row, col = case.mask.nonzero()
    hole = (np.abs(row - 314) <= 1) & (np.abs(col - 188) <= 1)
    assert after[hole].max() > 800 and cells_of_dead_ends(pit)[after > 0.1].all()


def test_every_mutation_has_a_dhsvm_experiment():
    runs = {"reverse-network", "jump", "force-wire",
            "cut-main-stem",  # these four: test_dhsvm_runs_mutants_without_complaint
            "negative-outlet",  # Chiwawa as shipped: test_negative_outlet_is_read_as_segment_1
            "cycle", "zero-length-record", "placeholder-classes", "float64-dem",
            "wide-channel", "nodata-soil", "state-extra-layer", "output-no-slash",
            "porosity-at-field-capacity", "soil-table-units", "extra-soil-layer",
            "missing-soil-layer", "nan-soil-depth", "soil-depth-cm", "deep-cut",
            "cover-in-percent", "vpd-in-kpa", "lai-from-october", "cumulative-root-fractions",
            "glacier-class", "canopy-height-cm", "pit-in-dem"}
    assert (runs | set(STOPS) | FORCING_MUTATIONS | INPUT_MUTATIONS | STATE_MUTATIONS
            | LAWLER_MUTATIONS == set(MUTATIONS))


# ====================================================================================
# A map without effect (DHSVM-CFG-003) and roads (DHSVM-CFG-004)
# ====================================================================================
def test_sky_view_map_has_no_effect(case, short_baseline, dhsvm_bin, tmp_path):
    """With MM5 = FALSE, InitMetMaps reads the sky view map and then resets the sky view
    factor of every cell to 1.0 (InitMetMaps.c:73-86), although MakeLocalMetData.c:215
    would scale the diffuse radiation with it."""
    assert case.flag("Shading") and not case.flag("MM5")
    entry = ("OPTIONS", "Skyview data path")
    sky = np.fromfile(case.path(*entry), dtype="<f4")
    assert sky.min() < 0.6 and sky.max() == 1.0  # the map does hold a real sky view field
    flat = np.full_like(sky, 0.2).tobytes()
    got = run_any(variant(case, tmp_path / "v", {entry: flat}), "pytest-skyview", dhsvm_bin)
    assert got["exit_code"] == 0 and got["outputs"] == short_baseline["outputs"]


def test_road_network_cannot_be_read(case, dhsvm_bin, tmp_path):
    """InitChannel stores the result of a comparison instead of the road class list
    (DHSVMChannel.c:107-108), so every road segment fails its class lookup."""
    d = tmp_path / "road"
    d.mkdir()
    free = case.mask.copy()
    free[case.stream_map.row, case.stream_map.col] = False
    row, col = (int(v) for v in np.argwhere(free)[0])
    (d / "road.class.dat").write_text("1 5.0 0.5 0.02 0.0 OUTSLOPED\n")
    (d / "road.network.dat").write_text("1 1 0.05 90.0 1 0\n")
    (d / "road.map.dat").write_text(f"{col} {row} 1 90.0 0.5 5.0 0.0\n")
    anchor = "Riparian Veg File    = NA"
    text = case.config.text
    assert anchor in text
    (d / "INPUT").write_text(text.replace(
        anchor, f"{anchor}\nRoad Map File = {d / 'road.map.dat'}\n"
                f"Road Network File = {d / 'road.network.dat'}\n"
                f"Road Class File = {d / 'road.class.dat'}"))
    got = run_any(d / "INPUT", "pytest-road", dhsvm_bin)
    assert got["exit_code"] == 5
    assert "road.network.dat: segment 1: channel class 1 not found" in got["log"]
    assert "road.class.dat" not in got["log"].split("Reading Road data")[1]  # classes read fine
