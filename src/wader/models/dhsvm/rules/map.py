"""Binary map rules (DHSVM-MAP-*).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

import numpy as np

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    NotApplicable,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.maps import MapSpec, expected_maps, unchecked_inputs

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
CAP = 20  # cells listed per finding

# ------------------------------------------------------------------ MAP-001
MAP_001 = RuleInfo(
    id="DHSVM-MAP-001",
    title="Binary maps hold exactly the data DHSVM reads",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "Every binary map that the setup makes DHSVM read must exist and hold rows x "
        "columns x data sets values of the map's number type. DHSVM stops on a missing or "
        "short file (L0); for the monthly shading files it does so only when the run "
        "reaches that month. It does not notice a file that is too long: it reads the "
        "leading bytes, so a map written with another number type, grid size or number of "
        "data sets is read as different numbers (L1). The maps covered are the DEM, the "
        "basin mask, the soil and vegetation maps, the canopy gap map, snow parameter and "
        "precipitation multiplier maps, the travel times of a unit hydrograph, the sky view map "
        "and the shading maps; format BIN only."
    ),
    evidence=(
        Evidence(
            "Read2DMatrixBin opens the file (failure is error 3), seeks to NY x NX x size x "
            "data set number, reads NY x NX values of the variable's number type and stops "
            "with error 2 if it gets fewer. Nothing looks at bytes after the data read.",
            Status.VERIFIED_SOURCE,
            SRC + "FileIOBin.c:77-99; Files.c:38-52; SizeOfNT.c:39-69",
        ),
        Evidence(
            "Which maps are read, with which number type and how many data sets: see the "
            "source location given with each map (wader.models.dhsvm.maps). Maps are stored "
            "row by row from north to south, each row from west to east.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTerrainMaps.c:88-847; InitMetMaps.c:54-74, 425-474; "
                  "InitNewMonth.c:90-112; InitConstants.c:593-742; VarID.c:49-280; "
                  "InitFileIO.c:62-66",
        ),
        Evidence(
            "Chiwawa with its DEM cut to half stops with 'Error while reading file' and exit "
            "status 2; with a DEM path that does not exist it stops with 'Cannot open file' "
            "and exit status 3. With the DEM written as 8-byte floats (twice the size) DHSVM "
            "reports no read error, initializes, and stops at the first time step with error "
            "47 ('Table index out of bounds'), which does not name the DEM.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_dhsvm_stops_on_mutant[truncate-map], "
            "::test_dhsvm_stops_on_a_missing_map, "
            "::test_float64_dem_is_read_without_a_read_error (2026-11-10)",
        ),
        Evidence(
            "The Chiwawa case ships CanopyGap.bin with 1 byte per cell, while DHSVM reads the "
            "canopy gap map as 4-byte floats. The shipped INPUT has Canopy Gapping = FALSE "
            "and never reads the file; with Canopy Gapping = TRUE DHSVM stops with error 2. The "
            "Lawler case, which has a gap, ships that map with 4 bytes for each cell.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_chiwawa_canopy_gap_map_is_too_short (2026-11-10); "
            "tests/test_lawler.py::test_the_setups_as_distributed (2026-12-27)",
        ),
    ),
    mutations=("truncate-map", "float64-dem"),
)


def _too_long_hint(spec: MapSpec, size: int, nrows: int, ncols: int) -> str:
    layer = spec.layer_bytes(nrows, ncols)
    if size % layer:
        return "the file was probably written for another grid size or number type"
    held = size // layer
    hint = f"the file holds {held} data sets of that size where DHSVM reads {spec.layers}"
    if spec.dtype.kind == "f" and held == 2 * spec.layers:
        hint += ", or its values are 8-byte floats"
    return hint


@register(MODEL, MAP_001)
def check_map_001(case: DhsvmCase, params: dict) -> CheckOutput:
    g = case.grid
    specs = expected_maps(case)
    findings: list[Finding] = []
    files = []
    counts = {"missing": 0, "too_short": 0, "too_long": 0}
    for spec in specs:
        expected = spec.expected_bytes(g.nrows, g.ncols)
        where = {"map": spec.label, "path": str(spec.path),
                 "entry": f"[{spec.entry[0]}] {spec.entry[1]}"}
        name = f"{spec.label} ({spec.path.name})"
        size = spec.path.stat().st_size if spec.path.is_file() else None
        files.append({**where, "number_type": spec.dtype.name, "data_sets": spec.layers,
                      "expected_bytes": expected, "bytes": size, "read": spec.when,
                      "source": spec.source})
        values = {"bytes": size, "expected_bytes": expected}
        if size is None:
            counts["missing"] += 1
            findings.append(Finding(
                MAP_001.id, Severity.ERROR,
                f"{name}: no such file ({spec.path}); DHSVM stops {spec.when} ('Cannot open "
                "file', exit 3)", where=where, values=values, level="L0"))
        elif size < expected:
            counts["too_short"] += 1
            findings.append(Finding(
                MAP_001.id, Severity.ERROR,
                f"{name}: {size} bytes, but DHSVM reads {spec.reads(g.nrows, g.ncols)}; it "
                f"stops {spec.when} ('Error while reading file', exit 2)",
                where=where, values=values, level="L0"))
        elif size > expected:
            counts["too_long"] += 1
            findings.append(Finding(
                MAP_001.id, Severity.ERROR,
                f"{name}: {size} bytes, but DHSVM reads only the first "
                f"{spec.reads(g.nrows, g.ncols)} and ignores the rest without a message; "
                f"{_too_long_hint(spec, size, g.nrows, g.ncols)}",
                where=where, values=values, level="L1"))
    skipped = unchecked_inputs(case)
    if skipped:
        findings.append(Finding(MAP_001.id, Severity.INFO,
                                "not checked by this rule: " + "; ".join(skipped)))
    bad = sum(counts.values())
    summary = f"{len(specs)} map files" + (
        " have the size DHSVM reads" if not bad else
        f": {counts['missing']} missing, {counts['too_short']} too short, "
        f"{counts['too_long']} too long")
    return CheckOutput(summary=summary, findings=findings,
                       metrics={"files": files, **counts})


# ------------------------------------------------------------------ MAP-002
MAP_002 = RuleInfo(
    id="DHSVM-MAP-002",
    title="Every cell of the grid has a class of the vegetation and the soil table",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "The vegetation and soil maps hold class numbers, which DHSVM uses as positions in "
        "the tables of the INPUT file: 1 to Number of Vegetation Types, and 1 to Number of "
        "Soil Types. In a basin cell any other number stops DHSVM at start-up (L0). Outside "
        "the basin the numbers matter too, because DHSVM looks up the class of every cell of "
        "the grid without looking at the mask. A soil class above the number of types stops "
        "it (L0). For every other number that is not a class it reads memory that is not "
        "part of the table (L1). For vegetation that memory gives the number of canopy "
        "layers to make room for, so the run usually stops for lack of memory, and its "
        "message names neither the map nor a cell. For soil class 0 it gives a conductivity "
        "that no basin cell uses, so that is a warning. A map that holds 0 where it has no "
        "data, as after clipping it to the basin, has this defect."
    ),
    evidence=(
        Evidence(
            "InitVegMap makes room for the canopy arrays (fractional cover, leaf area index, "
            "interception capacity) of every cell of the grid, inside the basin or not. Their "
            "length is VType[class - 1].NVegLayers. It tests no class value.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTerrainMaps.c:577-595, 613-658, 664-690, 701-711, 771-781, 803-812",
        ),
        Evidence(
            "InitSoilMap stops with error 32 if any cell of the grid has a soil class above "
            "the number of soil types. It does not test for 0. It then copies the lateral "
            "conductivity SType[class - 1].KsLat to every cell of the grid; with a lateral "
            "conductivity map, only to cells where that map is not above 0. The subsurface "
            "flow uses it in basin cells only.",
            Status.VERIFIED_SOURCE,
            SRC + "InitTerrainMaps.c:230-246, 282-323; ReportError.c:55; "
                  "RouteSubSurface.c:173-175, 203, 233, 280",
        ),
        Evidence(
            "CheckOut stops at the first basin cell whose vegetation or soil class is below 1 "
            "or above the number of classes ('veg value N out of range', 'soil value N out of "
            "range', exit(-1)). It runs after the maps have been used as above, and before "
            "the network and the forcing are read.",
            Status.VERIFIED_SOURCE,
            SRC + "CheckOut.c:43-61; MainDHSVM.c:157-170",
        ),
        Evidence(
            "Chiwawa has one vegetation class. With class 0 in the cells outside the basin, "
            "DHSVM takes 1,035,489,772 for their number of canopy layers and stops with "
            "'Cannot allocate enough memory in function: InitVegMap' and exit status 1; the "
            "same happens with class 0 in nine basin cells. The experiments limit DHSVM's "
            "memory to 2 GB. Without a limit the kernel killed two of three such runs after "
            "they had used up the machine's 8 GB. With class 2 the result depends on the "
            "memory behind the table: outside the basin the run went on and gave the same "
            "output, in nine basin cells it stops with 'veg value 2 out of range' and exit "
            "status 255.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_dhsvm_stops_on_mutant[nodata-veg], "
            "[unknown-veg-class], ::test_vegetation_classes_that_are_not_in_the_table "
            "(2026-12-26)",
        ),
        Evidence(
            "Chiwawa has one soil class. With class 0 outside the basin every output file of "
            "a two-day run is the same as before; in nine basin cells class 0 stops DHSVM "
            "with 'soil value 0 out of range' and exit status 255. Class 2 stops it with "
            "'Unknown soil type in file' and exit status 32, inside and outside the basin.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_soil_class_0_outside_the_basin_changes_nothing, "
            "::test_soil_classes_that_are_not_in_the_table, "
            "::test_dhsvm_stops_on_mutant[unknown-soil-class] (2026-12-26)",
        ),
    ),
    mutations=("nodata-veg", "nodata-soil", "unknown-veg-class", "unknown-soil-class"),
)


def _defined(n_types: int) -> str:
    return "class 1 only" if n_types == 1 else f"classes 1 to {n_types}"


@register(MODEL, MAP_002)
def check_map_002(case: DhsvmCase, params: dict) -> CheckOutput:
    basin = case.mask
    findings: list[Finding] = []

    def report(kind: str, classes: np.ndarray, n_types: int, bad: np.ndarray, where: str,
               severity: Severity, level: str, dhsvm: str) -> None:
        cells = np.argwhere(bad)  # in DHSVM's scan order
        if not len(cells):
            return
        values = [int(v) for v in np.flatnonzero(np.bincount(classes[bad]))]
        row, col = (int(v) for v in cells[0])
        findings.append(Finding(
            MAP_002.id, severity,
            f"{len(cells)} {where} have a {kind} class that is not in the {kind} table, which "
            f"defines {_defined(n_types)} (values {values[:CAP]}; first at row {row}, column "
            f"{col}); {dhsvm}",
            where={"map": kind, "n_cells": len(cells),
                   "cells": [[int(r), int(c)] for r, c in cells[:CAP]]},
            values={"classes": values[:CAP], "classes_in_table": n_types}, level=level))

    metrics: dict = {}
    for kind, section, key, classes, n_types in (
        ("vegetation", "VEGETATION", "Number of Vegetation Types", case.veg_type,
         case.n_veg_types),
        ("soil", "SOILS", "Number of Soil Types", case.soil_type, case.n_soil_types),
    ):
        inside = np.bincount(classes[basin], minlength=256)
        outside = np.bincount(classes[~basin], minlength=256)
        known = np.zeros(256, dtype=bool)
        known[1:max(n_types, 0) + 1] = True
        metrics[kind] = {
            "classes_in_table": n_types,
            "basin_cells_by_class": {int(v): int(inside[v]) for v in np.flatnonzero(inside)},
            "other_cells_by_class": {int(v): int(outside[v]) for v in np.flatnonzero(outside)},
            "unknown_basin_cells": int(inside[~known].sum()),
            "unknown_other_cells": int(outside[~known].sum()),
        }
        if n_types < 1:
            findings.append(Finding(
                MAP_002.id, Severity.ERROR,
                f"[{section}] {key} = {n_types}: the {kind} table has no classes; DHSVM stops "
                "before it reads the maps", where={"map": kind},
                values={"classes_in_table": n_types}, level="L0"))
            continue
        unknown = ~known[classes]
        if kind == "vegetation":
            report(kind, classes, n_types, unknown & basin, "basin cells", Severity.ERROR, "L0",
                   "DHSVM stops at start-up ('veg value N out of range', exit 255, unless it "
                   "runs out of memory first)")
            report(kind, classes, n_types, unknown & ~basin, "cells outside the basin",
                   Severity.ERROR, "L1",
                   "DHSVM makes room for the canopy arrays of every cell of the grid and reads "
                   "their size for these cells from memory outside the table, so it usually "
                   "stops for lack of memory ('Cannot allocate enough memory in function: "
                   "InitVegMap', exit 1)")
        else:
            above = classes > n_types
            n_in = int((above & basin).sum())
            report(kind, classes, n_types, above, f"cells of the grid ({n_in} in the basin)",
                   Severity.ERROR, "L0", "DHSVM stops when it reads the map ('Unknown soil "
                   "type in file', exit 32)")
            zero = unknown & ~above
            report(kind, classes, n_types, zero & basin, "basin cells", Severity.ERROR, "L0",
                   "DHSVM stops at start-up ('soil value 0 out of range', exit 255)")
            report(kind, classes, n_types, zero & ~basin, "cells outside the basin",
                   Severity.WARNING, "L1",
                   "DHSVM copies a conductivity to every cell of the grid and reads the one of "
                   "these cells from memory outside the table; no basin cell uses it")

    n_bad = {k: (m["unknown_basin_cells"], m["unknown_other_cells"])
             for k, m in metrics.items()}
    if findings:
        summary = "; ".join(f"{k}: {a} basin cells and {b} cells outside the basin have no "
                            "class of the table" for k, (a, b) in n_bad.items() if a or b)
    else:
        summary = (f"all {basin.size} cells of the grid have a vegetation class of the table "
                   f"({_defined(case.n_veg_types)}) and a soil class of the table "
                   f"({_defined(case.n_soil_types)})")
    return CheckOutput(summary=summary, findings=findings, metrics=metrics)


# ------------------------------------------------------------------ MAP-003
MAP_003 = RuleInfo(
    id="DHSVM-MAP-003",
    title="The soil is deeper than the root zones in every basin cell",
    level="L0",
    severity=Severity.ERROR,
    rationale=(
        "In every cell inside the basin the soil depth must be greater than the total root "
        "depth of the cell's vegetation class, which is the sum of the class's root zone "
        "depths. The root zones are the upper soil layers, and the layer below them is as "
        "thick as what is left of the soil depth, so that must be more than nothing. DHSVM "
        "tests this before it reads the stream network or the forcing and stops at the "
        "first cell that fails. A cell whose vegetation class is not in the vegetation "
        "table has no root depth to compare with; DHSVM-MAP-002 reports such cells. A depth "
        "of NaN passes DHSVM's test; DHSVM-SOIL-003 reports it."
    ),
    evidence=(
        Evidence(
            "CheckOut adds up the root zone depths of each vegetation class in single "
            "precision (VType.TotalDepth), then visits the basin cells row by row and, at the "
            "first one whose soil depth is not greater than the total root depth of its "
            "class, prints the class, the cell and both depths and calls exit(-1). It runs "
            "after the terrain, soil and vegetation maps are read and before the network and "
            "the forcing. The layer below the root zones gets the soil depth minus the total "
            "root depth as its thickness.",
            Status.VERIFIED_SOURCE,
            SRC + "CheckOut.c:81-84, 136-148; InitTables.c:377-378, 583-585; "
                  "MainDHSVM.c:157-163; AdjustStorage.c:55-73",
        ),
        Evidence(
            "Chiwawa has one vegetation class with root zones of 0.06, 0.13 and 0.21 m. With "
            "the soil depth of nine basin cells set to their single-precision sum, DHSVM "
            "prints 'Soil depth is 0.400000, Root depth is 0.400000' for the first of them "
            "and exits with status 255. With those cells deeper by the smallest "
            "single-precision step, it runs to the end.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_dhsvm_stops_on_mutant[shallow-soil], "
            "::test_soil_one_step_deeper_than_the_roots_is_accepted (2026-11-11)",
        ),
    ),
    mutations=("shallow-soil",),
    params={"thin_layer_m": 0.05},
)


@register(MODEL, MAP_003)
def check_map_003(case: DhsvmCase, params: dict) -> CheckOutput:
    thin = float(params["thin_layer_m"])
    types = case.veg_types
    veg, depth, basin = case.veg_type, case.soil_depth, case.mask
    known = basin & (veg >= 1) & (veg <= len(types))
    n_unknown = int((basin & ~known).sum())
    if n_unknown and not known.any():
        raise NotApplicable("no basin cell has a class of the vegetation table (see "
                            "DHSVM-MAP-002), so there is no root depth to compare with")
    # both sides are single-precision values held in doubles, so <= is DHSVM's comparison
    totals = np.array([0.0] + [t.total_root_depth for t in types])
    total = totals[np.where(known, veg, 0)]
    failing = known & (depth <= total)

    findings: list[Finding] = []
    classes = []
    for t in types:
        here = known & (veg == t.index)
        if not here.any():
            continue
        classes.append({"class": t.index, "description": t.description,
                        "root_zone_depths_m": list(t.root_depths),
                        "total_root_depth_m": t.total_root_depth, "cells": int(here.sum())})
        cells = np.argwhere(failing & here)  # in DHSVM's scan order
        if not len(cells):
            continue
        row, col = (int(v) for v in cells[0])
        shallowest = float(depth[failing & here].min())
        name = f"vegetation class {t.index}" + (f" ({t.description})" if t.description else "")
        findings.append(Finding(
            MAP_003.id, Severity.ERROR,
            f"{len(cells)} basin cells of {name} have a soil depth that is not greater than "
            f"the class's total root depth of {t.total_root_depth:.6g} m (shallowest "
            f"{shallowest:.6g} m; first at row {row}, column {col}); DHSVM stops before it "
            "reads the network ('Soil depth is ..., Root depth is ...', exit 255)",
            where={"vegetation_class": t.index, "n_cells": len(cells),
                   "cells": [[int(r), int(c)] for r, c in cells[:CAP]]},
            values={"total_root_depth_m": t.total_root_depth, "min_soil_depth_m": shallowest},
        ))

    if n_unknown:
        findings.append(Finding(
            MAP_003.id, Severity.INFO,
            f"{n_unknown} basin cells were not tested: their vegetation class is not in the "
            "vegetation table (see DHSVM-MAP-002)", where={"n_cells": n_unknown}))

    has_depth = known & np.isfinite(depth)
    n_missing = int((known & ~has_depth & ~failing).sum())
    if n_missing:
        findings.append(Finding(
            MAP_003.id, Severity.INFO,
            f"{n_missing} basin cells have no soil depth to compare with (NaN or infinity; "
            "see DHSVM-SOIL-003)", where={"n_cells": n_missing}))

    n_known, n_failing = int(known.sum()), int(failing.sum())
    margins = (depth - total)[has_depth]
    n_thin = int(((margins > 0) & (margins < thin)).sum())
    metrics = {
        "basin_cells": int(basin.sum()), "tested_cells": n_known, "failing_cells": n_failing,
        "untested_cells": n_unknown,
        "min_margin_m": float(margins.min()) if margins.size else None,
        "cells_with_layer_below_roots_thinner_than_thin_layer_m": n_thin,
        "classes": classes,
    }
    if n_failing:
        summary = (f"{n_failing} of {n_known} basin cells have soil no deeper than their "
                   "root zones")
    else:
        summary = (f"{n_known} basin cell{'s' * (n_known != 1)}: the soil is deeper than the root "
                   f"zones everywhere (by at least {float(margins.min()):.3g} m)" if margins.size
                   else "no basin cell has a soil depth")
        if n_thin:
            summary += (f"; in {n_thin} cells the layer below the root zones is thinner than "
                        f"{thin:g} m")
    if n_unknown:
        summary += f"; {n_unknown} more could not be tested (see DHSVM-MAP-002)"
    if n_missing:
        summary += f"; {n_missing} have no soil depth (see DHSVM-SOIL-003)"
    return CheckOutput(summary=summary, findings=findings, metrics=metrics)
