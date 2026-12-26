"""How a channel fits into the grid cells that hold it (DHSVM-NET-012).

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

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
CAP = 20  # cells and segments listed per finding

# ------------------------------------------------------------------ NET-012
NET_012 = RuleInfo(
    id="DHSVM-NET-012",
    title="The channel is smaller than the cell that holds it",
    level="L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM takes the channel out of its cell: cut width times length, added up over the "
        "cell's stream map records, is area that the soil around the channel does not have. "
        "If the channel is as large as the cell or larger, that soil has an area of zero or "
        "less. A release build of DHSVM does not notice. It creates water, or gets NaN for "
        "the soil moisture if the two areas are equal, and exits with status 0; a build with "
        "assertions stops at start-up. Width formulas for large rivers lead to this on small "
        "cells. The remedy is a narrower channel in the stream map: in the runs below, "
        "channels limited to 90, 70 and 50% of the cell gave the same outflow. Records "
        "outside the basin mask do not count, because DHSVM never uses them (DHSVM-NET-007)."
    ),
    evidence=(
        Evidence(
            "ChannelCut sets the channel area of a cell to the length-weighted mean cut width "
            "times the total length of its stream map records, which is the sum of width x "
            "length.",
            Status.VERIFIED_SOURCE,
            SRC + "DHSVMChannel.c:278-295; channel_grid.c:440-471",
        ),
        Evidence(
            "In every soil layer above the channel bottom the share of the cell that is left "
            "is PercArea = 1 - Area / (DX x DY). An assert that Area is not above DX x DY is "
            "the only check, and a release build leaves asserts out. The unsaturated flow "
            "divides by PercArea and by the layer thickness multiplied with it. The surface "
            "water balance uses the same share for rain and infiltration, and gives the "
            "channel Area / (DX x DY) of the cell's rain.",
            Status.VERIFIED_SOURCE,
            SRC + "CutBankGeometry.c:99-118; AdjustStorage.c:67-76; UnsaturatedFlow.c:160, "
                  "180-218; MassEnergyBalance.c:466-468, 481, 492, 513",
        ),
        Evidence(
            "Chiwawa with a channel of 1.5 times the cell along the main stem runs to the end "
            "with exit status 0 and the same warnings. In two days the mass balance error "
            "grows from -0.02 to 32 mm and the outlet flow by 67%. With a channel as large as "
            "the cell the final soil moisture and the mass balance error are NaN.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_channel_larger_than_its_cell_creates_water, "
            "::test_a_channel_as_large_as_its_cell_gives_nan (2026-12-26)",
        ),
        Evidence(
            "DHSVM built without a CMake build type keeps its assertions. It stops on the first "
            "of these inputs at start-up: \"Assertion `DX*DY >= Area' failed\", SIGABRT.",
            Status.VERIFIED_EXPERIMENT,
            "run by hand, not part of the test suite (2026-12-26)",
        ),
        Evidence(
            "Chiwawa on 30 m cells, with widths from a regional formula, had 408 of 12,424 "
            "channel cells with a channel of up to 1.48 times the cell. In October 1970 the "
            "outlet flow was 2.7 times the flow with the widths limited to 90% of the cell "
            "(7.86 against 2.94 m3/s), and the mass balance error 21.2 against 0.3 mm.",
            Status.VERIFIED_EXPERIMENT,
            "review of DHSVM_Stream_Toolkit_ThatWorks pull request 45 (2026-12-26)",
        ),
    ),
    mutations=("wide-channel",),
)


@register(MODEL, NET_012)
def check_net_012(case: DhsvmCase, params: dict) -> CheckOutput:
    sm, g, mask = case.stream_map, case.grid, case.mask
    used = (sm.row >= 0) & (sm.row < g.nrows) & (sm.col >= 0) & (sm.col < g.ncols)
    used[used] = mask[sm.row[used], sm.col[used]]
    if not used.any():
        raise NotApplicable("no stream map record lies in a basin cell (see DHSVM-NET-007)")
    # table reals are C floats, the sums are doubles, and the area is a float again
    width = np.maximum(sm.cut_width[used].astype("f4"), 0)  # NET-007 reports negative values
    length = np.maximum(sm.length[used].astype("f4"), 0)
    cell = sm.row[used] * g.ncols + sm.col[used]
    cells, index = np.unique(cell, return_inverse=True)
    area = np.bincount(index, weights=(width * length).astype("f8")).astype("f4")
    cell_area = np.float32(g.cellsize) * np.float32(g.cellsize)
    share = area.astype("f8") / float(cell_area)
    too_large = np.flatnonzero(area >= cell_area)
    worst = int(share.argmax())

    def place(k: int) -> list[int]:
        return [int(cells[k]) // g.ncols, int(cells[k]) % g.ncols]

    findings = []
    if len(too_large):
        order = too_large[np.argsort(-share[too_large], kind="stable")]
        here = np.isin(index, too_large)
        segments = sorted({int(s) for s in sm.segment[used][here]})
        row, col = place(worst)
        k = index == worst
        findings.append(Finding(
            NET_012.id, Severity.ERROR,
            f"in {len(too_large)} of {len(cells)} channel cells the channel is as large as the "
            f"cell or larger, up to {share[worst]:.2f} times (row {row}, column {col}: "
            f"{float(length[k].sum()):.1f} m of channel, {float(width[k].max()):.1f} m wide, in "
            f"a cell of {float(cell_area):.0f} m2). DHSVM then gives the soil beside the "
            "channel an area of zero or less: it creates water or computes NaN without a "
            "message, or stops if it was built with assertions",
            where={"n_cells": len(too_large), "cells": [place(int(i)) for i in order[:CAP]],
                   "segments": segments[:CAP]},
            values={"max_share_of_cell": float(share[worst]), "n_segments": len(segments)},
        ))
        summary = (f"{len(too_large)} of {len(cells)} channel cells hold a channel as large as "
                   f"the cell or larger (up to {share[worst]:.2f} times)")
    else:
        row, col = place(worst)
        summary = (f"{len(cells)} channel cells: the channel covers at most {share[worst]:.1%} "
                   f"of its cell (row {row}, column {col})")
    return CheckOutput(
        summary=summary, findings=findings,
        metrics={"channel_cells": len(cells), "cells_too_large": len(too_large),
                 "max_share_of_cell": float(share[worst]), "max_at": place(worst)},
    )
