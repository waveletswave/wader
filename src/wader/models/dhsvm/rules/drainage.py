"""Whether the water of the basin gets to the channels (DHSVM-NET-014).

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/).
"""

from __future__ import annotations

import numpy as np

from wader.core.rules import CheckOutput, Evidence, Finding, RuleInfo, Severity, Status, register
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.flow import DeadEnd, Directions, dead_ends, flow_directions
from wader.models.dhsvm.rules.channel import _used_records

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
CAP = 20  # places listed; the rest is counted in one more finding

# ------------------------------------------------------------------ NET-014
NET_014 = RuleInfo(
    id="DHSVM-NET-014",
    title="The water of every basin cell reaches a channel",
    level="L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM finds out for itself in which direction water moves on the ground: from the DEM "
        "and the basin mask, whatever the stream files were made from. The water leaves the "
        "ground only in a cell with a stream map record. Where the directions lead round among "
        "cells without one, as on a flat or in a pit of the DEM, the water of every cell behind "
        "them stays there for good. DHSVM gives no message, and its water balance closes, "
        "because the standing water counts as storage. The rule follows the water of every "
        "basin cell on DHSVM's own directions, with four or with eight neighbours. If more than "
        "`max_share` of it reaches no channel that is an error, and a warning if it is less: "
        "PNNL's own Chiwawa case loses 0.27%. The remedy is a DEM on which every cell has a way "
        "down to a channel, or a stream map record in one of the cells that pass the water "
        "round. Not looked at: runoff from impervious area, which goes to the cell that a "
        "routing file names (DHSVM-VEG-005), and water that a road carries away."
    ),
    evidence=(
        Evidence(
            "ElevationSlopeAspect sets the directions of a cell at start-up. With eight routing "
            "neighbours all its water goes to the one with the largest drop per distance, the "
            "first of equal ones; a rise of less than 0.001 counts as no drop. If all rise by "
            "more, the lowest one takes the water. The comment in the code says that the DEM "
            "has to be filled first, 'as flat area will confuse the model'.",
            Status.VERIFIED_SOURCE,
            SRC + "SlopeAspect.c:178-227, 282-309",
        ),
        Evidence(
            "With four routing neighbours, the default when the INPUT has no `Routing "
            "Neighbors`, a cell divides its water between the one or two neighbours on the "
            "side to which the plane through its surroundings falls. Nothing asks whether they "
            "are lower.",
            Status.VERIFIED_SOURCE,
            SRC + "InitConstants.c:102, 163-178; SlopeAspect.c:69-109, 135-177",
        ),
        Evidence(
            "In every time step a cell without a channel hands all its surface water to these "
            "neighbours, and only a cell with a channel gives surface water to the channel. "
            "With Gradient = TOPOGRAPHY the water that moves in the soil takes the same way.",
            Status.VERIFIED_SOURCE,
            SRC + "RouteSurface.c:58-114; DHSVMChannel.c:240-251; RouteSubSurface.c:176-181, "
                  "258-270",
        ),
        Evidence(
            "ElevationSlopeAspect itself, compiled from DHSVM's source and called without the "
            "model, gives the directions that this rule computes: in every basin cell of "
            "Chiwawa and on random DEMs with flats, pits and cells at sea level, for four and "
            "for eight neighbours.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_flow_directions_are_those_of_dhsvm (2026-12-27)",
        ),
        Evidence(
            "The soil state that comes with PNNL's Chiwawa case holds 57.9 mm of water on the "
            "ground. 99.9% of it stands in 34 cells, up to 433 m deep. These are, cell for "
            "cell, the 34 in which this rule says that the water ends with four neighbours.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_chiwawa.py::test_the_state_of_the_case_shows_the_dead_ends (2026-12-27)",
        ),
        Evidence(
            "That case asks for eight neighbours. In five days 53 mm of the water runs off, "
            "and the outlet has 55.9 m3/s; what is left stands in cells in which this rule "
            "says that it ends with eight. With four neighbours the outlet has 1.3 m3/s, and "
            "the water stays where it is.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_water_stands_in_the_dead_ends (2026-12-27)",
        ),
        Evidence(
            "One cell lowered by 10 m where that water runs off takes 36% from the flow of the "
            "five days. The water stands in the hole and in the cell beside it, up to 888 m "
            "deep. DHSVM ends with exit status 0, the same warnings and a mass balance error of "
            "0.02 mm.",
            Status.VERIFIED_EXPERIMENT,
            "tests/test_dhsvm_runs.py::test_a_pit_keeps_its_water (2026-12-27)",
        ),
        Evidence(
            "Runs over one year with PNNL's network and with two others made for the same DEM: "
            "147, 234 and 1,000 of the 55,046 basin cells have no way to a channel, and at the "
            "end the cells with more than 0.1 m of water are the 13, 18 and 26 in which this "
            "rule says that it ends. In a second year the third network passes 1.3% less water "
            "to its channels than PNNL's. With one more stream map record in each of its 12 "
            "places, and the DEM as it was, 0.15 mm are on the ground after the first year and "
            "not 48.2.",
            Status.VERIFIED_EXPERIMENT,
            "run by hand, not part of the test suite (2026-12-26 and 2026-12-27)",
        ),
    ),
    mutations=("pit-in-dem",),
    params={"max_share": 0.01},
)


def ways_and_channels(case: DhsvmCase) -> tuple[Directions, np.ndarray]:
    """Where the water of each basin cell goes, and which of these cells have a channel."""
    sm, used = case.stream_map, _used_records(case)
    channel = np.zeros(case.mask.shape, dtype=bool)
    channel[sm.row[used], sm.col[used]] = True
    ways = flow_directions(case.dem, case.mask_values, case.outside_basin_value,
                           case.grid.cellsize, case.routing_neighbours)
    return ways, channel[case.mask]


@register(MODEL, NET_014)
def check_net_014(case: DhsvmCase, params: dict) -> CheckOutput:
    ways, channel = ways_and_channels(case)
    neighbours, count = case.routing_neighbours, len(ways.cells)
    ends = dead_ends(ways, channel)
    share = sum(end.water for end in ends) / count
    severity = Severity.ERROR if share > params["max_share"] else Severity.WARNING
    places = [_place(case, ways, end) for end in ends]
    findings = [Finding(NET_014.id, severity, _message(case, place),
                        where={k: place[k] for k in ("row", "column", "x", "y") if k in place},
                        values={"water_of_cells": place["water_of_cells"],
                                "cells": place["cells"]})
                for place in places[:CAP]]
    if len(places) > CAP:
        findings.append(Finding(NET_014.id, severity,
                                f"... and {len(places) - CAP} more places",
                                values={"count": len(places) - CAP}))
    lost = f"{share:.2%}" if share >= 5e-5 else "less than 0.01%"
    return CheckOutput(
        summary=(f"the water of {_amount(share * count)} of {count} basin cells ({lost}) reaches "
                 f"no channel; it ends in {len(places)} place{'s' * (len(places) > 1)}" if places
                 else f"the water of all {count} basin cells reaches a channel")
                + f" ({neighbours} routing neighbours)",
        findings=findings,
        metrics={"routing_neighbours": neighbours, "basin_cells": count,
                 "channel_cells": int(channel.sum()), "share_of_water": share,
                 "places": places[:200], "n_places": len(places)})


def _amount(water: float) -> str:
    """Water as a number of cells: whole with eight neighbours, seldom with four."""
    return f"{water:.0f}" if abs(water - round(water)) < 1e-3 else f"{water:.1f}"


def _place(case: DhsvmCase, ways: Directions, end: DeadEnd) -> dict:
    """Where water ends, at the lowest cell there; without a place if it leaves the basin."""
    found = {"water_of_cells": round(end.water, 3), "cells": len(end.cells),
             "cells_behind": len(end.sources)}
    if not len(end.cells):
        return found
    here = ways.cells[end.cells]
    row, col = (int(v) for v in here[case.dem[here[:, 0], here[:, 1]].argmin()])
    g = case.grid
    return {"row": row, "column": col, "x": g.west + (col + 0.5) * g.cellsize,
            "y": g.north - (row + 0.5) * g.cellsize, **found}


def _message(case: DhsvmCase, place: dict) -> str:
    amount = _amount(place["water_of_cells"])
    if not place["cells"]:
        return (f"the water of {amount} basin cells leaves the basin without a channel. Outside "
                f"it the mask holds {case.outside_basin_value}; DHSVM keeps water from flowing to "
                "a cell only if the mask holds 0 there (SlopeAspect.c:264)")
    where = (f"row {place['row']}, column {place['column']} (x {place['x']:.0f}, "
             f"y {place['y']:.0f})")
    if place["cells"] == 1:
        return (f"{where}: this basin cell has no channel, and no neighbour in the basin that "
                f"could take its water; the water of {amount} "
                f"cell{'s' * (amount != '1')} stays there")
    return (f"{where}: the water of {amount} basin cells ends here and stays on the ground. "
            f"{place['cells']} cells pass it to each other, and none of them has a channel")
