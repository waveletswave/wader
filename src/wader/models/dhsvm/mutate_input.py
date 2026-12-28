"""Mutation operators for the INPUT itself: its entries, options and constants, and what it asks
DHSVM to write. See ``mutate``, which holds the others."""

from __future__ import annotations

from datetime import timedelta

from wader.core.rules import InputProblem, NotApplicable
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig, c_float
from wader.models.dhsvm.entries import default, title
from wader.models.dhsvm.forcing import show
from wader.models.dhsvm.mutate import (
    MUTATIONS,
    OUTPUT_DIRECTORY,
    Mutated,
    MutationError,
    MutationInfo,
    _operator,
)

# Entries for which DHSVM has a value of its own, and how people misspell them
_MISSPELT = (("OPTIONS", "Routing Neighbors", "Routing Neighbours"),
             ("CONSTANTS", "Fresh Snow Albedo", "Fresh Snow Albeto"))


def _defaulted(case: DhsvmCase) -> tuple[str, str, str, str]:
    """The first of these entries whose value is not that of DHSVM: section, name, misspelt name
    and value."""
    for section, key, wrong in _MISSPELT:
        value, own = case.config.get(section, key), default(section, key.upper())
        if value and c_float(value) != c_float(own):
            return section, key, wrong, value
    raise MutationError(f"{' and '.join(title(k.upper()) for _, k, _ in _MISSPELT)} have the "
                        "values that DHSVM takes without them")


@_operator(MutationInfo(
    name="misspelt-entry",
    title="Misspell the name of an entry",
    targets=("DHSVM-CFG-003",),
    description=(
        "Write Routing Neighbours for Routing Neighbors, or Fresh Snow Albeto for Fresh Snow "
        "Albedo if the first has the value that DHSVM takes without it."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, and takes 4 neighbours or an "
          "albedo of 0.85, as if the entry were not there",
))
def misspelt_entry(case: DhsvmCase, params: dict) -> Mutated:
    section, key, wrong, value = _defaulted(case)
    return Mutated(MUTATIONS["misspelt-entry"][0], {},
                   [f"[{section}] {key} = {value} is called {wrong}"],
                   edits=[lambda c: c.with_name(section, key, wrong)])


@_operator(MutationInfo(
    name="entry-in-wrong-section",
    title="Move an entry into another section",
    targets=("DHSVM-CFG-003",),
    description=(
        "Move Routing Neighbors from [OPTIONS] to [AREA], or Fresh Snow Albedo from [CONSTANTS] if "
        "the first has the value that DHSVM takes without it."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, and takes 4 neighbours or an "
          "albedo of 0.85, as if the entry were not there",
))
def entry_in_wrong_section(case: DhsvmCase, params: dict) -> Mutated:
    section, key, _, value = _defaulted(case)
    return Mutated(MUTATIONS["entry-in-wrong-section"][0], {},
                   [f"{key} = {value} moved from [{section}] to [AREA]"],
                   edits=[lambda c: c.without(section, key).with_entry("AREA", key, value)])


@_operator(MutationInfo(
    name="option-in-lower-case",
    title="Write the value of an option in lower case",
    targets=("DHSVM-CFG-004",),
    description="Write Extent = basin for BASIN.",
    dhsvm="stops when it reads the options: 'Key not found or invalid entry: EXTENT', exit 51",
))
def option_in_lower_case(case: DhsvmCase, params: dict) -> Mutated:
    old = case.option("Extent")
    if old == old.lower():
        raise MutationError(f"[OPTIONS] Extent = {old!r} has no capital letters")
    return Mutated(MUTATIONS["option-in-lower-case"][0], {},
                   [f"[OPTIONS] Extent: {old} -> {old.lower()}"],
                   values={("OPTIONS", "Extent"): old.lower()})


@_operator(MutationInfo(
    name="gaps-without-light",
    title="Ask for canopy gaps without the radiation scheme that they need",
    targets=("DHSVM-CFG-004",),
    description="Set Canopy Gapping to TRUE and Variable Light Transmittance to FALSE.",
    dhsvm="stops when it reads the options, and has no text for the error: '(null) CANOPY "
          "GAPPING', exit 71",
))
def gaps_without_light(case: DhsvmCase, params: dict) -> Mutated:
    values = {("OPTIONS", key): to for key, to in (("Canopy Gapping", "TRUE"),
                                                   ("Variable Light Transmittance", "FALSE"))
              if case.option(key) != to}
    if not values:
        raise MutationError("the INPUT has canopy gaps without that scheme already")
    return Mutated(MUTATIONS["gaps-without-light"][0], {},
                   [f"[OPTIONS] {key}: {case.option(key)} -> {to}"
                    for (_, key), to in values.items()], values=values)


@_operator(MutationInfo(
    name="albedo-in-percent",
    title="Write the least albedo of melting snow in percent",
    targets=("DHSVM-CFG-005",),
    description="Multiply Albedo Melting Min by 100. DHSVM wants a share of 1.",
    dhsvm="runs to the end with exit status 0 and the same warnings. Melting snow gives off more "
          "light than it gets, so it freezes again",
))
def albedo_in_percent(case: DhsvmCase, params: dict) -> Mutated:
    key = ("CONSTANTS", "Albedo Melting Min")
    value = c_float(case.config.get(*key, "") or "")
    if value is None or not 0 < value <= 1:
        raise MutationError("[CONSTANTS] Albedo Melting Min is not a number above 0")
    return Mutated(MUTATIONS["albedo-in-percent"][0], {},
                   [f"[CONSTANTS] Albedo Melting Min: {value:g} -> {100 * value:g}"],
                   values={key: f"{100 * value:g}"})


@_operator(MutationInfo(
    name="outside-value-not-in-mask",
    title="Name another value of the mask for the cells outside the basin",
    targets=("DHSVM-CFG-005",),
    description=(
        "Set Outside Basin Value to the highest number from 0 to 255 that the basin mask does not "
        "hold, as if its cells outside the basin were 255."
    ),
    dhsvm="takes every cell of the grid for basin. Chiwawa stops with exit status 255, because the "
          "soil depth outside its basin is -9999; with a soil there it runs",
))
def outside_value_not_in_mask(case: DhsvmCase, params: dict) -> Mutated:
    held = set(case.mask_values.ravel().tolist())
    free = [v for v in range(255, -1, -1) if v not in held]
    if not free or len(held) < 2:
        raise MutationError("the basin mask holds every number, or only one")
    return Mutated(MUTATIONS["outside-value-not-in-mask"][0], {},
                   [f"[CONSTANTS] Outside Basin Value: {case.outside_basin_value} -> {free[0]}"],
                   values={("CONSTANTS", "Outside Basin Value"): str(free[0])})


@_operator(MutationInfo(
    name="long-output-path",
    title="Name an output directory with a long path",
    targets=("DHSVM-RUN-001",),
    description=(
        "Create an output directory with a path of `characters` characters (default 100) below "
        "that of the mutant, and name it in the INPUT."
    ),
    dhsvm="writes the name of a file beyond the memory that it has for it. As wader builds it, it "
          "crashes when it sets up its output ('buffer overflow detected')",
))
def long_output_path(case: DhsvmCase, params: dict) -> Mutated:
    length = int(params.get("characters", 100))
    return Mutated(
        MUTATIONS["long-output-path"][0], {},
        [f"an output directory with a path of {length} characters"],
        # the path of the mutant is not known here: {fill:N} makes the whole N characters long
        values={OUTPUT_DIRECTORY: f"{{out}}/{{fill:{length}}}/"})


@_operator(MutationInfo(
    name="used-output-directory",
    title="Name an output directory with the results of an earlier run",
    targets=("DHSVM-RUN-003",),
    description=(
        "Create an output directory that holds the saturation_extent.txt of two time steps, and "
        "name it in the INPUT."
    ),
    dhsvm="runs to the end with exit status 0 and writes all other files anew, but adds its lines "
          "to those of the earlier run",
))
def used_output_directory(case: DhsvmCase, params: dict) -> Mutated:
    try:
        steps = case.forcing.steps
    except NotApplicable as exc:
        raise MutationError(str(exc)) from exc
    lines = "".join(f"{steps.time(k):%m.%d.%Y-%H:%M:%S}  0.0000 \n" for k in range(2))
    return Mutated(MUTATIONS["used-output-directory"][0], {},
                   ["an output directory with two lines in saturation_extent.txt"],
                   values={OUTPUT_DIRECTORY: "{out}/used/"},
                   tree={"used/saturation_extent.txt": lines.encode("latin-1")})


def _ask(case: DhsvmCase, count: str, number: int, entries: dict[str, str]):
    """Edits that ask for one more thing in [OUTPUT]."""
    def change(c: DhsvmConfig) -> DhsvmConfig:
        for key, value in {count: str(number), **entries}.items():
            c = c.with_entry("OUTPUT", key, value)
        return c
    return [change]


@_operator(MutationInfo(
    name="state-off-the-steps",
    title="Ask for the model state at a time that is not the start of a step",
    targets=("DHSVM-RUN-004",),
    description=(
        "Ask for one model state, `minutes` minutes (default 60) after the second time step "
        "begins."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings, and writes no state",
))
def state_off_the_steps(case: DhsvmCase, params: dict) -> Mutated:
    minutes = int(params.get("minutes", 60))
    try:
        steps = case.forcing.steps
    except (NotApplicable, InputProblem) as exc:
        raise MutationError(str(exc)) from exc
    if minutes * 60 % steps.seconds == 0:
        raise MutationError(f"a step begins {minutes} minutes later")
    date = show(steps.time(1) + timedelta(minutes=minutes))
    return Mutated(MUTATIONS["state-off-the-steps"][0], {}, [f"State Date 1 = {date}"],
                   edits=_ask(case, "Number of Model States", 1, {"State Date 1": date}))


@_operator(MutationInfo(
    name="map-that-stays-empty",
    title="Ask for a map that DHSVM cannot write",
    targets=("DHSVM-RUN-004",),
    description=(
        "Ask for a map of the water on the ground, variable 512, at the second time step. It is in "
        "DHSVM's list of variables."
    ),
    dhsvm="runs to the end with exit status 0 and the same warnings. It creates "
          "Map.Soil.Runoff.bin, writes 'Dumping Maps at' that time, and leaves the file empty",
))
def map_that_stays_empty(case: DhsvmCase, params: dict) -> Mutated:
    try:
        date = show(case.forcing.steps.time(1))
    except (NotApplicable, InputProblem) as exc:
        raise MutationError(str(exc)) from exc
    return Mutated(MUTATIONS["map-that-stays-empty"][0], {}, [f"Map Variable 1 = 512 at {date}"],
                   edits=_ask(case, "Number of Map Variables", 1, {
                       "Map Variable 1": "512", "Map Layer 1": "1", "Number of Maps 1": "1",
                       "Map Date 1 1": date}))
