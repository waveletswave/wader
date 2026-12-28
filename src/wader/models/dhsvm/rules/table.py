"""The class tables of the INPUT ([SOILS] and [VEGETATION]): reading their numbers as DHSVM
does, and judging them.

DHSVM reads one class after the other, each entry as ``<key> <class number> = <numbers>``.
An entry that is missing, is not a number or does not hold exactly the right number of
numbers stops it (``ReportError(..., 51)`` after ``CopyFloat``, GetInit.c:311-327). What the
numbers are it hardly looks at. This module holds what the rules on the two tables share, and
``missing`` and ``joined`` for the rules on single entries.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterator
from dataclasses import dataclass

import numpy as np

from wader.core.rules import Finding, InputProblem, NotApplicable, Severity
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig, c_floats, c_int
from wader.models.dhsvm.entries import title

CAP = 20  # classes or cells listed per finding
EXIT_51 = "DHSVM stops ('Key not found or invalid entry', exit 51)"
_PLACES = {"root zone": "zones", "month": "months"}  # Finding.where; "layers" otherwise


@dataclass(frozen=True)
class Entry:
    """One entry of a class, and what its numbers can be."""

    key: str  # followed by the class number in the INPUT
    unit: str = ""
    per: str = ""  # one number per "soil layer", "canopy layer", "root zone" or "month", or one
    when: str = ""  # what decides whether DHSVM reads the entry, or uses it
    fraction: bool = False  # cannot be above 1
    positive: bool = False  # 0 is not possible either
    signed: bool = False  # a negative number is odd, not impossible
    bound: str = ""  # the parameter that bounds the plausible values: "max_..." or "min_..."
    units: str = ""  # what DHSVM wants and what tables give
    zero: str = ""  # what 0 does


@dataclass(frozen=True)
class Value:
    """One number of the table, as DHSVM stores it (a C float)."""

    cls: int
    at: int  # from 1: the soil layer, canopy layer, root zone or month; 0 for a single number
    number: float


Table = dict[str, list[Value]]  # key of the entry -> the numbers of all classes


def text(config: DhsvmConfig, section: str, key: str) -> str:
    return config.get(section, key, "") or ""


def names(classes: list[int]) -> str:
    """``class 3``, ``classes 1, 2 and 5``; a long list is cut."""
    if len(classes) == 1:
        return f"class {classes[0]}"
    shown = [str(c) for c in classes[:CAP]]
    if len(classes) > CAP:
        return f"classes {', '.join(shown)} and {len(classes) - CAP} more"
    return f"classes {', '.join(shown[:-1])} and {shown[-1]}"


def type_count(config: DhsvmConfig, section: str, key: str) -> tuple[int, str]:
    """The number of classes, and what is wrong with the entry if DHSVM stops on it."""
    content = text(config, section, key)
    count = c_int(content)
    if count is None:
        what = f"is {content!r}, not an integer" if content else "is missing"
        return 0, f"{what}; {EXIT_51}"
    if count == 0:
        return 0, "is 0; DHSVM stops ('No types defined in file', exit 8)"
    if count < 0:
        return 0, f"is {count}; DHSVM stops ('Cannot allocate enough memory', exit 1)"
    return count, ""


def read_numbers(config: DhsvmConfig, section: str, e: Entry, cls: int,
                 count: int) -> tuple[list[Value], str]:
    """The numbers of one entry of one class, or what is wrong with it."""
    content = text(config, section, f"{e.key} {cls}")
    numbers = c_floats(content, count)
    if numbers is None:
        want = f"{count} number{'s' if count > 1 else ''}, one per {e.per}" if e.per else \
            "one number"
        what = f"= {content!r} is not {want}" if content else "is missing or empty"
        return [], f"{what}; {EXIT_51}"
    with np.errstate(over="ignore"):
        return [Value(cls, k + 1 if e.per else 0, float(np.float32(v)))
                for k, v in enumerate(numbers)], ""


def rejections(rule_id: str, section: str, kind: str,
               problems: list[tuple[str, str, int]]) -> Iterator[Finding]:
    """One finding for each (entry, problem) that makes DHSVM stop, with all its classes."""
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for entry, problem, cls in problems:
        groups[entry, problem].append(cls)
    for (entry, problem), classes in groups.items():
        yield Finding(rule_id, Severity.ERROR,
                      f"[{section}] {entry} of {kind} {names(classes)} {problem}",
                      where={"entry": entry, "classes": classes}, level="L0")


def judge(e: Entry, v: float, bound: float | None) -> tuple[Severity, str] | None:
    """What is wrong with one number: impossible (an error), or implausible (a warning)."""
    if not math.isfinite(v):
        return Severity.ERROR, "not a finite number"
    if v < 0 and not e.signed:
        return Severity.ERROR, "below 0, which is not possible"
    if e.positive and v == 0:
        return Severity.ERROR, "which is not possible" + (f": {e.zero}" if e.zero else "")
    if e.fraction and v > 1:
        return Severity.ERROR, "above 1, which a fraction cannot be (a percentage?)"
    if v < 0:
        return Severity.WARNING, "below 0"
    if e.zero and v == 0:
        return Severity.WARNING, f"so {e.zero}. Was a small number rounded away?"
    if bound is not None and e.bound.startswith("max_") and v > bound:
        return Severity.WARNING, f"above {bound:g}. {e.units}"
    if bound is not None and e.bound.startswith("min_") and v < bound:
        return Severity.WARNING, f"below {bound:g}. {e.units}"
    return None


def span(numbers: list[float]) -> str:
    low, high = min(numbers), max(numbers)
    return f"{low:g}" if low == high or low != low else f"{low:g} to {high:g}"


def value_findings(rule_id: str, kind: str, entries: Collection[Entry], table: Table,
                   used: set[int], params: dict, unused: dict[str, str]) -> list[Finding]:
    """The impossible (L1) and implausible (L2) numbers of the classes in ``used``. ``unused``
    names entries that DHSVM reads but does not use here, with the reason: findings on them
    are information."""
    out = []
    for e in entries:
        bound = float(params[e.bound]) if e.bound else None
        groups: dict[tuple[Severity, str], list[Value]] = defaultdict(list)
        for v in table.get(e.key, []):
            problem = judge(e, v.number, bound) if v.cls in used else None
            if problem:
                groups[problem].append(v)
        for (severity, what), values in groups.items():
            numbers = [v.number for v in values]
            reason = unused.get(e.key)
            tail = (f". {reason}" if reason else
                    "; DHSVM takes it without a message" if severity == Severity.ERROR else "")
            places = sorted({v.at for v in values if v.at})
            out.append(Finding(
                rule_id, Severity.INFO if reason else severity,
                f"{e.key} of {kind} {names(sorted({v.cls for v in values}))} is {span(numbers)}"
                f"{' ' + e.unit if e.unit else ''}, {what}{tail}",
                where={"entry": e.key, "classes": sorted({v.cls for v in values}),
                       _PLACES.get(e.per, "layers"): places},
                values={"min": min(numbers), "max": max(numbers)},
                level="L1" if severity == Severity.ERROR else "L2"))
    return out


def table_summary(kind: str, n_types: int, used: set[int], findings: list[Finding]) -> str:
    rejected = sum(f.level == "L0" for f in findings)
    odd = sum(f.level != "L0" and f.severity > Severity.INFO for f in findings)
    kinds = f"{n_types} {kind} class" + ("es" if n_types > 1 else "")
    if len(used) < n_types:
        kinds += f", {len(used)} of them in the basin"
    if rejected:
        return f"{kinds}: DHSVM rejects the table"
    if odd:
        return (f"{kinds}: DHSVM accepts the table, but {odd} of its entries "
                f"{'is' if odd == 1 else 'are'} impossible or implausible")
    return f"{kinds}: DHSVM accepts the table, and its values are plausible"


def ranges(table: Table) -> dict[str, list[float]]:
    return {key: [min(v.number for v in values), max(v.number for v in values)]
            for key, values in table.items() if values}


def classes_in_basin(case: DhsvmCase, name: str, n_types: int) -> set[int]:
    """The classes that occur in the basin, by the case's map ``name`` (``soil_type`` or
    ``veg_type``); all of them if the maps cannot be read (they have rules of their own)."""
    every = set(range(1, n_types + 1))
    try:
        return every & {int(c) for c in np.unique(getattr(case, name)[case.mask])}
    except (InputProblem, NotApplicable):
        return every


# ------------------------------------------------------------------ entries that are not there
def missing(rule: str, section: str, key: str, need: str = "") -> Finding:
    """An entry that DHSVM needs and does not find. ``joined`` puts several into one finding."""
    return Finding(rule, Severity.ERROR, "", where={"entry": title(key), "section": section,
                                                    "need": need}, level="L0")


def joined(findings: list[Finding]) -> list[Finding]:
    """The findings with one for all entries of a section that are missing for one reason."""
    out, groups = [], {}
    for f in findings:
        if "need" not in f.where:
            out.append(f)
            continue
        section, need = f.where["section"], f.where["need"]
        if (section, need) not in groups:
            groups[section, need] = []
            out.append(f)
        groups[section, need].append(f.where["entry"])
    for f in out:
        if "need" in f.where:
            section, need = f.where["section"], f.where.pop("need")
            names = groups[section, need]
            some = f"{', '.join(names[:-1])} and {names[-1]} are" if names[1:] else f"{names[0]} is"
            f.message = f"[{section}] {some} missing or empty{need}; {EXIT_51}"
            f.where = {"entry": names[0], "entries": names} if names[1:] else {"entry": names[0]}
    return out
