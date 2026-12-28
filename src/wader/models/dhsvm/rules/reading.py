"""The rule on the text of the INPUT: does DHSVM find in it what stands in it (DHSVM-CFG-003)?

Source references are to pnnl/DHSVM-PNNL@e6f333d (DHSVM/sourcecode/). Percentages are the
change of the flow at the outlet of Chiwawa, over the year from October 1970 without its first
five days; the second number of a pair is that of November to March.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from wader.core.rules import (
    CheckOutput,
    Evidence,
    Finding,
    RuleInfo,
    Severity,
    Status,
    register,
)
from wader.models.dhsvm import entries as known
from wader.models.dhsvm.case import DhsvmCase
from wader.models.dhsvm.config import DhsvmConfig, Entry, c_float, strip_line
from wader.models.dhsvm.rules.table import EXIT_51

MODEL = "dhsvm"
SRC = "DHSVM-PNNL@e6f333d "
RUNS = "tests/test_dhsvm_input.py::"
BY_HAND = "run by hand, not part of the test suite (2026-12-27)"
CAP = 8  # entries named in one finding

CFG_003 = RuleInfo(
    id="DHSVM-CFG-003",
    title="DHSVM reads every entry of the INPUT",
    level="L0/L1",
    severity=Severity.ERROR,
    rationale=(
        "DHSVM asks for its entries by section and name, and never looks at the others. For some "
        "it has a value of its own if it does not find them, and takes that without a word: with "
        "`Routing Neighbours = 8` for `Routing Neighbors = 8` water runs to four neighbours. The "
        "rule compares each line of the INPUT as a person reads it with what DHSVM gets. An error "
        "is an entry that DHSVM replaces with another value; a warning one that it does without, "
        "that stands there twice, or that has a name which means nothing to it. Entries of other "
        "versions of DHSVM that ask for nothing this one does not do are information, and so is a "
        "map that DHSVM reads and does not use. DHSVM stops if it can read nothing at all (L0)."
    ),
    evidence=(
        Evidence(
            "GetInitString looks for the first section of the name, and in it for the first entry "
            "of the name. If there is none it copies the default that stands in the source. "
            "ReadInitFile keeps only sections and lines with a '='.",
            Status.VERIFIED_SOURCE,
            SRC + "GetInit.c:59-76, 129-202, 423-457",
        ),
        Evidence(
            "The 139 names of this rule, their defaults and the 72 names that DHSVM writes with a "
            "number are all that stand in its source. DHSVM's own reader, compiled from the source "
            "and called without the model, finds the same value as wader for each of them, or "
            "none, in 500 INPUT files with something odd in their text.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_the_entries_are_those_that_dhsvm_looks_up, "
                   "::test_the_reader_is_that_of_dhsvm (2026-12-27)",
        ),
        Evidence(
            "With 8 routing neighbours in a line that DHSVM does not find (misspelt, with a tab in "
            "the name, with ':' for '=', in another section, in a second [OPTIONS], above the "
            "first section, or below another line of that name) DHSVM runs to the end, and its "
            "output is that of 4 neighbours, byte for byte.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_an_entry_that_dhsvm_does_not_find, "
                   "::test_dhsvm_and_the_mutants_of_the_input[misspelt-entry] (2026-12-27)",
        ),
        Evidence(
            "With `Routing Neighbours = 8` the outlet of Chiwawa has -7.3% / -22.1%. Exit status 0 "
            "and the same warnings.",
            Status.VERIFIED_EXPERIMENT,
            BY_HAND,
        ),
        Evidence(
            "ReadInitFile counts the line feeds of the file and then reads as many times, at most "
            "254 characters each. A last line without a line feed is not read; each longer line, "
            "a comment too, costs one line at the end; and CountLines takes a byte FF for the end "
            "of the file.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "GetInit.c:434-452, 485-496; settings.h:91; "
            + RUNS + "test_lines_that_dhsvm_does_not_get_to (2026-12-27)",
        ),
        Evidence(
            "Where a char of the C compiler has no sign, as on Linux for ARM, CountLines never "
            "finds the end of the file, so DHSVM does not get beyond its INPUT.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "GetInit.c:485-496; "
            + RUNS + "test_where_char_has_no_sign_dhsvm_reads_for_ever (2026-12-27)",
        ),
        Evidence(
            "PNNL's INPUT for Chiwawa has `Precipitation Multiplier = 0.00015`. Commit 4835c7b "
            "(2018-10-10) made a map of it, with the same formula, and DHSVM looks for "
            "`Precipitation Multiplier Map` since. The line has no effect. Under the new name the "
            "same number gives the outlet +11.1% / +5.1%.",
            Status.VERIFIED_EXPERIMENT,
            RUNS + "test_an_entry_of_an_older_dhsvm_has_no_effect; "
            "tests/test_chiwawa.py::test_the_input_has_an_entry_of_an_older_dhsvm; the year by "
            "hand (2026-12-27)",
        ),
        Evidence(
            "What this version no longer looks up went with the commits 5507ca7 (Overland Routing, "
            "Sediment), b8b69cc (Mannings N), 49cd2cf (Improved Radiation Scheme), 044728a (Canopy "
            "Gap Diameter), 4835c7b, a372bba (Glacier) and b3ffe13 (Dynamic Vegetation).",
            Status.VERIFIED_SOURCE,
            "history of pnnl/DHSVM-PNNL, DHSVM/sourcecode/Init*.c",
        ),
        Evidence(
            "With MM5 = FALSE InitMetMaps reads the sky view map and then puts 1 into every cell. "
            "With 0.2 in the whole map the output of Chiwawa is the same, byte for byte.",
            Status.VERIFIED_EXPERIMENT,
            SRC + "InitMetMaps.c:73-86; "
            "tests/test_dhsvm_runs.py::test_sky_view_map_has_no_effect (2026-11-10)",
        ),
    ),
    mutations=("misspelt-entry", "entry-in-wrong-section"),
)


@dataclass(frozen=True)
class Lost:
    """An entry as a person reads it, which DHSVM does not get."""

    lineno: int
    section: str
    key: str
    value: str

    def __str__(self) -> str:
        return known.title(self.key)


def _as_meant(text: str) -> Iterator[Lost]:
    """The entries as a person reads the INPUT: every line of it as one line, and any white space
    in a name as a blank."""
    section = ""
    for lineno, line in enumerate(text.removeprefix("\xef\xbb\xbf").split("\n"), start=1):
        buf = strip_line(line)
        if buf.startswith("[") and "]" in buf:
            section = _name(buf[1 : buf.index("]")])
        elif "=" in buf:
            key, _, value = buf.partition("=")
            yield Lost(lineno, section, _name(key), strip_line(value))


def _name(text: str) -> str:
    return " ".join(text.split()).upper()


def _alike(a: str, b: str) -> bool:
    """Whether two names differ only in their blanks. DHSVM drops a tab in a name."""
    return a.replace(" ", "") == b.replace(" ", "")


def _same(a: str, b: str) -> bool:
    x, y = c_float(a), c_float(b)
    return a.upper() == b.upper() if x is None or y is None else x == y


def _instead(c: DhsvmConfig, section: str, key: str, value: str) -> tuple[Severity, str]:
    """What DHSVM has for an entry whose line it does not read, and how bad that is. An entry that
    it needs and does not find is an error of the rule on that entry."""
    e = c.entry(section, key)
    if e is not None:
        if _same(e.value, value):
            return Severity.INFO, f"reads the same value from line {e.lineno}"
        return Severity.WARNING, (f"reads {e.value!r} from line {e.lineno}" if e.value else
                                  f"finds it empty in line {e.lineno}")
    default = known.default(section, key)
    if not default:
        return Severity.WARNING, "finds no such entry"
    if _same(default, value):
        return Severity.INFO, f"takes {default} without it, which is the same"
    return Severity.ERROR, f"takes {default} without a message"


def _and(items: list[str]) -> str:
    shown = items[:CAP] + ([f"{len(items) - CAP} more"] if len(items) > CAP else [])
    return shown[0] if len(shown) == 1 else f"{', '.join(shown[:-1])} and {shown[-1]}"


def _together(c: DhsvmConfig, lost: list[Lost]) -> tuple[Severity, str]:
    """The same for several entries at once, the worst first."""
    parts = []
    for x in lost:
        severity, what = _instead(c, *_home(x), x.value)
        parts.append((severity, f"{x} = {_short(x.value)} (DHSVM {what})"))
    parts.sort(key=lambda part: -part[0])
    return parts[0][0], _and([text for _, text in parts])


def _home(x: Lost) -> tuple[str, str]:
    """The section and the name under which DHSVM looks for an entry that stands in none of its
    sections."""
    return (x.section, x.key) if x.section in known.PLAIN else (
        known.meant(x.section, x.key, x.value) or (x.section, x.key))


def _short(value: str) -> str:
    return value if len(value) <= 40 else f"{value[:37]}..."


def _finding(severity: Severity, message: str, lines: list[int], level: str = "L1",
             **where: object) -> Finding:
    return Finding(CFG_003.id, severity, message, where={"lines": lines, **where}, level=level)


# ------------------------------------------------------------------ the text
def _no_plain_text(text: str) -> str:
    """What makes the whole INPUT unreadable for DHSVM."""
    if text[:2] in ("\xff\xfe", "\xfe\xff") or text.count("\0") > len(text) / 4:
        return ("the INPUT is written in UTF-16, with two bytes for each character, and DHSVM "
                "reads one")
    if "\n" not in text and "\r" in text:
        return ("the lines of the INPUT end with a carriage return only. DHSVM knows the line "
                "feed, and sees one line")
    return ""


def _not_as_meant(c: DhsvmConfig) -> list[Finding]:
    """Entries that DHSVM does not read as they stand there, because of how the text is cut into
    lines."""
    got: dict[int, list[Entry]] = {}
    for e in [*c.entries, *c.headless]:
        got.setdefault(e.lineno, []).append(e)
    beyond, cut, headless = [], [], []
    for x in _as_meant(c.text):
        if not x.value:
            continue
        read = got.get(x.lineno, [])
        if x.lineno > c.last_line:
            beyond.append(x)
        elif not any(e.value == x.value and _alike(e.key, x.key) for e in read):
            cut.append(x)
        elif read[0] in c.headless:
            headless.append(x)
    out = []
    lines = c.text.split("\n")
    if headless:
        bom = c.text.startswith("\xef\xbb\xbf")
        severity, what = _together(c, headless)
        out.append(_finding(
            severity,
            ("the INPUT begins with a byte order mark (EF BB BF), so DHSVM does not see the "
             f"section in its first line, and does not find {what}" if bom else
             "DHSVM looks for entries only below the name of a section, and does not find what "
             f"stands above the first: {what}"), [x.lineno for x in headless]))
    for x in cut:
        severity, what = _instead(c, x.section, x.key, x.value)
        out.append(_finding(
            Severity.ERROR,
            f"line {x.lineno} has {len(lines[x.lineno - 1])} characters. DHSVM reads at most 254 "
            f"at once and takes the rest for another line, so it does not get {x} = "
            f"{_short(x.value)!r}", [x.lineno]))
    if beyond:
        severity, what = _together(c, beyond)
        out.append(_finding(severity, f"{_why_beyond(c, lines)}. It does not read {what}",
                            [x.lineno for x in beyond]))
    return out


def _why_beyond(c: DhsvmConfig, lines: list[str]) -> str:
    byte = c.text.find("\xff")
    if byte >= 0:
        lineno = c.text.count("\n", 0, byte) + 1
        return (f"DHSVM counts the lines of the INPUT first, and stops counting at the byte FF in "
                f"line {lineno}. Then it reads {lineno - 1} lines")
    longest = [n for n, line in enumerate(lines, 1) if len(line) > 254 and n <= c.last_line]
    if longest:
        which = f"line {longest[0]} is" if len(longest) == 1 else \
            f"lines {_and([str(n) for n in longest])} are"
        return (f"{which} longer than 254 characters, which DHSVM reads as more than one line. It "
                "reads as many lines as the INPUT has, so it does not get to the end")
    return "DHSVM reads only lines that end with a line feed, and the last line does not"


# ------------------------------------------------------------------ the names
def _twice(c: DhsvmConfig) -> list[Finding]:
    """Entries and sections that stand there a second time; DHSVM takes the first."""
    out, first, repeated = [], {}, {}
    places = {}
    for name, lineno in c.sections:
        if name in first and name in known.PLAIN:
            repeated[lineno] = name
        first.setdefault(name, lineno)
        places[lineno] = name
    seen: dict[tuple[str, str], Entry] = {}
    for e in c.entries:
        start = max(n for n in places if n <= e.lineno)
        if start in repeated or e.section not in known.PLAIN:
            continue
        if (e.section, e.key) not in seen:
            seen[e.section, e.key] = e
            continue
        before, fate = seen[e.section, e.key], known.look_up(c, e.section, e.key)
        if e.value and not _same(e.value, before.value) and fate is not False and not (
                isinstance(fate, known.Beyond) and not fate.count):
            out.append(_finding(
                Severity.WARNING,
                f"{known.shown(e)} stands in line {before.lineno} as {before.value!r} and in line "
                f"{e.lineno} as {e.value!r}. DHSVM takes the first and does not say so",
                [before.lineno, e.lineno], entry=known.shown(e)))
    for lineno, name in repeated.items():
        after = [n for n in places if n > lineno]
        lost = [Lost(e.lineno, e.section, e.key, e.value) for e in c.entries
                if e.value and e.lineno > lineno and (not after or e.lineno < min(after))
                and known.look_up(c, e.section, e.key) is True]
        if lost:
            severity, what = _together(c, lost)
            out.append(_finding(
                severity, f"the section [{name}] of line {first[name]} stands there again in line "
                f"{lineno}. DHSVM looks only in the first and does not find {what}",
                [first[name], lineno], section=name))
    return out


def _first_sections(c: DhsvmConfig) -> list[Entry]:
    """The entries of the first section of each name."""
    out, seen = [], set()
    bounds = [(name, lineno) for name, lineno in c.sections]
    for k, (name, lineno) in enumerate(bounds):
        if name in seen:
            continue
        seen.add(name)
        end = bounds[k + 1][1] if k + 1 < len(bounds) else float("inf")
        out += [e for e in c.entries if lineno <= e.lineno < end and e.section == name]
    return out


def _switched_off(c: DhsvmConfig, group: str) -> bool:
    """Whether DHSVM does not read any entries of this kind, so that all are left over."""
    if group != "station":
        return False
    flag = {k: (c.get("OPTIONS", k, "") or "")[:4] == "TRUE"
            for k in ("MM5", "QPF", "GRIDDED MET DATA")}  # InitMetSources.c:85
    return not flag["QPF"] and (flag["MM5"] or flag["GRIDDED MET DATA"])


def _numbers_out(c: DhsvmConfig, first: list[Entry]) -> list[Finding]:
    """Entries with a number that DHSVM does not get to."""
    groups: dict[tuple[str, known.Beyond], list[Entry]] = {}
    for e in first:
        fate = known.look_up(c, e.section, e.key)
        if isinstance(fate, known.Beyond) and e.value and fate.count and not _switched_off(
                c, fate.group):
            groups.setdefault((e.section, fate), []).append(e)
    out: dict[tuple, tuple[list[int], list[Entry]]] = {}
    for (section, fate), es in groups.items():
        numbers, all_of = out.setdefault((section, fate.group, fate.count, fate.count_entry),
                                         ([], []))
        numbers.append(fate.number)
        all_of += es
    findings = []
    for (section, group, count, entry), (numbers, es) in out.items():
        many = f"{group}{'es' if group.endswith('s') else 's'} 1 to {count}" if count > 1 else \
            f"{group} 1"
        others = [str(n) for n in sorted(set(numbers))]
        findings.append(_finding(
            Severity.WARNING,
            f"[{section}] {known.title(entry)} = {count}, so DHSVM reads {many}. It does not read "
            f"the entries with the number{'s' * (len(others) > 1)} {_and(others)}",
            [e.lineno for e in es], entry=known.title(entry)))
    return findings


def _unknown_names(c: DhsvmConfig, first: list[Entry]) -> list[Finding]:
    out = []
    lines = {x.lineno: x for x in _as_meant(c.text)}
    for e in first:
        if e.section not in known.PLAIN or not e.value or known.look_up(c, e.section, e.key):
            continue
        if e.lineno not in lines or not _alike(e.key, lines[e.lineno].key):
            continue  # the rest of a line that is longer than DHSVM reads, and no entry
        old = known.former(e.section, e.key)
        severity, what = _former(c, e, old) if old else _misspelt(c, e)
        out.append(_finding(severity, f"line {e.lineno}: {what}", [e.lineno],
                            entry=known.shown(e), value=e.value))
    return out


def _former(c: DhsvmConfig, e: Entry, old: known.Former) -> tuple[Severity, str]:
    text = f"DHSVM does not look up {known.shown(e)} = {e.value}, {old.about}"
    if old.now is None:
        harmless = old.harmless is None or e.value.startswith(old.harmless)
        return Severity.INFO if harmless else Severity.WARNING, text
    section, key = old.now
    severity, what = _instead(c, section, key, e.value)
    place = known.title(key) + (f" in [{section}]" if section != e.section else "")
    return min(severity, Severity.WARNING), f"{text}. Its name is {place} now; DHSVM {what}"


def _misspelt(c: DhsvmConfig, e: Entry) -> tuple[Severity, str]:
    text = f"DHSVM does not look up {known.shown(e)} = {e.value}"
    right = known.meant(e.section, e.key, e.value)
    if right is None:
        return Severity.WARNING, f"{text}. It has no entry with a name like that"
    if right == (e.section, e.key):
        name, _ = known.split_number(e.key)
        return Severity.WARNING, (f"{text}. It looks for {known.title(name)} with "
                                  f"{known.numbered_by(e.section, name)} after it")
    section, key = right
    severity, what = _instead(c, section, key, e.value)
    name = known.title(key) + (f" in [{section}]" if section != e.section else "")
    tab = "\t" in c.text.split("\n")[e.lineno - 1].partition("=")[0].strip()
    why = " (DHSVM drops the tab in the name)" if tab and section == e.section else ""
    return severity, f"{text}{why}. If {name} is meant: DHSVM {what}"


def _unknown_sections(c: DhsvmConfig) -> list[Finding]:
    out = []
    names = {name for name, _ in c.sections}
    for name, lineno in dict(reversed(c.sections)).items():  # the first line of each
        inside = [e for e in c.entries if e.section == name and e.value]
        if name in known.PLAIN or not inside:
            continue
        what = (f"line {lineno}: DHSVM has no section [{name}] and does not read its "
                f"{len(inside)} entr{'y' if len(inside) == 1 else 'ies'}")
        right = known.meant_section(name)
        if right and right not in names:
            out.append(_finding(Severity.ERROR, f"{what}. If [{right}] is meant: DHSVM finds "
                                "nothing of it", [lineno], section=name))
            continue
        lost = [Lost(e.lineno, e.section, e.key, e.value) for e in inside
                if known.meant(e.section, e.key, e.value)]
        severity, text = _together(c, lost) if lost else (Severity.WARNING, "")
        out.append(_finding(severity, what + (f". It looks elsewhere for {text}" if text else ""),
                            [lineno], section=name))
    return out


def _without_sign(c: DhsvmConfig) -> list[Finding]:
    """Lines without '=' that look like an entry."""
    out = []
    for lineno, text in c.dropped:
        section = max(((n, name) for name, n in c.sections if n <= lineno), default=(0, ""))[1]
        found = _entry_in(c, section, text) if section in known.PLAIN else None
        if found is None:
            continue
        key, value = found
        severity, what = _instead(c, section, key, value)
        if severity > Severity.INFO:
            out.append(_finding(
                severity, f"line {lineno}: DHSVM passes over {text!r}, because an entry needs a "
                f"'='. If [{section}] {known.title(key)} is meant: DHSVM {what}", [lineno]))
    return out


def _entry_in(c: DhsvmConfig, section: str, text: str) -> tuple[str, str] | None:
    left, colon, right = text.partition(":")
    if colon and right.strip() and known.look_up(c, section, _name(left)):
        return _name(left), right.strip()
    words = text.split()
    for n in range(len(words) - 1, 0, -1):
        key = _name(" ".join(words[:n]))
        # "Format of the maps" is prose; a value is a single word or a row of numbers
        if known.look_up(c, section, key) and (
                len(words) == n + 1 or all(c_float(w) is not None for w in words[n:])):
            return key, " ".join(words[n:])
    return None


def _no_effect(case: DhsvmCase) -> list[Finding]:
    """Entries that DHSVM reads and then does without."""
    path = case.option("Skyview data path")
    if not path or not case.flag("Shading") or case.flag("MM5"):
        return []
    return [Finding(
        CFG_003.id, Severity.INFO,
        f"[OPTIONS] Skyview Data Path = {path}: DHSVM reads this map and then puts 1 into every "
        "cell of it, so it has no effect", where={"entry": "[OPTIONS] Skyview Data Path"},
        level="L1")]


@register(MODEL, CFG_003)
def check_cfg_003(case: DhsvmCase, params: dict) -> CheckOutput:
    c = case.config
    problem = _no_plain_text(c.text)
    if problem:
        return CheckOutput("DHSVM finds nothing in the INPUT", [Finding(
            CFG_003.id, Severity.ERROR, f"{problem}. So it finds no entry; {EXIT_51}",
            level="L0")])
    first = _first_sections(c)
    findings = [*_not_as_meant(c), *_unknown_sections(c), *_twice(c), *_unknown_names(c, first),
                *_numbers_out(c, first), *_without_sign(c), *_no_effect(case)]
    findings.sort(key=lambda f: -f.severity)
    read = {(e.section, e.key) for e in first
            if e.value and known.look_up(c, e.section, e.key) is True}
    odd = sum(f.severity > Severity.INFO for f in findings)
    return CheckOutput(
        f"DHSVM looks up {len(read)} of the entries; "
        + (f"{odd} problem{'s' if odd > 1 else ''} with others" if odd else
           "none that matters is left over"), findings,
        {"entries": len([e for e in c.entries if e.value]), "looked_up": len(read)})
