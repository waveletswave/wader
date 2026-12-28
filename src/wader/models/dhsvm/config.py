"""Read and edit DHSVM configuration ("INPUT") files the way DHSVM reads them.

The reader mirrors pnnl/DHSVM-PNNL@e6f333d ``GetInit.c`` (verified-source):

* ``ReadInitFile`` (GetInit.c:423-457) calls ``fgets(Buffer, BUFSIZE, ...)``
  with ``BUFSIZE`` = 255 (settings.h:91), so one read returns at most 254
  characters, and it performs exactly as many reads as there are newline
  characters in the file (``CountLines``, GetInit.c:485-496). A last line
  without a trailing newline is therefore never read, and a line longer than
  254 characters is split, which also pushes the file's final line(s) out of
  the read loop.
* ``Strip`` (GetInit.c:235-261) drops everything from the first ``#`` and then
  leading and trailing whitespace. Only section headers and lines containing
  ``=`` are kept (GetInit.c:440).
* Section and key names are compared after ``MakeKeyString``
  (GetInit.c:263-291): letters are upper-cased, a tab is deleted, and any other
  whitespace character starts a run of whitespace that collapses to that one
  character. ``Number of\\tGrids`` therefore becomes ``NUMBER OFGRIDS``.
* The first matching section wins (``LocateSection``, GetInit.c:175-202), and
  within it the first matching key (``LocateKey``, GetInit.c:129-173).
* Integers are parsed with ``strtol(s, &end, 0)`` and must consume the whole
  value (``CopyInt``, GetInit.c:329-345): a leading ``0`` means octal and
  ``0x`` hexadecimal. ``CopyUChar`` (GetInit.c:383-399) keeps the low 8 bits.

Editing (:meth:`DhsvmConfig.with_value`) rewrites only the value text of one
line and keeps everything else byte for byte.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

BUFSIZE = 255
_C_SPACE = " \t\n\v\f\r"


class ConfigError(Exception):
    """A required entry is missing or cannot be parsed the way DHSVM parses it."""


@dataclass(frozen=True)
class Entry:
    section: str  # normalized with make_key_string
    key: str  # normalized with make_key_string
    value: str  # stripped value text, as DHSVM sees it
    lineno: int  # 1-based physical line number


def make_key_string(text: str) -> str:
    """Python port of ``MakeKeyString`` (GetInit.c:263-291)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\t":
            i += 1
        elif ch in _C_SPACE:
            out.append(ch)
            while i < n and text[i] in _C_SPACE:
                i += 1
        else:
            out.append(ch.upper() if "a" <= ch <= "z" else ch)
            i += 1
    return "".join(out)


def strip_line(text: str) -> str:
    """Python port of ``Strip`` (GetInit.c:235-261). A zero byte ends a text in C."""
    return text.partition("\0")[0].partition("#")[0].strip(_C_SPACE)


def _count_lines(text: str) -> int:
    """Python port of ``CountLines`` (GetInit.c:485-496). It keeps each character in a C ``char``,
    so where that has a sign, as on x86, a byte 0xFF looks like the end of the file. Where it has
    none, as on Linux for ARM, no byte does, and DHSVM never gets to the end."""
    end = text.find("\xff")
    return text.count("\n", 0, len(text) if end < 0 else end)


def _fgets_reads(text: str) -> list[tuple[int, str]]:
    """The (line number, chunk) pairs ``ReadInitFile`` actually reads."""
    limit = BUFSIZE - 1
    reads: list[tuple[int, str]] = []
    lineno, i, n = 1, 0, len(text)
    while i < n:
        j = text.find("\n", i, i + limit)
        end = j + 1 if j >= 0 else min(i + limit, n)
        reads.append((lineno, text[i:end]))
        if j >= 0:
            lineno += 1
        i = end
    return reads[: _count_lines(text)]


def c_int(text: str) -> int | None:
    """Value of ``CopyInt``/``strtol(text, &end, 0)``, or None if DHSVM rejects it."""
    m = re.fullmatch(r"[ \t\n\v\f\r]*([+-]?)(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)", text)
    if not m:
        return None
    digits = m.group(2)
    if digits[:2] in ("0x", "0X"):
        value = int(digits, 16)
    elif digits.startswith("0"):
        value = int(digits, 8)
    else:
        value = int(digits)
    return -value if m.group(1) == "-" else value


_FLOAT_RE = re.compile(  # what strtod takes: hexadecimal, decimal, infinity, NaN
    r"[ \t\n\v\f\r]*[+-]?(?:"
    r"0x(?:[0-9a-f]+\.?[0-9a-f]*|\.[0-9a-f]+)(?:p[+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?|inf(?:inity)?|nan)",
    re.IGNORECASE,
)


def _strtod(number: str) -> float:
    return float.fromhex(number) if "x" in number.lower() else float(number)


def c_float(text: str) -> float | None:
    """Value of ``CopyFloat``/``CopyDouble`` (strtod, whole value consumed), or None."""
    if not _FLOAT_RE.fullmatch(text):
        return None
    return _strtod(text)


def c_floats(text: str, n: int) -> list[float] | None:
    """Values of ``CopyFloat(Value, text, n)`` (GetInit.c:311-327): ``n`` numbers read
    one after another with ``strtod``. None if DHSVM rejects the entry, which it does
    when a number is missing or when anything follows the last one."""
    if n <= 0:  # nothing is read and nothing is checked
        return []
    pos, out = 0, []
    for _ in range(n):
        m = _FLOAT_RE.match(text, pos)
        if not m:
            return None
        out.append(_strtod(m.group(0)))
        pos = m.end()
    return out if pos == len(text) else None


_EPOCH = datetime(1970, 1, 1).toordinal()


def _atoi(text: str) -> int:
    m = re.match(r"[ \t\n\v\f\r]*([+-]?[0-9]+)", text)
    return int(m.group(1)) if m else 0


def scan_date(text: str) -> datetime | None:
    """Python port of ``SScanDate`` (Calendar.c:100-167), or None if DHSVM rejects it.

    Every non-digit character after the first one separates two numbers; they are
    read as month, day, year and then, if present, hour, minute and second. The
    usual form is ``MM/DD/YYYY-HH``.
    """
    numbers = _date_numbers(text)
    # DHSVM takes any year, also 0, which "7.5e-06" gives (July 5th, 06 h)
    return datetime(*numbers) if numbers and 1 <= numbers[0] <= 9999 else None


def scan_seconds(text: str) -> int | None:
    """The same date, of any year, in seconds since 1970."""
    numbers = _date_numbers(text)
    if numbers is None:
        return None
    year, month, day, hour, minute, second = numbers
    cycles, year = divmod(year - 2000, 400)  # of the calendar, 146,097 days each
    days = datetime(2000 + year, month, day).toordinal() - _EPOCH + 146097 * cycles
    return ((days * 24 + hour) * 60 + minute) * 60 + second


def _date_numbers(text: str) -> tuple[int, int, int, int, int, int] | None:
    """Year, month, day, hour, minute and second, or None if DHSVM rejects the date."""
    numbers: list[int] = []  # filled from the end of the string, as in the C code
    end = len(text)
    for i in range(len(text) - 1, 0, -1):
        if not ("0" <= text[i] <= "9"):
            numbers.append(_atoi(text[i + 1 : end]))
            end = i
    numbers.append(_atoi(text[:end]))
    if not 3 <= len(numbers) <= 6:  # Calendar.c:126
        return None
    month, day, year, *rest = reversed(numbers)
    hour, minute, second = (rest + [0, 0, 0])[:3]
    try:  # the range checks of Calendar.c:150-159; a year of the same length
        datetime(2000 + year % 400, month, day, hour, minute, second)
    except ValueError:
        return None
    return year, month, day, hour, minute, second


class DhsvmConfig:
    """A DHSVM INPUT file, parsed with DHSVM's own lookup rules."""

    def __init__(self, text: str, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.text = text
        self.entries: list[Entry] = []
        self.sections: list[tuple[str, int]] = []  # (normalized name, line number)
        self.headless: list[Entry] = []  # before the first section, where DHSVM never looks
        self.dropped: list[tuple[int, str]] = []  # neither a section nor an entry (GetInit.c:440)
        self.last_line = 0  # that DHSVM reads
        self._parse()

    @classmethod
    def read(cls, path: str | Path) -> DhsvmConfig:
        # latin-1 keeps a 1:1 byte/character mapping, like the C code
        return cls(Path(path).read_bytes().decode("latin-1"), path)

    # ----------------------------------------------------------------- parsing
    def _parse(self) -> None:
        section: str | None = None
        for lineno, chunk in _fgets_reads(self.text):
            self.last_line = lineno
            buf = strip_line(chunk)
            if buf.startswith("[") and "]" in buf:
                section = make_key_string(strip_line(buf[1 : buf.index("]")]))
                self.sections.append((section, lineno))
            elif "=" in buf:
                key, _, value = buf.partition("=")
                entry = Entry(section or "", make_key_string(strip_line(key)), strip_line(value),
                              lineno)
                # LocateSection never gets to what stands before the first section
                (self.headless if section is None else self.entries).append(entry)
            elif buf:
                self.dropped.append((lineno, buf))

    # ------------------------------------------------------------------ lookup
    def _section_index(self, section: str) -> int | None:
        target = make_key_string(section)
        for i, (name, _) in enumerate(self.sections):
            if name == target:
                return i
        return None

    def entry(self, section: str, key: str) -> Entry | None:
        """The entry DHSVM's ``GetInitString`` would return, or None."""
        idx = self._section_index(section)
        if idx is None:
            return None
        start = self.sections[idx][1]
        stop = self.sections[idx + 1][1] if idx + 1 < len(self.sections) else None
        target = make_key_string(key)
        for e in self.entries:
            if e.lineno <= start or (stop is not None and e.lineno >= stop):
                continue
            if e.key == target:
                return e
        return None

    def get(self, section: str, key: str, default: str | None = None) -> str | None:
        e = self.entry(section, key)
        return default if e is None else e.value

    def require(self, section: str, key: str) -> Entry:
        e = self.entry(section, key)
        if e is None or e.value == "":
            raise ConfigError(f"[{section}] {key!r} is missing or empty")
        return e

    def get_int(self, section: str, key: str) -> int:
        e = self.require(section, key)
        value = c_int(e.value)
        if value is None:
            raise ConfigError(f"line {e.lineno}: [{section}] {key} = {e.value!r} is not an "
                              "integer as DHSVM reads it (strtol base 0)")
        return value

    def get_uchar(self, section: str, key: str) -> int:
        return self.get_int(section, key) & 0xFF

    def get_float(self, section: str, key: str) -> float:
        e = self.require(section, key)
        value = c_float(e.value)
        if value is None:
            raise ConfigError(f"line {e.lineno}: [{section}] {key} = {e.value!r} is not a number")
        return value

    # ----------------------------------------------------------------- editing
    def with_value(self, section: str, key: str, value: str) -> DhsvmConfig:
        """A copy with the value of ``[section] key`` replaced (comment kept)."""
        e = self.entry(section, key)
        if e is None:
            raise ConfigError(f"[{section}] {key!r} not found; cannot set it")
        lines = self.text.split("\n")
        line = lines[e.lineno - 1]
        eq = line.index("=")
        rest = line[eq + 1 :]
        cut = rest.find("#")
        body, comment = (rest, "") if cut < 0 else (rest[:cut], rest[cut:])
        cr = "\r" if (not comment and body.endswith("\r")) else ""
        body = body[: len(body) - len(cr)] if cr else body
        lead = body[: len(body) - len(body.lstrip(" \t"))]
        new_body = lead + value
        if comment:
            new_body += " " * max(1, len(body) - len(new_body))
        lines[e.lineno - 1] = line[: eq + 1] + new_body + comment + cr
        return DhsvmConfig("\n".join(lines), self.path)

    def with_name(self, section: str, key: str, name: str) -> DhsvmConfig:
        """A copy in which the entry ``[section] key`` is called ``name``."""
        e = self.entry(section, key)
        if e is None:
            raise ConfigError(f"[{section}] {key!r} not found; cannot rename it")
        lines = self.text.split("\n")
        left, eq, right = lines[e.lineno - 1].partition("=")
        words = left.rstrip()
        lines[e.lineno - 1] = name.ljust(len(words)) + left[len(words):] + eq + right
        return DhsvmConfig("\n".join(lines), self.path)

    def without(self, section: str, key: str) -> DhsvmConfig:
        """A copy without the line of ``[section] key``."""
        e = self.entry(section, key)
        if e is None:
            raise ConfigError(f"[{section}] {key!r} not found; cannot take it out")
        lines = self.text.split("\n")
        del lines[e.lineno - 1]
        return DhsvmConfig("\n".join(lines), self.path)

    def with_entry(self, section: str, key: str, value: str) -> DhsvmConfig:
        """A copy with the value of ``[section] key`` replaced, or with the entry added as the
        first of its section if there is none."""
        if self.entry(section, key) is not None:
            return self.with_value(section, key, value)
        idx = self._section_index(section)
        if idx is None:
            raise ConfigError(f"the INPUT has no section [{section}]")
        lines = self.text.split("\n")
        cr = "\r" * lines[self.sections[idx][1] - 1].endswith("\r")
        lines.insert(self.sections[idx][1], f"{key} = {value}{cr}")
        return DhsvmConfig("\n".join(lines), self.path)

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_bytes(self.text.encode("latin-1"))
        return path
