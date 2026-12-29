"""EF5's grid files: ESRI ASCII, GeoTIFF and BIF, read as EF5 reads them.

EF5 returns no grid for a file that it cannot open or whose head it does not like (``Unreadable``
here). What it makes of that depends on the file: the DEM ends the run, a grid of rain counts as
missing. It takes many files that are not what they seem, too:

* The words in the head of an ASCII grid are skipped, not read. Without a line for the missing
  value, the first two numbers of the grid are taken for it (AscGrid.cpp:85-120).
* A GeoTIFF has to hold one band of Float32 in strips (TifGrid.cpp:91-109). EF5 asks libtiff for
  the second band (TifGrid.cpp:168), which does no harm unless the file says that its bands lie
  one after the other (PlanarConfiguration 2): then every cell is without a value, and EF5 has
  turned the messages of libtiff off (TifGrid.cpp:37).
* The place of a GeoTIFF comes from two tags, ModelTiepoint and ModelPixelScale. Without them EF5
  reads memory that it never set (TifGrid.cpp:115-119, 156-160).

Source references are to chrimerss/EF5@ac5b513 (src/).
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from wader.core.rules import InputProblem
from wader.models.ef5.control import atof, single

NONE = np.float32(np.nan)  # the missing value of a GeoTIFF without one (TifGrid.cpp:154)
MOST_CELLS = 2**31  # 200 times the continental United States at 1 km; more is a broken file


class Unreadable(Exception):
    """EF5 gets no grid from this file."""


@dataclass
class Grid:
    data: np.ndarray  # float32, the first row in the north
    nodata: np.float32
    cell: float
    left: float
    top: float
    bottom: float
    right: float
    tags: dict[int, tuple[int, int, bytes]] = field(default_factory=dict)  # of a GeoTIFF

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    @property
    def there(self) -> np.ndarray:
        """Cells with a value. EF5 compares with ``!=``, so without a missing value all have one,
        even those that are no number."""
        return self.data != self.nodata

    def corner(self, column: np.ndarray, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``GetRefLoc`` (Grid.h:72-76): the upper left corner of a cell, not its middle."""
        column, row = np.asarray(column, "f4"), np.asarray(row, "f4")
        return ((column.astype("f8") * self.cell + self.left).astype("f4"),
                (self.top - row.astype("f8") * self.cell).astype("f4"))

    def at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``GetGridLoc`` (Grid.h:44-70): column and row of a place, and whether it is inside."""
        x, y = np.asarray(x, "f4").astype("f8"), np.asarray(y, "f4").astype("f8")
        across = ((x - self.left).astype("f4").astype("f8") / self.cell).astype("f4")
        down = ((self.top - y).astype("f4").astype("f8") / self.cell).astype("f4")
        rows, columns = self.shape
        inside = ~((self.left > x) | (self.right < x) | (self.bottom > y) | (self.top < y))
        with np.errstate(invalid="ignore"):
            return (np.clip(across.astype("i8"), 0, columns - 1),
                    np.clip(down.astype("i8"), 0, rows - 1), inside)


def read_grid(path: Path, kind: str) -> Grid:
    """The grid in a file of a kind, ``asc``, ``tif`` or ``bif``. Raises ``Unreadable``."""
    return {"asc": read_asc, "tif": read_tif, "bif": read_bif}[kind](path)


def why_unreadable(path: Path, kind: str) -> str | None:
    """Why EF5 gets no grid from a file, from its head alone; None if it gets one."""
    try:
        if kind == "asc":
            with _open(path) as f:
                _asc_head(f.read(4096))
        elif kind == "tif":
            _supported(_tags(path)[0])
        elif kind == "bif":
            _bif_head(path)
        elif kind == "trmmv7":  # PrecipReader.cpp:51-55
            return "EF5 has no reader for TYPE=TRMMV7"
        else:  # wader does not look into the compressed files of MRMS and TRMMRT
            _open(path).close()
    except Unreadable as exc:
        return str(exc)
    return None


def _open(path: Path):
    try:
        return open(path, "rb")
    except OSError as exc:
        what = "does not exist" if isinstance(exc, FileNotFoundError) else "cannot be opened"
        raise Unreadable(what) from exc


# --------------------------------------------------------------------------- ASCII
_HEAD_NUMBER = rb"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[iI][nN][fF]|[nN][aA][nN])"
_HEAD = tuple(re.compile(rb"\s*\S++\s*(" + number + rb")")
              for number in [rb"[+-]?\d+"] * 2 + [_HEAD_NUMBER] * 4)
_HEAD_NAMES = ("number of columns", "number of rows", "left edge", "lower edge", "cell size",
               "missing value")


def _asc_head(data: bytes) -> tuple[list[float], int]:
    """``fscanf("%*s %ld")`` and so on for six words and numbers (AscGrid.cpp:85-120)."""
    numbers, at = [], 0
    for name, pattern in zip(_HEAD_NAMES, _HEAD, strict=True):
        m = pattern.match(data, at)
        if not m:
            raise Unreadable(f"its head lacks the {name}")
        numbers.append(float(m[1]))
        at = m.end()
    return numbers, at


def _numbers(words: list[bytes]) -> np.ndarray:
    """What ``fscanf("%f")`` reads word by word. A word that is no number ends it for good."""
    try:
        return np.array(words, "S").astype("f8")
    except ValueError:
        whole = re.compile(_HEAD_NUMBER)
        end = next(k for k, w in enumerate(words) if not whole.fullmatch(w))
        start = whole.match(words[end])  # such as the 1 of "1,5"
        return np.array([float(w) for w in [*words[:end], *([start[0]] if start else [])]], "f8")


def read_asc(path: Path) -> Grid:
    """``ReadFloatAscGrid`` (AscGrid.cpp:68-156)."""
    with _open(path) as f:
        data = f.read()
    (columns, rows, left, bottom, cell, nodata), at = _asc_head(data)
    columns, rows = int(columns), int(rows)
    if columns < 1 or rows < 1 or rows * columns > MOST_CELLS:
        raise InputProblem(f"{path} says that it has {columns} columns and {rows} rows")
    values = _numbers(data[at:].split(None, rows * columns)[: rows * columns])
    if len(values) < rows * columns:
        raise InputProblem(f"{path} holds {len(values)} numbers for {rows} x {columns} cells; "
                           "EF5 takes the rest from memory that it never set")
    with np.errstate(over="ignore"):
        cells = values.astype("f4").reshape(rows, columns)
    return Grid(cells, single(nodata), cell, left, bottom + rows * cell, bottom,
                left + columns * cell)


# ------------------------------------------------------------------------- GeoTIFF
WIDTH, LENGTH, BITS, COMPRESSION, OFFSETS, SAMPLES, ROWS_PER_STRIP, COUNTS, PLANAR, PREDICTOR, \
    TILE_WIDTH, FORMAT = 256, 257, 258, 259, 273, 277, 278, 279, 284, 317, 322, 339
SCALE, TIEPOINT, GEO_KEYS, NODATA = 33550, 33922, (34735, 34736, 34737), 42113
_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4,
          16: 8, 17: 8, 18: 8}
_CODES = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I", 16: "Q",
          17: "q", 18: "Q"}


class _Tags(dict):
    """The tags of the first image of a TIFF file: number -> (type, count, bytes)."""

    order = "<"

    def numbers(self, tag: int) -> tuple:
        kind, count, raw = self.get(tag, (3, 0, b""))
        return struct.unpack(f"{self.order}{count}{_CODES[kind]}", raw) if kind in _CODES else ()

    def one(self, tag: int, default: int) -> int:
        return next(iter(self.numbers(tag)), default)


def _tags(path: Path, whole: bool = False) -> tuple[_Tags, bytes]:
    """The tags of a TIFF file, and with ``whole`` all its bytes."""
    with _open(path) as f:
        data = f.read() if whole else b""

        def part(at: int, size: int) -> bytes:
            if whole:
                return data[at: at + size]
            f.seek(at)
            return f.read(size)

        try:
            head = part(0, 16)
            tags = _Tags()
            tags.order = {b"II": "<", b"MM": ">"}[head[:2]]
            big = {42: False, 43: True}[struct.unpack(tags.order + "H", head[2:4])[0]]
            word, count_code, entry = ("Q", "Q", 20) if big else ("I", "H", 12)
            at = struct.unpack_from(tags.order + word, head, 8 if big else 4)[0]
            size = struct.calcsize(tags.order + count_code)
            n = struct.unpack(tags.order + count_code, part(at, size))[0]
            table = part(at + size, n * entry)
            for k in range(n):
                tag, kind, count = struct.unpack_from(f"{tags.order}HH{word}", table, k * entry)
                length = _SIZES.get(kind, 1) * count
                value = table[k * entry + (12 if big else 8): (k + 1) * entry]
                if length > len(value):
                    value = part(struct.unpack(tags.order + word, value)[0], length)
                if len(value) >= length:
                    tags.setdefault(tag, (kind, count, value[:length]))
        except (KeyError, struct.error, OSError, OverflowError, MemoryError) as exc:
            raise Unreadable("is not a TIFF file") from exc
    return tags, data


def _supported(tags: _Tags) -> None:
    """What ``ReadFloatTifGrid`` accepts (TifGrid.cpp:91-109)."""
    form, bits, samples = tags.one(FORMAT, 0), tags.one(BITS, 0), tags.one(SAMPLES, 0)
    if (form, bits, samples) != (3, 32, 1):
        kind = {1: "unsigned whole numbers", 2: "whole numbers", 3: "floating point"}
        raise Unreadable(f"is not Float32 with one band, but {bits}-bit "
                         f"{kind.get(form, 'numbers')} with {samples} band"
                         f"{'s' * (samples != 1)}")
    if TILE_WIDTH in tags:
        raise Unreadable("is stored in tiles, not in strips")


def read_tif(path: Path) -> Grid:
    """``ReadFloatTifGrid`` (TifGrid.cpp:74-179)."""
    tags, data = _tags(path, whole=True)
    _supported(tags)
    rows, columns = tags.one(LENGTH, 0), tags.one(WIDTH, 0)
    if not 0 < rows * columns <= MOST_CELLS:
        raise InputProblem(f"{path} says that it has {rows} x {columns} cells")
    scale, tie = tags.numbers(SCALE), tags.numbers(TIEPOINT)
    if len(scale) < 2 or len(tie) < 5:
        raise InputProblem(f"{path} says nothing of where it lies; EF5 takes that from memory that "
                           "it never set")
    text = tags[NODATA][2].partition(b"\0")[0].decode("latin-1") if NODATA in tags else None
    nodata = NONE if text is None else single(atof(text))
    cells = np.full((rows, columns), nodata, "f4")
    if tags.one(PLANAR, 1) == 1:
        try:
            _strips(tags, data, cells)
        except InputProblem as exc:
            raise InputProblem(f"{path}: {exc}") from exc
    return Grid(cells, nodata, scale[0], tie[3], tie[4], tie[4] - scale[1] * rows,
                tie[3] + scale[0] * columns, dict(tags))


def _strips(tags: _Tags, data: bytes, cells: np.ndarray) -> None:
    """Fill in the rows that libtiff can read. The others keep the missing value
    (TifGrid.cpp:167-173)."""
    rows, columns = cells.shape
    per_strip = min(tags.one(ROWS_PER_STRIP, rows), rows)
    how, predictor = tags.one(COMPRESSION, 1), tags.one(PREDICTOR, 1)
    unpack = {1: lambda raw, *_: raw, 5: _lzw, 8: _inflate, 32946: _inflate,
              32773: _packbits}.get(how)
    if unpack is None or predictor not in (1, 2, 3):
        raise InputProblem(f"wader cannot read TIFF compression {how}, predictor {predictor}")
    width = 4 * columns
    offsets, counts = tags.numbers(OFFSETS), tags.numbers(COUNTS)
    if how == 1 and len(offsets) == 1:  # libtiff takes such a strip in pieces of at most 8 KB
        per_strip = min(per_strip, max(1, 8192 // width))
        offsets = range(offsets[0], offsets[0] + width * rows, width * per_strip)
        counts = [width * min(per_strip, rows - k * per_strip) for k in range(len(offsets))]
    for k, (at, count) in enumerate(zip(offsets, counts, strict=False)):
        first = k * per_strip
        want = min(per_strip, rows - first)
        raw = data[at: at + count]
        if want <= 0 or len(raw) < count:  # libtiff gives nothing of a strip that is cut
            continue
        got = np.frombuffer(unpack(raw, width, want)[: want * width], "u1")
        got = got[: len(got) // width * width].reshape(-1, width)
        if how not in (1, 32773) and predictor == 3:
            # the bytes of a row are stored apart, the highest first, as differences
            got = np.cumsum(got, axis=1, dtype="u1").reshape(-1, 4, columns).transpose(0, 2, 1)
            values = np.ascontiguousarray(got).view(">f4")[..., 0]
        elif how not in (1, 32773) and predictor == 2:
            whole = np.ascontiguousarray(got).view(tags.order + "u4")
            values = np.cumsum(whole, axis=1, dtype="u4").view("f4")
        else:
            values = np.ascontiguousarray(got).view(tags.order + "f4")
        cells[first: first + len(values)] = values


# Each of these gives as much of a strip as can be unpacked: libtiff hands over the rows that come
# before an error.
def _inflate(raw: bytes, width: int, rows: int) -> bytes:
    out, unpacker, size, need = bytearray(), zlib.decompressobj(), 1024, width * rows
    i = 0
    while i < len(raw) and not unpacker.eof and len(out) <= need:
        before = unpacker.copy()
        try:
            out += unpacker.decompress(raw[i: i + size])
        except zlib.error:
            if size > 1:  # go on byte by byte up to the error
                unpacker, size = before, 1
                continue
            if len(out) == need:  # the checksum is wrong, which costs the last row
                del out[-width:]
            break
        i += size
    return bytes(out)


def _packbits(raw: bytes, width: int, rows: int) -> bytes:
    out, i = bytearray(), 0
    for _ in range(rows):
        room = width  # a run that is too long for its row is cut
        while room > 0 and i < len(raw):
            n = raw[i]
            i += 1
            if n < 128:
                n = min(n + 1, room)
                part = raw[i: i + n]
                if len(part) < n:
                    return bytes(out)
                i += n
            elif n > 128:
                n = min(257 - n, room)
                part = raw[i: i + 1] * n
                if not part:
                    return bytes(out)
                i += 1
            else:
                continue
            out += part
            room -= n
        if room:
            break
    return bytes(out)


def _lzw(raw: bytes, width: int, rows: int) -> bytes:
    """TIFF's LZW: codes of 9 to 12 bits, the highest bit first, that grow one code early."""
    out, table, size, held, bits, last = bytearray(), [], 9, 0, 0, b""
    for byte in raw:
        held, bits = held << 8 | byte, bits + 8
        if bits < size:
            continue
        bits -= size
        code, held = held >> bits, held & (1 << bits) - 1
        if code == 256:
            table, size, last = [bytes([b]) for b in range(256)] + [b"", b""], 9, b""
            continue
        if code == 257 or not table:
            break
        if code < len(table):
            word = table[code]
        elif code == len(table) and last:
            word = last + last[:1]
        else:
            break
        out += word
        if len(out) >= width * rows:
            break
        if last and len(table) < 4096:
            table.append(last + word[:1])
        last = word
        size = min(max(9, (len(table) + 1).bit_length()), 12)
    return bytes(out)


def write_tif(path: Path, data: np.ndarray, like: Grid) -> None:
    """A GeoTIFF that EF5 reads, at the place of another grid, with its missing value."""
    data = np.asarray(data, "<f4")
    rows, columns = data.shape
    raw = data.tobytes()
    tags = {
        WIDTH: (4, (columns,)), LENGTH: (4, (rows,)), BITS: (3, (32,)), COMPRESSION: (3, (1,)),
        262: (3, (1,)), OFFSETS: (4, (8,)), SAMPLES: (3, (1,)), ROWS_PER_STRIP: (4, (rows,)),
        COUNTS: (4, (len(raw),)), PLANAR: (3, (1,)), FORMAT: (3, (3,)),
        SCALE: (12, (like.cell, like.cell, 0.0)),
        TIEPOINT: (12, (0.0, 0.0, 0.0, like.left, like.top, 0.0)),
    }
    packed = {tag: (kind, len(v), struct.pack(f"<{len(v)}{_CODES[kind]}", *v))
              for tag, (kind, v) in tags.items()}
    if like.tags and struct.unpack("<H", like.tags[BITS][2])[0] == 32:  # of a file in this order
        packed |= {tag: like.tags[tag] for tag in GEO_KEYS if tag in like.tags}
    if not np.isnan(like.nodata):
        text = f"{float(like.nodata):.17g}\0".encode()
        packed[NODATA] = (2, len(text), text)
    entries, extra = b"", b""
    after = 8 + len(raw) + 2 + 12 * len(packed) + 4  # behind the table of the tags
    for tag, (kind, count, value) in sorted(packed.items()):
        if len(value) > 4:
            place, extra = after + len(extra), extra + value + b"\0" * (len(value) % 2)
            value = struct.pack("<I", place)
        entries += struct.pack("<HHI4s", tag, kind, count, value)
    path.write_bytes(b"II*\0" + struct.pack("<I", 8 + len(raw)) + raw
                     + struct.pack("<H", len(packed)) + entries + b"\0" * 4 + extra)


# ----------------------------------------------------------------------------- BIF
_BIF = struct.Struct("<iiffff26x")  # BifGrid.h:8-16


def _bif_head(path: Path) -> tuple:
    with _open(path) as f:
        head = f.read(_BIF.size)
        if len(head) < _BIF.size:
            raise Unreadable("is shorter than the head of a BIF file")
        columns, rows, *place = _BIF.unpack(head)
        f.seek(0, 2)
        if columns < 0 or rows < 0 or f.tell() < _BIF.size + 4 * columns * rows:
            raise Unreadable(f"is too short for {rows} x {columns} cells")
    return columns, rows, *place


def read_bif(path: Path) -> Grid:
    """``ReadFloatBifGrid`` (BifGrid.cpp:6-69). EF5 does not keep its missing value."""
    columns, rows, left, bottom, cell, _ = _bif_head(path)
    cells = np.fromfile(path, "<f4", rows * columns, offset=_BIF.size).reshape(rows, columns)
    return Grid(cells, NONE, cell, left, bottom + rows * cell, bottom, left + columns * cell)


def write_asc(path: Path, data: np.ndarray, like: Grid) -> None:
    """An ASCII grid at the place of another one, with its missing value."""
    rows, columns = data.shape
    head = (f"ncols {columns}\nnrows {rows}\nxllcorner {like.left!r}\nyllcorner {like.bottom!r}\n"
            f"cellsize {like.cell!r}\nNODATA_value {float(like.nodata):.9g}\n")
    lines = (" ".join(f"{v:.9g}" for v in row) for row in np.asarray(data, "f4").tolist())
    path.write_text(head + "\n".join(lines) + "\n")
