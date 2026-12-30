"""The grids of EF5, read as EF5 reads them. The last tests ask EF5's own readers."""

from __future__ import annotations

import random
import re
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
from ef5_setups import NODATA, at_place, read_with

from wader.core import InputProblem
from wader.models.ef5.control import Basic
from wader.models.ef5.grids import (
    Unreadable,
    read_asc,
    read_bif,
    read_grid,
    read_tif,
    why_unreadable,
    write_asc,
    write_tif,
)
from wader.models.ef5.network import _project

HEAD = b"ncols 3\nnrows 2\nxllcorner 1.5\nyllcorner -2\ncellsize 0.5\nNODATA_value -9999\n"


def some_grid(rows: int = 40, columns: int = 60) -> np.ndarray:
    data = np.arange(rows * columns, dtype="f4").reshape(rows, columns) / 7
    data[2:5, 3:9] = NODATA
    return data


def test_both_formats_give_back_what_was_written(tmp_path):
    data = some_grid()
    for write, read, name in ((write_tif, read_tif, "a.tif"), (write_asc, read_asc, "a.asc")):
        write(tmp_path / name, data, at_place(data))
        got = read(tmp_path / name)
        assert np.array_equal(got.data, data), name
        assert (got.nodata, got.cell, got.left, got.top) == (-9999, 100, 500_000, 4_000_000)
        assert got.there.sum() == data.size - 18


def test_what_an_ascii_grid_has_to_have(tmp_path):
    path = tmp_path / "a.asc"
    path.write_bytes(HEAD + b"1 2 3\n4 5 6\n")
    assert read_asc(path).data.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert read_asc(path).top == -1
    path.write_bytes(HEAD.replace(b"NODATA_value -9999\n", b"") + b"1 2 3\n4 5 6\n")
    assert read_asc_fails(path, InputProblem) == "holds 4 numbers for 2 x 3 cells"  # 1 is a word, 2
    # the missing value
    path.write_bytes(HEAD.replace(b"cellsize 0.5", b"cellsize x") + b"1 2 3\n4 5 6\n")
    assert read_asc_fails(path, Unreadable) == "its head lacks the cell size"
    path.write_bytes(HEAD + b"1 2 3\n4,5 5 6\n")
    assert read_asc_fails(path, InputProblem) == "holds 4 numbers for 2 x 3 cells"


def read_asc_fails(path: Path, how: type) -> str:
    with pytest.raises(how) as got:
        read_asc(path)
    return str(got.value).removeprefix(f"{path} ").partition(";")[0]


def tiff(tags: dict[int, tuple[int, int, bytes]], data: bytes = b"") -> bytes:
    """A small TIFF file with these tags; the data stand behind them."""
    size = 8 + 2 + 12 * len(tags) + 4
    extra = b""
    entries = b""
    for tag, (kind, count, value) in sorted(tags.items()):
        if len(value) > 4:
            entries += struct.pack("<HHII", tag, kind, count, size + len(extra))
            extra += value
        else:
            entries += struct.pack("<HHI4s", tag, kind, count, value)
    return struct.pack("<2sHIH", b"II", 42, 8, len(tags)) + entries + bytes(4) + extra + data


def test_which_geotiffs_ef5_takes(tmp_path):
    path = tmp_path / "a.tif"

    def short(n: int) -> tuple[int, int, bytes]:
        return 3, 1, struct.pack("<H", n)

    good = {256: short(3), 257: short(2), 258: short(32), 277: short(1), 339: short(3)}
    for change, says in (
            ({258: short(64)},
             "is not Float32 with one band, but 64-bit floating point with 1 band"),
            ({339: short(2), 258: short(16)},
             "is not Float32 with one band, but 16-bit whole numbers with 1 band"),
            ({277: short(3)},
             "is not Float32 with one band, but 32-bit floating point with 3 bands"),
            ({322: short(256)}, "is stored in tiles, not in strips"), ({}, None)):
        path.write_bytes(tiff(good | change))
        assert why_unreadable(path, "tif") == says
    with pytest.raises(InputProblem, match="says nothing of where it lies"):
        read_tif(path)
    path.write_bytes(b"GIF89a")
    assert why_unreadable(path, "tif") == "is not a TIFF file"
    assert why_unreadable(tmp_path / "none.tif", "tif") == "does not exist"
    assert why_unreadable(path, "trmmv7") == "EF5 has no reader for TYPE=TRMMV7"
    assert why_unreadable(path, "mrms") is None  # wader does not look into these


# -------------------------------------------------------------------- EF5's readers
def line(path: Path) -> str:
    """What ``ef5_reads grid`` prints for a grid."""
    try:
        g = read_grid(path, path.suffix[1:])
    except Unreadable:
        return "@none"
    crc = zlib.crc32(np.ascontiguousarray(g.data, "<f4").tobytes())
    place = " ".join(f"{name}={getattr(g, name):.17g}"
                     for name in ("cell", "left", "top", "bottom", "right"))
    return f"@grid {g.shape[0]} {g.shape[1]} {place} nodata={g.nodata:.9g} crc={crc:08x}"


def compare(reader: Path, paths: list[Path]) -> None:
    for path, theirs in zip(paths, read_with(reader, "grid", paths), strict=True):
        mine = line(path)
        if path.suffix == ".bif":  # EF5 leaves what stood in its memory as the missing value
            theirs, mine = [re.sub(r"nodata=\S+ ", "", t) for t in theirs], mine.replace(
                "nodata=nan ", "")
        assert theirs == [mine], path.name


def test_ef5_reads_the_grids_of_the_case_the_same(ef5_reads, camp_branch):
    paths = sorted(p for p in camp_branch.parent.rglob("*") if p.suffix in (".tif", ".asc"))
    assert len(paths) == 491
    compare(ef5_reads, paths)


def test_ef5_reads_geotiffs_of_every_kind_the_same(ef5_reads, tmp_path):
    """Four compressions, three predictors, both orders of bytes, BigTIFF, and strips of one row to
    all of them, with a missing value and without, written by libtiff."""
    subprocess.run([ef5_reads, "tiffs", tmp_path], check=True)
    paths = sorted(tmp_path.glob("*.tif"))
    assert len(paths) == 176
    compare(ef5_reads, paths)
    # libtiff itself mixes up the bytes when it writes predictor 3 row by row in the other order
    assert len({line(p).split("crc=")[1] for p in paths if "_3_wb" not in p.name}) == 1


def test_ef5_reads_cut_files_the_same(ef5_reads, tmp_path):
    """A download that broke off: EF5 takes the rows that are there, and no data for the others."""
    data, paths = some_grid(), []
    rows, columns = data.shape

    def long(n: int) -> tuple[int, int, bytes]:
        return 4, 1, struct.pack("<I", n)

    tags = {256: long(columns), 257: long(rows), 258: long(32), 259: long(1), 273: long(0),
            277: long(1), 278: long(rows), 279: long(data.nbytes), 339: long(3),
            33550: (12, 3, struct.pack("<3d", 100, 100, 0)),
            33922: (12, 6, struct.pack("<6d", 0, 0, 0, 500_000, 4_000_000, 0))}
    tags[273] = long(len(tiff(tags)))
    whole = tiff(tags, data.tobytes())
    write_asc(tmp_path / "whole.asc", data, at_place(data))
    rng = random.Random(4)
    for k in range(60):
        paths.append(tmp_path / f"cut_{k}.tif")
        paths[-1].write_bytes(whole[:rng.randrange(len(whole) - data.nbytes, len(whole))])
    head = (tmp_path / "whole.asc").read_bytes()
    for k in range(1, head.index(b"NODATA"), 3):
        paths.append(tmp_path / f"cut_{k}.asc")
        paths[-1].write_bytes(head[:k])
    compare(ef5_reads, paths)
    # libtiff reads such a file in pieces of 8 KB, which are 34 rows here
    tifs = [read_tif(p).data for p in paths if p.suffix == ".tif"]
    assert {int(np.isfinite(data).any(1).sum()) for data in tifs} == {0, 34}


def test_ef5_reads_bif_the_same(ef5_reads, tmp_path):
    """The binary format of EF5, which has a missing value that EF5 does not read."""
    data = some_grid(5, 6)
    path = tmp_path / "a.bif"
    path.write_bytes(struct.pack("<iiffff26x", 6, 5, 1.5, -2, 0.01, -9999) + data.tobytes())
    compare(ef5_reads, [path])
    assert read_bif(path).data.tolist() == data.tolist()


def test_ef5_finds_places_the_same(ef5_reads, tmp_path):
    """The cell of a place, also on the edge of the grid and between two cells, and the place of a
    gauge in the projection of EF5."""
    data = some_grid(12, 9)
    path = tmp_path / "a.tif"
    write_tif(path, data, at_place(data, 28.15774))
    grid = read_tif(path)
    rng = np.random.default_rng(6)
    x = np.concatenate((rng.uniform(grid.left - 60, grid.right + 60, 300),
                        grid.left + 28.15774 * np.arange(-1, 11)))
    y = np.concatenate((rng.uniform(grid.bottom - 60, grid.top + 60, 300),
                        grid.top - 28.15774 * np.arange(12)))
    pairs = [f"{v:.17g}" for pair in zip(x, y, strict=True) for v in pair]
    got = subprocess.run([ef5_reads, "place", path, *pairs], capture_output=True, text=True)
    theirs = [tuple(map(int, words.split()[1:])) for words in got.stdout.splitlines()
              if words.startswith("@at")]
    mine = [(int(c), int(r), int(i)) for c, r, i in zip(*grid.at(x, y), strict=True)]
    assert len(theirs) == len(x) and theirs == mine

    assert Basic("", "", "", "laea", True, True).projection == "laea"
    for lon, lat in ((-83.55, 35.17), (-120.9, 47.8), (-100, 45), (-70.25, 25.5)):
        got = subprocess.run([ef5_reads, "project", str(lon), str(lat)], capture_output=True,
                             text=True)
        theirs = [float(v) for v in got.stdout.split("@at")[1].split()]
        mine = _project(np.float32(lon), np.float32(lat))
        assert theirs == [float(f"{v:.9g}") for v in mine]
