#!/usr/bin/env python3
"""Make the Camp Branch case for EF5 from the tables in this directory.

    python cases/camp_branch/make.py DIR

It writes ``DIR/ef5``, the folder in which EF5 is started: ``control.txt`` and the terrain as they
are here, and the numbers of ``parameters/`` and ``weather/`` as the 488 GeoTIFFs that
``control.txt`` names. README.md says where they come from.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from wader.models.ef5.grids import Grid, read_grid, write_tif

HERE = Path(__file__).resolve().parent
SHA256 = "236d72f71012acf9ca1a660aa8ee589ee8bb570278cb48a6c64510fa9e8455eb"  # see make()
NODATA = np.float32(-9999)  # outside the basin
CELL, LEFT, TOP = 28.15774009521518, 266563.31020288507, 3896450.566563868  # EPSG:32617
# parameters with one number for all cells: mm, the exponent of the infiltration curve, mm/h
ONE_NUMBER = {"wm": 123.0, "b": 4.7393365, "fc": 18.828}
# model type 1 (projected), cells as areas, EPSG:32617, metres
GEO_KEYS = (1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 32617, 3076, 0, 1, 9001)


def grids(basin: np.ndarray) -> Iterator[tuple[str, np.ndarray]]:
    """The name of each GeoTIFF and its numbers, in the order of the names."""
    parameters = {name: np.where(basin, np.float32(value), NODATA)
                  for name, value in ONE_NUMBER.items()}
    for path in (HERE / "parameters").glob("*.asc"):  # 0 is outside the basin in these
        parameters[path.stem] = np.where(basin, read_grid(path, "asc").data, NODATA)
    for name in sorted(parameters):
        yield f"parameters/{name}.tif", parameters[name]
    cells = read_grid(HERE / "weather" / "cells.asc", "asc").data.astype(int)
    for kind in ("pet", "precip"):
        with open(HERE / "weather" / f"{kind}.csv", newline="") as f:
            for time, *amounts in list(csv.reader(f))[1:]:
                yield f"{kind}/{kind}_{time}.tif", np.array([NODATA, *amounts], "f4")[cells]


def make(root: Path) -> Path:
    """Write the case below ``root``, and return its control file. The checksum is that of the
    names and numbers of the GeoTIFFs which the preprocessor has written."""
    work = root / "ef5"
    for folder in ("parameters", "precip", "pet", "output", "states"):  # EF5 makes no folders
        (work / folder).mkdir(parents=True, exist_ok=True)
    shutil.copytree(HERE / "terrain", work / "terrain", dirs_exist_ok=True)
    shutil.copyfile(HERE / "control.txt", work / "control.txt")
    dem = read_grid(work / "terrain" / "dem.asc", "asc")
    rows, columns = dem.shape
    place = Grid(dem.data, NODATA, CELL, LEFT, TOP, TOP - rows * CELL, LEFT + columns * CELL, {
        258: (3, 1, struct.pack("<H", 32)),
        34735: (3, len(GEO_KEYS), struct.pack(f"<{len(GEO_KEYS)}H", *GEO_KEYS))})
    digest = hashlib.sha256()
    for name, numbers in grids(dem.there):
        write_tif(work / name, numbers, place)
        digest.update(name.encode() + numbers.astype("<f4").tobytes())
    if digest.hexdigest() != SHA256:
        raise SystemExit(f"the numbers in {HERE} are not those of the preprocessor")
    return work / "control.txt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make the Camp Branch case for EF5.")
    parser.add_argument("dir", type=Path)
    print(make(parser.parse_args().dir))
