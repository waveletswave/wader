#!/usr/bin/env python3
"""Run DHSVM on the fetched Lawler case and compare with the output that PNNL ships.

Runs the three setups (gap, forest, opening) over their whole period, 10,897 steps of half an
hour, in less than a second each. The run directory is ``<case>/run/<setup>/``: two levels below
the case root, as the INPUT files' ``../../TestCase/...`` paths require. The INPUT there differs
from PNNL's only in ``[OUTPUT] Output Directory``, which does not exist upstream: ``output/``.

Checks after each run:

* DHSVM exits with status 0 and prints "END OF MODEL RUN";
* its output is that of ``output_reference/``: Mass.Balance, Stream.Flow and Streamflow.Only are
  the same byte for byte, Mass.Final.Balance but for empty lines, saturation_extent.txt is the
  last of the runs in PNNL's file (DHSVM adds to it, DHSVM-RUN-003), and Aggregated.Values has the
  same numbers in every column but one.

That column is PotTransp.Story0, the potential transpiration of the trees. In PNNL's files it is
smaller by 1800 x 1800, the square of the time step in seconds: their DHSVM is from between
9bd7e96 (2019-06-27), which divided it by the time step, and 902bb2a (2021-06-10), which
multiplies by it. Pixel.CENTER is not compared, because its columns have changed as well.

A summary is written to ``<run>/summary.json``, and the last line of stdout is the case root.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from wader.cache import dhsvm_executable, lawler_dir
from wader.models.dhsvm.config import DhsvmConfig

SAME = ("Mass.Balance", "Stream.Flow", "Streamflow.Only")
OTHER_UNIT = {"PotTransp.Story0": 1800.0**2}  # column of Aggregated.Values: ours / PNNL's
DIGITS = 2e-5  # of a number with six digits, relative


def filled(path: Path) -> list[bytes]:
    return [line for line in path.read_bytes().splitlines() if line.strip()]


def table(path: Path) -> list[list[str]]:
    return [line.split() for line in path.read_text().splitlines()]


def compare_columns(ours: Path, theirs: Path) -> dict[str, list[float]]:
    """The columns of Aggregated.Values that differ, with the least and greatest quotient of our
    numbers and PNNL's. An empty list: the numbers have no common factor, or are not comparable."""
    a, b = table(ours), table(theirs)
    if a[0] != b[0] or len(a) != len(b):
        return {"(all)": []}
    out = {}
    for j, name in enumerate(a[0]):
        pairs = [(x[j], y[j]) for x, y in zip(a[1:], b[1:], strict=True)]
        if all(x == y for x, y in pairs):
            continue
        numbers = [(float(x), float(y)) for x, y in pairs]
        quotients = [x / y for x, y in numbers if y]
        zeros = all((x == 0) == (y == 0) for x, y in numbers)
        out[name] = [min(quotients), max(quotients)] if quotients and zeros else []
    return out


def compare(ours: Path, theirs: Path) -> tuple[list[str], dict]:
    """What is not as in PNNL's output, in words, and the numbers for the summary."""
    problems = [f"{name} differs" for name in SAME
                if (ours / name).read_bytes() != (theirs / name).read_bytes()]
    if filled(ours / "Mass.Final.Balance") != filled(theirs / "Mass.Final.Balance"):
        problems.append("Mass.Final.Balance differs")
    extent, all_runs = ((d / "saturation_extent.txt").read_bytes() for d in (ours, theirs))
    if not all_runs.endswith(extent):
        problems.append("saturation_extent.txt is not the last run of PNNL's")
    columns = compare_columns(ours / "Aggregated.Values", theirs / "Aggregated.Values")
    for name, quotients in columns.items():
        factor = OTHER_UNIT.get(name)
        if not (factor and quotients and
                all(abs(q / factor - 1) < DIGITS for q in quotients)):
            problems.append(f"Aggregated.Values: {name} differs")
    return problems, {"other_columns": columns,
                      "runs_in_reference_extent": all_runs.count(b"\n") / extent.count(b"\n")}


def run(case: Path, name: str, setup: dict, dhsvm: Path, timeout: int) -> dict:
    work = case / "run" / name
    (work / "output").mkdir(parents=True, exist_ok=True)
    for old in (work / "output").iterdir():
        old.unlink()
    config = DhsvmConfig.read(case / setup["input"])
    config.with_value("OUTPUT", "Output Directory", "output/").write(work / "INPUT")
    t0 = time.time()
    got = subprocess.run([str(dhsvm), "INPUT"], cwd=work, capture_output=True, timeout=timeout)
    seconds = round(time.time() - t0, 1)
    log = (got.stdout + got.stderr).decode("latin-1")
    (work / "dhsvm.log").write_text(log)
    summary = {"input": setup["input"], "dhsvm": str(dhsvm), "exit_code": got.returncode,
               "seconds": seconds}
    if got.returncode or "END OF MODEL RUN" not in log:
        problems = [f"DHSVM exited with status {got.returncode}: " + " | ".join(
            log.strip().splitlines()[-3:])]
    else:
        problems, more = compare(work / "output", case / setup["reference"])
        summary |= more
    summary["problems"] = problems
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", type=Path, default=None, help="fetched case (default: cache)")
    ap.add_argument("--dhsvm", type=Path, default=None,
                    help="DHSVM executable (default: $WADER_DHSVM or the cached build)")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args(argv)

    case = (a.case or lawler_dir()).expanduser().resolve()
    if not (case / "MANIFEST.json").is_file():
        raise SystemExit(f"no fetched case in {case}; run cases/lawler/fetch.py first")
    dhsvm = a.dhsvm or dhsvm_executable()
    if dhsvm is None or not Path(dhsvm).is_file():
        raise SystemExit("no DHSVM executable; run scripts/build_dhsvm.sh or pass --dhsvm")

    failed = False
    for name, setup in json.loads((case / "MANIFEST.json").read_text())["setups"].items():
        got = run(case, name, setup, Path(dhsvm).resolve(), a.timeout)
        failed |= bool(got["problems"])
        print(f"{name}: " + ("; ".join(got["problems"]) or
                             f"PNNL's output, in {got['seconds']:.1f} s" + "".join(
                                 f"; {c} is {q[0]:.4g} times PNNL's"
                                 for c, q in got["other_columns"].items())), file=sys.stderr)
    print(case)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
