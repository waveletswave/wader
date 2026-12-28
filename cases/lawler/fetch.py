#!/usr/bin/env python3
"""Fetch PNNL's Lawler test case (TestCase/Lawler of pnnl/DHSVM-PNNL).

One basin cell in a grid of 3 x 3, half-hourly weather from one station, a winter in Idaho, and
three INPUT files: a forest, an opening, and a gap in the forest. PNNL ships the output of its
own runs with it, so this is also a check of the DHSVM that wader is tested with.

Downloads, at a pinned commit, about 6 MB: ``config/``, ``input/`` (maps, stream files and
states), the two station files that the INPUT files name, and ``output_reference/``. Left out
are the other station files, the measurements in ``obs/`` and a program without source,
``input/myconvert``.

The data go to a cache directory and are never committed (rule 3 of CLAUDE.md). Layout of the
result (``--dest``)::

    <dest>/TestCase/Lawler/...   as upstream
    <dest>/MANIFEST.json         commit and files

The INPUT files use paths like ``../../TestCase/Lawler/input/dem.bin``, so DHSVM must be started
two levels below ``<dest>``, e.g. in ``<dest>/run/<name>/`` (``cases/lawler/run.py`` does that).

Requires git and an installed ``wader`` (``pip install -e .``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from wader.cache import DHSVM_COMMIT, DHSVM_REPO, lawler_dir
from wader.models.dhsvm.config import DhsvmConfig

FETCH_VERSION = 1
CASE = "TestCase/Lawler"
SETUPS = {  # name: INPUT file and the folder with PNNL's own output of it
    "gap": ("Input.Lawler.Gap", "output_extended_gap"),
    "forest": ("Input.Lawler.Gap.Forest", "output_Forest_Extended"),
    "opening": ("Input.Lawler.Gap.Opening", "output_Opening_Extended"),
}
FILES = (
    f"/{CASE}/config/", f"/{CASE}/input/", f"!/{CASE}/input/myconvert",
    f"/{CASE}/met/extended_subhourly_met_Lawler_gap.txt",
    f"/{CASE}/met/extended_subhourly_met_Lawler_open.txt",
    f"/{CASE}/output_reference/",
)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True,
                          stdout=subprocess.PIPE).stdout


def fetch(dest: Path, commit: str) -> dict:
    stage = Path(tempfile.mkdtemp(prefix=".fetch-", dir=dest.parent))
    try:
        t0 = time.time()
        log(f"Fetching {CASE} from {DHSVM_REPO} at {commit[:7]} (partial clone) ...")
        git(stage, "init", "-q")
        git(stage, "remote", "add", "origin", DHSVM_REPO)
        git(stage, "config", "core.sparseCheckout", "true")
        (stage / ".git" / "info" / "sparse-checkout").write_text("\n".join(FILES) + "\n")
        git(stage, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
        git(stage, "checkout", "-q", "--detach", "FETCH_HEAD")
        if git(stage, "rev-parse", "HEAD").strip() != commit:
            raise SystemExit("fetched commit does not match")
        shutil.rmtree(stage / ".git")
        for name, (config, reference) in SETUPS.items():
            c = DhsvmConfig.read(stage / CASE / "config" / config)
            station = Path(c.require("METEOROLOGY", "Station File 1").value)
            if not ((stage / CASE / "met" / station.name).is_file() and
                    (stage / CASE / "output_reference" / reference).is_dir()):
                raise SystemExit(f"the {name} setup is not complete at this commit")
        files = {str(p.relative_to(stage)): {"bytes": p.stat().st_size,
                                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted((stage / CASE).rglob("*")) if p.is_file()}
        manifest = {
            "fetch_version": FETCH_VERSION,
            "repository": DHSVM_REPO,
            "commit": commit,
            "setups": {name: {"input": f"{CASE}/config/{config}",
                              "reference": f"{CASE}/output_reference/{reference}"}
                       for name, (config, reference) in SETUPS.items()},
            "run_from": "two levels below this directory, e.g. run/<name>/",
            "files": files,
            "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t0, 1),
        }
        (stage / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
        if dest.exists():
            shutil.rmtree(dest)
        stage.rename(dest)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=None,
                    help="target directory (default: $WADER_CACHE/cases/lawler-<commit>)")
    ap.add_argument("--commit", default=DHSVM_COMMIT)
    ap.add_argument("--force", action="store_true", help="fetch again even if up to date")
    a = ap.parse_args(argv)

    dest = (a.dest or lawler_dir(a.commit)).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    path = dest / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.is_file() and not a.force else {}
    if ((manifest.get("fetch_version"), manifest.get("commit")) == (FETCH_VERSION, a.commit) and
            all((dest / f).is_file() for f in manifest["files"])):
        log(f"Lawler case is up to date in {dest}")
    else:
        manifest = fetch(dest, a.commit)
        total = sum(v["bytes"] for v in manifest["files"].values())
        log(f"Done in {manifest['seconds']} s: {len(manifest['files'])} files, "
            f"{total / 1e6:.1f} MB")
    print(dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
