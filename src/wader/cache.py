"""Where fetched reference data and the builds of DHSVM and EF5 live (never in the repository)."""

from __future__ import annotations

import os
from pathlib import Path

DHSVM_REPO = "https://github.com/pnnl/DHSVM-PNNL.git"
DHSVM_COMMIT = "e6f333d0e70ed72345d52f1ab83e35317fa92458"
EF5_COMMIT = "ac5b5132d1997829ff1f097731219da8991e83af"  # of https://github.com/chrimerss/EF5


def cache_root() -> Path:
    """``$WADER_CACHE`` or ``~/.cache/wader``."""
    env = os.environ.get("WADER_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "wader"


def chiwawa_dir(commit: str = DHSVM_COMMIT) -> Path:
    """Default location of the fetched Chiwawa case (``cases/chiwawa/fetch.py``)."""
    env = os.environ.get("WADER_CHIWAWA")
    return Path(env).expanduser() if env else cache_root() / "cases" / f"chiwawa-{commit[:7]}"


def lawler_dir(commit: str = DHSVM_COMMIT) -> Path:
    """Default location of the fetched Lawler case (``cases/lawler/fetch.py``)."""
    env = os.environ.get("WADER_LAWLER")
    return Path(env).expanduser() if env else cache_root() / "cases" / f"lawler-{commit[:7]}"


def dhsvm_executable(commit: str = DHSVM_COMMIT) -> Path | None:
    """``$WADER_DHSVM`` or the binary built by ``scripts/build_dhsvm.sh``, if present."""
    env = os.environ.get("WADER_DHSVM")
    if env:
        return Path(env).expanduser()
    default = cache_root() / "dhsvm" / commit[:7] / "bin" / "DHSVM"
    return default if default.is_file() else None


def ef5_executable(commit: str = EF5_COMMIT) -> Path | None:
    """``$WADER_EF5`` or the binary built by ``scripts/build_ef5.sh``, if present."""
    env = os.environ.get("WADER_EF5")
    if env:
        return Path(env).expanduser()
    default = cache_root() / "ef5" / commit[:7] / "bin" / "ef5"
    return default if default.is_file() else None
