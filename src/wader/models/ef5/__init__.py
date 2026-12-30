"""EF5 plugin (CREST and its companions): control file, readers, rules, mutations."""

from __future__ import annotations

from pathlib import Path

from wader.core import Report, run_rule, select_rules
from wader.models.ef5 import rules as _rules  # noqa: F401  (registers the rules)
from wader.models.ef5.case import Ef5Case
from wader.models.ef5.mutate import MUTATIONS, mutate_case

MODEL, NAME = "ef5", "EF5"
Case = Ef5Case


def check(input_path: str | Path, workdir: str | Path | None = None,
          rules: list[str] | None = None, params: dict | None = None) -> Report:
    """Run the selected EF5 rules on a setup and return the report."""
    case = Ef5Case(input_path, workdir)
    results = [run_rule(r, case, params) for r in select_rules(MODEL, rules)]
    return Report(MODEL, str(input_path), str(case.workdir.resolve()), case.summary(), results)


__all__ = ["Case", "Ef5Case", "MODEL", "MUTATIONS", "NAME", "check", "mutate_case"]
