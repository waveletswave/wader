from __future__ import annotations

import dataclasses
import json

import pytest

from wader.cli import main
from wader.models.dhsvm.rules.stored import STA_003


def test_check_clean_and_mutated(synthetic, tmp_path, capsys):
    path, work = synthetic
    assert main(["check", "dhsvm", str(path), "--workdir", str(work)]) == 0
    assert "PASS  DHSVM-NET-004" in capsys.readouterr().out

    out_dir = tmp_path / "mut"
    assert main(["mutate", "dhsvm", str(path), "reverse-network", "-o", str(out_dir),
                 "--workdir", str(work)]) == 0
    capsys.readouterr()
    mutated = out_dir / "INPUT.reverse-network"
    assert main(["check", "dhsvm", str(mutated), "--workdir", str(work), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    fails = {r["rule"]["id"] for r in report["results"] if r["outcome"] == "fail"}
    assert fails == {"DHSVM-NET-004", "DHSVM-NET-006"}
    assert report["counts"]["error"] >= 3


def test_check_select_and_strict(synthetic, tmp_path, capsys):
    path, work = synthetic
    out_dir = tmp_path / "mut"
    main(["mutate", "dhsvm", str(path), "negative-outlet", "-o", str(out_dir),
          "--workdir", str(work)])
    capsys.readouterr()
    mutated = str(out_dir / "INPUT.negative-outlet")
    assert main(["check", "dhsvm", mutated, "--workdir", str(work), "--rules", "NET-013"]) == 0
    assert main(["check", "dhsvm", mutated, "--workdir", str(work), "--rules", "NET-013",
                 "--strict"]) == 1
    text = capsys.readouterr().out
    assert "DHSVM-NET-004" not in text and "read as 1" in text


def test_unreadable_input(tmp_path, capsys):
    assert main(["check", "dhsvm", str(tmp_path / "nope"), "--workdir", str(tmp_path)]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_rules_and_mutations_listing(capsys):
    assert main(["rules", "--json"]) == 0
    ids = [r["id"] for r in json.loads(capsys.readouterr().out)]
    assert {"DHSVM-NET-004", "DHSVM-NET-005", "DHSVM-NET-006", "DHSVM-NET-013"} <= set(ids)
    assert main(["mutations"]) == 0
    assert "reverse-network" in capsys.readouterr().out


def test_why_a_limit_is_what_it_is(synthetic, capsys):
    """The reasons of a rule's parameters stand in the list of the rules and in each report."""
    assert main(["rules", "--json"]) == 0
    [rule] = [r for r in json.loads(capsys.readouterr().out) if r["id"] == "DHSVM-STA-003"]
    assert rule["params"] == {"max_change_mm": 1.0, "max_ground_water_mm": 10.0}
    assert rule["reasons"].keys() == rule["params"].keys()
    assert main(["rules"]) == 0
    listed = capsys.readouterr().out
    assert f"why max_ground_water_mm=10.0: {rule['reasons']['max_ground_water_mm']}" in listed
    path, work = synthetic
    assert main(["check", "dhsvm", str(path), "--workdir", str(work), "--rules", "STA-003",
                 "--param", "max_ground_water_mm=5", "--json"]) == 0
    [result] = json.loads(capsys.readouterr().out)["results"]
    assert result["params"] == {"max_change_mm": 1.0, "max_ground_water_mm": 5.0}
    assert result["rule"]["reasons"] == rule["reasons"]
    with pytest.raises(ValueError, match="a reason for a parameter that it does not have"):
        dataclasses.replace(STA_003, reasons={"max_change": "a typo"})


def test_ef5_from_the_command_line(small_ef5, tmp_path, capsys):
    """The same four commands with a control file."""
    work, out_dir = str(small_ef5.parent), tmp_path / "mut"
    assert main(["check", "ef5", str(small_ef5), "--workdir", work]) == 0
    text = capsys.readouterr().out
    assert "PASS  EF5-NET-001" in text and "CREST, KW, steps of 1 hour" in text

    assert main(["mutate", "ef5", str(small_ef5), "interflow-in-mm", "-o", str(out_dir),
                 "--workdir", work]) == 0
    text = capsys.readouterr().out
    assert "should be caught by: EF5-PAR-001" in text and "EF5: runs to the end" in text
    mutant = str(out_dir / "control.interflow-in-mm.txt")
    assert main(["check", "ef5", mutant, "--workdir", work, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["model"] == "ef5"
    assert {r["rule"]["id"] for r in report["results"] if r["outcome"] == "fail"} == {
        "EF5-PAR-001"}
    # another limit, for a user who means it
    assert main(["check", "ef5", mutant, "--workdir", work, "--param",
                 "most_interflow_mm=5000"]) == 0
    capsys.readouterr()

    assert main(["rules", "ef5", "--json"]) == 0
    assert {r["id"] for r in json.loads(capsys.readouterr().out)} == {
        "EF5-MET-001", "EF5-NET-001", "EF5-PAR-001"}
    assert main(["mutations", "ef5"]) == 0
    text = capsys.readouterr().out
    assert "grass-directions" in text and "reverse-network" not in text


def test_a_mutation_of_the_other_model(small_ef5, tmp_path, capsys):
    assert main(["mutate", "ef5", str(small_ef5), "reverse-network", "-o", str(tmp_path / "mut"),
                 "--workdir", str(small_ef5.parent)]) == 2
    assert "unknown mutation 'reverse-network'" in capsys.readouterr().err
    assert not (tmp_path / "mut").exists()
    assert main(["check", "ef5", str(tmp_path / "none.txt")]) == 2
    assert "cannot read EF5 control file" in capsys.readouterr().err
