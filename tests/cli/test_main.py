"""The CLI, driven the way a user drives it. Everything here is offline."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from harnessgrad.cli import app
from harnessgrad.cli.bundle import read_bundle

runner = CliRunner()


def test_help_lists_m1_and_nothing_after_it() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("init", "faultgen", "attribute", "gate", "report"):
        assert command in result.stdout
    for later in ("train", "calibrate", "eval", "probe "):
        assert later not in result.stdout


def test_init_scaffolds_and_passes_the_honesty_check(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", str(tmp_path / "h")])
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "h" / "harness.json").exists()
    assert (tmp_path / "h" / "components" / "system_rules" / "core.md").exists()
    assert (tmp_path / "h" / "adapter.py").exists()
    assert "honest" in result.stdout


def test_init_is_safe_to_rerun(tmp_path: Path) -> None:
    runner.invoke(app, ["init", str(tmp_path / "h")])
    (tmp_path / "h" / "harness.json").write_text("{}", encoding="utf-8")
    result = runner.invoke(app, ["init", str(tmp_path / "h")])
    assert result.exit_code == 0
    assert (tmp_path / "h" / "harness.json").read_text(encoding="utf-8") == "{}"


def test_init_refuses_an_adapter_it_cannot_load(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["init", str(tmp_path / "h"), "--adapter", "harnessgrad.cli.adapters:nope"]
    )
    assert result.exit_code == 2


def test_faultgen_writes_a_store_and_episode_bundles(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "faultgen",
            "--seeds",
            "2",
            "--store",
            str(tmp_path / "sweep.jsonl"),
            "--episodes",
            str(tmp_path / "eps"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "sweep.jsonl").exists()
    bundles = sorted((tmp_path / "eps").glob("*.json"))
    assert bundles
    got = read_bundle(bundles[0])
    assert got.injected is not None
    assert got.failures()


def test_faultgen_resumes_from_its_store(tmp_path: Path) -> None:
    args = ["faultgen", "--seeds", "1", "--store", str(tmp_path / "sweep.jsonl")]
    first = runner.invoke(app, args)
    assert first.exit_code == 0
    lines = (tmp_path / "sweep.jsonl").read_text(encoding="utf-8").count("\n")
    second = runner.invoke(app, args)
    assert second.exit_code == 0
    assert (tmp_path / "sweep.jsonl").read_text(encoding="utf-8").count("\n") == lines
    assert "faults built    0" in second.stdout


def test_faultgen_records_into_a_ledger(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["faultgen", "--seeds", "1", "--max-faults", "2", "--ledger", str(tmp_path / "book")]
    )
    assert result.exit_code == 0, result.stdout
    assert "flip records" in result.stdout
    assert (tmp_path / "book").exists()


def test_attribute_ranks_the_suspects_in_a_bundle(tmp_path: Path) -> None:
    runner.invoke(
        app,
        [
            "faultgen",
            "--seeds",
            "1",
            "--component",
            "tool_description:lookup_reservation",
            "--episodes",
            str(tmp_path / "eps"),
        ],
    )
    bundle = sorted((tmp_path / "eps").glob("*.json"))[0]
    result = runner.invoke(app, ["attribute", str(bundle), "--json", str(tmp_path / "out.json")])
    assert result.exit_code == 0, result.stdout
    assert "injected tool_description:lookup_reservation" in result.stdout
    payload = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert payload and payload[0]["attributions"]


def test_attribute_says_so_when_there_is_nothing_to_attribute(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text('{"episodes": []}', encoding="utf-8")
    result = runner.invoke(app, ["attribute", str(empty)])
    assert result.exit_code == 0
    assert "no failed episodes" in result.stdout


def test_gate_audit_fails_when_one_uid_owns_both_partitions(tmp_path: Path) -> None:
    (tmp_path / "public").mkdir()
    (tmp_path / "public-private").mkdir(mode=0o700)
    result = runner.invoke(app, ["gate", "--audit", "--public", str(tmp_path / "public")])
    assert result.exit_code == 1
    assert "isolated: no" in result.stdout


def test_gate_without_audit_is_an_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["gate", "--public", str(tmp_path)])
    assert result.exit_code == 2


def test_report_attribution_prints_the_m1_table(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["report", "attribution", "--seeds", "2", "--json", str(tmp_path / "m1.json")],
    )
    assert result.exit_code == 0, result.stdout
    assert "Attribution against injected ground truth" in result.stdout
    assert "Confusion matrix" in result.stdout
    payload = json.loads((tmp_path / "m1.json").read_text(encoding="utf-8"))
    assert {m["arm"] for m in payload["metrics"]} == {"structural", "reflective", "causal"}
