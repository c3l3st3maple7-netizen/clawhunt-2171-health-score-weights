"""End-to-end behaviour of the command line tool and of the run record."""

from __future__ import annotations

import json

from app.cli import main


def test_cli_writes_a_pending_review_record(root, tmp_path):
    out = tmp_path / "record.json"
    code = main(
        [
            "search-health-weights",
            "--weights",
            str(root / "config" / "production_weights.yaml"),
            "--snapshots",
            str(root / "data" / "health_snapshots.csv"),
            "--config",
            str(root / "config" / "search.yaml"),
            "--ground-truth",
            str(root / "data" / "ground_truth.json"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["status"] == "pending_review"
    assert record["policy"].startswith("candidates are recorded for human review")
    assert len(record["candidates"]) == 5
    assert record["method_check"]["passed"] is True
    assert record["run_id"].startswith("cal-")


def test_production_weights_are_never_modified(root, tmp_path):
    production = root / "config" / "production_weights.yaml"
    before = production.read_bytes()
    code = main(
        [
            "search-health-weights",
            "--weights",
            str(production),
            "--snapshots",
            str(root / "data" / "health_snapshots.csv"),
            "--config",
            str(root / "config" / "search.yaml"),
            "--out",
            str(tmp_path / "record.json"),
        ]
    )
    assert code == 0
    assert production.read_bytes() == before


def test_a_bad_weights_file_exits_two(root, tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("weights:\n  event: 90\n", encoding="utf-8")
    code = main(
        [
            "search-health-weights",
            "--weights",
            str(bad),
            "--snapshots",
            str(root / "data" / "health_snapshots.csv"),
            "--config",
            str(root / "config" / "search.yaml"),
            "--out",
            str(tmp_path / "record.json"),
        ]
    )
    assert code == 2
    assert not (tmp_path / "record.json").exists()


def test_missing_snapshots_exit_two(root, tmp_path):
    code = main(
        [
            "search-health-weights",
            "--weights",
            str(root / "config" / "production_weights.yaml"),
            "--snapshots",
            str(tmp_path / "absent.csv"),
            "--config",
            str(root / "config" / "search.yaml"),
            "--out",
            str(tmp_path / "record.json"),
        ]
    )
    assert code == 2


def test_an_unwritable_output_is_a_coded_failure(root, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    code = main(
        [
            "search-health-weights",
            "--weights",
            str(root / "config" / "production_weights.yaml"),
            "--snapshots",
            str(root / "data" / "health_snapshots.csv"),
            "--config",
            str(root / "config" / "search.yaml"),
            "--out",
            str(blocked),
        ]
    )
    assert code == 2


def test_record_carries_the_module_version_and_data_summary(record):
    assert record["health_score_module_version"]
    assert record["data"]["rows"] > 0
    assert record["data"]["train_companies"] > 0
    assert record["data"]["validation_companies"] > 0
    assert set(record["production_weights"]) == {"event", "interaction", "resource", "opportunity", "space"}
    assert record["grid"]["evaluated_candidates"] > 100
    assert record["ranking_rule"].startswith("validation AUC descending")
