from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def record(tmp_path_factory):
    """Run the real calibration once and share the record across tests."""

    from app.calibrate import build_run_record

    outcome = build_run_record(
        production_path=ROOT / "config" / "production_weights.yaml",
        snapshots_path=ROOT / "data" / "health_snapshots.csv",
        search_path=ROOT / "config" / "search.yaml",
        ground_truth_path=ROOT / "data" / "ground_truth.json",
    )
    return outcome


@pytest.fixture()
def fast_config(tmp_path):
    """The real search settings with the bootstrap switched off, for input-handling tests.

    Those tests check that a bad argument is refused; they do not need 1000 resamples.
    """

    path = tmp_path / "search-fast.yaml"
    path.write_text(
        "search:\n"
        "  step: 5\n"
        "  minimum: 5\n"
        "  maximum: 50\n"
        "  max_change_points: 15\n"
        "  train_ratio: 0.7\n"
        "  bootstrap_rounds: 0\n"
        "  top_k: 5\n"
        "  seed: 20261129\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture()
def small_dataset(tmp_path):
    """A tiny hand-written snapshot file: three companies, four months."""

    path = tmp_path / "small.csv"
    lines = [
        "company_pid,month,event,interaction,resource,opportunity,space,label",
        "a,0,80,70,60,50,40,1",
        "a,3,20,30,40,10,5,0",
        "b,1,55,55,55,55,55,1",
        "b,2,10,,20,,30,0",
        "c,0,90,85,80,75,70,1",
        "c,1,40,45,50,20,15,1",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def weights_file(tmp_path):
    def make(weights: dict[str, int] | None = None):
        payload = {
            "version": "test",
            "weights": weights
            or {"event": 20, "interaction": 20, "resource": 25, "opportunity": 20, "space": 15},
        }
        path = tmp_path / "weights.yaml"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    return make
