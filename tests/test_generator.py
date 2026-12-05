"""The snapshot generator is part of the evidence, so it is tested like the rest.

Two things must hold:

* the committed ``data/health_snapshots.csv`` is exactly what the generator writes from
  its defaults — a reviewer can regenerate it and get the same bytes, and the method
  check therefore describes a data set they can reproduce;
* the method check is not a property of one lucky seed. Regenerating the fictional data
  from other seeds must still leave the top candidate close to the ground-truth vector,
  because "it happens to work on seed 20261129" would not be evidence about the search.

``docs/seed-robustness.json`` records the wider sweep (30 seeds, every one within L1 10);
the test keeps a small fixed set of seeds — including 99999, which sat on the 20-point
boundary under the earlier, smaller generator defaults.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from app.config import SUBITEMS, load_production_weights
from app.dataset import Dataset, split_dataset
from app.metrics import l1_distance
from app.search import enumerate_candidates, rank_candidates

ROOT = Path(__file__).resolve().parents[1]
REGRESSION_SEEDS = (7, 99999, 424242, 2026)


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_dataset_under_test", ROOT / "scripts" / "generate_dataset.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dataset(rows: list[dict]) -> Dataset:
    return Dataset(
        company_pid=np.asarray([row["company_pid"] for row in rows], dtype=object),
        month=np.asarray([row["month"] for row in rows], dtype=np.int64),
        features=np.asarray(
            [[float(row[name]) if row[name] != "" else 0.0 for name in SUBITEMS] for row in rows],
            dtype=np.float64,
        ),
        label=np.asarray([row["label"] for row in rows], dtype=np.int64),
        missing=np.asarray([[row[name] == "" for name in SUBITEMS] for row in rows], dtype=bool),
    )


def _top_candidate_l1(rows: list[dict]) -> int:
    truth = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))["weights"]
    truth_vector = tuple(int(truth[name]) for name in SUBITEMS)
    production = load_production_weights(ROOT / "config" / "production_weights.yaml")
    split = split_dataset(_dataset(rows), train_ratio=0.7, seed=20261129)
    grid = enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    ranked = rank_candidates(
        grid,
        (split.validation.features, split.validation.missing, split.validation.label),
        production,
        top_k=1,
    )
    return l1_distance(ranked[0].weights, truth_vector)


def test_the_committed_snapshot_is_what_the_generator_writes(tmp_path):
    """Regenerating with the documented defaults reproduces the committed file byte for byte."""

    out = tmp_path / "regenerated.csv"
    assert _generator().main(["--out", str(out)]) == 0
    assert out.read_bytes() == (ROOT / "data" / "health_snapshots.csv").read_bytes()


def test_the_same_seed_writes_the_same_rows_twice():
    generator = _generator()
    truth = {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20, "space": 10}
    first = generator.generate(
        companies=40, months=6, seed=11, missing_rate=0.03, outcome_noise=3.0, ground_truth=truth
    )
    second = generator.generate(
        companies=40, months=6, seed=11, missing_rate=0.03, outcome_noise=3.0, ground_truth=truth
    )
    assert first == second


def test_a_different_seed_writes_different_rows():
    generator = _generator()
    truth = {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20, "space": 10}
    first = generator.generate(
        companies=40, months=6, seed=11, missing_rate=0.03, outcome_noise=3.0, ground_truth=truth
    )
    second = generator.generate(
        companies=40, months=6, seed=12, missing_rate=0.03, outcome_noise=3.0, ground_truth=truth
    )
    assert first != second, "the seed argument must actually reach the generator"


@pytest.mark.parametrize("seed", REGRESSION_SEEDS)
def test_the_method_check_holds_on_regenerated_data(seed):
    """The method check must survive a fresh draw of the same fictional process."""

    generator = _generator()
    truth = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))["weights"]
    rows = generator.generate(
        companies=3200,
        months=12,
        seed=seed,
        missing_rate=0.03,
        outcome_noise=3.0,
        ground_truth=truth,
    )
    assert len(rows) == 3200 * 12
    assert _top_candidate_l1(rows) <= 15
