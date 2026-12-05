"""Adversarial input handling.

Every failure a reviewer can trigger with an argument or a file must arrive as a coded
``HcwError`` and exit status 2. Before these guards, three inputs escaped that path:

* a negative ``--seed`` reached ``numpy.random.default_rng`` and produced a bare
  ``ValueError`` traceback (exit status 1);
* ``--top-k 0`` was silently replaced by the configured value, and a negative ``--top-k``
  expanded the run record to the whole 1271-vector grid, each candidate with a 1000-round
  bootstrap — minutes of work and a multi-megabyte record;
* a ground-truth file whose ``max_l1_distance`` was not an integer escaped the
  ``try`` block and produced a traceback.
"""

from __future__ import annotations

import json

import pytest

from app.calibrate import build_run_record
from app.cli import main
from app.config import load_search_config
from app.errors import ErrorCode, HcwError


def _run(root, out, *extra):
    argv = [
        "search-health-weights",
        "--weights",
        str(root / "config" / "production_weights.yaml"),
        "--snapshots",
        str(root / "data" / "health_snapshots.csv"),
        "--config",
        str(root / "config" / "search.yaml"),
        "--out",
        str(out),
        *extra,
    ]
    return main(argv)


def test_negative_seed_in_search_config_is_refused(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text("search:\n  seed: -1\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_search_config(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_seed_too_large_for_numpy_is_refused(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text(f"search:\n  seed: {2**64}\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_search_config(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_negative_seed_argument_exits_two(root, tmp_path):
    out = tmp_path / "record.json"
    assert _run(root, out, "--seed", "-1") == 2
    assert not out.exists()


def test_zero_top_k_is_refused_not_silently_replaced(root, tmp_path):
    out = tmp_path / "record.json"
    assert _run(root, out, "--top-k", "0") == 2
    assert not out.exists()


def test_negative_top_k_is_refused_before_the_grid_is_scored(root, tmp_path):
    """A negative top-k used to score the whole grid and write 1270 candidates."""

    out = tmp_path / "record.json"
    assert _run(root, out, "--top-k", "-1") == 2
    assert not out.exists()


def test_negative_max_change_points_is_refused(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text("search:\n  max_change_points: -1\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_search_config(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_ground_truth_threshold_must_be_an_integer(root, fast_config, tmp_path):
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "weights": {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20, "space": 10},
                "max_l1_distance": "twenty",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(HcwError) as error:
        build_run_record(
            production_path=root / "config" / "production_weights.yaml",
            snapshots_path=root / "data" / "health_snapshots.csv",
            search_path=fast_config,
            ground_truth_path=truth,
        )
    assert error.value.code is ErrorCode.CONFIG_INVALID


@pytest.mark.parametrize(
    "weights",
    [
        {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20, "space": 5},
        {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20, "space": 10, "bonus": 0},
        {"event": 25, "interaction": 20, "resource": 25, "opportunity": 20},
        {"event": 25.5, "interaction": 20, "resource": 25, "opportunity": 20, "space": 9.5},
    ],
    ids=["sum-95", "extra-key", "missing-key", "floats"],
)
def test_ground_truth_must_be_a_normalised_integer_vector(root, fast_config, tmp_path, weights):
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"weights": weights, "max_l1_distance": 20}), encoding="utf-8")
    with pytest.raises(HcwError) as error:
        build_run_record(
            production_path=root / "config" / "production_weights.yaml",
            snapshots_path=root / "data" / "health_snapshots.csv",
            search_path=fast_config,
            ground_truth_path=truth,
        )
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_a_valid_ground_truth_on_the_fast_config_still_passes(root, fast_config):
    record = build_run_record(
        production_path=root / "config" / "production_weights.yaml",
        snapshots_path=root / "data" / "health_snapshots.csv",
        search_path=fast_config,
        ground_truth_path=root / "data" / "ground_truth.json",
    )
    assert record["method_check"]["passed"] is True
    assert record["method_check"]["l1_distance"] <= 20
    assert len(record["candidates"]) == 5
