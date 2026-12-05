"""Search constraints, ranking determinism and the renormalising score."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import SUBITEMS, WeightsConfig, load_production_weights
from app.search import Candidate, enumerate_candidates, rank_candidates, weighted_score


def test_every_candidate_meets_the_three_grid_constraints(root):
    production = load_production_weights(root / "config" / "production_weights.yaml")
    grid = enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    assert grid, "the grid must not be empty"
    for weights in grid:
        assert sum(weights) == 100
        assert all(5 <= value <= 50 for value in weights)
        assert all(value % 5 == 0 for value in weights)
        assert all(abs(value - base) <= 15 for value, base in zip(weights, production.weights, strict=False))


def test_grid_membership_is_stable_and_repeatable(root):
    production = load_production_weights(root / "config" / "production_weights.yaml")
    first = enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    second = enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    assert first == second
    assert len(first) == len(set(first))


def test_weighted_score_renormalises_over_present_subitems():
    features = np.array([[80.0, 0.0, 40.0, 100.0, 0.0]])
    missing = np.array([[False, True, False, False, True]])
    weights = (20, 20, 25, 20, 15)
    # only event, resource and opportunity are present: (20*80 + 25*40 + 20*100) / 65
    assert weighted_score(features, missing, weights)[0] == pytest.approx((20 * 80 + 25 * 40 + 20 * 100) / 65)


def test_weighted_score_of_a_row_with_no_values_is_zero():
    features = np.array([[10.0, 10.0, 10.0, 10.0, 10.0]])
    missing = np.ones((1, 5), dtype=bool)
    assert weighted_score(features, missing, (20, 20, 25, 20, 15))[0] == pytest.approx(0.0)


def test_ranking_is_identical_on_a_repeated_run(root, record):
    first = [(candidate["weights"], candidate["validation"]["auc"]) for candidate in record["candidates"]]
    from app.calibrate import build_run_record

    rebuilt = build_run_record(
        production_path=root / "config" / "production_weights.yaml",
        snapshots_path=root / "data" / "health_snapshots.csv",
        search_path=root / "config" / "search.yaml",
        ground_truth_path=None,
        top_k=5,
    )
    second = [(candidate["weights"], candidate["validation"]["auc"]) for candidate in rebuilt["candidates"]]
    assert first == second


def test_ties_are_broken_by_distance_to_production():
    production = WeightsConfig(weights=(20, 20, 25, 20, 15))
    features = np.array([[60.0] * 5, [40.0] * 5, [70.0] * 5, [30.0] * 5])
    missing = np.zeros((4, 5), dtype=bool)
    labels = np.array([1, 0, 1, 0])
    far = (5, 5, 35, 25, 30)
    near = (20, 20, 25, 20, 15)
    ranked = rank_candidates([far, near], (features, missing, labels), production, top_k=2)
    assert isinstance(ranked[0], Candidate)
    assert ranked[0].delta_l1 <= ranked[1].delta_l1


def test_top_five_all_satisfy_the_grid(root, record):
    production = load_production_weights(root / "config" / "production_weights.yaml")
    assert len(record["candidates"]) == 5
    ranks = [candidate["rank"] for candidate in record["candidates"]]
    assert ranks == [1, 2, 3, 4, 5]
    previous_auc = 1.1
    for candidate in record["candidates"]:
        vector = tuple(candidate["weights"][name] for name in SUBITEMS)
        assert sum(vector) == 100
        assert all(5 <= value <= 50 for value in vector)
        assert all(abs(value - base) <= 15 for value, base in zip(vector, production.weights, strict=False))
        assert candidate["validation"]["auc"] <= previous_auc + 1e-12
        previous_auc = candidate["validation"]["auc"]


def test_best_candidate_recovers_the_ground_truth(record):
    check = record["method_check"]
    assert check["passed"] is True
    assert check["l1_distance"] <= 20


def test_the_stability_boundary_is_inclusive_per_item(root):
    """|change| == 15 is allowed; 16 is not. Both vectors are otherwise identical."""

    production = load_production_weights(root / "config" / "production_weights.yaml")
    grid = set(
        enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    )
    # event +15, interaction -15, opportunity -15, space +15, resource unchanged:
    # every item is inside the boundary and four of them sit exactly on it
    on_boundary = (35, 5, 25, 5, 30)
    assert on_boundary in grid
    deltas = [value - base for value, base in zip(on_boundary, production.weights, strict=False)]
    assert sorted(deltas) == [-15, -15, 0, 15, 15]
    assert (40, 5, 25, 5, 25) not in grid


def test_the_grid_is_the_full_constrained_simplex(root):
    """Independent count of the constrained grid, so a silent off-by-one is caught."""

    production = load_production_weights(root / "config" / "production_weights.yaml")
    grid = enumerate_candidates(production, step=5, minimum=5, maximum=50, max_change_points=15)
    expected = 0
    for event in range(5, 51, 5):
        for interaction in range(5, 51, 5):
            for resource in range(5, 51, 5):
                for opportunity in range(5, 51, 5):
                    space = 100 - event - interaction - resource - opportunity
                    if space < 5 or space > 50 or space % 5:
                        continue
                    vector = (event, interaction, resource, opportunity, space)
                    if any(abs(value - base) > 15 for value, base in zip(vector, production.weights, strict=False)):
                        continue
                    expected += 1
    assert len(grid) == expected == 1271


def _independent_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC written from scratch: tie groups accumulate wins against earlier groups."""

    order = np.argsort(scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    total = 0.0
    negatives_before = 0
    position = 0
    while position < ordered_scores.shape[0]:
        end = position
        while end + 1 < ordered_scores.shape[0] and ordered_scores[end + 1] == ordered_scores[position]:
            end += 1
        group = ordered_labels[position : end + 1]
        positives = int(group.sum())
        negatives = int(group.shape[0] - positives)
        total += positives * negatives_before + 0.5 * positives * negatives
        negatives_before += negatives
        position = end + 1
    positive_total = int(labels.sum())
    negative_total = int(labels.shape[0] - positive_total)
    return total / (positive_total * negative_total)


def test_the_reported_top_five_is_the_true_grid_maximum(root, record):
    """Recompute every candidate independently and compare against the record."""

    from app.config import load_search_config
    from app.dataset import load_snapshots, split_dataset

    production = load_production_weights(root / "config" / "production_weights.yaml")
    search = load_search_config(root / "config" / "search.yaml")
    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=search.train_ratio, seed=search.seed)
    grid = enumerate_candidates(
        production,
        step=search.step,
        minimum=search.minimum,
        maximum=search.maximum,
        max_change_points=search.max_change_points,
    )
    scored = []
    for weights in grid:
        scores = weighted_score(split.validation.features, split.validation.missing, weights)
        scored.append(
            (
                _independent_auc(scores, split.validation.label),
                sum(abs(value - base) for value, base in zip(weights, production.weights, strict=False)),
                weights,
            )
        )
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    reported = [tuple(candidate["weights"][name] for name in SUBITEMS) for candidate in record["candidates"]]
    assert reported == [item[2] for item in scored[:5]]
    assert record["candidates"][0]["validation"]["auc"] == pytest.approx(scored[0][0], abs=1e-6)


def test_the_review_hint_points_at_a_statistically_tied_smaller_change(record):
    """The hint may only name a tied candidate that moves production *less* than rank 1.

    When rank 1 already moves production least among the tied ranks, naming another one would
    point the reviewer at a worse trade-off, so the record says that instead.
    """

    hint = record["review_hint"]
    assert hint["ranks_inside_top_candidate_ci"]
    rank_one_l1 = record["candidates"][0]["delta_to_production"]["l1"]
    inside = {item["rank"]: item for item in record["candidates"]}
    if "smallest_change_inside_ci" in hint:
        smallest = hint["smallest_change_inside_ci"]
        assert smallest["l1_to_production"] < rank_one_l1
        assert inside[smallest["rank"]]["delta_to_production"]["l1"] <= smallest["l1_to_production"]
    else:
        assert hint["rank_1_also_moves_production_least"] is True
        for rank in hint["ranks_inside_top_candidate_ci"]:
            assert inside[rank]["delta_to_production"]["l1"] >= rank_one_l1
    low, high = hint["top_candidate_auc_ci95"]
    for rank in hint["ranks_inside_top_candidate_ci"]:
        assert low <= inside[rank]["validation"]["auc"] <= high
