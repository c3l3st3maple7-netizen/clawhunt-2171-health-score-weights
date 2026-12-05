"""Metric arithmetic, checked against hand-computable cases."""

from __future__ import annotations

import numpy as np
import pytest

from app.metrics import auc, bootstrap_auc_interval, ks, l1_distance


def test_auc_perfect_ranking_is_one():
    assert auc(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_auc_inverted_ranking_is_zero():
    assert auc(np.array([4.0, 3.0, 2.0, 1.0]), np.array([0, 0, 1, 1])) == pytest.approx(0.0)


def test_auc_matches_hand_calculation_with_a_tie():
    # positives at 2 and 3, negatives at 1 and 2: 1 + 0.5 + 1 + 1 wins out of four pairs
    assert auc(np.array([1.0, 2.0, 2.0, 3.0]), np.array([0, 1, 0, 1])) == pytest.approx(3.5 / 4)


def test_auc_single_class_is_a_coin_flip():
    assert auc(np.array([1.0, 2.0]), np.array([1, 1])) == pytest.approx(0.5)


def test_ks_is_one_when_the_classes_do_not_overlap():
    assert ks(np.array([1.0, 2.0, 8.0, 9.0]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_ks_is_zero_when_the_score_carries_no_information():
    scores = np.array([5.0, 5.0, 5.0, 5.0])
    assert ks(scores, np.array([0, 1, 0, 1])) == pytest.approx(0.0)


def test_bootstrap_interval_is_deterministic_for_a_fixed_seed():
    rng = np.random.default_rng(7)
    scores = rng.normal(size=300)
    labels = (scores + rng.normal(scale=0.8, size=300) > 0).astype(int)
    groups = np.array([f"c{index // 3}" for index in range(300)], dtype=object)
    first = bootstrap_auc_interval(scores, labels, groups, rounds=200, seed=11)
    second = bootstrap_auc_interval(scores, labels, groups, rounds=200, seed=11)
    assert first == second
    assert first[0] <= first[1]


def test_bootstrap_with_zero_rounds_returns_the_point_estimate():
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 1, 1])
    lower, upper = bootstrap_auc_interval(scores, labels, np.array(["a", "b", "c", "d"], dtype=object), rounds=0, seed=1)
    assert lower == upper == pytest.approx(1.0)


def test_l1_distance_counts_percentage_points():
    assert l1_distance([25, 20, 25, 20, 10], [20, 20, 25, 20, 15]) == 10
    assert l1_distance([5, 5, 35, 25, 30], [20, 20, 25, 20, 15]) == 60


def _bruteforce_auc(scores, labels) -> float:
    """All positive/negative pairs; a tie counts half. Quadratic, so only for tiny inputs."""

    positives = [float(score) for score, label in zip(scores, labels, strict=False) if label == 1]
    negatives = [float(score) for score, label in zip(scores, labels, strict=False) if label == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    for positive in positives:
        for negative in negatives:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def test_auc_matches_a_bruteforce_pairwise_count_including_ties():
    rng = np.random.default_rng(20261205)
    checked = 0
    for _ in range(120):
        size = int(rng.integers(2, 30))
        scores = rng.integers(0, 5, size=size).astype(float)  # many exact ties
        labels = rng.integers(0, 2, size=size)
        if labels.sum() in (0, size):
            continue
        assert auc(scores, labels) == pytest.approx(_bruteforce_auc(scores, labels), abs=1e-12)
        checked += 1
    assert checked > 80


def test_auc_is_invariant_to_a_monotone_rescaling():
    scores = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.0, 6.0])
    labels = np.array([1, 0, 1, 0, 1, 0, 1])
    assert auc(scores, labels) == pytest.approx(auc(scores * 7.0 + 11.0, labels))
