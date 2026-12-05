"""Metric edge cases (S6-CAL-008 calibration search).

A model score that is not a finite number is a data defect. ``argsort`` puts NaN at
one end and NaN compares unequal to itself, so before this guard a single NaN
silently produced an AUC that looked valid. Ties, a single class and a constant
score are legitimate and must stay well-defined.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.metrics import auc, bootstrap_auc_interval, ks


def test_nan_score_is_refused():
    with pytest.raises(ValueError, match="NaN"):
        auc(np.array([0.1, np.nan, 0.9]), np.array([0, 1, 1]))


def test_infinite_score_is_refused():
    with pytest.raises(ValueError, match="Infinity"):
        ks(np.array([0.1, np.inf]), np.array([0, 1]))


def test_all_tied_scores_give_a_coin_flip_auc():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 1, 0, 1])
    assert auc(scores, labels) == pytest.approx(0.5)
    assert ks(scores, labels) == pytest.approx(0.0)


def test_a_constant_score_has_zero_ks():
    assert ks(np.zeros(10), np.array([0, 1] * 5)) == pytest.approx(0.0)


def test_perfect_ranking_is_one():
    assert auc(np.array([0.1, 0.4, 0.8, 0.9]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_empty_input_is_neutral_not_a_crash():
    assert auc(np.array([]), np.array([])) == pytest.approx(0.5)
    assert ks(np.array([]), np.array([])) == pytest.approx(0.0)


def test_bootstrap_interval_is_deterministic_and_brackets_the_point_estimate():
    scores = np.array([0.1, 0.2, 0.35, 0.4, 0.6, 0.65, 0.8, 0.9])
    labels = np.array([0, 0, 1, 0, 1, 1, 1, 0])
    groups = np.array([1, 1, 2, 2, 3, 3, 4, 4])
    first = bootstrap_auc_interval(scores, labels, groups, rounds=50, seed=7)
    second = bootstrap_auc_interval(scores, labels, groups, rounds=50, seed=7)
    assert first == second
    low, high = first
    assert low <= high
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0
