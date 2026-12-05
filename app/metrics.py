"""Metrics used to rank candidates: AUC, KS, and a bootstrap confidence interval.

All three are implemented with plain numpy so a reviewer can check the arithmetic
without installing a modelling stack. AUC is the rank form of the Mann-Whitney
statistic with tie correction; KS is the largest gap between the positive and negative
empirical CDFs; the interval resamples *companies* (not rows) so repeated monthly
snapshots of one company stay together.
"""

from __future__ import annotations

import numpy as np


def _finite(name: str, values: np.ndarray) -> np.ndarray:
    """Reject NaN/Infinity before any ordering happens.

    ``argsort`` places NaN at one end and every NaN compares unequal to itself, so
    a single NaN silently produces a number that looks like a valid AUC.  A model
    score that is not finite is a data defect, not a ranking.
    """
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Infinity")
    return array


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve; 0.5 when only one class is present."""

    scores = _finite("scores", scores)
    labels = np.asarray(labels, dtype=np.int64)
    positives = int(labels.sum())
    negatives = int(labels.shape[0] - positives)
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    # average ranks for ties, rank 1..n
    start = 0
    while start < sorted_scores.shape[0]:
        end = start
        while end + 1 < sorted_scores.shape[0] and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        average_rank = (start + end) / 2.0 + 1.0
        ranks[order[start : end + 1]] = average_rank
        start = end + 1
    positive_rank_sum = ranks[labels == 1].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives))


def ks(scores: np.ndarray, labels: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between the positive and negative score CDFs."""

    scores = _finite("scores", scores)
    labels = np.asarray(labels, dtype=np.int64)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return 0.0
    grid = np.sort(np.unique(scores))
    cdf_positive = np.searchsorted(np.sort(positives), grid, side="right") / positives.size
    cdf_negative = np.searchsorted(np.sort(negatives), grid, side="right") / negatives.size
    return float(np.max(np.abs(cdf_positive - cdf_negative)))


def bootstrap_auc_interval(
    scores: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    rounds: int,
    seed: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap over groups (companies), 95% by default."""

    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups, dtype=object)
    if rounds <= 0:
        point = auc(scores, labels)
        return point, point
    unique_groups = np.asarray(sorted(set(groups.tolist())), dtype=object)
    if unique_groups.size < 2:
        point = auc(scores, labels)
        return point, point
    index_by_group = {group: np.flatnonzero(groups == group) for group in unique_groups.tolist()}
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    for _ in range(rounds):
        picks = rng.integers(0, unique_groups.size, size=unique_groups.size)
        rows = np.concatenate([index_by_group[unique_groups[pick]] for pick in picks])
        estimate = auc(scores[rows], labels[rows])
        estimates.append(estimate)
    lower = float(np.quantile(estimates, alpha / 2.0))
    upper = float(np.quantile(estimates, 1.0 - alpha / 2.0))
    return lower, upper


def l1_distance(left: tuple[int, ...] | list[int], right: tuple[int, ...] | list[int]) -> int:
    return int(sum(abs(int(a) - int(b)) for a, b in zip(left, right, strict=False)))
