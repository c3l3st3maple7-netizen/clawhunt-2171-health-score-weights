"""Grid search over the weight simplex.

The grid is small enough to enumerate: every sub-item weight is a multiple of
``step`` inside ``[minimum, maximum]``, the five weights sum to 100, and no weight
moves more than ``max_change_points`` away from the production vector. The objective is
the validation AUC; ties are broken by the L1 distance to the production vector and
then by the weight vector itself, so the same input always yields the same order.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .config import WeightsConfig
from .errors import ErrorCode, HcwError
from .metrics import auc, ks, l1_distance


@dataclass(frozen=True)
class Candidate:
    weights: tuple[int, ...]
    validation_auc: float
    validation_ks: float
    delta_l1: int

    def as_dict(self, subitems: tuple[str, ...], production: tuple[int, ...], *, rank: int) -> dict:
        return {
            "rank": rank,
            "weights": dict(zip(subitems, self.weights, strict=False)),
            "validation": {"auc": round(self.validation_auc, 6), "ks": round(self.validation_ks, 6)},
            "delta_to_production": {
                "l1": self.delta_l1,
                "per_item": {name: int(w - p) for name, w, p in zip(subitems, self.weights, production, strict=False)},
            },
        }


def enumerate_candidates(
    production: WeightsConfig,
    *,
    step: int,
    minimum: int,
    maximum: int,
    max_change_points: int,
) -> list[tuple[int, ...]]:
    levels = list(range(minimum, maximum + 1, step))
    base = production.weights
    found: list[tuple[int, ...]] = []
    for combo in product(levels, repeat=len(base)):
        if sum(combo) != 100:
            continue
        if any(abs(value - start) > max_change_points for value, start in zip(combo, base, strict=False)):
            continue
        found.append(tuple(int(value) for value in combo))
    if not found:
        raise HcwError(
            ErrorCode.NO_CANDIDATE,
            "the grid contains no weight vector that satisfies the constraints",
            detail={"step": step, "minimum": minimum, "maximum": maximum, "max_change_points": max_change_points},
        )
    return found


def weighted_score(features: np.ndarray, missing: np.ndarray, weights: tuple[int, ...]) -> np.ndarray:
    """Weighted average over the sub-items that have a value; missing items renormalise.

    A row with no sub-item at all scores 0 instead of raising, because a snapshot with no
    signal is a legitimate (bad) state. The renormalisation keeps the score on the same
    0..100 scale no matter how many sub-items are present.
    """

    weight_array = np.asarray(weights, dtype=np.float64)
    available = ~missing
    effective = available * weight_array
    total = effective.sum(axis=1)
    numerator = (features * effective).sum(axis=1)
    out = np.zeros(features.shape[0], dtype=np.float64)
    non_zero = total > 0
    out[non_zero] = numerator[non_zero] / total[non_zero]
    return out


def rank_candidates(
    candidates: list[tuple[int, ...]],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    production: WeightsConfig,
    *,
    top_k: int,
) -> list[Candidate]:
    features, missing, labels = validation
    scored_rows: list[tuple[float, int, tuple[int, ...], float]] = []
    for weights in candidates:
        scores = weighted_score(features, missing, weights)
        value = auc(scores, labels)
        distance = l1_distance(weights, production.weights)
        scored_rows.append((value, distance, weights, ks(scores, labels)))
    # deterministic: highest AUC, then closest to production, then the smaller vector
    scored_rows.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [
        Candidate(weights=weights, validation_auc=value, validation_ks=ks_value, delta_l1=distance)
        for value, distance, weights, ks_value in scored_rows[:top_k]
    ]


def best_by_auc(
    candidates: list[tuple[int, ...]],
    validation: tuple[np.ndarray, np.ndarray, np.ndarray],
    production: WeightsConfig,
) -> Candidate:
    return rank_candidates(candidates, validation, production, top_k=1)[0]
