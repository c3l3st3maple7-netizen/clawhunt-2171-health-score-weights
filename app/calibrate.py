"""Assemble and persist a calibration run record.

A run record is the only artefact this tool writes in production: a JSON document with
``status: pending_review``. The production weights file is opened read-only, and the
record names the weights module version that produced the scores. Applying a candidate
is a separate, human step outside this tool.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from . import HEALTH_SCORE_MODULE_VERSION, __version__
from .config import (
    SUBITEMS,
    load_production_weights,
    load_search_config,
)
from .dataset import load_snapshots, split_dataset
from .errors import ErrorCode, HcwError
from .logreg import reference_weights
from .metrics import bootstrap_auc_interval, l1_distance
from .search import enumerate_candidates, rank_candidates, weighted_score

EXCLUDED_ROWS_REASON = (
    "rows of validation-cohort companies in training months and of training-cohort companies in "
    "validation months are withheld so that both split dimensions stay disjoint"
)


def _now() -> datetime:
    return datetime.now(UTC)


def _validated_ground_truth(raw: object) -> tuple[int, ...]:
    """A ground-truth vector must be a complete, normalised integer weight vector."""

    if not isinstance(raw, dict):
        raise TypeError("weights must be a mapping")
    missing = [name for name in SUBITEMS if name not in raw]
    extra = [name for name in raw if name not in SUBITEMS]
    if missing or extra:
        raise ValueError(f"weights must name exactly {list(SUBITEMS)} (missing={missing}, extra={extra})")
    values: list[int] = []
    for name in SUBITEMS:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"weight for {name!r} must be an integer")
        if not 0 <= value <= 100:
            raise ValueError(f"weight for {name!r} must be within 0..100")
        values.append(value)
    if sum(values) != 100:
        raise ValueError(f"weights must sum to 100, got {sum(values)}")
    return tuple(values)


def _review_hint(candidates: list[dict]) -> dict:
    """Tell the reviewer when the ranking cannot separate the top candidates.

    The ticket ranks by validation AUC, and that order is kept.  But the AUC gap between
    neighbouring candidates is often smaller than the bootstrap interval, so this note
    names the candidates that are statistically indistinguishable from rank 1 and the one
    among them that changes production the least — information the reviewer needs in order
    to pick a candidate, not a substitute for the ranking.
    """

    if len(candidates) < 2:
        return {"note": "a single candidate was requested; no statistical comparison was made"}
    top = candidates[0]
    low, high = top["validation"]["auc_ci95"]
    inside = [item for item in candidates[1:] if low <= item["validation"]["auc"] <= high]
    hint: dict = {
        "note": (
            "ranks follow validation AUC as required; candidates whose AUC lies inside rank 1's "
            "95% bootstrap interval are statistically indistinguishable, so a reviewer may prefer "
            "the one that moves the production weights least"
        ),
        "top_candidate_auc_ci95": [low, high],
        "ranks_inside_top_candidate_ci": [item["rank"] for item in inside],
    }
    if inside:
        closest = min(inside, key=lambda item: (item["delta_to_production"]["l1"], item["rank"]))
        if closest["delta_to_production"]["l1"] < top["delta_to_production"]["l1"]:
            hint["smallest_change_inside_ci"] = {
                "rank": closest["rank"],
                "weights": closest["weights"],
                "l1_to_production": closest["delta_to_production"]["l1"],
            }
        else:
            # Every tied candidate moves production at least as far as rank 1: naming one of them
            # as "the smaller change" would point the reviewer at a worse trade-off.
            hint["rank_1_also_moves_production_least"] = True
    return hint


def build_run_record(
    *,
    production_path: str | Path,
    snapshots_path: str | Path,
    search_path: str | Path,
    ground_truth_path: str | Path | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> dict:
    production = load_production_weights(production_path)
    search = load_search_config(search_path)
    if seed is not None:
        requested_seed = int(seed)
        if requested_seed < 0:
            raise HcwError(ErrorCode.CONFIG_INVALID, "--seed must be a non-negative integer")
        search = replace(search, seed=requested_seed)
    if top_k is not None and int(top_k) < 1:
        raise HcwError(ErrorCode.CONFIG_INVALID, "--top-k must be 1 or more")
    effective_top_k = int(top_k) if top_k is not None else search.top_k
    # one timestamp for both fields, so run_id and generated_at cannot straddle a second
    started_at = _now()

    data = load_snapshots(snapshots_path)
    split = split_dataset(data, train_ratio=search.train_ratio, seed=search.seed)

    grid = enumerate_candidates(
        production,
        step=search.step,
        minimum=search.minimum,
        maximum=search.maximum,
        max_change_points=search.max_change_points,
    )
    validation_features = split.validation.features
    validation_missing = split.validation.missing
    validation_labels = split.validation.label
    ranked = rank_candidates(
        grid,
        (validation_features, validation_missing, validation_labels),
        production,
        top_k=effective_top_k,
    )

    candidates: list[dict] = []
    for position, candidate in enumerate(ranked, start=1):
        scores = weighted_score(validation_features, validation_missing, candidate.weights)
        lower, upper = bootstrap_auc_interval(
            scores,
            validation_labels,
            split.validation.company_pid,
            rounds=search.bootstrap_rounds,
            seed=search.seed + position,
        )
        payload = candidate.as_dict(SUBITEMS, production.weights, rank=position)
        payload["validation"]["auc_ci95"] = [round(lower, 6), round(upper, 6)]
        candidates.append(payload)

    reference = reference_weights(
        split.train.features,
        split.train.label,
        validation_features,
        validation_labels,
        subitems=SUBITEMS,
        train_missing=split.train.missing,
        validation_missing=validation_missing,
    )

    data_summary = split.as_summary()
    data_summary["excluded_rows"] = len(data) - len(split.train) - len(split.validation)
    data_summary["excluded_rows_reason"] = EXCLUDED_ROWS_REASON

    record: dict = {
        "run_id": f"cal-{started_at.strftime('%Y%m%dT%H%M%SZ')}-{search.seed}",
        "generated_at": started_at.isoformat(),
        "status": "pending_review",
        "policy": "candidates are recorded for human review; production weights are never modified here",
        "tool_version": __version__,
        "health_score_module_version": HEALTH_SCORE_MODULE_VERSION,
        "seed": search.seed,
        "grid": {
            "step": search.step,
            "minimum": search.minimum,
            "maximum": search.maximum,
            "max_change_points": search.max_change_points,
            "evaluated_candidates": len(grid),
        },
        "data": {
            "snapshots": str(snapshots_path),
            "rows": len(data),
            **data_summary,
        },
        "production_weights": production.as_dict(),
        "candidates": candidates,
        "review_hint": _review_hint(candidates),
        "logistic_reference": reference.as_dict(SUBITEMS),
    }

    if ground_truth_path is not None:
        truth_file = Path(ground_truth_path)
        if not truth_file.exists():
            raise HcwError(ErrorCode.CONFIG_NOT_FOUND, f"ground truth file not found: {truth_file}")
        try:
            truth_payload = json.loads(truth_file.read_text(encoding="utf-8"))
            if not isinstance(truth_payload, dict):
                raise TypeError("the ground truth file must contain an object")
            truth_weights = _validated_ground_truth(truth_payload["weights"])
            threshold = truth_payload.get("max_l1_distance", 20)
            if isinstance(threshold, bool) or not isinstance(threshold, int):
                raise TypeError("max_l1_distance must be an integer")
            if threshold < 0:
                raise ValueError("max_l1_distance must be >= 0")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise HcwError(ErrorCode.CONFIG_INVALID, f"ground truth file is not usable: {exc}") from exc
        best = candidates[0]["weights"]
        best_vector = tuple(int(best[name]) for name in SUBITEMS)
        distance = l1_distance(best_vector, truth_weights)
        record["method_check"] = {
            "ground_truth_weights": dict(zip(SUBITEMS, truth_weights, strict=False)),
            "best_candidate_weights": best,
            "l1_distance": distance,
            "threshold": threshold,
            "passed": distance <= threshold,
        }

    record["ranking_rule"] = (
        "validation AUC descending, then L1 distance to production ascending, then the weight vector itself"
    )
    record["top_candidate"] = candidates[0] if candidates else None
    return record


def write_run_record(record: dict, path: str | Path) -> Path:
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise HcwError(ErrorCode.OUTPUT_UNWRITABLE, f"cannot write the run record: {exc}") from exc
    return target
