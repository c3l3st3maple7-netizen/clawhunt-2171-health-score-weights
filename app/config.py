"""Configuration loading.

Two files drive a run:

``config/production_weights.yaml``
    The weight vector currently in production. It is read, never written. It also
    bounds the search: no candidate may move any sub-item more than
    ``stability.max_change_points`` away from it.

``config/search.yaml``
    Search settings (item order, grid step, time split, bootstrap count, seed).

Anything malformed raises ``HCW_CONFIG_INVALID`` before a single score is computed.
Secrets are not used by this tool; nothing is read from the environment except an
optional ``HCW_OUTPUT_DIR`` used by the CLI default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .errors import ErrorCode, HcwError

SUBITEMS: tuple[str, ...] = ("event", "interaction", "resource", "opportunity", "space")
SUBITEM_LABELS: dict[str, str] = {
    "event": "活动参与",
    "interaction": "互动响应",
    "resource": "资源发布",
    "opportunity": "商机推进",
    "space": "空间使用",
}


@dataclass(frozen=True)
class WeightsConfig:
    weights: tuple[int, ...]
    source: str = ""

    def as_dict(self) -> dict[str, int]:
        return dict(zip(SUBITEMS, self.weights, strict=False))


@dataclass(frozen=True)
class Thresholds:
    active_min: int = 60
    silent_max: int = 40
    silent_days: int = 60


@dataclass(frozen=True)
class SearchConfig:
    step: int = 5
    minimum: int = 5
    maximum: int = 50
    max_change_points: int = 15
    train_ratio: float = 0.7
    bootstrap_rounds: int = 1000
    seed: int = 20261129
    top_k: int = 5
    thresholds: Thresholds = field(default_factory=Thresholds)


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise HcwError(ErrorCode.CONFIG_NOT_FOUND, f"configuration file not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - guarded by tests with a bad file
        raise HcwError(ErrorCode.CONFIG_INVALID, f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(payload, dict):
        raise HcwError(ErrorCode.CONFIG_INVALID, f"{path.name} must contain a mapping")
    return payload


def _weight_tuple(raw: object, *, where: str) -> tuple[int, ...]:
    if not isinstance(raw, dict):
        raise HcwError(ErrorCode.CONFIG_INVALID, f"{where}: weights must be a mapping of {SUBITEMS}")
    missing = [name for name in SUBITEMS if name not in raw]
    extra = [name for name in raw if name not in SUBITEMS]
    if missing or extra:
        raise HcwError(
            ErrorCode.CONFIG_INVALID,
            f"{where}: weights must name exactly {list(SUBITEMS)}",
            detail={"missing": missing, "unexpected": extra},
        )
    values: list[int] = []
    for name in SUBITEMS:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise HcwError(ErrorCode.CONFIG_INVALID, f"{where}: weight for {name!r} must be an integer")
        if value < 0 or value > 100:
            raise HcwError(ErrorCode.CONFIG_INVALID, f"{where}: weight for {name!r} must be within 0..100")
        values.append(value)
    if sum(values) != 100:
        raise HcwError(
            ErrorCode.CONFIG_INVALID,
            f"{where}: weights must sum to 100, got {sum(values)}",
            detail={"weights": dict(zip(SUBITEMS, values, strict=False))},
        )
    return tuple(values)


def load_production_weights(path: str | Path) -> WeightsConfig:
    payload = _read_yaml(Path(path))
    weights = _weight_tuple(payload.get("weights"), where=Path(path).name)
    return WeightsConfig(weights=weights, source=str(path))


def load_search_config(path: str | Path) -> SearchConfig:
    payload = _read_yaml(Path(path))
    search = payload.get("search") or {}
    thresholds_raw = payload.get("thresholds") or {}
    try:
        thresholds = Thresholds(
            active_min=int(thresholds_raw.get("active_min", 60)),
            silent_max=int(thresholds_raw.get("silent_max", 40)),
            silent_days=int(thresholds_raw.get("silent_days", 60)),
        )
        config = SearchConfig(
            step=int(search.get("step", 5)),
            minimum=int(search.get("minimum", 5)),
            maximum=int(search.get("maximum", 50)),
            max_change_points=int(search.get("max_change_points", 15)),
            train_ratio=float(search.get("train_ratio", 0.7)),
            bootstrap_rounds=int(search.get("bootstrap_rounds", 1000)),
            seed=int(search.get("seed", 20261129)),
            top_k=int(search.get("top_k", 5)),
            thresholds=thresholds,
        )
    except (TypeError, ValueError) as exc:
        raise HcwError(ErrorCode.CONFIG_INVALID, f"search.yaml has a non-numeric setting: {exc}") from exc
    if config.step <= 0 or config.minimum < 0 or config.maximum > 100 or config.minimum > config.maximum:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: the grid bounds are inconsistent")
    if config.max_change_points < 0:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: max_change_points must be >= 0")
    # numpy's default_rng rejects a negative seed with a bare ValueError, which would escape
    # the coded failure path and surface as a traceback.  Catch it here instead.
    if not 0 <= config.seed < 2**63:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: seed must be a non-negative 64-bit integer")
    if config.step % 1 or config.minimum % config.step or config.maximum % config.step:
        raise HcwError(
            ErrorCode.CONFIG_INVALID,
            "search.yaml: minimum and maximum must be multiples of step",
        )
    if not 0.5 <= config.train_ratio <= 0.95:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: train_ratio must be within 0.5..0.95")
    if config.bootstrap_rounds < 0:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: bootstrap_rounds must be >= 0")
    if config.top_k < 1:
        raise HcwError(ErrorCode.CONFIG_INVALID, "search.yaml: top_k must be >= 1")
    if not 0 <= thresholds.silent_max <= thresholds.active_min <= 100:
        raise HcwError(
            ErrorCode.CONFIG_INVALID,
            "search.yaml: thresholds must satisfy 0 <= silent_max <= active_min <= 100",
        )
    return config


def output_directory() -> Path:
    """Where a run record goes by default. Only a path comes from the environment."""

    return Path(os.environ.get("HCW_OUTPUT_DIR", "runs"))
