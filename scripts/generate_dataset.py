#!/usr/bin/env python3
"""Generate the fictional snapshot file used by the demo and by the method check.

Every value is generated from a fixed seed; there is no customer data anywhere.

    python3 scripts/generate_dataset.py --out data/health_snapshots.csv

The label is drawn from the weighted score of the five sub-items under the ground-truth
weights in ``data/ground_truth.json``, so a search that works moves towards them. Each
sub-item has its own loading on the shared company effect, which keeps the five weights
identifiable instead of interchangeable. Scores drift down slightly over the month axis
and about 3 % of cells are left empty, which exercises the renormalising score function.

The default scale (3,200 companies × 12 months, outcome noise 3.0) is chosen so the
method check is not a coin flip: on 30 independent regeneration seeds the top candidate
sits within L1 10 of the ground truth (``docs/seed-robustness.json``). With the earlier
1,600-company / noise-4.0 defaults 3 of 20 seeds landed on the 20-point boundary
(seeds 8, 14, 21), which says more about validation-sample size than about the search.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SUBITEMS = ("event", "interaction", "resource", "opportunity", "space")
DEFAULT_LOADINGS = (1.8, 0.7, 1.5, 1.1, 0.4)


def generate(
    *,
    companies: int,
    months: int,
    seed: int,
    missing_rate: float,
    outcome_noise: float,
    ground_truth: dict[str, int],
    loadings: tuple[float, ...] = DEFAULT_LOADINGS,
    loading_jitter: float = 0.10,
    spread: float = 18.0,
    cell_noise: float = 7.0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    weight = np.asarray([ground_truth[name] for name in SUBITEMS], dtype=np.float64)
    weight = weight / weight.sum()
    rows: list[dict] = []
    for index in range(companies):
        company_pid = f"c{index:05d}"
        quality = rng.normal(0.0, 1.0)
        loading = np.asarray(loadings, dtype=np.float64) + rng.normal(0.0, loading_jitter, size=len(SUBITEMS))
        base = rng.uniform(35.0, 65.0, size=len(SUBITEMS))
        for month in range(months):
            drift = -0.6 * month
            raw = base + spread * quality * loading + rng.normal(0.0, cell_noise, size=len(SUBITEMS)) + drift
            raw = np.clip(raw, 0.0, 100.0)
            missing = rng.random(len(SUBITEMS)) < missing_rate
            risk = float(np.sum(weight * raw))
            probability = 1.0 / (1.0 + np.exp(-(risk - 50.0) / outcome_noise))
            label = int(rng.random() < probability)
            row = {"company_pid": company_pid, "month": month}
            for name, value, is_missing in zip(SUBITEMS, raw, missing, strict=False):
                row[name] = "" if is_missing else round(float(value), 2)
            row["label"] = label
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "health_snapshots.csv"))
    parser.add_argument("--companies", type=int, default=3200)
    parser.add_argument("--months", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--missing-rate", type=float, default=0.03)
    parser.add_argument("--outcome-noise", type=float, default=3.0)
    parser.add_argument("--cell-noise", type=float, default=7.0)
    parser.add_argument("--spread", type=float, default=18.0)
    arguments = parser.parse_args(argv)
    ground_truth = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))["weights"]
    rows = generate(
        companies=arguments.companies,
        months=arguments.months,
        seed=arguments.seed,
        missing_rate=arguments.missing_rate,
        outcome_noise=arguments.outcome_noise,
        ground_truth=ground_truth,
        spread=arguments.spread,
        cell_noise=arguments.cell_noise,
    )
    target = Path(arguments.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["company_pid", "month", *SUBITEMS, "label"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"ok": True, "rows": len(rows), "out": str(target)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
