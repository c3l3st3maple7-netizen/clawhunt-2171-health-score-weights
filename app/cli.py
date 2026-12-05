"""Command line entry point.

    python3 -m app.cli search-health-weights \
        --weights config/production_weights.yaml \
        --snapshots data/health_snapshots.csv \
        --config config/search.yaml \
        --ground-truth data/ground_truth.json \
        --out runs/calibration.json

Exit codes: 0 success, 2 a coded failure (see ``app.errors``), 1 unexpected failure.
The production weights file is never opened for writing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .calibrate import build_run_record, write_run_record
from .config import output_directory
from .errors import HcwError

ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cal", description="health score calibration tools")
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search-health-weights", help="search candidate weight vectors")
    search.add_argument("--weights", default=str(ROOT / "config" / "production_weights.yaml"))
    search.add_argument("--snapshots", default=str(ROOT / "data" / "health_snapshots.csv"))
    search.add_argument("--config", default=str(ROOT / "config" / "search.yaml"))
    search.add_argument("--ground-truth", default=str(ROOT / "data" / "ground_truth.json"))
    search.add_argument("--out", default=None)
    search.add_argument("--top-k", type=int, default=None)
    search.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command != "search-health-weights":  # pragma: no cover - argparse guards this
        return 2
    try:
        record = build_run_record(
            production_path=arguments.weights,
            snapshots_path=arguments.snapshots,
            search_path=arguments.config,
            ground_truth_path=arguments.ground_truth,
            top_k=arguments.top_k,
            seed=arguments.seed,
        )
        target = arguments.out or str(output_directory() / f"{record['run_id']}.json")
        written = write_run_record(record, target)
    except HcwError as error:
        print(json.dumps(error.as_dict(), ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "run_id": record["run_id"], "out": str(written), "top": record["top_candidate"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
