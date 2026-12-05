#!/bin/sh
# Run every gate the delivery promises, in the order CI runs them.
#
#     ./scripts/verify.sh          # in the project environment (or an activated venv)
#
# The end-to-end step writes a run record to a temporary file; nothing under config/ or
# data/ is touched.
set -eu

cd "$(dirname "$0")/.."

echo "== ruff =="
python3 -m ruff check .

echo "== mypy =="
python3 -m mypy

echo "== pytest =="
python3 -m pytest -v

echo "== end-to-end run on the fictional snapshot =="
record="$(mktemp)"
python3 -m app.cli search-health-weights --out "$record" >/dev/null
python3 - "$record" <<'PY'
import json
import sys

record = json.load(open(sys.argv[1], encoding="utf-8"))
assert record["status"] == "pending_review"
assert len(record["candidates"]) == 5
assert record["method_check"]["passed"] is True
print("run record ok:", record["run_id"], "| top candidate:", record["top_candidate"]["weights"])
PY
rm -f "$record"
echo "== all gates passed =="
