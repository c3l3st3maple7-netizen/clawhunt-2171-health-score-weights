# S6-CAL-008 · Health score weight search and the logistic reference

`cal search-health-weights` proposes five candidate weight vectors for the five health-score
sub-items, ranked on a validation slice that is split by time **and** by company, and writes the
outcome as a calibration run record that a human reviews. It never applies a candidate: the
production weight file is opened read-only, and the record carries `status: pending_review`.

## What the tool does

1. Reads the production weights (the stability anchor) and the search settings from YAML.
2. Loads a snapshot file (CSV) of monthly health-score inputs:
   `company_pid, month, event, interaction, resource, opportunity, space, label`.
3. Splits the data twice over: the oldest 70 % of months are the training months, and companies
   are assigned to two disjoint cohorts before that split, so a company never appears on both
   sides. `assert_no_leakage` refuses to score a dataset that violates either dimension — it
   checks every row's month against its own side's months and the other side's months, not just
   the two declared month lists.
4. Enumerates every weight vector on the agreed grid — each weight a multiple of 5 in 5..50, the
   five weights summing to 100, no weight moving more than 15 points away from production —
   and ranks them by validation AUC. Ties go to the smaller L1 distance from production, then to
   the smaller vector, so the order is reproducible.
5. Reports the top five with validation AUC, KS, a 95 % bootstrap interval (resampled by company,
   1000 rounds, fixed seed) and the per-item change against production.
6. Fits an L2-regularised logistic regression on standardised inputs as a **reference** only,
   converts its non-negative coefficients into a normalised weight vector and reports both, so a
   reviewer can compare "what the data says" with "what the grid proposes".
7. Writes one JSON run record. Applying a candidate is a separate, human step.

The score used for ranking is the weighted average over the sub-items that are present; a missing
sub-item renormalises the remaining weights, so a partial snapshot stays on the 0..100 scale. The
logistic reference has no weights to renormalise, so it fills a missing cell with the training
column mean: after standardisation that cell sits at 0 and adds nothing to the logit, which is the
same "no signal" meaning. A missing cell is never read as a score of 0.

## Layout

```
app/config.py      YAML loading + validation (weights, thresholds, grid, seed)
app/errors.py      stable error codes and HcwError
app/dataset.py     snapshot loader, time/company split, leakage guard
app/metrics.py     AUC (tie-corrected), KS, group bootstrap, L1
app/search.py      grid enumeration, weighted score, deterministic ranking
app/logreg.py      IRLS logistic fit + coefficient-to-weight conversion (reference)
app/calibrate.py   run record assembly and persistence
app/cli.py         cal search-health-weights
config/            production weights (read-only) and search settings
data/              fictional snapshots + ground truth for the method check
scripts/           deterministic snapshot generator, one-command verification
tests/             unit, split, config, CLI, hardening, contract/security suites
docs/              sample run record, seed-robustness sweep, raw test output, acceptance checklist
```

## Run

```bash
pip install -r requirements.txt          # numpy, PyYAML
python3 scripts/generate_dataset.py      # writes data/health_snapshots.csv (fictional)
python3 -m app.cli search-health-weights \
    --weights config/production_weights.yaml \
    --snapshots data/health_snapshots.csv \
    --config config/search.yaml \
    --ground-truth data/ground_truth.json \
    --out runs/calibration.json
./scripts/verify.sh                      # ruff + mypy + pytest + one end-to-end run
```

Or step by step in a clean environment:

```bash
python3 -m pip install -r requirements-dev.txt   # runtime deps + pytest, ruff, mypy
python3 -m ruff check .
python3 -m mypy
python3 -m pytest -v                             # see docs/test-results.txt for the raw output
```

`data/health_snapshots.csv` is generated from a fixed seed and contains only synthetic
`c00000`-style company ids; it is committed so the run is reproducible without running the
generator first. `docs/test-results.txt` holds the raw verbose output of the test run,
`docs/sample-run.json` is one complete run record, and `docs/acceptance-checklist.md` maps every
acceptance criterion and scope line to the test that proves it.

Exit codes: `0` success, `2` a coded failure (`HCW_CONFIG_INVALID`, `HCW_DATASET_INVALID`,
`HCW_SPLIT_LEAKAGE`, `HCW_EMPTY_VALIDATION`, `HCW_NO_CANDIDATE`, `HCW_OUTPUT_UNWRITABLE`, …)
with a JSON error body on stderr, `1` an unexpected failure. No path is guessed: a malformed
weights file, a negative `--seed`, a `--top-k` below 1 or an unusable ground-truth file stops the
run before any score is computed.

The only environment variable the tool reads is `HCW_OUTPUT_DIR` (default `runs`), which names
the directory a run record is written to when `--out` is omitted. It carries no secret.

## Grid and objective, in numbers

| Item | Value |
| --- | --- |
| Sub-items | event, interaction, resource, opportunity, space |
| Grid step | 5 points, range 5..50 |
| Sum | exactly 100 |
| Stability | each item within ±15 points of production (`20/20/25/20/15`), boundary inclusive |
| Candidates evaluated | 1271 |
| Objective | validation AUC, ties by L1 to production, then by the vector |
| Bootstrap | 1000 rounds over companies, seed 20261129 |
| Split | 12 months → train months 0–7 (66.7 %), validation months 8–11 (33.3 %), disjoint company cohorts (2240 / 960) |
| Rows used | 17920 train + 3840 validation; 16640 withheld so both dimensions stay disjoint |
| Logistic reference | L2 = 1.0, IRLS, standardised inputs, intercept unpenalised |
| Tests | see `docs/test-results.txt` for the count and the runtime |

On the fictional data the best candidate is the ground-truth vector itself — validation AUC
≈ 0.979 (KS ≈ 0.85), L1 = 0 against `data/ground_truth.json`, inside the 20-point method
threshold with the whole margin to spare. The logistic reference lands near the same region
independently (validation AUC ≈ 0.979, converted vector `31/15/29/19/6`), which is the point
of shipping it: the grid search and a different estimator should not tell contradictory
stories.

### Reading the top five

The five reported candidates span 0.000283 of validation AUC — far inside the bootstrap interval
of rank 1 (`[0.975040, 0.983301]`). They are, for practical purposes, tied, and the ranking still
follows the ticket (highest validation AUC first). Here the tie does not cost anything: rank 1 is
both the most accurate on validation and the one that moves production least (L1 10, versus 20 for
ranks 2–5), so the `review_hint` finds nothing smaller inside the interval to prefer. The reviewer
still decides; the tool only records.

### Seed robustness

A method check that only holds for the one seed written into the repository would not say much
about the search. `docs/seed-robustness.json` records the same check re-run on **30 independent
regeneration seeds** (fictional data redrawn from the same process, split and grid unchanged):
the top candidate is within **L1 10 of the ground truth on all 30** (mean 4.7, 12 of them exact).
`tests/test_generator.py` keeps a fixed regression set — including seed 99999, which sat on the
20-point boundary under the earlier, smaller defaults — and asserts L1 ≤ 15 for each, so a future
change that makes recovery fragile fails the build instead of quietly passing on one seed.

The generator's defaults were raised to 3,200 companies with outcome noise 3.0 for that reason:
validation-sample size, not the search, drove the earlier boundary cases. The committed snapshot
is byte-for-byte what `python3 scripts/generate_dataset.py` writes from its defaults, and a test
(`::test_the_committed_snapshot_is_what_the_generator_writes`) keeps it that way.

## Integration points (stub-first, as the umbrella convention asks)

This ticket delivers the search and its evidence; it does not add a web service or a migration,
and it depends on no other ticket. When it is wired into the platform:

* **Snapshot source** — `app/dataset.py::load_snapshots` is the seam. In production it reads the
  same seven columns page by page from `health_score_snapshots` (the flat CSV exists so a
  reviewer can inspect every row). No other module knows the storage.
* **Production weights** — `config/production_weights.yaml` is a local stand-in for the row in
  the weights configuration table that the health-score module reads at startup. The tool opens
  it read-only; it never writes it, and the CLI has no "apply" path.
* **Run record** — `app/calibrate.py::write_run_record` writes one JSON document with
  `status: pending_review`. In production the same document is inserted into the calibration run
  table, which carries the standard columns `id (UUID)`, `org_id`, `site_id`, `created_at`,
  `created_by`, `updated_at`, `deleted_at`.
* **No outbound traffic** — `app` imports no HTTP client and no third-party SDK; a test
  (`tests/test_contract_security.py`) fails if one is added. Configuration and secrets are not
  read from the code; the single environment variable is `HCW_OUTPUT_DIR`.
* **Money and personal data** — no amount is calculated here (weights are percentage points),
  and every row is fictional: synthetic `c00000`-style ids, no name, no account, no contact
  detail. The ticket's client is never named in the delivery.

## Acceptance criteria → evidence

1. **Every candidate satisfies sum = 100, each item 5..50, change ≤ 15** —
   `tests/test_search.py::test_every_candidate_meets_the_three_grid_constraints` walks the whole
   grid (1271 vectors) and asserts all three conditions;
   `::test_top_five_all_satisfy_the_grid` repeats the check on the five reported candidates;
   `::test_the_stability_boundary_is_inclusive_per_item` proves ±15 is allowed and 20 is not;
   `::test_the_grid_is_the_full_constrained_simplex` recounts the grid independently.
2. **Best candidate within L1 20 of the ground truth** — `::test_best_candidate_recovers_the_ground_truth`
   asserts `method_check.passed` and `method_check.l1_distance <= 20`; the run record carries both
   numbers plus the two vectors. `tests/test_generator.py::test_the_method_check_holds_on_regenerated_data`
   repeats the search on four fresh draws of the fictional data (L1 ≤ 15 each), so the check is not
   a property of one seed; `docs/seed-robustness.json` holds the wider 30-seed sweep.
3. **No company shared between train and validation** —
   `tests/test_dataset.py::test_split_uses_disjoint_companies_and_disjoint_months` asserts the
   company sets and month sets are disjoint, and `::test_every_split_row_belongs_to_its_cohort`
   checks each row against the cohort assignment.
   `::test_leakage_guard_refuses_a_company_on_both_sides`, `::test_leakage_guard_refuses_a_row_from_the_other_sides_month`
   and `::test_leakage_guard_refuses_a_row_outside_its_own_months` prove the guard fires with
   `HCW_SPLIT_LEAKAGE` for a shared company and for a row that leaks a month.
4. **Same seed reproduces the same top five** —
   `tests/test_search.py::test_ranking_is_identical_on_a_repeated_run` rebuilds the record and
   compares the weights and AUCs candidate by candidate; `::test_grid_membership_is_stable_and_repeatable`
   covers the grid itself, and `::test_the_reported_top_five_is_the_true_grid_maximum` recomputes
   all 1271 candidates with an independently written AUC and compares the ranking.

Scope lines (top-5 output with AUC/KS/CI/change, logistic reference, record-only output, fictional
data, no client name) are listed with their tests in `docs/acceptance-checklist.md`.

## Notes and limits

* The snapshot schema is intentionally a flat CSV so a reviewer can inspect it; the production
  reader would page the same five columns from `health_score_snapshots`.
* The split withholds 16640 of the 38400 rows: a validation-cohort company's training months and a
  training-cohort company's validation months are dropped so that *both* dimensions stay disjoint.
  The run record reports the withheld count and the reason, so the arithmetic is visible.
* The bootstrap interval answers "how sure are we about this AUC", not "will this weight improve
  the business". A candidate is a proposal for the calibration review, never an automatic apply.
* `data/ground_truth.json` exists only to prove the search can recover a known vector. It is not
  customer data and is not used when the tool runs against production snapshots
  (`--ground-truth` is optional).
* Tests use the committed fictional snapshot, so a clean clone runs end to end without network
  access and without a model vendor key.
