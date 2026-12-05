# Acceptance checklist — S6-CAL-008 (problem 2171)

Every line of the ticket's acceptance criteria and scope is paired with the artefact or test that
proves it. Run `./scripts/verify.sh` (ruff + mypy + pytest + one end-to-end run) to reproduce all
of it; `docs/test-results.txt` holds the raw output of the last run.

Ticket terms: sub-items `event, interaction, resource, opportunity, space`; grid 5..50 step 5, sum
100, per-item change ≤ 15 points; split by time (first 70 % of months train, last 30 % validation)
with company grouping against leakage; objective = validation AUC maximum, ties by smallest L1 to
the current weights; an L2 logistic regression on the five standardised inputs is a reference only;
the method check requires L1 ≤ 20 to `ground_truth.json` on fictional data; output the top 5 with
validation AUC, KS, 95 % CI and the change against the current weights; write candidates to the
calibration run record only.

## The four acceptance criteria

| # | Criterion | Evidence | Result |
| --- | --- | --- | --- |
| 1 | Every candidate: sum = 100, each item 5..50, change ≤ 15 (test assertion) | `tests/test_search.py::test_every_candidate_meets_the_three_grid_constraints` (all 1271), `::test_top_five_all_satisfy_the_grid`, `::test_the_stability_boundary_is_inclusive_per_item`, `::test_the_grid_is_the_full_constrained_simplex` | pass |
| 2 | Best candidate within L1 20 of the true weights (test passes) | `tests/test_search.py::test_best_candidate_recovers_the_ground_truth`; `tests/test_generator.py::test_the_method_check_holds_on_regenerated_data` (4 fresh seeds, L1 ≤ 15); `docs/seed-robustness.json` (30 seeds, all ≤ 10); record `method_check.l1_distance = 0`, `threshold = 20`, `passed = true` | pass |
| 3 | Train and validation share no `company_pid` (test assertion) | `tests/test_dataset.py::test_split_uses_disjoint_companies_and_disjoint_months`, `::test_every_split_row_belongs_to_its_cohort`, `::test_leakage_guard_refuses_a_company_on_both_sides` | pass (2240 vs 960 companies, intersection empty) |
| 4 | The same seed reproduces the same top five (test passes) | `tests/test_search.py::test_ranking_is_identical_on_a_repeated_run`, `::test_grid_membership_is_stable_and_repeatable`, `::test_the_reported_top_five_is_the_true_grid_maximum` | pass (identical weights and AUCs) |

## Scope lines from the description

| Requirement | Where it is implemented | Where it is tested |
| --- | --- | --- |
| `cal search-health-weights` command | `app/cli.py` (argparse sub-command) | `tests/test_cli.py` (6 cases: record, read-only production file, bad weights, missing snapshots, unwritable output, version/summary) |
| 5 sub-items, fixed order | `app/config.py::SUBITEMS`, `WeightsConfig.as_dict` | `tests/test_config.py::test_production_weights_load_in_subitem_order` |
| Grid: multiple of 5, 5..50, sum 100 | `app/search.py::enumerate_candidates` | `tests/test_search.py::test_every_candidate_meets_the_three_grid_constraints` |
| Stability ≤ 15 points per item, relative to production | `enumerate_candidates` (`abs(value - start) > max_change_points` rejects) | `::test_the_stability_boundary_is_inclusive_per_item` (±15 in, +20 out) |
| Time split, first 70 % of months train | `app/dataset.py::split_dataset` (12 months → 0–7 train, 8–11 validation) | `tests/test_dataset.py::test_split_uses_disjoint_companies_and_disjoint_months` |
| Company grouping to prevent leakage | `app/dataset.py::company_cohorts`, `assert_no_leakage` | `::test_leakage_guard_refuses_a_company_on_both_sides`, `::test_leakage_guard_refuses_a_row_from_the_other_sides_month` |
| Objective = validation AUC max | `app/search.py::rank_candidates` | `::test_the_reported_top_five_is_the_true_grid_maximum` (independent recomputation of all 1271) |
| Tie → smallest L1 to current weights | `rank_candidates` sort key `(-auc, l1, vector)` | `::test_ties_are_broken_by_distance_to_production` |
| L2 logistic regression on 5 standardised inputs, reference only | `app/logreg.py::fit_logistic`, `reference_weights` | `tests/test_logreg.py` (fit, convergence, probabilities, non-negative normalised weights, determinism, missing-cell handling) |
| Coefficients → non-negative normalised weights (not applied) | `app/logreg.py::_to_weight_vector`; the record has no apply path | `::test_reference_weights_are_non_negative_and_sum_to_one_hundred` |
| Method check: best candidate L1 ≤ 20 vs `ground_truth.json` on fictional data | `app/calibrate.py` (`method_check` block) | `tests/test_search.py::test_best_candidate_recovers_the_ground_truth`, `tests/test_input_hardening.py::test_a_valid_ground_truth_on_the_fast_config_still_passes` |
| Top 5 with validation AUC, KS, 95 % CI, change vs current | `app/calibrate.py`, `app/search.py::Candidate.as_dict` | `tests/test_cli.py::test_cli_writes_a_pending_review_record` (5 candidates), `tests/test_search.py::test_top_five_all_satisfy_the_grid` |
| Candidates only in the calibration run record, never applied | record `status: pending_review`, `policy`; production file opened read-only | `tests/test_cli.py::test_production_weights_are_never_modified`, `tests/test_delivery_contract.py::test_no_module_opens_the_production_weights_for_writing`, `tests/test_contract_security.py::test_the_weights_and_snapshot_readers_never_write` |
| No external transmission | `app` imports no network client or foreign SDK | `tests/test_contract_security.py::test_the_tool_makes_no_network_call_and_imports_no_foreign_sdk` |
| No amount calculation | weights are percentage points; no currency field anywhere | reviewed by inspection; no `Decimal`/currency code in `app/` |
| Fictional data only, no real personal or corporate information | `scripts/generate_dataset.py`, `data/health_snapshots.csv` | `tests/test_contract_security.py::test_the_data_file_is_entirely_fictional`, `::test_no_personal_or_corporate_identifier_leaks_into_the_delivery`, `tests/test_generator.py::test_the_committed_snapshot_is_what_the_generator_writes` |
| Client name absent from the delivery | README and docs describe the tool, never the client | `::test_no_customer_or_client_name_appears` |
| Deliverables: search script, logistic reference, candidate JSON sample, unit tests, README | `app/`, `docs/sample-run.json`, `tests/`, `README.md` | `tests/test_delivery_contract.py::test_the_repository_ships_the_files_a_reviewer_expects` |

## Umbrella conventions and delivery format (统一技术约定 / 交付方式)

| Convention | How this ticket meets it |
| --- | --- |
| Python 3.11+ | `pyproject.toml` `target-version = "py311"`, mypy `python_version = "3.11"`; CI runs 3.12 (the ticket's "3.11+"), tests run on 3.12.16 |
| FastAPI / SQLAlchemy 2 / Alembic / PostgreSQL 16 / Redis | This ticket creates no table, service or migration — it is a batch search plus a run-record writer, and it has no dependency on another ticket. The production wiring (snapshot reader, calibration run table with the standard columns, weights config row) is named in the README's *Integration points* section instead of being stubbed out. |
| Business tables carry id(UUID), org_id, site_id, created_at, created_by, updated_at, deleted_at | No business table is created here. The run record maps to the calibration run table, and those columns are listed at the integration point. |
| Amounts stored as integer cents | Not applicable: weights are percentage points and no amount is computed anywhere (`app` has no currency type). |
| Configuration and secrets only from environment variables | No secret is used. Run settings and the current weights are versioned YAML inputs so a review can diff them; the only environment variable is `HCW_OUTPUT_DIR` (output directory), and a test fails if `app` reads any other variable or contains a secret literal. In production the weights come from the configuration table, not this file. |
| No third-party SDK that sends data overseas | `app` imports no HTTP client and no SDK; `tests/test_contract_security.py` enforces it. |
| Stub/mock any dependency and document the integration point in the README | No dependency exists (the ticket says 依赖：无). The three seams that will exist in production are documented in the README. |
| Delivery: GitHub repo + README (run and test) + test results; documents in Markdown | `README.md` (run, test, layout, numbers), `docs/test-results.txt` (raw output), `docs/sample-run.json` (candidate JSON sample), `docs/acceptance-checklist.md` (this file). No design artefact is required for this ticket. |
| Fictional data only, client name absent, ticket information used only for this ticket | Enforced by `tests/test_contract_security.py` (fictional ids, no identifiers, no client name). |

## Reproduced numbers (this run)

```
candidates evaluated          1271
train / validation rows       17920 / 3840   (16640 withheld to keep both dimensions disjoint)
train / validation companies  2240 / 960
rank 1  weights 25/20/25/20/10  AUC 0.979319  KS 0.847360  CI95 [0.975040, 0.983301]  L1 10
rank 2  weights 25/25/25/15/10  AUC 0.979160  KS 0.845198  L1 20
rank 3  weights 25/25/25/20/5   AUC 0.979103  KS 0.843174  L1 20
rank 4  weights 25/25/20/20/10  AUC 0.979103  KS 0.845186  L1 20
rank 5  weights 30/20/25/15/10  AUC 0.979036  KS 0.846058  L1 20
logistic reference             coefficients 2.569237 / 1.157024 / 2.279159 / 1.501281 / 0.463884
                               converted 31/15/29/19/6, validation AUC 0.979063, 9 IRLS steps
method check                   best candidate vs ground truth 25/20/25/20/10 → L1 0 ≤ 20 → passed
seed sweep (30 seeds)          L1 min 0 / mean 4.67 / max 10; 30 of 30 within L1 10
```

The top five span 0.000283 AUC, inside rank 1's interval. Rank 1 is also the candidate that moves
production least (L1 10 against 20 for the other four), so the record's `review_hint` names the
tied ranks but has nothing smaller to prefer — the reviewer still decides, the tool only records.

## How to reproduce

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m ruff check .
python3 -m mypy
python3 -m pytest -v
python3 -m app.cli search-health-weights --out runs/calibration.json
```
