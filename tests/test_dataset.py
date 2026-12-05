"""Dataset split: time and company cohorts must not leak."""

from __future__ import annotations

import numpy as np
import pytest

from app.dataset import Dataset, assert_no_leakage, company_cohorts, load_snapshots, split_dataset
from app.errors import ErrorCode, HcwError


def test_split_uses_disjoint_companies_and_disjoint_months(root):
    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=0.7, seed=20261129)
    train_companies = set(split.train.company_pid.tolist())
    validation_companies = set(split.validation.company_pid.tolist())
    assert train_companies, "train slice must not be empty"
    assert validation_companies, "validation slice must not be empty"
    assert train_companies.isdisjoint(validation_companies)
    assert set(split.train_months).isdisjoint(split.validation_months)
    assert max(split.train_months) < min(split.validation_months)


def test_every_split_row_belongs_to_its_cohort(root):
    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=0.7, seed=20261129)
    cohorts = company_cohorts(data.company_pid.tolist(), seed=20261129, train_ratio=0.7)
    assert all(cohorts[company] == "train" for company in set(split.train.company_pid.tolist()))
    assert all(cohorts[company] == "validation" for company in set(split.validation.company_pid.tolist()))


def test_leakage_guard_refuses_a_company_on_both_sides(root):
    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=0.7, seed=20261129)
    shared_company = split.train.company_pid[0]
    leaking_validation = Dataset(
        company_pid=np.asarray([shared_company], dtype=object),
        month=np.asarray([99], dtype=np.int64),
        features=np.zeros((1, 5)),
        label=np.zeros(1, dtype=np.int64),
        missing=np.zeros((1, 5), dtype=bool),
    )
    from app.dataset import Split

    leaking = Split(
        train=split.train,
        validation=leaking_validation,
        train_months=split.train_months,
        validation_months=split.validation_months,
    )
    with pytest.raises(HcwError) as error:
        assert_no_leakage(leaking)
    assert error.value.code is ErrorCode.SPLIT_LEAKAGE


def test_leakage_guard_refuses_a_row_from_the_other_sides_month(root):
    """The declared month tuples can stay clean while a row leaks the other side's month."""

    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=0.7, seed=20261129)
    from app.dataset import Split

    leaking_train = Dataset(
        company_pid=split.train.company_pid,
        month=np.full(len(split.train), split.validation_months[0], dtype=np.int64),
        features=split.train.features,
        label=split.train.label,
        missing=split.train.missing,
    )
    leaking = Split(
        train=leaking_train,
        validation=split.validation,
        train_months=split.train_months,
        validation_months=split.validation_months,
    )
    with pytest.raises(HcwError) as error:
        assert_no_leakage(leaking)
    assert error.value.code is ErrorCode.SPLIT_LEAKAGE
    detail = error.value.detail
    assert detail["train_rows_outside_train_months"] == [split.validation_months[0]]
    assert detail["shared_companies"] == []


def test_leakage_guard_refuses_a_row_outside_its_own_months(root):
    data = load_snapshots(root / "data" / "health_snapshots.csv")
    split = split_dataset(data, train_ratio=0.7, seed=20261129)
    from app.dataset import Split

    early_month = split.train_months[0]
    leaking_validation = Dataset(
        company_pid=np.asarray(["c99999"], dtype=object),
        month=np.asarray([early_month], dtype=np.int64),
        features=np.zeros((1, 5)),
        label=np.zeros(1, dtype=np.int64),
        missing=np.zeros((1, 5), dtype=bool),
    )
    leaking = Split(
        train=split.train,
        validation=leaking_validation,
        train_months=split.train_months,
        validation_months=split.validation_months,
    )
    with pytest.raises(HcwError) as error:
        assert_no_leakage(leaking)
    assert error.value.detail["validation_rows_outside_validation_months"] == [early_month]


def test_every_snapshot_row_is_accounted_for(record):
    """train + validation + excluded must equal every row; a reviewer can see where the rest went."""

    data = record["data"]
    assert data["train_rows"] + data["validation_rows"] + data["excluded_rows"] == data["rows"]
    assert data["excluded_rows"] > 0
    assert "disjoint" in data["excluded_rows_reason"]
    assert set(data["train_months"]).isdisjoint(data["validation_months"])


def test_company_cohorts_are_deterministic():
    companies = [f"c{index}" for index in range(50)]
    first = company_cohorts(companies, seed=5, train_ratio=0.7)
    second = company_cohorts(list(reversed(companies)), seed=5, train_ratio=0.7)
    assert first == second
    assert sum(1 for value in first.values() if value == "train") == 35


def test_snapshot_loader_rejects_a_missing_column(small_dataset, tmp_path):
    broken = tmp_path / "broken.csv"
    broken.write_text("company_pid,month,event,label\na,0,10,1\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_snapshots(broken)
    assert error.value.code is ErrorCode.DATASET_INVALID


def test_snapshot_loader_rejects_a_bad_label(small_dataset, tmp_path):
    broken = tmp_path / "broken.csv"
    broken.write_text(
        "company_pid,month,event,interaction,resource,opportunity,space,label\na,0,10,10,10,10,10,2\n",
        encoding="utf-8",
    )
    with pytest.raises(HcwError) as error:
        load_snapshots(broken)
    assert error.value.code is ErrorCode.DATASET_INVALID


def test_missing_file_is_a_config_level_failure(tmp_path):
    with pytest.raises(HcwError) as error:
        load_snapshots(tmp_path / "nope.csv")
    assert error.value.code is ErrorCode.DATASET_NOT_FOUND
