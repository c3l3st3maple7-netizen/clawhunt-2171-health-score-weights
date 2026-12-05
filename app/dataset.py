"""Dataset loading and the time + company split.

A snapshot row carries five normalised sub-item scores in 0..100, the month it was
taken, the company it belongs to and the outcome label the calibration run tries to
predict (``1`` = the company stayed active in the next observation window).

The split is deliberately two-dimensional:

* **time** — the oldest ``train_ratio`` of the months are the training months, the rest
  are validation months;
* **company group** — companies are assigned to one of the two cohorts *before* the
  time split, and a company only ever appears in its own cohort. That is what keeps a
  company's repeated monthly snapshots from sitting on both sides of the split.

``assert_no_leakage`` checks both dimensions and is called by the loader, so a dataset
that reuses a company across the split cannot be scored at all.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SUBITEMS
from .errors import ErrorCode, HcwError

REQUIRED_COLUMNS: tuple[str, ...] = ("company_pid", "month", *SUBITEMS, "label")


@dataclass(frozen=True)
class Dataset:
    company_pid: np.ndarray
    month: np.ndarray
    features: np.ndarray  # shape (n, 5), float, 0..100
    label: np.ndarray  # shape (n,), int 0/1
    missing: np.ndarray  # shape (n, 5), bool - True where a sub-item has no value

    def __len__(self) -> int:
        return int(self.label.shape[0])


@dataclass(frozen=True)
class Split:
    train: Dataset
    validation: Dataset
    train_months: tuple[int, ...]
    validation_months: tuple[int, ...]

    def as_summary(self) -> dict:
        return {
            "train_rows": len(self.train),
            "validation_rows": len(self.validation),
            "train_companies": len(set(self.train.company_pid.tolist())),
            "validation_companies": len(set(self.validation.company_pid.tolist())),
            "train_months": list(self.train_months),
            "validation_months": list(self.validation_months),
            "train_positive_rate": round(float(self.train.label.mean()), 4) if len(self.train) else 0.0,
            "validation_positive_rate": round(float(self.validation.label.mean()), 4)
            if len(self.validation)
            else 0.0,
        }


def load_snapshots(path: str | Path) -> Dataset:
    source = Path(path)
    if not source.exists():
        raise HcwError(ErrorCode.DATASET_NOT_FOUND, f"snapshot file not found: {source}")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        missing = [name for name in REQUIRED_COLUMNS if name not in header]
        if missing:
            raise HcwError(
                ErrorCode.DATASET_INVALID,
                f"{source.name} is missing required columns",
                detail={"missing": missing},
            )
        companies: list[str] = []
        months: list[int] = []
        rows: list[list[float]] = []
        missing_flags: list[list[bool]] = []
        labels: list[int] = []
        for line_no, row in enumerate(reader, start=2):
            company = (row.get("company_pid") or "").strip()
            if not company:
                raise HcwError(ErrorCode.DATASET_INVALID, f"{source.name}:{line_no}: empty company_pid")
            try:
                month = int(row["month"])
            except (TypeError, ValueError) as exc:
                raise HcwError(
                    ErrorCode.DATASET_INVALID, f"{source.name}:{line_no}: month must be an integer"
                ) from exc
            values: list[float] = []
            flags: list[bool] = []
            for name in SUBITEMS:
                raw = (row.get(name) or "").strip()
                if raw == "":
                    values.append(0.0)
                    flags.append(True)
                    continue
                try:
                    value = float(raw)
                except ValueError as exc:
                    raise HcwError(
                        ErrorCode.DATASET_INVALID, f"{source.name}:{line_no}: {name} is not a number"
                    ) from exc
                if math.isnan(value) or math.isinf(value) or value < 0 or value > 100:
                    raise HcwError(
                        ErrorCode.DATASET_INVALID,
                        f"{source.name}:{line_no}: {name} must be within 0..100",
                    )
                values.append(value)
                flags.append(False)
            label_raw = (row.get("label") or "").strip()
            if label_raw not in {"0", "1"}:
                raise HcwError(
                    ErrorCode.DATASET_INVALID, f"{source.name}:{line_no}: label must be 0 or 1"
                )
            companies.append(company)
            months.append(month)
            rows.append(values)
            missing_flags.append(flags)
            labels.append(int(label_raw))
    if not rows:
        raise HcwError(ErrorCode.DATASET_INVALID, f"{source.name} has no data rows")
    return Dataset(
        company_pid=np.asarray(companies, dtype=object),
        month=np.asarray(months, dtype=np.int64),
        features=np.asarray(rows, dtype=np.float64),
        label=np.asarray(labels, dtype=np.int64),
        missing=np.asarray(missing_flags, dtype=bool),
    )


def _subset(data: Dataset, mask: np.ndarray) -> Dataset:
    return Dataset(
        company_pid=data.company_pid[mask],
        month=data.month[mask],
        features=data.features[mask],
        label=data.label[mask],
        missing=data.missing[mask],
    )


def company_cohorts(companies: Iterable[str], *, seed: int, train_ratio: float) -> dict[str, str]:
    """Assign every company to ``train`` or ``validation`` once, deterministically."""

    unique = sorted(set(companies))
    order = np.random.default_rng(seed).permutation(len(unique))
    cutoff = max(1, min(len(unique) - 1, round(len(unique) * train_ratio)))
    cohorts: dict[str, str] = {}
    for position, index in enumerate(order):
        cohorts[unique[index]] = "train" if position < cutoff else "validation"
    return cohorts


def split_dataset(data: Dataset, *, train_ratio: float, seed: int) -> Split:
    if not 0.0 < train_ratio < 1.0:
        raise HcwError(ErrorCode.CONFIG_INVALID, "train_ratio must be between 0 and 1")
    months = sorted(set(int(m) for m in data.month.tolist()))
    if len(months) < 2:
        raise HcwError(ErrorCode.DATASET_INVALID, "at least two distinct months are required to split time")
    cutoff_index = max(1, min(len(months) - 1, round(len(months) * train_ratio)))
    train_months = tuple(months[:cutoff_index])
    validation_months = tuple(months[cutoff_index:])

    cohorts = company_cohorts(data.company_pid.tolist(), seed=seed, train_ratio=train_ratio)
    cohort_of_row = np.asarray([cohorts[company] for company in data.company_pid.tolist()], dtype=object)

    month_of_row = data.month
    train_mask = np.isin(month_of_row, train_months) & (cohort_of_row == "train")
    validation_mask = np.isin(month_of_row, validation_months) & (cohort_of_row == "validation")
    train = _subset(data, train_mask)
    validation = _subset(data, validation_mask)
    split = Split(train=train, validation=validation, train_months=train_months, validation_months=validation_months)
    assert_no_leakage(split)
    if len(validation) == 0:
        raise HcwError(
            ErrorCode.EMPTY_VALIDATION,
            "the validation slice is empty: check the month range and the company cohorts",
        )
    return split


def assert_no_leakage(split: Split) -> None:
    """Both split dimensions must be disjoint, on the rows and not only on the labels.

    Comparing the declared month tuples alone is not enough: a slice can carry a row from
    the other side's month while its own month tuple stays clean.  That is exactly the leak
    this guard exists to stop, so every row is checked against its own side's months and
    against the other side's months as well.
    """

    train_companies = set(split.train.company_pid.tolist())
    validation_companies = set(split.validation.company_pid.tolist())
    shared_companies = sorted(train_companies & validation_companies)

    train_month_set = set(split.train_months)
    validation_month_set = set(split.validation_months)
    shared_months = sorted(train_month_set & validation_month_set)

    train_row_months = {int(month) for month in split.train.month.tolist()}
    validation_row_months = {int(month) for month in split.validation.month.tolist()}
    train_rows_outside = sorted(train_row_months - train_month_set)
    validation_rows_outside = sorted(validation_row_months - validation_month_set)

    if shared_companies or shared_months or train_rows_outside or validation_rows_outside:
        raise HcwError(
            ErrorCode.SPLIT_LEAKAGE,
            "the split leaks: shared companies, shared months, or rows outside the declared months",
            detail={
                "shared_companies": shared_companies[:10],
                "shared_company_count": len(shared_companies),
                "shared_months": shared_months,
                "train_rows_outside_train_months": train_rows_outside,
                "validation_rows_outside_validation_months": validation_rows_outside,
            },
        )
