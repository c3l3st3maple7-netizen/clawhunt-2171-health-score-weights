"""L2-regularised logistic regression, used only as a reference.

The fit is a plain Newton/IRLS iteration on standardised inputs with the intercept
unpenalised. Its coefficients are converted into a non-negative normalised weight
vector so a reviewer can compare "what the data says" with "what the grid search
proposes". The converted vector is reported, never applied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import auc


@dataclass(frozen=True)
class Fit:
    mean: np.ndarray
    scale: np.ndarray
    beta: np.ndarray  # five coefficients followed by the intercept
    iterations: int
    converged: bool


@dataclass(frozen=True)
class LogisticReference:
    coefficients: dict[str, float]
    weights: tuple[int, ...]
    train_auc: float
    validation_auc: float
    iterations: int
    converged: bool

    def as_dict(self, subitems: tuple[str, ...]) -> dict:
        return {
            "standardised_coefficients": {name: round(value, 6) for name, value in self.coefficients.items()},
            "converted_weights": dict(zip(subitems, self.weights, strict=False)),
            "train_auc": round(self.train_auc, 6),
            "validation_auc": round(self.validation_auc, 6),
            "iterations": self.iterations,
            "converged": self.converged,
            "note": (
                "reference only: negative coefficients are clipped to 0 before normalising to 100; "
                "a missing sub-item is filled with the training column mean, never scored as 0"
            ),
        }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _column_means(features: np.ndarray, missing: np.ndarray | None) -> np.ndarray:
    """Column means over the observed cells only; an all-missing column falls back to 0."""

    if missing is None:
        return features.mean(axis=0)
    counts = (~missing).sum(axis=0)
    totals = np.where(missing, 0.0, features).sum(axis=0)
    return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)


def impute_missing(features: np.ndarray, missing: np.ndarray | None, fill: np.ndarray) -> np.ndarray:
    """Replace a missing sub-item with ``fill`` instead of letting it read as a score of 0.

    The grid score treats a missing sub-item as *no signal* and renormalises the remaining
    weights.  The logistic reference has no weights to renormalise, so a missing cell is
    filled with the training column mean: after standardisation it sits at 0 and adds
    nothing to the logit, which is the same "no signal" meaning.
    """

    values = np.asarray(features, dtype=np.float64)
    if missing is None or not bool(missing.any()):
        return values
    return np.where(np.asarray(missing, dtype=bool), np.asarray(fill, dtype=np.float64), values)


def fit_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 1.0,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
    missing: np.ndarray | None = None,
) -> Fit:
    features = np.asarray(features, dtype=np.float64)
    missing_mask = None if missing is None else np.asarray(missing, dtype=bool)
    prepared = impute_missing(features, missing_mask, _column_means(features, missing_mask))
    mean = prepared.mean(axis=0)
    scale = prepared.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.hstack([(prepared - mean) / scale, np.ones((prepared.shape[0], 1))])
    beta = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.full(design.shape[1], float(l2))
    penalty[-1] = 0.0
    converged = False
    iterations = 0
    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        probabilities = _sigmoid(design @ beta)
        gradient = design.T @ (labels - probabilities) - penalty * beta
        variance = probabilities * (1.0 - probabilities)
        hessian = design.T @ (design * variance[:, None]) + np.diag(penalty)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:  # pragma: no cover - needs a degenerate design
            break
        beta = beta + step
        if float(np.max(np.abs(step))) < tolerance:
            converged = True
            break
    return Fit(mean=mean, scale=scale, beta=beta, iterations=iterations, converged=converged)


def predict(features: np.ndarray, fit: Fit, *, missing: np.ndarray | None = None) -> np.ndarray:
    prepared = impute_missing(features, missing, fit.mean)
    standardised = (prepared - fit.mean) / fit.scale
    return _sigmoid(standardised @ fit.beta[:-1] + fit.beta[-1])


def _to_weight_vector(coefficients: np.ndarray) -> tuple[int, ...]:
    positive = np.clip(coefficients, 0.0, None)
    if positive.sum() <= 0:  # pragma: no cover - possible on a constant label column
        return (20, 20, 20, 20, 20)
    raw = positive / positive.sum() * 100.0
    rounded = [round(value) for value in raw]
    drift = 100 - sum(rounded)
    rounded[int(np.argmax(raw))] += drift
    return tuple(int(value) for value in rounded)


def reference_weights(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    *,
    subitems: tuple[str, ...],
    l2: float = 1.0,
    train_missing: np.ndarray | None = None,
    validation_missing: np.ndarray | None = None,
) -> LogisticReference:
    train_features = np.asarray(train_features, dtype=np.float64)
    train_missing = None if train_missing is None else np.asarray(train_missing, dtype=bool)
    fit = fit_logistic(train_features, train_labels, l2=l2, missing=train_missing)
    coefficients = fit.beta[:-1]
    return LogisticReference(
        coefficients={name: float(value) for name, value in zip(subitems, coefficients, strict=False)},
        weights=_to_weight_vector(coefficients),
        train_auc=auc(predict(train_features, fit, missing=train_missing), train_labels),
        validation_auc=auc(
            predict(validation_features, fit, missing=validation_missing), validation_labels
        ),
        iterations=fit.iterations,
        converged=fit.converged,
    )
