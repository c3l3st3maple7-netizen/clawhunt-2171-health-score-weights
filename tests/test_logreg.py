"""The logistic reference is a reference: it must fit, and it must not be applied."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import SUBITEMS
from app.logreg import fit_logistic, predict, reference_weights


def _toy(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    features = rng.uniform(0, 100, size=(n, 5))
    latent = features @ np.array([0.5, -0.2, 0.9, 0.1, -0.4]) / 100.0
    labels = (rng.random(n) < 1 / (1 + np.exp(-(latent - 0.35) * 6))).astype(int)
    return features, labels


def test_fit_converges_on_separable_toy_data():
    features, labels = _toy()
    fit = fit_logistic(features, labels)
    assert fit.converged
    assert fit.beta.shape[0] == 6
    assert fit.iterations <= 100


def test_predictions_are_probabilities():
    features, labels = _toy()
    fit = fit_logistic(features, labels)
    probabilities = predict(features, fit)
    assert probabilities.shape == labels.shape
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)


def test_reference_weights_are_non_negative_and_sum_to_one_hundred():
    features, labels = _toy()
    reference = reference_weights(features[:300], labels[:300], features[300:], labels[300:], subitems=SUBITEMS)
    assert reference.weights
    assert sum(reference.weights) == 100
    assert all(value >= 0 for value in reference.weights)
    assert set(reference.coefficients) == set(SUBITEMS)
    assert reference.train_auc >= 0.5


def test_reference_is_deterministic():
    features, labels = _toy()
    first = reference_weights(features[:300], labels[:300], features[300:], labels[300:], subitems=SUBITEMS)
    second = reference_weights(features[:300], labels[:300], features[300:], labels[300:], subitems=SUBITEMS)
    assert first.weights == second.weights
    assert first.coefficients == second.coefficients


def test_reference_on_the_real_dataset_beats_a_coin_flip(record):
    reference = record["logistic_reference"]
    assert reference["validation_auc"] > 0.7
    assert reference["converged"] is True
    assert sum(reference["converted_weights"].values()) == 100
    assert reference["note"].startswith("reference only")


def test_a_missing_subitem_is_imputed_with_the_training_mean_not_zero():
    """The grid score renormalises a missing item; the logistic fit must not read it as 0."""

    features, labels = _toy()
    missing = np.zeros_like(features, dtype=bool)
    missing[0, 0] = True

    with_missing = fit_logistic(features, labels, missing=missing)

    filled = features.copy()
    filled[0, 0] = features[~missing[:, 0], 0].mean()
    mean_filled = fit_logistic(filled, labels)
    assert np.allclose(with_missing.beta, mean_filled.beta, atol=1e-10)

    zero_filled = features.copy()
    zero_filled[0, 0] = 0.0
    with_zero = fit_logistic(zero_filled, labels)
    assert not np.allclose(with_missing.beta, with_zero.beta, atol=1e-10)


def test_predict_ignores_the_missing_cell_it_was_given():
    features, labels = _toy()
    missing = np.zeros_like(features, dtype=bool)
    missing[3, 2] = True
    fit = fit_logistic(features, labels, missing=missing)
    damaged = features.copy()
    damaged[3, 2] = 0.0  # whatever the cell holds must not matter once it is flagged missing
    assert predict(features, fit, missing=missing)[3] == pytest.approx(predict(damaged, fit, missing=missing)[3])


def test_reference_accepts_both_slices_with_missing_cells():
    features, labels = _toy()
    missing = np.zeros_like(features, dtype=bool)
    missing[::7, 1] = True
    reference = reference_weights(
        features[:300],
        labels[:300],
        features[300:],
        labels[300:],
        subitems=SUBITEMS,
        train_missing=missing[:300],
        validation_missing=missing[300:],
    )
    assert sum(reference.weights) == 100
    assert all(value >= 0 for value in reference.weights)
    assert reference.validation_auc >= 0.5
    assert "mean" in reference.as_dict(SUBITEMS)["note"]
