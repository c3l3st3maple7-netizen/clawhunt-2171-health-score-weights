"""Configuration is validated before any score is computed."""

from __future__ import annotations

import pytest

from app.config import SUBITEMS, load_production_weights, load_search_config
from app.errors import ErrorCode, HcwError


def test_production_weights_load_in_subitem_order(root):
    config = load_production_weights(root / "config" / "production_weights.yaml")
    assert config.weights == (20, 20, 25, 20, 15)
    assert config.as_dict() == dict(zip(SUBITEMS, config.weights, strict=False))


def test_weights_must_sum_to_one_hundred(weights_file):
    with pytest.raises(HcwError) as error:
        load_production_weights(weights_file({"event": 20, "interaction": 20, "resource": 25, "opportunity": 20, "space": 10}))
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_weights_must_name_every_subitem(weights_file):
    with pytest.raises(HcwError) as error:
        load_production_weights(weights_file({"event": 50, "interaction": 50}))
    assert error.value.code is ErrorCode.CONFIG_INVALID
    detail = error.value.detail
    assert "space" in detail["missing"] or len(detail["missing"]) == 3


def test_weights_must_be_integers(tmp_path):
    path = tmp_path / "fractional.yaml"
    path.write_text(
        "weights:\n  event: 20.5\n  interaction: 20\n  resource: 25\n  opportunity: 20\n  space: 14.5\n",
        encoding="utf-8",
    )
    with pytest.raises(HcwError) as error:
        load_production_weights(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_unknown_weight_name_is_refused(tmp_path):
    path = tmp_path / "extra.yaml"
    path.write_text(
        "weights:\n  event: 20\n  interaction: 20\n  resource: 25\n  opportunity: 20\n  space: 15\n  bonus: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(HcwError) as error:
        load_production_weights(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_missing_file_is_a_coded_failure(tmp_path):
    with pytest.raises(HcwError) as error:
        load_production_weights(tmp_path / "absent.yaml")
    assert error.value.code is ErrorCode.CONFIG_NOT_FOUND


def test_search_config_round_trips(root):
    config = load_search_config(root / "config" / "search.yaml")
    assert config.step == 5
    assert config.max_change_points == 15
    assert 0.5 <= config.train_ratio <= 0.95
    assert config.thresholds.active_min > config.thresholds.silent_max


def test_thresholds_that_invert_are_refused(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text("thresholds:\n  active_min: 30\n  silent_max: 70\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_search_config(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID


def test_grid_bounds_must_be_multiples_of_the_step(tmp_path):
    path = tmp_path / "search.yaml"
    path.write_text("search:\n  step: 5\n  minimum: 3\n  maximum: 50\n", encoding="utf-8")
    with pytest.raises(HcwError) as error:
        load_search_config(path)
    assert error.value.code is ErrorCode.CONFIG_INVALID
