import numpy as np
import pytest

from src.evaluation.metrics import evaluate, last_cycle_mask, nasa_score


def test_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    m = evaluate(y, y)
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1 and m["NASA_score"] == 0


def test_known_values():
    m = evaluate([0, 0, 0, 0], [1, -1, 1, -1])
    assert m["MAE"] == 1 and m["RMSE"] == 1


def test_nasa_score_penalises_late_more_than_early():
    late = nasa_score([50], [60])   # prédit trop tard (d=+10)
    early = nasa_score([50], [40])  # prédit trop tôt (d=-10)
    assert late == pytest.approx(np.exp(1) - 1)
    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late > early


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate([1, 2], [1])


def test_last_cycle_mask():
    m = last_cycle_mask([1, 1, 2, 2, 2], [1, 2, 1, 2, 3])
    assert m.tolist() == [False, True, False, False, True]


def test_r2_is_nan_when_truth_is_constant():
    m = evaluate([0.0, 0.0, 0.0], [1.0, 2.0, 3.0])
    assert np.isnan(m["R2"])
