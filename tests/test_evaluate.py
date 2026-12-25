from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adult_income import (
    best_threshold,
    expected_calibration_error,
    joint_permutation_drop,
    rates_by_group,
    reliability,
    wilson_interval,
)


def test_best_threshold_picks_the_score_that_separates_the_classes() -> None:
    y = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.6, 0.7]

    threshold, f1 = best_threshold(y, scores)

    assert threshold == pytest.approx(0.6)  # predict "yes" from 0.6 up: no error at all
    assert f1 == pytest.approx(1.0)


def test_best_threshold_trades_precision_for_recall_when_that_raises_f1() -> None:
    # One positive hides among the low scores. Catching it costs two false alarms (F1 0.75),
    # which is less than missing it (F1 0.8): the best cut stays above it.
    y = [0, 0, 1, 0, 0, 1, 1]
    scores = [0.05, 0.1, 0.15, 0.2, 0.3, 0.8, 0.9]

    threshold, f1 = best_threshold(y, scores)

    assert threshold == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)


def test_wilson_interval_of_a_perfect_score_on_forty_trials() -> None:
    low, high = wilson_interval(40, 40)

    assert low == pytest.approx(0.9124, abs=1e-4)
    assert high == pytest.approx(1.0)


@pytest.mark.parametrize(("successes", "trials"), [(1, 0), (-1, 10), (11, 10)])
def test_an_impossible_proportion_is_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)


def test_rates_by_group_counts_hits_misses_and_false_alarms_per_group() -> None:
    y_true = pd.Series([1, 1, 0, 0, 1, 0, 0, 0])
    y_pred = pd.Series([1, 0, 1, 0, 1, 0, 0, 0])
    groups = pd.Series(["a", "a", "a", "a", "a", "b", "b", "b"])

    table = rates_by_group(y_true, y_pred, groups)

    assert list(table.index) == ["a", "b"]  # the larger group first
    a = table.loc["a"]
    assert (a["n"], a["positives"], a["flagged"]) == (5, 3, 3)
    assert a["base_rate"] == pytest.approx(3 / 5)
    assert a["selection_rate"] == pytest.approx(3 / 5)
    assert a["tpr"] == pytest.approx(2 / 3)
    assert a["fpr"] == pytest.approx(1 / 2)
    assert a["precision"] == pytest.approx(2 / 3)
    assert a["tpr_low"] < a["tpr"] < a["tpr_high"]


def test_a_group_without_positives_has_no_recall_and_no_precision() -> None:
    table = rates_by_group(pd.Series([0, 0]), pd.Series([0, 0]), pd.Series(["b", "b"]))

    row = table.loc["b"]
    assert pd.isna(row["tpr"])
    assert pd.isna(row["precision"])
    assert row["fpr"] == 0.0


def test_rates_by_group_refuses_inputs_of_different_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        rates_by_group(pd.Series([1, 0]), pd.Series([1]), pd.Series(["a", "a"]))


def test_a_calibrated_forecast_has_a_small_calibration_error_and_a_biased_one_does_not() -> None:
    rng = np.random.default_rng(0)
    proba = rng.uniform(size=20_000)
    outcome = rng.uniform(size=proba.size) < proba  # happens exactly as often as forecast

    table = reliability(outcome, proba, n_bins=10)

    assert len(table) == 10
    assert table["n"].sum() == proba.size
    assert np.all(np.diff(table["predicted"]) > 0)
    assert expected_calibration_error(outcome, proba) < 0.02
    assert expected_calibration_error(outcome, np.clip(proba + 0.2, 0, 1)) > 0.15


def test_joint_permutation_drop_scores_what_the_columns_carry_together() -> None:
    rng = np.random.default_rng(1)
    signal = rng.normal(size=500)
    X = pd.DataFrame({"a": signal, "b": signal.copy(), "noise": rng.normal(size=500)})
    before = X.copy()

    def correlation_with_signal(frame: pd.DataFrame) -> float:
        # A "model" that averages two copies of the same column: shuffling one copy only
        # halves its information, shuffling both destroys it.
        prediction = (frame["a"] + frame["b"]) / 2
        return float(np.corrcoef(prediction, signal)[0, 1])

    alone = joint_permutation_drop(correlation_with_signal, X, ["a"], n_repeats=5)
    together = joint_permutation_drop(correlation_with_signal, X, ["a", "b"], n_repeats=5)
    noise = joint_permutation_drop(correlation_with_signal, X, ["noise"], n_repeats=5)

    assert together.shape == (5,)
    assert together.mean() > 0.9
    assert 0.2 < alone.mean() < together.mean()
    assert noise.tolist() == [0.0] * 5
    pd.testing.assert_frame_equal(X, before)  # the input is left as it was


def test_joint_permutation_drop_rejects_unknown_columns() -> None:
    with pytest.raises(KeyError, match="'c'"):
        joint_permutation_drop(lambda frame: 0.0, pd.DataFrame({"a": [1.0]}), ["a", "c"])
