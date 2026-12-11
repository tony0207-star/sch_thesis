import numpy as np

from surge_crash_detection.labeling.realtime import (
    classify_running_high_risk_states,
    label_running_high_forward,
)

MINUTE = 60_000


def _label(timestamps, lows, current_close=95.0, close_minutes=20, horizon=3, threshold=0.30):
    return label_running_high_forward(
        sample_index=0,
        timestamps_ms=np.asarray(timestamps, dtype=np.int64),
        lows=np.asarray(lows, dtype=np.float64),
        running_high=100.0,
        current_close=current_close,
        close_timestamp_ms=close_minutes * MINUTE,
        horizon_minutes=horizon,
        drawdown_threshold=threshold,
    )


def test_running_high_ignores_prediction_bar_and_records_first_future_hit():
    result = _label(
        [0, MINUTE, 2 * MINUTE, 3 * MINUTE],
        [50.0, 95.0, 69.0, 60.0],
    )
    assert result.value == "1"
    assert result.status == "positive_observed"
    assert result.first_hit_index == 2
    assert result.first_hit_minutes_after_prediction == 2


def test_already_reached_crash_threshold_is_outside_risk_set():
    result = _label([0, MINUTE, 2 * MINUTE], [60.0, 50.0, 40.0], current_close=70.0)
    assert result.value == ""
    assert result.status == "already_crashed_before_prediction"


def test_incomplete_negative_window_is_unlabeled_for_gap_or_session_close():
    gap = _label([0, MINUTE, 3 * MINUTE], [95.0, 90.0, 90.0])
    assert gap.value == ""
    assert gap.status == "insufficient_minute_gap"

    truncated = _label([0, MINUTE, 2 * MINUTE], [95.0, 90.0, 90.0], close_minutes=3)
    assert truncated.value == ""
    assert truncated.status == "insufficient_session_truncated"


def test_sensitivity_threshold_uses_its_own_risk_threshold():
    result = _label(
        [0, MINUTE, 2 * MINUTE],
        [95.0, 79.0, 70.0],
        current_close=85.0,
        horizon=2,
        threshold=0.20,
    )
    assert result.value == "1"
    assert result.first_hit_index == 1


def test_confirmed_prior_crash_is_sticky_and_same_bar_order_is_censored():
    confirmed = classify_running_high_risk_states(
        np.asarray([100.0, 105.0, 104.0]),
        np.asarray([95.0, 68.0, 80.0]),
        np.asarray([98.0, 90.0, 90.0]),
        0.30,
    )
    assert confirmed == [
        "at_risk",
        "already_crashed_before_prediction",
        "already_crashed_before_prediction",
    ]

    ambiguous = classify_running_high_risk_states(
        np.asarray([100.0, 150.0, 151.0]),
        np.asarray([95.0, 100.0, 110.0]),
        np.asarray([98.0, 120.0, 120.0]),
        0.30,
    )
    assert ambiguous == ["at_risk", "prior_minute_order_ambiguous", "prior_minute_order_ambiguous"]
