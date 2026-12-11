import numpy as np
import pytest

from surge_crash_detection.labeling.realtime import (
    classify_running_high_risk_states,
    label_running_high_forward,
)
from surge_crash_detection.labeling.sensitivity import label_running_high_forward_vectorized


@pytest.mark.parametrize("horizon,threshold", [(3, .15), (5, .20), (10, .30), (15, .40), (30, .25)])
def test_vectorized_labels_match_reference_with_gaps_and_truncation(horizon, threshold):
    rng = np.random.default_rng(20261018 + horizon)
    # Deliberate missing minutes exercise wall-clock horizon and censoring.
    minute_offsets = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 18, 19, 20, 22, 23, 25, 28, 30, 32, 35])
    ts = 1_800_000_000_000 + minute_offsets * 60_000
    close = int(ts[-1] + 60_000)
    steps = rng.normal(.002, .035, len(ts))
    closes = 10 * np.exp(np.cumsum(steps))
    highs = closes * (1 + rng.uniform(0, .05, len(ts)))
    lows = closes * (1 - rng.uniform(0, .08, len(ts)))
    # Add a definite future selloff, including a same-bar high/low ambiguity case.
    lows[12:] *= .62
    highs[11] = max(highs[10] * 1.2, highs[11])
    sample_indices = np.arange(len(ts))
    vector = label_running_high_forward_vectorized(
        sample_indices=sample_indices, timestamps_ms=ts, highs=highs, lows=lows,
        closes=closes, close_timestamp_ms=close, horizon_minutes=horizon,
        drawdown_threshold=threshold,
    )
    states = classify_running_high_risk_states(highs, lows, closes, threshold)
    running_high = np.maximum.accumulate(highs)
    for i in sample_indices:
        reference = label_running_high_forward(
            sample_index=int(i), timestamps_ms=ts, lows=lows,
            running_high=float(running_high[i]), current_close=float(closes[i]),
            close_timestamp_ms=close, horizon_minutes=horizon,
            drawdown_threshold=threshold, risk_state=states[i],
        )
        assert vector["value"][i] == reference.value
        assert vector["status"][i] == reference.status
        assert vector["observed_minutes"][i] == reference.observed_minutes
        assert vector["expected_minutes"][i] == reference.expected_minutes
        assert vector["first_hit_index"][i] == (-1 if reference.first_hit_index is None else reference.first_hit_index)
        assert vector["first_hit_minutes"][i] == (0 if reference.first_hit_minutes_after_prediction is None else reference.first_hit_minutes_after_prediction)
