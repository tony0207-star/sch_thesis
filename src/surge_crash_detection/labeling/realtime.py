"""Point-in-time running-high forward labels for minute bars."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RunningHighLabel:
    value: str
    status: str
    observed_minutes: int
    expected_minutes: int
    first_hit_index: int | None
    first_hit_minutes_after_prediction: int | None


def classify_running_high_risk_states(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    drawdown_threshold: float,
) -> list[str]:
    """Classify whether each completed bar is at risk of a first threshold hit.

    A confirmed hit is sticky for the remainder of the ticker-date. If a new
    high and a threshold-crossing low occur in the same bar, ordering is
    unknowable from OHLC; that bar and subsequent risk states are censored.
    """
    running_high = np.maximum.accumulate(highs)
    states: list[str] = []
    prior_state = "at_risk"
    for index, (high, low, close) in enumerate(zip(highs, lows, closes, strict=True)):
        if prior_state != "at_risk":
            states.append(prior_state)
            continue
        current_limit = (1.0 - drawdown_threshold) * running_high[index]
        if close <= current_limit:
            prior_state = "already_crashed_before_prediction"
        elif index == 0:
            if low <= current_limit:
                prior_state = "prior_minute_order_ambiguous"
        else:
            previous_high = running_high[index - 1]
            previous_limit = (1.0 - drawdown_threshold) * previous_high
            if low <= previous_limit:
                prior_state = "already_crashed_before_prediction"
            elif high > previous_high and low <= current_limit:
                prior_state = "prior_minute_order_ambiguous"
        states.append(prior_state)
    return states


def label_running_high_forward(
    *,
    sample_index: int,
    timestamps_ms: np.ndarray,
    lows: np.ndarray,
    running_high: float,
    current_close: float,
    close_timestamp_ms: int,
    horizon_minutes: int,
    drawdown_threshold: float,
    risk_state: str = "at_risk",
) -> RunningHighLabel:
    """Label later minute lows against a running high known at the sample close.

    The sample bar itself is excluded. Missing bars and session truncation censor
    negative labels; observed threshold hits remain positive even if censored.
    """
    if risk_state != "at_risk":
        return RunningHighLabel("", risk_state, 0, 0, None, None)
    if current_close <= (1.0 - drawdown_threshold) * running_high:
        return RunningHighLabel("", "already_crashed_before_prediction", 0, 0, None, None)

    sample_ts = int(timestamps_ms[sample_index])
    window_end = min(sample_ts + horizon_minutes * 60_000, close_timestamp_ms - 60_000)
    left = sample_index + 1
    right = int(np.searchsorted(timestamps_ms, window_end, side="right"))
    future_indices = np.arange(left, right, dtype=np.int64)
    observed = len(future_indices)
    available_before_close = max(
        0,
        min(horizon_minutes, int((close_timestamp_ms - sample_ts - 1) // 60_000)),
    )
    expected_timestamps = (
        sample_ts + np.arange(1, available_before_close + 1, dtype=np.int64) * 60_000
    )
    complete_minutes = bool(
        len(future_indices) == available_before_close
        and np.array_equal(timestamps_ms[future_indices], expected_timestamps)
    )
    truncated = sample_ts + horizon_minutes * 60_000 >= close_timestamp_ms

    if observed:
        hits = future_indices[lows[future_indices] <= (1.0 - drawdown_threshold) * running_high]
        if len(hits):
            hit_index = int(hits[0])
            hit_minutes = int((timestamps_ms[hit_index] - sample_ts) // 60_000)
            status = "positive_observed"
            if truncated:
                status += "_truncated"
            if not complete_minutes:
                status += "_with_gap"
            return RunningHighLabel(
                "1", status, observed, available_before_close, hit_index, hit_minutes
            )

    if truncated:
        status = "insufficient_session_truncated"
    elif not complete_minutes:
        status = "insufficient_minute_gap"
    else:
        return RunningHighLabel(
            "0", "negative_complete_window", observed, available_before_close, None, None
        )
    return RunningHighLabel("", status, observed, available_before_close, None, None)
