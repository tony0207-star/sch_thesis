"""Vectorized implementation for Running High label sensitivity grids."""

from __future__ import annotations

import numpy as np

from surge_crash_detection.labeling.realtime import classify_running_high_risk_states


def label_running_high_forward_vectorized(
    *,
    sample_indices: np.ndarray,
    timestamps_ms: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    close_timestamp_ms: int,
    horizon_minutes: int,
    drawdown_threshold: float,
) -> dict[str, np.ndarray]:
    """Label many completed-bar prediction times for one ticker-day.

    The running high is frozen at each sample bar. Future low bars exclude the
    sample bar; only actual ET-minute timestamps in the horizon are considered.
    The returned labels/statuses match ``label_running_high_forward``.
    """
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    timestamps_ms = np.asarray(timestamps_ms, dtype=np.int64)
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    closes = np.asarray(closes, dtype=np.float64)
    if not len(timestamps_ms) or np.any(sample_indices < 0) or np.any(sample_indices >= len(timestamps_ms)):
        raise ValueError("Sample indices must refer to available bars")
    if np.any(np.diff(timestamps_ms) <= 0):
        raise ValueError("Minute timestamps must be sorted and unique")

    risk_states = np.asarray(
        classify_running_high_risk_states(highs, lows, closes, drawdown_threshold), dtype=object
    )[sample_indices]
    running_high = np.maximum.accumulate(highs)[sample_indices]
    sample_ts = timestamps_ms[sample_indices]
    expected = np.maximum(
        0,
        np.minimum(horizon_minutes, (close_timestamp_ms - sample_ts - 1) // 60_000),
    ).astype(np.int64)
    truncated = sample_ts + horizon_minutes * 60_000 >= close_timestamp_ms

    offsets = np.arange(1, horizon_minutes + 1, dtype=np.int64)
    future_indices = sample_indices[:, None] + offsets[None, :]
    index_valid = future_indices < len(timestamps_ms)
    safe_indices = np.minimum(future_indices, len(timestamps_ms) - 1)
    future_ts = timestamps_ms[safe_indices]
    window_end = np.minimum(sample_ts + horizon_minutes * 60_000, close_timestamp_ms - 60_000)
    valid = index_valid & (future_ts <= window_end[:, None])
    observed = valid.sum(axis=1).astype(np.int64)
    complete = observed == expected

    future_lows = lows[safe_indices]
    threshold_prices = (1.0 - drawdown_threshold) * running_high
    hit_matrix = valid & (future_lows <= threshold_prices[:, None])
    has_hit = hit_matrix.any(axis=1)
    hit_offset_bars = hit_matrix.argmax(axis=1) + 1
    hit_indices = sample_indices + hit_offset_bars
    hit_minutes = np.zeros(len(sample_indices), dtype=np.int64)
    hit_minutes[has_hit] = ((timestamps_ms[hit_indices[has_hit]] - sample_ts[has_hit]) // 60_000).astype(np.int64)

    labels = np.full(len(sample_indices), "", dtype=object)
    statuses = risk_states.copy()
    at_risk = risk_states == "at_risk"
    # Match the reference implementation: risk-set-excluded/ambiguous samples
    # report zero observed and expected future minutes.
    observed = np.where(at_risk, observed, 0).astype(np.int64)
    expected = np.where(at_risk, expected, 0).astype(np.int64)
    positive = at_risk & has_hit
    negative = at_risk & ~has_hit & ~truncated & complete
    unresolved = at_risk & ~has_hit & ~(~truncated & complete)
    labels[positive] = "1"
    labels[negative] = "0"
    statuses[positive] = "positive_observed"
    statuses[positive & truncated] = "positive_observed_truncated"
    statuses[positive & ~complete] = np.where(
        truncated[positive & ~complete],
        "positive_observed_truncated_with_gap",
        "positive_observed_with_gap",
    )
    statuses[negative] = "negative_complete_window"
    statuses[unresolved & truncated] = "insufficient_session_truncated"
    statuses[unresolved & ~truncated] = "insufficient_minute_gap"
    first_hit = np.where(positive, hit_indices, -1).astype(np.int64)
    hit_minutes[~positive] = 0
    return {
        "value": labels,
        "status": statuses,
        "observed_minutes": observed,
        "expected_minutes": expected,
        "running_high": running_high,
        "first_hit_index": first_hit,
        "first_hit_minutes": hit_minutes,
        "risk_state": risk_states,
    }
