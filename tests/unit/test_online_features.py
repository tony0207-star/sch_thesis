from __future__ import annotations

import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.build_online_features import make_feature_frame


ET = "America/New_York"


def _bar(local_time: str, *, close: float, high: float, volume: float = 100.0) -> dict:
    ts = int(pd.Timestamp(local_time, tz=ET).tz_convert("UTC").timestamp() * 1000)
    return {"t": ts, "o": close * 0.99, "h": high, "l": close * 0.98,
            "c": close, "v": volume, "vw": close * 0.995, "n": 10}


def test_features_at_a_time_do_not_change_when_future_bars_change():
    bars = [_bar(f"2025-01-02 09:{minute:02d}", close=10 + minute / 10, high=10.2 + minute / 10)
            for minute in range(30, 38)]
    original, original_grid = make_feature_frame(bars)
    changed = [dict(bar) for bar in bars]
    changed[-1].update({"o": 80.0, "h": 120.0, "l": 1.0, "c": 100.0, "v": 999_999.0, "vw": 90.0})
    revised, revised_grid = make_feature_frame(changed)
    assert original_grid.equals(revised_grid)
    pd.testing.assert_frame_equal(original.iloc[:7], revised.iloc[:7])


def test_minute_gap_is_not_filled_for_short_window_features():
    bars = [
        _bar("2025-01-02 09:30", close=10.0, high=10.2),
        _bar("2025-01-02 09:32", close=10.4, high=10.5),
    ]
    features, grid = make_feature_frame(bars)
    assert str(grid[1].time()) == "09:31:00"
    assert pd.isna(features.loc[grid[2], "volume_change_1m"])
    assert features.loc[grid[0], "high_update_age_minutes"] == 0
