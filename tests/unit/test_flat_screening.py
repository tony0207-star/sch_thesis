from decimal import Decimal

import pandas as pd

from surge_crash_detection.event_detection.flat_screening import (
    SplitIndex,
    bucket,
    close_on_day_basis,
    day_highs,
    near_boundary,
)


def test_reverse_forward_and_future_split():
    index = SplitIndex(
        [
            {
                "id": "reverse",
                "ticker": "X",
                "execution_date": "2025-03-10",
                "split_from": 10,
                "split_to": 1,
            },
            {
                "id": "future",
                "ticker": "X",
                "execution_date": "2025-04-01",
                "split_from": 1,
                "split_to": 5,
            },
        ]
    )
    factor = index.factor("X", "2025-03-07", "2025-03-10")
    assert close_on_day_basis("0.5", factor) == 5
    assert Decimal("5.1") / close_on_day_basis("0.5", factor) - 1 == Decimal("0.02")
    assert index.factor("X", "2025-03-10", "2025-03-11") == 1
    assert index.factor("X", "2025-03-31", "2025-04-01") == Decimal("0.2")


def test_thresholds_are_not_rounded():
    assert bucket("0.499999999") == ""
    assert bucket("0.5") == "50-100%"
    assert bucket("1") == "100-200%"
    assert bucket("2") == "200%+"
    assert near_boundary("1.499", "1", "1", Decimal(1))
    assert near_boundary("1.501", "1", "1", Decimal(1))
    assert not near_boundary("1.3", "1", "1", Decimal(1))


def test_chunk_highs_exclude_aftermarket_preserve_na_and_dst(tmp_path):
    for day in ("2025-03-07", "2025-03-10"):
        times = [
            pd.Timestamp(day + " " + t, tz="America/New_York").value
            for t in ("03:59", "04:00", "09:30", "15:59", "16:00")
        ]
        path = tmp_path / (day + ".csv.gz")
        pd.DataFrame(
            {"ticker": ["NA"] * 5, "window_start": times, "high": [500, 3, 4, 5, 100]}
        ).to_csv(path, index=False, compression="gzip")
        highs, quality = day_highs(path, day, {"NA"}, chunk_size=2)
        assert highs == {"NA": 5}
        assert quality["market_rows"] == 5


def test_split_applies_across_weekend_only_once():
    row = {
        "id": "weekend",
        "ticker": "X",
        "execution_date": "2025-03-08",
        "split_from": 1,
        "split_to": 2,
    }
    index = SplitIndex([row, row])
    assert index.factor("X", "2025-03-07", "2025-03-10") == Decimal("0.5")
