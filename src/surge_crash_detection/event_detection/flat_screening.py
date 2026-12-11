"""Split-safe minute screening using the current day's share basis."""

from decimal import Decimal

import numpy as np
import pandas as pd


def bucket(value):
    value = Decimal(str(value))
    if value < Decimal("0.5"):
        return ""
    if value < 1:
        return "50-100%"
    if value < 2:
        return "100-200%"
    return "200%+"


class SplitIndex:
    def __init__(self, rows):
        self.rows = {}
        ids = set()
        for row in rows:
            if row["id"] in ids:
                continue
            ids.add(row["id"])
            if Decimal(str(row["split_to"])) <= 0 or Decimal(str(row["split_from"])) <= 0:
                raise ValueError("Invalid split ratio")
            self.rows.setdefault(row["ticker"], []).append(row)
        for records in self.rows.values():
            records.sort(key=lambda r: r["execution_date"])

    def between(self, ticker, previous, day):
        return [r for r in self.rows.get(ticker, []) if previous < r["execution_date"] <= day]

    def factor(self, ticker, previous, day):
        factor = Decimal(1)
        for row in self.between(ticker, previous, day):
            factor *= Decimal(str(row["split_from"])) / Decimal(str(row["split_to"]))
        return factor


def day_highs(path, day, tickers, chunk_size=250_000):
    """Bounded-memory read; no decompressed CSV is written or minute rows retained."""
    start = pd.Timestamp(day + " 04:00", tz="America/New_York").value
    end = pd.Timestamp(day + " 16:00", tz="America/New_York").value
    date_start = pd.Timestamp(day, tz="America/New_York").value
    date_end = (pd.Timestamp(day, tz="America/New_York") + pd.DateOffset(days=1)).value
    parts = []
    total = 0
    invalid = 0
    off_date = 0
    for frame in pd.read_csv(
        path,
        usecols=["ticker", "window_start", "high"],
        dtype={"ticker": "string", "window_start": "int64"},
        keep_default_na=False,
        na_values=[""],
        chunksize=chunk_size,
    ):
        total += len(frame)
        invalid += int((~np.isfinite(frame.high) | (frame.high <= 0) | frame.ticker.isna()).sum())
        off_date += int(
            ((frame.window_start < date_start) | (frame.window_start >= date_end)).sum()
        )
        valid = frame[
            (frame.window_start >= start) & (frame.window_start < end) & frame.ticker.isin(tickers)
        ]
        if not valid.empty:
            parts.append(valid.groupby("ticker").high.max())
    if invalid or off_date:
        raise ValueError(f"Invalid Flat File rows: {invalid}; off-date: {off_date}")
    highs = pd.concat(parts).groupby(level=0).max().to_dict() if parts else {}
    return highs, {
        "market_rows": total,
        "eligible_tickers_with_high": len(highs),
        "invalid_rows": invalid,
        "off_date_rows": off_date,
    }


def close_on_day_basis(raw_close, factor):
    return Decimal(str(raw_close)) * factor


def near_boundary(high, close, raw_previous, factor):
    """Conservative triage, not a claimed universal vendor precision guarantee.

    Check 50%, 100%, 200% thresholds. Include a 0.5pp band and price precision
    envelope on both sides; never round a return to decide the 50% threshold.
    """
    high, close = Decimal(str(high)), Decimal(str(close))
    if close <= 0:
        return True
    allowance = max(Decimal("0.0001"), abs(high) * Decimal("0.000001"))
    close_error = Decimal("0.0001") * factor
    return any(
        abs(high - close * threshold)
        <= max(close * Decimal("0.005"), allowance + threshold * close_error)
        for threshold in (Decimal("1.5"), Decimal("2"), Decimal("3"))
    )
