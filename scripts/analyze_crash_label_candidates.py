"""Explore post-peak drawdowns for screened events using cached REST minute bars only."""

import csv
import gzip
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data/interim/massive/flat_screening_20241007_20261002/surge_events.csv"
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "outputs/experiments/crash_label_exploration_20261005"
WINDOWS = (1, 3, 5, 10, 15, 30, 60, 120)
THRESHOLDS = (5, 10, 15, 20, 30, 50)
BUCKETS = ("50-100%", "100-200%", "200%+")
GROUPS = ("all", "surge_bucket", "peak_session")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_events():
    with EVENTS.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def analyze_event(event):
    ticker, day = event["ticker"], event["date"]
    path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing cached minute response for {ticker} {day}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    bars = payload.get("results", [])
    if payload.get("status") not in {"OK", "DELAYED"} or payload.get("adjusted") is not True:
        raise ValueError(f"Cached REST response invalid for {ticker} {day}")
    if not bars or len({int(row["t"]) for row in bars}) != len(bars):
        raise ValueError(f"Cached REST bars empty or duplicate for {ticker} {day}")
    et = pd.to_datetime([int(row["t"]) for row in bars], unit="ms", utc=True).tz_convert(
        "America/New_York")
    if not all(x.strftime("%Y-%m-%d") == day for x in et):
        raise ValueError(f"Cached REST timestamp does not map to event ET date: {ticker} {day}")
    mins = np.asarray([x.hour * 60 + x.minute for x in et], dtype=np.int16)
    timestamps = np.asarray([int(row["t"]) for row in bars], dtype=np.int64)
    highs = np.asarray([float(row["h"]) for row in bars], dtype=np.float64)
    lows = np.asarray([float(row["l"]) for row in bars], dtype=np.float64)
    observed = (mins >= 240) & (mins < 960)
    indices = np.flatnonzero(observed)
    if not len(indices):
        raise ValueError(f"No 04:00-16:00 bars for positive event: {ticker} {day}")
    maximum = highs[indices].max()
    peak_index = int(indices[np.flatnonzero(highs[indices] == maximum)[0]])
    peak_ts, peak = int(timestamps[peak_index]), float(highs[peak_index])
    expected_peak = float(event["rest_high_adjusted"])
    peak_difference = abs(peak - expected_peak)
    if peak_difference > max(1e-8, abs(expected_peak) * 1e-8):
        raise ValueError(f"Cached peak does not match REST-screening result: {ticker} {day}")
    close_ts = int(pd.Timestamp(f"{day} 16:00", tz="America/New_York").value // 1_000_000)
    after = (timestamps > peak_ts) & (timestamps < close_ts)
    peak_et = et[peak_index]
    session = "premarket" if peak_et.hour * 60 + peak_et.minute < 570 else "regular"
    result = {
        "ticker": ticker, "date": day, "surge_bucket": event["surge_bucket"],
        "surge_return": event["surge_return"], "peak_session": session,
        "peak_timestamp_et": peak_et.isoformat(), "peak_price_adjusted": peak,
        "peak_price_difference_vs_screening": peak_difference,
        "post_peak_minute_bars_through_close": int(after.sum()),
    }
    for window in WINDOWS:
        endpoint = peak_ts + window * 60_000
        # Require the entire timestamp window to fit before the session close.
        complete_window = endpoint < close_ts
        selected = after & (timestamps <= endpoint)
        valid = bool(complete_window and selected.any())
        if valid:
            min_low = float(lows[selected].min())
            drawdown = max(0.0, (peak - min_low) / peak)
            result[f"min_low_{window}m"] = min_low
            result[f"max_drawdown_{window}m"] = drawdown
            result[f"window_{window}m_status"] = "observed"
        else:
            result[f"min_low_{window}m"] = ""
            result[f"max_drawdown_{window}m"] = ""
            result[f"window_{window}m_status"] = (
                "right_censored_at_close" if not complete_window else "no_post_peak_bar_in_window")
    selected = after
    if selected.any():
        min_low = float(lows[selected].min())
        result["min_low_to_close"] = min_low
        result["max_drawdown_to_close"] = max(0.0, (peak - min_low) / peak)
        result["to_close_status"] = "observed"
    else:
        result["min_low_to_close"] = ""
        result["max_drawdown_to_close"] = ""
        result["to_close_status"] = "no_post_peak_bar"
    return result, len(bars), path.stat().st_size


def subgroup_records(events):
    definitions = [("all", "all", None)]
    definitions += [("surge_bucket", b, b) for b in BUCKETS]
    definitions += [("peak_session", s, s) for s in ("premarket", "regular")]
    output, summary_stats = [], []
    for dimension, label, value in definitions:
        subset = [e for e in events if value is None or e[dimension] == value]
        for window, key in [(f"{w}m", f"max_drawdown_{w}m") for w in WINDOWS] + [
            ("to_close", "max_drawdown_to_close")
        ]:
            values = np.asarray([float(e[key]) for e in subset if e[key] != ""], dtype=np.float64)
            n = len(values)
            summary_stats.append({
                "group_dimension": dimension, "group": label, "window": window,
                "event_count": len(subset), "observed_count": n,
                "right_censored_or_missing": len(subset) - n,
                "mean_drawdown_pct": float(values.mean() * 100) if n else "",
                "median_drawdown_pct": float(np.median(values) * 100) if n else "",
                "p75_drawdown_pct": float(np.quantile(values, .75) * 100) if n else "",
                "p90_drawdown_pct": float(np.quantile(values, .90) * 100) if n else "",
                "p95_drawdown_pct": float(np.quantile(values, .95) * 100) if n else "",
                "maximum_drawdown_pct": float(values.max() * 100) if n else "",
            })
            for threshold in THRESHOLDS:
                count = int((values >= threshold / 100).sum())
                output.append({
                    "group_dimension": dimension, "group": label, "window": window,
                    "threshold_pct": threshold, "event_count": len(subset),
                    "observed_count": n, "right_censored_or_missing": len(subset) - n,
                    "meeting_count": count,
                    "meeting_pct_of_observed": count / n * 100 if n else "",
                    "meeting_pct_of_all_group_events": count / len(subset) * 100 if subset else "",
                })
    return output, summary_stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = load_events()
    if not source or len({(e["ticker"], e["date"]) for e in source}) != len(source):
        raise ValueError("Unexpected or duplicate screening event rows")
    results, missing, bar_count, compressed_bytes = [], [], 0, 0
    for i, event in enumerate(source, start=1):
        try:
            row, bars, size = analyze_event(event)
            results.append(row)
            bar_count += bars
            compressed_bytes += size
        except FileNotFoundError:
            missing.append({"ticker": event["ticker"], "date": event["date"],
                            "reason": "missing_cached_rest_minute_response"})
        if i % 1000 == 0:
            print(f"Analyzed {i}/{len(source)} events", flush=True)
    if missing:
        write_csv(OUT / "missing_minute_cache.csv", missing, ["ticker", "date", "reason"])
    if len(results) != len(source):
        raise RuntimeError(f"Incomplete event sample: analyzed={len(results)}, missing={len(missing)}")
    by_threshold, stats = subgroup_records(results)
    event_fields = list(results[0])
    write_csv(OUT / "event_drawdowns.csv", results, event_fields)
    write_csv(OUT / "threshold_rates.csv", by_threshold, list(by_threshold[0]))
    write_csv(OUT / "drawdown_summary_statistics.csv", stats, list(stats[0]))
    all_stats = [r for r in stats if r["group_dimension"] == "all"]
    counts = Counter(e["peak_session"] for e in results)
    short = [r for r in all_stats if r["window"] in {"1m", "3m", "5m", "10m"}]
    near_peak = [r for r in short if r["observed_count"] < 100]
    report = {
        "source_event_count": len(source), "analyzed_event_count": len(results),
        "unique_ticker_count": len({e["ticker"] for e in results}),
        "cached_rest_files_missing": len(missing), "cached_rest_minute_rows_read": bar_count,
        "compressed_cache_bytes_read": compressed_bytes,
        "peak_session_counts": dict(counts), "mean_median_by_window": all_stats,
        "short_window_stats": short,
        "threshold_rate_dimensions": ["all", "surge_bucket", "peak_session"],
        "right_censoring": {r["window"]: r["right_censored_or_missing"] for r in all_stats},
        "histogram_file": "max_drawdown_histograms.png",
        "ultra_short_low_sample_windows": [r["window"] for r in near_peak],
        "method": {
            "peak": "earliest REST adjusted high maximum in 04:00 <= ET minute < 16:00",
            "peak_session": "premarket if peak bar starts before 09:30 ET, else regular",
            "future_price": "minimum adjusted minute low strictly after the peak bar timestamp",
            "N_minute_window": "minute timestamps > peak timestamp and <= peak timestamp + N minutes; require endpoint before 16:00 ET",
            "to_close": "minimum low after peak timestamp and before 16:00 ET",
            "censored": "a fixed N-minute horizon reaching/passing 16:00 ET is right-censored, not truncated into an N-minute measure",
            "limitation": "the high/low order inside a one-minute bar is unavailable; the peak bar itself is excluded",
        },
    }
    # Nine independently scaled histograms preserve the distribution per horizon.
    figure, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    keys = [(f"{w}m", f"max_drawdown_{w}m") for w in WINDOWS] + [
        ("to close", "max_drawdown_to_close")
    ]
    for axis, (label, key) in zip(axes.flat, keys):
        values = [float(e[key]) * 100 for e in results if e[key] != ""]
        axis.hist(values, bins=np.arange(0, 101, 2), color="#4472C4", edgecolor="white")
        axis.set(title=f"{label} (n={len(values)})", xlabel="Maximum drawdown (%)", ylabel="Events")
        axis.set_xlim(0, 100)
    figure.suptitle("Post-peak drawdown distribution — exploratory, no crash label")
    figure.savefig(OUT / "max_drawdown_histograms.png", dpi=160)
    plt.close(figure)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"events": len(results), "unique_tickers": report["unique_ticker_count"],
                      "peak_sessions": dict(counts), "missing_cache": len(missing),
                      "short_windows": short}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
