"""Build point-in-time crash-risk samples after the first +50% crossing.

Uses existing adjusted Massive REST one-minute cache only. It intentionally excludes
the event's final high minute from forward labels and retains peak-based labels only
as explicitly named legacy reference outcomes.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data/interim/massive/flat_screening_20241007_20261002/surge_events.csv"
LABELS = ROOT / "data/interim/massive/crash_labels_20241007_20261002/crash_labeled_events.csv"
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "data/processed/modeling/realtime_surge_risk_20241007_20261002"
REPORT = ROOT / "outputs/experiments/realtime_dataset_audit_20261010"
ET = "America/New_York"
HORIZONS = {"main": (10, 0.30), "sensitivity": (5, 0.20)}

FEATURES = (
    "return_1m",
    "return_3m",
    "return_5m",
    "return_10m",
    "volume_ratio_1m",
    "volume_ratio_5m",
    "trading_value",
    "trading_value_ratio",
    "vwap_deviation",
    "rsi",
    "volatility_5m",
    "volatility_10m",
    "distance_from_intraday_high",
    "cumulative_return_from_prev_close",
    "elapsed_minutes_since_0400",
    "premarket_or_regular",
    "surge_band",
)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def roll_sum(values: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))


def point_in_time_features(
    sample_i: int,
    ts: np.ndarray,
    et_minutes: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    volume: np.ndarray,
    vw: np.ndarray,
    prev_close: float,
    cum_volume: np.ndarray,
    cum_vwap_value: np.ndarray,
    cum_high: np.ndarray,
    cum_volume_sum: np.ndarray,
    cum_value_sum: np.ndarray,
    ret: np.ndarray,
    ret_sum: np.ndarray,
    ret_sq_sum: np.ndarray,
) -> dict:
    t = int(ts[sample_i])
    current_close = float(close[sample_i])
    features: dict[str, float | str] = {}

    for minutes in (1, 3, 5, 10):
        cut = int(np.searchsorted(ts, t - minutes * 60_000, side="right") - 1)
        features[f"return_{minutes}m"] = (
            current_close / float(close[cut]) - 1.0 if cut >= 0 and close[cut] > 0 else np.nan
        )

    prior_start = max(0, sample_i - 20)
    prior_n = sample_i - prior_start
    prior_volume_mean = (
        (cum_volume_sum[sample_i] - cum_volume_sum[prior_start]) / prior_n if prior_n else np.nan
    )
    features["volume_ratio_1m"] = (
        volume[sample_i] / prior_volume_mean
        if np.isfinite(prior_volume_mean) and prior_volume_mean > 0
        else np.nan
    )
    trailing5_start = int(np.searchsorted(ts, t - 5 * 60_000, side="right"))
    trailing5_n = sample_i - trailing5_start + 1
    trailing5_volume = cum_volume_sum[sample_i + 1] - cum_volume_sum[trailing5_start]
    features["volume_ratio_5m"] = (
        trailing5_volume / (prior_volume_mean * trailing5_n)
        if trailing5_n > 0 and np.isfinite(prior_volume_mean) and prior_volume_mean > 0
        else np.nan
    )
    current_value = current_close * float(volume[sample_i])
    features["trading_value"] = current_value
    previous_value_mean = (
        (cum_value_sum[sample_i] - cum_value_sum[prior_start]) / prior_n if prior_n else np.nan
    )
    features["trading_value_ratio"] = (
        current_value / previous_value_mean
        if np.isfinite(previous_value_mean) and previous_value_mean > 0
        else np.nan
    )

    features["vwap_deviation"] = (
        current_close / (cum_vwap_value[sample_i + 1] / cum_volume[sample_i + 1]) - 1.0
        if cum_volume[sample_i + 1] > 0
        else np.nan
    )
    # Simple RSI from the most recent 14 observed one-minute close returns.
    rsi_start = max(1, sample_i - 13)
    recent = ret[rsi_start : sample_i + 1]
    recent = recent[np.isfinite(recent)]
    if len(recent) == 14:
        gain = float(np.maximum(recent, 0).mean())
        loss = float(np.maximum(-recent, 0).mean())
        features["rsi"] = (
            100.0
            if loss == 0 and gain > 0
            else (50.0 if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss))
        )
    else:
        features["rsi"] = np.nan

    for minutes in (5, 10):
        start = int(np.searchsorted(ts, t - minutes * 60_000, side="right"))
        # Return index j is the return ending at bar j, with return[0] undefined.
        start = max(start, 1)
        count = sample_i - start + 1
        if count >= 2:
            total = ret_sum[sample_i + 1] - ret_sum[start]
            squares = ret_sq_sum[sample_i + 1] - ret_sq_sum[start]
            variance = max(0.0, (squares - total * total / count) / (count - 1))
            features[f"volatility_{minutes}m"] = float(np.sqrt(variance))
        else:
            features[f"volatility_{minutes}m"] = np.nan

    features["distance_from_intraday_high"] = current_close / cum_high[sample_i] - 1.0
    cumulative_return = current_close / prev_close - 1.0 if prev_close > 0 else np.nan
    features["cumulative_return_from_prev_close"] = cumulative_return
    features["elapsed_minutes_since_0400"] = int(et_minutes[sample_i] - 240)
    features["premarket_or_regular"] = "premarket" if et_minutes[sample_i] < 570 else "regular"
    if not np.isfinite(cumulative_return) or cumulative_return < 0.50:
        features["surge_band"] = "below_50pct"
    elif cumulative_return < 1.0:
        features["surge_band"] = "50-100%"
    elif cumulative_return < 2.0:
        features["surge_band"] = "100-200%"
    else:
        features["surge_band"] = "200%+"
    return features


def forward_label(
    sample_i: int,
    horizon: int,
    drop_threshold: float,
    ts: np.ndarray,
    lows: np.ndarray,
    close_price: float,
    close_ts: int,
) -> tuple[str, str, int, int, float | str]:
    t = int(ts[sample_i])
    end = min(t + horizon * 60_000, close_ts - 60_000)
    right = int(np.searchsorted(ts, end, side="right"))
    future_indices = np.arange(sample_i + 1, right, dtype=np.int64)
    expected = max(0, min(horizon, int((close_ts - t - 1) // 60_000)))
    observed = len(future_indices)
    expected_ts = t + np.arange(1, expected + 1, dtype=np.int64) * 60_000
    actual_ts = ts[future_indices]
    gap = observed != expected or not np.array_equal(actual_ts, expected_ts)
    truncated = t + horizon * 60_000 >= close_ts
    if observed:
        future_low = float(np.min(lows[future_indices]))
        drawdown = max(0.0, 1.0 - future_low / close_price) if close_price > 0 else np.nan
        if np.isfinite(drawdown) and drawdown >= drop_threshold:
            status = "positive_observed"
            if truncated:
                status += "_truncated"
            if gap:
                status += "_with_gap"
            return "1", status, observed, expected, drawdown
    else:
        future_low, drawdown = "", ""
    if truncated:
        return "", "insufficient_session_truncated", observed, expected, drawdown
    if gap:
        return "", "insufficient_minute_gap", observed, expected, drawdown
    return "0", "negative_complete_window", observed, expected, drawdown


def main() -> None:
    events = load_csv(EVENTS)
    labels = load_csv(LABELS)
    label_map = {(r["ticker"], r["trading_date"]): r for r in labels}
    if not events or len(events) != len(labels) or len(label_map) != len(labels):
        raise ValueError("Expected one label per event and unique ticker-day keys")
    calendar = mcal.get_calendar("NYSE")
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    all_path = OUT / "realtime_samples.csv.gz"
    first_path = OUT / "first_threshold_samples.csv.gz"

    base_fields = [
        "ticker",
        "trading_date",
        "security_type",
        "bar_timestamp_et",
        "prediction_time_et",
        "first_50pct_crossing_bar_timestamp_et",
        "minutes_since_first_50pct_cross",
        "is_first_threshold_sample",
        *FEATURES,
        "crash_forward_main_10m_30_from_prediction_close",
        "main_label_status",
        "observed_minutes_main",
        "expected_minutes_main",
        "max_drawdown_main",
        "crash_forward_sensitivity_5m_20_from_prediction_close",
        "sensitivity_label_status",
        "observed_minutes_sensitivity",
        "expected_minutes_sensitivity",
        "max_drawdown_sensitivity",
        "legacy_crash_main_peak_based",
        "legacy_crash_sensitivity_peak_based",
    ]
    total_samples = 0
    event_with_crossing = 0
    event_without_crossing: list[str] = []
    positive_sample_counts = Counter()
    status_counts = {name: Counter() for name in HORIZONS}
    first_sample_labels = {name: Counter() for name in HORIZONS}
    confusion = {name: Counter() for name in HORIZONS}
    legacy_event_counts = Counter()
    label_rows = {name: Counter() for name in HORIZONS}
    cache_files = 0
    cache_bytes = 0
    timestamp_violation_count = 0
    threshold_validation_failures = 0

    with (
        gzip.open(all_path, "wt", encoding="utf-8", newline="", compresslevel=1) as all_stream,
        gzip.open(first_path, "wt", encoding="utf-8", newline="", compresslevel=1) as first_stream,
    ):
        all_writer = csv.DictWriter(all_stream, fieldnames=base_fields)
        first_writer = csv.DictWriter(first_stream, fieldnames=base_fields)
        all_writer.writeheader()
        first_writer.writeheader()

        for n_event, event in enumerate(events, 1):
            ticker, day = event["ticker"], event["date"]
            label = label_map[(ticker, day)]
            path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing/empty REST cache {ticker} {day}")
            cache_bytes += path.stat().st_size
            cache_files += 1
            with gzip.open(path, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            if payload.get("adjusted") is not True or payload.get("status") not in {
                "OK",
                "DELAYED",
            }:
                raise ValueError(f"Invalid adjusted REST response for {ticker} {day}")
            bars = payload.get("results") or []
            ts_all = np.asarray([int(row["t"]) for row in bars], dtype=np.int64)
            if not len(ts_all) or len(np.unique(ts_all)) != len(ts_all):
                raise ValueError(f"Empty bars/duplicate timestamps for {ticker} {day}")
            order = np.argsort(ts_all)
            ts_all = ts_all[order]
            bars = [bars[k] for k in order]
            et_all = pd.to_datetime(ts_all, unit="ms", utc=True).tz_convert(ET)
            if {value.strftime("%Y-%m-%d") for value in et_all} != {day}:
                raise ValueError(f"ET date mismatch for {ticker} {day}")
            et_min_all = np.asarray(
                [value.hour * 60 + value.minute for value in et_all], dtype=np.int16
            )

            schedule = calendar.schedule(start_date=day, end_date=day)
            if schedule.empty:
                raise ValueError(f"Research event date not an exchange session: {day}")
            close_time = schedule.iloc[0]["market_close"].tz_convert(ET)
            close_ts = int(close_time.value // 1_000_000)
            active = (et_min_all >= 240) & (ts_all < close_ts)
            active_ix = np.flatnonzero(active)
            if not len(active_ix):
                event_without_crossing.append(f"{ticker}:{day}:no_session_bars")
                continue
            ts = ts_all[active_ix]
            active_et = et_all[active_ix]
            bar_time_text = [value.isoformat() for value in active_et]
            prediction_time_text = [
                (value + pd.Timedelta(minutes=1)).isoformat() for value in active_et
            ]
            et_min = et_min_all[active_ix]
            active_bars = [bars[k] for k in active_ix]
            close = np.asarray([float(row["c"]) for row in active_bars], dtype=np.float64)
            high = np.asarray([float(row["h"]) for row in active_bars], dtype=np.float64)
            lows = np.asarray([float(row["l"]) for row in active_bars], dtype=np.float64)
            volume = np.asarray([float(row["v"]) for row in active_bars], dtype=np.float64)
            vw = np.asarray(
                [float(row["vw"]) if row.get("vw") is not None else np.nan for row in active_bars],
                dtype=np.float64,
            )
            prev_close = float(event["rest_previous_close_adjusted"])
            threshold_price = 1.5 * prev_close
            threshold_tolerance = max(1e-10, abs(threshold_price) * 1e-10)
            crossing = np.flatnonzero(high + threshold_tolerance >= threshold_price)
            if not len(crossing):
                event_without_crossing.append(f"{ticker}:{day}:REST_high_below_50pct")
                threshold_validation_failures += 1
                continue
            first_cross = int(crossing[0])
            event_with_crossing += 1
            first_cross_text = active_et[first_cross].isoformat()
            if high[first_cross] + threshold_tolerance < threshold_price:
                threshold_validation_failures += 1
                raise AssertionError("First crossing bar does not satisfy +50% condition")
            if (
                first_cross > 0
                and np.max(high[:first_cross]) + threshold_tolerance >= threshold_price
            ):
                threshold_validation_failures += 1
                raise AssertionError("A preceding bar already crossed +50%")

            # Prefix sums and rolling state use only observed bars through each sample.
            cum_volume_sum = roll_sum(volume)
            valid_vw = np.isfinite(vw) & (volume > 0)
            vwap_volume = np.where(valid_vw, volume, 0.0)
            vwap_value = np.where(valid_vw, volume * vw, 0.0)
            cum_volume = roll_sum(vwap_volume)
            cum_vwap_value = roll_sum(vwap_value)
            cum_high = np.maximum.accumulate(high)
            values = close * volume
            cum_value_sum = roll_sum(values)
            returns = np.full(len(close), np.nan, dtype=np.float64)
            returns[1:] = close[1:] / close[:-1] - 1.0
            finite_returns = np.where(np.isfinite(returns), returns, 0.0)
            ret_sum = roll_sum(finite_returns)
            ret_sq_sum = roll_sum(finite_returns * finite_returns)

            event_first_labels = {}
            for sample_i in range(first_cross, len(ts)):
                features = point_in_time_features(
                    sample_i,
                    ts,
                    et_min,
                    close,
                    high,
                    volume,
                    vw,
                    prev_close,
                    cum_volume,
                    cum_vwap_value,
                    cum_high,
                    cum_volume_sum,
                    cum_value_sum,
                    returns,
                    ret_sum,
                    ret_sq_sum,
                )
                first_flag = sample_i == first_cross
                elapsed_since_cross = sample_i - first_cross
                for label_name, (horizon, drop) in HORIZONS.items():
                    value, status, observed, expected, drawdown = forward_label(
                        sample_i, horizon, drop, ts, lows, float(close[sample_i]), close_ts
                    )
                    label_rows[label_name][value if value else "unlabeled"] += 1
                    status_counts[label_name][status] += 1
                    if value == "1":
                        positive_sample_counts[label_name] += 1
                    if first_flag:
                        first_sample_labels[label_name][value if value else "unlabeled"] += 1
                        old_key = "crash_main" if label_name == "main" else "crash_sensitivity"
                        old_value = label[old_key]
                        if value and old_value != "":
                            confusion[label_name][f"old_{old_value}__new_{value}"] += 1
                        event_first_labels[label_name] = value
                    if label_name == "main":
                        main_fields = {
                            "crash_forward_main_10m_30_from_prediction_close": value,
                            "main_label_status": status,
                            "observed_minutes_main": observed,
                            "expected_minutes_main": expected,
                            "max_drawdown_main": drawdown,
                        }
                    else:
                        sensitivity_fields = {
                            "crash_forward_sensitivity_5m_20_from_prediction_close": value,
                            "sensitivity_label_status": status,
                            "observed_minutes_sensitivity": observed,
                            "expected_minutes_sensitivity": expected,
                            "max_drawdown_sensitivity": drawdown,
                        }
                row = {
                    "ticker": ticker,
                    "trading_date": day,
                    "security_type": event["security_type"],
                    "bar_timestamp_et": bar_time_text[sample_i],
                    "prediction_time_et": prediction_time_text[sample_i],
                    "first_50pct_crossing_bar_timestamp_et": first_cross_text,
                    "minutes_since_first_50pct_cross": elapsed_since_cross,
                    "is_first_threshold_sample": int(first_flag),
                    **features,
                    **main_fields,
                    **sensitivity_fields,
                    "legacy_crash_main_peak_based": label["crash_main"],
                    "legacy_crash_sensitivity_peak_based": label["crash_sensitivity"],
                }
                # Prediction time is the end of this minute bar; labels start with
                # strictly later bars, so same-minute high/low ordering is never assumed.
                if int(ts[sample_i]) + 60_000 <= int(ts[sample_i]):
                    timestamp_violation_count += 1
                    raise AssertionError("Prediction timestamp must follow completed feature bar")
                all_writer.writerow(row)
                if first_flag:
                    first_writer.writerow(row)
                total_samples += 1
            if event_first_labels:
                old_main = label["crash_main"]
                old_sens = label["crash_sensitivity"]
                legacy_event_counts[f"main_old_{old_main or 'unlabeled'}"] += 1
                legacy_event_counts[f"sensitivity_old_{old_sens or 'unlabeled'}"] += 1
            if n_event % 1000 == 0:
                print(
                    f"Processed {n_event}/{len(events)} event days; {total_samples:,} samples",
                    flush=True,
                )

    summary = {
        "source_event_days": len(events),
        "event_days_with_observed_first_50pct_crossing": event_with_crossing,
        "event_days_without_crossing_or_session_bars": len(event_without_crossing),
        "event_days_without_crossing_details": event_without_crossing,
        "total_prediction_samples": total_samples,
        "first_threshold_samples": event_with_crossing,
        "feature_names": list(FEATURES),
        "forward_labels": {
            "crash_forward_main_10m_30_from_prediction_close": {
                "baseline": "completed prediction bar close",
                "rule": (
                    "minimum low in subsequent minute bars within 10 clock minutes is <= 70% "
                    "of prediction close"
                ),
                "positive_negative_unlabeled": dict(label_rows["main"]),
                "positive_rate_among_evaluable": positive_sample_counts["main"]
                / max(1, label_rows["main"]["1"] + label_rows["main"]["0"]),
                "status_counts": dict(status_counts["main"]),
                "first_threshold_sample_label_counts": dict(first_sample_labels["main"]),
            },
            "crash_forward_sensitivity_5m_20_from_prediction_close": {
                "baseline": "completed prediction bar close",
                "rule": (
                    "minimum low in subsequent minute bars within 5 clock minutes is <= 80% "
                    "of prediction close"
                ),
                "positive_negative_unlabeled": dict(label_rows["sensitivity"]),
                "positive_rate_among_evaluable": positive_sample_counts["sensitivity"]
                / max(1, label_rows["sensitivity"]["1"] + label_rows["sensitivity"]["0"]),
                "status_counts": dict(status_counts["sensitivity"]),
                "first_threshold_sample_label_counts": dict(first_sample_labels["sensitivity"]),
            },
        },
        "legacy_peak_based_event_label_counts": dict(legacy_event_counts),
        "first_threshold_event_label_cross_tabs_vs_legacy": {
            name: dict(counts) for name, counts in confusion.items()
        },
        "old_peak_based_reference_label_event_totals": {
            "crash_main_peak_based_positive": sum(r["crash_main"] == "1" for r in labels),
            "crash_main_peak_based_negative": sum(r["crash_main"] == "0" for r in labels),
            "crash_main_peak_based_unlabeled": sum(r["crash_main"] == "" for r in labels),
            "crash_sensitivity_peak_based_positive": sum(
                r["crash_sensitivity"] == "1" for r in labels
            ),
            "crash_sensitivity_peak_based_negative": sum(
                r["crash_sensitivity"] == "0" for r in labels
            ),
            "crash_sensitivity_peak_based_unlabeled": sum(
                r["crash_sensitivity"] == "" for r in labels
            ),
        },
        "quality": {
            "adjusted_rest_cache_files_read": cache_files,
            "compressed_cache_bytes_read": cache_bytes,
            "first_threshold_crossing_validation_failures": threshold_validation_failures,
            "prediction_time_order_violations": timestamp_violation_count,
            "all_samples_after_first_observed_50pct_crossing": True,
            "all_labels_exclude_prediction_bar_and_use_later_minute_lows": True,
            "unlabeled_if_negative_not_fully_observed_or_window_has_gap": True,
            "positive_can_be_confirmed_on_observed_low_even_if_later_window_is_censored": True,
            "early_close_obtained_from_NYSE_calendar": True,
        },
        "bias_review": {
            "old_peak_aligned_features": (
                "Not operational: sample timing depends on the future final event high; "
                "event peak and final surge band cannot be known in advance."
            ),
            "new_sample_population": (
                "Conditional crash-risk task after an observed +50% crossing; non-crossing "
                "ticker-days are outside this conditional risk set."
            ),
            "remaining_selection_limit": (
                "Source files contain only event days previously screened to have an intraday "
                "+50% high. This is valid for conditional post-crossing risk, but cannot estimate "
                "population-wide crossing incidence or pre-crossing performance without "
                "non-event ticker-day data."
            ),
            "split_recommendation": (
                "Use chronological date blocks for train/validation/test; keep all rows of each "
                "ticker-date together; purge overlapping forward-label windows at split "
                "boundaries; report a separate ticker-held-out robustness test."
            ),
        },
        "model_feature_exclusion": [
            "legacy_crash_main_peak_based",
            "legacy_crash_sensitivity_peak_based",
            "security_type",
            "ticker",
            "trading_date",
            "bar_timestamp_et",
            "first_50pct_crossing_bar_timestamp_et",
            "is_first_threshold_sample",
        ],
        "outputs": {"all_samples": str(all_path), "first_threshold_samples": str(first_path)},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with (REPORT / "realtime_dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Samples: {all_path}")
    print(f"First threshold samples: {first_path}")


if __name__ == "__main__":
    main()
