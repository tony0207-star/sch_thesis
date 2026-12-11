"""Create point-in-time pre-crash features from cached adjusted REST minute bars."""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data/interim/massive/crash_labels_20241007_20261002/crash_labeled_events.csv"
EVENTS = ROOT / "data/interim/massive/flat_screening_20241007_20261002/surge_events.csv"
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "data/processed/modeling/precrash_features_20241007_20261002"
REPORT = ROOT / "outputs/experiments/precrash_features_20261010"
ET = "America/New_York"
HORIZONS = (0, 1, 3, 5, 10)
NUMERIC_FEATURES = (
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
)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_div(num: float, den: float) -> float:
    return num / den - 1.0 if den else np.nan


def make_features(
    bars: list[dict],
    event: dict,
    anchor_index: int,
    bar_indices: np.ndarray,
    ts: np.ndarray,
    et_minutes: np.ndarray,
    closes: np.ndarray,
    highs: np.ndarray,
    volumes: np.ndarray,
    vws: np.ndarray,
    prev_close: float,
) -> dict:
    # The feature history ends at anchor_index, and anchor_index is always before peak bar.
    hist = bar_indices[bar_indices <= anchor_index]
    current_close = float(closes[anchor_index])
    current_volume = float(volumes[anchor_index])
    current_value = current_close * current_volume
    out: dict[str, float | str] = {}

    for minutes in (1, 3, 5, 10):
        cutoff = int(ts[anchor_index]) - minutes * 60_000
        past = hist[ts[hist] <= cutoff]
        out[f"return_{minutes}m"] = (
            safe_div(current_close, float(closes[past[-1]])) if len(past) else np.nan
        )

    prior20 = hist[hist < anchor_index][-20:]
    prior_vol_mean = float(np.mean(volumes[prior20])) if len(prior20) else np.nan
    out["volume_ratio_1m"] = current_volume / prior_vol_mean if prior_vol_mean > 0 else np.nan
    trailing5 = hist[ts[hist] > int(ts[anchor_index]) - 5 * 60_000]
    out["volume_ratio_5m"] = (
        float(np.sum(volumes[trailing5])) / (prior_vol_mean * len(trailing5))
        if len(trailing5) and np.isfinite(prior_vol_mean) and prior_vol_mean > 0
        else np.nan
    )
    out["trading_value"] = current_value
    prior_values = closes[prior20] * volumes[prior20]
    out["trading_value_ratio"] = (
        current_value / float(np.mean(prior_values))
        if len(prior_values) and np.mean(prior_values) > 0
        else np.nan
    )

    session_indices = hist[et_minutes[hist] >= 240]
    session_indices = session_indices[et_minutes[session_indices] <= et_minutes[anchor_index]]
    # Massive minute aggregates include per-minute VWAP (vw). Build a cumulative,
    # volume-weighted session VWAP using only bars through the feature timestamp.
    valid_vw = np.isfinite(vws[session_indices]) & (volumes[session_indices] > 0)
    if valid_vw.any():
        vwap = float(
            np.average(vws[session_indices][valid_vw], weights=volumes[session_indices][valid_vw])
        )
        out["vwap_deviation"] = safe_div(current_close, vwap)
        out["vwap_basis"] = "cumulative_rest_bar_vw"
    else:
        out["vwap_deviation"] = np.nan
        out["vwap_basis"] = "unavailable"

    ret = pd.Series(closes[hist]).pct_change().dropna()
    tail = ret.iloc[-14:]
    gains = tail.clip(lower=0)
    losses = -tail.clip(upper=0)
    avg_gain = float(gains.mean()) if len(tail) else np.nan
    avg_loss = float(losses.mean()) if len(tail) else np.nan
    if len(tail) < 14:
        out["rsi"] = np.nan
    elif avg_loss == 0:
        out["rsi"] = 100.0 if avg_gain > 0 else 50.0
    else:
        out["rsi"] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)

    returns = pd.Series(closes[hist]).pct_change().dropna().to_numpy()
    return_end_ts = ts[hist][1:]
    for minutes in (5, 10):
        in_window = return_end_ts > int(ts[anchor_index]) - minutes * 60_000
        window_returns = returns[in_window]
        out[f"volatility_{minutes}m"] = (
            float(np.std(window_returns, ddof=1)) if len(window_returns) >= 2 else np.nan
        )
    out["distance_from_intraday_high"] = (
        safe_div(current_close, float(np.max(highs[session_indices])))
        if len(session_indices)
        else np.nan
    )
    out["cumulative_return_from_prev_close"] = (
        safe_div(current_close, prev_close) if prev_close > 0 else np.nan
    )
    out["elapsed_minutes_since_0400"] = int(et_minutes[anchor_index] - 240)
    out["premarket_or_regular"] = "premarket" if et_minutes[anchor_index] < 570 else "regular"
    cum_return = out["cumulative_return_from_prev_close"]
    if not np.isfinite(cum_return) or cum_return < 0.50:
        out["surge_band"] = "below_50pct"
    elif cum_return < 1.0:
        out["surge_band"] = "50-100%"
    elif cum_return < 2.0:
        out["surge_band"] = "100-200%"
    else:
        out["surge_band"] = "200%+"
    return out


def main() -> None:
    labels = load_csv(LABELS)
    source_events = load_csv(EVENTS)
    event_map = {(e["ticker"], e["date"]): e for e in source_events}
    if not labels or len(labels) != len(source_events) or len(event_map) != len(source_events):
        raise ValueError("Unexpected or duplicated source event rows")

    output_rows: list[dict] = []
    cache_count = 0
    late_horizon_insufficient = 0
    availability_counts = {h: 0 for h in HORIZONS}
    max_input_timestamp_leaks = 0

    for i, label in enumerate(labels, 1):
        ticker, day = label["ticker"], label["trading_date"]
        event = event_map[(ticker, day)]
        path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing REST cache: {ticker} {day}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("adjusted") is not True or payload.get("status") not in {"OK", "DELAYED"}:
            raise ValueError(f"Non-adjusted/invalid REST response: {ticker} {day}")
        bars = payload.get("results") or []
        ts = np.asarray([int(b["t"]) for b in bars], dtype=np.int64)
        if not len(ts) or len(set(ts.tolist())) != len(ts):
            raise ValueError(f"Empty or duplicate timestamps: {ticker} {day}")
        order = np.argsort(ts)
        bars = [bars[k] for k in order]
        ts = ts[order]
        et = pd.to_datetime(ts, unit="ms", utc=True).tz_convert(ET)
        if {x.strftime("%Y-%m-%d") for x in et} != {day}:
            raise ValueError(f"ET date mismatch: {ticker} {day}")
        et_minutes = np.asarray([x.hour * 60 + x.minute for x in et], dtype=np.int16)
        closes = np.asarray([float(b["c"]) for b in bars])
        highs = np.asarray([float(b["h"]) for b in bars])
        volumes = np.asarray([float(b["v"]) for b in bars])
        vws = np.asarray([float(b["vw"]) if b.get("vw") is not None else np.nan for b in bars])
        session_bars = np.flatnonzero((et_minutes >= 240) & (et_minutes < 960))
        if not len(session_bars):
            raise ValueError(f"No 04:00-16:00 ET bars: {ticker} {day}")
        peak_price = float(np.max(highs[session_bars]))
        peak_idx = int(session_bars[np.flatnonzero(highs[session_bars] == peak_price)[0]])
        if abs(peak_price - float(label["peak_price"])) > max(1e-8, peak_price * 1e-8):
            raise ValueError(f"Peak mismatch against label table: {ticker} {day}")
        # Feature bars are restricted to the discovery interval and strictly before
        # the peak minute; the peak bar itself and all later rows are excluded.
        valid_bars = np.flatnonzero((et_minutes >= 240) & (et_minutes < 960) & (ts < ts[peak_idx]))
        prev_close = float(event["rest_previous_close_adjusted"])
        peak_ts_et = et[peak_idx].isoformat()
        for horizon in HORIZONS:
            cutoff = int(ts[peak_idx]) - horizon * 60_000
            eligible = valid_bars[ts[valid_bars] <= cutoff]
            if not len(eligible):
                late_horizon_insufficient += 1
                row = {name: np.nan for name in NUMERIC_FEATURES}
                row.update(
                    {
                        "vwap_basis": "unavailable",
                        "premarket_or_regular": "",
                        "surge_band": "unavailable",
                    }
                )
                feature_ts = ""
                feature_et = ""
                feature_age = ""
            else:
                idx = int(eligible[-1])
                feature_ts = int(ts[idx])
                feature_et = et[idx].isoformat()
                feature_age = int((ts[peak_idx] - ts[idx]) // 60_000)
                if feature_ts >= int(ts[peak_idx]):
                    max_input_timestamp_leaks += 1
                    raise AssertionError("Feature timestamp is not strictly before the event peak")
                row = make_features(
                    bars,
                    event,
                    idx,
                    valid_bars[valid_bars <= idx],
                    ts,
                    et_minutes,
                    closes,
                    highs,
                    volumes,
                    vws,
                    prev_close,
                )
                availability_counts[horizon] += 1
            output_rows.append(
                {
                    "ticker": ticker,
                    "trading_date": day,
                    "event_peak_timestamp_et": peak_ts_et,
                    "feature_horizon": "peak_preceding"
                    if horizon == 0
                    else f"peak_minus_{horizon}m",
                    "feature_timestamp_et": feature_et,
                    "feature_timestamp_ms": feature_ts,
                    "minutes_before_peak": feature_age,
                    **row,
                    "event_surge_band": label["surge_bucket"],
                    "event_peak_session": label["peak_session"],
                    "crash_main": label["crash_main"],
                    "crash_sensitivity": label["crash_sensitivity"],
                }
            )
        cache_count += 1
        if i % 1000 == 0:
            print(f"Processed {i}/{len(labels)} events", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    feature_path = OUT / "precrash_features_long.csv"
    fields = list(output_rows[0])
    with feature_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    primary_path = OUT / "precrash_features_peak_preceding.csv"
    primary_rows = [r for r in output_rows if r["feature_horizon"] == "peak_preceding"]
    with primary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(primary_rows)

    df = pd.DataFrame(primary_rows)
    comparison_rows = []
    label_values = pd.to_numeric(df["crash_main"], errors="coerce")
    positive = df[label_values == 1]
    negative = df[label_values == 0]
    for feature in NUMERIC_FEATURES:
        p = pd.to_numeric(positive[feature], errors="coerce").dropna()
        n = pd.to_numeric(negative[feature], errors="coerce").dropna()
        pmean, nmean = (
            (float(p.mean()) if len(p) else np.nan),
            (float(n.mean()) if len(n) else np.nan),
        )
        pstd, nstd = (
            (float(p.std(ddof=1)) if len(p) > 1 else np.nan),
            (float(n.std(ddof=1)) if len(n) > 1 else np.nan),
        )
        pooled = (
            np.sqrt(np.nanmean([pstd**2, nstd**2]))
            if np.isfinite(pstd) or np.isfinite(nstd)
            else np.nan
        )
        effect = (
            abs(pmean - nmean) / pooled
            if np.isfinite(pmean) and np.isfinite(nmean) and pooled > 0
            else np.nan
        )
        comparison_rows.append(
            {
                "feature": feature,
                "crash_main_1_n": len(p),
                "crash_main_1_mean": pmean,
                "crash_main_1_median": float(p.median()) if len(p) else np.nan,
                "crash_main_0_n": len(n),
                "crash_main_0_mean": nmean,
                "crash_main_0_median": float(n.median()) if len(n) else np.nan,
                "mean_difference_1_minus_0": pmean - nmean
                if np.isfinite(pmean) and np.isfinite(nmean)
                else np.nan,
                "absolute_standardized_mean_difference": effect,
                "missing_count": int(pd.to_numeric(df[feature], errors="coerce").isna().sum()),
                "missing_rate": float(pd.to_numeric(df[feature], errors="coerce").isna().mean()),
            }
        )
    comparison_rows.sort(
        key=lambda r: (
            r["absolute_standardized_mean_difference"]
            if np.isfinite(r["absolute_standardized_mean_difference"])
            else -1
        ),
        reverse=True,
    )
    comparison_path = REPORT / "main_label_feature_comparison.csv"
    with comparison_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    categorical = {}
    for col in ("premarket_or_regular", "surge_band", "event_surge_band"):
        categorical[col] = {}
        for value, group in df.groupby(col, dropna=False):
            categorical[col][str(value)] = {
                "n": int(len(group)),
                "crash_main_1": int(
                    (pd.to_numeric(group["crash_main"], errors="coerce") == 1).sum()
                ),
                "crash_main_0": int(
                    (pd.to_numeric(group["crash_main"], errors="coerce") == 0).sum()
                ),
            }
    feature_counts = {}
    for feature in NUMERIC_FEATURES:
        series = pd.to_numeric(df[feature], errors="coerce")
        feature_counts[feature] = {
            "missing": int(series.isna().sum()),
            "non_missing": int(series.notna().sum()),
        }
    report = {
        "event_count": len(labels),
        "unique_tickers": int(df["ticker"].nunique()),
        "feature_rows_long": len(output_rows),
        "feature_columns_numeric": len(NUMERIC_FEATURES),
        "feature_names": list(NUMERIC_FEATURES) + ["premarket_or_regular", "surge_band"],
        "feature_horizons": {str(h): availability_counts[h] for h in HORIZONS},
        "missing_horizon_snapshots": late_horizon_insufficient,
        "feature_missingness_peak_preceding": feature_counts,
        "categorical_main_label_counts": categorical,
        "top_mean_difference_features": comparison_rows[:10],
        "strictly_pre_peak_timestamp_violations": max_input_timestamp_leaks,
        "adjusted_rest_cache_files_used": cache_count,
        "lookahead_audit": {
            "feature_rows_use_only_bars_before_peak_bar": True,
            "feature_snapshot_bar_timestamp_must_be_strictly_before_peak": True,
            "event_surge_band_retained_as_metadata_only": True,
            "point_in_time_surge_band_derived_from_snapshot_cumulative_return": True,
            "no_post_peak_low_high_volume_or_close_used_as_predictors": True,
        },
        "definitions": {
            "peak_preceding": "latest available 04:00-16:00 ET minute bar strictly before peak bar",
            "offset_snapshots": (
                "latest available bar at or before peak timestamp minus N clock minutes"
            ),
            "returns": (
                "snapshot close divided by latest close at or before snapshot timestamp minus N "
                "minutes, minus one"
            ),
            "volume_ratio_1m": "current bar volume / mean of up to 20 preceding observed bars",
            "volume_ratio_5m": (
                "volume observed within trailing 5 clock minutes / prior-bar mean volume "
                "times the number of observed bars"
            ),
            "trading_value": "minute close * minute volume; not dollar turnover at trade level",
            "trading_value_ratio": (
                "current minute close*volume / mean of up to 20 preceding bars' close*volume"
            ),
            "vwap_deviation": (
                "snapshot close / cumulative volume-weighted REST per-minute vw since 04:00 ET - 1"
            ),
            "rsi": "simple 14 observed-bar close-to-close return RSI; requires 14 returns",
            "volatility": (
                "sample standard deviation of observed close returns ending within the last 5 "
                "or 10 clock minutes; at least two returns required"
            ),
            "distance_from_intraday_high": (
                "snapshot close / maximum high observed since 04:00 ET through snapshot - 1"
            ),
            "surge_band": (
                "point-in-time category from snapshot cumulative return versus previous adjusted "
                "close; avoids event-final band leakage"
            ),
            "missing_values": "left missing as null; no interpolation or future fill",
        },
        "outputs": {
            "primary": str(primary_path),
            "long": str(feature_path),
            "comparison": str(comparison_path),
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with (REPORT / "feature_engineering_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
