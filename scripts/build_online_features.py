"""Build causal, completed-minute features from cached adjusted REST bars."""
from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/modeling/realtime_running_high_20241007_20261002_v1/running_high_samples.csv.gz"
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "data/processed/modeling/early_warning_enhanced_20241007_20261002_v1"
REPORT = ROOT / "outputs/experiments/early_warning_improvement_20261011"
ET = "America/New_York"
FEATURE_VERSION = 2

BASE_FEATURES = [
    "return_1m", "return_3m", "return_5m", "return_10m", "volume_ratio_1m",
    "volume_ratio_5m", "trading_value", "trading_value_ratio", "vwap_deviation", "rsi",
    "volatility_5m", "volatility_10m", "distance_from_intraday_high",
    "cumulative_return_from_prev_close", "elapsed_minutes_since_0400",
    "premarket_or_regular", "surge_band", "current_drawdown_from_running_high",
]
NEW_FEATURES = [
    "return_2m", "return_acceleration_1m", "volume_change_1m", "volume_change_3m",
    "relative_volume_20m", "relative_volume_5m", "trading_value_change_1m",
    "trading_value_ratio_5m", "trade_count_change_1m", "trade_count_ratio_5m",
    "bar_vwap_deviation", "cumulative_vwap_deviation", "bar_vwap_change_3m",
    "rsi_change_3m", "high_update_age_minutes", "new_high_count_5m",
    "failed_high_update_3m", "failed_high_update_count_5m", "range_expansion_3m",
    "down_close_fraction_5m", "volatility_change_5m",
]
META = [
    "ticker", "trading_date", "dataset_split", "security_type", "bar_timestamp_et",
    "prediction_time_et", "proactive_early_warning_eligible", "current_drawdown_from_running_high",
    "crash_main_running_high_10m_30", "main_label_status", "main_first_hit_bar_timestamp_et",
]
FEATURE_FIELDS = BASE_FEATURES + NEW_FEATURES
FIELDS = META + [x for x in BASE_FEATURES if x != "current_drawdown_from_running_high"] + NEW_FEATURES


def _ratio(num, den):
    return num / den - 1.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_feature_frame(bars: list[dict]) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    ts = np.asarray([int(b["t"]) for b in bars], dtype=np.int64)
    if len(ts) == 0 or np.any(np.diff(ts) <= 0):
        raise ValueError("Cached minute timestamps empty, duplicate, or unsorted")
    et = pd.to_datetime(ts, unit="ms", utc=True).tz_convert(ET)
    minute = np.asarray([t.hour * 60 + t.minute for t in et])
    valid = (minute >= 240) & (minute < 960)
    if not valid.any():
        raise ValueError("No 04:00-16:00 ET bars in REST cache")
    ts, et = ts[valid], et[valid]
    selected = [bars[i] for i in np.flatnonzero(valid)]
    if {x.strftime("%Y-%m-%d") for x in et} != {pd.Timestamp(et[0]).strftime("%Y-%m-%d")}:
        raise ValueError("REST bar ET dates are inconsistent")
    index = pd.DatetimeIndex(et)
    raw = pd.DataFrame({
        "open": [float(b["o"]) for b in selected], "high": [float(b["h"]) for b in selected],
        "low": [float(b["l"]) for b in selected], "close": [float(b["c"]) for b in selected],
        "volume": [float(b["v"]) for b in selected],
        "vwap": [float(b["vw"]) if b.get("vw") is not None else np.nan for b in selected],
        "trades": [float(b["n"]) if b.get("n") is not None else np.nan for b in selected],
    }, index=index)
    grid = pd.date_range(index[0], index[-1], freq="min")
    d = raw.reindex(grid)
    close, volume, value, trades = d.close, d.volume, d.close * d.volume, d.trades
    ret1 = close / close.shift(1) - 1
    ret1 = ret1.where(d.index.to_series().diff().dt.total_seconds().fillna(60).eq(60).to_numpy())
    features = pd.DataFrame(index=grid)
    features["return_2m"] = close / close.shift(2) - 1
    features["return_acceleration_1m"] = ret1 - ret1.shift(1)
    features["volume_change_1m"] = volume / volume.shift(1) - 1
    features["volume_change_3m"] = volume.rolling(3, min_periods=3).mean() / volume.shift(3).rolling(3, min_periods=3).mean() - 1
    features["relative_volume_20m"] = volume / volume.shift(1).rolling(20, min_periods=20).mean()
    features["relative_volume_5m"] = volume.rolling(5, min_periods=5).sum() / (volume.shift(5).rolling(5, min_periods=5).mean() * 5)
    features["trading_value_change_1m"] = value / value.shift(1) - 1
    features["trading_value_ratio_5m"] = value.rolling(5, min_periods=5).sum() / (value.shift(5).rolling(5, min_periods=5).mean() * 5)
    features["trade_count_change_1m"] = trades / trades.shift(1) - 1
    features["trade_count_ratio_5m"] = trades.rolling(5, min_periods=5).sum() / (trades.shift(5).rolling(5, min_periods=5).mean() * 5)
    features["bar_vwap_deviation"] = close / d.vwap - 1
    cum_vwap = (d.vwap.fillna(0) * volume.fillna(0)).cumsum() / volume.fillna(0).cumsum().replace(0, np.nan)
    features["cumulative_vwap_deviation"] = close / cum_vwap - 1
    features["bar_vwap_change_3m"] = d.vwap / d.vwap.shift(3) - 1
    delta = close.diff()
    gains, losses = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gains.rolling(14, min_periods=14).mean()
    avg_loss = losses.rolling(14, min_periods=14).mean()
    rsi = 100 - 100 / (1 + avg_gain / avg_loss.replace(0, np.nan))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100).mask((avg_loss == 0) & (avg_gain == 0), 50)
    features["rsi_change_3m"] = rsi - rsi.shift(3)
    running_high = d.high.cummax()
    new_high = d.high.gt(running_high.shift(1)) & d.high.notna()
    first_observed = d.high.first_valid_index()
    if first_observed is not None:
        new_high.loc[first_observed] = True
    positions = pd.Series(np.arange(len(grid), dtype=float), index=grid).where(new_high).ffill()
    features["high_update_age_minutes"] = pd.Series(np.arange(len(grid)), index=grid) - positions
    features["new_high_count_5m"] = new_high.astype(float).rolling(5, min_periods=5).sum()
    recent_new_high = new_high.astype(float).rolling(3, min_periods=3).max().eq(1)
    features["failed_high_update_3m"] = (recent_new_high & d.close.lt(running_high)).astype(float)
    prior_new_high = new_high.shift(1).astype("boolean").fillna(False).astype(bool)
    failed = prior_new_high & d.close.lt(running_high)
    features["failed_high_update_count_5m"] = failed.astype(float).rolling(5, min_periods=5).sum()
    bar_range = (d.high - d.low) / close
    features["range_expansion_3m"] = bar_range.rolling(3, min_periods=3).mean() / bar_range.shift(3).rolling(3, min_periods=3).mean()
    features["down_close_fraction_5m"] = d.close.lt(d.open).astype(float).where(d.close.notna() & d.open.notna()).rolling(5, min_periods=5).mean()
    logret = np.log(close / close.shift(1))
    vol5 = logret.rolling(5, min_periods=5).std()
    features["volatility_change_5m"] = vol5 / vol5.shift(5) - 1
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    return features, grid


def main() -> None:
    output = OUT / "enhanced_main_samples.csv.gz"
    audit_path = REPORT / "feature_build_audit.json"
    if output.exists() and audit_path.exists():
        prior_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if prior_audit.get("feature_version") == FEATURE_VERSION:
            print(f"Reusing completed feature dataset: {output}", flush=True)
            return
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    row_count = cache_count = bad_timestamp = 0
    missing = {name: 0 for name in NEW_FEATURES}
    source_hash = file_sha256(SOURCE)
    with gzip.open(SOURCE, "rt", encoding="utf-8", newline="") as src, gzip.open(output, "wt", encoding="utf-8", newline="", compresslevel=1) as dst:
        reader = csv.DictReader(src)
        raw_fields = reader.fieldnames or []
        absent = set(BASE_FEATURES) - set(raw_fields)
        if absent:
            raise ValueError(f"Missing baseline columns: {sorted(absent)}")
        writer = csv.DictWriter(dst, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for (ticker, day), grouped_rows in itertools.groupby(reader, key=lambda r: (r["ticker"], r["trading_date"])):
            group = list(grouped_rows)
            chosen = [r for r in group if r.get("main_at_risk") == "1" and r.get("crash_main_running_high_10m_30") in {"0", "1"}]
            if not chosen:
                continue
            path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing adjusted minute cache: {path.name}")
            with gzip.open(path, "rt", encoding="utf-8") as f:
                payload = json.load(f)
            if payload.get("adjusted") is not True or payload.get("status") not in {"OK", "DELAYED"}:
                raise ValueError(f"Invalid adjusted REST cache: {path.name}")
            bars = sorted(payload.get("results") or [], key=lambda b: int(b["t"]))
            features, grid = make_feature_frame(bars)
            idx_map = {stamp.isoformat(): i for i, stamp in enumerate(grid)}
            # The cache start timestamp labels a bar; each feature is available
            # only after that minute closes, exactly at prediction_time_et.
            for r in chosen:
                stamp = pd.Timestamp(r["bar_timestamp_et"])
                pos = idx_map.get(stamp.isoformat())
                if pos is None:
                    raise ValueError(f"Sample timestamp missing from REST cache: {ticker} {day} {stamp}")
                prediction = pd.Timestamp(r["prediction_time_et"])
                if prediction.tz_convert("UTC") != (stamp.tz_convert("UTC") + pd.Timedelta(minutes=1)):
                    bad_timestamp += 1
                    raise ValueError(f"Sample prediction is not at completed-bar time: {ticker} {day}")
                values = features.iloc[pos]
                outrow = {name: r.get(name, "") for name in META}
                outrow.update({name: r.get(name, "") for name in BASE_FEATURES if name != "current_drawdown_from_running_high"})
                outrow["current_drawdown_from_running_high"] = r.get("current_drawdown_from_running_high", "")
                for name in NEW_FEATURES:
                    value = values[name]
                    if pd.isna(value) or not math.isfinite(float(value)):
                        outrow[name] = ""
                        missing[name] += 1
                    else:
                        outrow[name] = float(value)
                writer.writerow(outrow)
                row_count += 1
            cache_count += 1
            if cache_count % 1000 == 0:
                print(f"Processed {cache_count} ticker-days; labeled risk rows={row_count:,}", flush=True)
    audit = {
        "source_dataset": str(SOURCE), "source_sha256": source_hash,
        "feature_version": FEATURE_VERSION,
        "cache_root": str(CACHE), "cache_groups_read": cache_count,
        "evaluable_main_risk_rows_written": row_count, "prediction_timestamp_violations": bad_timestamp,
        "base_feature_count": len(BASE_FEATURES), "added_feature_count": len(NEW_FEATURES),
        "base_features": BASE_FEATURES, "added_features": NEW_FEATURES,
        "missing_added_feature_counts": missing,
        "feature_availability": "features through the completed sample minute only; sample minute start + 1 minute equals prediction timestamp",
        "window_policy": "rolling minute windows require uninterrupted minute observations via reindexing; missing bars remain NaN",
        "bar_order_policy": "OHLC fields used only after bar completion; no intrabar high/low sequence is assumed",
        "adjusted_prices": True,
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {"baseline_features": BASE_FEATURES, "added_features": NEW_FEATURES,
                "all_features": FEATURE_FIELDS, "target": "crash_main_running_high_10m_30",
                "feature_timestamp": "sample bar close; prediction_time_et", "causal": True}
    (OUT / "feature_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Feature dataset saved: {output} ({row_count:,} rows)", flush=True)


if __name__ == "__main__":
    main()
