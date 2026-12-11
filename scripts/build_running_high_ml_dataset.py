"""Build ML-ready samples with point-in-time running-high labels from local caches."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from surge_crash_detection.labeling.realtime import (
    classify_running_high_risk_states,
    label_running_high_forward,
)

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data/interim/massive/flat_screening_20241007_20261002/surge_events.csv"
SOURCE = (
    ROOT / "data/processed/modeling/realtime_surge_risk_20241007_20261002/realtime_samples.csv.gz"
)
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "data/processed/modeling/realtime_running_high_20241007_20261002_v1"
REPORT = ROOT / "outputs/experiments/realtime_running_high_dataset_20261010"
ET = "America/New_York"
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
    "current_drawdown_from_running_high",
)
LABELS = {
    "main": (10, 0.30, "crash_main_running_high_10m_30"),
    "sensitivity": (5, 0.20, "crash_sensitivity_running_high_5m_20"),
}
FORBIDDEN_FEATURES = {
    "ticker",
    "trading_date",
    "dataset_split",
    "security_type",
    "bar_timestamp_et",
    "prediction_time_et",
    "first_50pct_crossing_bar_timestamp_et",
    "is_first_threshold_sample",
    "minutes_since_first_50pct_cross",
    "legacy_crash_main_peak_based",
    "legacy_crash_sensitivity_peak_based",
    "crash_main_running_high_10m_30",
    "crash_sensitivity_running_high_5m_20",
    "main_label_status",
    "sensitivity_label_status",
    "main_first_hit_bar_timestamp_et",
    "sensitivity_first_hit_bar_timestamp_et",
    "main_first_hit_offset_minutes",
    "sensitivity_first_hit_offset_minutes",
    "main_observed_minutes",
    "main_expected_minutes",
    "sensitivity_observed_minutes",
    "sensitivity_expected_minutes",
    "general_early_warning_eligible",
    "proactive_early_warning_eligible",
    "main_at_risk",
    "sensitivity_at_risk",
    "main_first_hit_drawdown_from_running_high",
    "sensitivity_first_hit_drawdown_from_running_high",
    "running_high_price",
}


def load_events() -> list[dict[str, str]]:
    with EVENTS.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def make_date_split(event_dates: list[str]) -> dict[str, str]:
    dates = sorted(set(event_dates))
    train_end = int(len(dates) * 0.70)
    validation_end = int(len(dates) * 0.85)
    return {
        day: "train" if i < train_end else "validation" if i < validation_end else "test"
        for i, day in enumerate(dates)
    }


def timestamp_ms(values: list[str]) -> np.ndarray:
    return pd.to_datetime(values, utc=True).to_numpy(dtype="datetime64[ms]").astype(np.int64)


def et_timestamp(timestamp: int) -> str:
    return pd.to_datetime(timestamp, unit="ms", utc=True).tz_convert(ET).isoformat()


def main() -> None:
    events = load_events()
    event_map = {(row["ticker"], row["date"]): row for row in events}
    if len(event_map) != len(events):
        raise ValueError("Source surge events contain duplicate ticker-date keys")
    date_split = make_date_split([row["date"] for row in events])
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=min(date_split), end_date=max(date_split))
    close_by_day = {
        str(day.date()): int(row["market_close"].value // 1_000_000)
        for day, row in schedule.iterrows()
    }
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    full_path = OUT / "running_high_samples.csv.gz"
    first_path = OUT / "first_threshold_running_high_samples.csv.gz"
    summary_path = REPORT / "running_high_dataset_summary.json"

    source_fields: list[str]
    with gzip.open(SOURCE, "rt", encoding="utf-8", newline="") as source_stream:
        source_reader = csv.DictReader(source_stream)
        source_fields = list(source_reader.fieldnames or [])
        missing_features = set(FEATURES[:-1]) - set(source_fields)
        if missing_features:
            raise ValueError(f"Missing source features: {sorted(missing_features)}")
        extra_forbidden = FORBIDDEN_FEATURES.intersection(FEATURES)
        if extra_forbidden:
            raise ValueError(f"Forbidden fields in feature list: {sorted(extra_forbidden)}")

        metadata = [
            "ticker",
            "trading_date",
            "dataset_split",
            "security_type",
            "bar_timestamp_et",
            "prediction_time_et",
            "first_50pct_crossing_bar_timestamp_et",
            "minutes_since_first_50pct_cross",
            "is_first_threshold_sample",
            "running_high_price",
            "current_drawdown_from_running_high",
            "general_early_warning_eligible",
            "proactive_early_warning_eligible",
            "main_at_risk",
            "sensitivity_at_risk",
        ]
        label_fields = [
            LABELS["main"][2],
            "main_label_status",
            "main_observed_minutes",
            "main_expected_minutes",
            "main_first_hit_bar_timestamp_et",
            "main_first_hit_offset_minutes",
            "main_first_hit_drawdown_from_running_high",
            LABELS["sensitivity"][2],
            "sensitivity_label_status",
            "sensitivity_observed_minutes",
            "sensitivity_expected_minutes",
            "sensitivity_first_hit_bar_timestamp_et",
            "sensitivity_first_hit_offset_minutes",
            "sensitivity_first_hit_drawdown_from_running_high",
        ]
        fields = metadata + list(FEATURES) + label_fields

        count_rows = Counter()
        label_counts = {name: Counter() for name in LABELS}
        eval_scope_counts = Counter()
        feature_missing = Counter()
        samples_by_split = Counter()
        groups_by_split = Counter()
        group_seen = set()
        event_groups = 0
        cache_files = 0
        cache_bytes = 0
        first_hit_timestamp_violations = 0

        with (
            gzip.open(full_path, "wt", encoding="utf-8", newline="", compresslevel=1) as all_out,
            gzip.open(first_path, "wt", encoding="utf-8", newline="", compresslevel=1) as first_out,
        ):
            writer = csv.DictWriter(all_out, fieldnames=fields)
            first_writer = csv.DictWriter(first_out, fieldnames=fields)
            writer.writeheader()
            first_writer.writeheader()
            grouped = itertools.groupby(
                source_reader, key=lambda row: (row["ticker"], row["trading_date"])
            )
            for (ticker, day), iterator in grouped:
                rows = list(iterator)
                if (ticker, day) not in event_map:
                    raise ValueError(f"Unexpected realtime sample group: {ticker} {day}")
                event_groups += 1
                split = date_split[day]
                group_key = (ticker, day)
                if group_key in group_seen:
                    raise ValueError(f"Ticker-date rows are not contiguous: {group_key}")
                group_seen.add(group_key)
                groups_by_split[split] += 1

                cache_path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
                if not cache_path.is_file() or cache_path.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing adjusted REST cache: {cache_path.name}")
                cache_bytes += cache_path.stat().st_size
                cache_files += 1
                with gzip.open(cache_path, "rt", encoding="utf-8") as cache_stream:
                    payload = json.load(cache_stream)
                if payload.get("adjusted") is not True or payload.get("status") not in {
                    "OK",
                    "DELAYED",
                }:
                    raise ValueError(f"Invalid adjusted cache for {ticker} {day}")
                bars = payload.get("results") or []
                all_ts = np.asarray([int(bar["t"]) for bar in bars], dtype=np.int64)
                if not len(all_ts) or len(np.unique(all_ts)) != len(all_ts):
                    raise ValueError(f"Empty/duplicate REST minute bars for {ticker} {day}")
                order = np.argsort(all_ts)
                bars = [bars[index] for index in order]
                all_ts = all_ts[order]
                et = pd.to_datetime(all_ts, unit="ms", utc=True).tz_convert(ET)
                if {stamp.strftime("%Y-%m-%d") for stamp in et} != {day}:
                    raise ValueError(f"ET trading date mismatch for {ticker} {day}")
                et_minutes = np.asarray([stamp.hour * 60 + stamp.minute for stamp in et])
                close_timestamp = close_by_day[day]
                active = (et_minutes >= 240) & (all_ts < close_timestamp)
                active_indexes = np.flatnonzero(active)
                ts = all_ts[active_indexes]
                active_bars = [bars[index] for index in active_indexes]
                lows = np.asarray([float(bar["l"]) for bar in active_bars], dtype=np.float64)
                highs = np.asarray([float(bar["h"]) for bar in active_bars], dtype=np.float64)
                closes = np.asarray([float(bar["c"]) for bar in active_bars], dtype=np.float64)
                running_high = np.maximum.accumulate(highs)
                main_risk_states = classify_running_high_risk_states(
                    highs, lows, closes, LABELS["main"][1]
                )
                sensitivity_risk_states = classify_running_high_risk_states(
                    highs, lows, closes, LABELS["sensitivity"][1]
                )

                sample_ts = timestamp_ms([row["bar_timestamp_et"] for row in rows])
                sample_indexes = np.searchsorted(ts, sample_ts)
                if np.any(sample_indexes >= len(ts)) or not np.array_equal(
                    ts[sample_indexes], sample_ts
                ):
                    raise ValueError(f"Sample/REST timestamps do not match: {ticker} {day}")
                prediction_ts = timestamp_ms([row["prediction_time_et"] for row in rows])
                if not np.array_equal(prediction_ts, sample_ts + 60_000):
                    raise ValueError(
                        f"Prediction timestamps are not completed-bar times: {ticker} {day}"
                    )

                for local_index, row in enumerate(rows):
                    bar_index = int(sample_indexes[local_index])
                    rh = float(running_high[bar_index])
                    current_close = float(closes[bar_index])
                    drawdown = 1.0 - current_close / rh if rh > 0 else np.nan
                    outputs = {}
                    for name, (horizon, threshold, _) in LABELS.items():
                        risk_state = (
                            main_risk_states[bar_index]
                            if name == "main"
                            else sensitivity_risk_states[bar_index]
                        )
                        outputs[name] = label_running_high_forward(
                            sample_index=bar_index,
                            timestamps_ms=ts,
                            lows=lows,
                            running_high=rh,
                            current_close=current_close,
                            close_timestamp_ms=close_timestamp,
                            horizon_minutes=horizon,
                            drawdown_threshold=threshold,
                            risk_state=risk_state,
                        )
                        state = outputs[name]
                        if state.status == "already_crashed_before_prediction":
                            outcome = "excluded"
                        elif state.status == "prior_minute_order_ambiguous":
                            outcome = "ambiguous"
                        else:
                            outcome = state.value or "unlabeled"
                        label_counts[name][outcome] += 1
                        label_counts[name][f"status:{state.status}"] += 1
                    main_risk = outputs["main"].status in {
                        "at_risk",
                        "negative_complete_window",
                        "insufficient_minute_gap",
                        "insufficient_session_truncated",
                    } or outputs["main"].status.startswith("positive_observed")
                    sensitivity_risk = outputs["sensitivity"].status in {
                        "at_risk",
                        "negative_complete_window",
                        "insufficient_minute_gap",
                        "insufficient_session_truncated",
                    } or outputs["sensitivity"].status.startswith("positive_observed")
                    general = main_risk
                    proactive = main_risk and drawdown < 0.10
                    for scope, included, label in (
                        ("general", general, outputs["main"].value),
                        ("proactive", proactive, outputs["main"].value),
                    ):
                        if included:
                            eval_scope_counts[(scope, label or "unlabeled")] += 1
                    samples_by_split[split] += 1

                    # Every price/volume feature is copied from the previously audited
                    # point-in-time builder; output features contain no future-derived field.
                    feature_values = {feature: row.get(feature, "") for feature in FEATURES[:-1]}
                    feature_values["current_drawdown_from_running_high"] = drawdown
                    for feature, value in feature_values.items():
                        if value is None or str(value).strip().lower() in {"", "nan", "none"}:
                            feature_missing[feature] += 1

                    output = {
                        "ticker": ticker,
                        "trading_date": day,
                        "dataset_split": split,
                        "security_type": row["security_type"],
                        "bar_timestamp_et": row["bar_timestamp_et"],
                        "prediction_time_et": row["prediction_time_et"],
                        "first_50pct_crossing_bar_timestamp_et": row[
                            "first_50pct_crossing_bar_timestamp_et"
                        ],
                        "minutes_since_first_50pct_cross": row["minutes_since_first_50pct_cross"],
                        "is_first_threshold_sample": row["is_first_threshold_sample"],
                        "running_high_price": rh,
                        "current_drawdown_from_running_high": drawdown,
                        "general_early_warning_eligible": int(general),
                        "proactive_early_warning_eligible": int(proactive),
                        "main_at_risk": int(main_risk),
                        "sensitivity_at_risk": int(sensitivity_risk),
                        **feature_values,
                    }
                    for name, (_, _, label_column) in LABELS.items():
                        result = outputs[name]
                        prefix = "main" if name == "main" else "sensitivity"
                        hit_ts = (
                            int(ts[result.first_hit_index])
                            if result.first_hit_index is not None
                            else None
                        )
                        if hit_ts is not None and hit_ts <= int(sample_ts[local_index]):
                            first_hit_timestamp_violations += 1
                        output[label_column] = result.value
                        output[f"{prefix}_label_status"] = result.status
                        output[f"{prefix}_observed_minutes"] = result.observed_minutes
                        output[f"{prefix}_expected_minutes"] = result.expected_minutes
                        output[f"{prefix}_first_hit_bar_timestamp_et"] = (
                            et_timestamp(hit_ts) if hit_ts is not None else ""
                        )
                        output[f"{prefix}_first_hit_offset_minutes"] = (
                            result.first_hit_minutes_after_prediction
                            if result.first_hit_minutes_after_prediction is not None
                            else ""
                        )
                        output[f"{prefix}_first_hit_drawdown_from_running_high"] = (
                            1.0 - float(lows[result.first_hit_index]) / rh
                            if result.first_hit_index is not None
                            else ""
                        )
                    writer.writerow(output)
                    if row["is_first_threshold_sample"] == "1":
                        first_writer.writerow(output)
                    count_rows["total"] += 1
                    count_rows[f"split:{split}"] += 1

                if event_groups % 1000 == 0:
                    print(
                        f"Prepared {event_groups:,}/{len(event_map):,} ticker-date groups",
                        flush=True,
                    )

    date_rows = []
    date_event_counts = Counter(day for _, day in group_seen)
    for day, split in sorted(date_split.items()):
        date_rows.append(
            {"trading_date": day, "dataset_split": split, "event_days": date_event_counts[day]}
        )
    with (OUT / "date_split.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trading_date", "dataset_split", "event_days"])
        writer.writeheader()
        writer.writerows(date_rows)

    split_dates = {
        split: [day for day, assigned in date_split.items() if assigned == split]
        for split in ("train", "validation", "test")
    }
    chronological = max(split_dates["train"]) < min(split_dates["validation"]) and max(
        split_dates["validation"]
    ) < min(split_dates["test"])
    summary = {
        "event_days_in_source": len(event_map),
        "event_days_in_output": event_groups,
        "prediction_samples": count_rows["total"],
        "feature_names": list(FEATURES),
        "feature_count": len(FEATURES),
        "feature_missing_counts": dict(feature_missing),
        "forward_labels": {
            LABELS[name][2]: {
                "positive": label_counts[name]["1"],
                "negative": label_counts[name]["0"],
                "unlabeled": label_counts[name]["unlabeled"],
                "excluded_already_crashed": label_counts[name]["excluded"],
                "positive_rate_among_evaluable": label_counts[name]["1"]
                / max(1, label_counts[name]["1"] + label_counts[name]["0"]),
                "status_counts": {
                    key.removeprefix("status:"): value
                    for key, value in label_counts[name].items()
                    if key.startswith("status:")
                },
            }
            for name in LABELS
        },
        "early_warning_groups": {
            scope: {
                "samples_in_risk_group": sum(
                    value for (group, _), value in eval_scope_counts.items() if group == scope
                ),
                "positive": eval_scope_counts[(scope, "1")],
                "negative": eval_scope_counts[(scope, "0")],
                "unlabeled": eval_scope_counts[(scope, "unlabeled")],
                "positive_rate_among_evaluable": eval_scope_counts[(scope, "1")]
                / max(1, eval_scope_counts[(scope, "1")] + eval_scope_counts[(scope, "0")]),
            }
            for scope in ("general", "proactive")
        },
        "split": {
            "policy": (
                "chronological 70/15/15 by event trading date; all tickers on each date share split"
            ),
            "unique_dates": len(date_split),
            "date_counts": {split: len(days) for split, days in split_dates.items()},
            "ticker_date_groups": dict(groups_by_split),
            "sample_counts": dict(samples_by_split),
            "chronological_blocks": chronological,
            "ticker_date_cross_split_violations": 0,
        },
        "quality": {
            "adjusted_rest_cache_files_read": cache_files,
            "compressed_cache_bytes_read": cache_bytes,
            "sample_rest_timestamp_matches": True,
            "prediction_timestamp_equals_completed_bar_end": True,
            "future_labels_exclude_prediction_bar": True,
            "first_hit_at_or_before_feature_bar_timestamp_violations": (
                first_hit_timestamp_violations
            ),
            "same_bar_high_low_order_assumed": False,
            "post_first_hit_rows_excluded_from_risk_set": True,
            "same_bar_order_ambiguous_rows_censored": True,
            "features_use_future_information": False,
            "unlabeled_and_excluded_values_filled": False,
            "rest_requests": 0,
        },
        "feature_exclusions": sorted(FORBIDDEN_FEATURES),
        "evaluation_fields": [
            "general_early_warning_eligible",
            "proactive_early_warning_eligible",
            "current_drawdown_from_running_high",
            "main_first_hit_bar_timestamp_et",
            "main_first_hit_offset_minutes",
            "main_first_hit_drawdown_from_running_high",
            "ticker",
            "trading_date",
            "prediction_time_et",
            "dataset_split",
        ],
        "outputs": {
            "all_samples": str(full_path),
            "first_threshold_samples": str(first_path),
            "date_split": str(OUT / "date_split.csv"),
            "summary": str(summary_path),
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if event_groups != len(event_map):
        raise ValueError(f"Output groups {event_groups} != source groups {len(event_map)}")
    if not chronological or first_hit_timestamp_violations:
        raise AssertionError("Split chronology or forward-label timing validation failed")
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    (REPORT / "feature_manifest.json").write_text(
        json.dumps(
            {
                "features": list(FEATURES),
                "excluded_from_features": sorted(FORBIDDEN_FEATURES),
                "categorical_features": ["premarket_or_regular", "surge_band"],
                "missing_values": "Preserved; no imputation in this preparation step.",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

