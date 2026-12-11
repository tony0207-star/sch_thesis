"""Build fixed crash labels from cached, adjusted REST one-minute aggregates."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVENTS = ROOT / "data/interim/massive/flat_screening_20241007_20261002/surge_events.csv"
CACHE = ROOT / "data/raw/massive/flat_screening_rest/minutes"
OUT = ROOT / "data/interim/massive/crash_labels_20241007_20261002"
EXPERIMENT = ROOT / "outputs/experiments/crash_labeling_20261006"
ET = "America/New_York"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def label_window(timestamps: np.ndarray, lows: np.ndarray, peak_ts: int,
                 close_ts: int, peak: float, minutes: int, threshold: float) -> dict:
    nominal_end = peak_ts + minutes * 60_000
    truncated = nominal_end > close_ts
    end_ts = min(nominal_end, close_ts)
    # The peak minute is excluded. REST bars are minute-start timestamps;
    # no bar beginning at/after 16:00 ET belongs to the observable session.
    selected = (timestamps > peak_ts) & (timestamps <= end_ts) & (timestamps < close_ts)
    count = int(selected.sum())
    if count == 0:
        return {
            "max_drawdown": "", "future_low": "", "crash": "",
            "available_minutes": 0, "truncated": truncated,
            "status": "insufficient_no_post_peak_bar",
        }
    future_low = float(lows[selected].min())
    drawdown = max(0.0, 1.0 - future_low / peak)
    return {
        "max_drawdown": drawdown,
        "future_low": future_low,
        "crash": int(drawdown >= threshold),
        "available_minutes": count,
        "truncated": truncated,
        "status": "observed_truncated_at_close" if truncated else "observed",
    }


def main() -> None:
    source = read_csv(EVENTS)
    exploration = read_csv(ROOT / "outputs/experiments/crash_label_exploration_20261005/event_drawdowns.csv")
    if not source or len(exploration) != len(source):
        raise ValueError(f"Unexpected event counts: source={len(source)}, exploration={len(exploration)}")
    exp_by_key = {(r["ticker"], r["date"]): r for r in exploration}
    if len(exp_by_key) != len(exploration):
        raise ValueError("Duplicate ticker/date in prior exploration results")

    rows: list[dict] = []
    cache_bytes = 0
    for i, event in enumerate(source, 1):
        ticker, day = event["ticker"], event["date"]
        path = CACHE / f"{ticker}_{day}_adjusted_true.json.gz"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing/empty adjusted REST cache: {ticker} {day}")
        cache_bytes += path.stat().st_size
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("status") not in {"OK", "DELAYED"} or payload.get("adjusted") is not True:
            raise ValueError(f"Invalid adjusted REST response: {ticker} {day}")
        bars = payload.get("results") or []
        ts = np.asarray([int(b["t"]) for b in bars], dtype=np.int64)
        if len(ts) == 0 or len(set(ts.tolist())) != len(ts):
            raise ValueError(f"Empty bars or duplicate timestamps: {ticker} {day}")
        order = np.argsort(ts)
        ts = ts[order]
        highs = np.asarray([float(b["h"]) for b in bars], dtype=np.float64)[order]
        lows = np.asarray([float(b["l"]) for b in bars], dtype=np.float64)[order]
        et = pd.to_datetime(ts, unit="ms", utc=True).tz_convert(ET)
        et_days = {v.strftime("%Y-%m-%d") for v in et}
        if et_days != {day}:
            raise ValueError(f"ET date mismatch {ticker} {day}: {sorted(et_days)}")
        minute_of_day = np.asarray([v.hour * 60 + v.minute for v in et])
        session_mask = (minute_of_day >= 240) & (minute_of_day < 960)
        ix = np.flatnonzero(session_mask)
        if not len(ix):
            raise ValueError(f"No 04:00-16:00 bars for {ticker} {day}")
        max_high = float(highs[ix].max())
        peak_idx = int(ix[np.flatnonzero(highs[ix] == max_high)[0]])
        peak_ts, peak = int(ts[peak_idx]), float(highs[peak_idx])
        expected_peak = float(event["rest_high_adjusted"])
        if abs(peak - expected_peak) > max(1e-8, abs(expected_peak) * 1e-8):
            raise ValueError(f"Peak mismatch against screening for {ticker} {day}")
        old = exp_by_key[(ticker, day)]
        if abs(peak - float(old["peak_price_adjusted"])) > max(1e-8, peak * 1e-8):
            raise ValueError(f"Peak mismatch against exploration for {ticker} {day}")
        peak_et = et[peak_idx]
        close_ts = int(pd.Timestamp(f"{day} 16:00", tz=ET).value // 1_000_000)
        main = label_window(ts, lows, peak_ts, close_ts, peak, 10, 0.30)
        sensitivity = label_window(ts, lows, peak_ts, close_ts, peak, 5, 0.20)
        rows.append({
            "ticker": ticker,
            "trading_date": day,
            "security_type": event.get("security_type", ""),
            "surge_return": event.get("surge_return", ""),
            "surge_bucket": event["surge_bucket"],
            "peak_session": "premarket" if peak_et.hour * 60 + peak_et.minute < 570 else "regular",
            "peak_timestamp_et": peak_et.isoformat(),
            "peak_price": peak,
            "future_low_5m": sensitivity["future_low"],
            "max_drawdown_5m": sensitivity["max_drawdown"],
            "crash_sensitivity": sensitivity["crash"],
            "available_minutes_5m": sensitivity["available_minutes"],
            "observation_truncated_5m": sensitivity["truncated"],
            "window_status_5m": sensitivity["status"],
            "future_low_10m": main["future_low"],
            "max_drawdown_10m": main["max_drawdown"],
            "crash_main": main["crash"],
            "available_minutes_10m": main["available_minutes"],
            "observation_truncated_10m": main["truncated"],
            "window_status_10m": main["status"],
            "observation_truncated": bool(main["truncated"] or sensitivity["truncated"]),
        })
        if i % 1000 == 0:
            print(f"Processed {i}/{len(source)} events", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    out_file = OUT / "crash_labeled_events.csv"
    with out_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def summary(subset: list[dict], label_key: str) -> dict:
        valid = [r for r in subset if r[label_key] != ""]
        positives = sum(int(r[label_key]) for r in valid)
        return {"n_total": len(subset), "n_evaluable": len(valid), "n_positive": positives,
                "n_negative": len(valid) - positives,
                "positive_rate": positives / len(valid) if valid else None,
                "insufficient": len(subset) - len(valid)}

    grouped = []
    for dimension, values in (("peak_session", ("premarket", "regular")),
                              ("surge_bucket", ("50-100%", "100-200%", "200%+"))):
        for value in values:
            subset = [r for r in rows if r[dimension] == value]
            grouped.append({"dimension": dimension, "group": value,
                            "crash_main": summary(subset, "crash_main"),
                            "crash_sensitivity": summary(subset, "crash_sensitivity")})
    complete = [r for r in rows if r["crash_main"] != "" and r["crash_sensitivity"] != ""]
    differing = sum(int(r["crash_main"]) != int(r["crash_sensitivity"]) for r in complete)
    both_positive = sum(int(r["crash_main"]) == 1 and int(r["crash_sensitivity"]) == 1 for r in complete)
    truncated = sum(bool(r["observation_truncated"]) for r in rows)
    insufficient = sum(r["crash_main"] == "" or r["crash_sensitivity"] == "" for r in rows)
    result = {
        "source_events": len(source), "labeled_events": len(rows),
        "unique_tickers": len({r["ticker"] for r in rows}),
        "crash_main": summary(rows, "crash_main"),
        "crash_sensitivity": summary(rows, "crash_sensitivity"),
        "both_positive": both_positive,
        "both_evaluable": len(complete),
        "different_labels": differing,
        "different_label_rate_of_both_evaluable": differing / len(complete) if complete else None,
        "truncated_events": truncated,
        "insufficient_either_label_events": insufficient,
        "insufficient_main": sum(r["crash_main"] == "" for r in rows),
        "insufficient_sensitivity": sum(r["crash_sensitivity"] == "" for r in rows),
        "grouped_rates": grouped,
        "cached_rest_files_read": len(rows),
        "cached_rest_compressed_bytes_read": cache_bytes,
        "timestamp_basis": "REST Unix epoch milliseconds converted UTC -> America/New_York",
        "label_rule": "strictly after peak-minute timestamp; minimum low through min(peak+window, 16:00 ET); no interpolation",
        "generated_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    with (EXPERIMENT / "label_summary.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with (EXPERIMENT / "label_group_rates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "group", "label", "total", "evaluable", "positive", "negative", "positive_rate", "insufficient"])
        for g in grouped:
            for label in ("crash_main", "crash_sensitivity"):
                s = g[label]
                w.writerow([g["dimension"], g["group"], label, s["n_total"], s["n_evaluable"], s["n_positive"], s["n_negative"], s["positive_rate"], s["insufficient"]])
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Result: {out_file}")


if __name__ == "__main__":
    main()
