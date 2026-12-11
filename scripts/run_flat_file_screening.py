"""Screen locally licensed minute bars and verify split-adjusted threshold crossings."""

import argparse

import csv

import gzip

import hashlib

import json

import shutil

import sys

import time

from concurrent.futures import ThreadPoolExecutor, as_completed

from decimal import Decimal

from pathlib import Path

from urllib.parse import parse_qsl, urlsplit

import pandas as pd

import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]

from surge_crash_detection.collection.providers.massive_flat_files import (  # noqa: E402
    digest,
    download_day,
)

from surge_crash_detection.collection.providers.massive_starter import StarterCache  # noqa: E402

from surge_crash_detection.event_detection.flat_screening import (  # noqa: E402
    SplitIndex,
    bucket,
    close_on_day_basis,
    day_highs,
    near_boundary,
)

OUT = ROOT / "outputs/experiments/flat_screening_20241007_20261002"

def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

def split_snapshot(client):
    path = OUT / "split_snapshot.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = {
        "execution_date.gt": "2024-10-04",
        "execution_date.lte": "2026-10-02",
        "limit": 5000,
        "sort": "execution_date.asc",
    }
    endpoint = "/stocks/v1/splits"
    rows, seen = [], set()
    for page in range(100):
        payload = client.get(endpoint, params, f"splits/research_page_{page:03d}")
        rows.extend(payload.get("results", []))
        next_url = payload.get("next_url")
        if not next_url:
            atomic_json(path, rows)
            return rows
        parsed = urlsplit(next_url)
        if parsed.netloc != "api.massive.com" or parsed.path != endpoint or next_url in seen:
            raise ValueError("Invalid/repeated split pagination")
        seen.add(next_url)
        params = {k: v for k, v in parse_qsl(parsed.query) if k.lower() != "apikey"}
    raise ValueError("Unbounded split pagination")

def rest_high(rows, day):
    start = pd.Timestamp(day + " 04:00", tz="America/New_York").value // 1_000_000
    end = pd.Timestamp(day + " 16:00", tz="America/New_York").value // 1_000_000
    if len({r["t"] for r in rows}) != len(rows):
        raise ValueError("Duplicate REST timestamp")
    highs = [Decimal(str(r["h"])) for r in rows if start <= r["t"] < end]
    return max(highs) if highs else None

def safe_download(day):
    for attempt in range(3):
        try:
            return download_day(ROOT, day)
        except Exception as exc:
            code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
            if isinstance(exc, ValueError) or code in {
                "AccessDenied",
                "NoSuchKey",
                "InvalidAccessKeyId",
            }:
                raise
            if attempt == 2:
                raise RuntimeError(f"Download failed: {type(exc).__name__} {code}") from None
            time.sleep(2 ** (attempt + 2))

def screen_day(day, previous, universe, index, client, policy):
    checkpoint = OUT / "days" / f"{day}.json.gz"
    if shutil.disk_usage(ROOT).free < 2_000_000_000:
        raise RuntimeError("Less than 2 GB free disk; paused before further downloads")
    path, meta = safe_download(day)
    if checkpoint.exists():
        with gzip.open(checkpoint, "rt", encoding="utf-8") as stream:
            result = json.load(stream)
        if result["policy_sha256"] != policy or result["flat_sha256"] != meta["sha256"]:
            raise ValueError("Checkpoint inputs changed; refusing stale screening")
        return result
    eligible = universe[
        (universe.effective_start_date <= day) & (universe.effective_end_date >= day)
    ]
    highs, quality = day_highs(path, day, set(eligible.ticker))
    prior = previous[day]
    closes = client.daily(prior)
    events, exceptions, reviews, split_audit = [], [], [], []
    adjusted_closes = None
    for row in eligible.itertuples(index=False):
        ticker = row.ticker
        record = {
            "ticker": ticker,
            "date": day,
            "previous_trading_date": prior,
            "security_type": row.security_type,
        }
        if (
            ticker not in closes
            or closes[ticker].get("c", 0) <= 0
            or (row.effective_start_date > "2024-10-07" and prior < row.effective_start_date)
        ):
            exceptions.append(
                {
                    **record,
                    "status": "no_previous_close",
                    "detail": "missing_previous_session_or_before_effective_start",
                }
            )
            continue
        if ticker not in highs:
            exceptions.append({**record, "status": "no_04_16_bar", "detail": "cause_unconfirmed"})
            continue
        raw_close = closes[ticker]["c"]
        factor = index.factor(ticker, prior, day)
        close = close_on_day_basis(raw_close, factor)
        high = Decimal(str(highs[ticker]))
        estimate = high / close - 1
        record.update(
            {
                "max_high_04_16_raw": str(high),
                "previous_close_raw": str(raw_close),
                "split_factor": str(factor),
                "previous_close_day_basis": str(close),
                "surge_return_flat": str(estimate),
                "surge_return": str(estimate),
                "classification_source": "flat_day_share_basis",
            }
        )
        if factor != 1:
            split_audit.append(
                {
                    **record,
                    "split_ids": "|".join(r["id"] for r in index.between(ticker, prior, day)),
                }
            )
        # Validate all preliminary positives as well as split days and threshold neighborhoods.
        if (
            estimate >= Decimal("0.5")
            or factor != 1
            or near_boundary(high, close, raw_close, factor)
        ):
            if adjusted_closes is None:
                adjusted_closes = client.daily(prior, adjusted=True)
            rest_close = adjusted_closes.get(ticker, {}).get("c")
            adjusted_high = rest_high(client.minutes(ticker, day), day)
            if not rest_close or adjusted_high is None:
                exceptions.append(
                    {
                        **record,
                        "status": "rest_recheck_unresolved",
                        "detail": "missing_adjusted_previous_close_or_minute_high",
                    }
                )
                reviews.append({**record, "status": "unresolved"})
                continue
            rest_return = adjusted_high / Decimal(str(rest_close)) - 1
            record.update(
                {
                    "rest_high_adjusted": str(adjusted_high),
                    "rest_previous_close_adjusted": str(rest_close),
                    "surge_return": str(rest_return),
                    "classification_source": "rest_adjusted",
                    "flat_rest_return_difference": str(rest_return - estimate),
                }
            )
            reviews.append(
                {
                    **record,
                    "status": "verified",
                    "decision_changed": (rest_return >= Decimal("0.5"))
                    != (estimate >= Decimal("0.5")),
                }
            )
            estimate = rest_return
        if estimate >= Decimal("0.5"):
            events.append({**record, "surge_bucket": bucket(estimate)})
    result = {
        "date": day,
        "policy_sha256": policy,
        "flat_sha256": meta["sha256"],
        "compressed_bytes": meta["compressed_bytes"],
        "quality": quality,
        "eligible_tickers": len(eligible),
        "events": events,
        "exceptions": exceptions,
        "rest_reviews": reviews,
        "split_audit": split_audit,
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump(result, stream)
    temporary.replace(checkpoint)
    return result
