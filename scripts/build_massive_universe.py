"""Collect the active stock reference universe; never request price history."""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from surge_crash_detection.collection.providers.massive import MassiveError
from surge_crash_detection.collection.providers.massive_reference import ReferenceClient
from surge_crash_detection.preprocessing.universe import (
    classify_tickers,
    counts,
    exchange_index,
    quality,
    type_index,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs/data/us_equity_universe.toml"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows, columns=None):
    # Only observed source columns; no invented currency/CIK/etc. values.
    columns = columns or sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                else value for key, value in row.items()
            })
    # CSV readback checks string preservation, including leading-zero identifiers.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(rows):
        raise ValueError("CSV row count did not survive export.")
    for original, restored in zip(rows, saved):
        for field in ("ticker", "cik", "composite_figi", "share_class_figi"):
            if field in original and original[field] is not None:
                if str(original[field]) != restored[field]:
                    raise ValueError(f"CSV identifier roundtrip failed: {field}")


def collect(raw, as_of):
    client = ReferenceClient(ROOT)
    manifest = {
        "completed": False, "as_of_date_et": as_of,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "market=stocks, active=true; all security types and exchanges",
        "datasets": {},
    }
    write_json(raw / "manifest.json", manifest)
    requests = [
        ("ticker_types", "/v3/reference/tickers/types", {"asset_class": "stocks", "locale": "us"}),
        ("exchanges", "/v3/reference/exchanges", {"asset_class": "stocks", "locale": "us"}),
        ("tickers", "/v3/reference/tickers", {
            "market": "stocks", "active": "true", "date": as_of,
            "sort": "ticker", "order": "asc", "limit": 1000,
        }),
    ]
    datasets = {}
    try:
        for name, path, params in requests:
            rows, pages = client.fetch_pages(path, params, raw / name)
            datasets[name] = rows
            manifest["datasets"][name] = {
                "endpoint": path, "params": params, "rows": len(rows), "pages": pages
            }
            write_csv(raw / f"{name}.csv", rows)
            write_json(raw / "manifest.json", manifest)
        manifest["request_count"] = client.request_count
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["sha256"] = {
            str(p.relative_to(raw)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(raw.rglob("*")) if p.is_file() and p.name != "manifest.json"
        }
        manifest["completed"] = True
        write_json(raw / "manifest.json", manifest)
    except (MassiveError, ValueError, OSError) as exc:
        manifest["error"] = str(exc)
        manifest["request_count"] = client.request_count
        write_json(raw / "manifest.json", manifest)
        raise
    return datasets, manifest


def load_snapshot(raw):
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("completed") is not True:
        raise ValueError("Refusing to use an incomplete raw snapshot.")
    for relative, digest in manifest["sha256"].items():
        if hashlib.sha256((raw / relative).read_bytes()).hexdigest() != digest:
            raise ValueError("Raw snapshot checksum mismatch.")
    datasets = {}
    for name, entry in manifest["datasets"].items():
        rows = []
        for page in entry["pages"]:
            payload = json.loads((raw / page["file"]).read_text(encoding="utf-8"))
            rows.extend(payload["results"])
        if len(rows) != entry["rows"] or entry["pages"][-1]["has_next"]:
            raise ValueError("Incomplete raw pagination metadata.")
        datasets[name] = rows
    return datasets, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-raw", type=Path, help="Reclassify a complete local snapshot offline"
    )
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_massive_universe"
    out = ROOT / "outputs/experiments" / run_id
    out.mkdir(parents=True)
    raw = args.from_raw.resolve() if args.from_raw else (
        ROOT / "data/raw/massive/reference" / run_id
    )
    try:
        if args.from_raw:
            datasets, manifest = load_snapshot(raw)
        else:
            raw.mkdir(parents=True)
            as_of = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
            datasets, manifest = collect(raw, as_of)
        policy = tomllib.loads(POLICY_PATH.read_text(encoding="utf-8"))
        shutil.copyfile(POLICY_PATH, out / "universe_policy.toml")
        rows = datasets["tickers"]
        # Inventory is calculated before classification; exchanges are not hardcoded.
        inventory = quality(rows)
        audit = classify_tickers(
            rows, datasets["ticker_types"], datasets["exchanges"], policy
        )
        subsets = {
            "common_stock_candidates": [r for r in audit if r["universe_status"] == "include"],
            "adr_pending": [r for r in audit if r["universe_status"] == "pending_adr"],
            "review_required": [r for r in audit if r["universe_status"] == "review"],
            "excluded": [r for r in audit if r["universe_status"] == "exclude"],
        }
        subsets["research_universe_candidates"] = [
            r for r in audit if r["universe_status"] in {"include", "pending_adr"}
        ]
        subsets["adr_inventory"] = [
            r for r in audit if r["universe_is_adr_type"] or r["universe_adr_name_hint"]
        ]
        interim = ROOT / "data/interim/massive/universe" / run_id
        interim.mkdir(parents=True)
        columns = sorted(set().union(*(r.keys() for r in audit)))
        for name, records in {"classification_audit": audit, **subsets}.items():
            write_csv(interim / f"{name}.csv", records, columns)
        definitions = type_index(datasets["ticker_types"])
        type_stats = []
        for code in sorted(set(definitions) | set(inventory["type_counts"])):
            selected = [r for r in audit if (r.get("type") or "(missing)") == code]
            type_stats.append({
                "type": code, "official_description": definitions.get(code, ""),
                "total": len(selected), **{
                    status: sum(r["universe_status"] == status for r in selected)
                    for status in ("include", "pending_adr", "review", "exclude")
                },
            })
        venues = exchange_index(datasets["exchanges"])
        exchange_stats = []
        for mic in inventory["primary_exchange_counts"]:
            selected = [r for r in audit if (r.get("primary_exchange") or "(missing)") == mic]
            exchange_stats.append({
                "primary_exchange": mic,
                "official_name": " | ".join(sorted({r["name"] for r in venues.get(mic, [])})),
                "total": len(selected), **{
                    status: sum(r["universe_status"] == status for r in selected)
                    for status in ("include", "pending_adr", "review", "exclude")
                },
            })
        excluded_counts = counts(subsets["excluded"], "universe_reason")
        review_counts = counts(subsets["review_required"], "universe_reason")
        write_csv(out / "security_type_counts.csv", type_stats)
        write_csv(out / "primary_exchange_counts.csv", exchange_stats)
        write_csv(out / "exclusion_counts.csv", [
            {"reason": key, "count": val} for key, val in excluded_counts.items()
        ], ["reason", "count"])
        problems = []
        if not rows or inventory["missing_tickers"] or inventory["duplicate_ticker_rows"]:
            problems.append("Empty universe or missing/duplicate ticker identifiers")
        if any(r.get("active") is not True or r.get("market") != "stocks" for r in rows):
            problems.append("API response violates requested market/active scope")
        if sum(len(subsets[n]) for n in (
            "common_stock_candidates", "adr_pending", "review_required", "excluded"
        )) != len(rows):
            problems.append("Classification partition count mismatch")
        official_adr = [r for r in audit if r["universe_is_adr_type"]]
        report = {
            "status": "FAIL" if problems else "PASS",
            "research_selection_finalized": False,
            "as_of_date_et": manifest["as_of_date_et"],
            "raw_directory": str(raw), "interim_directory": str(interim),
            "output_directory": str(out),
            "policy_version": policy["version"],
            "collection_request_count": manifest["request_count"],
            "ticker_pages": len(manifest["datasets"]["tickers"]["pages"]),
            "pagination_complete": manifest["completed"],
            "raw": inventory,
            "subset_counts": {name: len(records) for name, records in subsets.items()},
            "candidate_quality": quality(subsets["research_universe_candidates"]),
            "exclusion_counts": excluded_counts,
            "review_counts": review_counts,
            "security_type_statistics": type_stats,
            "primary_exchange_statistics": exchange_stats,
            "adr": {
                "official_type_count": len(official_adr),
                "official_type_counts": counts(official_adr, "type"),
                "name_hint_only_count": sum(
                    r["universe_adr_identification"] == "name_hint_only" for r in audit
                ),
                "method": "Official ADRC/ADRP/ADRW/ADRR types; names are hints only, "
                          "never used as an inclusion/exclusion rule.",
            },
            "issues": problems,
            "csv_identifier_roundtrip": True,
            "unmatched_exchange_mics": [
                mic for mic in inventory["primary_exchange_counts"] if mic not in venues
            ],
            "unrecognized_type_codes": [
                code for code in inventory["type_counts"] if code not in definitions
            ],
            "notes": [
                "Current survivors only; not a historical point-in-time universe.",
                "Stocks market only; OTC market is outside this request.",
                "Rows count listed securities/share classes, not distinct companies.",
                "All original response fields are retained; universe_* fields are derived.",
                "PASS verifies transport and integrity, not final research eligibility.",
            ],
        }
        write_json(out / "validation.json", report)
        # Readable compact summary; full field missingness is in validation.json.
        print(json.dumps({
            key: val for key, val in report.items()
            if key not in {"raw", "candidate_quality", "notes"}
        }, indent=2, ensure_ascii=False))
        print(f"Validation report: {out / 'validation.json'}")
        return 1 if problems else 0
    except (MassiveError, ValueError, OSError) as exc:
        write_json(out / "error.json", {"error": str(exc), "raw_directory": str(raw)})
        print(str(exc), file=sys.stderr)
        print(f"Incomplete run; see {out / 'error.json'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
