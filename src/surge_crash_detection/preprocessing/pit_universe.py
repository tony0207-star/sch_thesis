"""Audit historical reference snapshots without asserting unobserved trading dates."""

from collections import Counter, defaultdict
from datetime import date

INCLUDED_TYPES = frozenset({"CS", "ADRC"})


def index_unique(rows, label):
    indexed = {}
    for row in rows:
        ticker = row.get("ticker")
        if not ticker or ticker in indexed:
            raise ValueError(f"Missing or duplicate ticker in {label}")
        indexed[ticker] = row
    return indexed


def build_candidates(start_rows, end_active_rows, end_inactive_rows, start, end):
    start_ix = index_unique(start_rows, "start_active")
    end_ix = index_unique(end_active_rows, "end_active")
    inactive_ix = index_unique(end_inactive_rows, "end_inactive")
    for label, rows, expected_active in (("start", start_rows, True),
                                         ("end", end_active_rows, True),
                                         ("inactive", end_inactive_rows, False)):
        if any(r.get("type") not in INCLUDED_TYPES or r.get("market") != "stocks"
               or r.get("locale") != "us" or r.get("active") is not expected_active
               for r in rows):
            raise ValueError(f"Wrong scope in {label}")
    recent = {}
    review_missing_date = []
    for ticker, row in inactive_ix.items():
        raw = row.get("delisted_utc")
        if not raw:
            if ticker not in start_ix and ticker not in end_ix:
                review_missing_date.append(row)
            continue
        try:
            stamp = date.fromisoformat(raw[:10])
        except ValueError as exc:
            raise ValueError("Invalid delisted_utc") from exc
        if stamp > date.fromisoformat(end):
            raise ValueError("Future delisting in end-date inactive snapshot")
        if stamp >= date.fromisoformat(start):
            recent[ticker] = row
    tickers = sorted(set(start_ix) | set(end_ix) | set(recent))
    candidates = []
    for ticker in tickers:
        before, after, inactive = (ix.get(ticker) for ix in (start_ix, end_ix, inactive_ix))
        row = after or recent.get(ticker) or before
        observed = [r for r in (before, after, inactive) if r]
        meta_changes = []
        for key in ("type", "primary_exchange", "cik", "composite_figi", "share_class_figi"):
            if len({r[key] for r in observed if r.get(key)}) > 1:
                meta_changes.append(key)
        name_changes = len({r["name"] for r in observed if r.get("name")}) > 1
        candidates.append({
            "ticker": ticker, "name": row.get("name"), "security_type": row.get("type"),
            "primary_exchange": row.get("primary_exchange"), "cik": row.get("cik"),
            "composite_figi": row.get("composite_figi"),
            "share_class_figi": row.get("share_class_figi"),
            "active_at_start": before is not None,
            "active_at_end": after is not None,
            "inactive_record_at_end": inactive is not None,
            "delisted_utc": inactive.get("delisted_utc") if inactive else None,
            "list_date": None,  # Not returned by All Tickers.
            "first_reference_active_observation": start if before else end if after else None,
            "last_reference_active_observation": end if after else start if before else None,
            "first_price_observed": None,
            "last_price_observed": None,
            "research_start": start, "research_end": end,
            "start_date_upper_bound": start if before else end if after else None,
            "end_date_lower_bound": end if after else start if before else None,
            "collection_start_date": None, "collection_end_date": None,
            "daily_membership_verified": False, "collection_enabled": False,
            "needs_start_date_resolution": before is None,
            "needs_end_date_resolution": after is None,
            "metadata_conflict_fields": ";".join(meta_changes),
            "name_change_observed": name_changes,
            "source_start_active": before is not None,
            "source_end_active": after is not None,
            "source_end_inactive_recent": ticker in recent,
            "source_end_inactive_missing_delisted_utc": bool(
                inactive and not inactive.get("delisted_utc")),
            "status": (
                "active_at_both_boundaries" if before and after else
                "active_at_start_only" if before else
                "active_at_end_only" if after else
                "inactive_with_period_delisting_candidate"),
        })
    by_ticker = {r["ticker"]: r for r in candidates}
    if len(by_ticker) != len(candidates):
        raise ValueError("Candidate ticker duplication")
    if any(r["security_type"] not in INCLUDED_TYPES for r in candidates):
        raise ValueError("Excluded security type leaked into candidate list")
    if any(ticker in end_ix for ticker in recent):
        raise ValueError("Same symbol simultaneously active and inactive on end date")
    identities = defaultdict(list)
    for row in candidates:
        for field in ("share_class_figi", "composite_figi", "cik"):
            if row[field]:
                identities[(field, row[field])].append(row["ticker"])
    identity_links = [
        {"identifier": field, "value": value, "tickers": ";".join(sorted(set(names))),
         "ticker_count": len(set(names))}
        for (field, value), names in identities.items() if len(set(names)) > 1
    ]
    identity_links.sort(key=lambda r: (r["identifier"], r["value"]))
    counts = {"current_active_cs": sum(r["type"] == "CS" for r in end_active_rows),
              "current_active_adrc": sum(r["type"] == "ADRC" for r in end_active_rows),
              "start_active_cs": sum(r["type"] == "CS" for r in start_rows),
              "start_active_adrc": sum(r["type"] == "ADRC" for r in start_rows),
              "inactive_recent_cs_candidate": sum(r["type"] == "CS" for r in recent.values()),
              "inactive_recent_adrc_candidate": sum(r["type"] == "ADRC" for r in recent.values()),
              "inactive_recent_not_current": len(set(recent) - set(end_ix)),
              "start_only_without_recent_delisting": len(set(start_ix) - set(end_ix) - set(recent)),
              "inactive_missing_delisting_date_review": len(review_missing_date),
              "new_or_renamed_after_start_candidates": sum(t not in start_ix for t in tickers),
              "current_active_not_at_start": len(set(end_ix) - set(start_ix)),
              "candidate_unique_tickers": len(candidates),
              "candidate_cs_tickers": sum(r["security_type"] == "CS" for r in candidates),
              "candidate_adrc_tickers": sum(r["security_type"] == "ADRC" for r in candidates),
              "increase_over_current_active": len(candidates) - len(end_ix),
              "metadata_conflict_tickers": sum(
                  bool(r["metadata_conflict_fields"]) for r in candidates),
              "name_change_tickers": sum(r["name_change_observed"] for r in candidates),
              "candidate_statuses": dict(Counter(r["status"] for r in candidates))}
    return candidates, review_missing_date, identity_links, counts


def session_screening_status(ticker, day_records, previous_session_close,
                             valid_trading_interval_confirmed=False,
                             previous_close_same_identity=False):
    """Only certify a session with independent listing bounds and a matching baseline."""
    matches = [r for r in day_records if r.get("ticker") == ticker]
    if len(matches) > 1:
        return "review_duplicate_symbol_on_date"
    if not matches:
        return "membership_unverified_no_reference"
    row = matches[0]
    if (row.get("market") != "stocks" or row.get("locale") != "us"
            or row.get("type") not in INCLUDED_TYPES or row.get("active") is not True):
        return "outside_research_scope_on_date"
    if not valid_trading_interval_confirmed:
        return "membership_interval_unverified"
    if previous_session_close is None:
        return "missing_previous_session_close"
    if not previous_close_same_identity:
        return "previous_session_identity_unverified"
    if previous_session_close <= 0:
        return "review_invalid_previous_close"
    return "eligible_for_screening"
