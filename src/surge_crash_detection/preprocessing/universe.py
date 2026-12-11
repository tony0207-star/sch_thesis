"""Auditable security classification using official codes, not ticker suffixes."""

import re
from collections import Counter

ADR_CODES = {"ADRC", "ADRP", "ADRW", "ADRR"}
ADR_NAME_HINT = re.compile(
    r"\b(?:ADR|ADRs|ADS|ADSs)\b|American Depos[io]tary (?:Shares?|Receipts?)",
    re.IGNORECASE,
)


def type_index(definitions):
    result = {}
    for item in definitions:
        if item.get("asset_class") == "stocks" and item.get("locale") == "us":
            code = item["code"]
            if code in result:
                raise ValueError("Duplicate official security type definitions.")
            result[code] = item["description"]
    if not result:
        raise ValueError("Official US stock type definitions are empty.")
    return result


def exchange_index(exchanges):
    """Join exact MIC only; never substitute an operating MIC for a listing MIC."""
    result = {}
    for exchange in exchanges:
        if (exchange.get("asset_class") == "stocks" and exchange.get("locale") == "us"
                and exchange.get("mic")):
            result.setdefault(exchange["mic"], []).append(exchange)
    return result


def classify_tickers(tickers, definitions, exchanges, policy):
    types = type_index(definitions)
    venues = exchange_index(exchanges)
    result = []
    for ticker in tickers:
        code = ticker.get("type")
        description = types.get(code, "")
        rule = policy["types"].get(code, {})
        verified = bool(description) and description == rule.get("description")
        matches = venues.get(ticker.get("primary_exchange"), [])
        exchange_ok = any(item.get("type") == "exchange" for item in matches)
        official_adr = code in ADR_CODES and verified
        hint = bool(ADR_NAME_HINT.search(ticker.get("name") or ""))
        if not ticker.get("ticker") or not str(ticker["ticker"]).strip():
            status, reason = "review", "missing_ticker"
        elif ticker.get("market") != "stocks" or ticker.get("locale") != "us":
            status, reason = "exclude", "outside_us_stocks"
        elif ticker.get("active") is not True:
            status, reason = "exclude", "not_active"
        elif not verified:
            status, reason = "review", "missing_unknown_or_changed_type"
        elif rule["decision"] == "exclude":
            status, reason = "exclude", f"security_type_{code}"
        elif not exchange_ok:
            status, reason = "review", "missing_or_unverified_listing_exchange"
        elif rule["decision"] == "include":
            status, reason = "include", "common_stock"
        elif rule["decision"] == "pending_adr":
            status, reason = "pending_adr", "adr_inclusion_undecided"
        else:
            status, reason = "review", f"security_type_{code}_needs_decision"
        result.append({
            **ticker,
            "universe_type_description": description,
            "universe_definition_verified": verified,
            "universe_exchange_name": " | ".join(sorted({
                item.get("name", "") for item in matches
            })),
            "universe_exchange_verified": exchange_ok,
            "universe_is_adr_type": official_adr,
            "universe_adr_name_hint": hint,
            "universe_adr_identification": (
                "official_type" if official_adr else "name_hint_only" if hint else "none"
            ),
            "universe_status": status,
            "universe_reason": reason,
        })
    return result


def counts(rows, field):
    return dict(sorted(Counter(
        str(row.get(field)) if row.get(field) not in (None, "") else "(missing)"
        for row in rows
    ).items()))


def quality(rows):
    tickers = [row.get("ticker") for row in rows]
    present = [t for t in tickers if isinstance(t, str) and t.strip()]
    return {
        "rows": len(rows),
        "missing_tickers": len(rows) - len(present),
        "duplicate_ticker_rows": len(present) - len(set(present)),
        "duplicate_tickers": sorted(t for t, n in Counter(present).items() if n > 1),
        "type_counts": counts(rows, "type"),
        "primary_exchange_counts": counts(rows, "primary_exchange"),
        "market_counts": counts(rows, "market"),
        "locale_counts": counts(rows, "locale"),
        "active_counts": counts(rows, "active"),
        "missing_by_column": {
            col: sum(row.get(col) in (None, "") for row in rows)
            for col in sorted(set().union(*(row.keys() for row in rows)))
        },
    }
