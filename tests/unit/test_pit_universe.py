"""Point-in-time membership and reference-boundary tests, no API calls."""

from surge_crash_detection.preprocessing.pit_universe import (
    build_candidates,
    session_screening_status,
)


def row(ticker, security_type="CS", active=True, **extra):
    return {"ticker": ticker, "name": ticker, "type": security_type,
            "market": "stocks", "locale": "us", "active": active,
            "primary_exchange": "XNAS", **extra}


def test_boundary_snapshots_do_not_certify_daily_membership():
    candidates, review, _, counts = build_candidates(
        [row("KEEP"), row("GONE")], [row("KEEP"), row("IPO")],
        [row("GONE", active=False, delisted_utc="2025-04-04T00:00:00Z")],
        "2024-10-07", "2026-10-02")
    by_ticker = {r["ticker"]: r for r in candidates}
    assert len(candidates) == 3 and not review
    assert counts["increase_over_current_active"] == 1
    assert all(not r["collection_enabled"] and not r["daily_membership_verified"]
               for r in candidates)
    assert by_ticker["IPO"]["needs_start_date_resolution"]
    assert by_ticker["GONE"]["needs_end_date_resolution"]
    assert by_ticker["GONE"]["collection_end_date"] is None


def test_old_delisting_excluded_and_unknown_kept_for_review():
    candidates, review, _, counts = build_candidates(
        [], [], [row("OLD", active=False, delisted_utc="2023-05-01T00:00:00Z"),
                 row("UNKNOWN", active=False)], "2024-10-07", "2026-10-02")
    assert not candidates and len(review) == 1
    assert counts["inactive_recent_cs_candidate"] == 0


def test_daily_membership_respects_security_type_and_ipo_baseline():
    active = row("IPO")
    assert session_screening_status("IPO", [], None) == "membership_unverified_no_reference"
    assert session_screening_status("IPO", [active], 10) == "membership_interval_unverified"
    assert session_screening_status("IPO", [active], None, True) == (
        "missing_previous_session_close"
    )
    assert session_screening_status("IPO", [active], 10, True) == (
        "previous_session_identity_unverified"
    )
    assert session_screening_status("IPO", [active], 10, True, True) == "eligible_for_screening"
    assert session_screening_status("FUND", [row("FUND", security_type="ETF")], 10) == (
        "outside_research_scope_on_date"
    )
    assert session_screening_status("IPO", [active, active], 10) == (
        "review_duplicate_symbol_on_date"
    )


def test_active_reference_before_ipo_does_not_certify_trading():
    pre_ipo_reference = row("EXAMPLE")
    assert session_screening_status("EXAMPLE", [pre_ipo_reference], 40) == (
        "membership_interval_unverified"
    )
