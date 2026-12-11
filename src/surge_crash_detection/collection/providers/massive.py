"""One-day AAPL minute aggregate probe using Massive's official REST endpoint."""

import json
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import dotenv_values

BASE_URL = "https://api.massive.com"


class MassiveError(RuntimeError):
    """A safe-to-display error without credentials or request headers."""


class NoRedirect(HTTPRedirectHandler):
    """Do not forward authentication to a redirected destination."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_api_key(project_root: Path) -> str:
    """Read only the project's .env; never print or mutate its contents."""
    key = dotenv_values(
        project_root / ".env", encoding="utf-8-sig", interpolate=False
    ).get("MASSIVE_API_KEY")
    if not key or not key.strip():
        raise MassiveError("Project .env must contain a nonempty MASSIVE_API_KEY.")
    key = key.strip()
    if any(char.isspace() for char in key):
        raise MassiveError("MASSIVE_API_KEY contains unexpected whitespace.")
    return key


def endpoint(day: date) -> str:
    return (
        f"{BASE_URL}/v2/aggs/ticker/AAPL/range/1/minute/{day}/{day}"
        "?adjusted=true&sort=asc&limit=50000"
    )


def fetch_aapl_day(day: date, project_root: Path) -> tuple[dict, bytes]:
    """Make exactly one request; never retry entitlement errors or change providers."""
    key = read_api_key(project_root)
    request = Request(
        endpoint(day),
        headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=60) as response:
            body = response.read()
    except HTTPError as exc:
        # Preserve server error wording, but defensively redact the actual key.
        detail = exc.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        raise MassiveError(f"Massive HTTP {exc.code}: {detail}") from None
    except (URLError, TimeoutError, OSError) as exc:
        detail = str(exc).replace(key, "[REDACTED]")
        raise MassiveError(f"Massive network failure: {detail}") from None
    # Usually identical to the received bytes; redact credentials if ever echoed.
    body = body.replace(key.encode("utf-8"), b"[REDACTED]")
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        raise MassiveError("Massive returned a non-JSON response.") from None
    if not isinstance(payload, dict):
        raise MassiveError("Massive returned an unexpected JSON structure.")
    if payload.get("status") not in {"OK", "DELAYED"}:
        raise MassiveError(
            "Massive API error: " + json.dumps(payload, ensure_ascii=True)
        )
    return payload, body
