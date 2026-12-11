"""Rate-limited reference requests with authenticated, validated pagination."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, build_opener

from .massive import BASE_URL, MassiveError, NoRedirect, read_api_key


def safe_reference_url(url: str, expected_path: str) -> str:
    """Only send credentials to the official host and the original endpoint."""
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "api.massive.com"
        or parsed.path != expected_path
        or parsed.fragment
    ):
        raise MassiveError("Unsafe or unexpected reference pagination URL.")
    query = [(key, val) for key, val in parse_qsl(parsed.query, keep_blank_values=True)
             if key.lower() != "apikey"]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ""))


class ReferenceClient:
    """No automatic retry or entitlement workaround; 13s between request starts."""

    def __init__(self, root: Path):
        self._key = read_api_key(root)
        self._last_start = None
        self.request_count = 0

    def get(self, url: str, expected_path: str, results_type: type = list) -> tuple[dict, bytes]:
        url = safe_reference_url(url, expected_path)
        if self._last_start is not None:
            time.sleep(max(0, 13 - (time.monotonic() - self._last_start)))
        self._last_start = time.monotonic()
        self.request_count += 1
        request = Request(url, headers={
            "Authorization": f"Bearer {self._key}", "Accept": "application/json"
        })
        try:
            with build_opener(NoRedirect).open(request, timeout=60) as response:
                body = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MassiveError(
                f"Massive HTTP {exc.code}: {detail.replace(self._key, '[REDACTED]')}"
            ) from None
        except (URLError, TimeoutError, OSError) as exc:
            raise MassiveError(
                f"Massive network failure: {str(exc).replace(self._key, '[REDACTED]')}"
            ) from None
        body = body.replace(self._key.encode(), b"[REDACTED]")
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            raise MassiveError("Massive returned a non-JSON reference response.") from None
        if not isinstance(payload, dict) or payload.get("status") != "OK":
            raise MassiveError("Massive API error: " + json.dumps(payload, ensure_ascii=True))
        if not isinstance(payload.get("results"), results_type):
            expected = "list" if results_type is list else "object"
            raise MassiveError(f"Massive reference response does not contain a results {expected}.")
        return payload, body

    def fetch_pages(self, path: str, params: dict, folder: Path) -> tuple[list, list]:
        """Save every page before continuing; fail closed on incomplete traversal."""
        folder.mkdir(parents=True, exist_ok=True)
        url = BASE_URL + path + "?" + urlencode(params)
        visited, records, pages = set(), [], []
        while url:
            url = safe_reference_url(url, path)
            if url in visited:
                raise MassiveError("Repeated pagination cursor; collection is incomplete.")
            visited.add(url)
            payload, body = self.get(url, path)
            page_file = folder / f"page_{len(pages) + 1:04d}.json"
            with page_file.open("xb") as handle:
                handle.write(body)
            results = payload["results"]
            if "count" in payload and payload["count"] != len(results):
                raise MassiveError("Reference page count differs from actual results.")
            if not results and payload.get("next_url"):
                raise MassiveError("Empty reference page with a continuation cursor.")
            if not all(isinstance(row, dict) for row in results):
                raise MassiveError("Invalid reference record structure.")
            pages.append({
                "file": str(page_file.relative_to(folder.parent)),
                "rows": len(results),
                "request_id": payload.get("request_id"),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "has_next": bool(payload.get("next_url")),
            })
            records.extend(results)
            print(f"{folder.name}: page {len(pages)}, rows {len(results)}, "
                  f"total {len(records)}", flush=True)
            url = payload.get("next_url")
        return records, pages
