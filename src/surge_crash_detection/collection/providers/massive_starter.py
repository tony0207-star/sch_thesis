"""Bounded Starter REST access, immutable gzip cache, and secret-safe errors."""

import gzip
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from .massive import NoRedirect, read_api_key


class StarterCache:
    def __init__(self, root: Path):
        self.folder = root / "data/raw/massive/flat_screening_rest"
        self.key = read_api_key(root)
        self.lock = threading.Lock()
        self.last = 0.0
        self.requests = 0

    def get(self, endpoint, params, name):
        target = self.folder / (name + ".json.gz")
        meta_path = target.with_suffix(".metadata.json")
        query = urlencode(params)
        url = "https://api.massive.com" + endpoint + "?" + query
        if target.exists():
            with gzip.open(target, "rb") as stream:
                body = stream.read()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["url"] != url or meta["sha256"] != hashlib.sha256(body).hexdigest():
                raise ValueError("REST cache identity/hash mismatch")
            return json.loads(body)
        for attempt in range(4):
            with self.lock:
                time.sleep(max(0, 0.3 - (time.monotonic() - self.last)))
                self.last = time.monotonic()
                self.requests += 1
            request = Request(url, headers={"Authorization": f"Bearer {self.key}"})
            try:
                with build_opener(NoRedirect).open(request, timeout=90) as response:
                    body = response.read().replace(self.key.encode(), b"[REDACTED]")
                payload = json.loads(body)
                if payload.get("status") not in {"OK", "DELAYED"}:
                    raise ValueError("REST response status not OK")
                break
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                    raise RuntimeError(f"Massive HTTP {exc.code}; endpoint {endpoint}") from None
                time.sleep(2 ** (attempt + 2))
            except (URLError, TimeoutError, OSError):
                if attempt == 3:
                    raise RuntimeError("Massive network failure after retries") from None
                time.sleep(2 ** (attempt + 2))
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".tmp")
        with gzip.open(temp, "wb", compresslevel=3) as stream:
            stream.write(body)
        meta_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            ),
            encoding="utf-8",
        )
        temp.replace(target)
        return payload

    def daily(self, day, adjusted=False):
        payload = self.get(
            f"/v2/aggs/grouped/locale/us/market/stocks/{day}",
            {"adjusted": str(adjusted).lower(), "include_otc": "true"},
            f"daily/{day}_adjusted_{str(adjusted).lower()}",
        )
        rows = payload.get("results", [])
        if (
            payload.get("adjusted") is not adjusted
            or payload.get("next_url")
            or len({r["T"] for r in rows}) != len(rows)
        ):
            raise ValueError("Daily response adjustment/completeness/uniqueness failed")
        return {r["T"]: r for r in rows}

    def minutes(self, ticker, day):
        payload = self.get(
            f"/v2/aggs/ticker/{ticker}/range/1/minute/{day}/{day}",
            {"adjusted": "true", "sort": "asc", "limit": 50000},
            f"minutes/{ticker}_{day}_adjusted_true",
        )
        if payload.get("adjusted") is not True or payload.get("next_url"):
            raise ValueError("Minute response adjustment/completeness failed")
        return payload.get("results", [])
