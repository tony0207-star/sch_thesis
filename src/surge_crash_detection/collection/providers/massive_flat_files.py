"""Single-object Massive S3 downloads with restart, identity, and hash checks."""

import hashlib
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from dotenv import dotenv_values

ENDPOINT = "https://files.massive.com"
BUCKET = "flatfiles"


def object_key(day: str) -> str:
    parsed = date.fromisoformat(day)
    return f"us_stocks_sip/minute_aggs_v1/{parsed:%Y/%m/%Y-%m-%d}.csv.gz"


def digest(path: Path, algorithm="sha256") -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_day(root: Path, day: str, offline=False) -> tuple[Path, dict]:
    """Download only one day. Partial bytes survive interruption; credentials never persist."""
    key = object_key(day)
    target = root / "data/raw/massive/flat_files" / key
    meta_path = target.with_suffix(target.suffix + ".metadata.json")
    if target.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("object_key") != key
            or target.stat().st_size != meta["compressed_bytes"]
            or digest(target) != meta["sha256"]
        ):
            raise ValueError(
                "Existing Flat File failed identity/size/SHA-256; preserve and investigate"
            )
        return target, {**meta, "cache_reused": True, "s3_requests_this_run": 0}
    if target.exists():
        raise ValueError("Existing raw file has no manifest; preserve and verify before recovery")
    if offline:
        raise FileNotFoundError("Validated Flat File cache is required for --offline")
    values = dotenv_values(root / ".env", encoding="utf-8-sig", interpolate=False)
    access, secret = (
        values.get(name) for name in ("MASSIVE_S3_ACCESS_KEY", "MASSIVE_S3_SECRET_KEY")
    )
    if not access or not secret:
        raise ValueError("Missing Massive S3 credentials in project .env")
    client = boto3.client(
        "s3",
        endpoint_url=ENDPOINT,
        aws_access_key_id=access.strip(),
        aws_secret_access_key=secret.strip(),
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 0},
            connect_timeout=30,
            read_timeout=120,
        ),
    )
    head = client.head_object(Bucket=BUCKET, Key=key)
    size, etag = head["ContentLength"], head["ETag"]
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    checkpoint = partial.with_suffix(partial.suffix + ".json")
    identity = {"object_key": key, "size": size, "etag": etag}
    if partial.exists():
        if not checkpoint.exists() or json.loads(checkpoint.read_text()) != identity:
            raise ValueError("Partial download object identity changed; preserve and investigate")
    else:
        checkpoint.write_text(json.dumps(identity), encoding="utf-8")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError("Partial file exceeds remote size")
    started = time.perf_counter()
    calls = 1
    if offset < size:
        args = {"Bucket": BUCKET, "Key": key, "IfMatch": etag}
        if offset:
            args["Range"] = f"bytes={offset}-"
        response = client.get_object(**args)
        calls += 1
        if offset and response.get("ContentRange") != f"bytes {offset}-{size - 1}/{size}":
            response["Body"].close()
            raise ValueError("Range response offset mismatch")
        if response["ContentLength"] != size - offset:
            response["Body"].close()
            raise ValueError("Range response size mismatch")
        with partial.open("ab") as stream:
            try:
                for chunk in response["Body"].iter_chunks(8 * 1024 * 1024):
                    stream.write(chunk)
            finally:
                response["Body"].close()
    elapsed = time.perf_counter() - started
    if partial.stat().st_size != size:
        raise ValueError("Incomplete download retained for resume")
    # A single-part ETag is commonly an MD5; multipart ETags are not whole-file hashes.
    etag_value = etag.strip('"')
    md5_checked = len(etag_value) == 32 and all(c in "0123456789abcdef" for c in etag_value)
    if md5_checked and digest(partial, "md5") != etag_value:
        raise ValueError("ETag MD5 mismatch; partial preserved")
    meta = {
        **identity,
        "endpoint": ENDPOINT,
        "bucket": BUCKET,
        "compressed_bytes": size,
        "sha256": digest(partial),
        "etag_md5_verified": md5_checked,
        "download_seconds": elapsed,
        "downloaded_bytes_this_run": size - offset,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "s3_requests_this_run": calls,
        "cache_reused": False,
    }
    meta_temp = meta_path.with_suffix(meta_path.suffix + ".tmp")
    meta_temp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_temp.replace(meta_path)
    partial.replace(target)
    return target, meta
