"""Cache and interrupted download safety without network or real credentials."""

import hashlib
import json

import pandas as pd
import pytest

from surge_crash_detection.collection.providers import massive_flat_files as flat


def test_key_and_invalid_date():
    assert flat.object_key("2026-09-30") == "us_stocks_sip/minute_aggs_v1/2026/09/2026-09-30.csv.gz"
    with pytest.raises(ValueError):
        flat.object_key("../../.env")


def test_verified_cache_does_not_contact_s3(tmp_path, monkeypatch):
    target = tmp_path / "data/raw/massive/flat_files" / flat.object_key("2026-09-30")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"cached")
    target.with_suffix(".gz.metadata.json").write_text(
        json.dumps(
            {
                "object_key": flat.object_key("2026-09-30"),
                "compressed_bytes": 6,
                "sha256": flat.digest(target),
            }
        )
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Network should not be used for verified cache")

    monkeypatch.setattr(flat.boto3, "client", forbidden)
    _, meta = flat.download_day(tmp_path, "2026-09-30")
    assert meta["s3_requests_this_run"] == 0
    target.write_bytes(b"damage")
    with pytest.raises(ValueError, match="SHA-256"):
        flat.download_day(tmp_path, "2026-09-30")


def test_interrupted_download_resumes_only_remaining_bytes(tmp_path, monkeypatch):
    data = b"sample compressed bytes"
    etag = '"' + hashlib.md5(data).hexdigest() + '"'
    key = flat.object_key("2026-09-30")
    target = tmp_path / "data/raw/massive/flat_files" / key
    target.parent.mkdir(parents=True)
    partial = target.with_suffix(".gz.part")
    partial.write_bytes(data[:5])
    partial.with_suffix(".part.json").write_text(
        json.dumps({"object_key": key, "size": len(data), "etag": etag})
    )
    monkeypatch.setattr(
        flat,
        "dotenv_values",
        lambda *a, **k: {
            "MASSIVE_S3_ACCESS_KEY": "test-only",
            "MASSIVE_S3_SECRET_KEY": "test-only",
        },
    )

    class Body:
        def iter_chunks(self, size):
            yield data[5:]

        def close(self):
            pass

    class Client:
        def head_object(self, **kwargs):
            return {"ContentLength": len(data), "ETag": etag}

        def get_object(self, **kwargs):
            assert kwargs["Range"] == "bytes=5-"
            assert kwargs["IfMatch"] == etag
            return {
                "ContentLength": len(data) - 5,
                "Body": Body(),
                "ContentRange": f"bytes 5-{len(data) - 1}/{len(data)}",
            }

    monkeypatch.setattr(flat.boto3, "client", lambda *a, **k: Client())
    _, meta = flat.download_day(tmp_path, "2026-09-30")
    assert target.read_bytes() == data
    assert meta["downloaded_bytes_this_run"] == len(data) - 5
    assert meta["etag_md5_verified"]


def test_ticker_na_is_preserved(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("ticker,volume\nNA,27\nAAPL,100\n")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    assert df.ticker.tolist() == ["NA", "AAPL"]
