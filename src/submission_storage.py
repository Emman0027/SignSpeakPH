"""Persistent storage for user submissions.

Uses Cloudflare R2 through its S3-compatible API in deployed environments.
Local development continues to use the repository's data/ folders.
"""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = {"correction": "corrections", "teaching": "teaching"}
STATUSES = {"pending", "approved", "rejected"}
_UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")


def _settings():
    return {
        "endpoint": os.environ.get("R2_ENDPOINT_URL", "").strip(),
        "bucket": os.environ.get("R2_BUCKET_NAME", "").strip(),
        "access": os.environ.get("R2_ACCESS_KEY_ID", "").strip(),
        "secret": os.environ.get("R2_SECRET_ACCESS_KEY", "").strip(),
    }


def _client():
    settings = _settings()
    present = [bool(value) for value in settings.values()]
    if not any(present):
        if os.environ.get("RENDER") or os.environ.get("RENDER_EXTERNAL_HOSTNAME"):
            raise RuntimeError(
                "R2 storage is not configured. Set R2_ENDPOINT_URL, "
                "R2_BUCKET_NAME, R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY in Render."
            )
        return None
    if not all(present):
        raise RuntimeError("R2 configuration is incomplete; all four R2 variables are required.")

    import boto3

    return boto3.client(
        "s3",
        endpoint_url=settings["endpoint"],
        aws_access_key_id=settings["access"],
        aws_secret_access_key=settings["secret"],
        region_name="auto",
    )


def using_r2():
    return _client() is not None


def _key(kind, status, identifier):
    if kind not in KINDS or status not in STATUSES:
        raise ValueError("Invalid submission category or status.")
    if not _UUID_RE.fullmatch(str(identifier)):
        raise ValueError("Invalid submission ID.")
    return f"{KINDS[kind]}/{status}/{identifier}.json"


def _local_path(kind, status, identifier):
    return ROOT / "data" / KINDS[kind] / status / f"{identifier}.json"


def save_submission(kind, status, identifier, item):
    key = _key(kind, status, identifier)
    client = _client()
    if client is not None:
        import io
        body = json.dumps(item, ensure_ascii=False, indent=2).encode("utf-8")
        client.put_object(
            Bucket=_settings()["bucket"],
            Key=key,
            Body=io.BytesIO(body),
            ContentType="application/json; charset=utf-8",
        )
        return
    path = _local_path(kind, status, identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def get_submission(kind, status, identifier):
    key = _key(kind, status, identifier)
    client = _client()
    if client is not None:
        from botocore.exceptions import ClientError
        try:
            response = client.get_object(Bucket=_settings()["bucket"], Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound"):
                return None
            raise
        return json.loads(response["Body"].read().decode("utf-8"))
    path = _local_path(kind, status, identifier)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_submissions(kind, status):
    if kind not in KINDS or status not in STATUSES:
        raise ValueError("Invalid submission category or status.")
    client = _client()
    if client is not None:
        bucket = _settings()["bucket"]
        prefix = f"{KINDS[kind]}/{status}/"
        paginator = client.get_paginator("list_objects_v2")
        items = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith(".json"):
                    continue
                response = client.get_object(Bucket=bucket, Key=key)
                item = json.loads(response["Body"].read().decode("utf-8"))
                items.append(item)
        return items

    folder = ROOT / "data" / KINDS[kind] / status
    if not folder.is_dir():
        return []
    items = []
    for path in sorted(folder.glob("*.json")):
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return items


def move_submission(kind, identifier, old_status, new_status, item):
    """Write the new status first, then remove the old pending object."""
    save_submission(kind, new_status, identifier, item)
    client = _client()
    if client is not None:
        client.delete_object(
            Bucket=_settings()["bucket"],
            Key=_key(kind, old_status, identifier),
        )
    else:
        _local_path(kind, old_status, identifier).unlink(missing_ok=True)
