"""Private local object store replacing Supabase Storage.

Objects live under <storage_root>/<bucket>/<path>. Keys are always validated to stay inside the root.
Public URLs are never stored; callers receive short-lived HMAC-signed URLs.
"""
import hashlib
import shutil
from pathlib import Path

from .config import get_settings
from .security import sign_storage_key

BUCKETS = ("models", "datasets", "artifacts", "reports", "manifests", "quarantine")


class StorageError(ValueError):
    pass


def _root() -> Path:
    return get_settings().storage_root.resolve()


def resolve_key(key: str) -> Path:
    if not key or "\x00" in key or "\\" in key:
        raise StorageError("invalid storage key")
    parts = key.split("/")
    if parts[0] not in BUCKETS or any(p in ("", ".", "..") for p in parts):
        raise StorageError("invalid storage key")
    root = _root()
    p = (root / key).resolve()
    if root not in p.parents:
        raise StorageError("path escapes storage root")
    return p


def put_file(key: str, src: Path, move: bool = False) -> Path:
    dst = resolve_key(key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), dst)
    else:
        shutil.copyfile(src, dst)
    return dst


def put_bytes(key: str, data: bytes) -> Path:
    dst = resolve_key(key)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return dst


def exists(key: str) -> bool:
    return resolve_key(key).is_file()


def read_bytes(key: str) -> bytes:
    return resolve_key(key).read_bytes()


def delete(key: str):
    p = resolve_key(key)
    if p.is_file():
        p.unlink()


def delete_prefix(prefix: str):
    p = resolve_key(prefix.rstrip("/"))
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def signed_url(key: str, ttl: int | None = None) -> str:
    return f"/api/v1/storage/{key}?sig={sign_storage_key(key, ttl)}"
