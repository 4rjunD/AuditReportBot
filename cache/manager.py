"""Thread-safe JSON file cache for GitHub API responses (6-hour TTL)."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

from config import CACHE_DIR, CACHE_TTL_SECONDS


class CacheManager:
    """Disk-backed JSON cache keyed by (org, endpoint) with configurable TTL.

    Default layout::

        ~/.nexflow/cache/{org_name}/{sha256(endpoint)}.json

    Each file contains::

        {"data": <response>, "etag": "<etag>", "cached_at": <unix_ts>}
    """

    def __init__(self, base_dir: Path | None = None, ttl: int | None = None) -> None:
        self._base_dir = Path(base_dir) if base_dir else Path(CACHE_DIR)
        self._ttl = ttl if ttl is not None else CACHE_TTL_SECONDS
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _endpoint_hash(endpoint: str) -> str:
        """Return a stable sha256 hex digest for *endpoint*."""
        return hashlib.sha256(endpoint.encode("utf-8")).hexdigest()

    def _cache_path(self, org: str, endpoint: str) -> Path:
        return self._base_dir / org / f"{self._endpoint_hash(endpoint)}.json"

    def _read_entry(self, path: Path) -> dict | None:
        """Read and parse a cache file, returning *None* on any failure."""
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def _write_entry(self, path: Path, entry: dict) -> None:
        """Atomically write *entry* as JSON to *path*.

        Uses a temporary file in the same directory followed by an
        ``os.replace`` so readers never see a partial write.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with open(fd, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, separators=(",", ":"))
            Path(tmp).replace(path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, org: str, endpoint: str) -> tuple[dict | None, str | None]:
        """Return ``(data, etag)`` if a valid cache entry exists, else ``(None, None)``.

        A cache entry is valid when it exists and its age is within the
        configured TTL.
        """
        with self._lock:
            path = self._cache_path(org, endpoint)
            entry = self._read_entry(path)

            if entry is None:
                self._misses += 1
                return None, None

            cached_at = entry.get("cached_at", 0)
            if time.time() - cached_at > self._ttl:
                self._misses += 1
                return None, None

            self._hits += 1
            return entry.get("data"), entry.get("etag")

    def put(
        self,
        org: str,
        endpoint: str,
        data: dict,
        etag: str | None = None,
    ) -> None:
        """Persist *data* (and optional *etag*) for the given org/endpoint."""
        entry = {
            "data": data,
            "etag": etag,
            "cached_at": time.time(),
        }
        with self._lock:
            self._write_entry(self._cache_path(org, endpoint), entry)

    def is_valid(self, org: str, endpoint: str) -> bool:
        """Return ``True`` if a non-expired cache entry exists."""
        with self._lock:
            path = self._cache_path(org, endpoint)
            entry = self._read_entry(path)
            if entry is None:
                return False
            return (time.time() - entry.get("cached_at", 0)) <= self._ttl

    def clear(self, org: str | None = None) -> None:
        """Delete cached files for *org*, or the entire cache if *org* is ``None``."""
        with self._lock:
            if org is not None:
                target = self._base_dir / org
            else:
                target = self._base_dir

            if target.is_dir():
                shutil.rmtree(target)

    def stats(self) -> dict:
        """Return cumulative cache hit/miss statistics."""
        with self._lock:
            total = self._hits + self._misses
            return {
                "hits": self._hits,
                "misses": self._misses,
                "total": total,
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
            }
