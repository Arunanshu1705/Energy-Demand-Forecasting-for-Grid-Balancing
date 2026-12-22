"""Shared FastAPI dependencies: configuration, caching, and error helpers."""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

from fastapi import HTTPException, Request

from src.utils.config import PipelineConfig, load_config


@lru_cache(maxsize=1)
def get_config() -> PipelineConfig:
    """Return the process-wide pipeline configuration (loaded once)."""
    return load_config()


class TTLCache:
    """Tiny in-process TTL cache for expensive dataset aggregates."""

    def __init__(self, ttl_seconds: float = 600.0) -> None:
        self.ttl = ttl_seconds
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        item = self._store.get(key)
        if item is None:
            return None
        ts, value = item
        if time.time() - ts > self.ttl:
            self._store.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any) -> None:
        self._store[key] = (time.time(), value)

    def invalidate(self, prefix: str | None = None) -> None:
        if prefix is None:
            self._store.clear()
        else:
            for k in [k for k in self._store if k.startswith(prefix)]:
                self._store.pop(k, None)


# Dataset aggregates change only when the local dataset changes; cache for 30 min.
data_cache = TTLCache(ttl_seconds=1800.0)


def http_error(status_code: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=detail)


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"
