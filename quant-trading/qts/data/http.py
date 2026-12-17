"""Minimal HTTP transport with timeouts, retries and back-off (stdlib only).

Transports are injectable everywhere so collectors are testable offline.
Secrets (API tokens) are passed in headers and never logged.
"""
from __future__ import annotations

import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

log = logging.getLogger("qts.data.http")

# (url, params, headers) -> (status, body bytes). Status 404 is returned, not raised.
RawTransport = Callable[[str, dict, dict], tuple[int, bytes]]


class DataSourceError(RuntimeError):
    pass


class NoDataError(DataSourceError):
    """The source answered, but has no bars in the requested range (weekend, holiday,
    not yet published). Not a connection problem."""


def urllib_transport(timeout: float = 15.0, retries: int = 6, min_interval: float = 0.0,
                     backoff: float = 1.0, max_backoff: float = 120.0) -> RawTransport:
    """``min_interval``: minimum seconds between requests (throttle for rate-limited sources).
    429/5xx and connection errors back off exponentially from ``backoff`` up to ``max_backoff``
    (or the server's Retry-After, whichever is longer)."""
    last = [0.0]

    def get(url: str, params: dict, headers: dict) -> tuple[int, bytes]:
        full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
        delay = backoff
        for attempt in range(retries + 1):
            wait_min = last[0] + min_interval - time.monotonic()
            if wait_min > 0:
                time.sleep(wait_min)
            last[0] = time.monotonic()
            req = urllib.request.Request(full, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https hosts)
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return 404, b""
                if exc.code == 429 or exc.code >= 500:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait = max(delay, float(retry_after)) if retry_after and retry_after.isdigit() else delay
                    if attempt < retries:
                        log.warning("[http] HTTP %s, retry %d in %.1fs", exc.code, attempt + 1, wait)
                        time.sleep(wait)
                        delay = min(delay * 2, max_backoff)
                        continue
                raise DataSourceError(f"HTTP {exc.code} for {url}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= retries:
                    raise DataSourceError(f"connection failed for {url}: {exc}") from exc
                log.warning("[http] %s, retry %d in %.1fs", exc, attempt + 1, delay)
                time.sleep(delay)
                delay = min(delay * 2, max_backoff)
        raise DataSourceError(f"exhausted retries for {url}")

    return get
