"""OANDA v20 REST collector for XAU_USD (requires an API token).

* Candles (``price=MBA``): mid OHLC, bid/ask closes (measured spread at bar
  close), tick volume.
* Order book / position book snapshots: distribution of *OANDA clients'*
  pending orders and open positions by price bucket. This is real resting
  order data, but for one venue's clients only; the system treats it as a
  liquidity-map input, never as the market-wide book.

The token is read by the caller (e.g. env ``OANDA_API_TOKEN``) and sent only
in the Authorization header; it is never logged or stored.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from qts.core.instrument import XAUUSD
from qts.core.types import MarketData
from qts.data.http import DataSourceError, RawTransport, urllib_transport

GRANULARITY = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D": 86400}
HOSTS = {"practice": "https://api-fxpractice.oanda.com", "live": "https://api-fxtrade.oanda.com"}


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(s: str) -> int:
    s = s.rstrip("Z")
    if "." in s:
        head, frac = s.split(".")
        s = f"{head}.{frac[:6]}"
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() * 1000)


def parse_candles(payload: dict, granularity: str) -> MarketData:
    rows = [c for c in payload.get("candles", []) if c.get("complete")]
    ts = np.array([_parse_time(c["time"]) for c in rows], dtype=np.int64)
    mid = np.array([[float(c["mid"][k]) for k in "ohlc"] for c in rows]).reshape(-1, 4)
    spread = np.array([float(c["ask"]["c"]) - float(c["bid"]["c"]) for c in rows]) if rows and "ask" in rows[0] else None
    return MarketData(
        symbol=XAUUSD.symbol, timeframe_sec=GRANULARITY[granularity], ts=ts,
        open=mid[:, 0], high=mid[:, 1], low=mid[:, 2], close=mid[:, 3],
        volume=np.array([float(c["volume"]) for c in rows]),
        quote_agg={"spread_mean": spread, "spread_max": spread} if spread is not None else None,
        source=f"oanda:XAU_USD:{granularity}",
    )


def parse_book(payload: dict) -> dict[str, np.ndarray]:
    key = "orderBook" if "orderBook" in payload else "positionBook"
    book = payload[key]
    buckets = book["buckets"]
    return {
        "ts": np.int64(_parse_time(book["time"])),
        "price": np.array([float(b["price"]) for b in buckets]),
        "long_pct": np.array([float(b["longCountPercent"]) for b in buckets]),
        "short_pct": np.array([float(b["shortCountPercent"]) for b in buckets]),
        "mid": float(book["price"]),
    }


class OandaClient:
    def __init__(self, token: str, env: str = "practice", transport: RawTransport | None = None) -> None:
        if not token:
            raise ValueError("OANDA token required")
        self._headers = {"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"}
        self.base = HOSTS[env]
        self.get = transport or urllib_transport()

    def _json(self, path: str, params: dict) -> dict:
        status, body = self.get(f"{self.base}{path}", params, self._headers)
        if status != 200:
            raise DataSourceError(f"OANDA HTTP {status} for {path}")
        return json.loads(body)

    def fetch_candles(self, granularity: str, start_ms: int, end_ms: int) -> MarketData:
        step = GRANULARITY[granularity] * 1000 * 4000
        parts = []
        cursor = start_ms
        while cursor < end_ms:
            chunk_end = min(end_ms, cursor + step)
            payload = self._json("/v3/instruments/XAU_USD/candles", {
                "granularity": granularity, "price": "MBA", "from": _iso(cursor), "to": _iso(chunk_end)})
            parts.extend(payload.get("candles", []))
            cursor = chunk_end
        uniq = {c["time"]: c for c in parts}
        return parse_candles({"candles": [uniq[k] for k in sorted(uniq)]}, granularity)

    def fetch_order_book(self, time_ms: int | None = None) -> dict[str, np.ndarray]:
        params = {"time": _iso(time_ms)} if time_ms else {}
        return parse_book(self._json("/v3/instruments/XAU_USD/orderBook", params))

    def fetch_position_book(self, time_ms: int | None = None) -> dict[str, np.ndarray]:
        params = {"time": _iso(time_ms)} if time_ms else {}
        return parse_book(self._json("/v3/instruments/XAU_USD/positionBook", params))
