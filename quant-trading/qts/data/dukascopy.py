"""Dukascopy historical XAUUSD quote ticks (free, no API key).

URL: ``https://datafeed.dukascopy.com/datafeed/XAUUSD/{YYYY}/{MM-1:02d}/{DD:02d}/{HH:02d}h_ticks.bi5``
(month is zero-based). Each file is LZMA-compressed; each record is 20 bytes
big-endian ``>IIIff``: ms offset within the hour, ask, bid (integer points),
ask volume, bid volume (Dukascopy's own liquidity, not market-wide volume).

What this source is and is not:
  * measured bid/ask quotes -> real spread per bar, real tick activity;
  * NOT trades: there is no aggressor side. The tick-rule delta built here is
    an *estimate* (Lee-Ready tick test on mid-price changes) and the Order
    Flow Engine treats it as a proxy.
"""
from __future__ import annotations

import logging
import lzma
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from qts.core.instrument import XAUUSD
from qts.core.types import MarketData
from qts.data.http import DataSourceError, RawTransport, urllib_transport

log = logging.getLogger("qts.data.dukascopy")

BASE = "https://datafeed.dukascopy.com/datafeed"
CANDIDATE_DIVISORS = (1000.0, 100.0, 100000.0)


def decode_bi5(raw: bytes, hour_start_ms: int, divisor: float | None = None) -> dict[str, np.ndarray]:
    if not raw:
        return {k: np.array([]) for k in ("ts", "bid", "ask", "bid_vol", "ask_vol")}
    data = lzma.decompress(raw)
    rec = np.frombuffer(data, dtype=np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"),
                                              ("ask_vol", ">f4"), ("bid_vol", ">f4")]))
    if divisor is None:
        divisor = _detect_divisor(float(np.median(rec["bid"])))
    bid = rec["bid"].astype(float) / divisor
    ask = rec["ask"].astype(float) / divisor
    if np.any(ask < bid):
        log.warning("[Dukascopy] %d crossed quotes in hour %d", int(np.sum(ask < bid)), hour_start_ms)
    return {
        "ts": hour_start_ms + rec["ms"].astype(np.int64),
        "bid": bid, "ask": ask,
        "bid_vol": rec["bid_vol"].astype(float), "ask_vol": rec["ask_vol"].astype(float),
    }


def _detect_divisor(raw_price: float) -> float:
    for d in CANDIDATE_DIVISORS:
        if XAUUSD.price_min_sane <= raw_price / d <= XAUUSD.price_max_sane:
            return d
    raise DataSourceError(f"cannot map raw price {raw_price} to a sane XAUUSD price")


def ticks_to_bars(ticks: dict[str, np.ndarray], timeframe_sec: int, source: str) -> MarketData:
    """Mid-price OHLC bars; volume = tick count; quote_agg = spread stats + tick-rule delta estimate."""
    tf = timeframe_sec * 1000
    mid = (ticks["bid"] + ticks["ask"]) / 2
    spread = ticks["ask"] - ticks["bid"]
    bucket = (ticks["ts"] // tf) * tf
    keys, start = np.unique(bucket, return_index=True)
    ends = np.append(start[1:], len(bucket))
    sign = np.sign(np.diff(mid, prepend=mid[0]))
    for i in range(1, len(sign)):  # tick test: zero change inherits the previous sign
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    n = len(keys)
    o, h, lo, c, v = (np.empty(n) for _ in range(5))
    sp_mean, sp_max, delta = np.empty(n), np.empty(n), np.empty(n)
    for j, (s, e) in enumerate(zip(start, ends)):
        m = mid[s:e]
        o[j], h[j], lo[j], c[j] = m[0], m.max(), m.min(), m[-1]
        v[j] = e - s
        sp_mean[j], sp_max[j] = spread[s:e].mean(), spread[s:e].max()
        delta[j] = sign[s:e].sum()
    return MarketData(
        symbol=XAUUSD.symbol, timeframe_sec=timeframe_sec, ts=keys.astype(np.int64),
        open=o, high=h, low=lo, close=c, volume=v,
        quote_agg={"spread_mean": sp_mean, "spread_max": sp_max, "tick_rule_delta": delta},
        source=source,
    )


class DukascopyClient:
    def __init__(self, transport: RawTransport | None = None, cache_dir: str | Path | None = None) -> None:
        self.get = transport or urllib_transport()
        self.cache = Path(cache_dir) if cache_dir else None

    def hour_url(self, hour: datetime) -> str:
        return f"{BASE}/XAUUSD/{hour.year}/{hour.month - 1:02d}/{hour.day:02d}/{hour.hour:02d}h_ticks.bi5"

    def fetch_hour(self, hour: datetime) -> dict[str, np.ndarray]:
        hour = hour.replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        ms = int(hour.timestamp() * 1000)
        cached = self.cache / f"XAUUSD_{hour:%Y%m%d%H}.bi5" if self.cache else None
        if cached is not None and cached.exists():
            raw = cached.read_bytes()
        else:
            status, raw = self.get(self.hour_url(hour), {}, {})
            if status == 404:
                raw = b""  # market closed / no ticks that hour
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(raw)
        return decode_bi5(raw, ms)

    def fetch_bars(self, start: datetime, end: datetime, timeframe_sec: int = 3600) -> MarketData:
        parts = []
        hour = start.replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        end = end.replace(tzinfo=timezone.utc)
        while hour < end:
            ticks = self.fetch_hour(hour)
            if len(ticks["ts"]):
                parts.append(ticks)
            hour += timedelta(hours=1)
        if not parts:
            raise DataSourceError("no ticks in range")
        merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return ticks_to_bars(merged, timeframe_sec, source=f"dukascopy:XAUUSD:{timeframe_sec}s")
