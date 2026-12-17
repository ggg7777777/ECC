"""Dukascopy historical XAUUSD quote ticks (free, no API key).

URL: ``https://datafeed.dukascopy.com/datafeed/XAUUSD/{YYYY}/{MM-1:02d}/{DD:02d}/{HH:02d}h_ticks.bi5``
(month is zero-based). Each file is LZMA-compressed; each record is 20 bytes
big-endian ``>IIIff``: ms offset within the hour, ask, bid (integer points),
ask volume, bid volume (Dukascopy's own liquidity, not market-wide volume).

What this source is and is not:
  * measured bid/ask quotes -> real spread per bar, real tick activity;
  * NOT trades: there is no aggressor side. The tick-rule delta built here is
    an *estimate* (Lee-Ready tick test on mid-price changes) and the Order
    Flow Engine treats it as a proxy. Bars of 1h or less are built per hourly file (the
    tick test restarts at each hour boundary, a negligible difference for the delta sum).
"""
from __future__ import annotations

import logging
import lzma
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from qts.core.instrument import XAUUSD, is_market_open
from qts.core.types import MarketData
from qts.data.http import DataSourceError, NoDataError, RawTransport, urllib_transport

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


def decode_candles(raw: bytes, month_start_ms: int, divisor: float | None = None) -> dict[str, np.ndarray]:
    if not raw:
        return {k: np.empty(0) for k in ("ts", "open", "close", "low", "high", "volume")}
    data = lzma.decompress(raw)
    rec = np.frombuffer(data, dtype=np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"),
                                               ("h", ">u4"), ("v", ">f4")]))
    div = divisor or _detect_divisor(float(rec["o"][0]))
    return {"ts": month_start_ms + rec["t"].astype(np.int64) * 1000, "open": rec["o"] / div,
            "close": rec["c"] / div, "low": rec["l"] / div, "high": rec["h"] / div,
            "volume": rec["v"].astype(float)}


def _merge_bid_ask(bid: dict[str, np.ndarray], ask: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ts, ib, ia = np.intersect1d(bid["ts"], ask["ts"], return_indices=True)
    mid = {k: (bid[k][ib] + ask[k][ia]) / 2 for k in ("open", "high", "low", "close")}
    so = ask["open"][ia] - bid["open"][ib]
    sc = ask["close"][ia] - bid["close"][ib]
    return {"ts": ts, **mid, "volume": bid["volume"][ib] + ask["volume"][ia],
            "spread_mean": (so + sc) / 2, "spread_max": np.maximum(so, sc)}


def _hours_from_minutes(b: dict[str, np.ndarray], start: datetime, end: datetime) -> MarketData:
    s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    keep = (b["ts"] >= s_ms) & (b["ts"] < e_ms) & (b["volume"] > 0)
    b = {k: v[keep] for k, v in b.items()}
    hour = (b["ts"] // 3_600_000) * 3_600_000
    keys, first = np.unique(hour, return_index=True)
    last = np.append(first[1:], len(hour)) - 1
    hi = np.maximum.reduceat(b["high"], first) if len(first) else np.empty(0)
    lo = np.minimum.reduceat(b["low"], first) if len(first) else np.empty(0)
    vol = np.add.reduceat(b["volume"], first) if len(first) else np.empty(0)
    sp_mean = np.add.reduceat(b["spread_mean"], first) / np.diff(np.append(first, len(hour))) if len(first) \
        else np.empty(0)
    sp_max = np.maximum.reduceat(b["spread_max"], first) if len(first) else np.empty(0)
    md = MarketData(symbol=XAUUSD.symbol, timeframe_sec=3600, ts=keys.astype(np.int64), open=b["open"][first],
                    high=hi, low=lo, close=b["close"][last], volume=vol,
                    quote_agg={"spread_mean": sp_mean, "spread_max": sp_max},
                    source="dukascopy-candles:XAUUSD:3600s")
    ok = np.array([is_market_open(int(t)) or is_market_open(int(t) + 3_599_999) for t in md.ts], dtype=bool)
    return _select(md, ok)


def _select(md: MarketData, mask: np.ndarray) -> MarketData:
    """Rows by boolean mask or integer index."""
    return MarketData(symbol=md.symbol, timeframe_sec=md.timeframe_sec, ts=md.ts[mask], open=md.open[mask],
                      high=md.high[mask], low=md.low[mask], close=md.close[mask], volume=md.volume[mask],
                      quote_agg={k: v[mask] for k, v in (md.quote_agg or {}).items()} or None, source=md.source)


def _concat_bars(parts: list[MarketData]) -> MarketData:
    first = parts[0]
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
    return MarketData(
        symbol=first.symbol, timeframe_sec=first.timeframe_sec, ts=cat("ts"), open=cat("open"), high=cat("high"),
        low=cat("low"), close=cat("close"), volume=cat("volume"),
        quote_agg={k: np.concatenate([p.quote_agg[k] for p in parts]) for k in first.quote_agg},  # type: ignore
        source=first.source)


class DukascopyClient:
    def __init__(self, transport: RawTransport | None = None, cache_dir: str | Path | None = None,
                 min_interval: float = 4.0) -> None:
        # Dukascopy rate-limits hard (HTTP 429, then connection resets for minutes after a burst;
        # observed ~10-20 files/min): space requests out and back off long.
        self.get = transport or urllib_transport(min_interval=min_interval, backoff=10.0, retries=8)
        self.cache = Path(cache_dir) if cache_dir else None

    # -------------------------------------------------- bulk history: monthly hourly candles
    def month_candles(self, year: int, month: int, side: str) -> dict[str, np.ndarray]:
        """One month of 1h candles for BID or ASK. Record ``>IIIIIf``: seconds from the month
        start, open, close, low, high (integer points), volume. Closed hours are present as
        flat filler rows; callers drop them."""
        url = f"{BASE}/XAUUSD/{year}/{month - 1:02d}/{side}_candles_hour_1.bi5"
        cached = self.cache / f"XAUUSD_{year}{month:02d}_{side}_h1.bi5" if self.cache else None
        if cached is not None and cached.exists():
            raw = cached.read_bytes()
        else:
            status, raw = self.get(url, {}, {})
            if status == 404:
                raw = b""
            if cached is not None and raw:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(raw)
        return decode_candles(raw, int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000))

    def fetch_hourly_candles(self, start: datetime, end: datetime) -> MarketData:
        """1h bars from the monthly BID and ASK candle files (2 requests per month, so years of
        history are practical under the rate limit). Mid OHLC = (bid + ask) / 2 per field;
        spread = ask - bid at open and close. No tick-rule delta (no ticks), so the Order
        Flow Engine falls back to the OHLCV proxy for delta; the spread stays measured.
        Only complete months are published: use ``fetch_bars`` (ticks) for the current month."""
        start = start.replace(tzinfo=timezone.utc)
        end = end.replace(tzinfo=timezone.utc)
        y, m = start.year, start.month
        last = end - timedelta(milliseconds=1)  # an end on a month boundary excludes that month
        parts = []
        while (y, m) <= (last.year, last.month):
            bid = self.month_candles(y, m, "BID")
            ask = self.month_candles(y, m, "ASK")
            if len(bid["ts"]) and len(ask["ts"]):
                parts.append(_merge_bid_ask(bid, ask))
            log.info("[Dukascopy] candles %d-%02d: %d rows", y, m, len(bid["ts"]))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        if not parts:
            raise NoDataError("no candles in range")
        b = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        open_ = np.array([is_market_open(int(t)) or is_market_open(int(t) + 3_599_999) for t in b["ts"]])
        keep = (b["ts"] >= s_ms) & (b["ts"] < e_ms) & (b["volume"] > 0) & open_
        b = {k: v[keep] for k, v in b.items()}
        return MarketData(
            symbol=XAUUSD.symbol, timeframe_sec=3600, ts=b["ts"], open=b["open"], high=b["high"], low=b["low"],
            close=b["close"], volume=b["volume"],
            quote_agg={"spread_mean": b["spread_mean"], "spread_max": b["spread_max"]},
            source="dukascopy-candles:XAUUSD:3600s")

    def day_minute_candles(self, day: datetime, side: str) -> dict[str, np.ndarray]:
        """One UTC day of 1-minute candles (published after the day ends)."""
        url = f"{BASE}/XAUUSD/{day.year}/{day.month - 1:02d}/{day.day:02d}/{side}_candles_min_1.bi5"
        cached = self.cache / f"XAUUSD_{day:%Y%m%d}_{side}_m1.bi5" if self.cache else None
        if cached is not None and cached.exists():
            raw = cached.read_bytes()
        else:
            status, raw = self.get(url, {}, {})
            if status == 404:
                raw = b""
            if cached is not None and raw:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(raw)
        return decode_candles(raw, int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000))

    def fetch_hourly_series(self, start: datetime, end: datetime) -> MarketData:
        """1h bars over any range with few requests and uniform columns (spread_mean, spread_max):
        complete months from monthly hour candles, complete days of the current month from daily
        minute candles (aggregated to hours), and today's closed hours from tick files.
        The tick-rule delta is dropped from the tick segment so the order-flow tier does not
        change inside the series (it stays the OHLCV proxy with a measured spread)."""
        start = start.replace(tzinfo=timezone.utc)
        end = end.replace(tzinfo=timezone.utc)
        month0 = datetime(end.year, end.month, 1, tzinfo=timezone.utc)
        day0 = end.replace(hour=0, minute=0, second=0, microsecond=0)
        parts: list[MarketData] = []
        if start < month0:
            parts.append(self.fetch_hourly_candles(start, month0 - timedelta(milliseconds=1)))
        day = max(start, month0).replace(hour=0, minute=0, second=0, microsecond=0)
        while day < day0:
            nxt = day + timedelta(days=1)
            bid, ask = self.day_minute_candles(day, "BID"), self.day_minute_candles(day, "ASK")
            if len(bid["ts"]) and len(ask["ts"]):
                parts.append(_hours_from_minutes(_merge_bid_ask(bid, ask), max(start, day), nxt))
            elif is_market_open(int(day.timestamp() * 1000) + 12 * 3_600_000):
                parts.append(self._tick_hours(max(start, day), nxt))  # day file not published yet
            day = nxt
        if max(start, day0) < end:
            parts.append(self._tick_hours(max(start, day0), end))
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            raise NoDataError("no data in range")
        out = _concat_bars(parts)
        _, idx = np.unique(out.ts, return_index=True)  # sorted, one bar per hour
        return _select(out, idx)

    def _tick_hours(self, start: datetime, end: datetime) -> MarketData | None:
        try:
            md = self.fetch_bars(start, end, 3600)
        except NoDataError:
            return None
        assert md.quote_agg is not None
        return MarketData(symbol=md.symbol, timeframe_sec=3600, ts=md.ts, open=md.open, high=md.high, low=md.low,
                          close=md.close, volume=md.volume,
                          quote_agg={"spread_mean": md.quote_agg["spread_mean"],
                                     "spread_max": md.quote_agg["spread_max"]},
                          source="dukascopy-candles:XAUUSD:3600s")

    # -------------------------------------------------- ticks (recent data, paper trading)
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
            # an empty answer for a recent hour may just be "not published yet": do not cache it
            settled = raw or datetime.now(timezone.utc) - hour > timedelta(days=2)
            if cached is not None and settled:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(raw)
        return decode_bi5(raw, ms)

    def fetch_bars(self, start: datetime, end: datetime, timeframe_sec: int = 3600) -> MarketData:
        source = f"dukascopy:XAUUSD:{timeframe_sec}s"
        hour = start.replace(minute=0, second=0, microsecond=0, tzinfo=timezone.utc)
        end = end.replace(tzinfo=timezone.utc)
        per_hour = 3600 % timeframe_sec == 0
        parts: list = []
        done = 0
        while hour < end:
            h_ms = int(hour.timestamp() * 1000)
            if is_market_open(h_ms) or is_market_open(h_ms + 3_599_999):  # skip fully closed hours
                ticks = self.fetch_hour(hour)
                if len(ticks["ts"]):
                    # bars that divide an hour never straddle files: aggregate now, keep memory flat
                    parts.append(ticks_to_bars(ticks, timeframe_sec, source) if per_hour else ticks)
                done += 1
                if done % 500 == 0:
                    log.info("[Dukascopy] %d hours fetched, at %s", done, hour.isoformat())
            hour += timedelta(hours=1)
        if not parts:
            raise NoDataError("no ticks in range")
        if per_hour:
            return _concat_bars(parts)
        merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return ticks_to_bars(merged, timeframe_sec, source=source)
