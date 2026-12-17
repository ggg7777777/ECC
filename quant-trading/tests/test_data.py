import json
import lzma
from datetime import datetime, timezone

import numpy as np
import pytest

from qts.core.instrument import XAUUSD, is_market_open, minutes_to_london_fix, rollover_crossings, session_of
from qts.core.types import MarketData, OrderFlowTier
from qts.data.csv_source import load_csv, save_csv
from qts.data.dukascopy import DukascopyClient, decode_bi5, ticks_to_bars
from qts.data.oanda import OandaClient, parse_book
from qts.data.validation import validate_bars


def ms(y, mo, d, h=0, mi=0):
    return int(datetime(y, mo, d, h, mi, tzinfo=timezone.utc).timestamp() * 1000)


def make_bi5(rows):
    rec = np.array(rows, dtype=np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"),
                                         ("ask_vol", ">f4"), ("bid_vol", ">f4")]))
    return lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE)


def test_decode_bi5_scales_xauusd_prices():
    raw = make_bi5([(0, 2000500, 2000250, 1.0, 2.0), (1500, 2000600, 2000300, 1.0, 1.0)])
    t = decode_bi5(raw, 1_000_000)
    assert t["ts"].tolist() == [1_000_000, 1_001_500]
    assert t["bid"][0] == pytest.approx(2000.25)
    assert t["ask"][1] == pytest.approx(2000.60)


def test_ticks_to_bars_spread_and_tick_rule():
    ticks = {
        "ts": np.array([0, 10, 20, 30, 3_600_000 + 5]),
        "bid": np.array([2000.0, 2000.1, 2000.1, 1999.9, 2001.0]),
        "ask": np.array([2000.2, 2000.3, 2000.3, 2000.1, 2001.4]),
        "bid_vol": np.ones(5), "ask_vol": np.ones(5),
    }
    md = ticks_to_bars(ticks, 3600, "test")
    assert len(md) == 2
    assert md.open[0] == pytest.approx(2000.1) and md.close[0] == pytest.approx(2000.0)
    assert md.high[0] == pytest.approx(2000.2)
    assert md.volume[0] == 4
    assert md.quote_agg["spread_mean"][0] == pytest.approx(0.2)
    # mid changes: 0, +, 0 (inherits +), -  => 0 + 1 + 1 - 1 = 1
    assert md.quote_agg["tick_rule_delta"][0] == 1
    assert md.capabilities.tier == OrderFlowTier.QUOTES


def test_dukascopy_client_uses_zero_based_month_and_handles_404(tmp_path):
    calls = []

    def transport(url, params, headers):
        calls.append(url)
        return (404, b"") if "/01h_" in url else (200, make_bi5([(0, 2000500, 2000250, 1.0, 1.0)]))

    client = DukascopyClient(transport=transport, cache_dir=tmp_path)
    md = client.fetch_bars(datetime(2024, 3, 5, 0), datetime(2024, 3, 5, 3))
    assert "/XAUUSD/2024/02/05/00h_ticks.bi5" in calls[0]
    assert len(md) == 2  # hour 01 missing (404)
    client.fetch_bars(datetime(2024, 3, 5, 0), datetime(2024, 3, 5, 1))
    assert len(calls) == 3  # second call served from cache


def test_oanda_parsing_and_token_header():
    seen = {}
    payload = {"candles": [
        {"time": "2024-03-05T00:00:00.000000000Z", "volume": 120, "complete": True,
         "mid": {"o": "2100.0", "h": "2101.0", "l": "2099.0", "c": "2100.5"},
         "bid": {"c": "2100.35"}, "ask": {"c": "2100.65"}},
        {"time": "2024-03-05T01:00:00.000000000Z", "volume": 90, "complete": False,
         "mid": {"o": "1", "h": "1", "l": "1", "c": "1"}, "bid": {"c": "1"}, "ask": {"c": "1"}},
    ]}

    def transport(url, params, headers):
        seen.update(headers)
        return 200, json.dumps(payload).encode()

    md = OandaClient("tok", transport=transport).fetch_candles("H1", ms(2024, 3, 5), ms(2024, 3, 5, 2))
    assert len(md) == 1  # incomplete candle dropped
    assert md.quote_agg["spread_mean"][0] == pytest.approx(0.30)
    assert seen["Authorization"] == "Bearer tok"
    book = parse_book({"orderBook": {"time": "2024-03-05T00:00:00Z", "price": "2100.0",
                                     "buckets": [{"price": "2099.0", "longCountPercent": "1.5",
                                                  "shortCountPercent": "0.5"}]}})
    assert book["long_pct"][0] == 1.5


def test_csv_roundtrip(tmp_path, synth):
    small = synth.slice(0, 50)
    save_csv(small, tmp_path / "x.csv")
    back = load_csv(tmp_path / "x.csv", "XAUUSD", 3600)
    np.testing.assert_allclose(back.close, small.close)
    assert back.ts.tolist() == small.ts.tolist()
    assert small.quote_agg and set(back.quote_agg) == set(small.quote_agg)  # QUOTES tier survives
    for k in small.quote_agg:
        np.testing.assert_allclose(back.quote_agg[k], small.quote_agg[k])
    assert back.capabilities.tier == small.capabilities.tier


def test_validation_flags_bad_bars():
    n = 5
    md = MarketData("XAUUSD", 3600, ts=np.array([0, 3600e3, 3600e3, 3 * 3600e3, 4 * 3600e3]),
                    open=np.full(n, 2000.0), high=np.array([2001, 2001, 1999, 2001, 2001.0]),
                    low=np.full(n, 1999.0), close=np.full(n, 2000.0), volume=np.array([1, 1, 1, -1, 1.0]))
    rep = validate_bars(md)
    assert not rep.ok
    assert rep.issues["ohlc_inconsistent"] == 1
    assert rep.issues["negative_volume"] == 1
    assert rep.issues["non_monotonic_or_duplicate_ts"] == 1
    assert rep.bad.tolist() == [False, False, True, True, False]


def test_validation_rejects_non_gold_prices():
    md = MarketData("XAUUSD", 3600, ts=np.array([0, 3600e3]), open=np.array([1.1, 1.1]), high=np.array([1.2, 1.2]),
                    low=np.array([1.0, 1.0]), close=np.array([1.1, 1.1]), volume=np.ones(2))
    assert validate_bars(md).issues["price_out_of_xauusd_range"] == 2


def test_instrument_calendar():
    assert not is_market_open(ms(2024, 3, 9, 12))            # Saturday
    assert is_market_open(ms(2024, 3, 6, 12))                # Wednesday
    assert not is_market_open(ms(2024, 3, 6, 22, 30))        # 17:30 New York (EST): rollover break
    assert is_market_open(ms(2024, 3, 6, 21, 30))            # 16:30 New York
    assert session_of(ms(2024, 7, 10, 13)) == "overlap"      # 14:00 London, 09:00 New York
    assert session_of(ms(2024, 7, 10, 2)) == "asia"
    assert minutes_to_london_fix(ms(2024, 1, 10, 10, 0)) == 30
    # Monday 12:00 UTC -> Thursday 12:00 UTC crosses Mon, Tue, Wed(x3) rollovers = 5
    assert rollover_crossings(ms(2024, 1, 8, 12), ms(2024, 1, 11, 12)) == 5
    assert XAUUSD.round_lots(0.237) == pytest.approx(0.23)
    assert XAUUSD.pnl_usd(2000, 2001, 1.0, 1) == pytest.approx(100.0)


def _candle_payload(month_start, hours, base, spread=0.0):
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    rec = np.zeros(len(hours), dtype=dt)
    for i, h in enumerate(hours):
        px = base + i
        rec[i] = (h * 3600, (px + spread) * 1000, (px + 0.5 + spread) * 1000, (px - 1 + spread) * 1000,
                  (px + 1 + spread) * 1000, 0.0 if h >= 24 * 2 and h < 24 * 2 + 3 else 1.5)
    return lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE)


def test_dukascopy_hourly_candles_mid_spread_and_closed_hours(tmp_path):
    from datetime import datetime, timezone
    # March 2024: the 1st is a Friday. Hours 0..71 cover Fri 00:00 UTC .. Sun 23:00 UTC.
    hours = list(range(72))
    calls = []

    def transport(url, params, headers):
        calls.append(url)
        if "/2024/02/BID_candles_hour_1" in url:
            return 200, _candle_payload(0, hours, 2000.0)
        if "/2024/02/ASK_candles_hour_1" in url:
            return 200, _candle_payload(0, hours, 2000.0, spread=0.3)
        return 404, b""

    c = DukascopyClient(transport=transport, cache_dir=tmp_path)
    md = c.fetch_hourly_candles(datetime(2024, 3, 1), datetime(2024, 3, 4))
    c.fetch_hourly_candles(datetime(2024, 3, 1), datetime(2024, 4, 1))  # month-boundary end
    assert not any("/2024/03/" in u for u in calls)  # April (zero-based 03) never requested
    assert all("/2024/02/" in u for u in calls)  # zero-based month
    assert md.source.startswith("dukascopy-candles") and not md.is_synthetic
    np.testing.assert_allclose(md.quote_agg["spread_mean"], 0.3, atol=1e-6)
    np.testing.assert_allclose(md.open[0], 2000.15, atol=1e-6)  # mid of bid 2000 and ask 2000.3
    # the weekend (Fri 21:00 UTC .. Sun 22:00 UTC in March, before US DST) is dropped
    from qts.core.instrument import is_market_open
    assert all(is_market_open(int(t)) or is_market_open(int(t) + 3_599_999) for t in md.ts)
    assert len(md) < 72
    # no tick-rule delta from candles -> order flow falls back to the OHLCV proxy, spread kept
    from qts.analysis.order_flow import OrderFlowEngine
    from qts.core.types import OrderFlowTier
    assert OrderFlowEngine().delta(md)[1] == OrderFlowTier.OHLCV
    # second call is served from the cache
    n_calls = len(calls)
    c.fetch_hourly_candles(datetime(2024, 3, 1), datetime(2024, 3, 4))
    assert len(calls) == n_calls


def _minute_payload(minutes, base, spread=0.0):
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    rec = np.zeros(len(minutes), dtype=dt)
    for i, m in enumerate(minutes):
        px = base + spread
        rec[i] = (m * 60, px * 1000, (px + 0.1) * 1000, (px - 0.2) * 1000, (px + 0.3) * 1000, 1.0)
    return lzma.compress(rec.tobytes(), format=lzma.FORMAT_ALONE)


def test_dukascopy_hourly_series_stitches_sources_with_uniform_columns(tmp_path):
    seen = {"month": 0, "minute": 0, "tick": 0}

    def transport(url, params, headers):
        if "_candles_hour_1" in url:
            seen["month"] += 1
            return 200, _candle_payload(0, list(range(24 * 29)), 2000.0, 0.3 if "ASK" in url else 0.0)
        if "_candles_min_1" in url:
            seen["minute"] += 1
            if "/2024/02/05/" in url:
                return 404, b""  # Tuesday's day file not published yet -> tick fallback
            return 200, _minute_payload(range(0, 24 * 60, 7), 2050.0, 0.4 if "ASK" in url else 0.0)
        seen["tick"] += 1
        return 200, make_bi5([(0, 2060500, 2060250, 1.0, 1.0), (1000, 2060600, 2060300, 1.0, 1.0)])

    c = DukascopyClient(transport=transport, cache_dir=tmp_path)
    md = c.fetch_hourly_series(datetime(2024, 2, 26), datetime(2024, 3, 6, 4))
    assert seen["month"] == 2 and seen["minute"] > 0 and seen["tick"] > 0
    assert set(md.quote_agg) == {"spread_mean", "spread_max"}  # no tick_rule_delta in any segment
    assert (np.diff(md.ts) > 0).all() and (md.ts % 3_600_000 == 0).all()
    assert md.ts[-1] < ms(2024, 3, 6, 4)
    from qts.core.instrument import is_market_open
    assert all(is_market_open(int(t)) or is_market_open(int(t) + 3_599_999) for t in md.ts)
    # minute-candle hours: spread = ask - bid = 0.4; tick hours: 0.25..0.30
    march4 = (md.ts >= ms(2024, 3, 4)) & (md.ts < ms(2024, 3, 5))
    np.testing.assert_allclose(md.quote_agg["spread_mean"][march4], 0.4, atol=1e-6)
    march5 = (md.ts >= ms(2024, 3, 5)) & (md.ts < ms(2024, 3, 6))
    assert march5.sum() > 0 and (md.quote_agg["spread_mean"][march5] < 0.35).all()


def test_recent_missing_hour_is_not_cached_as_empty(tmp_path):
    from datetime import timedelta
    calls = []

    def transport(url, params, headers):
        calls.append(url)
        return 404, b""

    c = DukascopyClient(transport=transport, cache_dir=tmp_path)
    recent = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    c.fetch_hour(recent)
    c.fetch_hour(recent)
    assert len(calls) == 2  # asked again: it may be published later
    old = datetime(2024, 3, 5, 22, tzinfo=timezone.utc)
    c.fetch_hour(old)
    c.fetch_hour(old)
    assert len(calls) == 3  # old empty hour is settled and cached
