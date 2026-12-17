"""Synthetic bar generator — FOR TESTS AND PIPELINE EXERCISE ONLY.

Output is tagged ``source="synthetic..."`` and every report built on it prints
a banner saying the numbers are not market results. Never use it for real
trading decisions.

Model: two-state Markov regime (calm/turbulent) with GARCH(1,1)-style
volatility, a per-regime drift, lognormal volume linked to |return|, and a
taker-buy share that follows the bar return. Optionally injects a known
"liquidity sweep then reversal" effect so tests can check that the analysis
and learning engines can find a planted pattern.
"""
from __future__ import annotations

import numpy as np

from qts.core.instrument import is_market_open
from qts.core.types import MarketData


def market_timestamps(n: int, timeframe_sec: int, start_ms: int = 1_704_067_200_000) -> np.ndarray:
    """n bar-open times on the XAUUSD trading calendar (weekends and rollover break skipped)."""
    out = np.empty(n, dtype=np.int64)
    step = timeframe_sec * 1000
    t, i = start_ms, 0
    while i < n:
        if is_market_open(t):
            out[i] = t
            i += 1
        t += step
    return out


def generate(n: int = 5000, seed: int = 7, timeframe_sec: int = 3600, start_price: float = 2000.0,
             inject_sweep_reversal: bool = False, sweep_rate: float = 0.01,
             with_taker_volume: bool = False, with_quotes: bool = True) -> MarketData:
    rng = np.random.default_rng(seed)
    p_stay = np.array([0.995, 0.98])
    drift = np.array([0.0, 0.0])
    omega, alpha, beta = 1e-7, 0.08, 0.9  # ~0.22% per hourly bar in the calm state
    state = 0
    var = omega / (1 - alpha - beta)
    o = np.empty(n); h = np.empty(n); lo = np.empty(n); c = np.empty(n); v = np.empty(n); tb = np.empty(n)
    regime = np.empty(n, dtype=int)
    price = start_price
    trend_drift = 0.0
    reversal_left = 0
    reversal_dir = 0.0
    for t in range(n):
        if rng.random() > p_stay[state]:
            state = 1 - state
            trend_drift = rng.normal(0, 1e-4)
        regime[t] = state
        mult = 1.0 if state == 0 else 2.2
        sigma = np.sqrt(var) * mult
        mu = drift[state] + trend_drift
        if reversal_left > 0:
            mu += reversal_dir * 0.6 * sigma
            reversal_left -= 1
        r = mu + sigma * rng.standard_normal()
        open_ = price
        close = open_ * np.exp(r)
        up_ext = abs(rng.normal(0, 0.6 * sigma))
        dn_ext = abs(rng.normal(0, 0.6 * sigma))
        high = max(open_, close) * np.exp(up_ext)
        low = min(open_, close) * np.exp(-dn_ext)
        if inject_sweep_reversal and t > 30 and reversal_left == 0 and rng.random() < sweep_rate:
            side = 1 if rng.random() < 0.5 else -1
            ref = (h[t - 20:t].max() if side > 0 else lo[t - 20:t].min())
            if side > 0:
                high = max(high, ref * np.exp(0.5 * sigma))
                close = min(close, ref * np.exp(-0.3 * sigma))
                close = max(close, low)
            else:
                low = min(low, ref * np.exp(-0.5 * sigma))
                close = max(close, ref * np.exp(0.3 * sigma))
                close = min(close, high)
            high = max(high, open_, close)
            low = min(low, open_, close)
            reversal_left = 8
            reversal_dir = -float(side)
        vol = np.exp(rng.normal(np.log(1000), 0.3)) * (1 + 1.5 * abs(np.log(close / open_)) / max(sigma, 1e-9))
        share = 0.5 + 0.35 * np.tanh(np.log(close / open_) / max(sigma, 1e-9)) + rng.normal(0, 0.05)
        o[t], h[t], lo[t], c[t], v[t] = open_, high, low, close, vol
        tb[t] = np.clip(share, 0.02, 0.98) * vol
        price = close
        var = omega + alpha * ((r - mu) / mult) ** 2 + beta * var  # standardised shock keeps GARCH stationary
    ts = market_timestamps(n, timeframe_sec)
    md = MarketData(
        symbol="XAUUSD", timeframe_sec=timeframe_sec, ts=ts, open=o, high=h, low=lo, close=c, volume=v,
        taker_buy_volume=tb if with_taker_volume else None,
        quote_agg={"spread_mean": 0.2 + 0.1 * (regime == 1), "spread_max": 0.35 + 0.3 * (regime == 1),
                   "tick_rule_delta": (2 * tb - v) / 10.0} if with_quotes else None,
        source="synthetic" + (":sweep_reversal" if inject_sweep_reversal else ""),
    )
    md.regime_truth = regime  # type: ignore[attr-defined]  # ground truth for HMM tests
    return md
