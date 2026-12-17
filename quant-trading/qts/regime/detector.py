"""Market Regime Detector.

Inputs computed per bar (window n = ``regime_n``):
  er        Kaufman efficiency ratio            (trend cleanliness, 0..1)
  slope_t   OLS slope t-stat of log price       (trend significance)
  slope_t_s same over n/4 bars                  (short-term direction)
  vol_pct   percentile of ATR/price over 500 bars
  vol_ratio mean TR(10) / mean TR(100)          (compression < 0.7 < expansion 1.3)
  shock     |r_t| / sigma_t >= 4 or range/ATR >= 3 with volume z >= 2.5
  flow_t    slope t-stat of cumulative delta    (accumulation vs distribution)
  p_turbulent  HMM filtered probability of the high-volatility state

Primary regime (highest priority first):
  7 news_shock   shock in the last 3 bars (price/volume proxy; an optional
                 user calendar of FOMC/CPI/NFP release times also marks it)
  3 breakout     vol_ratio < 0.7 within the last 20 bars, now > 1.2, |slope_t_s| > 2
  4 reversal     |slope_t| > 2 and slope_t_s of opposite sign with |.| > 2
  1/2 trending   |slope_t| > 2.5 and er > 0.3 (up / down)
  5/6 accumulation/distribution  ranging, vol_pct < 0.5, flow_t > 1.5 / < -1.5
  0 ranging      otherwise
Volatility state: 0 low (vol_pct < 0.2), 2 high (> 0.8 or p_turbulent > 0.7), else 1.

The HMM is fitted once on bars [1, hmm_fit_n); before ``hmm_fit_n``
p_turbulent = 0.5 (unknown). This keeps the output strictly causal.
"""
from __future__ import annotations

import numpy as np

from qts.analysis.order_flow import OrderFlowEngine
from qts.core.config import StrategyParams
from qts.core.indicators import (atr, efficiency_ratio, log_returns, rolling_mean, rolling_min,
                                 rolling_percentile_rank, rolling_slope_tstat, rolling_std,
                                 rolling_zscore, true_range)
from qts.core.types import FeatureBlock, MarketData
from qts.regime.hmm import GaussianHMM

REGIMES = {0: "ranging", 1: "trending_up", 2: "trending_down", 3: "breakout", 4: "reversal",
           5: "accumulation", 6: "distribution", 7: "news_shock"}
REGIME_CODES = {v: k for k, v in REGIMES.items()}
VOL_STATES = {0: "low", 1: "normal", 2: "high"}


class RegimeDetector:
    name = "regime"

    def __init__(self, params: StrategyParams | None = None, hmm_fit_n: int = 1500,
                 event_times_ms: np.ndarray | None = None) -> None:
        self.p = params or StrategyParams()
        self.hmm_fit_n = hmm_fit_n
        self.event_times_ms = (np.sort(np.asarray(event_times_ms, dtype=np.int64))
                               if event_times_ms is not None else None)

    def compute(self, md: MarketData) -> FeatureBlock:
        p = self.p
        n_win = p.regime_n
        c, h, lo, v = md.close, md.high, md.low, md.volume
        N = len(md)
        lc = np.log(c)
        er = np.nan_to_num(efficiency_ratio(c, n_win))
        slope = np.nan_to_num(rolling_slope_tstat(lc, n_win))
        slope_s = np.nan_to_num(rolling_slope_tstat(lc, max(5, n_win // 4)))
        a = atr(h, lo, c, p.atr_n)
        vol_pct = np.nan_to_num(rolling_percentile_rank(a / c, 500), nan=0.5)
        tr = true_range(h, lo, c)
        vol_ratio = np.nan_to_num(rolling_mean(tr, p.vol_short) / rolling_mean(tr, p.vol_long), nan=1.0)
        r = log_returns(c)
        sig = rolling_std(r, 50)
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.nan)
        vz = rolling_zscore(np.log(np.maximum(v, 1e-12)), 50)
        with np.errstate(invalid="ignore", divide="ignore"):
            shock_bar = (np.abs(r) / sig >= 4) | (((h - lo) / np.where(a > 0, a, np.nan) >= 3) & (vz >= 2.5))
        shock_bar = np.nan_to_num(shock_bar.astype(float)) > 0
        if self.event_times_ms is not None and len(self.event_times_ms):
            tf = md.timeframe_sec * 1000
            idx = np.searchsorted(self.event_times_ms, md.ts)
            nxt = self.event_times_ms[np.clip(idx, 0, len(self.event_times_ms) - 1)]
            shock_bar |= (nxt >= md.ts) & (nxt < md.ts + tf)
        recent_shock = shock_bar.copy()
        for lag in (1, 2):
            recent_shock[lag:] |= shock_bar[:-lag]
        delta, _, _ = OrderFlowEngine(p).delta(md)
        flow_t = np.nan_to_num(rolling_slope_tstat(np.cumsum(delta), n_win))
        min_ratio = np.nan_to_num(rolling_min(vol_ratio, 20), nan=1.0)

        p_turb = np.full(N, 0.5)
        X = np.column_stack([r, np.log(np.maximum((h - lo) / c, 1e-9))])
        if N > self.hmm_fit_n:
            hmm = GaussianHMM(p.hmm_states).fit(X[1:self.hmm_fit_n])
            post = hmm.filter(X[1:])
            p_turb[self.hmm_fit_n:] = post[self.hmm_fit_n - 1:, -1]

        regime = np.zeros(N)
        trend_up = (slope > 2.5) & (er > 0.3)
        trend_dn = (slope < -2.5) & (er > 0.3)
        breakout = (min_ratio < 0.7) & (vol_ratio > 1.2) & (np.abs(slope_s) > 2)
        reversal = (np.abs(slope) > 2) & (np.abs(slope_s) > 2) & (np.sign(slope) != np.sign(slope_s))
        ranging = ~(trend_up | trend_dn)
        accum = ranging & (vol_pct < 0.5) & (flow_t > 1.5)
        distr = ranging & (vol_pct < 0.5) & (flow_t < -1.5)
        for code, mask in ((6, distr), (5, accum), (2, trend_dn), (1, trend_up),
                           (4, reversal), (3, breakout), (7, recent_shock)):
            regime[mask] = code  # later assignments have priority
        vol_state = np.ones(N)
        vol_state[vol_pct < 0.2] = 0
        vol_state[(vol_pct > 0.8) | (p_turb > 0.7)] = 2

        cols = {
            "regime": regime, "vol_state": vol_state, "er": er, "slope_t": slope, "slope_t_short": slope_s,
            "vol_pct": vol_pct, "vol_ratio_reg": vol_ratio, "shock": shock_bar.astype(float),
            "flow_t": flow_t, "p_turbulent": p_turb,
        }
        return FeatureBlock(self.name, cols, categorical=("regime", "vol_state"),
                            meta={"hmm_fit_n": self.hmm_fit_n,
                                  "news_source": "calendar+proxy" if self.event_times_ms is not None
                                  else "price/volume proxy"})
