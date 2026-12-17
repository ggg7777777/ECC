"""Order Flow Engine for XAU/USD.

Spot XAUUSD is OTC: there is no consolidated tape and no public order book.
The engine therefore runs in the highest mode the data genuinely supports
and labels everything else as unavailable (see DATA_AUDIT.md):

| tier      | delta source                                   | proxy? |
|-----------|------------------------------------------------|--------|
| OHLCV     | volume x close-location value (CLV)            | yes    |
| QUOTES    | tick-rule on mid-price changes (Dukascopy)     | yes (estimate) |
| BAR_DELTA | 2 x taker_buy - volume (COMEX GC export)       | no     |
| TRADES    | aggressor-tagged prints (COMEX GC export)      | no     |
| BOOK      | + recorded depth snapshots                     | no     |

Features (window W = ``of_window``):
  delta_ratio       delta / volume
  delta_z           rolling z-score of delta_ratio
  cvd_slope_t       OLS slope t-stat of CVD over W
  price_slope_t     OLS slope t-stat of log close over W
  cvd_divergence    tanh(price_slope_t/3) - tanh(cvd_slope_t/3)  (+ = bearish divergence)
  bear_div/bull_div close at W-bar extreme while CVD is not
  absorption        -delta_z * max(0, 1 - body_atr/0.5): strong one-sided flow with
                    little price progress (+ = sellers absorbed -> bullish)
  aggression        delta_z * body_atr (aggressive buying/selling that moved price)
  volume_z          rolling z of log volume (volume clusters)
  impact            body_atr / exp(rel volume): price move per unit relative volume
                    (low = liquidity absorbing flow; high = thin book / consumption)
  spread_z          z-score of measured spread (QUOTES+): liquidity withdrawal proxy
TRADES tier adds large_net, fp_imbalance, poc_pos; BOOK adds book_imbalance, depth_change.
"""
from __future__ import annotations

import numpy as np

from qts.core.config import StrategyParams
from qts.core.indicators import atr, rolling_max, rolling_min, rolling_slope_tstat, rolling_zscore
from qts.core.types import FeatureBlock, MarketData, OrderFlowTier

LIMITATIONS = {
    OrderFlowTier.OHLCV: "Delta is a CLV proxy from tick volume; no aggressor data, no book. Not an order-flow backtest.",
    OrderFlowTier.QUOTES: "Delta is a tick-rule estimate from quote changes; spread is measured. No trades, no book.",
    OrderFlowTier.BAR_DELTA: "Real bar delta (exchange futures). No footprint, no book.",
    OrderFlowTier.TRADES: "Real trades and footprint (exchange futures). No book.",
    OrderFlowTier.BOOK: "Trades plus recorded book snapshots.",
}


class OrderFlowEngine:
    name = "order_flow"

    def __init__(self, params: StrategyParams | None = None) -> None:
        self.p = params or StrategyParams()

    def delta(self, md: MarketData) -> tuple[np.ndarray, OrderFlowTier, bool]:
        tier = md.capabilities.tier
        if tier in (OrderFlowTier.TRADES, OrderFlowTier.BOOK) and md.trade_agg:
            return md.trade_agg["buy_vol"] - md.trade_agg["sell_vol"], tier, False
        if md.taker_buy_volume is not None:
            return 2 * md.taker_buy_volume - md.volume, OrderFlowTier.BAR_DELTA, False
        if md.quote_agg and md.quote_agg.get("tick_rule_delta") is not None:
            d = np.asarray(md.quote_agg["tick_rule_delta"], dtype=float)
            return np.clip(d, -md.volume, md.volume), OrderFlowTier.QUOTES, True
        rng = np.maximum(md.high - md.low, 1e-12)
        clv = (2 * md.close - md.high - md.low) / rng
        return md.volume * clv, OrderFlowTier.OHLCV, True

    def compute(self, md: MarketData) -> FeatureBlock:
        p = self.p
        W = p.of_window
        c, o, v = md.close, md.open, md.volume
        n = len(md)
        delta, tier, proxy = self.delta(md)
        a = atr(md.high, md.low, c, p.atr_n)
        a = np.where(a > 0, a, 1e-12)
        vol_safe = np.maximum(v, 1e-12)
        delta_ratio = delta / vol_safe
        delta_z = rolling_zscore(delta_ratio, W)
        cvd = np.cumsum(delta)
        cvd_t = np.nan_to_num(rolling_slope_tstat(cvd, W))
        px_t = np.nan_to_num(rolling_slope_tstat(np.log(c), W))
        body_atr = np.abs(c - o) / a
        log_v = np.log(vol_safe)
        volume_z = rolling_zscore(log_v, 50)
        cols: dict[str, np.ndarray] = {
            "delta_ratio": delta_ratio,
            "delta_z": delta_z,
            "cvd_slope_t": cvd_t,
            "price_slope_t": px_t,
            "cvd_divergence": np.tanh(px_t / 3) - np.tanh(cvd_t / 3),
            "absorption": -delta_z * np.maximum(0.0, 1.0 - body_atr / 0.5),
            "aggression": delta_z * body_atr,
            "volume_z": volume_z,
            "impact": body_atr / np.exp(np.clip(volume_z, -5, 5)),
        }
        hi_c, lo_c = rolling_max(c, W), rolling_min(c, W)
        hi_cvd, lo_cvd = rolling_max(cvd, W), rolling_min(cvd, W)
        with np.errstate(invalid="ignore"):
            cols["bear_div"] = np.nan_to_num(((c >= hi_c) & (cvd < hi_cvd)).astype(float))
            cols["bull_div"] = np.nan_to_num(((c <= lo_c) & (cvd > lo_cvd)).astype(float))
        if md.quote_agg and md.quote_agg.get("spread_mean") is not None:
            cols["spread_z"] = rolling_zscore(np.asarray(md.quote_agg["spread_mean"], float), 50)
        if md.trade_agg:
            ta = md.trade_agg
            cols["large_net"] = (ta["large_buy_vol"] - ta["large_sell_vol"]) / vol_safe
            cols["fp_imbalance"] = ta["fp_buy_imb_levels"] - ta["fp_sell_imb_levels"]
            cols["poc_pos"] = ta["poc_pos"]
        if md.book:
            bid, ask = md.book["bid_depth"], md.book["ask_depth"]
            tot = bid + ask
            with np.errstate(invalid="ignore", divide="ignore"):
                imb = np.where(tot > 0, (bid - ask) / tot, np.nan)
                dep = np.log(tot)
            change = np.zeros(n)
            change[1:] = np.diff(dep)
            cols["book_imbalance"] = np.nan_to_num(imb)
            cols["depth_change"] = np.nan_to_num(change)
            cols["book_available"] = np.isfinite(imb).astype(float)
        meta = {"tier": tier.value, "proxy": proxy, "limitations": LIMITATIONS[tier]}
        return FeatureBlock(self.name, {k: np.nan_to_num(val) for k, val in cols.items()}, meta=meta)


def order_flow_evidence(block: FeatureBlock, t: int) -> float:
    """Display-only directional summary in [-1, 1]; halved when the delta is a proxy."""
    raw = 0.4 * np.tanh(block["cvd_slope_t"][t] / 3) - 0.3 * block["cvd_divergence"][t] \
        + 0.3 * np.tanh(block["absorption"][t])
    return float(np.clip(raw * (0.5 if block.meta.get("proxy") else 1.0), -1, 1))
