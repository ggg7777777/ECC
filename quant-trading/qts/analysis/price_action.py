"""Price Action Engine — quantitative definitions only (all causal).

Market structure uses minor swings (k bars each side), usable from their
confirmation bar. Let H*, L* be the last confirmed swing high/low.

* structure: +1 if last two swing highs AND lows are rising (HH+HL),
  -1 if both falling (LH+LL), else 0.
* break up at t: close_t > H* (H* not yet broken). With bias -1 -> CHoCH up,
  otherwise BOS up. Bias becomes +1. Symmetric for down.
* displacement: body_atr = |c-o|/ATR >= 1.2 and close in the outer 25% of
  the bar range in the body's direction.
* MSS: CHoCH on a displacement bar.
* FVG (bullish) at t: low_t > high_{t-2}, size/ATR >= 0.1. Active until
  fully filled (low <= gap bottom). Bearish symmetric.
* Order block (bullish): last bearish candle within 10 bars before a bullish
  BOS/CHoCH; zone [low, high]; invalidated by a close below the zone.
  Used as demand zone (bearish OB = supply zone).
* Rejection: wick share of range (lower wick - upper wick).
* Breakout: close beyond prior ``range_n``-bar extreme. False breakout:
  close back inside within ``false_break_m`` bars (flag set on the bar it
  becomes known).
* Compression / expansion: mean TR over ``vol_short`` / ``vol_long``.
* Velocity: (c_t - c_{t-n}) / (n ATR); acceleration: v_t - v_{t-n}.
* Relative volume: log(volume / rolling median 50).
* Reversion speed: AR(1) half-life of log price over 50 bars.
"""
from __future__ import annotations

import numpy as np

from qts.core.config import StrategyParams
from qts.core.indicators import (atr, rolling_ar1_half_life, rolling_max, rolling_mean,
                                 rolling_median, rolling_min, swing_points, true_range)
from qts.core.types import FeatureBlock, MarketData

DISPLACEMENT_BODY_ATR = 1.2


class PriceActionEngine:
    name = "price_action"

    def __init__(self, params: StrategyParams | None = None) -> None:
        self.p = params or StrategyParams()

    def compute(self, md: MarketData) -> FeatureBlock:
        p = self.p
        o, h, lo, c, v = md.open, md.high, md.low, md.close, md.volume
        n = len(md)
        a = atr(h, lo, c, p.atr_n)
        a_safe = np.where(a > 0, a, 1e-12)
        rng = np.maximum(h - lo, 1e-12)
        body_atr = np.abs(c - o) / a_safe
        close_pos = (c - lo) / rng
        disp_up = (body_atr >= DISPLACEMENT_BODY_ATR) & (c > o) & (close_pos >= 0.75)
        disp_dn = (body_atr >= DISPLACEMENT_BODY_ATR) & (c < o) & (close_pos <= 0.25)

        conf: dict[int, list[tuple[str, float]]] = {}
        for kind, series in (("high", h), ("low", lo)):
            idx, cf, price = swing_points(series, p.swing_k, kind)
            for cfi, pr in zip(cf, price):
                conf.setdefault(int(cfi), []).append((kind, float(pr)))

        cols = {k: np.zeros(n) for k in (
            "structure", "bias", "bos_up", "bos_dn", "choch_up", "choch_dn", "mss_up", "mss_dn",
            "bars_since_break", "disp_up", "disp_dn", "body_atr", "range_atr",
            "fvg_new_up", "fvg_new_dn", "fvg_size_atr", "in_bull_fvg", "in_bear_fvg",
            "bull_fvg_dist_atr", "bear_fvg_dist_atr",
            "in_bull_ob", "in_bear_ob", "bull_ob_dist_atr", "bear_ob_dist_atr",
            "rejection", "breakout_up", "breakout_dn", "false_break_up", "false_break_dn",
            "dist_swing_high_atr", "dist_swing_low_atr")}
        sh: list[float] = []
        sl: list[float] = []
        bias = 0
        h_star = l_star = np.nan
        h_broken = l_broken = True
        last_break = -10_000
        bull_fvg: list[tuple[float, float]] = []  # (bottom, top)
        bear_fvg: list[tuple[float, float]] = []
        bull_ob: list[tuple[float, float]] = []   # (low, high)
        bear_ob: list[tuple[float, float]] = []
        prior_hi = rolling_max(h, p.range_n)
        prior_lo = rolling_min(lo, p.range_n)
        pending_up: list[tuple[int, float]] = []
        pending_dn: list[tuple[int, float]] = []
        big = 50.0

        for t in range(n):
            at = a_safe[t]
            for kind, pr in conf.get(t, []):
                if kind == "high":
                    sh.append(pr); h_star = pr; h_broken = False
                else:
                    sl.append(pr); l_star = pr; l_broken = False
            if len(sh) >= 2 and len(sl) >= 2:
                up = sh[-1] > sh[-2] and sl[-1] > sl[-2]
                dn = sh[-1] < sh[-2] and sl[-1] < sl[-2]
                cols["structure"][t] = 1.0 if up else (-1.0 if dn else 0.0)

            if not h_broken and c[t] > h_star:
                h_broken = True
                key = "choch_up" if bias == -1 else "bos_up"
                cols[key][t] = 1.0
                if key == "choch_up" and disp_up[t]:
                    cols["mss_up"][t] = 1.0
                bias, last_break = 1, t
                for j in range(t - 1, max(-1, t - 11), -1):
                    if c[j] < o[j]:
                        bull_ob.append((lo[j], h[j]))
                        break
            if not l_broken and c[t] < l_star:
                l_broken = True
                key = "choch_dn" if bias == 1 else "bos_dn"
                cols[key][t] = 1.0
                if key == "choch_dn" and disp_dn[t]:
                    cols["mss_dn"][t] = 1.0
                bias, last_break = -1, t
                for j in range(t - 1, max(-1, t - 11), -1):
                    if c[j] > o[j]:
                        bear_ob.append((lo[j], h[j]))
                        break
            cols["bias"][t] = bias
            cols["bars_since_break"][t] = min(t - last_break, 500)
            cols["dist_swing_high_atr"][t] = (h_star - c[t]) / at if np.isfinite(h_star) else big
            cols["dist_swing_low_atr"][t] = (c[t] - l_star) / at if np.isfinite(l_star) else big

            # fair value gaps
            if t >= 2:
                if lo[t] > h[t - 2] and (lo[t] - h[t - 2]) / at >= 0.1:
                    bull_fvg.append((h[t - 2], lo[t]))
                    cols["fvg_new_up"][t] = 1.0
                    cols["fvg_size_atr"][t] = (lo[t] - h[t - 2]) / at
                if h[t] < lo[t - 2] and (lo[t - 2] - h[t]) / at >= 0.1:
                    bear_fvg.append((h[t], lo[t - 2]))
                    cols["fvg_new_dn"][t] = 1.0
                    cols["fvg_size_atr"][t] = -(lo[t - 2] - h[t]) / at
            bull_fvg = [g for g in bull_fvg if lo[t] > g[0]]
            bear_fvg = [g for g in bear_fvg if h[t] < g[1]]
            bull_ob = [z for z in bull_ob if c[t] >= z[0]]
            bear_ob = [z for z in bear_ob if c[t] <= z[1]]
            for zones, prefix, below in ((bull_fvg, "bull_fvg", True), (bear_fvg, "bear_fvg", False),
                                         (bull_ob, "bull_ob", True), (bear_ob, "bear_ob", False)):
                inside = any(z0 <= c[t] <= z1 for z0, z1 in zones)
                cols[f"in_{prefix}"][t] = float(inside)
                if below:
                    ds = [(c[t] - z1) / at for z0, z1 in zones if z1 <= c[t]]
                else:
                    ds = [(z0 - c[t]) / at for z0, z1 in zones if z0 >= c[t]]
                cols[f"{prefix}_dist_atr"][t] = 0.0 if inside else (min(ds) if ds else big)

            # breakout / false breakout
            if t >= p.range_n:
                ref_hi, ref_lo = prior_hi[t - 1], prior_lo[t - 1]
                if c[t] > ref_hi:
                    cols["breakout_up"][t] = 1.0
                    pending_up.append((t, ref_hi))
                if c[t] < ref_lo:
                    cols["breakout_dn"][t] = 1.0
                    pending_dn.append((t, ref_lo))
            still = []
            for t0, lvl in pending_up:
                if t > t0 and c[t] < lvl:
                    cols["false_break_up"][t] = 1.0
                elif t - t0 < p.false_break_m:
                    still.append((t0, lvl))
            pending_up = still
            still = []
            for t0, lvl in pending_dn:
                if t > t0 and c[t] > lvl:
                    cols["false_break_dn"][t] = 1.0
                elif t - t0 < p.false_break_m:
                    still.append((t0, lvl))
            pending_dn = still

        cols["disp_up"] = disp_up.astype(float)
        cols["disp_dn"] = disp_dn.astype(float)
        cols["body_atr"] = body_atr
        cols["range_atr"] = (h - lo) / a_safe
        upper = h - np.maximum(o, c)
        lower = np.minimum(o, c) - lo
        cols["rejection"] = (lower - upper) / rng

        nm = p.momentum_n
        vel = np.zeros(n)
        vel[nm:] = (c[nm:] - c[:-nm]) / (nm * a_safe[nm:])
        acc = np.zeros(n)
        acc[nm:] = vel[nm:] - vel[:-nm]
        cols["velocity"] = vel
        cols["acceleration"] = acc
        tr = true_range(h, lo, c)
        cols["vol_ratio"] = np.nan_to_num(rolling_mean(tr, p.vol_short) / rolling_mean(tr, p.vol_long), nan=1.0)
        med_v = rolling_median(v, 50)
        cols["rel_volume"] = np.nan_to_num(np.log(np.maximum(v, 1e-12) / np.where(med_v > 0, med_v, np.nan)))
        hl = rolling_ar1_half_life(np.log(c), 50)
        cols["reversion_half_life"] = np.log1p(np.nan_to_num(np.minimum(hl, 500.0), nan=500.0))
        return FeatureBlock(self.name, cols)


def price_action_evidence(block: FeatureBlock, t: int) -> float:
    """Display-only directional summary in [-1, 1]."""
    return float(np.clip(0.4 * block["bias"][t] + 0.3 * block["structure"][t]
                         + 0.3 * np.tanh(block["velocity"][t]), -1, 1))
