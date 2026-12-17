"""Liquidity Analysis Engine.

Definitions (all causal; a swing is usable only from its confirmation bar):

* Swing high/low: fractal pivot with ``k`` bars each side (minor = internal
  liquidity) or ``K`` bars (major = external liquidity).
* Buy-side liquidity (BSL): resting stops above unswept swing highs.
  Sell-side liquidity (SSL): below unswept swing lows.
* Pools / equal highs-lows: single-linkage clustering of unswept swing prices
  with gap <= ``eq_tol_atr * ATR_t`` (volatility-adjusted distance). A pool
  with >= 2 members is an equal-highs/lows pool. Pool level = most extreme
  member (stops sit beyond it).
* Taken (sweep): ``high_t > level`` (BSL) / ``low_t < level`` (SSL).
  Grab: taken and the bar closes back inside the level (rejection).
  Stop hunt: a grab of an equal-highs/lows pool (>= 2 members).
* Inducement: count of internal-only pools between price and the nearest
  external pool on that side.
* Liquidity void: a low-volume node of the rolling volume profile
  (density < 20% of median bin) between price and the nearest pool.
* Level density: Gaussian KDE of active swing prices, bandwidth 0.5·ATR,
  weights decaying with age (half-life 100 bars).

Probability that a pool at log-distance ``d`` is touched within ``H`` bars,
for driftless Brownian log-price with per-bar volatility ``sigma``
(reflection principle):

    P(hit) = 2 · (1 − Φ(α · d / (σ √H)))

``α`` = 1 in theory; ``fit_hit_scale`` estimates it by maximum likelihood on
past data so the probability is calibrated to the instrument's history
(fat tails and mean reversion make α ≠ 1 in practice).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

from qts.core.config import StrategyParams
from qts.core.indicators import atr, log_returns, rolling_std, swing_points
from qts.core.types import FeatureBlock, MarketData


@dataclass
class _Swing:
    price: float
    idx: int
    major: bool


def hit_probability(distance_log: np.ndarray, sigma: np.ndarray, horizon: int, scale: float = 1.0) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        z = scale * np.abs(distance_log) / (sigma * np.sqrt(horizon))
    p = 2.0 * (1.0 - stats.norm.cdf(z))
    return np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), np.nan)


def cluster_levels(prices: np.ndarray, tol: float) -> list[np.ndarray]:
    """Single-linkage 1-D clustering: sorted neighbours closer than ``tol`` share a cluster."""
    if len(prices) == 0:
        return []
    order = np.argsort(prices)
    sp = prices[order]
    breaks = np.nonzero(np.diff(sp) > tol)[0] + 1
    return [order[g] for g in np.split(np.arange(len(sp)), breaks)]


class LiquidityEngine:
    name = "liquidity"

    def __init__(self, params: StrategyParams | None = None, hit_scale: float = 1.0) -> None:
        self.p = params or StrategyParams()
        self.hit_scale = hit_scale

    def compute(self, md: MarketData) -> FeatureBlock:
        p = self.p
        n = len(md)
        h, lo, c = md.high, md.low, md.close
        a = atr(h, lo, c, p.atr_n)
        sigma = rolling_std(log_returns(c), 50)
        sigma = np.where(np.isfinite(sigma), sigma, a / c)

        confirms: dict[int, list[tuple[str, _Swing]]] = {}
        for kind, series in (("high", h), ("low", lo)):
            for k, major in ((p.swing_k, False), (p.swing_k_major, True)):
                idx, conf, price = swing_points(series, k, kind)
                for i, cf, pr in zip(idx, conf, price):
                    confirms.setdefault(int(cf), []).append((kind, _Swing(float(pr), int(i), major)))

        names = [
            "bsl_dist_atr", "ssl_dist_atr", "bsl_pool_size", "ssl_pool_size",
            "bsl_external", "ssl_external", "bsl_p_hit", "ssl_p_hit",
            "bsl_density", "ssl_density", "bsl_inducement_n", "ssl_inducement_n",
            "ext_bsl_dist_atr", "ext_ssl_dist_atr",
            "bsl_taken", "ssl_taken", "bsl_grab", "ssl_grab", "bsl_stop_hunt", "ssl_stop_hunt",
            "bsl_sweep_depth_atr", "ssl_sweep_depth_atr", "bsl_taken_external", "ssl_taken_external",
            "grab_decay", "void_above", "void_below", "vp_poc_dist_atr", "vp_value_pos",
            "pools_above_3atr", "pools_below_3atr",
        ]
        out = {k: np.zeros(n) for k in names}
        highs: list[_Swing] = []
        lows: list[_Swing] = []
        grab_state = 0.0
        decay = np.exp(-1.0 / 5.0)
        big = 50.0  # distance cap (ATR units) when no pool exists

        vp_poc, vp_pos, void_up, void_dn = self._volume_profile(md, a)
        out["vp_poc_dist_atr"] = vp_poc
        out["vp_value_pos"] = vp_pos

        for t in range(n):
            for kind, sw in confirms.get(t, []):
                (highs if kind == "high" else lows).append(sw)
            at = a[t] if a[t] > 0 else 1e-12
            tol = p.eq_tol_atr * at

            # --- sweeps on this bar (pools are evaluated before removal) ---
            grab_state *= decay
            for side, book in (("bsl", highs), ("ssl", lows)):
                if side == "bsl":
                    taken = [s for s in book if h[t] > s.price]
                else:
                    taken = [s for s in book if lo[t] < s.price]
                if not taken:
                    continue
                prices = np.array([s.price for s in book])
                out[f"{side}_taken"][t] = 1.0
                if side == "bsl":
                    depth = h[t] - min(s.price for s in taken)
                    grabbed = [s for s in taken if c[t] < s.price]
                else:
                    depth = max(s.price for s in taken) - lo[t]
                    grabbed = [s for s in taken if c[t] > s.price]
                out[f"{side}_sweep_depth_atr"][t] = depth / at
                out[f"{side}_taken_external"][t] = float(any(s.major for s in taken))
                if grabbed:
                    out[f"{side}_grab"][t] = 1.0
                    out[f"{side}_stop_hunt"][t] = float(
                        any(np.sum(np.abs(prices - s.price) <= tol) >= 2 for s in grabbed))
                    grab_state += -1.0 if side == "bsl" else 1.0
                taken_ids = {id(s) for s in taken}
                book[:] = [s for s in book if id(s) not in taken_ids]
            out["grab_decay"][t] = grab_state

            highs[:] = [s for s in highs if t - s.idx <= p.liq_lookback]
            lows[:] = [s for s in lows if t - s.idx <= p.liq_lookback]

            # --- pools relative to the close ---
            for side, book, sign in (("bsl", highs, 1.0), ("ssl", lows, -1.0)):
                rel = [s for s in book if (s.price - c[t]) * sign > 0]
                if not rel:
                    out[f"{side}_dist_atr"][t] = big
                    out[f"ext_{side}_dist_atr"][t] = big
                    continue
                prices = np.array([s.price for s in rel])
                majors = np.array([s.major for s in rel])
                ages = np.array([t - s.idx for s in rel], dtype=float)
                clusters = cluster_levels(prices, tol)
                levels = np.array([prices[g].max() if sign > 0 else prices[g].min() for g in clusters])
                nearest = int(np.argmin(np.abs(levels - c[t])))
                g = clusters[nearest]
                level = levels[nearest]
                out[f"{side}_dist_atr"][t] = abs(level - c[t]) / at
                out[f"{side}_pool_size"][t] = len(g)
                out[f"{side}_external"][t] = float(majors[g].any())
                out[f"{side}_p_hit"][t] = hit_probability(np.array([np.log(level / c[t])]), np.array([sigma[t]]),
                                                          p.horizon, self.hit_scale)[0]
                bw = 0.5 * at
                w = 0.5 ** (ages / 100.0)
                out[f"{side}_density"][t] = float(np.sum(w * np.exp(-0.5 * ((prices - level) / bw) ** 2)))
                ext_levels = [levels[i] for i, gg in enumerate(clusters) if majors[gg].any()]
                if ext_levels:
                    ext = min(ext_levels, key=lambda x: abs(x - c[t]))
                    out[f"ext_{side}_dist_atr"][t] = abs(ext - c[t]) / at
                    out[f"{side}_inducement_n"][t] = sum(
                        1 for i, L in enumerate(levels)
                        if not majors[clusters[i]].any() and abs(L - c[t]) < abs(ext - c[t]))
                else:
                    out[f"ext_{side}_dist_atr"][t] = big
                out[f"pools_{'above' if sign > 0 else 'below'}_3atr"][t] = float(np.sum(np.abs(levels - c[t]) <= 3 * at))
            out["void_above"][t] = float(void_up[t] is not None and void_up[t] < c[t] + out["bsl_dist_atr"][t] * at)
            out["void_below"][t] = float(void_dn[t] is not None and void_dn[t] > c[t] - out["ssl_dist_atr"][t] * at)

        return FeatureBlock(self.name, out, meta={"hit_scale": self.hit_scale})

    def _volume_profile(self, md: MarketData, a: np.ndarray):
        """Rolling volume profile; each bar's volume is spread uniformly over [low, high].

        For XAUUSD the volume is broker tick volume (activity proxy), see DATA_AUDIT.md.
        """
        p = self.p
        n = len(md)
        W, B = p.profile_window, p.profile_bins
        poc_dist = np.zeros(n)
        pos = np.full(n, 0.5)
        void_up: list[float | None] = [None] * n
        void_dn: list[float | None] = [None] * n
        for t in range(n):
            s = max(0, t - W + 1)
            hi, lo, vol = md.high[s:t + 1], md.low[s:t + 1], md.volume[s:t + 1]
            top, bot = hi.max(), lo.min()
            if top <= bot:
                continue
            edges = np.linspace(bot, top, B + 1)
            ov = np.clip(np.minimum(hi[:, None], edges[None, 1:]) - np.maximum(lo[:, None], edges[None, :-1]), 0, None)
            rng = np.maximum(hi - lo, 1e-12)[:, None]
            dens = (ov / rng * vol[:, None]).sum(axis=0)
            centres = (edges[:-1] + edges[1:]) / 2
            ct = md.close[t]
            poc_dist[t] = (ct - centres[np.argmax(dens)]) / (a[t] or 1e-12)
            cum = np.cumsum(dens)
            pos[t] = float(np.interp(ct, centres, cum / cum[-1])) if cum[-1] > 0 else 0.5
            thr = 0.2 * np.median(dens)
            low_nodes = centres[dens < thr]
            above = low_nodes[low_nodes > ct]
            below = low_nodes[low_nodes < ct]
            void_up[t] = float(above.min()) if len(above) else None
            void_dn[t] = float(below.max()) if len(below) else None
        return poc_dist, pos, void_up, void_dn


def fit_hit_scale(md: MarketData, block: FeatureBlock, horizon: int, end: int, side: str = "bsl",
                  atr_n: int = 14) -> float:
    """MLE of α in P(hit) = 2(1-Φ(α z)) using bars < end - horizon (labels fully observed)."""
    c, h, lo = md.close, md.high, md.low
    dist = block[f"{side}_dist_atr"]
    a = atr(h, lo, c, atr_n)
    sigma = rolling_std(log_returns(c), 50)
    zs, hits = [], []
    for t in range(60, max(60, end - horizon)):
        if dist[t] >= 50 or not np.isfinite(sigma[t]) or sigma[t] <= 0:
            continue
        level = c[t] + dist[t] * a[t] if side == "bsl" else c[t] - dist[t] * a[t]
        if level <= 0:
            continue
        fut = slice(t + 1, t + 1 + horizon)
        hit = (h[fut].max() >= level) if side == "bsl" else (lo[fut].min() <= level)
        zs.append(abs(np.log(level / c[t])) / (sigma[t] * np.sqrt(horizon)))
        hits.append(float(hit))
    if len(zs) < 50:
        return 1.0
    z, y = np.array(zs), np.array(hits)

    def nll(alpha: float) -> float:
        pr = np.clip(2 * (1 - stats.norm.cdf(alpha * z)), 1e-9, 1 - 1e-9)
        return -float(np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr)))

    return float(optimize.minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)


def liquidity_evidence(block: FeatureBlock, t: int) -> float:
    """Display-only directional summary in [-1, 1] (+ = bullish). Not used for decisions."""
    diff = block["bsl_p_hit"][t] - block["ssl_p_hit"][t]
    return float(np.clip(0.5 * diff + 0.5 * np.tanh(block["grab_decay"][t]), -1, 1))
