"""Execution Engine: realistic simulated fills for XAU/USD (backtest and paper trading).

Bars are mid prices. Costs per fill (USD per oz):
  half_spread_t = max(measured spread_t, cfg.spread_usd) / 2  (x news_spread_mult on shock bars)
  slippage_t    = slippage_usd + slippage_vol_frac * ATR_t
  (both x stress_multiplier)
Entry (market, decided at close t-1): fill = open_t + side * (half_spread + slippage).
Stop (stop-market): triggers when mid touches the stop; fill = stop - side*(half_spread + slippage),
  or the bar open if price gapped through it (gap loss is realised in full).
Target (limit): triggers when mid trades through target + side*half_spread (the quote
  side must reach it); fill = target exactly.
Stop is checked before target inside the same bar (pessimistic).
Timeout / forced exit: close_t - side*(half_spread + slippage).
Commission: commission_per_lot_rt per lot round trip.
Swap: per lot per 17:00 New York rollover held, Wednesday triple.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qts.core.config import CostModel
from qts.core.instrument import XAUUSD, XauUsdSpec, rollover_crossings
from qts.core.types import MarketData


@dataclass
class PendingOrder:
    side: int
    lots: float
    stop_distance: float
    target_distance: float
    decision_bar: int
    horizon: int
    payload: object = None      # Decision object, opaque to the broker
    client_id: str = ""


@dataclass
class Position:
    id: int
    side: int
    lots: float
    entry_bar: int
    entry_ts: int
    entry_price: float
    stop: float
    target: float
    risk_per_oz: float
    exit_deadline_bar: int
    entry_cost_per_oz: float     # half spread + slippage paid at entry
    payload: object = None
    mae_px: float = 0.0
    mfe_px: float = 0.0

    @property
    def risk_usd(self) -> float:
        return self.risk_per_oz * self.lots * XAUUSD.contract_size


@dataclass
class Fill:
    position: Position
    exit_bar: int
    exit_ts: int
    exit_price: float
    reason: str
    pnl_usd: float
    costs_usd: float      # commission + spread + slippage (entry and exit)
    swap_usd: float
    r_multiple: float


class SimulatedBroker:
    def __init__(self, md: MarketData, costs: CostModel, atr: np.ndarray, shock: np.ndarray | None = None,
                 spec: XauUsdSpec = XAUUSD) -> None:
        self.md = md
        self.c = costs
        self.atr = atr
        self.shock = shock if shock is not None else np.zeros(len(md))
        self.spec = spec
        self._next_id = 1
        spread = md.quote_agg.get("spread_mean") if md.quote_agg else None
        self.spread = (np.maximum(np.asarray(spread, float), costs.spread_usd) if spread is not None
                       else np.full(len(md), costs.spread_usd))

    def half_spread(self, t: int) -> float:
        hs = self.spread[t] / 2 * (self.c.news_spread_mult if self.shock[t] > 0 else 1.0)
        return hs * self.c.stress_multiplier

    def slippage(self, t: int) -> float:
        return (self.c.slippage_usd + self.c.slippage_vol_frac * self.atr[t]) * self.c.stress_multiplier

    def commission(self, lots: float) -> float:
        return self.c.commission_per_lot_rt * lots * self.c.stress_multiplier

    def fill_entry(self, order: PendingOrder, t: int) -> Position:
        side = order.side
        friction = self.half_spread(t) + self.slippage(t)
        px = self.md.open[t] + side * friction
        pos = Position(
            id=self._next_id, side=side, lots=order.lots, entry_bar=t, entry_ts=int(self.md.ts[t]),
            entry_price=px, stop=px - side * order.stop_distance, target=px + side * order.target_distance,
            risk_per_oz=order.stop_distance, exit_deadline_bar=order.decision_bar + order.horizon,
            entry_cost_per_oz=friction, payload=order.payload)
        self._next_id += 1
        return pos

    def process_bar(self, pos: Position, t: int) -> Fill | None:
        md, s = self.md, pos.side
        o, h, lo, c = md.open[t], md.high[t], md.low[t], md.close[t]
        friction = self.half_spread(t) + self.slippage(t)
        if t > pos.entry_bar and (o - pos.stop) * s <= 0:
            pos.mae_px = max(pos.mae_px, (pos.entry_price - o) * s)
            return self._close(pos, t, o - s * friction, "sl_gap", friction)
        adverse = (pos.entry_price - lo) if s > 0 else (h - pos.entry_price)
        favour = (h - pos.entry_price) if s > 0 else (pos.entry_price - lo)
        pos.mae_px = max(pos.mae_px, adverse)
        if (lo <= pos.stop) if s > 0 else (h >= pos.stop):
            return self._close(pos, t, pos.stop - s * friction, "sl", friction)
        pos.mfe_px = max(pos.mfe_px, favour)
        hs = self.half_spread(t)
        if (h >= pos.target + hs) if s > 0 else (lo <= pos.target - hs):
            return self._close(pos, t, pos.target, "tp", 0.0)
        if t >= pos.exit_deadline_bar:
            return self._close(pos, t, c - s * friction, "timeout", friction)
        return None

    def force_close(self, pos: Position, t: int, reason: str) -> Fill:
        friction = self.half_spread(t) + self.slippage(t)
        return self._close(pos, t, self.md.close[t] - pos.side * friction, reason, friction)

    def mark_to_market(self, pos: Position, t: int) -> float:
        return self.spec.pnl_usd(pos.entry_price, self.md.close[t], pos.lots, pos.side)

    def _close(self, pos: Position, t: int, price: float, reason: str, exit_friction: float) -> Fill:
        exit_ts = int(self.md.ts[t]) + self.md.timeframe_sec * 1000 // 2
        gross = self.spec.pnl_usd(pos.entry_price, price, pos.lots, pos.side)
        commission = self.commission(pos.lots)
        swap_rate = self.c.swap_long_per_lot if pos.side > 0 else self.c.swap_short_per_lot
        swap = swap_rate * pos.lots * rollover_crossings(pos.entry_ts, exit_ts)
        pnl = gross - commission + swap
        friction_usd = (pos.entry_cost_per_oz + exit_friction) * pos.lots * self.spec.contract_size
        r = pnl / pos.risk_usd if pos.risk_usd > 0 else 0.0
        return Fill(pos, t, exit_ts, price, reason, pnl, commission + friction_usd, swap, r)
