"""Event-driven bar backtester for XAU/USD.

Timeline for bar t:
  1. (re)train the decision engine every ``retrain_every`` bars on data that is
     fully known before t (purged labels, see DecisionEngine.fit);
  2. fill the pending order at open_t (+ ``entry_delay`` bars in stress tests);
  3. manage open positions inside bar t (gap / stop / target / timeout);
  4. flatten before the weekend close if configured;
  5. mark to market, update the risk engine (daily loss, kill switch);
  6. decide at close_t; risk gates + sizing; queue the order for t+1.

Features are computed once over the whole series. This is legitimate only
because every engine is causal; tests/test_causality.py enforces that.

Post-exit excursions (``post_exit_mfe_r`` / ``post_exit_mae_r``) are filled in
after the run, for the error analysis of closed trades only. They are never
available to the decision engine.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from qts.analysis.order_flow import LIMITATIONS
from qts.backtest.metrics import compute_metrics
from qts.core.config import CostModel, RiskConfig, StrategyParams
from qts.core.instrument import NY, XAUUSD, is_market_open
from qts.core.types import MarketData, OrderFlowTier
from qts.data.validation import validate_bars
from qts.decision.engine import WARMUP, Decision, DecisionEngine
from qts.decision.features import FeatureSet
from qts.decision.labels import BarrierLabels
from qts.execution.simulator import Fill, PendingOrder, Position, SimulatedBroker
from qts.risk.manager import Order, RiskManager
from qts.storage.db import TradeRecord

log = logging.getLogger("qts.backtest")


@dataclass
class BacktestResult:
    trades: list[TradeRecord]
    equity: np.ndarray
    ts: np.ndarray
    metrics: dict
    meta: dict = field(default_factory=dict)
    decisions: list[Decision] = field(default_factory=list)


@dataclass
class PreparedData:
    md: MarketData
    fs: FeatureSet
    labels: dict[int, BarrierLabels]


def prepare(md: MarketData, params: StrategyParams, costs: CostModel | None = None,
            event_times_ms: np.ndarray | None = None) -> PreparedData:
    eng = DecisionEngine(params, costs, event_times_ms=event_times_ms)
    fs = eng.analyze(md)
    return PreparedData(md, fs, eng.label(md, fs))


def _friday_close_next(ts_ms: int, tf_ms: int) -> bool:
    ny = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).astimezone(NY)
    return ny.weekday() == 4 and not is_market_open(ts_ms + tf_ms)


class Backtester:
    def __init__(self, params: StrategyParams, costs: CostModel | None = None, risk: RiskConfig | None = None,
                 run_id: str = "bt", mode: str = "backtest", entry_delay: int = 0, seed: int = 0) -> None:
        self.params = params
        self.costs = costs or CostModel()
        self.risk_cfg = risk or RiskConfig()
        self.run_id = run_id
        self.mode = mode
        self.entry_delay = entry_delay
        self.seed = seed

    def run(self, data: PreparedData, start: int | None = None, end: int | None = None,
            keep_decisions: bool = False) -> BacktestResult:
        md, fs, labels = data.md, data.fs, data.labels
        p = self.params
        n = len(md)
        start = max(start if start is not None else 0, WARMUP + p.min_train)
        end = min(end if end is not None else n, n)
        eng = DecisionEngine(p, self.costs, seed=self.seed)
        risk = RiskManager(self.risk_cfg)
        broker = SimulatedBroker(md, self.costs, fs.atr, fs.blocks["regime"]["shock"])  # type: ignore[attr-defined]
        bad = validate_bars(md).bad
        tf_ms = md.timeframe_sec * 1000
        spreads = md.quote_agg.get("spread_mean") if md.quote_agg else None
        version = p.version_id()
        positions: list[Position] = []
        pending: list[tuple[int, PendingOrder]] = []
        fills: list[Fill] = []
        realized = self.risk_cfg.initial_equity
        equity = np.empty(max(0, end - start))
        decisions: list[Decision] = []
        n_signals = 0

        for t in range(start, end):
            # 1. walk-forward (re)training on the past only
            if t - eng.trained_until >= p.retrain_every:
                if not eng.fit(fs, labels, train_end=t):
                    eng.trained_until = t  # not enough data yet: retry after retrain_every bars
            # 2. fills at the open
            still = []
            for fill_bar, order in pending:
                if fill_bar == t:
                    if is_market_open(int(md.ts[t])) and not bad[t]:
                        pos = broker.fill_entry(order, t)
                        positions.append(pos)
                        risk.on_position_opened(pos.id, pos.side, pos.risk_usd)
                elif fill_bar > t:
                    still.append((fill_bar, order))
            pending = still
            # 3-4. exits
            keep = []
            for pos in positions:
                f = broker.process_bar(pos, t)
                if f is None and self.risk_cfg.flat_before_weekend and _friday_close_next(int(md.ts[t]), tf_ms):
                    f = broker.force_close(pos, t, "weekend")
                if f is None:
                    keep.append(pos)
                    continue
                fills.append(f)
                realized += f.pnl_usd
                risk.on_position_closed(pos.id, f.pnl_usd, t)
            positions = keep
            # 5. mark to market
            mtm = realized + sum(broker.mark_to_market(ps, t) for ps in positions)
            equity[t - start] = mtm
            risk.on_bar(t, int(md.ts[t]), mtm)
            if t >= end - 1:
                continue
            # 6. decision at the close
            d = eng.decide(md, fs, t)
            if keep_decisions:
                decisions.append(d)
            if d.action == "none":
                continue
            n_signals += 1
            side = 1 if d.action == "long" else -1
            fill_bar = t + 1 + self.entry_delay
            if fill_bar >= end or pending:
                continue
            gate = risk.check_entry(t, side, mtm, data_ok=not bad[t],
                                    market_open=is_market_open(int(md.ts[fill_bar])),
                                    spread_usd=float(spreads[t]) if spreads is not None else None)
            if not gate.allowed:
                continue
            lots, _ = risk.size_position(mtm, d.stop_distance, md.close[t], d.expected_return_r, d.ev_second_moment_r)
            if lots <= 0:
                continue
            order = Order(side, lots, md.close[t], d.stop_distance, d.target_distance, f"{self.run_id}-{t}")
            if not risk.validate_order(order, md.close[t]).allowed:
                continue
            pending.append((fill_bar, PendingOrder(side, lots, d.stop_distance, d.target_distance,
                                                   t + self.entry_delay, p.horizon, d, order.client_id)))
        for pos in positions:  # close anything still open at the end of the test window
            f = broker.force_close(pos, end - 1, "end_of_test")
            fills.append(f)
            realized += f.pnl_usd
        if len(equity):
            equity[-1] = realized

        trades = [self._record(f, md, version) for f in fills]
        self._post_exit(trades, md)
        ts = md.ts[start:end]
        tier = OrderFlowTier(fs.blocks["order_flow"].meta["tier"])
        meta = {
            "run_id": self.run_id, "mode": self.mode, "data_source": md.source, "synthetic": md.is_synthetic,
            "strategy_version": version, "start": start, "end": end, "bars": end - start,
            "order_flow_tier": tier.value, "order_flow_limitations": LIMITATIONS[tier],
            "signals": n_signals, "risk_events": risk.events,
            "calibration": eng.calibration_summary() if eng.ready else {},
            "entry_delay": self.entry_delay, "cost_stress": self.costs.stress_multiplier,
        }
        return BacktestResult(trades, equity, ts, compute_metrics(trades, equity, ts, self.risk_cfg.initial_equity),
                              meta, decisions)

    def _record(self, f: Fill, md: MarketData, version: str) -> TradeRecord:
        pos = f.position
        d: Decision = pos.payload  # type: ignore[assignment]
        ctx = d.context
        risk_oz = pos.risk_per_oz
        is_long = pos.side == 1
        return TradeRecord(
            run_id=self.run_id, mode=self.mode, data_source=md.source, strategy_version=version,
            symbol=XAUUSD.symbol, side=pos.side, entry_bar=pos.entry_bar, exit_bar=f.exit_bar,
            entry_ts=pos.entry_ts, exit_ts=f.exit_ts, entry_price=pos.entry_price, exit_price=f.exit_price,
            stop=pos.stop, target=pos.target, lots=pos.lots, risk_usd=pos.risk_usd, pnl_usd=f.pnl_usd,
            r_multiple=f.r_multiple, costs_usd=f.costs_usd, swap_usd=f.swap_usd, exit_reason=f.reason,
            mae_r=pos.mae_px / risk_oz, mfe_r=pos.mfe_px / risk_oz, regime=d.regime, vol_state=d.vol_state,
            session=int(ctx.get("session.session", -1)), hour_utc=int(ctx.get("session.hour_utc", -1)),
            prob=d.prob_long if is_long else d.prob_short, ev_r=d.expected_return_r,
            confidence=d.confidence_long if is_long else d.confidence_short, cost_r=d.cost_r,
            liquidity_score=d.liquidity_score, price_action_score=d.price_action_score,
            order_flow_score=d.order_flow_score, order_flow_proxy=int(d.order_flow_proxy),
            reasons=d.reasons, context=ctx)

    def _post_exit(self, trades: list[TradeRecord], md: MarketData) -> None:
        H = self.params.horizon
        for tr in trades:
            s = slice(tr.exit_bar + 1, min(len(md), tr.exit_bar + 1 + H))
            if s.start >= s.stop:
                continue
            risk_oz = tr.risk_usd / (tr.lots * XAUUSD.contract_size)
            if tr.side > 0:
                tr.post_exit_mfe_r = float((md.high[s].max() - tr.exit_price) / risk_oz)
                tr.post_exit_mae_r = float((tr.exit_price - md.low[s].min()) / risk_oz)
            else:
                tr.post_exit_mfe_r = float((tr.exit_price - md.low[s].min()) / risk_oz)
                tr.post_exit_mae_r = float((md.high[s].max() - tr.exit_price) / risk_oz)
