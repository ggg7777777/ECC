"""Phase 8: paper trading on real XAU/USD data with simulated fills.

Each ``step(now_ms)``:
  1. Fetch the bars closed since the last step. On a fetch error, entries halt
     (RiskManager.set_connection(False)) and positions stay as they are until data comes back.
  2. Append them to the buffer, re-run the causal analysis (prefix-invariant, so old
     bars keep their old feature values) and check data quality and staleness.
  3. Run, for every new bar, exactly the per-bar sequence of the backtester: retrain on
     schedule, fill pending orders at the open, process exits, mark to market, update risk.
  4. Make a decision at the close of the newest bar only. Bars that arrive late in a
     catch-up batch are processed for exits but never traded (they are not "now").
  5. Write closed trades to the TradeStore once ``horizon`` bars after the exit exist
     (for post-exit MFE/MAE), plus a status report every step.

Nothing here sends orders to a broker. Fills are simulated with SimulatedBroker on the
real bars, so results are labelled ``mode="paper"``. Synthetic data is refused unless
``allow_synthetic=True`` (tests only), and such a run is labelled ``paper-synthetic-test``.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Callable

import numpy as np

from qts.backtest.engine import Backtester, _friday_close_next
from qts.core.config import CostModel, RiskConfig, StrategyParams
from qts.core.instrument import is_market_open
from qts.core.types import MarketData
from qts.decision.engine import Decision, DecisionEngine
from qts.execution.simulator import Fill, PendingOrder, Position, SimulatedBroker
from qts.data.validation import is_stale, validate_bars
from qts.risk.manager import Order, RiskManager
from qts.storage.db import TradeRecord, TradeStore

log = logging.getLogger(__name__)

Fetcher = Callable[[int | None], "MarketData | None"]
"""fetch(since_ts_ms) -> closed bars with ts >= since_ts_ms (full history when None)."""


def append_bars(md: MarketData, new: MarketData) -> MarketData:
    """Append bars strictly newer than md's last bar. Optional columns must match."""
    keep = new.ts > md.ts[-1]
    if not keep.any():
        return md
    if new.timeframe_sec != md.timeframe_sec:
        raise ValueError("timeframe mismatch")

    def cat(a, b):
        return np.concatenate([a, np.asarray(b)[keep]])

    def cat_group(ga, gb):
        if not ga:
            return ga
        if not gb or set(ga) != set(gb):
            raise ValueError("new bars lack columns the buffer has (data tier changed)")
        return {k: cat(ga[k], gb[k]) for k in ga}

    return replace(md, ts=cat(md.ts, new.ts), open=cat(md.open, new.open), high=cat(md.high, new.high),
                   low=cat(md.low, new.low), close=cat(md.close, new.close), volume=cat(md.volume, new.volume),
                   taker_buy_volume=(cat(md.taker_buy_volume, new.taker_buy_volume)
                                     if md.taker_buy_volume is not None else None),
                   quote_agg=cat_group(md.quote_agg, new.quote_agg), trade_agg=cat_group(md.trade_agg, new.trade_agg),
                   book=cat_group(md.book, new.book))


@dataclass
class StepResult:
    status: str                    # ok | connection_lost | no_new_data | stale | warming_up
    new_bars: int = 0
    decision: Decision | None = None
    actions: list[str] = field(default_factory=list)
    equity: float = float("nan")


class PaperTrader:
    def __init__(self, params: StrategyParams, fetch: Fetcher, store: TradeStore, costs: CostModel | None = None,
                 risk: RiskConfig | None = None, run_id: str = "paper", max_bars: int = 8000,
                 allow_synthetic: bool = False) -> None:
        self.p = params
        self.fetch = fetch
        self.store = store
        self.costs = costs or CostModel()
        self.risk_cfg = risk or RiskConfig()
        self.run_id = run_id
        self.max_bars = max_bars
        self.allow_synthetic = allow_synthetic
        self.mode = "paper"
        self.eng = DecisionEngine(params, self.costs)
        self.risk = RiskManager(self.risk_cfg)
        self.md: MarketData | None = None
        self.processed = -1           # last bar index fully processed
        self.positions: list[Position] = []
        self.pending: list[tuple[int, PendingOrder]] = []
        self.realized = self.risk_cfg.initial_equity
        self.awaiting: list[tuple[int, TradeRecord]] = []   # (exit_bar, record) waiting for post-exit bars
        self.equity_curve: list[tuple[int, float]] = []
        self.last_decision: Decision | None = None
        self._next_pos_id = 1
        self._recorder = Backtester(params, self.costs, self.risk_cfg, run_id=run_id, mode="paper")

    # ------------------------------------------------------------------ data
    def _ingest(self) -> tuple[str, int]:
        since = int(self.md.ts[-1]) + 1 if self.md is not None else None
        try:
            new = self.fetch(since)
        except Exception as exc:  # network, HTTP, parse: all mean "no trustworthy data now"
            log.error("[Paper] fetch failed: %s", exc)
            self.risk.set_connection(False)
            return "connection_lost", 0
        self.risk.set_connection(True)
        if new is None or len(new) == 0:
            return "no_new_data", 0
        if new.is_synthetic and not self.allow_synthetic:
            raise ValueError("paper trading refuses synthetic data: decisions must come from real market data")
        if new.is_synthetic:
            self.mode = "paper-synthetic-test"
            self._recorder.mode = self.mode
        if self.md is None:
            self.md = new
            return "ok", len(new)
        before = len(self.md)
        self.md = append_bars(self.md, new)
        added = len(self.md) - before
        self._trim()
        return ("ok" if added else "no_new_data"), added

    def _trim(self) -> None:
        """Drop the oldest bars once flat, shifting every stored bar index."""
        assert self.md is not None
        k = len(self.md) - self.max_bars
        if k <= 0 or self.positions or self.pending or self.awaiting:
            return
        self.md = self.md.slice(k, len(self.md))
        self.processed -= k
        self.eng.trained_until -= k
        self.risk.last_loss_bar -= k
        self.risk.pause_until_bar -= k

    # ------------------------------------------------------------------ loop
    def step(self, now_ms: int | None = None) -> StepResult:
        now_ms = int(time.time() * 1000) if now_ms is None else now_ms
        status, added = self._ingest()
        if self.md is None:
            return StepResult(status)
        md = self.md
        n = len(md)
        fs = self.eng.analyze(md)
        labels = self.eng.label(md, fs)
        broker = SimulatedBroker(md, self.costs, fs.atr, fs.blocks["regime"]["shock"])  # type: ignore[attr-defined]
        broker._next_id = self._next_pos_id
        bad = validate_bars(md).bad
        stale = is_stale(int(md.ts[-1]), now_ms, md.timeframe_sec, self.risk_cfg.stale_data_bars)
        spreads = md.quote_agg.get("spread_mean") if md.quote_agg else None
        tf_ms = md.timeframe_sec * 1000
        res = StepResult(status, added)

        if self.processed < 0:                       # first step: history is context, not trades
            self.processed = n - 2
            if n - 1 >= self.p.min_train:
                self.eng.fit(fs, labels, train_end=n - 1)
        mtm = self.realized + sum(broker.mark_to_market(ps, n - 1) for ps in self.positions)
        for t in range(self.processed + 1, n):
            if t - self.eng.trained_until >= self.p.retrain_every:
                if not self.eng.fit(fs, labels, train_end=t):
                    self.eng.trained_until = t
            still = []
            for fill_bar, order in self.pending:
                if fill_bar == t:
                    if is_market_open(int(md.ts[t])) and not bad[t]:
                        pos = broker.fill_entry(order, t)
                        self.positions.append(pos)
                        self.risk.on_position_opened(pos.id, pos.side, pos.risk_usd)
                        res.actions.append(f"FILL {'long' if pos.side > 0 else 'short'} {pos.lots} lots "
                                           f"@ {pos.entry_price:.2f} stop {pos.stop:.2f} target {pos.target:.2f}")
                    else:
                        res.actions.append(f"order {order.client_id} cancelled: market closed or bad bar")
                elif fill_bar > t:
                    still.append((fill_bar, order))
            self.pending = still
            keep = []
            for pos in self.positions:
                f = broker.process_bar(pos, t)
                if f is None and self.risk_cfg.flat_before_weekend and _friday_close_next(int(md.ts[t]), tf_ms):
                    f = broker.force_close(pos, t, "weekend")
                if f is None:
                    keep.append(pos)
                    continue
                self._on_fill(f, md, t, res)
            self.positions = keep
            mtm = self.realized + sum(broker.mark_to_market(ps, t) for ps in self.positions)
            self.equity_curve.append((int(md.ts[t]), mtm))
            self.risk.on_bar(t, int(md.ts[t]), mtm)
        self.processed = n - 1
        self._next_pos_id = broker._next_id
        res.equity = mtm
        self._flush_awaiting(md, force=False)

        if added:
            t = n - 1
            d = self.eng.decide(md, fs, t)
            self.last_decision = d
            res.decision = d
            if not self.eng.ready:
                res.status = "warming_up"
            elif d.action != "none" and not self.pending:
                self._try_enter(d, t, mtm, bad, stale, spreads, md, res)
        if stale and res.status == "ok":
            res.status = "stale"
        self.store.save_report("paper_status", now_ms, self.p.version_id(), {
            "run_id": self.run_id, "mode": self.mode, "status": res.status, "bars": n, "new_bars": added,
            "last_bar_ts": int(md.ts[-1]), "equity": mtm, "realized": self.realized,
            "open_positions": len(self.positions), "pending": len(self.pending), "kill_switch": self.risk.killed,
            "connected": self.risk.connected, "stale": stale, "actions": res.actions,
            "risk_events": self.risk.events[-10:],
            "decision": None if res.decision is None else {
                "action": res.decision.action, "ev_long_r": res.decision.ev_long_r,
                "ev_short_r": res.decision.ev_short_r, "regime": res.decision.regime,
                "reasons": res.decision.reasons}})
        log.info("[Paper] %s bars=%d new=%d equity=%.2f actions=%s", res.status, n, added, mtm, res.actions)
        return res

    def _try_enter(self, d: Decision, t: int, mtm: float, bad: np.ndarray, stale: bool, spreads,
                   md: MarketData, res: StepResult) -> None:
        side = 1 if d.action == "long" else -1
        next_open = int(md.ts[t]) + md.timeframe_sec * 1000
        gate = self.risk.check_entry(t, side, mtm, data_ok=not bad[t], stale=stale,
                                     market_open=is_market_open(next_open),
                                     spread_usd=float(spreads[t]) if spreads is not None else None)
        if not gate.allowed:
            res.actions.append(f"signal {d.action} blocked by risk: {'; '.join(gate.reasons)}")
            return
        lots, _ = self.risk.size_position(mtm, d.stop_distance, md.close[t], d.expected_return_r,
                                          d.ev_second_moment_r)
        if lots <= 0:
            res.actions.append(f"signal {d.action} sized to zero lots")
            return
        order = Order(side, lots, md.close[t], d.stop_distance, d.target_distance, f"{self.run_id}-{int(md.ts[t])}")
        chk = self.risk.validate_order(order, md.close[t])
        if not chk.allowed:
            res.actions.append(f"order rejected: {'; '.join(chk.reasons)}")
            return
        self.pending.append((t + 1, PendingOrder(side, lots, d.stop_distance, d.target_distance, t, self.p.horizon,
                                                 d, order.client_id)))
        res.actions.append(f"ORDER {d.action} {lots} lots at next open (EV {d.expected_return_r:+.3f}R)")

    def _on_fill(self, f: Fill, md: MarketData, t: int, res: StepResult) -> None:
        self.realized += f.pnl_usd
        self.risk.on_position_closed(f.position.id, f.pnl_usd, t)
        rec = self._recorder._record(f, md, self.p.version_id())
        rec.mode = self.mode
        self.awaiting.append((f.exit_bar, rec))
        res.actions.append(f"EXIT {f.reason} pnl {f.pnl_usd:+.2f} USD ({f.r_multiple:+.2f}R)")

    def _flush_awaiting(self, md: MarketData, force: bool) -> None:
        ready = [i for i, (b, _) in enumerate(self.awaiting) if force or len(md) - 1 - b >= self.p.horizon]
        if not ready:
            return
        recs = [self.awaiting[i][1] for i in ready]
        self._recorder._post_exit(recs, md)
        self.store.insert_trades(recs)
        self.awaiting = [a for i, a in enumerate(self.awaiting) if i not in set(ready)]

    def shutdown(self) -> None:
        """Persist trades still waiting for post-exit bars (post-exit stats then cover fewer bars)."""
        if self.md is not None:
            self._flush_awaiting(self.md, force=True)

    def run(self, poll_sec: float = 60.0, max_steps: int | None = None,
            sleep: Callable[[float], None] = time.sleep) -> None:
        """Poll until max_steps or a stop signal. SIGINT/SIGTERM end the loop. Further signals
        during shutdown are ignored (process managers such as PM2 signal the whole process tree,
        so a second SIGINT usually follows), so trades waiting for post-exit bars are not lost."""
        steps = 0
        restore = _stop_on_sigterm()
        try:
            while max_steps is None or steps < max_steps:
                self.step()
                steps += 1
                sleep(poll_sec)
        except KeyboardInterrupt:
            log.warning("[Paper] stop requested: saving state")
        finally:
            _ignore_stop_signals()
            try:
                self.shutdown()
            finally:
                restore()
        log.warning("[Paper] stopped cleanly after %d steps", steps)


def _in_main_thread() -> bool:
    import threading
    return threading.current_thread() is threading.main_thread()


def _stop_on_sigterm() -> Callable[[], None]:
    """SIGINT/SIGTERM end the loop once (as KeyboardInterrupt) and are ignored from then on.
    Returns a function that restores the previous handlers."""
    import signal
    if not _in_main_thread():
        return lambda: None
    old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def on_stop(signum, frame):
        _ignore_stop_signals()  # first thing: a second signal (tree kill) must not interrupt the cleanup
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)

    def restore() -> None:
        for sig, handler in old.items():
            signal.signal(sig, handler)
    return restore


def _ignore_stop_signals() -> None:
    import signal
    if _in_main_thread():
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)


# ---------------------------------------------------------------------- real-data fetchers
def dukascopy_fetcher(client, timeframe_sec: int = 3600, history_days: int = 400) -> Fetcher:
    """Closed bars only: the current, still-forming bar is never requested. For 1h bars the
    history comes from candle files (few requests under Dukascopy's rate limit) and new hours
    from tick files. An empty range (weekend, hour not closed yet) means no new data, not an outage."""
    from qts.data.http import NoDataError

    def fetch(since_ms: int | None) -> MarketData | None:
        now = datetime.now(timezone.utc)
        end = datetime.fromtimestamp((int(now.timestamp()) // timeframe_sec) * timeframe_sec, tz=timezone.utc)
        start = (datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc) if since_ms is not None
                 else end - timedelta(days=history_days))
        if start >= end:
            return None
        try:
            if timeframe_sec == 3600:
                return client.fetch_hourly_series(start, end)
            return client.fetch_bars(start, end, timeframe_sec)
        except NoDataError:
            return None
    return fetch


def oanda_fetcher(client, granularity: str = "H1", history_days: int = 400) -> Fetcher:
    """OANDA's parser already drops incomplete candles."""
    def fetch(since_ms: int | None) -> MarketData:
        end = int(time.time() * 1000)
        start = since_ms if since_ms is not None else end - history_days * 86_400_000
        return client.fetch_candles(granularity, start, end)
    return fetch
