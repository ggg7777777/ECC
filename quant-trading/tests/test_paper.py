import math

import pytest

from qts.backtest.engine import Backtester, prepare
from qts.core.config import StrategyParams
from qts.data.synthetic import generate
from qts.data.http import DataSourceError
from qts.paper.trader import PaperTrader, append_bars
from qts.storage.db import TradeStore

P = StrategyParams(min_train=400, retrain_every=100, posterior_draws=60, min_confidence=0.55, min_ev_r=0.0)


class ReplayFeed:
    """Serves a recorded series one closed bar per call, like a live feed would."""

    def __init__(self, md, first: int):
        self.md, self.cursor, self.fail_next = md, first, False

    def __call__(self, since_ms):
        if self.fail_next:
            self.fail_next = False
            raise DataSourceError("simulated outage")
        out = self.md.slice(0, self.cursor)
        self.cursor = min(self.cursor + 1, len(self.md))
        return out if since_ms is None else out.slice(int((out.ts < since_ms).sum()), len(out))


def _now(feed):
    tf = feed.md.timeframe_sec * 1000
    return int(feed.md.ts[min(feed.cursor, len(feed.md)) - 1]) + 2 * tf


def test_refuses_synthetic_data_by_default():
    md = generate(300, seed=1)
    with pytest.raises(ValueError, match="synthetic"):
        PaperTrader(P, ReplayFeed(md, 300), TradeStore()).step()


def test_append_bars_skips_overlap():
    md = generate(50, seed=2)
    out = append_bars(md.slice(0, 30), md.slice(25, 40))
    assert len(out) == 40 and (out.ts == md.ts[:40]).all()


def test_paper_loop_matches_backtest_trades():
    md = generate(950, seed=4)
    first = 700
    feed = ReplayFeed(md, first)
    store = TradeStore()
    pt = PaperTrader(P, feed, store, allow_synthetic=True)
    while feed.cursor <= len(md):
        pt.step(_now(feed))
        if feed.cursor == len(md):
            pt.step(_now(feed))
            break
    pt.shutdown()
    paper = store.trades()
    bt = Backtester(P).run(prepare(md, P), start=first - 1)
    bt_closed = [t for t in bt.trades if t.exit_reason != "end_of_test"]
    paper_closed = [t for t in paper if t.exit_reason != "end_of_test"]
    assert len(bt_closed) > 3, "test needs some trades to be meaningful"
    # same entries, exits and PnL: the live loop adds no look-ahead and no logic drift
    key = lambda t: (t.entry_ts, t.side, t.exit_reason, round(t.pnl_usd, 6))  # noqa: E731
    common = set(map(key, bt_closed)) & set(map(key, paper_closed))
    assert len(common) >= 0.9 * len(bt_closed), (len(common), len(bt_closed), len(paper_closed))
    assert all(t.mode == "paper-synthetic-test" for t in paper)
    statuses = [r["body"]["status"] for r in store.reports("paper_status")]
    assert "ok" in statuses


def test_connection_loss_halts_entries_and_recovers():
    md = generate(900, seed=6)
    feed = ReplayFeed(md, 800)
    pt = PaperTrader(P, feed, TradeStore(), allow_synthetic=True)
    pt.step(_now(feed))
    feed.fail_next = True
    r = pt.step(_now(feed))
    assert r.status == "connection_lost" and not pt.risk.connected
    assert not pt.risk.check_entry(10**6, 1, pt.realized).allowed
    r = pt.step(_now(feed))
    assert pt.risk.connected and r.status in ("ok", "stale")


def test_stale_data_blocks_entries():
    md = generate(900, seed=6)
    feed = ReplayFeed(md, 800)
    pt = PaperTrader(P, feed, TradeStore(), allow_synthetic=True)
    far_future = int(md.ts[799]) + 50 * 3600 * 1000
    r = pt.step(far_future)
    assert r.status == "stale"
    assert not any(a.startswith("ORDER") for a in r.actions)
    assert math.isfinite(r.equity)


def test_stop_signal_during_shutdown_does_not_lose_trades():
    import os
    import signal

    md = generate(900, seed=6)
    feed = ReplayFeed(md, 820)
    store = TradeStore()
    pt = PaperTrader(P, feed, store, allow_synthetic=True)
    from test_learning import trade
    pt.awaiting.append((0, trade(-1.0)))  # a closed trade still waiting for its post-exit window
    original = pt._flush_awaiting

    def flush_with_second_signal(md_, force):
        os.kill(os.getpid(), signal.SIGINT)  # PM2 tree-kill: second SIGINT arrives mid-shutdown
        original(md_, force)

    pt._flush_awaiting = flush_with_second_signal

    def sleep(_):
        raise KeyboardInterrupt  # first stop signal

    before = signal.getsignal(signal.SIGINT)
    try:
        pt.run(poll_sec=0, sleep=sleep)  # must return normally
    finally:
        signal.signal(signal.SIGINT, before)
    assert signal.getsignal(signal.SIGINT) is before  # handlers restored
    assert len(store.trades()) == 1 and not pt.awaiting
