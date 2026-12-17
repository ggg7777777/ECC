import numpy as np
import pytest

from qts.backtest.engine import Backtester, prepare
from qts.backtest.metrics import compute_metrics, max_drawdown
from qts.backtest.validation import (GateConfig, ValidationPipeline, deflated_sharpe, monte_carlo,
                                     paired_improvement, promotion_decision)
from qts.core.config import CostModel, RiskConfig, StrategyParams
from qts.core.types import MarketData
from qts.execution.simulator import PendingOrder, SimulatedBroker
from qts.risk.manager import Order, RiskManager, trading_day
from qts.storage.db import TradeStore


# ------------------------------------------------------------------ risk
def test_kill_switch_latches_and_blocks():
    rm = RiskManager(RiskConfig(max_drawdown=0.1))
    rm.on_bar(0, 0, 100_000)
    rm.on_bar(1, 3_600_000, 89_000)
    assert rm.killed
    rm.on_bar(2, 7_200_000, 99_000)  # recovery does not unlatch
    chk = rm.check_entry(3, 1, 99_000)
    assert not chk.allowed and any("kill switch" in r for r in chk.reasons)
    rm.reset_kill_switch("operator review")
    assert rm.check_entry(3, 1, 99_000).allowed


def test_daily_loss_cooldown_streak_and_hedging():
    cfg = RiskConfig(max_daily_loss=0.02, cooldown_bars_after_loss=3, consecutive_loss_limit=2,
                     consecutive_loss_pause_bars=10)
    rm = RiskManager(cfg)
    rm.on_bar(0, 0, 100_000)
    assert not rm.check_entry(1, 1, 97_900).allowed  # -2.1% today
    rm.on_position_opened(1, 1, 500)
    assert "opposite position open (no hedging)" in rm.check_entry(1, -1, 100_000).reasons
    rm.on_position_closed(1, -500, t=5)
    assert "cooldown after loss (no revenge re-entry)" in rm.check_entry(6, 1, 100_000).reasons
    assert rm.check_entry(8, 1, 100_000).allowed
    rm.on_position_opened(2, 1, 500)
    rm.on_position_closed(2, -500, t=9)
    assert "paused after consecutive losses" in rm.check_entry(15, 1, 100_000).reasons
    assert rm.check_entry(20, 1, 100_000).allowed


def test_position_sizing_caps_and_shrinks_after_losses():
    rm = RiskManager(RiskConfig(risk_per_trade=0.005, kelly_fraction=0.25))
    lots, used = rm.size_position(100_000, stop_usd_per_oz=10.0, price=2000, ev_r=0.5, ev_second_moment_r=2.0)
    # kelly = 0.25*0.5/2 = 0.0625 > 0.005 -> fixed fraction: 500 USD / (10*100) = 0.5 lots
    assert lots == pytest.approx(0.5) and used == pytest.approx(0.005)
    lots_k, _ = rm.size_position(100_000, 10.0, 2000, ev_r=0.02, ev_second_moment_r=2.0)
    assert lots_k == pytest.approx(0.25)  # kelly 0.0025 < 0.005
    rm.consecutive_losses = 1
    assert rm.size_position(100_000, 10.0, 2000, 0.5, 2.0)[0] == pytest.approx(0.25)
    assert rm.size_position(100_000, 10.0, 2000, -0.1, 2.0)[0] == 0.0  # negative EV -> no trade
    rm2 = RiskManager(RiskConfig(risk_per_trade=0.5, max_risk_per_trade=0.5, max_open_risk=1.0, max_leverage=1.0))
    lots_lev, _ = rm2.size_position(100_000, 1.0, 2000, 1.0, 1.0)
    assert lots_lev <= 100_000 / (2000 * 100) + 1e-9


def test_order_validation_guards():
    rm = RiskManager()
    assert rm.validate_order(Order(1, 0.5, 2000, 5, 10, "a"), 2001).allowed
    assert not rm.validate_order(Order(1, 0.5, 2000, 5, 10, "a"), 2001).allowed  # duplicate id
    assert not rm.validate_order(Order(1, 0.5, 2500, 5, 10, "b"), 2000).allowed  # fat finger
    assert not rm.validate_order(Order(1, 0.0, 2000, 5, 10, "c"), 2000).allowed
    assert not rm.validate_order(Order(1, 0.5, 2000, 0, 10, "d"), 2000).allowed


def test_trading_day_rolls_at_5pm_new_york():
    # 2024-01-10 21:59 UTC = 16:59 NY ; 22:00 UTC = 17:00 NY -> next trading day
    assert trading_day(1704923940000) == "2024-01-10"
    assert trading_day(1704924000000) == "2024-01-11"


# ------------------------------------------------------------------ execution
def _md(o, h, lo, c, spread=None):
    n = len(o)
    return MarketData("XAUUSD", 3600, ts=1704690000000 + np.arange(n) * 3_600_000, open=np.array(o, float),
                      high=np.array(h, float), low=np.array(lo, float), close=np.array(c, float),
                      volume=np.ones(n), quote_agg={"spread_mean": np.array(spread, float)} if spread else None)


def test_broker_costs_stop_target_and_gap():
    costs = CostModel(spread_usd=0.2, slippage_usd=0.05, slippage_vol_frac=0.0, commission_per_lot_rt=7.0,
                      swap_long_per_lot=0.0, swap_short_per_lot=0.0)
    md = _md([2000, 2000, 2003, 1990], [2001, 2001, 2005, 1991], [1999, 1997, 2000, 1989], [2000, 2000, 2004, 1990])
    b = SimulatedBroker(md, costs, atr=np.ones(4))
    pos = b.fill_entry(PendingOrder(1, 1.0, 2.0, 4.0, 0, 10), 1)
    assert pos.entry_price == pytest.approx(2000 + 0.1 + 0.05)
    f = b.process_bar(pos, 1)  # low 1997 <= stop 1998.15 -> stop
    assert f.reason == "sl"
    assert f.exit_price == pytest.approx(pos.stop - 0.15)
    assert f.pnl_usd == pytest.approx((f.exit_price - pos.entry_price) * 100 - 7.0)
    assert f.r_multiple == pytest.approx(f.pnl_usd / 200.0)
    pos2 = b.fill_entry(PendingOrder(1, 1.0, 2.0, 4.0, 0, 10), 1)
    pos2.stop = 1996.0  # survive bar 1
    assert b.process_bar(pos2, 1) is None
    f2 = b.process_bar(pos2, 2)  # high 2005 >= target 2004.15 + 0.1
    assert f2.reason == "tp" and f2.exit_price == pytest.approx(pos2.target)
    pos3 = b.fill_entry(PendingOrder(1, 1.0, 2.0, 4.0, 0, 10), 2)
    f3 = b.process_bar(pos3, 3)  # opens at 1990, far below stop -> gap fill
    assert f3.reason == "sl_gap" and f3.r_multiple < -1.5


def test_measured_spread_used_and_swap_charged():
    costs = CostModel(spread_usd=0.2, slippage_usd=0.0, slippage_vol_frac=0.0, commission_per_lot_rt=0.0,
                      swap_long_per_lot=-50.0)
    n = 30
    md = _md([2000] * n, [2000.5] * n, [1999.5] * n, [2000] * n, spread=[1.0] * n)
    b = SimulatedBroker(md, costs, atr=np.ones(n))
    pos = b.fill_entry(PendingOrder(1, 1.0, 5.0, 5.0, 0, 28), 1)
    assert pos.entry_price == pytest.approx(2000.5)  # half of the measured 1.0 spread
    f = None
    for t in range(1, n):
        f = b.process_bar(pos, t)
        if f:
            break
    assert f.reason == "timeout" and f.swap_usd < 0


# ------------------------------------------------------------------ storage / metrics / validation
def test_metrics_basics():
    eq = np.array([100.0, 110.0, 99.0, 120.0])
    assert max_drawdown(eq) == pytest.approx(0.1)
    assert deflated_sharpe(np.random.default_rng(0).normal(0.3, 1, 300), 1) > 0.99
    assert deflated_sharpe(np.random.default_rng(0).normal(0.0, 1, 300), 100) < 0.5
    mc = monte_carlo(np.array([1.0, -1, 1, -1, 2, -1, -1, 2]), 500)
    assert 0 <= mc["p_loss"] <= 1 and mc["max_dd_r_p95"] >= mc["max_dd_r_median"]
    assert paired_improvement([1, 1, 1], [0, 0, 0]) == 1.0


@pytest.fixture(scope="module")
def prepared(synth_sweep):
    p = StrategyParams(min_train=400, posterior_draws=100, retrain_every=400, profile_window=100)
    return p, prepare(synth_sweep, p)


def test_backtest_end_to_end_records_full_context(prepared, tmp_path):
    p, data = prepared
    res = Backtester(p, run_id="t1").run(data)
    assert res.meta["synthetic"] is True and res.meta["order_flow_tier"] == "QUOTES"
    assert len(res.equity) == res.meta["bars"]
    for tr in res.trades:
        assert tr.entry_bar > tr.context["session.hour_utc"] * 0 + 0  # context present
        assert tr.exit_bar >= tr.entry_bar
        assert np.isfinite(tr.mae_r) and tr.mae_r >= 0
        assert "liquidity.bsl_dist_atr" in tr.context
    m = compute_metrics(res.trades, res.equity, res.ts, 100_000)
    assert m["trades"] == len(res.trades)
    if res.trades:
        assert m["final_equity"] == pytest.approx(100_000 + sum(t.pnl_usd for t in res.trades), rel=1e-9)
    store = TradeStore(tmp_path / "h.sqlite")
    store.insert_trades(res.trades)
    back = store.trades(run_id="t1")
    assert len(back) == len(res.trades)
    if back:
        assert back[0].context.keys() == res.trades[0].context.keys()


def test_no_trade_before_model_is_trained(prepared):
    p, data = prepared
    res = Backtester(p).run(data)
    assert all(t.entry_bar > 200 + p.min_train for t in res.trades)


def test_validation_and_gate(prepared):
    p, data = prepared
    rep = ValidationPipeline(folds=3, mc_paths=200).run(data, p, n_trials=5)
    assert rep.synthetic and set(rep.stress) >= {"costs_x2", "entry_delay_1", "high_vol_subset"}
    ok, reasons = promotion_decision(rep, None, GateConfig())
    assert any("SYNTHETIC" in r for r in reasons)
    strict = GateConfig(min_oos_trades=10**6)
    ok2, reasons2 = promotion_decision(rep, None, strict)
    assert not ok2 and any("too few OOS trades" in r for r in reasons2)
