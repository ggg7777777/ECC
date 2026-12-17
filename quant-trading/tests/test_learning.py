import numpy as np
import pytest

from qts.backtest.engine import prepare
from qts.backtest.validation import GateConfig, ValidationPipeline
from qts.core.config import StrategyParams
from qts.learning.errors import ErrorAnalyzer
from qts.learning.optimizer import StrategyOptimizer
from qts.learning.patterns import PatternDiscovery, benjamini_hochberg
from qts.learning.registry import RegistryError, StrategyRegistry
from qts.storage.db import TradeRecord, TradeStore


def trade(r, side=1, reason="sl", post=0.0, mae=0.2, ctx=None, regime="ranging", ev=0.1):
    return TradeRecord(run_id="x", mode="backtest", data_source="test", strategy_version="v", symbol="XAUUSD",
                       side=side, entry_bar=0, exit_bar=1, entry_ts=0, exit_ts=1, entry_price=2000, exit_price=2000,
                       stop=1990, target=2020, lots=1, risk_usd=1000, pnl_usd=r * 1000, r_multiple=r,
                       costs_usd=50, swap_usd=0, exit_reason=reason, mae_r=mae, mfe_r=0.5, post_exit_mfe_r=post,
                       regime=regime, ev_r=ev, cost_r=0.05, context=ctx or {})


def test_error_tags():
    p = StrategyParams(tp_atr=2, sl_atr=1)
    ea = ErrorAnalyzer(p)
    assert "stop_hunt" in ea.tag(trade(-1, post=3.5))
    assert "stop_hunt" not in ea.tag(trade(-1, post=1.0))
    assert "premature_entry" in ea.tag(trade(2, reason="tp", mae=0.8))
    assert "early_exit" in ea.tag(trade(0.3, reason="timeout", post=1.2))
    assert "false_breakout" in ea.tag(trade(-1, ctx={"price_action.breakout_up": 1.0}))
    assert "against_sweep" in ea.tag(trade(-1, ctx={"liquidity.bsl_grab": 1.0}))
    assert "against_sweep" not in ea.tag(trade(-1, side=-1, ctx={"liquidity.bsl_grab": 1.0}))


def test_error_report_detects_bad_regime_and_ev_overestimate():
    rng = np.random.default_rng(0)
    trades = [trade(float(rng.normal(-0.6, 0.5)), regime="news_shock", ev=0.3) for _ in range(40)]
    trades += [trade(float(rng.normal(0.3, 0.5)), regime="trending_up", ev=0.3) for _ in range(60)]
    rep = ErrorAnalyzer(StrategyParams()).analyze(trades)
    assert any("news_shock" in f for f in rep.findings)
    assert rep.ev_calibration["overestimate_r"] > 0


def test_bh_fdr():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q[0] == pytest.approx(0.04) and q[3] == pytest.approx(0.5)


def test_pattern_discovery_finds_planted_effect_and_rejects_noise():
    rng = np.random.default_rng(1)
    n = 3000
    F = rng.normal(size=(n, 6))
    flag = (rng.random(n) < 0.2).astype(float)
    F = np.column_stack([F, flag])
    names = [f"f{i}" for i in range(6)] + ["liquidity.ssl_grab"]
    r = rng.normal(0, 1, n) + 0.6 * flag          # planted: +0.6R when the flag fires
    pd = PatternDiscovery(min_support=30)
    pats = pd.discover(F[:2000], names, r[:2000], "long", F[2000:], r[2000:])
    top = [p for p in pats if p.replicated]
    assert any(c.feature == "liquidity.ssl_grab" and c.op == ">=" for p in top for c in p.conditions)
    noise = rng.normal(0, 1, n)
    assert not [p for p in pd.discover(F[:2000], names, noise[:2000], "long", F[2000:], noise[2000:]) if p.replicated]


def test_registry_versions_and_rollback():
    store = TradeStore()
    reg = StrategyRegistry(store)
    a, b = StrategyParams(), StrategyParams(min_confidence=0.7)
    va = reg.register(a, None, "approved", {"synthetic": False}, "baseline")
    vb = reg.register(b, va, "approved", {"synthetic": False}, "better")
    reg.activate(va, "start")
    reg.activate(vb, "promotion")
    assert reg.active()["version_id"] == vb
    assert [h["status"] for h in reg.history()] == ["retired", "active"]
    reg.rollback(va, "live degradation")
    assert reg.active()["version_id"] == va
    assert reg.params(vb) == b
    vs = reg.register(StrategyParams(min_confidence=0.8), va, "approved", {"synthetic": True}, "synthetic")
    with pytest.raises(RegistryError):
        reg.activate(vs, "should refuse")
    vr = reg.register(StrategyParams(min_confidence=0.9), va, "rejected", {"synthetic": False}, "failed")
    with pytest.raises(RegistryError):
        reg.activate(vr, "should refuse")


def test_optimizer_end_to_end_never_activates_on_synthetic(synth_sweep):
    p = StrategyParams(min_train=400, posterior_draws=60, retrain_every=500, profile_window=100)
    data = prepare(synth_sweep, p)
    store = TradeStore()
    opt = StrategyOptimizer(data, store, pipeline=ValidationPipeline(folds=3, mc_paths=200),
                            gate=GateConfig(min_oos_trades=5), max_candidates=2, stress=False, auto_activate=True)
    rep = opt.run(p)
    assert rep.synthetic and not rep.activated
    assert len(rep.candidates) == 2 and all(c.report is not None for c in rep.candidates)
    statuses = {v["status"] for v in store.versions()}
    assert statuses <= {"candidate", "approved", "rejected"}
    body = store.reports("self_learning")[-1]["body"]
    assert body["synthetic"] is True and body["n_trials_total"] >= 3
    for c in body["candidates"]:
        assert c["reasons"] and c["rationale"]
