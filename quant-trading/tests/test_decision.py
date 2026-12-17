import numpy as np
import pytest

from qts.core.config import Condition, CostModel, ExclusionRule, StrategyParams
from qts.decision.engine import DecisionEngine
from qts.decision.features import FeatureTransform
from qts.decision.labels import SL, TIMEOUT, TP, triple_barrier
from qts.decision.model import BayesianSoftmax, calibration_report


def test_triple_barrier_pessimistic_and_gap():
    o = np.array([100, 100, 100, 100, 95.0])
    h = np.array([101, 103, 101, 101, 96.0])
    lo = np.array([99, 98, 99, 99, 94.0])
    c = np.array([100, 100, 100, 100, 95.0])
    a = np.ones(5)
    lb = triple_barrier(o, h, lo, c, a, 1, tp_atr=2, sl_atr=1, horizon=3)
    # t=0: entry 100, stop 99, target 102; bar 1 hits both -> SL (pessimistic)
    assert lb.outcome[0] == SL and lb.r[0] == pytest.approx(-1)
    # t=0 short: entry 100, stop 101, target 98; bar 1 spans 98..103 -> SL first (pessimistic)
    lbs = triple_barrier(o, h, lo, c, a, -1, 2, 1, 3)
    assert lbs.outcome[0] == SL
    # t=1 short: entry 100, stop 101 is hit in bar 2 -> resolved early even without a full horizon
    assert lbs.outcome[1] == SL and lbs.end_idx[1] == 2
    assert lbs.outcome[4] == -1  # last bar: nothing after it, outcome unknown
    # gap: long from t=0 with horizon 4 would gap at bar 4 open 95 -> r = -5 if still open
    o2 = np.array([100, 100, 100, 100, 95.0, 95])
    h2 = np.array([100.5, 100.5, 100.5, 100.5, 96, 96])
    l2 = np.array([99.5, 99.5, 99.5, 99.5, 94, 94])
    c2 = np.array([100, 100, 100, 100, 95, 95.0])
    g = triple_barrier(o2, h2, l2, c2, np.ones(6), 1, 2, 1, 4)
    assert g.outcome[0] == SL and g.r[0] == pytest.approx(-5)
    t2 = triple_barrier(o2, h2, l2, c2, np.ones(6), 1, 2, 1, 2)
    assert t2.outcome[0] == TIMEOUT


def test_softmax_recovers_coefficients_and_posterior_covers():
    rng = np.random.default_rng(0)
    n = 6000
    X = rng.normal(size=(n, 2))
    W = np.array([[0.2, -0.1], [1.0, -0.5], [0.0, 0.8]])  # (intercept+2, K-1)
    logits = np.column_stack([np.column_stack([np.ones(n), X]) @ W, np.zeros(n)])
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=pi) for pi in P])
    m = BayesianSoftmax(3, l2=1e-3).fit(X, y)
    se = np.sqrt(np.diag(m.cov)).reshape(W.shape)
    assert np.all(np.abs(m.W - W) < 4 * se)
    draws = m.sample_proba(X[:5], 2000, rng)
    assert draws.shape == (2000, 5, 3)
    np.testing.assert_allclose(draws.mean(0), m.predict_proba(X[:5]), atol=0.02)


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(1)
    n = 4000
    X = rng.normal(size=(n, 1))
    y = (rng.random(n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    m = BayesianSoftmax(2, l2=1e-3).fit(X, y)
    m.W = m.W * 3  # make it overconfident
    before = calibration_report(m.predict_proba(X), y).log_loss
    T = m.calibrate_temperature(X, y)
    after = calibration_report(m.predict_proba(X), y, T).log_loss
    assert T > 2 and after < before


def test_correlation_pruning_removes_duplicates():
    rng = np.random.default_rng(2)
    a = rng.normal(size=1000)
    X = np.column_stack([a, a * 2 + 0.01 * rng.normal(size=1000), rng.normal(size=1000), np.zeros(1000)])
    tr = FeatureTransform().fit(X, ["a", "a2", "b", "const"], corr_drop=0.9)
    assert tr.keep.tolist() == [0, 2]
    assert tr.dropped_corr[0][0] == "a2"


@pytest.fixture(scope="module")
def trained(synth_sweep):
    p = StrategyParams(min_train=400, posterior_draws=200, profile_window=100)
    eng = DecisionEngine(p, CostModel())
    fs = eng.analyze(synth_sweep)
    labels = eng.label(synth_sweep, fs)
    assert eng.fit(fs, labels, train_end=3000)
    return eng, fs, labels


def test_fit_is_purged_and_decision_is_consistent(trained, synth_sweep):
    eng, fs, labels = trained
    assert eng.trained_until == 3000
    d = eng.decide(synth_sweep, fs, 3200)
    assert 0 <= d.prob_long <= 1 and 0 <= d.prob_short <= 1 and 0 <= d.prob_no_trade <= 1
    assert d.cost_r > 0
    assert d.action in ("long", "short", "none")
    if d.action == "none":
        assert d.reasons
    cal = eng.calibration_summary()
    assert set(cal) == {"long", "short"}


def test_costs_increase_with_spread_and_stress(trained, synth_sweep):
    eng, fs, _ = trained
    base, _ = eng.cost_r(synth_sweep, fs, 3200, 1)
    eng.costs = CostModel(spread_usd=2.0)
    wide, _ = eng.cost_r(synth_sweep, fs, 3200, 1)
    eng.costs = CostModel().scaled(2.0)
    stressed, _ = eng.cost_r(synth_sweep, fs, 3200, 1)
    eng.costs = CostModel()
    assert wide > base and stressed == pytest.approx(2 * base)


def test_exclusion_rule_and_regime_filter_block_trades(trained, synth_sweep):
    eng, fs, _ = trained
    always = ExclusionRule((Condition("session.near_rollover", ">=", 0.0),), "any", "test")
    old = eng.p
    eng.p = StrategyParams(min_train=400, posterior_draws=50, min_confidence=0.0, min_ev_r=-99,
                           exclusion_rules=(always,))
    d = eng.decide(synth_sweep, fs, 3300)
    assert d.action == "none" and any("excluded" in r for r in d.reasons)
    eng.p = StrategyParams(min_train=400, posterior_draws=50, min_confidence=0.0, min_ev_r=-99, allowed_regimes=())
    assert eng.decide(synth_sweep, fs, 3300).action == "none"
    eng.p = StrategyParams(min_train=400, posterior_draws=50, min_confidence=0.0, min_ev_r=-99)
    assert eng.decide(synth_sweep, fs, 3300).action in ("long", "short")
    eng.p = old


def test_params_roundtrip_and_version_id():
    rule = ExclusionRule((Condition("regime.vol_pct", ">", 0.9),), "long", "r")
    p = StrategyParams(exclusion_rules=(rule,), allowed_regimes=("ranging",))
    q = StrategyParams.from_dict(p.to_dict())
    assert q == p and q.version_id() == p.version_id()
    assert StrategyParams(tp_atr=3).version_id() != p.version_id()


def test_triple_barrier_labels_are_prefix_consistent():
    """A label resolved inside a prefix must equal the label computed on the full series
    (paper/live trading only ever sees a prefix)."""
    rng = np.random.default_rng(3)
    c = 2000 + np.cumsum(rng.normal(0, 1, 400))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.random(400)
    lo = np.minimum(o, c) - rng.random(400)
    a = np.full(400, 1.5)
    for side in (1, -1):
        full = triple_barrier(o, h, lo, c, a, side, 2, 1, 24)
        for m in (150, 233, 399):
            part = triple_barrier(o[:m], h[:m], lo[:m], c[:m], a[:m], side, 2, 1, 24)
            known = part.outcome >= 0
            assert known.any()
            assert (part.end_idx[known] < m).all()
            assert (part.outcome[known] == full.outcome[:m][known]).all()
            np.testing.assert_allclose(part.r[known], full.r[:m][known])
            # every full label that resolved inside the prefix is also known there
            resolved = (full.outcome[:m] >= 0) & (full.end_idx[:m] < m)
            assert (known[resolved]).all()
