import numpy as np
import pytest
from scipy import stats

from qts.analysis.liquidity import LiquidityEngine, cluster_levels, fit_hit_scale, hit_probability
from qts.analysis.order_flow import OrderFlowEngine
from qts.analysis.price_action import PriceActionEngine
from qts.analysis.session import SessionEngine
from qts.core.config import StrategyParams
from qts.core.indicators import (atr, rolling_ar1_half_life, rolling_slope_tstat, swing_points,
                                 true_range, wilder)
from qts.core.types import MarketData, OrderFlowTier
from qts.data.synthetic import generate
from qts.regime.detector import RegimeDetector
from qts.regime.hmm import GaussianHMM


def bars(close, spread=0.5, vol=None):
    close = np.asarray(close, float)
    o = np.concatenate(([close[0]], close[:-1]))
    n = len(close)
    return MarketData("XAUUSD", 3600, ts=np.arange(n) * 3_600_000, open=o,
                      high=np.maximum(o, close) + spread, low=np.minimum(o, close) - spread, close=close,
                      volume=np.ones(n) * 100 if vol is None else vol)


# ---------------------------------------------------------------- indicators
def test_atr_is_wilder_of_true_range():
    md = bars([2000, 2002, 2001, 2005, 2003])
    tr = true_range(md.high, md.low, md.close)
    assert tr[1] == pytest.approx(max(2002.5 - 1999.5, abs(2002.5 - 2000), abs(1999.5 - 2000)))
    a = atr(md.high, md.low, md.close, 3)
    manual = tr[0]
    for x in tr[1:]:
        manual += (x - manual) / 3
    assert a[-1] == pytest.approx(manual)
    np.testing.assert_allclose(wilder(np.ones(5), 3), np.ones(5))


def test_swing_points_confirmation_lag():
    x = np.array([1, 2, 5, 2, 1, 1, 0, 1, 2], float)
    idx, conf, price = swing_points(x, 2, "high")
    assert idx.tolist() == [2] and conf.tolist() == [4] and price.tolist() == [5]
    idx, conf, _ = swing_points(x, 2, "low")
    assert idx.tolist() == [6] and conf.tolist() == [8]


def test_slope_tstat_matches_scipy():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=60)) + 0.1 * np.arange(60)
    t = rolling_slope_tstat(y, 30)
    res = stats.linregress(np.arange(30), y[-30:])
    assert t[-1] == pytest.approx(res.slope / res.stderr, rel=1e-9)


def test_ar1_half_life_recovers_phi():
    rng = np.random.default_rng(1)
    phi = 0.8
    x = np.zeros(20000)
    for i in range(1, len(x)):
        x[i] = phi * x[i - 1] + rng.normal()
    hl = rolling_ar1_half_life(x, 19999)[-1]
    assert hl == pytest.approx(-np.log(2) / np.log(phi), rel=0.05)


# ---------------------------------------------------------------- liquidity
def test_hit_probability_matches_brownian_monte_carlo():
    rng = np.random.default_rng(2)
    sigma, H, d = 0.01, 64, 0.02
    paths = np.cumsum(rng.normal(0, sigma / 8, size=(20000, H * 64)), axis=1)  # fine grid
    mc = np.mean(paths.max(axis=1) >= d)
    theory = hit_probability(np.array([d]), np.array([sigma]), H)[0]
    assert theory == pytest.approx(2 * (1 - stats.norm.cdf(d / (sigma * np.sqrt(H)))))
    assert mc == pytest.approx(theory, abs=0.02)


def test_cluster_levels_volatility_adjusted():
    groups = cluster_levels(np.array([100.0, 100.05, 101.0, 100.1]), tol=0.06)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 3]


def test_equal_highs_stop_hunt_detected():
    # two equal swing highs at ~2010, then a bar that wicks above and closes below
    c = [2000, 2004, 2009, 2004, 2000, 1998, 2001, 2005, 2009, 2005, 2001, 1999, 2000, 2002, 2003, 2004, 2005]
    md = bars(c, spread=0.5)
    md.high[2] = md.high[8] = 2010.0
    t = len(c) - 1
    md.high[t] = 2012.0
    md.close[t] = 2008.0
    md.low[t] = min(md.low[t], md.open[t], 2008.0)
    p = StrategyParams(swing_k=2, swing_k_major=4, eq_tol_atr=0.5)
    blk = LiquidityEngine(p).compute(md)
    assert blk["bsl_taken"][t] == 1 and blk["bsl_grab"][t] == 1 and blk["bsl_stop_hunt"][t] == 1
    assert blk["grab_decay"][t] < 0  # BSL grab is bearish evidence
    assert blk["bsl_taken"][:t].sum() == 0


def test_fit_hit_scale_near_one_on_random_walk():
    md = generate(n=3000, seed=3)
    p = StrategyParams()
    blk = LiquidityEngine(p).compute(md)
    alpha = fit_hit_scale(md, blk, p.horizon, len(md))
    assert 0.6 < alpha < 1.8


# ---------------------------------------------------------------- price action
def test_bos_then_choch():
    up = [2000, 2003, 2006, 2004, 2002, 2005, 2009, 2007, 2005, 2008, 2012, 2014]
    down = [2010, 2006, 2002, 1998, 1995, 1990]
    md = bars(up + down, spread=0.3)
    blk = PriceActionEngine(StrategyParams(swing_k=1)).compute(md)
    assert blk["bos_up"].sum() >= 1
    first_up = np.argmax(blk["bos_up"])
    assert blk["choch_dn"][first_up:].sum() >= 1
    assert blk["bias"][-1] == -1


def test_fvg_detection():
    c = [2000, 2001, 2002, 2010, 2011, 2012]
    md = bars(c, spread=0.2)
    blk = PriceActionEngine(StrategyParams()).compute(md)
    # bar 3: low = 2001.8? body 2002->2010 so low 2001.8 < high[1]=2002.2 -> no; bar 4: low 2009.8 > high[2]=2002.2
    assert blk["fvg_new_up"][4] == 1
    assert blk["fvg_size_atr"][4] > 0


def test_false_breakout_flag():
    c = [2000 + (i % 2) * 0.5 for i in range(25)] + [2003, 2000.2]
    md = bars(c, spread=0.3)
    blk = PriceActionEngine(StrategyParams(range_n=20, false_break_m=3)).compute(md)
    assert blk["breakout_up"][25] == 1
    assert blk["false_break_up"][26] == 1


# ---------------------------------------------------------------- order flow
def test_order_flow_tiers_and_proxy_flag(synth):
    of = OrderFlowEngine().compute(synth)
    assert of.meta["tier"] == OrderFlowTier.QUOTES.value and of.meta["proxy"] is True
    plain = generate(n=300, seed=1, with_quotes=False)
    assert OrderFlowEngine().compute(plain).meta["tier"] == "OHLCV"
    futures = generate(n=300, seed=1, with_taker_volume=True)
    blk = OrderFlowEngine().compute(futures)
    assert blk.meta["tier"] == "BAR_DELTA" and blk.meta["proxy"] is False


def test_absorption_sign():
    n = 60
    md = bars(np.full(n, 2000.0) + np.sin(np.arange(n)) * 0.2, spread=1.0)
    md.taker_buy_volume = np.full(n, 50.0)
    md.taker_buy_volume[-1] = 5.0  # heavy selling ...
    md.close[-1] = md.open[-1]       # ... but price did not move
    blk = OrderFlowEngine().compute(md)
    assert blk["delta_z"][-1] < -2
    assert blk["absorption"][-1] > 1  # bullish absorption


# ---------------------------------------------------------------- regime / session
def test_hmm_recovers_volatility_states():
    md = generate(n=4000, seed=9)
    r = np.diff(np.log(md.close))
    X = np.column_stack([r, np.log((md.high - md.low) / md.close)[1:]])
    hmm = GaussianHMM(2).fit(X[:3000])
    post = hmm.filter(X)
    truth = md.regime_truth[1:]
    acc = np.mean((post[:, 1] > 0.5) == (truth == 1))
    assert acc > 0.75
    assert hmm.var[1, 0] > hmm.var[0, 0]


def test_regime_detector_outputs(synth):
    blk = RegimeDetector(hmm_fit_n=1000).compute(synth)
    assert set(np.unique(blk["regime"])).issubset(set(range(8)))
    assert np.all(blk["p_turbulent"][:1000] == 0.5)
    assert np.all((blk["p_turbulent"] >= 0) & (blk["p_turbulent"] <= 1))


def test_session_engine(synth):
    blk = SessionEngine().compute(synth.slice(0, 48))
    assert blk["hour_utc"].min() >= 0 and blk["hour_utc"].max() <= 23
