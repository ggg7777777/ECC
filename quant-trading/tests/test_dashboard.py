from qts.backtest.engine import Backtester, prepare
from qts.core.config import StrategyParams
from qts.dashboard.report import render_dashboard
from qts.data.synthetic import generate


def _run():
    md = generate(1400, seed=3)
    p = StrategyParams(min_train=400, retrain_every=300, posterior_draws=60)
    res = Backtester(p).run(prepare(md, p), keep_decisions=True)
    return res


def test_dashboard_renders_with_synthetic_banner_and_learning_section():
    res = _run()
    learning = {
        "baseline": "abc", "synthetic": True, "n_trials_total": 3,
        "baseline_summary": {"oos_expectancy_r": 0.01},
        "errors": {"n_trades": 40, "findings": ["regime news_shock: mean R -0.5 vs +0.1 (p=0.01)"]},
        "confirmed_patterns": ["liquidity.bsl_grab>0.5 -> mean R -0.4"],
        "candidates": [{"version": "def", "rationale": "exclude <b>news</b>", "accepted": False,
                        "reasons": ["DSR 0.40 < 0.90"], "summary": {"oos_trades": 35, "oos_expectancy_r": 0.05,
                                                                   "dsr": 0.4}}],
        "promoted": None, "activated": False,
    }
    versions = [{"version_id": "abc", "parent_id": None, "status": "active_research", "reason": "baseline"}]
    page = render_dashboard(res.metrics, res.meta, list(res.equity), list(res.ts),
                            decision=res.decisions[-1] if res.decisions else None,
                            versions=versions, learning=learning)
    assert page.startswith("<!DOCTYPE html>")
    assert "SYNTHETIC DATA" in page
    assert "SELF-LEARNING REPORT" in page
    assert "REJECTED" in page and "DSR 0.40" in page
    assert "<b>news</b>" not in page  # user/learned text is escaped
    assert "Long / short performance" in page
    assert "Equity curve" in page
    if res.decisions:
        assert "Current market state" in page


def test_dashboard_without_learning_or_trades():
    page = render_dashboard({}, {"mode": "paper"}, [], [])
    assert "PAPER TRADING" in page
    assert "No self-learning run recorded yet" in page
