"""Validation pipeline for a strategy version (Phase 5) and promotion gate (Phase 6).

Steps (all reuse the same PreparedData; the decision engine retrains walk-forward
inside every run, so every trade is out-of-sample w.r.t. its model):

1. In-sample period   [0, split)            — a sanity reference, not evidence
2. Out-of-sample      [split, n)            — headline evidence
3. Walk-forward       OOS cut into k folds  — stability: share of profitable folds,
                                               dispersion of fold expectancy
4. Monte Carlo        bootstrap of OOS trade R sequence (B paths): distribution of
                      total R and of max drawdown (R units); P(total R <= 0)
5. Stress tests       costs x2, slippage-heavy x3, +1 bar entry delay,
                      high-volatility subset (vol_pct > 0.8 at entry)
6. Comparison         paired bootstrap of fold expectancy (candidate - baseline),
                      P(improvement) and Deflated Sharpe Ratio of the candidate that
                      accounts for the number of variants tried.

Deflated Sharpe Ratio (Bailey & López de Prado, 2014), per-trade SR:
  SR0 = sqrt(V[SR]) · ((1-γ) Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(N e)))
  DSR = Φ( (SR - SR0) sqrt(T-1) / sqrt(1 - g3 SR + (g4-1)/4 SR²) )
  γ = Euler–Mascheroni, N = number of trials, T = number of trades,
  g3 skewness, g4 kurtosis of trade returns, V[SR] ≈ 1/(T-1) when unknown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from qts.backtest.engine import Backtester, BacktestResult, PreparedData
from qts.core.config import CostModel, RiskConfig, StrategyParams

EULER_GAMMA = 0.5772156649015329


def deflated_sharpe(returns: np.ndarray, n_trials: int, sr_var: float | None = None) -> float:
    r = np.asarray(returns, float)
    T = len(r)
    if T < 10 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))
    var = sr_var if sr_var is not None else 1.0 / (T - 1)
    n = max(1, n_trials)
    if n == 1:
        sr0 = 0.0
    else:
        sr0 = math.sqrt(var) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                                + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * math.e)))
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom))


def monte_carlo(r: np.ndarray, n_paths: int = 2000, seed: int = 0) -> dict[str, float]:
    """Bootstrap trade order and composition; drawdown measured in R."""
    r = np.asarray(r, float)
    if len(r) < 5:
        return {"paths": 0}
    rng = np.random.default_rng(seed)
    paths = rng.choice(r, size=(n_paths, len(r)), replace=True)
    cum = np.cumsum(paths, axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((n_paths, 1)), cum], axis=1), axis=1)[:, 1:]
    dd = (peak - cum).max(axis=1)
    total = cum[:, -1]
    return {
        "paths": n_paths,
        "total_r_p05": float(np.quantile(total, 0.05)),
        "total_r_median": float(np.median(total)),
        "p_loss": float(np.mean(total <= 0)),
        "max_dd_r_median": float(np.median(dd)),
        "max_dd_r_p95": float(np.quantile(dd, 0.95)),
    }


def fold_expectancy(res: BacktestResult, start: int, end: int, k: int) -> list[float]:
    edges = np.linspace(start, end, k + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        rs = [t.r_multiple for t in res.trades if a <= t.entry_bar < b]
        out.append(float(np.mean(rs)) if rs else 0.0)
    return out


@dataclass
class ValidationReport:
    version: str
    params: dict
    in_sample: dict
    oos: dict
    walk_forward: dict
    monte_carlo: dict
    stress: dict
    dsr: float
    n_trials: int
    oos_trades_r: list[float] = field(default_factory=list)
    fold_r: list[float] = field(default_factory=list)
    synthetic: bool = False
    order_flow_tier: str = ""
    limitations: str = ""

    def summary(self) -> dict:
        o = self.oos
        return {"version": self.version, "oos_trades": o.get("trades"), "oos_expectancy_r": o.get("expectancy_r"),
                "oos_sharpe": o.get("sharpe"), "oos_max_dd": o.get("max_drawdown"), "dsr": self.dsr,
                "wf_positive_folds": self.walk_forward.get("positive_share"),
                "mc_dd_r_p95": self.monte_carlo.get("max_dd_r_p95"), "synthetic": self.synthetic}


class ValidationPipeline:
    def __init__(self, costs: CostModel | None = None, risk: RiskConfig | None = None, oos_frac: float = 0.35,
                 folds: int = 5, mc_paths: int = 2000) -> None:
        self.costs = costs or CostModel()
        self.risk = risk or RiskConfig()
        self.oos_frac = oos_frac
        self.folds = folds
        self.mc_paths = mc_paths

    def split(self, n: int) -> int:
        return int(n * (1 - self.oos_frac))

    def run(self, data: PreparedData, params: StrategyParams, n_trials: int = 1, stress: bool = True) -> ValidationReport:
        n = len(data.md)
        split = self.split(n)
        full = Backtester(params, self.costs, self.risk, run_id=f"val-{params.version_id()}").run(data, 0, n)
        is_trades = [t for t in full.trades if t.entry_bar < split]
        oos_trades = [t for t in full.trades if t.entry_bar >= split]
        oos = Backtester(params, self.costs, self.risk, run_id="oos").run(data, split, n)  # fresh equity for OOS metrics
        from qts.backtest.metrics import trade_stats
        is_m = trade_stats(np.array([t.pnl_usd for t in is_trades]), np.array([t.r_multiple for t in is_trades]))
        r_oos = np.array([t.r_multiple for t in oos.trades])
        folds = fold_expectancy(oos, split, n, self.folds)
        traded = [f for f in folds]
        wf = {"folds": self.folds, "fold_expectancy_r": folds,
              "positive_share": float(np.mean([f > 0 for f in traded])) if traded else 0.0,
              "std": float(np.std(folds)) if folds else 0.0}
        stress_res = {}
        if stress:
            for name, bt in (
                ("costs_x2", Backtester(params, self.costs.scaled(2.0), self.risk, run_id="stress-c2")),
                ("costs_x3", Backtester(params, self.costs.scaled(3.0), self.risk, run_id="stress-c3")),
                ("entry_delay_1", Backtester(params, self.costs, self.risk, run_id="stress-d1", entry_delay=1)),
            ):
                m = bt.run(data, split, n).metrics
                stress_res[name] = {"expectancy_r": m["expectancy_r"], "trades": m["trades"],
                                    "return_pct": m["return_pct"], "max_drawdown": m["max_drawdown"]}
            hv = [t.r_multiple for t in oos.trades if t.context.get("regime.vol_pct", 0) > 0.8]
            stress_res["high_vol_subset"] = {"trades": len(hv), "expectancy_r": float(np.mean(hv)) if hv else float("nan")}
        return ValidationReport(
            version=params.version_id(), params=params.to_dict(),
            in_sample={**is_m, "bars": split}, oos=oos.metrics, walk_forward=wf,
            monte_carlo=monte_carlo(r_oos, self.mc_paths), stress=stress_res,
            dsr=deflated_sharpe(r_oos, n_trials), n_trials=n_trials, oos_trades_r=r_oos.tolist(), fold_r=folds,
            synthetic=data.md.is_synthetic, order_flow_tier=oos.meta["order_flow_tier"],
            limitations=oos.meta["order_flow_limitations"])


@dataclass
class GateConfig:
    min_oos_trades: int = 30
    min_dsr: float = 0.90
    min_p_improvement: float = 0.80
    max_dd_ratio: float = 1.2          # candidate MC p95 DD <= ratio * baseline (R units)
    min_positive_folds: float = 0.6
    stress_must_be_positive: tuple[str, ...] = ("costs_x2",)


def paired_improvement(cand: list[float], base: list[float], n_boot: int = 5000, seed: int = 0) -> float:
    """P(mean(cand - base) > 0) by bootstrap over walk-forward folds."""
    d = np.asarray(cand) - np.asarray(base)
    if len(d) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return float(np.mean(means > 0))


def promotion_decision(cand: ValidationReport, base: ValidationReport | None, gate: GateConfig) -> tuple[bool, list[str]]:
    """Accept only proven improvement without unacceptable extra risk. Returns (accepted, reasons)."""
    reasons: list[str] = []
    ok = True
    o = cand.oos
    if (o.get("trades") or 0) < gate.min_oos_trades:
        ok = False
        reasons.append(f"too few OOS trades ({o.get('trades')} < {gate.min_oos_trades})")
    exp = o.get("expectancy_r")
    if exp is None or not np.isfinite(exp) or exp <= 0:
        ok = False
        reasons.append(f"OOS expectancy not positive ({exp})")
    if not np.isfinite(cand.dsr) or cand.dsr < gate.min_dsr:
        ok = False
        reasons.append(f"Deflated Sharpe {cand.dsr:.3f} < {gate.min_dsr} ({cand.n_trials} trials)")
    if cand.walk_forward.get("positive_share", 0) < gate.min_positive_folds:
        ok = False
        reasons.append(f"walk-forward positive folds {cand.walk_forward.get('positive_share', 0):.0%} < {gate.min_positive_folds:.0%}")
    for s in gate.stress_must_be_positive:
        e = cand.stress.get(s, {}).get("expectancy_r")
        if e is None or not np.isfinite(e) or e <= 0:
            ok = False
            reasons.append(f"stress {s}: expectancy {e}")
    if base is not None:
        p = paired_improvement(cand.fold_r, base.fold_r)
        if p < gate.min_p_improvement:
            ok = False
            reasons.append(f"P(improvement over {base.version}) {p:.2f} < {gate.min_p_improvement}")
        else:
            reasons.append(f"P(improvement over {base.version}) {p:.2f}")
        cdd, bdd = cand.monte_carlo.get("max_dd_r_p95"), base.monte_carlo.get("max_dd_r_p95")
        if cdd is not None and bdd is not None and bdd > 0 and cdd > gate.max_dd_ratio * bdd:
            ok = False
            reasons.append(f"MC p95 drawdown {cdd:.1f}R > {gate.max_dd_ratio} x baseline {bdd:.1f}R")
    if cand.synthetic:
        reasons.append("SYNTHETIC DATA: result is a pipeline check, never eligible for live trading")
    if ok:
        reasons.insert(0, "all validation gates passed")
    return ok, reasons
