"""Strategy Optimization Engine (Module B core loop).

Continuous improvement through error analysis, without touching the live
strategy directly:

  1. Baseline = active version. Validate it (same pipeline as candidates).
  2. Discovery uses ONLY the in-sample period [0, split): trades of the
     baseline there + bar-level outcomes. The OOS period [split, n) is never
     looked at while generating hypotheses (no data snooping).
  3. Error analysis + pattern discovery (FDR + replication inside in-sample).
  4. Candidate versions are generated from the findings, each with a rationale:
       replicated losing pattern       -> exclusion rule
       regime with significant losses  -> remove regime from allow-list
       frequent stop hunts             -> wider stop
       frequent early exits            -> farther target / longer horizon
       EV overestimated                -> stricter EV threshold
       calibration / threshold probes  -> min_confidence ± 0.05, require_event
  5. Every candidate runs the full validation pipeline; the Deflated Sharpe
     uses the cumulative number of variants ever tried.
  6. Promotion gate vs the baseline. Accepted -> 'approved' (activated only if
     ``auto_activate`` and the data is real); others -> 'rejected' with reasons.
  7. A self-learning report is stored for the dashboard.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace

import numpy as np

from qts.backtest.engine import Backtester, PreparedData, prepare
from qts.backtest.validation import GateConfig, ValidationPipeline, ValidationReport, promotion_decision
from qts.core.config import CostModel, ExclusionRule, RiskConfig, StrategyParams
from qts.decision.engine import WARMUP, DecisionEngine
from qts.learning.errors import ErrorAnalyzer, ErrorReport
from qts.learning.patterns import Pattern, PatternDiscovery, bar_matrix, trade_matrix
from qts.learning.registry import StrategyRegistry
from qts.regime.detector import REGIMES
from qts.storage.db import TradeStore

log = logging.getLogger("qts.learning")

ANALYSIS_FIELDS = ("atr_n", "swing_k", "swing_k_major", "eq_tol_atr", "liq_lookback", "profile_window",
                   "profile_bins", "momentum_n", "vol_short", "vol_long", "range_n", "false_break_m",
                   "of_window", "regime_n", "hmm_states")
LABEL_FIELDS = ("tp_atr", "sl_atr", "horizon")


@dataclass
class Candidate:
    params: StrategyParams
    rationale: str
    report: ValidationReport | None = None
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)


@dataclass
class OptimizationReport:
    baseline: str
    baseline_summary: dict
    errors: ErrorReport
    trade_patterns: list[Pattern]
    bar_patterns: list[Pattern]
    candidates: list[Candidate]
    promoted: str | None
    activated: bool
    synthetic: bool
    n_trials_total: int

    def to_dict(self) -> dict:
        def cand(c: Candidate) -> dict:
            return {"version": c.params.version_id(), "rationale": c.rationale, "accepted": c.accepted,
                    "reasons": c.reasons, "summary": c.report.summary() if c.report else None,
                    "stress": c.report.stress if c.report else None}
        e = self.errors
        return {
            "baseline": self.baseline, "baseline_summary": self.baseline_summary,
            "synthetic": self.synthetic, "n_trials_total": self.n_trials_total,
            "errors": {"n_trades": e.n_trades, "n_losers": e.n_losers, "tags": e.tags, "findings": e.findings,
                       "ev_calibration": e.ev_calibration, "geometry": e.geometry,
                       "regimes": [vars(g) for g in e.regimes], "false_signals": [vars(g) for g in e.false_signals]},
            "patterns": [p.describe() for p in self.trade_patterns + self.bar_patterns],
            "confirmed_patterns": [p.describe() for p in self.trade_patterns + self.bar_patterns if p.replicated],
            "candidates": [cand(c) for c in self.candidates],
            "promoted": self.promoted, "activated": self.activated,
        }


class StrategyOptimizer:
    def __init__(self, data: PreparedData, store: TradeStore, costs: CostModel | None = None,
                 risk: RiskConfig | None = None, pipeline: ValidationPipeline | None = None,
                 gate: GateConfig | None = None, max_candidates: int = 8, stress: bool = True,
                 auto_activate: bool = False) -> None:
        self.data = data
        self.store = store
        self.registry = StrategyRegistry(store)
        self.costs = costs or CostModel()
        self.risk = risk or RiskConfig()
        self.pipeline = pipeline or ValidationPipeline(self.costs, self.risk)
        self.gate = gate or GateConfig()
        self.max_candidates = max_candidates
        self.stress = stress
        self.auto_activate = auto_activate
        self._prepared: dict[str, PreparedData] = {}

    # ----------------------------------------------------------------- data per candidate
    def prepared_for(self, params: StrategyParams, base: StrategyParams) -> PreparedData:
        if any(getattr(params, f) != getattr(base, f) for f in ANALYSIS_FIELDS):
            key = "A" + params.version_id()
            if key not in self._prepared:
                self._prepared[key] = prepare(self.data.md, params, self.costs)
            return self._prepared[key]
        if any(getattr(params, f) != getattr(base, f) for f in LABEL_FIELDS):
            key = "L" + "_".join(str(getattr(params, f)) for f in LABEL_FIELDS)
            if key not in self._prepared:
                eng = DecisionEngine(params, self.costs)
                self._prepared[key] = PreparedData(self.data.md, self.data.fs, eng.label(self.data.md, self.data.fs))
            return self._prepared[key]
        return self.data

    def _trials_so_far(self) -> int:
        return len(self.store.versions())

    # ----------------------------------------------------------------- main loop
    def run(self, baseline: StrategyParams) -> OptimizationReport:
        md = self.data.md
        n = len(md)
        split = self.pipeline.split(n)
        base_id = baseline.version_id()
        if not any(v["version_id"] == base_id for v in self.store.versions()):
            self.registry.register(baseline, None, "approved" if not md.is_synthetic else "candidate", None, "baseline")
        base_rep = self.pipeline.run(self.data, baseline, n_trials=max(1, self._trials_so_far()), stress=self.stress)
        self.registry.register(baseline, self.registry.get(base_id)["parent_id"],
                               self.registry.get(base_id)["status"], vars(base_rep), "baseline (re)validated")

        disc = Backtester(baseline, self.costs, self.risk, run_id=f"disc-{base_id}").run(self.data, 0, split)
        trades = disc.trades
        errors = ErrorAnalyzer(baseline).analyze(trades)
        pd = PatternDiscovery()
        trade_patterns: list[Pattern] = []
        if len(trades) >= 80:
            for side, name in ((1, "long"), (-1, "short")):
                tr_side = [t for t in trades if t.side == side]
                if len(tr_side) < 60:
                    continue
                c2 = int(len(tr_side) * 0.6)
                F, names = trade_matrix(tr_side)
                r = np.array([t.r_multiple for t in tr_side])
                trade_patterns += pd.discover(F[:c2], names, r[:c2], name, F[c2:], r[c2:])
        bar_patterns: list[Pattern] = []
        H = baseline.horizon
        lo, hi = WARMUP, split - H - 1
        if hi - lo > 400:
            mid = lo + (hi - lo) // 2
            idx_a, idx_b = np.arange(lo, mid), np.arange(mid, hi)
            Fa, names = bar_matrix(self.data.fs, idx_a)
            Fb, _ = bar_matrix(self.data.fs, idx_b)
            for side, name in ((1, "long"), (-1, "short")):
                lab = self.data.labels[side]
                bar_patterns += PatternDiscovery(min_support=60).discover(Fa, names, lab.r[idx_a], f"bars:{name}",
                                                                         Fb, lab.r[idx_b])

        candidates = self._propose(baseline, errors, trade_patterns + bar_patterns)[: self.max_candidates]
        trials = self._trials_so_far()
        for cand in candidates:
            trials += 1
            data = self.prepared_for(cand.params, baseline)
            cand.report = self.pipeline.run(data, cand.params, n_trials=trials, stress=self.stress)
            cand.accepted, cand.reasons = promotion_decision(cand.report, base_rep, self.gate)
            self.registry.register(cand.params, base_id, "approved" if cand.accepted else "rejected",
                                   vars(cand.report), f"{cand.rationale} | " + "; ".join(cand.reasons))
        accepted = [c for c in candidates if c.accepted]
        promoted = max(accepted, key=lambda c: c.report.oos.get("expectancy_r", -np.inf)) if accepted else None
        activated = False
        if promoted and self.auto_activate and not md.is_synthetic:
            self.registry.activate(promoted.params.version_id(), "auto-activated after passing all gates")
            activated = True
        report = OptimizationReport(base_id, base_rep.summary(), errors, trade_patterns, bar_patterns, candidates,
                                    promoted.params.version_id() if promoted else None, activated,
                                    md.is_synthetic, trials)
        self.store.save_report("self_learning", int(time.time() * 1000), base_id, report.to_dict())
        return report

    # ----------------------------------------------------------------- proposals
    def _propose(self, base: StrategyParams, err: ErrorReport, patterns: list[Pattern]) -> list[Candidate]:
        out: list[Candidate] = []
        losers = max(err.n_losers, 1)
        winners = max(err.n_trades - err.n_losers, 1)
        # 1. replicated losing patterns -> exclusion rules (only on decision-time features)
        bad = [p for p in patterns if p.replicated and p.mean_r < 0 and p.effect < 0]
        bad.sort(key=lambda p: p.effect)
        rules = []
        for p in bad[:3]:
            side = p.side.split(":")[-1]
            rule = ExclusionRule(p.conditions, side, f"pattern {p.mean_r:+.2f}R q={p.q_value:.3f}")
            rules.append(rule)
            out.append(Candidate(replace(base, exclusion_rules=base.exclusion_rules + (rule,)),
                                 f"exclude losing pattern: {p.describe()}"))
        if len(rules) > 1:
            out.append(Candidate(replace(base, exclusion_rules=base.exclusion_rules + tuple(rules)),
                                 f"exclude {len(rules)} losing patterns"))
        # 2. regimes
        weak = [g.key for g in err.regimes if g.p_value < 0.1 and g.mean_r < 0 and g.mean_r < g.rest_mean_r]
        if weak:
            allowed = tuple(r for r in (base.allowed_regimes or tuple(REGIMES.values())) if r not in weak)
            out.append(Candidate(replace(base, allowed_regimes=allowed), f"disable regimes {weak}"))
        # 3. geometry
        if err.tags.get("stop_hunt", 0) / losers >= 0.15:
            out.append(Candidate(replace(base, sl_atr=round(base.sl_atr * 1.3, 3)),
                                 f"stop hunts in {err.tags['stop_hunt'] / losers:.0%} of losers -> wider stop"))
        if err.tags.get("early_exit", 0) / max(err.n_trades, 1) >= 0.15:
            out.append(Candidate(replace(base, tp_atr=round(base.tp_atr * 1.3, 3), horizon=int(base.horizon * 1.5)),
                                 "frequent early exits -> farther target, longer horizon"))
        mae90 = err.geometry.get("winner_mae_p90", float("nan"))
        if np.isfinite(mae90) and mae90 < 0.6:
            out.append(Candidate(replace(base, sl_atr=round(base.sl_atr * 0.8, 3)),
                                 f"winners' MAE p90 {mae90:.2f}R -> tighter stop"))
        # 4. EV calibration
        ev = err.ev_calibration
        if ev.get("n", 0) > 20 and ev.get("p_value", 1) < 0.1 and ev.get("overestimate_r", 0) > 0:
            out.append(Candidate(replace(base, min_ev_r=round(base.min_ev_r + ev["overestimate_r"], 3)),
                                 f"EV overestimated by {ev['overestimate_r']:.2f}R -> stricter EV threshold"))
        # 5. threshold probes (always available)
        out.append(Candidate(replace(base, min_confidence=round(min(0.95, base.min_confidence + 0.05), 3)),
                             "probe: stricter confidence"))
        out.append(Candidate(replace(base, require_event=not base.require_event),
                             f"probe: require_event={not base.require_event}"))
        out.append(Candidate(replace(base, min_confidence=round(max(0.5, base.min_confidence - 0.05), 3)),
                             "probe: looser confidence"))
        seen, uniq = set(), []
        for c in out:
            v = c.params.version_id()
            if v not in seen and v != base.version_id():
                seen.add(v)
                uniq.append(c)
        return uniq
