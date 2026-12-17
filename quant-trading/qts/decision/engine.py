"""Mathematical Decision Engine.

Pipeline per bar t:
1. Engines (liquidity, price action, order flow, regime, session) -> raw features.
2. Two calibrated Bayesian softmax models, one per side, predict the
   triple-barrier outcome distribution  p = (P_TP, P_SL, P_TIMEOUT).
3. Expected value in R per side, with class-conditional realised R learnt
   from history (captures gap losses and partial timeouts):

       EV_s = Σ_k p_s,k · R̄_s,k  −  cost_R

   cost_R = (spread + 2·slippage + commission/oz + expected swap/oz) / risk_USD,
   using the *measured* spread when the data has it.
4. Uncertainty: S posterior draws of the weights give S draws of EV_s
   (Monte Carlo over parameters). confidence_s = P(EV_s > 0).
5. Trade only if  E[EV_s] ≥ min_ev_r  and  confidence_s ≥ min_confidence,
   the regime is allowed, no exclusion rule fires, and (optionally) a
   structural event is present. Otherwise "none".

Reported probabilities:
  prob_long  = P(TP before SL within H | long)
  prob_short = P(TP before SL within H | short)
  prob_no_trade = 1 − max(confidence_long, confidence_short)
                = posterior probability that the better side has EV ≤ 0.
The module scores (0–100) are display summaries only; they never enter the
decision (no weighted sum of indicators).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from qts.analysis.liquidity import LiquidityEngine, liquidity_evidence
from qts.analysis.order_flow import OrderFlowEngine, order_flow_evidence
from qts.analysis.price_action import PriceActionEngine, price_action_evidence
from qts.analysis.session import SessionEngine
from qts.core.config import CostModel, StrategyParams
from qts.core.indicators import atr
from qts.core.instrument import XAUUSD
from qts.core.types import MarketData
from qts.decision.features import FeatureSet, FeatureTransform, build_feature_set
from qts.decision.labels import SL, TIMEOUT, TP, BarrierLabels, triple_barrier
from qts.decision.model import BayesianSoftmax, CalibrationReport, calibration_report
from qts.regime.detector import REGIMES, VOL_STATES, RegimeDetector

log = logging.getLogger("qts.decision")
WARMUP = 200
EVENT_COLUMNS = ("liquidity.bsl_grab", "liquidity.ssl_grab", "price_action.bos_up", "price_action.bos_dn",
                 "price_action.choch_up", "price_action.choch_dn", "price_action.fvg_new_up",
                 "price_action.fvg_new_dn", "price_action.false_break_up", "price_action.false_break_dn")


@dataclass
class SideModel:
    model: BayesianSoftmax
    class_r: np.ndarray        # mean realised R for TP, SL, TIMEOUT
    class_mae: np.ndarray      # mean MAE (R) per class
    mean_hold: float
    calib_raw: CalibrationReport
    calib: CalibrationReport


@dataclass
class Decision:
    t: int
    ts: int
    action: str                       # "long" | "short" | "none"
    prob_long: float
    prob_short: float
    prob_no_trade: float
    ev_long_r: float
    ev_short_r: float
    confidence_long: float
    confidence_short: float
    expected_return_r: float
    expected_drawdown_r: float
    ev_lower_r: float                 # 10th percentile of the posterior EV draws (chosen side)
    ev_second_moment_r: float         # E[R^2] for Kelly sizing
    risk_reward: float
    cost_r: float
    stop_distance: float              # USD per oz
    target_distance: float
    regime: str
    vol_state: str
    liquidity_score: float
    price_action_score: float
    order_flow_score: float
    order_flow_proxy: bool
    reasons: list[str] = field(default_factory=list)
    context: dict[str, float] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        return self.confidence_long if self.action == "long" else (
            self.confidence_short if self.action == "short" else 1 - self.prob_no_trade)


class DecisionEngine:
    def __init__(self, params: StrategyParams | None = None, costs: CostModel | None = None,
                 seed: int = 0, event_times_ms: np.ndarray | None = None) -> None:
        self.p = params or StrategyParams()
        self.costs = costs or CostModel()
        self.rng = np.random.default_rng(seed)
        self.event_times_ms = event_times_ms
        self.transform: FeatureTransform | None = None
        self.models: dict[int, SideModel] = {}
        self.trained_until: int = -1

    @property
    def ready(self) -> bool:
        return bool(self.models)

    # ------------------------------------------------------------------ analysis
    def analyze(self, md: MarketData) -> FeatureSet:
        p = self.p
        blocks = [
            LiquidityEngine(p).compute(md),
            PriceActionEngine(p).compute(md),
            OrderFlowEngine(p).compute(md),
            RegimeDetector(p, event_times_ms=self.event_times_ms).compute(md),
            SessionEngine().compute(md),
        ]
        fs = build_feature_set(blocks)
        fs.atr = atr(md.high, md.low, md.close, p.atr_n)  # type: ignore[attr-defined]
        return fs

    def label(self, md: MarketData, fs: FeatureSet) -> dict[int, BarrierLabels]:
        a = fs.atr  # type: ignore[attr-defined]
        return {s: triple_barrier(md.open, md.high, md.low, md.close, a, s, self.p.tp_atr, self.p.sl_atr, self.p.horizon)
                for s in (1, -1)}

    # ------------------------------------------------------------------ training
    def fit(self, fs: FeatureSet, labels: dict[int, BarrierLabels], train_end: int, train_start: int = 0) -> bool:
        """Fit on decisions t in [train_start, train_end) whose outcome is fully known before train_end."""
        p = self.p
        start = max(train_start, WARMUP, train_end - p.train_window)
        idx = np.arange(start, train_end)
        lab = labels[1]
        ok = (lab.outcome[idx] >= 0) & (lab.end_idx[idx] < train_end) & (labels[-1].outcome[idx] >= 0) \
            & (labels[-1].end_idx[idx] < train_end)  # purge overlapping labels
        idx = idx[ok]
        if len(idx) < p.min_train:
            log.info("[Decision] not enough purged samples (%d < %d) at %d", len(idx), p.min_train, train_end)
            return False
        self.transform = FeatureTransform().fit(fs.raw[idx], fs.names, p.corr_drop)
        X = self.transform.transform(fs.raw[idx])
        cut = int(len(idx) * 0.8)
        models: dict[int, SideModel] = {}
        for side, lb in labels.items():
            y = lb.outcome[idx].astype(int)
            if len(np.unique(y[:cut])) < 3:
                log.info("[Decision] side %d lacks all outcome classes", side)
                return False
            m = BayesianSoftmax(3, p.l2).fit(X[:cut], y[:cut])
            raw = calibration_report(m.predict_proba(X[cut:]), y[cut:])
            T = m.calibrate_temperature(X[cut:], y[cut:])
            cal = calibration_report(m.predict_proba(X[cut:]), y[cut:], T)  # in-sample for the calibrator
            r, mae = lb.r[idx], lb.mae_r[idx]
            class_r = np.array([np.nanmean(r[y == k]) if np.any(y == k) else 0.0 for k in (TP, SL, TIMEOUT)])
            class_mae = np.array([np.nanmean(mae[y == k]) if np.any(y == k) else 0.0 for k in (TP, SL, TIMEOUT)])
            models[side] = SideModel(m, class_r, class_mae, float(np.mean(lb.bars_held[idx])), raw, cal)
        self.models = models
        self.trained_until = train_end
        return True

    # ------------------------------------------------------------------ costs
    def cost_r(self, md: MarketData, fs: FeatureSet, t: int, side: int) -> tuple[float, float]:
        c = self.costs
        a = fs.atr[t]  # type: ignore[attr-defined]
        risk_usd = self.p.sl_atr * a
        spread = c.spread_usd
        if md.quote_agg and md.quote_agg.get("spread_mean") is not None:
            spread = max(spread, float(md.quote_agg["spread_mean"][t]))
        if fs.blocks["regime"]["shock"][t] > 0:
            spread *= c.news_spread_mult
        per_oz = spread + 2 * (c.slippage_usd + c.slippage_vol_frac * a) + c.commission_per_lot_rt / XAUUSD.contract_size
        hold_days = (self.models[side].mean_hold if side in self.models else self.p.horizon / 2) * md.timeframe_sec / 86400
        swap = (c.swap_long_per_lot if side > 0 else c.swap_short_per_lot) / XAUUSD.contract_size
        per_oz += max(0.0, -swap) * hold_days * 7 / 5  # weekday rollovers incl. triple Wednesday
        per_oz -= max(0.0, swap) * hold_days * 7 / 5
        per_oz *= c.stress_multiplier
        return per_oz / risk_usd if risk_usd > 0 else np.inf, risk_usd

    # ------------------------------------------------------------------ decision
    def decide(self, md: MarketData, fs: FeatureSet, t: int) -> Decision:
        p = self.p
        context = fs.context(t)
        reg = fs.blocks["regime"]
        regime = REGIMES[int(reg["regime"][t])]
        vol_state = VOL_STATES[int(reg["vol_state"][t])]
        of = fs.blocks["order_flow"]
        scores = (
            50 + 50 * liquidity_evidence(fs.blocks["liquidity"], t),
            50 + 50 * price_action_evidence(fs.blocks["price_action"], t),
            50 + 50 * order_flow_evidence(of, t),
        )
        a = fs.atr[t]  # type: ignore[attr-defined]
        base = dict(t=t, ts=int(md.ts[t]), regime=regime, vol_state=vol_state,
                    liquidity_score=scores[0], price_action_score=scores[1], order_flow_score=scores[2],
                    order_flow_proxy=bool(of.meta.get("proxy")), risk_reward=p.tp_atr / p.sl_atr,
                    stop_distance=p.sl_atr * a, target_distance=p.tp_atr * a, context=context)
        if not self.ready or t < WARMUP:
            return Decision(action="none", prob_long=np.nan, prob_short=np.nan, prob_no_trade=1.0,
                            ev_long_r=np.nan, ev_short_r=np.nan, confidence_long=0.0, confidence_short=0.0,
                            expected_return_r=0.0, expected_drawdown_r=0.0, ev_lower_r=np.nan,
                            ev_second_moment_r=np.nan, cost_r=np.nan,
                            reasons=["model not trained"], **base)
        x = self.transform.transform(fs.raw[t:t + 1])
        res = {}
        for side, sm in self.models.items():
            mean_p = sm.model.predict_proba(x)[0]
            cr, _ = self.cost_r(md, fs, t, side)
            # full posterior sampling only where the mean EV could pass the threshold (speed)
            n_draws = p.posterior_draws if mean_p @ sm.class_r - cr >= p.min_ev_r else 40
            draws = sm.model.sample_proba(x, n_draws, self.rng)[:, 0, :]
            ev_draws = draws @ sm.class_r - cr
            res[side] = dict(p=mean_p, ev=float(mean_p @ sm.class_r - cr), conf=float(np.mean(ev_draws > 0)),
                             dd=float(mean_p @ sm.class_mae), cost=cr, q10=float(np.quantile(ev_draws, 0.1)),
                             m2=float(mean_p @ (sm.class_r - cr) ** 2))
        L, S = res[1], res[-1]
        best = 1 if L["ev"] >= S["ev"] else -1
        b = res[best]
        reasons: list[str] = []
        side_name = "long" if best == 1 else "short"
        action = side_name
        if b["ev"] < p.min_ev_r:
            reasons.append(f"EV {b['ev']:.3f}R < {p.min_ev_r}R after costs")
        if b["conf"] < p.min_confidence:
            reasons.append(f"P(EV>0) {b['conf']:.2f} < {p.min_confidence}")
        if p.allowed_regimes is not None and regime not in p.allowed_regimes:
            reasons.append(f"regime {regime} not allowed")
        for rule in p.exclusion_rules:
            if rule.blocks(side_name, context):
                reasons.append(f"excluded: {rule.describe()} ({rule.reason})")
        if p.require_event and not any(context.get(k, 0) > 0 for k in EVENT_COLUMNS):
            reasons.append("no structural event")
        if reasons:
            action = "none"
        else:
            reasons.append(f"{side_name}: EV {b['ev']:.3f}R, P(EV>0) {b['conf']:.2f}, regime {regime}")
        return Decision(
            action=action, prob_long=float(L["p"][TP]), prob_short=float(S["p"][TP]),
            prob_no_trade=1 - max(L["conf"], S["conf"]),
            ev_long_r=L["ev"], ev_short_r=S["ev"], confidence_long=L["conf"], confidence_short=S["conf"],
            expected_return_r=b["ev"], expected_drawdown_r=b["dd"], ev_lower_r=b["q10"],
            ev_second_moment_r=b["m2"], cost_r=b["cost"], reasons=reasons, **base)

    def calibration_summary(self) -> dict[str, dict[str, float]]:
        return {("long" if s == 1 else "short"): {
            "brier_raw": m.calib_raw.brier, "brier": m.calib.brier, "ece_raw": m.calib_raw.ece,
            "ece": m.calib.ece, "temperature": m.calib.temperature, "n_calib": m.calib.n}
            for s, m in self.models.items()}
