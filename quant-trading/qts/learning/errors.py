"""Error Analysis Engine: why did trades lose, and what systematic mistakes recur?

Per-trade error tags (R = initial stop distance; TP_R = tp_atr / sl_atr):
  stop_hunt          stopped out (sl / sl_gap) and price then reached the
                     original target within H bars (post_exit_mfe_r >= TP_R + 1):
                     stop placed inside the liquidity that got swept
  premature_entry    winner whose MAE >= 0.7R: a better entry price existed
  early_exit         timeout/weekend exit with post-exit MFE >= 1R, or TP exit
                     with post-exit MFE >= 1.5R (target too close)
  false_breakout     loser entered with a breakout / BOS in the trade direction
                     at the decision bar
  against_sweep      long right after a buy-side liquidity grab (or short after a
                     sell-side grab): trading into the trap
  gap_loss           stop filled through a gap (loss > 1R)
  cost_dominated     |gross R| < cost_R: costs decided the outcome

Aggregate diagnostics:
  regime / session / volatility breakdown with Welch t-tests of expectancy vs the rest
  false signals: binary context flags whose presence lowers expectancy (p < alpha)
  EV calibration: mean predicted EV vs realised R (one-sample t-test of the gap)
  stop / target geometry: MAE quantiles of winners, MFE of losers
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from qts.core.config import StrategyParams
from qts.storage.db import TradeRecord

EVENT_FLAGS = (
    "liquidity.bsl_grab", "liquidity.ssl_grab", "liquidity.bsl_stop_hunt", "liquidity.ssl_stop_hunt",
    "liquidity.bsl_taken", "liquidity.ssl_taken", "price_action.bos_up", "price_action.bos_dn",
    "price_action.choch_up", "price_action.choch_dn", "price_action.mss_up", "price_action.mss_dn",
    "price_action.breakout_up", "price_action.breakout_dn", "price_action.false_break_up",
    "price_action.false_break_dn", "price_action.fvg_new_up", "price_action.fvg_new_dn",
    "price_action.disp_up", "price_action.disp_dn", "price_action.in_bull_ob", "price_action.in_bear_ob",
    "price_action.in_bull_fvg", "price_action.in_bear_fvg", "order_flow.bear_div", "order_flow.bull_div",
    "regime.shock", "session.near_rollover",
)


@dataclass
class GroupStat:
    key: str
    n: int
    mean_r: float
    rest_mean_r: float
    p_value: float


@dataclass
class ErrorReport:
    n_trades: int
    n_losers: int
    tags: dict[str, int]
    tag_examples: dict[str, list[int]]
    regimes: list[GroupStat]
    sessions: list[GroupStat]
    vol_states: list[GroupStat]
    false_signals: list[GroupStat]
    ev_calibration: dict[str, float]
    geometry: dict[str, float]
    findings: list[str] = field(default_factory=list)


def _welch(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return 1.0
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return float(p) if np.isfinite(p) else 1.0


def _group(trades: list[TradeRecord], key_fn, min_n: int = 10) -> list[GroupStat]:
    if not trades:
        return []
    r = np.array([t.r_multiple for t in trades])
    keys = np.array([str(key_fn(t)) for t in trades])
    out = []
    for k in sorted(set(keys)):
        m = keys == k
        if m.sum() < min_n:
            continue
        out.append(GroupStat(k, int(m.sum()), float(r[m].mean()),
                             float(r[~m].mean()) if (~m).any() else float("nan"), _welch(r[m], r[~m])))
    return out


class ErrorAnalyzer:
    def __init__(self, params: StrategyParams, alpha: float = 0.1) -> None:
        self.p = params
        self.alpha = alpha

    def tag(self, tr: TradeRecord) -> list[str]:
        tp_r = self.p.tp_atr / self.p.sl_atr
        ctx = tr.context
        long = tr.side > 0
        tags = []
        post = tr.post_exit_mfe_r if np.isfinite(tr.post_exit_mfe_r) else 0.0
        if tr.exit_reason in ("sl", "sl_gap") and post >= tp_r + 1.0:
            tags.append("stop_hunt")
        if tr.pnl_usd > 0 and tr.mae_r >= 0.7:
            tags.append("premature_entry")
        if (tr.exit_reason in ("timeout", "weekend") and post >= 1.0) or (tr.exit_reason == "tp" and post >= 1.5):
            tags.append("early_exit")
        if tr.pnl_usd <= 0:
            bo = ctx.get("price_action.breakout_up" if long else "price_action.breakout_dn", 0) \
                + ctx.get("price_action.bos_up" if long else "price_action.bos_dn", 0)
            if bo > 0:
                tags.append("false_breakout")
            if ctx.get("liquidity.bsl_grab" if long else "liquidity.ssl_grab", 0) > 0:
                tags.append("against_sweep")
            if tr.exit_reason == "sl_gap":
                tags.append("gap_loss")
            gross_r = tr.r_multiple + (tr.costs_usd / tr.risk_usd if tr.risk_usd else 0)
            if np.isfinite(tr.cost_r) and abs(gross_r) < tr.cost_r:
                tags.append("cost_dominated")
        return tags

    def analyze(self, trades: list[TradeRecord]) -> ErrorReport:
        tags: dict[str, int] = {}
        examples: dict[str, list[int]] = {}
        for i, tr in enumerate(trades):
            for tg in self.tag(tr):
                tags[tg] = tags.get(tg, 0) + 1
                examples.setdefault(tg, []).append(tr.id if tr.id is not None else i)
        false_sig = []
        for flag in EVENT_FLAGS:
            for side in (1, -1):
                sub = [t for t in trades if t.side == side]
                if len(sub) < 20:
                    continue
                rs = np.array([t.r_multiple for t in sub])
                on = np.array([t.context.get(flag, 0) > 0 for t in sub])
                if on.sum() < 8 or (~on).sum() < 8:
                    continue
                p = _welch(rs[on], rs[~on])
                if rs[on].mean() < rs[~on].mean() and p < self.alpha:
                    false_sig.append(GroupStat(f"{'long' if side > 0 else 'short'}:{flag}", int(on.sum()),
                                               float(rs[on].mean()), float(rs[~on].mean()), p))
        ev = np.array([t.ev_r for t in trades if np.isfinite(t.ev_r)])
        rr = np.array([t.r_multiple for t in trades if np.isfinite(t.ev_r)])
        gap = ev - rr
        ev_cal = {"n": len(ev), "mean_predicted_ev_r": float(ev.mean()) if len(ev) else float("nan"),
                  "mean_realised_r": float(rr.mean()) if len(rr) else float("nan"),
                  "overestimate_r": float(gap.mean()) if len(gap) else float("nan"),
                  "p_value": float(stats.ttest_1samp(gap, 0).pvalue) if len(gap) > 5 else 1.0}
        wins = [t for t in trades if t.pnl_usd > 0]
        losers = [t for t in trades if t.pnl_usd <= 0]
        geo = {
            "winner_mae_p50": float(np.quantile([t.mae_r for t in wins], 0.5)) if wins else float("nan"),
            "winner_mae_p90": float(np.quantile([t.mae_r for t in wins], 0.9)) if wins else float("nan"),
            "loser_mfe_p50": float(np.quantile([t.mfe_r for t in losers], 0.5)) if losers else float("nan"),
            "loser_share_mfe_ge_1r": float(np.mean([t.mfe_r >= 1 for t in losers])) if losers else float("nan"),
        }
        rep = ErrorReport(len(trades), len(losers), tags, examples, _group(trades, lambda t: t.regime),
                          _group(trades, lambda t: t.session), _group(trades, lambda t: t.vol_state),
                          false_sig, ev_cal, geo)
        rep.findings = self._findings(rep)
        return rep

    def _findings(self, rep: ErrorReport) -> list[str]:
        f = []
        n = max(rep.n_trades, 1)
        for tg, cnt in sorted(rep.tags.items(), key=lambda kv: -kv[1]):
            f.append(f"{tg}: {cnt} trades ({cnt / n:.0%})")
        for g in rep.regimes:
            if g.p_value < self.alpha and g.mean_r < g.rest_mean_r:
                f.append(f"regime '{g.key}' underperforms: {g.mean_r:+.2f}R vs {g.rest_mean_r:+.2f}R "
                         f"(p={g.p_value:.3f}, n={g.n})")
        for g in rep.false_signals:
            f.append(f"false signal {g.key}: {g.mean_r:+.2f}R when present vs {g.rest_mean_r:+.2f}R "
                     f"(p={g.p_value:.3f}, n={g.n})")
        ev = rep.ev_calibration
        if ev["n"] > 5 and ev["p_value"] < self.alpha and ev["overestimate_r"] > 0:
            f.append(f"EV overestimated by {ev['overestimate_r']:.2f}R (p={ev['p_value']:.3f}): thresholds too loose")
        return f
