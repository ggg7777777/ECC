"""Pattern Discovery: hypothesis-free search for statistically confirmed regularities.

Search space (on a matrix of decision-time features F and an outcome r in R units):
  * every feature: binary flags -> (f >= 0.5), (f < 0.5);
    categorical codes (regime, vol_state, session, hour) -> (f == v);
    continuous -> lower tercile (f <= q1) and upper tercile (f > q2)
  * pairwise conjunctions of the K most significant single conditions
Statistic: Welch t-test of mean r inside vs outside the condition, minimum
support on both sides. Multiple testing: Benjamini–Hochberg FDR over the
*whole* family of tests (singles + pairs). A pattern is "confirmed" only if it
also replicates on a later, disjoint confirmation sample (same sign of the
effect and p < replicate_alpha there).

Works on trades (context of each trade) and on bars (all decision bars with
their triple-barrier outcome), so it can answer questions such as
"which liquidity sweeps lead to reversals" with far more data than trades alone:
``event_mask`` restricts the search to bars where an event fired.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from qts.core.config import Condition

CATEGORICAL = {"regime.regime", "regime.vol_state", "session.session", "session.hour_utc"}


@dataclass
class Pattern:
    conditions: tuple[Condition, ...]
    side: str
    n: int
    mean_r: float
    rest_mean_r: float
    p_value: float
    q_value: float
    replicated: bool | None = None
    confirm_n: int = 0
    confirm_mean_r: float = float("nan")
    confirm_p: float = float("nan")

    @property
    def effect(self) -> float:
        return self.mean_r - self.rest_mean_r

    def describe(self) -> str:
        cond = " AND ".join(c.describe() for c in self.conditions)
        rep = {True: "replicated", False: "NOT replicated", None: "unchecked"}[self.replicated]
        return (f"[{self.side}] {cond}: {self.mean_r:+.3f}R vs {self.rest_mean_r:+.3f}R "
                f"(n={self.n}, q={self.q_value:.3f}, {rep}"
                + (f": {self.confirm_mean_r:+.3f}R n={self.confirm_n}" if self.replicated is not None else "") + ")")


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def _welch_p(a: np.ndarray, b: np.ndarray) -> float:
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return float(p) if np.isfinite(p) else 1.0


class PatternDiscovery:
    def __init__(self, fdr_q: float = 0.1, min_support: int = 30, top_k_pairs: int = 12,
                 replicate_alpha: float = 0.1) -> None:
        self.fdr_q = fdr_q
        self.min_support = min_support
        self.top_k = top_k_pairs
        self.replicate_alpha = replicate_alpha

    def conditions(self, F: np.ndarray, names: list[str]) -> list[Condition]:
        out: list[Condition] = []
        for j, name in enumerate(names):
            col = F[:, j]
            col = col[np.isfinite(col)]
            if len(col) == 0:
                continue
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if name in CATEGORICAL:
                out += [Condition(name, "==", float(v)) for v in uniq]
            elif set(uniq.tolist()) <= {0.0, 1.0}:
                out += [Condition(name, ">=", 0.5), Condition(name, "<", 0.5)]
            else:
                q1, q2 = np.quantile(col, [1 / 3, 2 / 3])
                if q1 < q2:
                    out += [Condition(name, "<=", float(q1)), Condition(name, ">", float(q2))]
        return out

    @staticmethod
    def _mask(F: np.ndarray, names: list[str], conds: tuple[Condition, ...]) -> np.ndarray:
        idx = {n: i for i, n in enumerate(names)}
        m = np.ones(len(F), dtype=bool)
        for c in conds:
            if c.feature not in idx:
                return np.zeros(len(F), dtype=bool)
            col = F[:, idx[c.feature]]
            m &= Condition._OPS[c.op](col, c.value)
        return m

    def discover(self, F: np.ndarray, names: list[str], r: np.ndarray, side: str,
                 F_confirm: np.ndarray | None = None, r_confirm: np.ndarray | None = None,
                 event_mask: np.ndarray | None = None, event_mask_confirm: np.ndarray | None = None) -> list[Pattern]:
        if event_mask is not None:
            F, r = F[event_mask], r[event_mask]
        if F_confirm is not None and event_mask_confirm is not None:
            F_confirm, r_confirm = F_confirm[event_mask_confirm], r_confirm[event_mask_confirm]
        ok = np.isfinite(r)
        F, r = F[ok], r[ok]
        tested: list[tuple[tuple[Condition, ...], int, float, float, float]] = []
        singles = []
        for c in self.conditions(F, names):
            m = self._mask(F, names, (c,))
            if m.sum() < self.min_support or (~m).sum() < self.min_support:
                continue
            p = _welch_p(r[m], r[~m])
            tested.append(((c,), int(m.sum()), float(r[m].mean()), float(r[~m].mean()), p))
            singles.append((p, c))
        singles.sort(key=lambda x: x[0])
        top = [c for _, c in singles[: self.top_k]]
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                if top[i].feature == top[j].feature:
                    continue
                conds = (top[i], top[j])
                m = self._mask(F, names, conds)
                if m.sum() < self.min_support or (~m).sum() < self.min_support:
                    continue
                tested.append((conds, int(m.sum()), float(r[m].mean()), float(r[~m].mean()), _welch_p(r[m], r[~m])))
        if not tested:
            return []
        q = benjamini_hochberg(np.array([t[4] for t in tested]))
        out = []
        for (conds, n, mr, rest, p), qv in zip(tested, q):
            if qv > self.fdr_q:
                continue
            pat = Pattern(conds, side, n, mr, rest, p, float(qv))
            if F_confirm is not None and r_confirm is not None:
                okc = np.isfinite(r_confirm)
                Fc, rc = F_confirm[okc], r_confirm[okc]
                mc = self._mask(Fc, names, conds)
                pat.confirm_n = int(mc.sum())
                if mc.sum() >= max(10, self.min_support // 3) and (~mc).sum() >= 10:
                    pat.confirm_mean_r = float(rc[mc].mean())
                    pat.confirm_p = _welch_p(rc[mc], rc[~mc])
                    same_sign = np.sign(pat.confirm_mean_r - rc[~mc].mean()) == np.sign(pat.effect)
                    pat.replicated = bool(same_sign and pat.confirm_p < self.replicate_alpha)
                else:
                    pat.replicated = False
            out.append(pat)
        out.sort(key=lambda p: p.q_value)
        return out


def trade_matrix(trades, names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    if names is None:
        keys: set[str] = set()
        for t in trades:
            keys |= set(t.context)
        names = sorted(keys)
    F = np.array([[t.context.get(k, np.nan) for k in names] for t in trades], dtype=float).reshape(len(trades), len(names))
    return F, names


def bar_matrix(fs, idx: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Raw (un-standardised) engine columns for bars ``idx`` — same names as trade context."""
    names, cols = [], []
    for blk in fs.blocks.values():
        for k, v in blk.columns.items():
            names.append(f"{blk.engine}.{k}")
            cols.append(np.asarray(v, float)[idx])
    return np.column_stack(cols), names
