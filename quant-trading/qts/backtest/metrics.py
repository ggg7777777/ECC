"""Performance metrics (trade- and equity-based).

Sharpe / Sortino use DAILY returns (trading day = 17:00 New York roll),
annualised with sqrt(252). Sortino's downside deviation is
sqrt(mean(min(r, 0)^2)) over all days. Expectancy is reported in USD and R.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from qts.risk.manager import trading_day


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    return float(np.max(1 - equity / peak))


def daily_returns(equity: np.ndarray, ts: np.ndarray) -> np.ndarray:
    if len(equity) < 2:
        return np.array([])
    last: dict[str, float] = {}
    for t, e in zip(ts, equity):
        last[trading_day(int(t))] = e
    vals = np.array(list(last.values()), dtype=float)
    prev = np.concatenate(([equity[0]], vals[:-1]))
    return vals / prev - 1


def trade_stats(pnl: np.ndarray, r: np.ndarray) -> dict[str, float]:
    n = len(pnl)
    if n == 0:
        return {"trades": 0, "win_rate": math.nan, "profit_factor": math.nan, "avg_win": math.nan,
                "avg_loss": math.nan, "expectancy_usd": math.nan, "expectancy_r": math.nan, "total_pnl": 0.0}
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    gl = -losses.sum()
    return {
        "trades": n,
        "win_rate": float(len(wins) / n),
        "profit_factor": float(wins.sum() / gl) if gl > 0 else math.inf,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "expectancy_usd": float(pnl.mean()),
        "expectancy_r": float(np.mean(r)),
        "total_pnl": float(pnl.sum()),
    }


def compute_metrics(trades: Iterable, equity: np.ndarray, ts: np.ndarray, initial_equity: float) -> dict:
    trades = list(trades)
    pnl = np.array([t.pnl_usd for t in trades], dtype=float)
    r = np.array([t.r_multiple for t in trades], dtype=float)
    side = np.array([t.side for t in trades], dtype=int)
    dr = daily_returns(equity, ts)
    sd = dr.std(ddof=1) if len(dr) > 1 else 0.0
    downside = math.sqrt(np.mean(np.minimum(dr, 0) ** 2)) if len(dr) else 0.0
    final = float(equity[-1]) if len(equity) else initial_equity
    mdd = max_drawdown(np.concatenate(([initial_equity], equity)))
    years = len(dr) / 252 if len(dr) else 0.0
    cagr = (final / initial_equity) ** (1 / years) - 1 if years > 0 and final > 0 else math.nan
    m = {
        "initial_equity": initial_equity,
        "final_equity": final,
        "return_pct": final / initial_equity - 1,
        "sharpe": float(dr.mean() / sd * math.sqrt(252)) if sd > 0 else math.nan,
        "sortino": float(dr.mean() / downside * math.sqrt(252)) if downside > 0 else math.nan,
        "max_drawdown": mdd,
        "calmar": float(cagr / mdd) if mdd > 0 and math.isfinite(cagr) else math.nan,
        "days": len(dr),
        **trade_stats(pnl, r),
    }
    m["long"] = trade_stats(pnl[side == 1], r[side == 1])
    m["short"] = trade_stats(pnl[side == -1], r[side == -1])
    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    m["exit_reasons"] = reasons
    m["total_costs_usd"] = float(sum(t.costs_usd for t in trades))
    m["total_swap_usd"] = float(sum(t.swap_usd for t in trades))
    return m
