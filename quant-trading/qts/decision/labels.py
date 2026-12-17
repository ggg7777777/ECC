"""Triple-barrier trade outcomes (used for training labels and for analysis).

For a decision at bar t and side s (+1 long, -1 short):
  entry  = open_{t+1}                    (order placed at close_t fills next open)
  risk   = sl_atr * ATR_t                (R unit, USD per oz)
  stop   = entry - s * risk
  target = entry + s * tp_atr * ATR_t
Walk bars j = t+1 .. t+H:
  * gap through the stop at open_j        -> SL filled at open_j (loss can exceed 1R)
  * stop inside bar j                     -> SL (pessimistic: assumed before target)
  * target inside bar j                   -> TP
  * otherwise after H bars                -> TIMEOUT at close_{t+H}
Class codes: 0 = TP, 1 = SL, 2 = TIMEOUT, -1 = not known yet (no barrier hit and fewer than H
future bars). A label is a function of bars t..end_idx only, so it is identical whether computed on
a prefix of the data or on all of it, once end_idx is inside the prefix (needed for live/paper parity).
Also returns realised R, MAE/MFE in R, bars held and the label end index
(needed to purge training samples whose outcome overlaps the test period).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TP, SL, TIMEOUT, UNKNOWN = 0, 1, 2, -1


@dataclass
class BarrierLabels:
    side: int
    outcome: np.ndarray
    r: np.ndarray
    mae_r: np.ndarray
    mfe_r: np.ndarray
    bars_held: np.ndarray
    end_idx: np.ndarray


def triple_barrier(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, atr: np.ndarray,
                   side: int, tp_atr: float, sl_atr: float, horizon: int) -> BarrierLabels:
    n = len(c)
    outcome = np.full(n, UNKNOWN)
    r = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    mfe = np.full(n, np.nan)
    held = np.zeros(n, dtype=int)
    end = np.full(n, n + horizon, dtype=int)
    for t in range(n - 1):
        risk = sl_atr * atr[t]
        if not np.isfinite(risk) or risk <= 0:
            continue
        entry = o[t + 1]
        stop = entry - side * risk
        target = entry + side * tp_atr * atr[t]
        worst = best = 0.0
        full = t + horizon < n
        res = TIMEOUT if full else UNKNOWN
        exit_px = c[t + horizon] if full else np.nan
        j_end = t + horizon
        for j in range(t + 1, min(t + horizon, n - 1) + 1):
            fav = (h[j] - entry) if side > 0 else (entry - lo[j])
            adv = (entry - lo[j]) if side > 0 else (h[j] - entry)
            if j > t + 1 and (o[j] - stop) * side <= 0:  # gapped through the stop
                res, exit_px, j_end = SL, o[j], j
                worst = max(worst, adv)
                break
            worst = max(worst, adv)
            if (lo[j] <= stop) if side > 0 else (h[j] >= stop):
                res, exit_px, j_end = SL, stop, j
                break
            best = max(best, fav)
            if (h[j] >= target) if side > 0 else (lo[j] <= target):
                res, exit_px, j_end = TP, target, j
                break
        if res == UNKNOWN:  # no barrier hit yet and the horizon is not over: outcome not known
            continue
        outcome[t] = res
        r[t] = (exit_px - entry) * side / risk
        mae[t] = worst / risk
        mfe[t] = best / risk
        held[t] = j_end - t
        end[t] = j_end
    return BarrierLabels(side, outcome, r, mae, mfe, held, end)
