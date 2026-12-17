"""Aggregate real trade prints and book snapshots into per-bar order-flow columns.

Only measured data enters here. Each output column is aligned to bars.

Per bar ``b`` (trades with bar_open_b <= T < bar_open_b + tf):
  buy_vol, sell_vol          aggressor volume
  large_buy_vol/large_sell   volume of prints >= q-quantile of trade size in the
                             *previous* ``size_lookback`` bars (causal threshold)
  fp_buy_imb_levels          footprint levels where buy >= ratio * sell (and buy > 0)
  fp_sell_imb_levels         symmetric
  poc_pos                    (point-of-control price - low) / (high - low)
"""
from __future__ import annotations

from collections import deque

import numpy as np


def aggregate_trades(trades: dict[str, np.ndarray], bar_ts: np.ndarray, timeframe_sec: int,
                     tick: float, large_q: float = 0.99, size_lookback: int = 50,
                     imbalance_ratio: float = 3.0) -> dict[str, np.ndarray]:
    n = len(bar_ts)
    tf_ms = timeframe_sec * 1000
    cols = {k: np.zeros(n) for k in (
        "buy_vol", "sell_vol", "large_buy_vol", "large_sell_vol",
        "fp_buy_imb_levels", "fp_sell_imb_levels", "poc_pos")}
    cols["poc_pos"][:] = 0.5
    bar_idx = np.searchsorted(bar_ts, trades["ts"], side="right") - 1
    valid = (bar_idx >= 0) & (trades["ts"] < bar_ts[np.clip(bar_idx, 0, n - 1)] + tf_ms)
    history: deque[np.ndarray] = deque(maxlen=size_lookback)
    order = np.argsort(bar_idx, kind="stable")
    bounds = np.searchsorted(bar_idx[order], np.arange(n + 1))
    for b in range(n):
        sel = order[bounds[b]:bounds[b + 1]]
        sel = sel[valid[sel]]
        threshold = np.quantile(np.concatenate(history), large_q) if len(history) >= 5 else np.inf
        if len(sel) == 0:
            history.append(np.array([]))
            continue
        px, q, buy = trades["price"][sel], trades["qty"][sel], trades["is_buy_aggressor"][sel]
        cols["buy_vol"][b] = q[buy].sum()
        cols["sell_vol"][b] = q[~buy].sum()
        big = q >= threshold
        cols["large_buy_vol"][b] = q[big & buy].sum()
        cols["large_sell_vol"][b] = q[big & ~buy].sum()
        level = np.round(px / tick).astype(np.int64)
        lv, inv = np.unique(level, return_inverse=True)
        bv = np.bincount(inv, weights=np.where(buy, q, 0.0), minlength=len(lv))
        sv = np.bincount(inv, weights=np.where(~buy, q, 0.0), minlength=len(lv))
        cols["fp_buy_imb_levels"][b] = np.sum((bv > 0) & (bv >= imbalance_ratio * sv))
        cols["fp_sell_imb_levels"][b] = np.sum((sv > 0) & (sv >= imbalance_ratio * bv))
        poc = lv[np.argmax(bv + sv)] * tick
        lo, hi = px.min(), px.max()
        cols["poc_pos"][b] = (poc - lo) / (hi - lo) if hi > lo else 0.5
        history.append(q)
    return cols


def aggregate_book(snapshots: list[dict[str, np.ndarray]], bar_ts: np.ndarray, timeframe_sec: int,
                   depth_bps: float = 25.0) -> dict[str, np.ndarray]:
    """Last recorded snapshot within each bar -> bid/ask depth within ``depth_bps`` of mid.

    Bars without a snapshot get NaN (never forward-filled into a fake book).
    """
    n = len(bar_ts)
    bid_depth = np.full(n, np.nan)
    ask_depth = np.full(n, np.nan)
    tf_ms = timeframe_sec * 1000
    for snap in snapshots:
        b = int(np.searchsorted(bar_ts, snap["ts"], side="right") - 1)
        if b < 0 or snap["ts"] >= bar_ts[b] + tf_ms:
            continue
        bids, asks = snap["bids"], snap["asks"]
        if len(bids) == 0 or len(asks) == 0:
            continue
        mid = (bids[0, 0] + asks[0, 0]) / 2
        band = mid * depth_bps / 1e4
        bid_depth[b] = bids[bids[:, 0] >= mid - band, 1].sum()
        ask_depth[b] = asks[asks[:, 0] <= mid + band, 1].sum()
    return {"bid_depth": bid_depth, "ask_depth": ask_depth}
