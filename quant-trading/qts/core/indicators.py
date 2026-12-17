"""Causal numerical primitives.

Every function returns an array aligned with its input where element ``t``
depends only on inputs ``0..t`` (rolling windows are left-aligned, warm-up
values are NaN). ``swing_points`` is the one exception that looks right; it
therefore also returns the *confirmation* index, and callers may only use a
swing from that index on.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _windowed(x: np.ndarray, n: int, fn) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    if n <= 0 or len(x) < n:
        return out
    out[n - 1:] = fn(sliding_window_view(x, n), axis=-1)
    return out


def rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    return _windowed(x, n, np.mean)


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    return _windowed(x, n, lambda w, axis: np.std(w, axis=axis, ddof=1))


def rolling_median(x: np.ndarray, n: int) -> np.ndarray:
    return _windowed(x, n, np.median)


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    return _windowed(x, n, np.max)


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    return _windowed(x, n, np.min)


def rolling_zscore(x: np.ndarray, n: int) -> np.ndarray:
    """z_t = (x_t - mean(x_{t-n+1..t})) / std(...)."""
    mu = rolling_mean(x, n)
    sd = rolling_std(x, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (np.asarray(x, float) - mu) / sd
    z[~np.isfinite(z)] = 0.0
    return z


def rolling_percentile_rank(x: np.ndarray, n: int) -> np.ndarray:
    """Fraction of the trailing window (incl. t) that is <= x_t."""
    return _windowed(x, n, lambda w, axis: np.mean(w <= w[..., -1:], axis=axis))


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder smoothing (RMA): s_t = s_{t-1} + (x_t - s_{t-1}) / n, s_0 = x_0."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    if len(x) == 0:
        return out
    alpha = 1.0 / n
    acc = x[0]
    for i, v in enumerate(x):
        acc = acc + alpha * (v - acc) if i else v
        out[i] = acc
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.concatenate(([close[0]], close[:-1]))
    return np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 14) -> np.ndarray:
    return wilder(true_range(high, low, close), n)


def log_returns(close: np.ndarray) -> np.ndarray:
    r = np.zeros_like(close, dtype=float)
    r[1:] = np.diff(np.log(close))
    return r


def efficiency_ratio(close: np.ndarray, n: int) -> np.ndarray:
    """Kaufman ER = |c_t - c_{t-n}| / sum |c_i - c_{i-1}|, in [0, 1]."""
    out = np.full(len(close), np.nan)
    if len(close) <= n:
        return out
    net = np.abs(close[n:] - close[:-n])
    path = rolling_mean(np.abs(np.diff(close, prepend=close[0])), n)[n:] * n
    with np.errstate(invalid="ignore", divide="ignore"):
        out[n:] = np.where(path > 0, net / path, 0.0)
    return out


def rolling_slope_tstat(y: np.ndarray, n: int) -> np.ndarray:
    """t-statistic of the OLS slope of y on time over each trailing window."""
    y = np.asarray(y, dtype=float)
    out = np.full(len(y), np.nan)
    if len(y) < n or n < 3:
        return out
    t = np.arange(n, dtype=float)
    tc = t - t.mean()
    sxx = np.sum(tc ** 2)
    w = sliding_window_view(y, n)
    ym = w.mean(axis=1, keepdims=True)
    beta = (w - ym) @ tc / sxx
    resid = (w - ym) - np.outer(beta, tc)
    s2 = np.sum(resid ** 2, axis=1) / (n - 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        tstat = beta / np.sqrt(s2 / sxx)
    tstat[~np.isfinite(tstat)] = 0.0
    out[n - 1:] = tstat
    return out


def rolling_ar1_half_life(x: np.ndarray, n: int) -> np.ndarray:
    """Mean-reversion half-life from AR(1) fit of x_t - mean on x_{t-1} - mean.

    half_life = -ln 2 / ln(phi) for 0 < phi < 1, +inf otherwise (no reversion).
    """
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) < n + 1:
        return out
    w = sliding_window_view(x, n + 1)
    a = w[:, :-1] - w[:, :-1].mean(axis=1, keepdims=True)
    b = w[:, 1:] - w[:, 1:].mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = np.sum(a * b, axis=1) / np.sum(a * a, axis=1)
        hl = np.where((phi > 0) & (phi < 1), -np.log(2) / np.log(phi), np.inf)
    out[n:] = hl
    return out


def swing_points(series: np.ndarray, k: int, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fractal pivots: strict extreme vs the k bars before, non-strict vs the k after.

    Returns ``(index, confirm_index, price)``. ``confirm_index = index + k`` is
    the first bar at which the pivot is knowable without look-ahead.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 2 * k + 1:
        empty = np.array([], dtype=int)
        return empty, empty, np.array([], dtype=float)
    w = sliding_window_view(x, 2 * k + 1)
    centre = w[:, k]
    left, right = w[:, :k], w[:, k + 1:]
    if kind == "high":
        mask = (centre > left.max(axis=1)) & (centre >= right.max(axis=1))
    elif kind == "low":
        mask = (centre < left.min(axis=1)) & (centre <= right.min(axis=1))
    else:
        raise ValueError("kind must be 'high' or 'low'")
    idx = np.nonzero(mask)[0] + k
    return idx, idx + k, x[idx]


def forward_fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    valid = np.where(np.isfinite(x), np.arange(len(x)), 0)
    np.maximum.accumulate(valid, out=valid)
    out = x[valid]
    out[: np.argmax(np.isfinite(x)) if np.isfinite(x).any() else len(x)] = np.nan
    return out
