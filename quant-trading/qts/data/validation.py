"""Market-data quality checks.

``validate_bars`` never modifies data. It returns a report plus a per-bar
``bad`` mask; the risk engine refuses to open positions on bad bars, and the
paper trader halts when the latest bar is bad or stale.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from qts.core.instrument import XAUUSD
from qts.core.types import MarketData

log = logging.getLogger("qts.data")


@dataclass
class DataQualityReport:
    n_bars: int
    issues: dict[str, int] = field(default_factory=dict)
    bad: np.ndarray | None = None
    gap_indices: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        hard = {k: v for k, v in self.issues.items() if k not in ("gaps", "return_outliers")}
        return not any(hard.values())

    def summary(self) -> str:
        if not any(self.issues.values()):
            return f"{self.n_bars} bars, no issues"
        parts = ", ".join(f"{k}={v}" for k, v in self.issues.items() if v)
        return f"{self.n_bars} bars: {parts}"


def validate_bars(md: MarketData, outlier_mad: float = 15.0) -> DataQualityReport:
    n = len(md)
    bad = np.zeros(n, dtype=bool)
    issues: dict[str, int] = {}

    def flag(name: str, mask: np.ndarray, hard: bool = True) -> None:
        issues[name] = int(mask.sum())
        if hard:
            bad[mask] = True

    finite = np.isfinite(md.open) & np.isfinite(md.high) & np.isfinite(md.low) & np.isfinite(md.close) & np.isfinite(md.volume)
    flag("non_finite", ~finite)
    flag("non_positive_price", finite & ((md.open <= 0) | (md.high <= 0) | (md.low <= 0) | (md.close <= 0)))
    flag("negative_volume", md.volume < 0)
    flag("price_out_of_xauusd_range", finite & ((md.low < XAUUSD.price_min_sane) | (md.high > XAUUSD.price_max_sane)))
    if md.quote_agg and md.quote_agg.get("spread_mean") is not None:
        flag("negative_spread", np.asarray(md.quote_agg["spread_mean"]) < 0)
    body_hi = np.maximum(md.open, md.close)
    body_lo = np.minimum(md.open, md.close)
    flag("ohlc_inconsistent", (md.high < body_hi - 1e-12) | (md.low > body_lo + 1e-12) | (md.high < md.low))
    if md.taker_buy_volume is not None:
        tb = md.taker_buy_volume
        flag("taker_volume_invalid", (tb < -1e-12) | (tb > md.volume * (1 + 1e-9) + 1e-12))

    dt = np.diff(md.ts)
    tf_ms = md.timeframe_sec * 1000
    dup = np.zeros(n, dtype=bool)
    dup[1:] = dt <= 0
    flag("non_monotonic_or_duplicate_ts", dup)
    gaps = np.zeros(n, dtype=bool)
    gaps[1:] = dt > tf_ms
    flag("gaps", gaps, hard=False)  # XAUUSD: daily rollover and weekends produce expected gaps

    r = np.zeros(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r[1:] = np.diff(np.log(np.where(md.close > 0, md.close, np.nan)))
    r = np.nan_to_num(r)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 or 1e-12
    flag("return_outliers", np.abs(r) > outlier_mad * mad, hard=False)

    report = DataQualityReport(n_bars=n, issues=issues, bad=bad, gap_indices=list(np.nonzero(gaps)[0]))
    if not report.ok:
        log.warning("[DataValidation] %s %s", md.symbol, report.summary())
    return report


def is_stale(last_bar_open_ms: int, now_ms: int, timeframe_sec: int, tolerance_bars: int) -> bool:
    """True when the newest *closed* bar is older than ``tolerance_bars`` bars."""
    expected_latest_open = now_ms - 2 * timeframe_sec * 1000  # last fully closed bar
    return last_bar_open_ms < expected_latest_open - tolerance_bars * timeframe_sec * 1000
