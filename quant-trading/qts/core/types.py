"""Core data containers shared by every engine.

All per-bar data is held as aligned NumPy arrays (index ``t`` == bar ``t``).
Nothing here performs analysis; these are plain, validated containers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np


class OrderFlowTier(str, Enum):
    """What order-flow information a dataset really contains (see DATA_AUDIT.md)."""

    OHLCV = "OHLCV"            # no aggressor information: proxies only
    QUOTES = "QUOTES"          # bid/ask ticks: measured spread, tick-rule delta *estimate*
    BAR_DELTA = "BAR_DELTA"    # taker buy volume per bar: real delta / CVD
    TRADES = "TRADES"          # aggregated trades: footprint, large trades
    BOOK = "BOOK"              # recorded depth snapshots


@dataclass(frozen=True)
class DataCapabilities:
    quotes: bool = False
    taker_volume: bool = False
    trades: bool = False
    book: bool = False

    @property
    def tier(self) -> OrderFlowTier:
        if self.book:
            return OrderFlowTier.BOOK
        if self.trades:
            return OrderFlowTier.TRADES
        if self.taker_volume:
            return OrderFlowTier.BAR_DELTA
        if self.quotes:
            return OrderFlowTier.QUOTES
        return OrderFlowTier.OHLCV


PRICE_FIELDS = ("open", "high", "low", "close", "volume")


@dataclass
class MarketData:
    """OHLCV bars plus whatever order-flow data is genuinely available.

    ``ts`` is the bar open time in epoch milliseconds.
    For XAUUSD (OTC) ``volume`` is broker/LP tick volume, an activity measure.
    ``quote_agg`` holds per-bar bid/ask aggregates from quote ticks.
    ``taker_buy_volume`` is measured aggressive-buy volume (exchange-traded
    gold futures only, e.g. COMEX GC exports).
    ``trade_agg`` holds per-bar aggregates built from real trade prints
    (see ``qts.data.aggregation``). ``book`` holds per-bar aggregates of
    recorded order-book snapshots. Missing data is ``None``, never invented.
    """

    symbol: str
    timeframe_sec: int
    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    taker_buy_volume: np.ndarray | None = None
    quote_agg: dict[str, np.ndarray] | None = None
    trade_agg: dict[str, np.ndarray] | None = None
    book: dict[str, np.ndarray] | None = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        n = len(self.ts)
        for name in PRICE_FIELDS:
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.shape != (n,):
                raise ValueError(f"{name} has shape {arr.shape}, expected ({n},)")
            setattr(self, name, arr)
        self.ts = np.asarray(self.ts, dtype=np.int64)
        if self.taker_buy_volume is not None:
            self.taker_buy_volume = np.asarray(self.taker_buy_volume, dtype=float)
            if self.taker_buy_volume.shape != (n,):
                raise ValueError("taker_buy_volume misaligned")
        for group in (self.quote_agg, self.trade_agg, self.book):
            if group:
                for key, arr in group.items():
                    if np.asarray(arr).shape != (n,):
                        raise ValueError(f"{key} misaligned")

    def __len__(self) -> int:
        return len(self.ts)

    @property
    def capabilities(self) -> DataCapabilities:
        return DataCapabilities(
            quotes=bool(self.quote_agg),
            taker_volume=self.taker_buy_volume is not None,
            trades=bool(self.trade_agg),
            book=bool(self.book),
        )

    @property
    def is_synthetic(self) -> bool:
        return self.source.startswith("synthetic")

    def slice(self, start: int, stop: int) -> "MarketData":
        sl = slice(start, stop)

        def cut(group: dict[str, np.ndarray] | None) -> dict[str, np.ndarray] | None:
            return {k: np.asarray(v)[sl] for k, v in group.items()} if group else group

        return replace(
            self,
            ts=self.ts[sl],
            open=self.open[sl],
            high=self.high[sl],
            low=self.low[sl],
            close=self.close[sl],
            volume=self.volume[sl],
            taker_buy_volume=None if self.taker_buy_volume is None else self.taker_buy_volume[sl],
            quote_agg=cut(self.quote_agg),
            trade_agg=cut(self.trade_agg),
            book=cut(self.book),
        )


@dataclass
class FeatureBlock:
    """Named per-bar columns produced by one engine.

    ``meta`` carries data-quality information, e.g. ``{"proxy": True}``.
    ``categorical`` lists columns holding integer category codes.
    """

    engine: str
    columns: dict[str, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)
    categorical: tuple[str, ...] = ()

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def names(self) -> list[str]:
        return list(self.columns)

    def row(self, t: int) -> dict[str, float]:
        return {k: float(v[t]) for k, v in self.columns.items()}


class Side(int, Enum):
    LONG = 1
    SHORT = -1

    @property
    def label(self) -> str:
        return "long" if self is Side.LONG else "short"
