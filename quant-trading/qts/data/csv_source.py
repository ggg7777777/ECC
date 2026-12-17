"""CSV import/export for bar data.

Columns (header required): ``ts,open,high,low,close,volume[,taker_buy_volume]``
``ts`` = bar open time, epoch milliseconds. Example row:
``1700000000000,37000.5,37100.0,36950.0,37050.2,123.45,61.2``
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from qts.core.types import MarketData

REQUIRED = ("ts", "open", "high", "low", "close", "volume")


def load_csv(path: str | Path, symbol: str, timeframe_sec: int, source: str | None = None) -> MarketData:
    path = Path(path)
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = list(reader)
    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows], dtype=float)

    return MarketData(
        symbol=symbol,
        timeframe_sec=timeframe_sec,
        ts=np.array([int(float(r["ts"])) for r in rows], dtype=np.int64),
        open=col("open"), high=col("high"), low=col("low"), close=col("close"), volume=col("volume"),
        taker_buy_volume=col("taker_buy_volume") if "taker_buy_volume" in header else None,
        source=source or f"csv:{path.name}",
    )


def save_csv(md: MarketData, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["ts", "open", "high", "low", "close", "volume"]
    if md.taker_buy_volume is not None:
        cols.append("taker_buy_volume")
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(len(md)):
            row = [int(md.ts[i]), md.open[i], md.high[i], md.low[i], md.close[i], md.volume[i]]
            if md.taker_buy_volume is not None:
                row.append(md.taker_buy_volume[i])
            w.writerow([repr(float(v)) if isinstance(v, float) else v for v in row])
