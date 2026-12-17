"""CSV import/export for bar data.

Columns (header required): ``ts,open,high,low,close,volume[,taker_buy_volume][,q_<name>...]``
``ts`` = bar open time, epoch milliseconds. ``q_*`` columns hold per-bar quote aggregates
(``q_spread_mean``, ``q_spread_max``, ``q_tick_rule_delta`` from Dukascopy/OANDA), so a CSV
round trip keeps the QUOTES order-flow tier. ``save_csv`` also writes ``<file>.meta.json`` with
the original source, and ``load_csv`` keeps it, so synthetic data never comes back labelled as real. Example row:
``1700000000000,2050.10,2052.40,2049.80,2051.95,1834,0.21,0.55,112``
"""
from __future__ import annotations

import csv
import json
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
        quote_agg={c[2:]: col(c) for c in header if c.startswith("q_")} or None,
        source=_source(path, source),
    )


def _meta_path(path: Path) -> Path:
    return path.with_name(path.name + ".meta.json")


def _source(path: Path, given: str | None) -> str:
    meta = _meta_path(path)
    if meta.exists():
        recorded = str(json.loads(meta.read_text()).get("source", ""))
        if recorded.startswith("synthetic"):
            return recorded          # provenance cannot be overridden into "real"
        return f"csv:{path.name}<-{recorded}" if recorded else (given or f"csv:{path.name}")
    return given or f"csv:{path.name}"


def save_csv(md: MarketData, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _meta_path(path).write_text(json.dumps({"source": md.source, "symbol": md.symbol,
                                            "timeframe_sec": md.timeframe_sec, "bars": len(md)}))
    cols = ["ts", "open", "high", "low", "close", "volume"]
    if md.taker_buy_volume is not None:
        cols.append("taker_buy_volume")
    quotes = sorted(md.quote_agg) if md.quote_agg else []
    cols += [f"q_{k}" for k in quotes]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(len(md)):
            row = [int(md.ts[i]), md.open[i], md.high[i], md.low[i], md.close[i], md.volume[i]]
            if md.taker_buy_volume is not None:
                row.append(md.taker_buy_volume[i])
            row += [float(md.quote_agg[k][i]) for k in quotes]  # type: ignore[index]
            w.writerow([repr(float(v)) if isinstance(v, float) else v for v in row])
