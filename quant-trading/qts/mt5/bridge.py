"""Exchange files with MetaTrader 5.

MT5 cannot run Python inside the Strategy Tester, so the work is split:
  1. ``mt5/QTS_ExportBars.mq5`` writes the broker's own H1 bars to ``qts_bars.csv``;
  2. ``build_signals`` runs the walk-forward backtest on them and keeps the orders that passed the
     risk gates. Every decision uses only bars closed before it (the model is retrained on the past);
  3. ``mt5/QTS_Replay.mq5`` executes those orders in the Strategy Tester with the broker's prices.

MT5 therefore tests execution, spread, swap and sizing. It does not recompute the decisions.

Times. MT5 bars carry broker server time. The engine needs UTC (sessions, London fix, NY rollover).
Most gold brokers run "New York + 7h", so that server midnight is 17:00 New York. ``detect_server_tz``
picks the convention under which the most bars fall inside XAU/USD trading hours. Signals are written
back in the original server time, so a conversion error can shift features but never the entry bar.

Prices. MT5 bars are bid prices: mid = bid + spread / 2.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from qts.backtest.engine import BacktestResult, _friday_close_next
from qts.core.instrument import NY, is_market_open
from qts.core.types import MarketData

BARS_FILE = "qts_bars.csv"
SIGNALS_FILE = "qts_signals.csv"
BAR_COLUMNS = ("time", "open", "high", "low", "close", "tick_volume", "spread")
SIGNAL_COLUMNS = ("entry_time", "exit_by", "side", "sl_dist", "tp_dist", "risk_frac", "entry_text")
SERVER_TZS = ("ny+7", "eet", "utc+0", "utc+1", "utc+2", "utc+3")
MIN_OPEN_SHARE = 0.97
CLOSE_LEAD_SEC = 300      # leave this long before a market close: no orders are accepted after it


@dataclass
class Mt5Bars:
    md: MarketData
    server_ts: np.ndarray     # broker server time of each bar, seconds
    server_tz: str
    open_share: float


def terminal_root() -> Path:
    return Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal"


def common_dir() -> Path:
    """Folder MT5 opens with FILE_COMMON; also reachable from local tester agents."""
    return terminal_root() / "Common" / "Files"


def server_to_utc(server_sec: int, tz: str) -> int:
    naive = datetime(1970, 1, 1) + timedelta(seconds=int(server_sec))
    if tz == "ny+7":
        aware = (naive - timedelta(hours=7)).replace(tzinfo=NY)
    elif tz == "eet":
        aware = naive.replace(tzinfo=ZoneInfo("Europe/Athens"))
    elif tz.startswith("utc"):
        aware = (naive - timedelta(hours=float(tz[3:] or 0))).replace(tzinfo=timezone.utc)
    else:
        raise ValueError(f"unknown server time zone {tz!r}; use one of {SERVER_TZS}")
    return int(aware.timestamp())


def _open_share(server_ts: np.ndarray, tz: str) -> float:
    return float(np.mean([is_market_open(server_to_utc(t, tz) * 1000) for t in server_ts]))


def detect_server_tz(server_ts: np.ndarray) -> tuple[str, float]:
    shares = {tz: _open_share(server_ts, tz) for tz in SERVER_TZS}
    best = max(shares, key=lambda k: shares[k])     # first listed wins a tie
    return best, shares[best]


def load_mt5_bars(path: str | Path, server_tz: str = "auto", timeframe_sec: int = 3600) -> Mt5Bars:
    path = Path(path)
    with path.open(newline="", encoding="ascii") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in BAR_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        rows = [[float(r[c]) for c in BAR_COLUMNS] for r in reader]
    if not rows:
        raise ValueError(f"{path}: no bars")
    a = np.array(rows)
    server = a[:, 0].astype(np.int64)
    if server_tz == "auto":
        server_tz, share = detect_server_tz(server)
        if share < MIN_OPEN_SHARE:
            raise ValueError(f"cannot tell the broker's server time (best guess {server_tz}: only {share:.1%} of bars "
                             "fall in XAU/USD trading hours). Check the symbol, or pass --server-tz")
    else:
        share = _open_share(server, server_tz)
    utc = np.array([server_to_utc(t, server_tz) for t in server], dtype=np.int64)
    if np.any(np.diff(utc) <= 0):
        raise ValueError(f"{path}: bar times are not increasing under server time {server_tz}")
    spread = a[:, 6]
    half = (spread / 2)[:, None]
    o, h, lo, c = (a[:, 1:5] + half).T
    md = MarketData(symbol="XAUUSD", timeframe_sec=timeframe_sec, ts=utc * 1000, open=o, high=h, low=lo, close=c,
                    volume=a[:, 5], quote_agg={"spread_mean": spread, "spread_max": spread.copy()},
                    source=f"mt5:{path.name}")
    return Mt5Bars(md, server, server_tz, share)


def build_signals(bars: Mt5Bars, res: BacktestResult, horizon: int, flat_before_weekend: bool = True) -> list[dict]:
    """One row per order the walk-forward run placed, in broker server time."""
    md, server, tf = bars.md, bars.server_ts, bars.md.timeframe_sec
    out = []
    for tr in sorted(res.trades, key=lambda x: x.entry_bar):
        decision = tr.entry_bar - 1
        equity = float(res.equity[decision - res.meta["start"]])
        last = min(decision + horizon, len(md) - 1)
        if flat_before_weekend:
            last = next((k for k in range(tr.entry_bar, last) if _friday_close_next(int(md.ts[k]), tf * 1000)), last)
        exit_by = int(server[last]) + tf
        if not is_market_open(int(md.ts[last]) + tf * 1000):
            exit_by -= CLOSE_LEAD_SEC
        entry = int(server[tr.entry_bar])
        out.append({
            "entry_time": entry, "exit_by": exit_by, "side": tr.side,
            "sl_dist": round(abs(tr.entry_price - tr.stop), 3), "tp_dist": round(abs(tr.target - tr.entry_price), 3),
            "risk_frac": round(tr.risk_usd / equity, 6),
            "entry_text": datetime.fromtimestamp(entry, tz=timezone.utc).strftime("%Y.%m.%d %H:%M"),
        })
    return out


def write_signals(signals: list[dict], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="ascii") as fh:
        w = csv.DictWriter(fh, SIGNAL_COLUMNS)
        w.writeheader()
        w.writerows(signals)


def install(source: Path, root: Path) -> list[Path]:
    """Copy the script and the expert into every MT5 data folder under ``root``.

    ``root`` may also be one data folder (File > Open Data Folder in MT5) or its MQL5 subfolder.
    """
    if root.name.upper() == "MQL5" and root.is_dir():
        folders = [root]
    elif (root / "MQL5").is_dir():
        folders = [root / "MQL5"]
    else:
        folders = sorted(root.glob("*/MQL5"))
    done = []
    for mql in folders:
        for name, sub in (("QTS_XAUUSD.mq5", "Experts"), ("QTS_ExportBars.mq5", "Scripts"),
                          ("QTS_Replay.mq5", "Experts")):
            target = mql / sub / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((source / name).read_bytes())
            done.append(target)
    return done
