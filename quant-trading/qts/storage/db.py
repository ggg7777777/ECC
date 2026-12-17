"""Trade History Database (SQLite, stdlib).

Schema is plain SQL so it ports to PostgreSQL/TimescaleDB unchanged apart
from types. Every closed trade is stored with the full decision-time context
(all engine features as JSON) so Module B can analyse *why* it was taken.

``mode`` distinguishes 'backtest' | 'paper' | 'live'; ``data_source`` keeps
e.g. 'synthetic' so simulated or synthetic results can never be presented as
real trading results.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    data_source TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side INTEGER NOT NULL,
    entry_bar INTEGER, exit_bar INTEGER,
    entry_ts INTEGER NOT NULL, exit_ts INTEGER NOT NULL,
    entry_price REAL, exit_price REAL, stop REAL, target REAL,
    lots REAL, risk_usd REAL,
    pnl_usd REAL, r_multiple REAL, costs_usd REAL, swap_usd REAL,
    exit_reason TEXT,
    mae_r REAL, mfe_r REAL, post_exit_mfe_r REAL, post_exit_mae_r REAL,
    regime TEXT, vol_state TEXT, session INTEGER, hour_utc INTEGER,
    prob REAL, ev_r REAL, confidence REAL, cost_r REAL,
    liquidity_score REAL, price_action_score REAL, order_flow_score REAL, order_flow_proxy INTEGER,
    reasons TEXT,
    context TEXT
);
CREATE INDEX IF NOT EXISTS ix_trades_version ON trades(strategy_version);
CREATE INDEX IF NOT EXISTS ix_trades_run ON trades(run_id);
CREATE TABLE IF NOT EXISTS strategy_versions (
    version_id TEXT PRIMARY KEY,
    parent_id TEXT,
    status TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    params TEXT NOT NULL,
    validation TEXT,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    created_ts INTEGER NOT NULL,
    strategy_version TEXT,
    body TEXT NOT NULL
);
"""


@dataclass
class TradeRecord:
    run_id: str
    mode: str
    data_source: str
    strategy_version: str
    symbol: str
    side: int
    entry_bar: int
    exit_bar: int
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    stop: float
    target: float
    lots: float
    risk_usd: float
    pnl_usd: float
    r_multiple: float
    costs_usd: float
    swap_usd: float
    exit_reason: str
    mae_r: float
    mfe_r: float
    post_exit_mfe_r: float = float("nan")
    post_exit_mae_r: float = float("nan")
    regime: str = ""
    vol_state: str = ""
    session: int = -1
    hour_utc: int = -1
    prob: float = float("nan")
    ev_r: float = float("nan")
    confidence: float = float("nan")
    cost_r: float = float("nan")
    liquidity_score: float = float("nan")
    price_action_score: float = float("nan")
    order_flow_score: float = float("nan")
    order_flow_proxy: int = 1
    reasons: list[str] = field(default_factory=list)
    context: dict[str, float] = field(default_factory=dict)
    id: int | None = None

    @property
    def win(self) -> bool:
        return self.pnl_usd > 0


_FLOAT_FIELDS = {f.name for f in fields(TradeRecord) if f.type in ("float", float)}


def _json_default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


def _clean(obj: Any) -> Any:
    """JSON has no NaN: store non-finite floats as null."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


class TradeStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    def insert_trades(self, trades: list[TradeRecord]) -> None:
        cols = [f.name for f in fields(TradeRecord) if f.name != "id"]
        sql = f"INSERT INTO trades ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        rows = []
        for tr in trades:
            d = asdict(tr)
            d["reasons"] = json.dumps(d["reasons"])
            d["context"] = json.dumps(_clean(d["context"]), default=_json_default)
            rows.append([d[c] for c in cols])
        with self.conn:
            self.conn.executemany(sql, rows)

    def trades(self, strategy_version: str | None = None, run_id: str | None = None,
               mode: str | None = None) -> list[TradeRecord]:
        q, args = "SELECT * FROM trades WHERE 1=1", []
        for col, val in (("strategy_version", strategy_version), ("run_id", run_id), ("mode", mode)):
            if val is not None:
                q += f" AND {col} = ?"
                args.append(val)
        cur = self.conn.execute(q + " ORDER BY entry_ts, id", args)
        names = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            d = dict(zip(names, row))
            d["reasons"] = json.loads(d["reasons"] or "[]")
            d["context"] = {k: (float("nan") if v is None else v) for k, v in json.loads(d["context"] or "{}").items()}
            for k in _FLOAT_FIELDS:
                if d.get(k) is None:
                    d[k] = float("nan")
            out.append(TradeRecord(**d))
        return out

    def save_version(self, version_id: str, parent_id: str | None, status: str, created_ts: int,
                     params: dict[str, Any], validation: dict[str, Any] | None, reason: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO strategy_versions VALUES (?,?,?,?,?,?,?) ON CONFLICT(version_id) DO UPDATE SET "
                "status=excluded.status, validation=excluded.validation, reason=excluded.reason",
                (version_id, parent_id, status, created_ts, json.dumps(params),
                 json.dumps(_clean(validation), default=_json_default) if validation else None, reason))

    def versions(self) -> list[dict[str, Any]]:
        cur = self.conn.execute("SELECT * FROM strategy_versions ORDER BY created_ts, rowid")
        names = [d[0] for d in cur.description]
        rows = [dict(zip(names, r)) for r in cur.fetchall()]
        for r in rows:
            r["params"] = json.loads(r["params"])
            r["validation"] = json.loads(r["validation"]) if r["validation"] else None
        return rows

    def set_status(self, version_id: str, status: str, reason: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE strategy_versions SET status=?, reason=? WHERE version_id=?",
                              (status, reason, version_id))

    def save_report(self, kind: str, created_ts: int, strategy_version: str | None, body: dict[str, Any]) -> None:
        with self.conn:
            self.conn.execute("INSERT INTO reports (kind, created_ts, strategy_version, body) VALUES (?,?,?,?)",
                              (kind, created_ts, strategy_version, json.dumps(_clean(body), default=_json_default)))

    def reports(self, kind: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT kind, created_ts, strategy_version, body FROM reports"
        cur = self.conn.execute(q + (" WHERE kind=?" if kind else "") + " ORDER BY id", (kind,) if kind else ())
        return [{"kind": k, "created_ts": c, "strategy_version": v, "body": json.loads(b)} for k, c, v, b in cur]
