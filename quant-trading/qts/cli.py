"""Command line entry point: ``qts <command>`` (or ``python -m qts.cli``).

  fetch      download XAU/USD bars (dukascopy | oanda) to CSV
  backtest   walk-forward backtest -> trades in the DB, metrics JSON, HTML dashboard
  validate   OOS + walk-forward + Monte Carlo + stress + DSR, then the promotion gate
  learn      self-learning cycle (errors, patterns, candidates, validation, registry)
  dashboard  rebuild the HTML dashboard from the DB
  paper      paper trading on real data with simulated fills
  mt5-install  copy the MT5 script and expert into every MetaTrader 5 found on this computer
  mt5-signals  broker bars exported from MT5 -> walk-forward orders for the MT5 Strategy Tester
  live       refused: no broker adapter; prints the go-live checklist

Every command that reads data prints whether that data is synthetic.
The OANDA token is read from the OANDA_TOKEN environment variable, never from arguments.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from qts.backtest.engine import Backtester, prepare
from qts.backtest.validation import GateConfig, ValidationPipeline, promotion_decision
from qts.core.config import CostModel, RiskConfig, StrategyParams
from qts.core.types import MarketData
from qts.dashboard.report import render_dashboard
from qts.data.csv_source import load_csv, save_csv
from qts.data.synthetic import generate
from qts.decision.engine import WARMUP
from qts.learning.optimizer import StrategyOptimizer
from qts.learning.registry import StrategyRegistry
from qts.storage.db import TradeStore

log = logging.getLogger("qts")

GO_LIVE_CHECKLIST = """Live trading is NOT enabled in this build. There is no broker execution adapter.
Before one is written and enabled, every item below must be true:
  1. The strategy version has status 'approved' from `qts validate` on REAL XAU/USD data (not synthetic),
     with OOS trades >= 30, DSR >= 0.9, positive stress (costs x2), positive walk-forward folds >= 60%.
  2. At least 3 months of `qts paper` on live data. Paper expectancy must sit inside the validation
     Monte Carlo band, and the kill switch must not have fired.
  3. Costs re-measured against the real broker's spread, commission and swap (CostModel updated).
  4. The broker adapter is tested against the broker's demo account: order ack, partial fills,
     rejects, reconnects, duplicate-order guard, and position reconciliation after a restart.
  5. Risk limits reviewed by a person and started at minimum size (0.01 lot).
"""


def _parse_dt(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def _load(args) -> MarketData:
    if getattr(args, "synthetic", None):
        md = generate(args.synthetic, seed=args.seed)
    elif getattr(args, "data", None):
        md = load_csv(args.data, "XAUUSD", args.tf, source=f"csv:{Path(args.data).name}")
    else:
        sys.exit("give --data CSV (real data) or --synthetic N (pipeline test only)")
    print(f"data: {md.source}, {len(md)} bars, synthetic={md.is_synthetic}")
    if md.is_synthetic:
        print("WARNING: synthetic data. Results check the pipeline and are NOT market results.")
    return md


def _params(args, store: TradeStore | None = None) -> StrategyParams:
    if getattr(args, "params", None):
        return StrategyParams.from_dict(json.loads(Path(args.params).read_text(encoding="utf-8")))
    if store is not None and getattr(args, "use_active", False):
        act = StrategyRegistry(store).active()
        if act:
            print(f"using active version {act['version_id']} ({act['status']})")
            return StrategyParams.from_dict(act["params"])
    return StrategyParams()


def cmd_fetch(args) -> None:
    if args.source == "dukascopy":
        from qts.data.dukascopy import DukascopyClient
        client = DukascopyClient(cache_dir=args.cache, min_interval=args.min_interval)
        if args.kind == "candles" and args.tf == 3600:
            md = client.fetch_hourly_candles(_parse_dt(args.start), _parse_dt(args.end))
        else:  # ticks: tick-rule delta estimate, but one request per hour of data (slow under rate limits)
            md = client.fetch_bars(_parse_dt(args.start), _parse_dt(args.end), args.tf)
    else:
        from qts.data.oanda import GRANULARITY, OandaClient
        token = os.environ.get("OANDA_TOKEN")
        if not token:
            sys.exit("set OANDA_TOKEN in the environment")
        gran = {v: k for k, v in GRANULARITY.items()}[args.tf]
        md = OandaClient(token, env=args.oanda_env).fetch_candles(
            gran, int(_parse_dt(args.start).timestamp() * 1000), int(_parse_dt(args.end).timestamp() * 1000))
    save_csv(md, args.out)
    print(f"saved {len(md)} bars from {md.source} to {args.out}")


def _save_backtest(store: TradeStore, res) -> None:
    store.insert_trades(res.trades)
    store.save_report("backtest", int(time.time() * 1000), res.meta["strategy_version"], {
        "metrics": res.metrics, "meta": res.meta,
        "equity": [float(x) for x in res.equity], "ts": [int(x) for x in res.ts]})


def cmd_backtest(args) -> None:
    store = TradeStore(args.db)
    md = _load(args)
    p = _params(args, store)
    res = Backtester(p, CostModel(), RiskConfig(), run_id=f"bt-{int(time.time())}").run(prepare(md, p),
                                                                                       keep_decisions=True)
    _save_backtest(store, res)
    m = res.metrics
    print(json.dumps({k: m[k] for k in ("trades", "return_pct", "sharpe", "max_drawdown", "profit_factor",
                                        "expectancy_r", "win_rate")}, indent=2, default=str))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"metrics": m, "meta": res.meta}, indent=2, default=str),
                                     encoding="utf-8")
    page = render_dashboard(m, res.meta, list(res.equity), list(res.ts), res.decisions[-1] if res.decisions else None,
                            store.versions(), _latest(store, "self_learning"))
    (out / "dashboard.html").write_text(page, encoding="utf-8")
    print(f"wrote {out / 'metrics.json'} and {out / 'dashboard.html'}")


def cmd_validate(args) -> None:
    store = TradeStore(args.db)
    md = _load(args)
    p = _params(args, store)
    reg = StrategyRegistry(store)
    rep = ValidationPipeline(CostModel(), RiskConfig()).run(prepare(md, p), p, n_trials=args.trials)
    ok, reasons = promotion_decision(rep, None, GateConfig())
    status = "approved" if ok else "rejected"
    reg.register(p, None, status, vars(rep), "; ".join(reasons) or "passed the gate")
    print(json.dumps(rep.summary(), indent=2, default=str))
    print(f"gate: {status.upper()} {'; '.join(reasons)}")


def cmd_learn(args) -> None:
    store = TradeStore(args.db)
    md = _load(args)
    p = _params(args, store)
    opt = StrategyOptimizer(prepare(md, p), store, max_candidates=args.max_candidates, auto_activate=False)
    rep = opt.run(p).to_dict()
    print(f"errors: {rep['errors']['findings']}")
    print(f"confirmed patterns: {rep['confirmed_patterns']}")
    for c in rep["candidates"]:
        print(f"  {c['version']} {'ACCEPTED' if c['accepted'] else 'rejected'}: {c['rationale']} | "
              f"{'; '.join(c['reasons'])}")
    print(f"promoted: {rep['promoted']} (activation is a separate, manual step: `qts activate`)")


def cmd_activate(args) -> None:
    store = TradeStore(args.db)
    StrategyRegistry(store).activate(args.version, args.reason, research_only=args.research_only)
    print(f"activated {args.version}")


def _latest(store: TradeStore, kind: str) -> dict | None:
    reps = store.reports(kind)
    return reps[-1]["body"] if reps else None


def _backtest_page(store: TradeStore) -> str | None:
    bt = _latest(store, "backtest")
    if bt is None:
        return None
    return render_dashboard(bt["metrics"], bt["meta"], bt["equity"], bt["ts"], None, store.versions(),
                            _latest(store, "self_learning"))


def _paper_page(store: TradeStore) -> str | None:
    """Latest paper run: equity from its per-step status reports, statistics from its stored trades."""
    import numpy as np
    from qts.backtest.metrics import compute_metrics
    reps = store.reports("paper_status")
    if not reps:
        return None
    run = reps[-1]["body"]["run_id"]
    rows = [r for r in reps if r["body"]["run_id"] == run]
    points = {int(r["body"]["last_bar_ts"]): float(r["body"]["equity"]) for r in rows}
    ts = sorted(points)
    eq = np.array([points[t] for t in ts])
    last = rows[-1]["body"]
    metrics = compute_metrics(store.trades(run_id=run), eq, np.array(ts, dtype=np.int64),
                              RiskConfig().initial_equity)
    meta = {"mode": last["mode"], "synthetic": last["mode"] != "paper",
            "strategy_version": rows[-1]["strategy_version"], "data_source": f"live feed (run {run})",
            "order_flow_tier": "see DATA_AUDIT.md"}
    return render_dashboard(metrics, meta, list(eq), ts, None, store.versions(), _latest(store, "self_learning"),
                            title="XAU/USD Quant System: paper trading", status=last)


def cmd_dashboard(args) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    while True:
        store = TradeStore(args.db)
        page = _paper_page(store) if args.source == "paper" else _backtest_page(store)
        if page is not None:
            tmp = out.with_suffix(".tmp")
            tmp.write_text(page, encoding="utf-8")
            tmp.replace(out)  # atomic: a browser never reads a half-written page
            print(f"wrote {out}", flush=True)
        elif not args.every:
            sys.exit(f"no {args.source} report in the DB yet; run `qts {args.source}` first")
        else:
            print(f"no {args.source} report in the DB yet; retrying in {args.every}s", flush=True)
        if not args.every:
            return
        time.sleep(args.every)


def cmd_paper(args) -> None:
    from qts.paper.trader import PaperTrader, dukascopy_fetcher, oanda_fetcher
    store = TradeStore(args.db)
    p = _params(args, store)
    if args.source == "dukascopy":
        from qts.data.dukascopy import DukascopyClient
        fetch = dukascopy_fetcher(DukascopyClient(cache_dir=args.cache), args.tf, args.history_days)
    else:
        from qts.data.oanda import GRANULARITY, OandaClient
        token = os.environ.get("OANDA_TOKEN")
        if not token:
            sys.exit("set OANDA_TOKEN in the environment")
        gran = {v: k for k, v in GRANULARITY.items()}[args.tf]
        fetch = oanda_fetcher(OandaClient(token, env=args.oanda_env), gran, args.history_days)
    print("PAPER TRADING: real market data, simulated fills, no orders are sent anywhere.")
    PaperTrader(p, fetch, store, run_id=f"paper-{int(time.time())}").run(args.poll, args.steps)


def cmd_mt5_install(args) -> None:
    from qts.mt5 import bridge
    source = Path(__file__).resolve().parent.parent / "mt5"
    root = Path(args.terminal_root) if args.terminal_root else bridge.terminal_root()
    done = bridge.install(source, root)
    if not done and not args.terminal_root and sys.stdin.isatty():
        print(f"MetaTrader 5 was not found in {root}.")
        print("In MT5 click File > Open Data Folder, copy the path from the address bar and paste it here.")
        root = Path(input("Path: ").strip().strip('"'))
        done = bridge.install(source, root)
    if not done:
        sys.exit(f"no MetaTrader 5 data folder (one with MQL5 inside) at {root}. Start MT5 once, or copy "
                 f"the .mq5 files from {source} by hand (README, section MT5)")
    for path in done:
        print(f"copied {path}")


def cmd_mt5_signals(args) -> None:
    from qts.mt5 import bridge
    path = Path(args.bars) if args.bars else bridge.common_dir() / bridge.BARS_FILE
    if not path.exists():
        sys.exit(f"{path} not found: run the script QTS_ExportBars on the XAUUSD chart in MT5 first")
    try:
        bars = bridge.load_mt5_bars(path, args.server_tz)
    except ValueError as e:
        sys.exit(str(e))
    md = bars.md
    print(f"bars: {len(md)}, server time {bars.server_tz} ({bars.open_share:.1%} inside trading hours)")
    p = _params(args, TradeStore(args.db))
    first = WARMUP + p.min_train
    if len(md) <= first + p.horizon:
        sys.exit(f"{len(md)} bars are too few: the first {first} only train the model. Export a longer history")
    print("computing walk-forward decisions, this takes a while...", flush=True)
    # research only: 1.0 lets the test cover the whole history; the expert has its own InpMaxDrawdown
    risk = RiskConfig(max_drawdown=1.0) if args.no_drawdown_stop else RiskConfig()
    res = Backtester(p, CostModel(), risk, run_id="mt5").run(prepare(md, p))
    signals = bridge.build_signals(bars, res, p.horizon, risk.flat_before_weekend)
    out = Path(args.out) if args.out else path.with_name(bridge.SIGNALS_FILE)
    bridge.write_signals(signals, out)
    print(f"saved {len(signals)} orders to {out}")
    if signals:
        print(f"last order: {signals[-1]['entry_text']} (server time)")
    for event in res.meta["risk_events"]:
        if "kill switch" in event.lower():
            print(f"NOTE: {event}: no orders after that point")
    if signals:
        m = res.metrics
        print("same orders in the Python simulator (simulated, not real trading): "
              f"return {m['return_pct']:.2%}, profit factor {m['profit_factor']:.2f}, "
              f"max drawdown {m['max_drawdown']:.2%}")
        print(f"in the MT5 Strategy Tester set the dates from {signals[0]['entry_text'][:10]} "
              f"to {signals[-1]['entry_text'][:10]} or later")
    else:
        print("the engine found no trade that passed its filters on this history")


def cmd_live(_args) -> None:
    print(GO_LIVE_CHECKLIST)
    sys.exit(2)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="qts", description="XAU/USD quantitative trading system")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(sp):
        sp.add_argument("--data", help="CSV with ts,open,high,low,close,volume[,spread...]")
        sp.add_argument("--synthetic", type=int, metavar="N", help="N synthetic bars (pipeline test only)")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--tf", type=int, default=3600, help="bar size in seconds")
        sp.add_argument("--db", default="qts.sqlite")
        sp.add_argument("--params", help="JSON file with StrategyParams")
        sp.add_argument("--use-active", action="store_true", help="use the registry's active version")

    f = sub.add_parser("fetch")
    f.add_argument("--source", choices=["dukascopy", "oanda"], default="dukascopy")
    f.add_argument("--start", required=True)
    f.add_argument("--end", required=True)
    f.add_argument("--tf", type=int, default=3600)
    f.add_argument("--out", required=True)
    f.add_argument("--cache", default="data/cache")
    f.add_argument("--min-interval", type=float, default=4.0,
                   help="seconds between Dukascopy requests (raise it if the source rate-limits)")
    f.add_argument("--kind", choices=["candles", "ticks"], default="candles",
                   help="dukascopy: monthly 1h candle files (fast, measured spread, OHLCV delta proxy) or hourly "
                        "tick files (tick-rule delta estimate, ~1 request per hour of data)")
    f.add_argument("--oanda-env", choices=["practice", "live"], default="practice")
    f.set_defaults(func=cmd_fetch)

    b = sub.add_parser("backtest")
    data_args(b)
    b.add_argument("--out", default="runs/latest")
    b.set_defaults(func=cmd_backtest)

    v = sub.add_parser("validate")
    data_args(v)
    v.add_argument("--trials", type=int, default=1, help="variants tried so far (for the Deflated Sharpe)")
    v.set_defaults(func=cmd_validate)

    le = sub.add_parser("learn")
    data_args(le)
    le.add_argument("--max-candidates", type=int, default=8)
    le.set_defaults(func=cmd_learn)

    a = sub.add_parser("activate")
    a.add_argument("version")
    a.add_argument("--reason", required=True)
    a.add_argument("--research-only", action="store_true")
    a.add_argument("--db", default="qts.sqlite")
    a.set_defaults(func=cmd_activate)

    d = sub.add_parser("dashboard")
    d.add_argument("--db", default="qts.sqlite")
    d.add_argument("--out", default="runs/dashboard.html")
    d.add_argument("--source", choices=["backtest", "paper"], default="backtest")
    d.add_argument("--every", type=float, default=0, help="regenerate every N seconds (0 = once)")
    d.set_defaults(func=cmd_dashboard)

    pp = sub.add_parser("paper")
    pp.add_argument("--source", choices=["dukascopy", "oanda"], default="dukascopy")
    pp.add_argument("--tf", type=int, default=3600)
    pp.add_argument("--poll", type=float, default=300.0, help="seconds between polls")
    pp.add_argument("--steps", type=int, default=None)
    pp.add_argument("--history-days", type=int, default=400)
    pp.add_argument("--cache", default="data/cache")
    pp.add_argument("--db", default="qts.sqlite")
    pp.add_argument("--params")
    pp.add_argument("--use-active", action="store_true")
    pp.add_argument("--oanda-env", choices=["practice", "live"], default="practice")
    pp.set_defaults(func=cmd_paper)

    mi = sub.add_parser("mt5-install")
    mi.add_argument("--terminal-root", help="MT5 data folder (default: search %%APPDATA%%\\MetaQuotes\\Terminal)")
    mi.set_defaults(func=cmd_mt5_install)

    ms = sub.add_parser("mt5-signals")
    ms.add_argument("--bars", help="default: qts_bars.csv in the MT5 common folder")
    ms.add_argument("--out", help="default: qts_signals.csv next to the bars")
    ms.add_argument("--server-tz", default="auto", help="auto, ny+7, eet or utc+N")
    ms.add_argument("--db", default="qts.sqlite")
    ms.add_argument("--params", help="JSON file with StrategyParams")
    ms.add_argument("--use-active", action="store_true")
    ms.add_argument("--no-drawdown-stop", action="store_true",
                    help="keep producing orders after the 10%% drawdown kill switch (to test the whole history)")
    ms.set_defaults(func=cmd_mt5_signals)

    li = sub.add_parser("live")
    li.set_defaults(func=cmd_live)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
