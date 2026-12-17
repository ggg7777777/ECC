# Architecture

```
                    ┌──────────────────────── PRIMARY ENGINE (Module A) ─────────────────────────┐
 Market Data   ──►  │ Liquidity Engine ─┐                                                         │
 Collector          │ Price Action ─────┼─► Feature vector ─► Decision Engine ─► Risk Engine ─► Execution
 (+validation)      │ Order Flow ───────┤    (causal, aligned    (calibrated Bayesian    (gates,      (simulated /
                    │ Regime Detector ──┘     per bar)            multinomial model,      sizing)      paper broker)
                    └────────────────────────────────────────────── EV after costs) ──────────┬───────────────────┘
                                                                                               │ closed trades + full context
                    ┌──────────────────────── SECONDARY ENGINE (Module B) ───────────────────▼───────────────────┐
                    │ Trade History DB ─► Error Analysis ─► Pattern Discovery (FDR) ─► Strategy Optimizer          │
                    │                                                         │                                    │
                    │                     Strategy Registry ◄── Validation Pipeline (IS / OOS / WF / MC / stress /  │
                    │                     (versions, rollback)                  comparison + Deflated Sharpe)       │
                    └──────────────────────────────────────────────────────────────────────────────────────────────┘
                                     Performance Dashboard (static HTML + JSON) reads DB + registry
```

The two engines share only two things: the trade history database (A writes,
B reads) and the strategy registry (B writes candidates, a human or the
promotion gate activates one, A reads the active version). If Module B is
broken or absent, Module A keeps trading the last active version. If Module A
is stopped, Module B can still analyse history and run research backtests.

## Packages

| # | Component | Package | Interface |
|---|-----------|---------|-----------|
| 1 | Market Data Collector | `qts.data` | `DukascopyClient.fetch_bars()`, `OandaClient.fetch_candles()`, `load_csv()`, `validate_bars()` → `MarketData` (XAU/USD) |
| 2 | Liquidity Analysis Engine | `qts.analysis.liquidity` | `LiquidityEngine.compute(md) -> FeatureBlock` |
| 3 | Price Action Engine | `qts.analysis.price_action` | `PriceActionEngine.compute(md) -> FeatureBlock` |
| 4 | Order Flow Engine | `qts.analysis.order_flow` | `OrderFlowEngine.compute(md) -> FeatureBlock` (mode from `md.capabilities`) |
| 5 | Market Regime Detector | `qts.regime` | `RegimeDetector.compute(md) -> FeatureBlock` + `GaussianHMM` |
| 6 | Mathematical Decision Engine | `qts.decision` | `DecisionEngine.analyze(md)`, `.fit(fs, labels, train_end)`, `.decide(md, fs, t) -> Decision` |
| 7 | Risk Management Engine | `qts.risk` | `RiskManager.check_entry()`, `.size_position()`, `.validate_order()`, `.on_position_closed()` |
| 8 | Execution Engine | `qts.execution` | `SimulatedBroker` (fills, costs), `validate_order()` |
| 9 | Trade History Database | `qts.storage` | `TradeStore` (SQLite) |
| 10 | Error Analysis Engine | `qts.learning.errors` | `ErrorAnalyzer.analyze(trades) -> ErrorReport` |
| 11 | Strategy Optimization Engine | `qts.learning.optimizer` + `patterns` + `registry` | `StrategyOptimizer.run() -> OptimizationReport` |
| 12 | Backtesting Engine | `qts.backtest` | `Backtester(params).run(prepare(md, params)) -> BacktestResult`, `ValidationPipeline` |
| 13 | Performance Dashboard | `qts.dashboard` | `render_dashboard(...) -> html` |
| — | Paper trading loop | `qts.paper` | `PaperTrader.step()`: same per-bar code path as the backtester, real data, simulated fills |
| — | Command line | `qts.cli` | `qts fetch / backtest / validate / learn / activate / dashboard / paper / live` |

Every engine returns a `FeatureBlock`: named NumPy columns aligned to bars,
with a `meta` dict holding data-quality tags such as `proxy=True`. Engines
do not import each other. Only the decision engine composes them.

## Causality contract

`engine.compute(md)[name][t]` may depend only on bars `0..t`. This is
enforced by `tests/test_causality.py`: every engine is run on the full series
and on truncated prefixes, and the overlapping values must be identical.

## Decision timing

Features at bar *t* use the bar's close. An order created at *t* fills at
the open of *t+1*, plus spread and slippage. Stops and targets are evaluated
from *t+1* on, with the pessimistic rule (stop first when both lie inside
one bar's range).

## Strategy versioning

A `StrategyParams` JSON document (thresholds, barrier multipliers, regime
allow-list, exclusion rules, model hyper-parameters) has a content hash as
its id. The registry stores each version with its parent, status
(`candidate | approved | rejected | active | active_research | retired`; a version validated only on synthetic data can at most be `active_research` and is never used for trading), validation report and reason.
`registry.rollback(version_id)` re-activates any earlier version.

## Phase status

See [PHASE_LOG.md](PHASE_LOG.md) for the per-phase test results.
Mathematical definitions are in [MATH_MODELS.md](MATH_MODELS.md). Data
limitations are in [DATA_AUDIT.md](DATA_AUDIT.md).
