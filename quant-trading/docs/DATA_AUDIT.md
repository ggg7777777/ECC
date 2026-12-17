# Phase 1 — Infrastructure & Data Audit

## Host project

`quant-trading/` lives inside the ECC repository, which is a Claude Code plugin
(Node.js). Nothing in ECC is reusable for market data, execution or quant
research, so the trading system is a self-contained Python package (`qts`)
with its own `pyproject.toml`, virtualenv and test suite. It does not touch
ECC's Node test runner.

## Runtime

| Item | Status |
|------|--------|
| Python | 3.13 |
| NumPy / SciPy | installed into `quant-trading/.venv` |
| pandas / polars | **not used**: every model works on NumPy arrays, so a dataframe library would add a dependency without adding capability |
| scikit-learn / PyTorch | **not used**: the only learned model is a regularised multinomial logistic regression with a Laplace posterior, about 150 lines of NumPy/SciPy, fully inspectable |
| Database | SQLite (stdlib). The schema is plain SQL and portable to PostgreSQL/TimescaleDB once an instance exists; none is available in this environment |

## Market data sources (audit)

The design assumes a crypto spot/perpetual venue because that is the only
asset class where free, historical, **aggressor-side** trade data exists.
Reference venue: Binance public REST API (no key needed for market data).

| Data | Endpoint | Historical? | What it enables |
|------|----------|-------------|-----------------|
| OHLCV + taker-buy volume | `/api/v3/klines` | yes, years | Real bar-level volume delta and CVD (taker buy vs taker sell volume are *measured*, not estimated) |
| Aggregated trades with aggressor flag | `/api/v3/aggTrades` | yes | Footprint (price × side volume), large-trade detection, per-bar delta from ticks |
| Order book depth | `/api/v3/depth` | **no**: snapshot of *now* only | Book imbalance, liquidity withdrawal; only obtainable by recording live |
| Funding rate (perp) | `/fapi/v1/fundingRate` | yes | Carry cost in backtests |

### Network status in this environment

All exchange hosts are blocked by the sandbox proxy (HTTP 403 from the
proxy) at the time of writing. Consequences:

* The collectors (`qts/data/binance.py`) are implemented against the real API
  contract with an injectable HTTP transport. Their tests use a recorded
  payload shape, **not** live data.
* No backtest result in this repository is a claim about real market
  performance until a dataset fetched from a real source is supplied
  (`qts fetch ...` or a CSV export).
* The synthetic generator in `qts/data/synthetic.py` exists only for tests
  and for exercising the pipeline. Everything it produces is tagged
  `source="synthetic"`, and reports print a banner saying so.

## Order flow capability tiers

The system never fabricates order-flow data. Each dataset carries a
`DataCapabilities` record and the Order Flow Engine switches mode:

| Tier | Data present | Order-flow features | Limitation |
|------|--------------|---------------------|------------|
| `OHLCV` | OHLCV only | *Proxy* delta from close location value (CLV); absorption proxy (volume vs range) | Proxy only: every OF feature is tagged `proxy`, the OF score is down-weighted, and reports state that no order-flow backtest was done |
| `BAR_DELTA` | + taker buy volume | Real delta, real CVD, CVD/price divergence, absorption | No intra-bar footprint, no book |
| `TRADES` | + aggTrades | + footprint imbalance, large-trade flow, POC location | No book |
| `BOOK` | + recorded depth snapshots | + book imbalance, depth withdrawal | Only available in paper/live mode or from a self-recorded archive |

A backtest on `BAR_DELTA` data is a bar-level delta backtest. It is **not**
a footprint or order-book backtest, and reports say so explicitly.

## Biases addressed by design

| Bias | Control |
|------|---------|
| Look-ahead | All feature engines are incremental/causal. A generic test checks that features computed on `data[:t]` equal the prefix of features computed on the full data. Swing points are only used after their confirmation bar |
| Data leakage | Labels look H bars forward; training sets are **purged** (label end < decision time) and embargoed |
| Survivorship | Single-instrument research on instruments that still trade; the universe file must record delisted symbols when multi-asset is enabled (documented limitation) |
| Overfitting | Walk-forward, out-of-sample holdout, Deflated Sharpe Ratio that counts every tried candidate, FDR control in pattern discovery |
| Costs | Commission, spread, volatility- and size-dependent slippage, funding; pessimistic intrabar fill order (stop before target) |
