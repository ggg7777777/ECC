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

## Instrument: XAU/USD only

Spot gold is an OTC market. **No public, consolidated trade tape or order book for spot
XAU/USD exists.** Every "volume" a retail feed publishes is either a tick count
(number of quote updates) or one liquidity provider's own volume. So:

* order-flow features on spot XAU/USD are **estimates from quotes**, never measured aggressor flow;
* real aggressor-side flow for gold exists only for the **COMEX GC futures** contract
  (CME data, paid). It is a different instrument, with basis to spot and different hours,
  and is supported only as an optional import (`TRADES` / `BAR_DELTA` tiers).

Instrument specification (`qts/core/instrument.py`): tick 0.01 USD, 1 lot = 100 oz.
Trading hours in New York time run Sunday 18:00 to Friday 17:00, with a daily break
17:00–18:00. Swap is charged at the 17:00 NY rollover, triple on Wednesday. The LBMA
fixes are at 10:30 and 15:00 London.

## Market data sources (audit)

| Source | Access | Historical? | What it gives | Used as |
|--------|--------|-------------|---------------|---------|
| Dukascopy datafeed (`datafeed.dukascopy.com`, hourly `.bi5` tick files) | free, no key | yes, back to ~2003 | bid/ask ticks with LP volumes | **primary research source**. Bars from mid prices, measured spread per bar, tick-rule delta estimate (`QUOTES` tier) |
| OANDA v20 REST (`api-fxpractice.oanda.com`) | free demo token | yes (candles) | bid/mid/ask candles, tick volume, order-book and position-book snapshots (every 20 min, one broker's clients only) | paper-trading feed; spread per bar; book snapshots as broker sentiment, not market depth |
| CSV import | file | any | OHLCV plus optional `q_*` quote columns | any vendor; provenance kept in a `.meta.json` sidecar |
| CME COMEX GC (DataMine / vendor exports) | paid | yes | real trades with aggressor side | optional `TRADES` tier; different instrument (basis risk) |

### Network status in this environment

The sandbox proxy only allows package registries and code hosts. Dukascopy and OANDA
are not on the allowlist (earlier exchange hosts returned proxy HTTP 403), so **no
real XAU/USD data has been downloaded in this environment**. Consequences:

* The collectors (`qts/data/dukascopy.py`, `qts/data/oanda.py`) are implemented against
  the published formats (bi5 = LZMA-compressed `>IIIff` records, month zero-based; v20 JSON),
  with an injectable HTTP transport. Their tests use payloads built to that format,
  **not** downloaded data.
* No result in this repository is a claim about real market performance. Every
  number so far comes from `qts/data/synthetic.py`. That data is tagged
  `source="synthetic"`, and reports, the CLI and the dashboard print a banner saying so.
  The registry refuses to activate a synthetic-validated version for trading.

## Order flow capability tiers

The system never fabricates order-flow data. Each dataset carries a
`DataCapabilities` record and the Order Flow Engine switches mode:

| Tier | Data present | Order-flow features | Limitation |
|------|--------------|---------------------|------------|
| `OHLCV` | bars + tick volume | *proxy* delta from close location value (CLV); absorption proxy (volume vs range) | proxy only: OF evidence is halved, every OF column is tagged `proxy` |
| `QUOTES` | + measured spread, tick-rule delta from quote changes (Dukascopy, OANDA) | delta *estimate*, CVD estimate, divergence, absorption, spread z-score | estimate from quote moves, not trades. Still `proxy` |
| `BAR_DELTA` | + aggressor buy volume per bar (COMEX GC export) | real bar delta and CVD | futures, not spot; no intra-bar footprint |
| `TRADES` | + trades with aggressor flag (COMEX GC) | + footprint imbalance, large trades, POC | futures; no book |
| `BOOK` | + recorded book snapshots | + book imbalance | only from self-recorded snapshots. OANDA's book is one broker's client orders |

A backtest on spot XAU/USD is therefore a **price/volume backtest with quote-based
proxies**. It is **not** an order-flow backtest, and every report says so
(`order_flow_limitations` in the run metadata and on the dashboard).

## Biases addressed by design

| Bias | Control |
|------|---------|
| Look-ahead | All feature engines are incremental/causal. A generic test checks that features computed on `data[:t]` equal the prefix of features computed on the full data. Swing points are only used after their confirmation bar |
| Data leakage | Labels look H bars forward; training sets are **purged** (label end < decision time) and embargoed |
| Survivorship | Not applicable to one continuously traded instrument. Vendor bias does apply: Dukascopy prices are one liquidity provider's quotes, so spreads and extremes can differ from your broker |
| Overfitting | Walk-forward, out-of-sample holdout, Deflated Sharpe Ratio that counts every tried candidate, FDR control in pattern discovery |
| Costs | Measured spread (floored at the configured minimum, widened on news/shock bars), commission per lot, volatility-dependent slippage, swap per 17:00 NY rollover (triple Wednesday); pessimistic intrabar fill order (stop before target), gap fills at the open |
| Weekend gaps | Positions close before the Friday close by default; a stop gapped through at the open fills at the open, not at the stop |
