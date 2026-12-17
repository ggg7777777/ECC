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
| Dukascopy monthly 1h candle files (`{SIDE}_candles_hour_1.bi5`) | free, no key | yes, back to ~2003 | bid and ask OHLC + volume per hour | **bulk history** (2 requests per month): mid bars, measured spread, OHLCV-proxy delta |
| Dukascopy hourly tick files (`{HH}h_ticks.bi5`) | free, no key | yes | bid/ask ticks with LP volumes | recent hours and paper trading; tick-rule delta estimate (`QUOTES` tier), one request per hour of data |
| OANDA v20 REST (`api-fxpractice.oanda.com`) | free demo token | yes (candles) | bid/mid/ask candles, tick volume, order-book and position-book snapshots (every 20 min, one broker's clients only) | paper-trading feed; spread per bar; book snapshots as broker sentiment, not market depth |
| CSV import | file | any | OHLCV plus optional `q_*` quote columns | any vendor; provenance kept in a `.meta.json` sidecar |
| CME COMEX GC (DataMine / vendor exports) | paid | yes | real trades with aggressor side | optional `TRADES` tier; different instrument (basis risk) |

### Network status in this environment

`datafeed.dukascopy.com` and `api-fxpractice.oanda.com` were added to this sandbox's
network allowlist during phase 8. What happened next:

* **Dukascopy answers, but rate-limits the sandbox's shared egress hard.** A few requests
  get through, then HTTP 429, then connection resets for minutes. A 5-year download
  managed 3 files in about 20 minutes. Real files fetched so far: hourly tick files for
  2024-03-04..05 and the January 2020 monthly candle files.
* The real-data path was checked end to end on January 2020 (502 hourly bars, closes
  1518–1599 USD, median spread 0.27 USD). Results: decoding, validation (clean; the only
  soft flags are the daily 17:00 NY breaks), every analysis engine (all features finite),
  and the OHLCV-proxy tier label. One month is too short to train the model, so **no
  real-data backtest exists yet**.
* OANDA needs a practice-account token. None was configured in this session.
* To get real results, run `qts fetch --source dukascopy --start 2020-01-01 --end 2025-01-01
  --out data/xau_h1.csv` from a machine with its own IP (Dukascopy's limit is per IP;
  use `--min-interval` if you hit 429s). Then run `qts validate` and `qts learn` on that file.
* The collectors are tested offline against payloads built to the documented formats
  (bi5 ticks `>IIIff`, candles `>IIIIIf`, month zero-based). The candle format was
  confirmed on a real file.
* Every number in the test suite and the phase log comes from `qts/data/synthetic.py`.
  That data is tagged `source="synthetic"`, and reports, the CLI and the dashboard print
  a banner saying so. The registry refuses to activate a synthetic-validated version
  for trading.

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
