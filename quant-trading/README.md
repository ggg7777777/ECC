# qts: XAU/USD quantitative trading system

A research, backtest and paper-trading system for **spot gold (XAU/USD) only**. It has two
independent engines:

* **Module A, the trading engine**: liquidity, price action, order-flow proxies, regime
  detection, a calibrated Bayesian decision model that trades only when the expected value
  after all costs is positive, an independent risk engine, and a realistic execution simulator.
* **Module B, the self-learning engine**: a trade database with full context, error
  analysis, hypothesis-free pattern discovery with FDR control, and a strategy optimizer.
  The optimizer never changes the live strategy without OOS, walk-forward, Monte Carlo,
  stress and Deflated Sharpe validation, and keeps every version for rollback.

> **Status: no real-market result exists yet.** In the sandbox this was built in, Dukascopy
> rate-limits bulk downloads. The real-data path was verified on one month (January 2020),
> but every performance number produced so far comes from synthetic data and only checks
> that the pipeline works. Run `qts fetch` from your own machine to get history.
> Live trading is not implemented: there is no broker adapter, and `qts live` prints the
> go-live checklist instead.

## Install

```bash
cd quant-trading
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
```

Requires Python ≥ 3.11, NumPy and SciPy. No pandas, scikit-learn or deep learning.

## Use

```bash
# 1. real data: Dukascopy monthly bid/ask candles -> 1h mid bars with measured spread (free, no key)
#    (raise --min-interval if Dukascopy answers HTTP 429; --kind ticks adds a tick-rule delta, but is slow)
qts fetch --source dukascopy --start 2020-01-01 --end 2025-01-01 --out data/xau_h1.csv

# 2. walk-forward backtest -> trades in qts.sqlite, runs/latest/dashboard.html
qts backtest --data data/xau_h1.csv

# 3. validation + promotion gate (registers the version as approved / rejected)
qts validate --data data/xau_h1.csv

# 4. self-learning cycle: errors, patterns, candidate versions, each validated
qts learn --data data/xau_h1.csv

# 5. activate a version by hand (the optimizer never does it for you)
qts activate <version_id> --reason "passed gate on 2022-2024 data"

# 6. paper trading on live data, simulated fills
qts paper --source dukascopy --use-active

# OANDA instead of Dukascopy: the token comes from the environment only
OANDA_TOKEN=... qts paper --source oanda --use-active
```

`qts backtest --synthetic 3000` runs the whole pipeline on generated data. Every output
of such a run is marked SYNTHETIC.

## What it can and cannot see

Spot XAU/USD is OTC, so **there is no public trade tape or order book**. Order-flow
features are therefore estimates: the tick rule on quote changes, CLV, and the measured
spread. They are flagged `proxy` everywhere. Real aggressor flow exists only for COMEX GC
futures (paid data, different instrument). The system accepts it as an optional import,
but never invents it. See [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md).

News: no economic-calendar feed is built in. News shocks are detected from price and
volume, and you can pass a list of release times (FOMC/CPI/NFP) as `event_times_ms`.

## Docs

* [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md): data sources, order-flow tiers, biases
* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the 13 components and their interfaces
* [docs/MATH_MODELS.md](docs/MATH_MODELS.md): every formula
* [docs/PHASE_LOG.md](docs/PHASE_LOG.md): what was built and tested in each phase

## Tests

```bash
.venv/bin/pytest -q
```

The tests cover causality (prefix invariance), label prefix-consistency, calibration,
risk gates, execution costs, validation, self-learning, the dashboard, paper/backtest
parity, outage handling and the CLI.
