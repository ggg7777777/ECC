# Phase log

All test results below come from `pytest` in this repository. **No phase used real market
data**: the sandbox cannot reach market-data hosts (see DATA_AUDIT.md). Every backtest
number is from synthetic data and checks only that the machinery works.

| Phase | Scope | Tests (cumulative) | Notes |
|-------|-------|--------------------|-------|
| 1 Infrastructure | data audit, architecture, `MarketData`, XAU/USD instrument and calendar, data validation, Dukascopy / OANDA / CSV collectors, synthetic generator | 29 passed (phases 1–2) | Collectors are tested on payloads built to the documented formats, not on downloaded data. The initial crypto-venue design was refocused on XAU/USD at the user's request |
| 2 Analysis | liquidity, price action, order flow (tiered, proxy-labelled), sessions, regime + HMM | 29 passed | Prefix-invariance test on every engine |
| 3 Decision | triple-barrier labels, Bayesian softmax with Laplace posterior, calibration, EV after costs | 37 passed | **Bug found and fixed**: temperature-only calibration inflated P(TP). Predicted EV was +0.42R against realised −0.13R. Temperature plus class offsets reduced the predicted EV to +0.17R, against realised +0.02R on synthetic data. The remaining gap is selection bias, and was not tuned away on synthetic data |
| 4 Risk | gates, sizing (fractional Kelly cap), kill switch, order validation | 48 passed (phases 4–5) | |
| 5 Backtest | simulated broker (spread, slippage, commission, swap, gaps, weekend), metrics, validation pipeline (OOS, WF, MC, stress, DSR), promotion gate | 48 passed | |
| 6 Self-learning | trade DB, error tags, pattern discovery (BH-FDR plus replication), optimizer, registry with rollback | 54 passed | The registry refuses to activate a synthetic-validated version for trading |
| 7 Dashboard | static HTML: KPIs, equity curve with hover, long/short, exits, current market state, versions, SELF-LEARNING REPORT, provenance banner | 56 passed | Rendered and checked in light and dark mode |
| 8 Paper trading | `PaperTrader`: real-data fetchers, same per-bar path as the backtester, outage/stale handling, delayed trade persistence; CLI | 65 passed | **Bug found and fixed**: labels needed a full H-bar future even when the barrier had already been hit, so live training data differed from backtest training data. Labels are now prefix-consistent (new test). Paper and backtest decisions now match bar for bar |
| 9 Live trading | **not implemented** | — | No broker adapter. `qts live` exits with the go-live checklist (validation on real data, ≥ 3 months of paper trading, measured costs, adapter tests on a demo account, human review) |

Other fixes during phase 8:
* A CSV round trip used to drop spread columns (the QUOTES tier silently became OHLCV)
  and would have relabelled synthetic data as real. Fixed with `q_*` columns and a
  `.meta.json` provenance sidecar.
* The optimizer registered an ungated baseline as `approved` on real data. It now starts
  as `candidate`, and only `qts validate` (the gate) approves it.

## Real data (after phase 8)

* The sandbox network was opened to Dukascopy and OANDA practice. Dukascopy's per-IP rate
  limit blocks bulk downloads from the shared sandbox egress. The real-data path was
  verified on January 2020 (see DATA_AUDIT.md), but no real-data backtest or validation
  has been run.
* Fixes made while working against the live source:
  * a rate-limit-safe transport (throttle, back-off, Retry-After);
  * the monthly candle-file history path (2 requests per month);
  * a stitched hourly series for paper-trading warm-up;
  * per-hour tick aggregation, so memory stays flat;
  * `NoDataError`, so a weekend is no longer reported as a lost connection;
  * no caching of unpublished recent hours;
  * no over-fetching at month boundaries.
