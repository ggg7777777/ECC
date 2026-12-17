# Mathematical models

Every formula here is also stated in the docstring of the module that implements it.
The module is the authority. Notation: bar *t*, ATRₜ = Wilder ATR(14), R = the initial
stop distance (the unit of all trade outcomes), H = label horizon in bars.

## 1. Causality

Every feature at *t* is a function of bars `0..t` only. Swing points become usable at
their confirmation bar (pivot + k). The HMM is fitted once on a fixed early window and
then only *filtered* (forward pass, no smoothing). `tests/test_causality.py` checks that
features computed on a prefix equal the same rows computed on the full series.

## 2. Liquidity (`qts/analysis/liquidity.py`)

* **Pools**: unswept swing highs (BSL) and lows (SSL), single-linkage clustered when the
  gap ≤ `eq_tol_atr`·ATRₜ (volatility-adjusted distance). ≥ 2 members = equal highs/lows.
* **Sweep / grab / stop hunt**: highₜ > level (taken); taken and closed back inside (grab);
  grab of an equal-highs/lows pool (stop hunt).
* **Level density**: Gaussian KDE of active swing prices, bandwidth 0.5·ATR, age-decayed
  weights (half-life 100 bars).
* **Volume profile**: rolling histogram (`profile_bins` over `profile_window` bars).
  Voids are bins with density < 20% of the median bin.
* **Probability that a level is tested** within H bars (reflection principle for
  driftless Brownian log-price, per-bar volatility σ, log-distance d):

  P(hit) = 2·(1 − Φ(α·d / (σ√H)))

  α is fitted by maximum likelihood on past hit/no-hit outcomes (`fit_hit_scale`),
  because fat tails and mean reversion make α ≠ 1 for gold.

## 3. Price action (`qts/analysis/price_action.py`)

Every concept is a threshold on a measured quantity:

* BOS/CHoCH: close beyond the last confirmed swing (CHoCH if against the current bias).
* Displacement: |close − open| / ATR ≥ 1.2 with the close in the outer 25% of the range.
* MSS: a CHoCH on a displacement bar.
* FVG: lowₜ > highₜ₋₂ (bullish), size ≥ 0.1·ATR, active until filled.
* Order block: last opposite candle within 10 bars before a break.
* False breakout: close back inside within `false_break_m` bars.
* Compression / expansion: TR(10)/TR(100).
* Velocity: Δclose/(n·ATR).
* Mean-reversion speed: AR(1) half-life.

## 4. Order flow (`qts/analysis/order_flow.py`)

Delta by data tier:
* OHLCV: volume·CLV (proxy).
* QUOTES: tick rule on mid changes (estimate).
* BAR_DELTA/TRADES: 2·buy − volume (measured, COMEX GC only).

Derived features: CVD slope t-stat, CVD/price divergence tanh(t_p/3) − tanh(t_cvd/3),
absorption −z(delta)·max(0, 1 − body/0.5 ATR), aggression, spread z-score.
Spot XAU/USD has no public trade tape, so its order-flow features are always flagged
`proxy`, and their evidence weight in the display scores is halved.

## 5. Regime (`qts/regime/`)

Rules on the efficiency ratio, OLS slope t-stats (long and short window), ATR percentile,
TR(10)/TR(100) and a shock test (|r|/σ ≥ 4, or range/ATR ≥ 3 with volume z ≥ 2.5).
The output codes are ranging, trending up/down, breakout, reversal, accumulation,
distribution and news shock. A 2-state Gaussian HMM on [return, log range] (Baum–Welch
in log space, forward filtering only) gives P(turbulent). It is justified by gold's
volatility clustering around macro releases, and replaces a fixed percentile cut-off
for the volatility state.

## 6. Decision (`qts/decision/`)

**Labels (triple barrier)**. A decision at *t* enters at openₜ₊₁, with stop at
`sl_atr`·ATRₜ and target at `tp_atr`·ATRₜ. Bars t+1..t+H are walked:
* a gap through the stop fills at the open;
* if the stop and target are inside the same bar, the stop counts first (pessimistic);
* otherwise the outcome is a TIMEOUT at closeₜ₊H.

The label is a function of bars t..end only, so it is identical on a prefix of the data
once resolved. This guarantees backtest/paper parity. Training keeps only labels with
end < train_end (purging).

**Model**. One Bayesian multinomial logistic regression per side over
{TP, SL, TIMEOUT}, with prior W ~ N(0, λ⁻¹I) and a Laplace posterior N(W_MAP, H⁻¹),
where H = Σ xxᵀ⊗(diag p − ppᵀ) + λI. Features are standardised and clipped (±5).
Greedy pruning drops any column with |ρ| > 0.9 to an already kept one (no double counting).

**Calibration**. On the last 20% of the training window:
p = softmax(z/T + b), fitted by maximum likelihood with the last class's offset fixed at 0.
Reported per refit: Brier score, log loss, expected calibration error.

**Expected value** per side s:

EV_s = Σ_k p_s,k · R̄_s,k − cost_R

R̄_s,k is the mean realised R of class k in training, which includes gap losses and
partial timeouts.

cost_R = (spread·m_news + 2·slippage + commission/oz + E[swap]/oz) / (sl_atr·ATR)

The spread is the measured one when the data has it.

**Uncertainty**. S posterior draws of W give S draws of EV_s.
confidence_s = P(EV_s > 0), and P(no trade) = 1 − max_s confidence_s.

**Rule**. Trade side s only if E[EV_s] ≥ `min_ev_r` and confidence_s ≥ `min_confidence`,
and the regime/exclusion filters pass. The module scores 0–100 are display-only and are
never summed into the decision.

**Expected drawdown** = Σ_k p_k·MAE̅_k (in R). **R:R** = tp_atr/sl_atr.

## 7. Risk (`qts/risk/manager.py`)

Risk fraction:

f = min(risk_per_trade, max_risk_per_trade, ¼·max(0, E[R])/E[R²]) / (1 + consecutive_losses)

Lots = f·equity / (stop_usd_per_oz·100), capped by leverage and by max open risk
(all XAU positions have correlation 1).

Entry gates:
* latched drawdown kill switch;
* daily loss limit, using the 17:00 New York day;
* maximum open positions and no hedging;
* trades per day (overtrading);
* cooldown after a loss (revenge trading);
* pause after N consecutive losses;
* bad data, stale feed, lost connection, market closed, spread too wide.

Each order is also checked before it is placed:
* lot range;
* price sanity against the last price (fat finger);
* a stop is present;
* the client id is not a duplicate.

## 8. Execution model (`qts/execution/simulator.py`)

Fills use mid bars.
* Entry: openₜ₊₁ ± (half-spread + slippage).
* Half-spread = max(measured, minimum)/2, ×3 on shock bars.
* Slippage = fixed + 5%·ATR.
* Stops fill at the stop ∓ friction, or at the open when gapped through.
* Targets need the mid to trade through target + half-spread.
* Commission is per lot.
* Swap accrues per 17:00 New York rollover crossed, ×3 on Wednesday.
* Positions are closed before the weekend by default.

## 9. Validation (`qts/backtest/validation.py`)

* In-sample / out-of-sample split (35% OOS).
* Walk-forward folds over the OOS period.
* Monte Carlo bootstrap of OOS trade R (P(total ≤ 0), 95th-percentile drawdown in R).
* Stress tests: costs ×2 and ×3, entry delay +1 bar, high-volatility subset.
* Deflated Sharpe Ratio (Bailey & López de Prado, 2014), with N = every variant tried
  so far (registry count).
* Paired bootstrap of fold expectancy against the baseline gives P(improvement).

Promotion gate:
* ≥ 30 OOS trades;
* DSR ≥ 0.9;
* P(improvement) ≥ 0.8;
* drawdown ≤ 1.2 × baseline;
* ≥ 60% positive folds;
* positive at 2× costs;
* never on synthetic data.

## 10. Self-learning (`qts/learning/`)

* Error tags per trade: stop hunt (stopped out, then the target was reached),
  premature entry, early exit, false breakout, trading against a sweep, gap loss,
  cost-dominated.
* Group tests: Welch t-test of expectancy inside vs outside a group.
* Pattern discovery: binary, categorical and tercile conditions, plus pairwise
  conjunctions of the best singles. Benjamini–Hochberg FDR runs over the whole family.
  A pattern is confirmed only if it replicates on a later, disjoint sample.
  Discovery uses in-sample data only.
* Candidates: exclusion rules from replicated losing patterns, regime disabling, and
  stop/target/threshold probes. Each candidate runs the full validation and the gate.
  Accepted versions are registered and not activated automatically. Every version is
  stored, so any earlier one can be re-activated (rollback).
