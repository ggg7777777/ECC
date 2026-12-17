"""Strategy, risk and cost configuration.

``StrategyParams`` is the unit of versioning for Module B: it is serialised
to canonical JSON and its SHA-256 prefix is the strategy version id.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass(frozen=True)
class Condition:
    """Single predicate on a decision-time context feature: ``feature op value``."""

    feature: str
    op: str  # one of "<", "<=", ">", ">=", "==", "!="
    value: float

    _OPS = {
        "<": lambda a, b: a < b,
        "<=": lambda a, b: a <= b,
        ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b,
        "==": lambda a, b: a == b,
        "!=": lambda a, b: a != b,
    }

    def holds(self, context: dict[str, float]) -> bool:
        if self.feature not in context:
            return False
        return bool(self._OPS[self.op](context[self.feature], self.value))

    def describe(self) -> str:
        return f"{self.feature} {self.op} {self.value:g}"


@dataclass(frozen=True)
class ExclusionRule:
    """Conjunction of conditions (optionally restricted to one side) that vetoes a trade."""

    conditions: tuple[Condition, ...]
    side: str = "any"  # "long" | "short" | "any"
    reason: str = ""

    def blocks(self, side: str, context: dict[str, float]) -> bool:
        if self.side not in ("any", side):
            return False
        return all(c.holds(context) for c in self.conditions)

    def describe(self) -> str:
        body = " AND ".join(c.describe() for c in self.conditions)
        return f"[{self.side}] {body}"


@dataclass(frozen=True)
class StrategyParams:
    # --- analysis ---
    atr_n: int = 14
    swing_k: int = 3              # bars each side to confirm a minor (internal) swing
    swing_k_major: int = 10       # bars each side to confirm a major (external) swing
    eq_tol_atr: float = 0.15      # equal highs/lows tolerance in ATR units
    liq_lookback: int = 300       # bars of swing history kept for pools
    profile_window: int = 200     # bars in the rolling volume profile
    profile_bins: int = 48
    momentum_n: int = 5
    vol_short: int = 10
    vol_long: int = 100
    range_n: int = 20             # breakout reference range
    false_break_m: int = 3        # bars allowed for a breakout to fail
    of_window: int = 20           # order-flow divergence / z-score window
    regime_n: int = 50
    # --- trade geometry (barriers in ATR units) ---
    horizon: int = 24
    tp_atr: float = 2.0
    sl_atr: float = 1.0
    # --- entry policy ---
    min_confidence: float = 0.65  # P(EV > 0) required (posterior)
    min_ev_r: float = 0.05        # expected value in R after costs
    require_event: bool = False   # only trade on bars with a structural event
    allowed_regimes: tuple[str, ...] | None = None
    exclusion_rules: tuple[ExclusionRule, ...] = ()
    # --- model ---
    l2: float = 1.0
    train_window: int = 4000
    min_train: int = 600
    retrain_every: int = 250
    corr_drop: float = 0.9
    posterior_draws: int = 300
    hmm_states: int = 2

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["exclusion_rules"] = [
            {"side": r.side, "reason": r.reason, "conditions": [asdict(c) for c in r.conditions]}
            for r in self.exclusion_rules
        ]
        data["allowed_regimes"] = list(self.allowed_regimes) if self.allowed_regimes is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StrategyParams":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        rules = tuple(
            ExclusionRule(
                conditions=tuple(Condition(**c) for c in r["conditions"]),
                side=r.get("side", "any"),
                reason=r.get("reason", ""),
            )
            for r in clean.pop("exclusion_rules", []) or []
        )
        regimes = clean.pop("allowed_regimes", None)
        return cls(
            **clean,
            exclusion_rules=rules,
            allowed_regimes=tuple(regimes) if regimes is not None else None,
        )

    def version_id(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class CostModel:
    """XAU/USD transaction costs in USD price units (per ounce) unless stated.

    Defaults are deliberately conservative ECN-like values; set them to the
    broker's real figures. When bar data carries a measured spread
    (``quote_agg['spread_mean']``, e.g. Dukascopy), the measured spread is used
    instead of ``spread_usd`` and ``spread_usd`` becomes a floor.
    """

    spread_usd: float = 0.25            # full bid/ask spread, paid once per round trip
    commission_per_lot_rt: float = 7.0  # USD per 1.00 lot round trip
    slippage_usd: float = 0.05          # fixed component per fill
    slippage_vol_frac: float = 0.05     # extra slippage per fill as a fraction of ATR
    swap_long_per_lot: float = -45.0    # USD per lot per rollover (broker-specific, usually negative)
    swap_short_per_lot: float = -10.0
    news_spread_mult: float = 3.0       # spread multiplier inside news/shock bars
    stress_multiplier: float = 1.0

    def scaled(self, k: float) -> "CostModel":
        return CostModel(**{**asdict(self), "stress_multiplier": self.stress_multiplier * k})


@dataclass(frozen=True)
class RiskConfig:
    initial_equity: float = 100_000.0
    risk_per_trade: float = 0.005     # fraction of equity lost at stop
    kelly_fraction: float = 0.25      # fraction of (lower-bound) Kelly
    max_risk_per_trade: float = 0.01  # hard cap regardless of Kelly
    max_daily_loss: float = 0.02
    max_drawdown: float = 0.10        # kill switch: no new entries beyond this
    max_open_positions: int = 3
    max_trades_per_day: int = 12
    max_leverage: float = 3.0
    max_open_risk: float = 0.015          # total risk at stops across open XAUUSD positions (rho = 1)
    flat_before_weekend: bool = True      # close positions before the Friday 17:00 New York close
    max_spread_usd: float = 1.5           # no new entries when the measured spread is wider
    cooldown_bars_after_loss: int = 3     # no re-entry same symbol after a loss
    consecutive_loss_limit: int = 4
    consecutive_loss_pause_bars: int = 48
    max_price_deviation: float = 0.05     # fat-finger: order price vs last price
    stale_data_bars: int = 2              # heartbeat: tolerated missing bars


@dataclass
class RunConfig:
    params: StrategyParams = field(default_factory=StrategyParams)
    costs: CostModel = field(default_factory=CostModel)
    risk: RiskConfig = field(default_factory=RiskConfig)
