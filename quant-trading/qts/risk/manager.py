"""Risk Management Engine (independent of the decision engine).

Entry gates (any failure blocks a NEW position; open positions keep their stops):
  kill switch          drawdown from equity peak >= max_drawdown (latched until manual reset)
  daily loss           loss since the trading-day start (17:00 New York) >= max_daily_loss
  open positions       >= max_open_positions
  open risk            sum of risk-at-stop of open XAUUSD positions (rho = 1) capped by max_open_risk
  hedging              no opposite-side position while one is open
  overtrading          trades today >= max_trades_per_day
  revenge trading      a loss closed fewer than cooldown_bars_after_loss bars ago
  losing streak        consecutive_loss_limit losses -> pause consecutive_loss_pause_bars
  data / connection    bad bar, stale feed, or disconnected
  market hours         market closed at the fill bar, or spread wider than max_spread_usd

Position sizing (USD risk at the stop):
  f_kelly = kelly_fraction · max(0, E[R]) / E[R²]        (second-order log-utility optimum,
                                                          R in units of the stop distance)
  f       = min(risk_per_trade, max_risk_per_trade, f_kelly) / (1 + consecutive_losses)
  lots    = floor_step(f · equity / (stop_usd_per_oz · 100 oz))
  capped by max_leverage · equity notional and the instrument max lot.
Kelly can only REDUCE size below the fixed fraction, never increase it, and
size shrinks after losses (anti-martingale), so volume cannot escalate.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from qts.core.config import RiskConfig
from qts.core.instrument import NY, XAUUSD, XauUsdSpec

log = logging.getLogger("qts.risk")


def trading_day(ts_ms: int) -> str:
    """Trading day label: the session that starts at 17:00 New York belongs to the next date."""
    ny = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).astimezone(NY)
    if ny.hour >= 17:
        ny = ny + timedelta(days=1)
    return ny.strftime("%Y-%m-%d")


@dataclass
class OpenRisk:
    position_id: int
    side: int
    risk_usd: float


@dataclass
class RiskCheck:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class Order:
    side: int
    lots: float
    ref_price: float
    stop_distance: float
    target_distance: float
    client_id: str


class RiskManager:
    def __init__(self, cfg: RiskConfig | None = None, spec: XauUsdSpec = XAUUSD) -> None:
        self.cfg = cfg or RiskConfig()
        self.spec = spec
        self.equity = self.cfg.initial_equity
        self.peak = self.equity
        self.day = ""
        self.day_start_equity = self.equity
        self.trades_today = 0
        self.consecutive_losses = 0
        self.last_loss_bar = -10**9
        self.pause_until_bar = -1
        self.killed = False
        self.connected = True
        self.open: dict[int, OpenRisk] = {}
        self.events: list[str] = []
        self._client_ids: set[str] = set()

    # ------------------------------------------------------------- state updates
    def on_bar(self, t: int, ts_ms: int, equity_mtm: float) -> None:
        d = trading_day(ts_ms)
        if d != self.day:
            self.day = d
            self.day_start_equity = equity_mtm
            self.trades_today = 0
        self.peak = max(self.peak, equity_mtm)
        dd = 1 - equity_mtm / self.peak if self.peak > 0 else 0.0
        if dd >= self.cfg.max_drawdown and not self.killed:
            self.killed = True
            self.events.append(f"bar {t}: KILL SWITCH drawdown {dd:.2%} >= {self.cfg.max_drawdown:.2%}")
            log.error("[Risk] kill switch: drawdown %.2f%%", dd * 100)

    def on_position_opened(self, position_id: int, side: int, risk_usd: float) -> None:
        self.open[position_id] = OpenRisk(position_id, side, risk_usd)
        self.trades_today += 1

    def on_position_closed(self, position_id: int, pnl_usd: float, t: int) -> None:
        self.open.pop(position_id, None)
        self.equity += pnl_usd
        if pnl_usd < 0:
            self.consecutive_losses += 1
            self.last_loss_bar = t
            if self.consecutive_losses >= self.cfg.consecutive_loss_limit:
                self.pause_until_bar = t + self.cfg.consecutive_loss_pause_bars
                self.events.append(f"bar {t}: {self.consecutive_losses} consecutive losses -> pause until bar {self.pause_until_bar}")
        else:
            self.consecutive_losses = 0

    def set_connection(self, ok: bool) -> None:
        if ok != self.connected:
            self.events.append("connection restored" if ok else "connection LOST: entries halted")
        self.connected = ok

    def reset_kill_switch(self, reason: str) -> None:
        """Manual, logged reset (never automatic)."""
        self.killed = False
        self.peak = self.equity
        self.events.append(f"kill switch reset: {reason}")

    # ------------------------------------------------------------- gates
    def check_entry(self, t: int, side: int, equity_mtm: float, *, data_ok: bool = True, stale: bool = False,
                    market_open: bool = True, spread_usd: float | None = None) -> RiskCheck:
        c = self.cfg
        r: list[str] = []
        if self.killed:
            r.append("kill switch active (max drawdown)")
        if self.day_start_equity > 0 and 1 - equity_mtm / self.day_start_equity >= c.max_daily_loss:
            r.append("max daily loss reached")
        if len(self.open) >= c.max_open_positions:
            r.append("max open positions")
        if any(o.side != side for o in self.open.values()):
            r.append("opposite position open (no hedging)")
        if self.trades_today >= c.max_trades_per_day:
            r.append("max trades per day (overtrading)")
        if t - self.last_loss_bar < c.cooldown_bars_after_loss:
            r.append("cooldown after loss (no revenge re-entry)")
        if t < self.pause_until_bar:
            r.append("paused after consecutive losses")
        if not data_ok:
            r.append("invalid market data")
        if stale:
            r.append("stale market data")
        if not self.connected:
            r.append("connection lost")
        if not market_open:
            r.append("market closed")
        if spread_usd is not None and spread_usd > c.max_spread_usd:
            r.append(f"spread {spread_usd:.2f} > {c.max_spread_usd}")
        return RiskCheck(not r, r)

    def size_position(self, equity: float, stop_usd_per_oz: float, price: float,
                      ev_r: float, ev_second_moment_r: float) -> tuple[float, float]:
        """Returns (lots, risk fraction used). Zero lots means 'do not trade'."""
        c = self.cfg
        if stop_usd_per_oz <= 0 or equity <= 0:
            return 0.0, 0.0
        kelly = c.kelly_fraction * max(0.0, ev_r) / ev_second_moment_r if ev_second_moment_r > 0 else 0.0
        frac = min(c.risk_per_trade, c.max_risk_per_trade, kelly) / (1 + self.consecutive_losses)
        open_risk = sum(o.risk_usd for o in self.open.values()) / equity
        frac = min(frac, max(0.0, c.max_open_risk - open_risk))
        lots = frac * equity / (stop_usd_per_oz * self.spec.contract_size)
        max_lots_leverage = c.max_leverage * equity / (price * self.spec.contract_size)
        lots = self.spec.round_lots(min(lots, max_lots_leverage))
        if lots < self.spec.min_lot:
            return 0.0, 0.0
        used = lots * stop_usd_per_oz * self.spec.contract_size / equity
        return lots, used

    def validate_order(self, order: Order, last_price: float) -> RiskCheck:
        """Execution-error guard: size, price sanity, duplicate submission."""
        r: list[str] = []
        if not (self.spec.min_lot <= order.lots <= self.spec.max_lot):
            r.append(f"lots {order.lots} outside [{self.spec.min_lot}, {self.spec.max_lot}]")
        if order.side not in (1, -1):
            r.append("invalid side")
        if last_price <= 0 or abs(order.ref_price / last_price - 1) > self.cfg.max_price_deviation:
            r.append("price deviates from last price (fat finger / bad tick)")
        if order.stop_distance <= 0:
            r.append("missing stop")
        if order.client_id in self._client_ids:
            r.append("duplicate client order id")
        if not r:
            self._client_ids.add(order.client_id)
        return RiskCheck(not r, r)
