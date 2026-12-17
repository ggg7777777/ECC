"""XAU/USD instrument specification and trading calendar.

The system trades exactly one instrument: spot gold vs US dollar (XAUUSD),
as offered by OTC brokers/CFD venues. Contract conventions below are the
common retail/ECN ones; broker-specific values (spread, commission, swap)
are configuration, not constants.

Trading week: Sunday 18:00 New York to Friday 17:00 New York, with a daily
maintenance break 17:00-18:00 New York (rollover). Times are computed with
``zoneinfo`` so daylight-saving shifts are handled.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

NY = ZoneInfo("America/New_York")
LONDON = ZoneInfo("Europe/London")

SESSION_CODES = {"asia": 0, "london": 1, "overlap": 2, "new_york": 3, "late": 4, "closed": 5}


@dataclass(frozen=True)
class XauUsdSpec:
    symbol: str = "XAUUSD"
    tick_size: float = 0.01          # USD per ounce
    contract_size: float = 100.0     # ounces per 1.00 lot
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 50.0
    price_min_sane: float = 200.0    # sanity bounds for data validation (USD/oz)
    price_max_sane: float = 20000.0

    def round_lots(self, lots: float) -> float:
        steps = np.floor(lots / self.lot_step + 1e-9)
        return float(max(0.0, min(self.max_lot, steps * self.lot_step)))

    def pnl_usd(self, entry: float, exit_: float, lots: float, side: int) -> float:
        return (exit_ - entry) * side * lots * self.contract_size


XAUUSD = XauUsdSpec()


def _to_utc(ts_ms: int) -> datetime:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)


def is_market_open(ts_ms: int) -> bool:
    ny = _to_utc(ts_ms).astimezone(NY)
    wd, hm = ny.weekday(), ny.hour + ny.minute / 60
    if wd == 5:                      # Saturday
        return False
    if wd == 6:                      # Sunday opens 18:00 NY
        return hm >= 18
    if wd == 4 and hm >= 17:         # Friday close 17:00 NY
        return False
    return not (17 <= hm < 18)       # daily rollover break


def session_of(ts_ms: int) -> str:
    if not is_market_open(ts_ms):
        return "closed"
    utc = _to_utc(ts_ms)
    lon = utc.astimezone(LONDON)
    ny = utc.astimezone(NY)
    in_london = 8 <= lon.hour + lon.minute / 60 < 16.5
    in_ny = 8 <= ny.hour + ny.minute / 60 < 17
    if in_london and in_ny:
        return "overlap"
    if in_london:
        return "london"
    if in_ny:
        return "new_york"
    if 18 <= ny.hour or ny.hour < 3:
        return "asia"
    return "late"


def rollover_crossings(entry_ms: int, exit_ms: int) -> int:
    """Number of 17:00 New York rollovers held through; Wednesday counts triple (weekend swap)."""
    if exit_ms <= entry_ms:
        return 0
    start = _to_utc(entry_ms).astimezone(NY)
    end = _to_utc(exit_ms).astimezone(NY)
    count = 0
    for ordinal in range(start.date().toordinal(), end.date().toordinal() + 1):
        d = datetime.fromordinal(ordinal)
        roll = datetime(d.year, d.month, d.day, 17, tzinfo=NY)
        if start < roll <= end and roll.weekday() < 5:
            count += 3 if roll.weekday() == 2 else 1
    return count


def minutes_to_london_fix(ts_ms: int) -> float:
    """Minutes until the next LBMA gold price auction (10:30 and 15:00 London)."""
    lon = _to_utc(ts_ms).astimezone(LONDON)
    now = lon.hour * 60 + lon.minute
    for fix in (10 * 60 + 30, 15 * 60):
        if now <= fix:
            return float(fix - now)
    return float(24 * 60 - now + 10 * 60 + 30)
