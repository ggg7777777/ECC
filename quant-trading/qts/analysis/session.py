"""XAU/USD session and calendar features (bar open time based, causal).

session          code from qts.core.instrument.SESSION_CODES
hour_utc         0..23 (for time-of-day pattern discovery)
min_to_fix       minutes to next LBMA auction (10:30 / 15:00 London), capped at 600
near_rollover    1 within the hour before the 17:00 New York rollover (wide spreads)
gap_before_atr   |open_t - close_{t-1}| / ATR (weekend / session gaps)
"""
from __future__ import annotations

import numpy as np

from qts.core.indicators import atr
from qts.core.instrument import NY, SESSION_CODES, _to_utc, minutes_to_london_fix, session_of
from qts.core.types import FeatureBlock, MarketData


class SessionEngine:
    name = "session"

    def compute(self, md: MarketData) -> FeatureBlock:
        n = len(md)
        session = np.empty(n)
        hour = np.empty(n)
        fix = np.empty(n)
        roll = np.zeros(n)
        for i, ts in enumerate(md.ts):
            ts = int(ts)
            session[i] = SESSION_CODES[session_of(ts)]
            u = _to_utc(ts)
            hour[i] = u.hour
            fix[i] = min(minutes_to_london_fix(ts), 600.0)
            ny = u.astimezone(NY)
            roll[i] = float(ny.hour == 16)
        a = atr(md.high, md.low, md.close)
        gap = np.zeros(n)
        gap[1:] = np.abs(md.open[1:] - md.close[:-1]) / np.where(a[:-1] > 0, a[:-1], 1e-12)
        return FeatureBlock(self.name, {"session": session, "hour_utc": hour, "min_to_fix": fix,
                                        "near_rollover": roll, "gap_before_atr": gap},
                            categorical=("session",))
