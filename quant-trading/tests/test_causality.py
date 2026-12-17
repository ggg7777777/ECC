"""Look-ahead guard: features at bar t must not change when future bars are removed."""
import numpy as np
import pytest

from qts.analysis.liquidity import LiquidityEngine
from qts.analysis.order_flow import OrderFlowEngine
from qts.analysis.price_action import PriceActionEngine
from qts.analysis.session import SessionEngine
from qts.core.config import StrategyParams
from qts.regime.detector import RegimeDetector

P = StrategyParams(profile_window=80, liq_lookback=150)
ENGINES = [
    lambda: LiquidityEngine(P),
    lambda: PriceActionEngine(P),
    lambda: OrderFlowEngine(P),
    lambda: RegimeDetector(P, hmm_fit_n=400),
    lambda: SessionEngine(),
]


@pytest.mark.parametrize("factory", ENGINES)
def test_prefix_invariance(factory, synth):
    md = synth.slice(0, 900)
    full = factory().compute(md)
    for cut in (450, 700):
        part = factory().compute(md.slice(0, cut))
        for name in full.names():
            np.testing.assert_allclose(part[name], full[name][:cut], rtol=1e-9, atol=1e-9,
                                       err_msg=f"{full.engine}.{name} leaks future data at cut={cut}")
