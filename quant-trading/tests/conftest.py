import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qts.data.synthetic import generate  # noqa: E402


@pytest.fixture(scope="session")
def synth():
    """Synthetic XAUUSD-like bars (tests only; tagged source=synthetic)."""
    return generate(n=2500, seed=11)


@pytest.fixture(scope="session")
def synth_sweep():
    return generate(n=4000, seed=5, inject_sweep_reversal=True, sweep_rate=0.03)
