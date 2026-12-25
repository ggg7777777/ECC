"""The self-contained expert must compute what the Python engine computes."""
import subprocess

import numpy as np
import pytest
from test_mt5 import _compile, _export, needs_gxx

from qts.core.config import CostModel, StrategyParams
from qts.data.synthetic import generate
from qts.decision.engine import DecisionEngine
from qts.mt5 import bridge

FITS = (900, 2300)      # before and after the HMM is trained (bar 1500)
pytestmark = needs_gxx

PARITY = """
long PositionGetInteger(int) { return InpMagic; }
int main(int, char **v) {
  load(v[1]); g_tz = 0; MakeDraws();
  for (auto &b : bars) AddBar(b.time, b.open, b.high, b.low, b.close, b.tick_volume, b.spread * _Point);
  FILE *f = fopen(v[2], "wb");
  for (int i = 0; i < g_n * NF; i++) fwrite(&g_x[i], 8, 1, f);
  fclose(f);
  for (int e : {900, 2300}) {
    if (!FitModels(e)) return 2;
    for (int t = e; t < e + 60; t++) for (int k = 0; k < 2; k++) {
      SideEval r; Evaluate(t, k, r);
      printf("%d %d %.9f %.9f %.9f %.9f %.9f\\n", t, k, r.p_tp, r.p_sl, r.ev, r.conf, r.m2);
    }
  }
}
"""

TESTER = """
long PositionGetInteger(int) { return InpMagic; }
void tick(datetime t, double b) {
  clock_ = t; bid_ = b;
  for (size_t i = book.size(); i-- > 0;) {
    Pos p = book[i]; double px = p.side > 0 ? bid_ : ask();
    if ((px - p.sl) * p.side <= 0) done(i, px, "sl"); else if ((px - p.tp) * p.side >= 0) done(i, p.tp, "tp");
  }
  OnTick();
}
int main(int, char **v) {
  load(v[1]); balance = atof(v[2]); now_bar = atoi(v[3]); InpMinConfidence = 0.5; InpMinEv = 0; InpMinTrain = 400;
  clock_ = bars[now_bar].time; if (OnInit() != INIT_SUCCEEDED) return 1;
  for (; now_bar < bars.size(); now_bar++) {
    auto &b = bars[now_bar]; spread_ = b.spread * _Point; tick(b.time, b.open);
    bool up = b.close >= b.open; int k = 0;
    for (double to : {up ? b.low : b.high, up ? b.high : b.low, b.close}) tick(b.time + 1190 * ++k, to);
  }
  OnDeinit(0);
}
"""


@pytest.fixture(scope="module")
def bars(tmp_path_factory):
    d = tmp_path_factory.mktemp("native")
    _export(generate(2500, seed=2), d / "bars.csv")
    return d, bridge.load_mt5_bars(d / "bars.csv").md


def test_features_and_decisions_match_python(bars):
    d, md = bars
    exe = _compile("QTS_XAUUSD.mq5", PARITY, d / "parity")
    out = subprocess.run([str(exe), str(d / "bars.csv"), str(d / "x.bin")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    eng = DecisionEngine(StrategyParams(posterior_draws=3000), CostModel())
    fs = eng.analyze(md)
    X = np.fromfile(d / "x.bin").reshape(len(md), -1)
    assert X.shape == fs.raw.shape
    scale = 1 + np.abs(fs.raw)
    worst = np.max(np.abs(X - fs.raw) / scale, axis=0)
    bad = {n: float(w) for n, w in zip(fs.names, worst) if w > 1e-5}
    assert not bad

    labels = eng.label(md, fs)
    got = np.array([[float(v) for v in line.split()] for line in out.stdout.splitlines()])
    want = []
    for end in FITS:
        assert eng.fit(fs, labels, end)
        for t in range(end, end + 60):
            for k, side in enumerate((1, -1)):
                sm = eng.models[side]
                x = eng.transform.transform(fs.raw[t:t + 1])
                p = sm.model.predict_proba(x)[0]
                r = sm.class_r - eng.cost_r(md, fs, t, side)[0]
                draws = sm.model.sample_proba(x, 3000, eng.rng)[:, 0, :]
                want.append([t, k, p[0], p[1], p @ r, np.mean(draws @ r > 0), p @ r ** 2])
    want = np.array(want)
    assert np.array_equal(got[:, :2], want[:, :2])
    assert np.abs(got[:, [2, 3, 4, 6]] - want[:, [2, 3, 4, 6]]).max() < 2e-3     # L-BFGS vs Newton optimum
    assert np.abs(got[:, 5] - want[:, 5]).max() < 0.06                           # Monte Carlo noise


@pytest.mark.parametrize("deposit,start", [(10000, 1200), (1000, 1200), (10000, 50)])
def test_expert_trades_without_any_file(bars, deposit, start):
    d, _ = bars
    exe = _compile("QTS_XAUUSD.mq5", TESTER, d / f"tester{deposit}_{start}")
    r = subprocess.run([str(exe), str(d / "bars.csv"), str(deposit), str(start)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(r.stdout.splitlines()) > 5, r.stderr
    assert "trainings" in r.stderr
