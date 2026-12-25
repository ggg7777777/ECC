import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from qts.backtest.engine import Backtester, prepare
from qts.cli import main
from qts.core.config import CostModel, RiskConfig, StrategyParams
from qts.core.instrument import NY, is_market_open
from qts.data.synthetic import generate
from qts.mt5 import bridge

ROOT = Path(__file__).resolve().parent.parent
P = StrategyParams(min_train=400, retrain_every=300, posterior_draws=60, min_confidence=0.5, min_ev_r=0.0)


def _server(ts_ms: int, tz: str = "ny+7") -> int:
    """Broker server clock for a UTC time (inverse of bridge.server_to_utc)."""
    utc = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
    if tz == "ny+7":
        naive = utc.astimezone(NY).replace(tzinfo=None) + timedelta(hours=7)
    else:
        naive = utc.replace(tzinfo=None) + timedelta(hours=float(tz[3:]))
    return int((naive - datetime(1970, 1, 1)).total_seconds())


def _export(md, path, tz="ny+7", spread=0.2):
    with path.open("w", newline="") as fh:
        fh.write(",".join(bridge.BAR_COLUMNS) + "\r\n")
        for i in range(len(md)):
            o, h, lo, c = (x[i] - spread / 2 for x in (md.open, md.high, md.low, md.close))
            fh.write(f"{_server(int(md.ts[i]), tz)},{o:.2f},{h:.2f},{lo:.2f},{c:.2f},{int(md.volume[i]) + 1},{spread:.2f}\r\n")


@pytest.mark.parametrize("tz", ["ny+7", "utc+0", "utc+3"])
def test_server_time_is_detected_and_converted(tmp_path, tz):
    md = generate(6000, seed=3)     # long enough to cross a daylight-saving change
    _export(md, tmp_path / "b.csv", tz)
    bars = bridge.load_mt5_bars(tmp_path / "b.csv")
    assert bars.server_tz == tz
    assert np.array_equal(bars.md.ts, md.ts)
    assert np.allclose(bars.md.close, md.close, atol=0.006)     # bid -> mid


def test_missing_and_wrong_files_are_explained(tmp_path):
    with pytest.raises(SystemExit, match="QTS_ExportBars"):
        main(["mt5-signals", "--bars", str(tmp_path / "none.csv"), "--db", str(tmp_path / "q.sqlite")])
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit, match="missing columns"):
        main(["mt5-signals", "--bars", str(tmp_path / "bad.csv"), "--db", str(tmp_path / "q.sqlite")])


def test_install_copies_into_every_terminal(tmp_path, capsys):
    (tmp_path / "ABC" / "MQL5").mkdir(parents=True)
    main(["mt5-install", "--terminal-root", str(tmp_path)])
    assert (tmp_path / "ABC/MQL5/Experts/QTS_Replay.mq5").exists()
    assert (tmp_path / "ABC/MQL5/Experts/QTS_XAUUSD.mq5").exists()
    assert (tmp_path / "ABC/MQL5/Scripts/QTS_ExportBars.mq5").exists()
    for given in ("P", "P/MQL5"):        # a data folder pasted by the user, for example a portable MT5
        (tmp_path / "P" / "MQL5").mkdir(parents=True, exist_ok=True)
        main(["mt5-install", "--terminal-root", str(tmp_path / given)])
        (tmp_path / "P/MQL5/Experts/QTS_Replay.mq5").unlink()
    with pytest.raises(SystemExit, match="no MetaTrader 5"):
        main(["mt5-install", "--terminal-root", str(tmp_path / "empty")])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("mt5")
    _export(generate(2500, seed=2), d / "bars.csv")
    bars = bridge.load_mt5_bars(d / "bars.csv")
    res = Backtester(P, CostModel(), RiskConfig(), run_id="t").run(prepare(bars.md, P))
    sig = bridge.build_signals(bars, res, P.horizon)
    bridge.write_signals(sig, d / "signals.csv")
    return d, bars, res, sig


def test_signals_match_the_backtest(run):
    _, bars, res, sig = run
    assert len(sig) == len(res.trades) > 5
    pos = {int(t): i for i, t in enumerate(bars.server_ts)}
    for s, tr in zip(sig, sorted(res.trades, key=lambda x: x.entry_bar)):
        assert pos[s["entry_time"]] == tr.entry_bar and s["side"] == tr.side
        assert 0 < s["risk_frac"] <= RiskConfig().risk_per_trade + 1e-6
        assert s["exit_by"] > s["entry_time"]
        # orders are only accepted while the market is open
        assert is_market_open(bridge.server_to_utc(s["exit_by"], "ny+7") * 1000)


def _compile(mq5: str, driver: str, out: Path) -> Path:
    """Translate the few MQL5-only constructs, then build with g++ against the shim."""
    src = (ROOT / "mt5" / mq5).read_text()
    src = re.sub(r"^#(property|include).*$", "", src, flags=re.M)
    src = re.sub(r"^input group.*$", "", src, flags=re.M)
    src = re.sub(r"\b(\w+)(\s+)(\w+)\[\];", r"Arr<\1>\2\3;", src)
    src = re.sub(r"(?:const )?(\w+) &(\w+)\[\]", r"Ref<\1> \2", src)
    src = re.sub(r"D'[^']*'", "0", src)
    cpp = out.with_suffix(".cpp")
    cpp.write_text(f'#include "{ROOT / "tests" / "mt5_shim.h"}"\n{src}\n{driver}')
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-fsanitize=bounds,undefined",
                        "-fno-sanitize-recover=all", "-o", str(out), str(cpp)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


needs_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")


@needs_gxx
def test_export_script_writes_what_python_reads(run):
    d, bars, _, _ = run
    exe = _compile("QTS_ExportBars.mq5", "long PositionGetInteger(int) { return 0; }\n"
                   "int main(int, char **v) { load(v[1]); InpFile = v[2]; OnStart(); }", d / "export")
    subprocess.run([str(exe), str(d / "bars.csv"), str(d / "again.csv")], check=True, capture_output=True)
    again = bridge.load_mt5_bars(d / "again.csv")
    assert len(again.md) == len(bars.md) - 1        # the forming bar is dropped
    assert np.allclose(again.md.close, bars.md.close[:-1])
    assert np.allclose(again.md.quote_agg["spread_mean"], bars.md.quote_agg["spread_mean"][:-1])


DRIVER = """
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
  load(v[1]); InpFile = v[2]; InpMaxDrawdown = 0; InpMaxDailyLoss = 0;
  clock_ = bars[0].time; if (OnInit() != INIT_SUCCEEDED) return 1;
  for (auto &b : bars) {
    spread_ = b.spread * _Point; tick(b.time, b.open);
    bool up = b.close >= b.open;            // same convention as the MT5 OHLC tick model
    double a = up ? b.low : b.high, z = up ? b.high : b.low, prev = b.open; int k = 0;
    for (double to : {a, z, b.close}) { for (int i = 1; i <= 20; i++) { k++; tick(b.time + 59 * k, prev + (to - prev) * i / 20); } prev = to; }
    tick(b.time + 3599, b.close);
  }
  OnDeinit(0);
}
"""


@needs_gxx
def test_expert_reproduces_the_backtest_trades(run):
    d, _, res, sig = run
    exe = _compile("QTS_Replay.mq5", DRIVER, d / "replay")
    r = subprocess.run([str(exe), str(d / "bars.csv"), str(d / "signals.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = {int(x[1]): (x[2], float(x[4])) for x in map(str.split, r.stdout.splitlines())}
    trades = [t for t in sorted(res.trades, key=lambda x: x.entry_bar)]
    assert len(got) >= len(sig) - 1, r.stderr       # the last one may still be open at the end
    kind = {"tp": "tp", "sl": "sl", "sl_gap": "sl", "timeout": "time", "weekend": "time"}
    same = [kind.get(trades[k].exit_reason) == why for k, (why, _) in got.items()]
    assert np.mean(same) >= 0.85, r.stderr
    # R multiples differ by slippage, commission, swap and the path inside the bar, not in kind
    diff = [abs(trades[k].r_multiple - x) for k, (_, x) in got.items() if kind.get(trades[k].exit_reason) == got[k][0]]
    assert np.median(diff) < 0.3


def test_drawdown_stop_can_be_lifted_for_a_full_history_test(tmp_path, capsys):
    _export(generate(3600, seed=5), tmp_path / "b.csv")
    counts = []
    for extra in ([], ["--no-drawdown-stop"]):
        main(["mt5-signals", "--bars", str(tmp_path / "b.csv"), "--db", str(tmp_path / "q.sqlite"), *extra])
        counts.append(len((tmp_path / "qts_signals.csv").read_text().splitlines()))
    assert "KILL SWITCH" in capsys.readouterr().out
    assert counts[1] > counts[0]


def test_install_asks_for_the_folder_when_mt5_is_not_found(tmp_path, monkeypatch):
    (tmp_path / "My MT5" / "MQL5").mkdir(parents=True)
    monkeypatch.setenv("APPDATA", str(tmp_path / "none"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _: f'"{tmp_path / "My MT5"}"')
    main(["mt5-install"])
    assert (tmp_path / "My MT5/MQL5/Scripts/QTS_ExportBars.mq5").exists()
