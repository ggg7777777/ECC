import json

import pytest

from qts.cli import main
from qts.data.csv_source import save_csv
from qts.data.synthetic import generate
from qts.storage.db import TradeStore


def test_live_is_refused(capsys):
    with pytest.raises(SystemExit) as e:
        main(["live"])
    assert e.value.code == 2
    assert "NOT enabled" in capsys.readouterr().out


def test_backtest_validate_dashboard_roundtrip(tmp_path, capsys):
    db = str(tmp_path / "q.sqlite")
    params = tmp_path / "p.json"
    params.write_text(json.dumps({"min_train": 400, "retrain_every": 300, "posterior_draws": 60}))
    main(["backtest", "--synthetic", "1300", "--seed", "2", "--db", db, "--params", str(params),
          "--out", str(tmp_path / "run")])
    out = capsys.readouterr().out
    assert "synthetic=True" in out and "NOT market results" in out
    assert (tmp_path / "run" / "dashboard.html").read_text().count("SYNTHETIC DATA") >= 1
    main(["dashboard", "--db", db, "--out", str(tmp_path / "d.html")])
    assert "SELF-LEARNING REPORT" in (tmp_path / "d.html").read_text()
    assert TradeStore(db).reports("backtest")


def test_csv_keeps_synthetic_provenance(tmp_path, capsys):
    md = generate(300, seed=1)
    path = tmp_path / "bars.csv"
    save_csv(md, path)
    from qts.cli import _load, build_parser
    args = build_parser().parse_args(["backtest", "--data", str(path)])
    back = _load(args)
    assert back.is_synthetic  # the sidecar keeps provenance: synthetic never comes back as "real"
    assert back.quote_agg  # spread columns kept
