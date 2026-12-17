"""Performance Dashboard: one self-contained static HTML file (no server, no CDN).

Sections: banner (data provenance), KPI tiles, equity curve (hover crosshair),
long/short table, exit reasons, current market state (regime, liquidity,
order flow, active signal), strategy versions, SELF-LEARNING REPORT.

A banner is shown whenever the numbers come from synthetic data or a
simulation, so they cannot be mistaken for real trading results.
"""
from __future__ import annotations

import html
import json
import math
from datetime import datetime, timezone
from typing import Any

from qts.decision.engine import Decision

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f5f5f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e4e4e2;--series-1:#257de0;--good:#0a7d20;--bad:#c62828;--warn-bg:#fdecea;--warn-fg:#8a1c1c;
font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--surface-1);color:var(--text-primary);
margin:0 auto;padding:24px;max-width:1200px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#232322;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333331;
--series-1:#338ced;--good:#3ccf55;--bad:#ff6b6b;--warn-bg:#3a1d1d;--warn-fg:#ffb4b4}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#232322;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333331;--series-1:#338ced;--good:#3ccf55;--bad:#ff6b6b;--warn-bg:#3a1d1d;--warn-fg:#ffb4b4}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}h3{font-size:14px;margin:16px 0 6px}
.muted{color:var(--text-secondary)}
.banner{background:var(--warn-bg);color:var(--warn-fg);padding:10px 14px;border-radius:8px;margin:12px 0;font-weight:600}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.tile{background:var(--surface-2);border-radius:8px;padding:10px 12px}
.tile .k{font-size:12px;color:var(--text-secondary)}.tile .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-size:12px;color:var(--text-secondary);font-weight:600}
.pos{color:var(--good)}.neg{color:var(--bad)}
.chart{position:relative}.chart svg{width:100%;height:auto;display:block}
.tip{position:absolute;pointer-events:none;background:var(--surface-2);border:1px solid var(--grid);border-radius:6px;
padding:4px 8px;font-size:12px;display:none;white-space:nowrap}
ul{margin:6px 0;padding-left:20px}li{margin:2px 0}
code{font-size:12px}
"""

JS = """
(function(){const d=JSON.parse(document.getElementById('eq-data').textContent);if(!d.y.length)return;
const svg=document.getElementById('eq');const tip=document.getElementById('eq-tip');const W=1000,H=300,L=70,R=10,T=10,B=30;
const n=d.y.length;let lo=Math.min(...d.y),hi=Math.max(...d.y);if(hi===lo){hi+=1;lo-=1}
const x=i=>L+(W-L-R)*i/Math.max(1,n-1),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
let s='';for(let k=0;k<=4;k++){const v=lo+(hi-lo)*k/4;s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>`+
`<text x="${L-6}" y="${y(v)+4}" text-anchor="end" font-size="11" fill="var(--text-secondary)">${Math.round(v).toLocaleString()}</text>`}
for(const [k,a] of [[0,'start'],[Math.floor(n/2),'middle'],[n-1,'end']]){s+=`<text x="${x(k)}" y="${H-8}" text-anchor="${a}" font-size="11" fill="var(--text-secondary)">${d.t[k]}</text>`}
let p='';for(let i=0;i<n;i++)p+=(i?'L':'M')+x(i).toFixed(1)+','+y(d.y[i]).toFixed(1);
s+=`<path d="${p}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round"/>`+
`<line id="eq-x" y1="${T}" y2="${H-B}" stroke="var(--text-secondary)" stroke-dasharray="3 3" visibility="hidden"/>`+
`<circle id="eq-dot" r="4" fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2" visibility="hidden"/>`+
`<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="transparent" id="eq-hit"/>`;svg.innerHTML=s;
const hit=document.getElementById('eq-hit'),cx=document.getElementById('eq-x'),dot=document.getElementById('eq-dot');
hit.addEventListener('mousemove',e=>{const r=svg.getBoundingClientRect();const px=(e.clientX-r.left)*W/r.width;
const i=Math.max(0,Math.min(n-1,Math.round((px-L)/(W-L-R)*(n-1))));cx.setAttribute('x1',x(i));cx.setAttribute('x2',x(i));
cx.setAttribute('visibility','visible');dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(d.y[i]));dot.setAttribute('visibility','visible');
tip.style.display='block';tip.textContent=d.t[i]+'  equity '+Math.round(d.y[i]).toLocaleString()+' USD';
tip.style.left=Math.min(r.width-200,(x(i)*r.width/W)+10)+'px';tip.style.top='10px'});
hit.addEventListener('mouseleave',()=>{tip.style.display='none';cx.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden')});})();
"""


def _f(v: Any, fmt: str = "{:,.2f}") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return fmt.format(v)


def _cls(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return "pos" if v > 0 else ("neg" if v < 0 else "")
    return ""


def _date(ts: int) -> str:
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _date_time(ts: Any) -> str:
    if not isinstance(ts, (int, float)):
        return "–"
    return datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def render_dashboard(metrics: dict, meta: dict, equity: list[float], ts: list[int],
                     decision: Decision | None = None, versions: list[dict] | None = None,
                     learning: dict | None = None, title: str = "XAU/USD Quant System",
                     status: dict | None = None) -> str:
    e = html.escape
    out: list[str] = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{e(title)}</title>"
                      f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
                      f"<body class='viz-root'><h1>{e(title)}</h1>"]
    out.append(f"<div class='muted'>Strategy version <code>{e(str(meta.get('strategy_version', '–')))}</code> · "
               f"mode {e(str(meta.get('mode', '–')))} · data {e(str(meta.get('data_source', '–')))} · "
               f"order-flow tier {e(str(meta.get('order_flow_tier', '–')))}</div>")
    if meta.get("synthetic"):
        out.append("<div class='banner'>SYNTHETIC DATA — pipeline check only. These numbers are not market results "
                   "and say nothing about real performance.</div>")
    elif meta.get("mode") == "paper":
        out.append("<div class='banner'>PAPER TRADING on real market data with simulated fills — no real money.</div>")
    elif meta.get("mode") != "live":
        out.append("<div class='banner'>SIMULATED (backtest) results with modelled costs — not live trading results.</div>")
    if meta.get("order_flow_limitations"):
        out.append(f"<div class='muted'>Order-flow limitation: {e(meta['order_flow_limitations'])}</div>")

    tiles = [
        ("Current balance", _f(metrics.get("final_equity"), "{:,.0f}")),
        ("Equity", _f(equity[-1] if equity else None, "{:,.0f}")),
        ("Total PnL", _f(metrics.get("total_pnl"), "{:+,.0f}")),
        ("Return", _f(metrics.get("return_pct"), "{:+.2%}")),
        ("Win rate", _f(metrics.get("win_rate"), "{:.1%}")),
        ("Profit factor", _f(metrics.get("profit_factor"))),
        ("Sharpe", _f(metrics.get("sharpe"))),
        ("Sortino", _f(metrics.get("sortino"))),
        ("Max drawdown", _f(metrics.get("max_drawdown"), "{:.2%}")),
        ("Average win", _f(metrics.get("avg_win"), "{:,.0f}")),
        ("Average loss", _f(metrics.get("avg_loss"), "{:,.0f}")),
        ("Expectancy", f"{_f(metrics.get('expectancy_usd'), '{:+,.0f}')} / {_f(metrics.get('expectancy_r'), '{:+.3f}')}R"),
        ("Total trades", _f(metrics.get("trades"), "{:,}")),
        ("Trading costs (USD)", _f(metrics.get("total_costs_usd"), "{:,.0f}")),
        ("Swap (USD)", _f(metrics.get("total_swap_usd"), "{:+,.0f}")),
    ]
    out.append("<h2>Performance</h2><div class='tiles'>" + "".join(
        f"<div class='tile'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div></div>" for k, v in tiles) + "</div>")

    step = max(1, len(equity) // 600)
    data = {"y": [round(float(v), 2) for v in equity[::step]], "t": [_date(int(t)) for t in ts[::step]]}
    out.append("<h2>Equity curve (USD)</h2><div class='chart'><svg id='eq' viewBox='0 0 1000 300' role='img' "
               "aria-label='Equity curve'></svg><div class='tip' id='eq-tip'></div></div>"
               f"<script type='application/json' id='eq-data'>{json.dumps(data)}</script>")

    out.append("<h2>Long / short performance</h2><table><tr><th>Side</th><th>Trades</th><th>Win rate</th>"
               "<th>Profit factor</th><th>Expectancy (R)</th><th>PnL (USD)</th></tr>")
    for side in ("long", "short"):
        s = metrics.get(side, {})
        out.append(f"<tr><td>{side}</td><td>{_f(s.get('trades'), '{:,}')}</td><td>{_f(s.get('win_rate'), '{:.1%}')}</td>"
                   f"<td>{_f(s.get('profit_factor'))}</td><td class='{_cls(s.get('expectancy_r'))}'>"
                   f"{_f(s.get('expectancy_r'), '{:+.3f}')}</td><td class='{_cls(s.get('total_pnl'))}'>"
                   f"{_f(s.get('total_pnl'), '{:+,.0f}')}</td></tr>")
    out.append("</table>")
    reasons = metrics.get("exit_reasons", {})
    if reasons:
        out.append("<h2>Exit reasons</h2><table><tr><th>Reason</th><th>Trades</th></tr>" + "".join(
            f"<tr><td>{e(k)}</td><td>{v}</td></tr>" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) + "</table>")

    if decision is not None:
        d = decision
        ctx = d.context
        rows = [
            ("Market regime", e(f"{d.regime} (volatility {d.vol_state}, P(turbulent) {_f(ctx.get('regime.p_turbulent'))})")),
            ("Liquidity", e(f"score {d.liquidity_score:.0f}/100 · BSL {_f(ctx.get('liquidity.bsl_dist_atr'))} ATR "
                            f"(P hit {_f(ctx.get('liquidity.bsl_p_hit'), '{:.0%}')}) · SSL {_f(ctx.get('liquidity.ssl_dist_atr'))} ATR "
                            f"(P hit {_f(ctx.get('liquidity.ssl_p_hit'), '{:.0%}')})")),
            ("Price action", e(f"score {d.price_action_score:.0f}/100 · bias {_f(ctx.get('price_action.bias'), '{:+.0f}')} · "
                               f"velocity {_f(ctx.get('price_action.velocity'))}")),
            ("Order flow", e(f"score {d.order_flow_score:.0f}/100 · CVD slope t {_f(ctx.get('order_flow.cvd_slope_t'))} · "
                             f"divergence {_f(ctx.get('order_flow.cvd_divergence'))}"
                             + (" · PROXY data" if d.order_flow_proxy else ""))),
            ("Probabilities", e(f"long TP {_f(d.prob_long, '{:.1%}')} · short TP {_f(d.prob_short, '{:.1%}')} · "
                                f"no trade {_f(d.prob_no_trade, '{:.1%}')}")),
            ("Expected value", e(f"long {_f(d.ev_long_r, '{:+.3f}')}R · short {_f(d.ev_short_r, '{:+.3f}')}R · "
                                 f"cost {_f(d.cost_r, '{:.3f}')}R · R:R {d.risk_reward:.2f}")),
            ("Active signal", f"<b>{e(d.action.upper())}</b> — " + e("; ".join(d.reasons))),
        ]
        out.append("<h2>Current market state</h2><table>"
                   + "".join(f"<tr><th>{e(k)}</th><td>{v}</td></tr>" for k, v in rows) + "</table>")

    if versions:
        out.append("<h2>Strategy versions</h2><table><tr><th>Version</th><th>Parent</th><th>Status</th><th>Reason</th></tr>")
        for v in versions[-15:]:
            out.append(f"<tr><td><code>{e(v['version_id'])}</code></td><td><code>{e(str(v.get('parent_id') or '–'))}</code>"
                       f"</td><td>{e(v['status'])}</td><td>{e(str(v.get('reason') or '')[:400])}</td></tr>")
        out.append("</table>")

    if status:
        flags = [("Status", status.get("status")),
                 ("Last closed bar (UTC)", _date_time(status.get("last_bar_ts"))),
                 ("Data feed connected", "yes" if status.get("connected") else "NO: entries halted"),
                 ("Data stale", "YES: entries halted" if status.get("stale") else "no"),
                 ("Kill switch", "ACTIVE: entries halted" if status.get("kill_switch") else "off"),
                 ("Open positions / pending orders", f"{status.get('open_positions', 0)} / {status.get('pending', 0)}"),
                 ("Equity (mark to market)", _f(status.get("equity"), "{:,.2f}")),
                 ("Last actions", "; ".join(status.get("actions") or []) or "none"),
                 ("Recent risk events", "; ".join(status.get("risk_events") or []) or "none")]
        out.append("<h2>Live status</h2><table>" + "".join(
            f"<tr><th>{e(k)}</th><td>{e(str(v))}</td></tr>" for k, v in flags) + "</table>"
            "<p class='muted'>Closed paper trades enter the statistics after their post-exit window "
            "(horizon bars), so trade counts lag the equity curve.</p>")

    out.append("<h2>SELF-LEARNING REPORT</h2>")
    if not learning:
        out.append("<p class='muted'>No self-learning run recorded yet.</p>")
    else:
        if learning.get("synthetic"):
            out.append("<div class='banner'>Self-learning ran on synthetic data: findings test the machinery only.</div>")
        err = learning.get("errors", {})
        out.append(f"<p class='muted'>Baseline <code>{e(str(learning.get('baseline', '')))}</code> · "
                   f"{err.get('n_trades', 0)} in-sample trades analysed · {learning.get('n_trials_total', 0)} "
                   f"variants tried in total (counted in the Deflated Sharpe).</p>")
        findings = err.get("findings", [])
        out.append("<h3>Detected errors</h3><ul>" + "".join(f"<li>{e(x)}</li>" for x in findings)
                   + ("" if findings else "<li class='muted'>none significant</li>") + "</ul>")
        pats = learning.get("confirmed_patterns", [])
        out.append("<h3>Confirmed patterns (FDR-controlled, replicated out-of-period)</h3><ul>"
                   + "".join(f"<li>{e(p)}</li>" for p in pats[:20])
                   + ("" if pats else "<li class='muted'>none passed FDR + replication</li>") + "</ul>")
        out.append("<h3>Proposed changes and test results</h3><table><tr><th>Candidate</th><th>Rationale</th>"
                   "<th>OOS trades</th><th>OOS exp. (R)</th><th>Δ vs baseline (R)</th><th>DSR</th><th>Decision</th></tr>")
        base_exp = (learning.get("baseline_summary") or {}).get("oos_expectancy_r")
        for c in learning.get("candidates", []):
            s = c.get("summary") or {}
            exp = s.get("oos_expectancy_r")
            delta = exp - base_exp if isinstance(exp, (int, float)) and isinstance(base_exp, (int, float)) else None
            verdict = "ACCEPTED" if c["accepted"] else "REJECTED"
            out.append(f"<tr><td><code>{e(c['version'])}</code></td><td>{e(c['rationale'])}</td>"
                       f"<td>{_f(s.get('oos_trades'), '{:,}')}</td><td class='{_cls(exp)}'>{_f(exp, '{:+.3f}')}</td>"
                       f"<td class='{_cls(delta)}'>{_f(delta, '{:+.3f}')}</td><td>{_f(s.get('dsr'), '{:.2f}')}</td>"
                       f"<td><b>{verdict}</b><br><span class='muted'>{e('; '.join(c['reasons']))}</span></td></tr>")
        out.append("</table>")
        out.append(f"<p>Promoted: <code>{e(str(learning.get('promoted') or 'none'))}</code> · activated: "
                   f"{'yes' if learning.get('activated') else 'no'}</p>")
    out.append(f"<p class='muted'>Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.</p>")
    out.append(f"<script>{JS}</script></body></html>")
    return "".join(out)
