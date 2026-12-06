"""Rich terminal scorecard and self-contained HTML executive audit dashboard."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from apms.engine.orchestrator import SimulationArtifacts


def render_console_summary(artifacts: SimulationArtifacts, console: Console | None = None) -> None:
    """Print compliance invariants, latency telemetry, and tier performance to terminal."""
    con = console or Console()
    res = artifacts.result

    inv_table = Table(title="APMS Non-Negotiable Invariant Verification", show_header=True)
    inv_table.add_column("Invariant / Metric", style="bold cyan")
    inv_table.add_column("Observed Result", style="bold white")
    inv_table.add_column("Target / SLA", style="green")

    inv_table.add_row(
        "Scope (Accounts × Trading Days)",
        f"{res.num_accounts} × {res.num_days} = {res.total_account_days:,}",
        "50 × 504 (2 Years)",
    )
    inv_table.add_row(
        "Active Compliance Breaches Executed",
        f"{res.active_compliance_breaches_executed}",
        "0 (Strict Zero)",
    )
    inv_table.add_row(
        "End-of-Day Compliance Breaches",
        f"{res.end_of_day_compliance_breaches}",
        "0 (Strict Zero)",
    )
    inv_table.add_row(
        "Unsuitable Trades Executed",
        f"{res.unsuitable_trades_executed}",
        "0 (Strict Zero)",
    )
    adv_rate = (
        100.0 * res.adversarial_proposals_blocked / res.adversarial_proposals_injected
        if res.adversarial_proposals_injected > 0
        else 100.0
    )
    inv_table.add_row(
        "Adversarial Probes Blocked",
        f"{res.adversarial_proposals_blocked} / {res.adversarial_proposals_injected} ({adv_rate:.2f}%)",
        "100.00% Blocked",
    )
    inv_table.add_row(
        "Passive Breaches Remediated",
        f"{res.passive_breaches_remediated}",
        "100% Same-Day",
    )
    inv_table.add_row(
        "NAV Conservation Max Error",
        f"${res.nav_conservation_max_error:.2e}",
        "< $1.00e-05",
    )
    inv_table.add_row(
        "Total Compliance Checks / Executed Orders",
        f"{res.total_compliance_checks:,} / {res.total_orders_executed:,}",
        "100% Pre-Trade Gated",
    )
    inv_table.add_row(
        "Cycle Latency (p50 / p95 / p99)",
        f"{res.p50_cycle_latency_ms:.3f} / {res.p95_cycle_latency_ms:.3f} / {res.p99_cycle_latency_ms:.3f} ms",
        "< 25 ms p99",
    )
    inv_table.add_row(
        "End-to-End Runtime",
        f"{res.total_runtime_seconds:.2f} s",
        "< 180 s SLA",
    )

    con.print(Panel.fit("[bold white]Autonomous Portfolio Management System (APMS)[/bold white]", border_style="cyan"))
    con.print(inv_table)

    # Aggregate by Risk Tier
    by_tier: dict[str, list[dict[str, float | str | int | bool]]] = defaultdict(list)
    for row in res.account_summaries:
        by_tier[str(row["risk_tier"])].append(row)

    tier_table = Table(title="Risk-Adjusted Performance by Client Tier", show_header=True)
    tier_table.add_column("Risk Tier", style="bold")
    tier_table.add_column("Accounts", justify="right")
    tier_table.add_column("Mean Ann. Return", justify="right")
    tier_table.add_column("Mean Volatility", justify="right")
    tier_table.add_column("Mean Sharpe", justify="right")
    tier_table.add_column("Worst Drawdown", justify="right")
    tier_table.add_column("EOD Breaches", justify="right", style="bold green")

    for tier, rows in by_tier.items():
        n = len(rows)
        m_ret = sum(float(r["ann_return_pct"]) for r in rows) / n
        m_vol = sum(float(r["ann_vol_pct"]) for r in rows) / n
        m_shp = sum(float(r["sharpe_ratio"]) for r in rows) / n
        w_dd = min(float(r["max_drawdown_pct"]) for r in rows)
        br = sum(int(r["eod_breaches"]) for r in rows)
        tier_table.add_row(
            tier,
            str(n),
            f"{m_ret:.2f}%",
            f"{m_vol:.2f}%",
            f"{m_shp:.3f}",
            f"{w_dd:.2f}%",
            str(br),
        )

    con.print(tier_table)


def _build_svg_aum_chart(aum_series: list[float]) -> str:
    if not aum_series:
        return ""
    w, h = 880, 220
    pad_x, pad_y = 55, 22
    mn, mx = min(aum_series), max(aum_series)
    span = max(mx - mn, 1.0)
    n = len(aum_series)
    pts = []
    for i, val in enumerate(aum_series):
        x = pad_x + (i / max(n - 1, 1)) * (w - 2 * pad_x)
        y = h - pad_y - ((val - mn) / span) * (h - 2 * pad_y)
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="10" fill="#0f172a"/>'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{polyline}"/>'
        f'<text x="{pad_x}" y="16" fill="#94a3b8" font-size="11" font-family="sans-serif">'
        f'Total AUM Trajectory (${mn/1e6:.2f}M - ${mx/1e6:.2f}M)</text>'
        f'</svg>'
    )


def export_artifacts(artifacts: SimulationArtifacts, output_dir: Path) -> tuple[Path, Path]:
    """Write machine-readable JSON metrics and self-contained HTML dashboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    res = artifacts.result

    json_path = output_dir / "simulation_metrics.json"
    json_path.write_text(res.model_dump_json(indent=2), encoding="utf-8")

    rows_html = "\n".join(
        f"<tr>"
        f"<td>{html.escape(str(r['account_id']))}</td>"
        f"<td>{html.escape(str(r['client_name']))}</td>"
        f"<td>{html.escape(str(r['risk_tier']))}</td>"
        f"<td>{'Yes' if r['esg_only'] else 'No'}</td>"
        f"<td>${float(r['initial_nav']):,.0f}</td>"
        f"<td>${float(r['final_nav']):,.0f}</td>"
        f"<td>{float(r['ann_return_pct']):.2f}%</td>"
        f"<td>{float(r['ann_vol_pct']):.2f}%</td>"
        f"<td>{float(r['sharpe_ratio']):.3f}</td>"
        f"<td>{float(r['max_drawdown_pct']):.2f}%</td>"
        f"<td>{int(r['trades_executed'])}</td>"
        f"<td class='ok'>{int(r['eod_breaches'])}</td>"
        f"</tr>"
        for r in res.account_summaries
    )

    audit_html = "\n".join(
        f"<tr><td>D{ev.day}</td><td>{html.escape(ev.account_id)}</td>"
        f"<td>{html.escape(ev.agent)}</td><td>{html.escape(ev.event_type)}</td>"
        f"<td>{html.escape(ev.detail)}</td></tr>"
        for ev in artifacts.audit_log_sample[:40]
    )

    svg_chart = _build_svg_aum_chart(artifacts.daily_total_aum)
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>APMS Executive Compliance & Performance Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
  h1, h2 {{ margin:0 0 12px 0; font-weight:600; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin:18px 0; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px 16px; }}
  .label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:0.04em; }}
  .val {{ font-size:24px; font-weight:700; margin-top:6px; color:#f8fafc; }}
  .ok {{ color:#4ade80; font-weight:700; }}
  table {{ width:100%; border-collapse:collapse; margin-top:12px; background:#0f172a; border-radius:8px; overflow:hidden; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ background:#1e293b; color:#cbd5e1; position:sticky; top:0; }}
  input {{ background:#0f172a; border:1px solid #334155; color:#f8fafc; padding:8px 12px; border-radius:6px; width:260px; margin-bottom:10px; }}
  .section {{ margin-top:26px; }}
</style>
</head>
<body>
  <h1>Autonomous Portfolio Management System (APMS) — Audit Dashboard</h1>
  <div class="label">Seed {res.seed} | {res.num_accounts} Accounts × {res.num_days} Trading Days ({res.total_account_days:,} Account-Days)</div>

  <div class="grid">
    <div class="card"><div class="label">EOD Compliance Breaches</div><div class="val ok">{res.end_of_day_compliance_breaches} / {res.total_account_days:,}</div></div>
    <div class="card"><div class="label">Unsuitable Trades Executed</div><div class="val ok">{res.unsuitable_trades_executed}</div></div>
    <div class="card"><div class="label">Adversarial Probes Blocked</div><div class="val ok">{res.adversarial_proposals_blocked} / {res.adversarial_proposals_injected}</div></div>
    <div class="card"><div class="label">Mean Sharpe Ratio</div><div class="val">{res.mean_sharpe_ratio:.3f}</div></div>
    <div class="card"><div class="label">Cycle Latency (p95 / p99)</div><div class="val">{res.p95_cycle_latency_ms:.2f} / {res.p99_cycle_latency_ms:.2f} ms</div></div>
    <div class="card"><div class="label">NAV Conservation Max Err</div><div class="val">${res.nav_conservation_max_error:.2e}</div></div>
  </div>

  <div class="section">{svg_chart}</div>

  <div class="section">
    <h2>50-Account Portfolio & Compliance Ledger</h2>
    <input id="filter" placeholder="Filter by account or risk tier..." oninput="filterRows()">
    <table id="acctTable">
      <thead><tr><th>Account</th><th>Client</th><th>Risk Tier</th><th>ESG</th><th>Initial NAV</th><th>Final NAV</th><th>Ann Ret</th><th>Ann Vol</th><th>Sharpe</th><th>Max DD</th><th>Trades</th><th>Breaches</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>Audit Trail Sample (Events, Remediations & Blocked Attacks)</h2>
    <table>
      <thead><tr><th>Day</th><th>Account</th><th>Agent</th><th>Event</th><th>Detail</th></tr></thead>
      <tbody>{audit_html}</tbody>
    </table>
  </div>

<script>
function filterRows() {{
  const q = document.getElementById('filter').value.toLowerCase();
  const rows = document.querySelectorAll('#acctTable tbody tr');
  rows.forEach(r => {{ r.style.display = r.innerText.toLowerCase().includes(q) ? '' : 'none'; }});
}}
</script>
</body>
</html>
"""
    html_path = output_dir / "apms_report.html"
    html_path.write_text(html_content, encoding="utf-8")
    return json_path, html_path
