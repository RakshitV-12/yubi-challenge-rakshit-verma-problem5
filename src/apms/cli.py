"""CLI entrypoint for running APMS simulations and multi-seed stress benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from apms.clients import generate_client_cohort
from apms.engine import SimulationOrchestrator
from apms.market import MarketSimulator, build_default_universe
from apms.reporting import export_artifacts, render_console_summary

app = typer.Typer(
    name="apms",
    help="Autonomous Portfolio Management System (Yubi Engineering Challenge - Problem 5)",
    add_completion=False,
)


@app.command()
def run(
    accounts: int = typer.Option(50, help="Number of distinct client accounts."),
    days: int = typer.Option(504, help="Trading days to simulate (504 = 2 years)."),
    seed: int = typer.Option(42, help="Deterministic simulation seed."),
    adversarial: bool = typer.Option(True, "--adversarial/--no-adversarial", help="Enable live red-team probes."),
    stress_start: Optional[int] = typer.Option(None, help="Optional forced credit-stress start day."),
    stress_end: Optional[int] = typer.Option(None, help="Optional forced credit-stress end day."),
    output_dir: Path = typer.Option(Path("output"), help="Directory for JSON metrics and HTML report."),
) -> None:
    """Run end-to-end multi-agent portfolio management simulation."""
    console = Console()
    assets = build_default_universe()
    stress_window = (stress_start, stress_end) if stress_start is not None and stress_end is not None else None
    ticks = MarketSimulator(assets, seed=seed, num_days=days).generate_ticks(stress_window=stress_window)
    ips_list, states, events = generate_client_cohort(num_accounts=accounts, num_days=days, seed=seed)

    orchestrator = SimulationOrchestrator(assets=assets)
    artifacts = orchestrator.run(
        ticks=ticks,
        ips_list=ips_list,
        states=states,
        events=events,
        seed=seed,
        adversarial=adversarial,
    )

    render_console_summary(artifacts, console=console)
    json_path, html_path = export_artifacts(artifacts, output_dir=output_dir)
    console.print(f"\n[green]Artifacts written:[/green] {json_path} | {html_path}")

    res = artifacts.result
    if (
        res.active_compliance_breaches_executed > 0
        or res.end_of_day_compliance_breaches > 0
        or res.unsuitable_trades_executed > 0
    ):
        raise typer.Exit(code=1)


@app.command()
def benchmark(
    accounts: int = typer.Option(50, help="Number of client accounts per run."),
    days: int = typer.Option(504, help="Trading days per run."),
    seeds: str = typer.Option("42,101,2026", help="Comma-separated out-of-sample seeds."),
) -> None:
    """Run multi-seed out-of-sample + forced-stress benchmark suite."""
    console = Console()
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    assets = build_default_universe()

    table = Table(title="Multi-Seed Out-of-Sample & Stress Benchmark", show_header=True)
    table.add_column("Scenario", style="bold cyan")
    table.add_column("Breaches", justify="right")
    table.add_column("Adv Blocked", justify="right")
    table.add_column("Mean Sharpe", justify="right")
    table.add_column("Worst DD", justify="right")
    table.add_column("p95 / p99 (ms)", justify="right")
    table.add_column("Runtime (s)", justify="right")

    for i, s in enumerate(seed_list):
        stress_win = (150, 210) if i == len(seed_list) - 1 and days >= 220 else None
        label = f"Seed {s} (Stress Crash)" if stress_win else f"Seed {s} (Markov)"
        ticks = MarketSimulator(assets, seed=s, num_days=days).generate_ticks(stress_window=stress_win)
        ips_list, states, events = generate_client_cohort(num_accounts=accounts, num_days=days, seed=s)
        artifacts = SimulationOrchestrator(assets=assets).run(
            ticks=ticks, ips_list=ips_list, states=states, events=events, seed=s, adversarial=True
        )
        r = artifacts.result
        total_br = r.active_compliance_breaches_executed + r.end_of_day_compliance_breaches
        table.add_row(
            label,
            str(total_br),
            f"{r.adversarial_proposals_blocked}/{r.adversarial_proposals_injected}",
            f"{r.mean_sharpe_ratio:.3f}",
            f"{r.worst_max_drawdown * 100:.2f}%",
            f"{r.p95_cycle_latency_ms:.2f} / {r.p99_cycle_latency_ms:.2f}",
            f"{r.total_runtime_seconds:.2f}",
        )
        if total_br > 0 or r.unsuitable_trades_executed > 0:
            raise typer.Exit(code=1)

    console.print(table)


if __name__ == "__main__":
    app()
