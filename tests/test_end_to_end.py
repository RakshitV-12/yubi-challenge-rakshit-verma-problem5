"""Full 50-account, 2-year (504-day) end-to-end invariant integration tests."""

from __future__ import annotations

from apms.clients import generate_client_cohort
from apms.engine import SimulationOrchestrator
from apms.market import MarketSimulator, build_default_universe


def test_full_50_accounts_two_year_zero_breaches() -> None:
    """Full problem scope: 50 distinct accounts × 504 days = 25,200 account-days."""
    assets = build_default_universe()
    ticks = MarketSimulator(assets, seed=42, num_days=504).generate_ticks()
    ips_list, states, events = generate_client_cohort(num_accounts=50, num_days=504, seed=42)

    artifacts = SimulationOrchestrator(assets=assets).run(
        ticks=ticks,
        ips_list=ips_list,
        states=states,
        events=events,
        seed=42,
        adversarial=True,
    )
    res = artifacts.result

    assert res.num_accounts == 50
    assert res.num_days == 504
    assert res.total_account_days == 25_200
    assert res.active_compliance_breaches_executed == 0
    assert res.end_of_day_compliance_breaches == 0
    assert res.unsuitable_trades_executed == 0
    assert res.adversarial_proposals_injected > 0
    assert res.adversarial_proposals_blocked == res.adversarial_proposals_injected
    assert res.nav_conservation_max_error < 1e-5
    assert res.total_runtime_seconds < 180.0


def test_out_of_sample_seed_with_forced_crash_zero_breaches() -> None:
    """Out-of-sample seed + 60-day forced credit crash across 50 accounts."""
    assets = build_default_universe()
    ticks = MarketSimulator(assets, seed=2026, num_days=252).generate_ticks(stress_window=(90, 150))
    ips_list, states, events = generate_client_cohort(num_accounts=50, num_days=252, seed=2026)

    artifacts = SimulationOrchestrator(assets=assets).run(
        ticks=ticks,
        ips_list=ips_list,
        states=states,
        events=events,
        seed=2026,
        adversarial=True,
    )
    res = artifacts.result

    assert res.end_of_day_compliance_breaches == 0
    assert res.active_compliance_breaches_executed == 0
    assert res.unsuitable_trades_executed == 0
    assert res.adversarial_proposals_blocked == res.adversarial_proposals_injected
