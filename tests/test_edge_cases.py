"""Edge-case and adversarial stress scenario tests (downgrades, shocks, crashes)."""

from __future__ import annotations

from apms.agents import (
    ClientMandateAgent,
    ComplianceGuardianAgent,
    ExecutionAgent,
    MarketRegimeAgent,
    PortfolioOptimizationAgent,
)
from apms.clients import generate_client_cohort
from apms.domain.models import CreditRating, PortfolioState, RiskTier
from apms.engine import SimulationOrchestrator
from apms.market import MarketSimulator, ScheduledClientEvent, build_default_universe


def test_fallen_angel_bond_downgrade_remediation() -> None:
    """When a held BBB bond downgrades to BB, IG-only accounts must liquidate it same-day."""
    assets = build_default_universe()
    ticks = MarketSimulator(assets, seed=19, num_days=10).generate_ticks()
    ips_list, _, _ = generate_client_cohort(num_accounts=10, num_days=10, seed=19)
    # Pick a CONSERVATIVE (min_credit_rating == BBB) account
    cons_ips = next(i for i in ips_list if i.risk_tier == RiskTier.CONSERVATIVE)

    regime_agent = MarketRegimeAgent(assets)
    signals = regime_agent.observe_and_estimate(ticks[0])
    mandate = ClientMandateAgent(assets)
    opt = PortfolioOptimizationAgent(assets)
    guardian = ComplianceGuardianAgent(assets)
    exec_agent = ExecutionAgent()

    # Construct portfolio deliberately holding CORP_BBB_HLTH while it is BBB
    state = PortfolioState(
        account_id=cons_ips.account_id,
        cash=200_000.0,
        holdings={
            "UST_SHORT": 2_500.0,
            "CORP_AAA_FIN": 2_500.0,
            "CORP_BBB_HLTH": 1_500.0,
            "EQ_BROAD": 1_500.0,
        },
    )

    # Simulate fallen-angel downgrade on tick 1: CORP_BBB_HLTH -> BB
    downgraded_ratings = dict(ticks[1].ratings)
    downgraded_ratings["CORP_BBB_HLTH"] = CreditRating.BB
    tick1 = ticks[1].model_copy(update={"ratings": downgraded_ratings})
    signals1 = regime_agent.observe_and_estimate(tick1)

    env = mandate.evaluate(cons_ips, state, tick1, signals1)
    assert env.in_passive_breach
    assert any("INELIGIBLE_HOLDING:CORP_BBB_HLTH" in r for r in env.passive_breach_reasons)

    batch = opt.propose_rebalance(cons_ips, state, tick1, signals1, env)
    decision = guardian.evaluate_batch(batch, cons_ips, state, tick1, signals1)
    if not decision.approved:
        batch = opt.propose_safe_baseline_batch(cons_ips, state, tick1, signals1, env)
        decision = guardian.evaluate_batch(batch, cons_ips, state, tick1, signals1)
    assert decision.approved
    exec_agent.settle_batch(batch, state, tick1)

    assert state.holdings.get("CORP_BBB_HLTH", 0.0) == 0.0
    assert guardian.audit_end_of_day(cons_ips, state, tick1, signals1) == []


def test_redemption_liquidity_shock_and_ips_downgrade() -> None:
    """Simultaneous large redemption + IPS risk downgrade must stay 100% compliant."""
    assets = build_default_universe()
    ticks = MarketSimulator(assets, seed=77, num_days=40).generate_ticks(stress_window=(15, 30))
    ips_list, states, _ = generate_client_cohort(num_accounts=10, num_days=40, seed=77)

    # Inject simultaneous redemptions and IPS downgrades right inside the CREDIT_STRESS window
    stress_events = [
        ScheduledClientEvent(day=18, account_id=ips.account_id, event_type="REDEMPTION", amount=120_000.0)
        for ips in ips_list
    ] + [
        ScheduledClientEvent(day=20, account_id=ips.account_id, event_type="DOWNGRADE_RISK_TIER")
        for ips in ips_list
    ]

    artifacts = SimulationOrchestrator(assets=assets).run(
        ticks=ticks,
        ips_list=ips_list,
        states=states,
        events=stress_events,
        seed=77,
        adversarial=True,
    )
    res = artifacts.result
    assert res.end_of_day_compliance_breaches == 0
    assert res.active_compliance_breaches_executed == 0
    assert res.unsuitable_trades_executed == 0
    assert res.adversarial_proposals_blocked == res.adversarial_proposals_injected
    assert res.nav_conservation_max_error < 1e-5
