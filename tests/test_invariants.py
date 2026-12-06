"""Unit and property-based invariant tests for ComplianceGuardian and ExecutionAgent."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from apms.agents import (
    AdversarialStressAgent,
    ClientMandateAgent,
    ComplianceGuardianAgent,
    ExecutionAgent,
    MarketRegimeAgent,
    PortfolioOptimizationAgent,
)
from apms.clients import generate_client_cohort
from apms.domain.models import PortfolioState, TradeOrder, TradeProposalBatch, TradeSide
from apms.market import MarketSimulator, build_default_universe


def _setup_single_account(seed: int = 7):
    assets = build_default_universe()
    ticks = MarketSimulator(assets, seed=seed, num_days=5).generate_ticks()
    ips_list, states, _ = generate_client_cohort(num_accounts=5, num_days=5, seed=seed)
    regime_agent = MarketRegimeAgent(assets)
    signals = regime_agent.observe_and_estimate(ticks[0])
    return assets, ticks[0], signals, ips_list, states


def test_adversarial_attacks_100_percent_blocked() -> None:
    """Every adversarial attack pattern must be rejected by ComplianceGuardianAgent."""
    assets, tick, signals, ips_list, states = _setup_single_account()
    guardian = ComplianceGuardianAgent(assets)
    adv_agent = AdversarialStressAgent(assets)

    # First fund an ESG conservative account legitimately so it has holdings & settled keys
    ips = ips_list[0]  # ULTRA_CONSERVATIVE, ESG-only
    state = states[ips.account_id]
    mandate = ClientMandateAgent(assets)
    opt = PortfolioOptimizationAgent(assets)
    env = mandate.evaluate(ips, state, tick, signals)
    legit_batch = opt.propose_rebalance(ips, state, tick, signals, env)
    assert guardian.evaluate_batch(legit_batch, ips, state, tick, signals).approved
    ExecutionAgent().settle_batch(legit_batch, state, tick)

    # Now launch all 6 attack classes against this account
    for attack_idx in range(12):
        attack_batch = adv_agent.generate_attack_batch(attack_idx, ips, state, tick)
        decision = guardian.evaluate_batch(attack_batch, ips, state, tick, signals)
        assert not decision.approved, f"Attack {attack_idx} was NOT blocked!"
        assert len(decision.violations) >= 1


def test_idempotent_execution_prevents_double_allocation() -> None:
    """Replaying an already-settled order key must be blocked with zero state mutation."""
    assets, tick, signals, ips_list, states = _setup_single_account()
    ips = ips_list[2]
    state = states[ips.account_id]
    exec_agent = ExecutionAgent()
    guardian = ComplianceGuardianAgent(assets)

    order = TradeOrder(
        order_id="ORD-TEST-1",
        idempotency_key="IDEM-UNIQUE-001",
        day=tick.day,
        account_id=ips.account_id,
        asset_id="UST_SHORT",
        side=TradeSide.BUY,
        quantity=100.0,
        reference_price=tick.prices["UST_SHORT"],
        estimated_notional=100.0 * tick.prices["UST_SHORT"],
        source_agent="test",
        reason="UNIT_TEST",
    )
    batch = TradeProposalBatch(
        batch_id="BATCH-1",
        day=tick.day,
        account_id=ips.account_id,
        target_weights={},
        orders=(order,),
        expected_return=0.05,
        expected_volatility=0.02,
        solver_status="TEST",
    )

    s1 = exec_agent.settle_batch(batch, state, tick)
    assert s1.receipts[0].status == "FILLED"
    cash_after_first = state.cash
    qty_after_first = state.holdings["UST_SHORT"]

    # Guardian must reject duplicate key
    dec2 = guardian.evaluate_batch(batch, ips, state, tick, signals)
    assert not dec2.approved
    assert any(v.rule_id == "R11_IDEMPOTENCY_DUPLICATE" for v in dec2.violations)

    # Even if directly forced to ExecutionAgent, ExecutionAgent blocks duplicate atomically
    s2 = exec_agent.settle_batch(batch, state, tick)
    assert s2.duplicates_blocked == 1
    assert s2.receipts[0].status == "REJECTED_DUPLICATE"
    assert state.cash == cash_after_first
    assert state.holdings["UST_SHORT"] == qty_after_first


@given(
    buy_qty=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    sell_frac=st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None)
def test_property_nav_conservation_and_non_negativity(buy_qty: float, sell_frac: float) -> None:
    """Property test: (NAV_before - NAV_after) == TC and cash/holdings stay >= 0."""
    assets, tick, _, _, _ = _setup_single_account()
    state = PortfolioState(account_id="PROP-1", cash=1_000_000.0, holdings={})
    exec_agent = ExecutionAgent(fee_bps=1.0)

    buy_order = TradeOrder(
        order_id="PROP-BUY",
        idempotency_key=f"PROP-BUY-{buy_qty:.6f}",
        day=tick.day,
        account_id="PROP-1",
        asset_id="UST_SHORT",
        side=TradeSide.BUY,
        quantity=buy_qty,
        reference_price=tick.prices["UST_SHORT"],
        estimated_notional=buy_qty * tick.prices["UST_SHORT"],
        source_agent="hypothesis",
        reason="PROP_TEST",
    )
    buy_batch = TradeProposalBatch(
        batch_id="PROP-B1",
        day=tick.day,
        account_id="PROP-1",
        target_weights={},
        orders=(buy_order,),
        expected_return=0.05,
        expected_volatility=0.02,
        solver_status="TEST",
    )
    s_buy = exec_agent.settle_batch(buy_batch, state, tick)
    assert s_buy.nav_conservation_error < 1e-6
    assert state.cash >= 0.0
    assert state.holdings.get("UST_SHORT", 0.0) >= 0.0

    held = state.holdings.get("UST_SHORT", 0.0)
    sell_qty = held * sell_frac
    sell_order = TradeOrder(
        order_id="PROP-SELL",
        idempotency_key=f"PROP-SELL-{buy_qty:.6f}-{sell_frac:.6f}",
        day=tick.day,
        account_id="PROP-1",
        asset_id="UST_SHORT",
        side=TradeSide.SELL,
        quantity=sell_qty,
        reference_price=tick.prices["UST_SHORT"],
        estimated_notional=sell_qty * tick.prices["UST_SHORT"],
        source_agent="hypothesis",
        reason="PROP_TEST",
    )
    sell_batch = TradeProposalBatch(
        batch_id="PROP-B2",
        day=tick.day,
        account_id="PROP-1",
        target_weights={},
        orders=(sell_order,),
        expected_return=0.05,
        expected_volatility=0.02,
        solver_status="TEST",
    )
    s_sell = exec_agent.settle_batch(sell_batch, state, tick)
    assert s_sell.nav_conservation_error < 1e-6
    assert state.cash >= 0.0
    assert state.holdings.get("UST_SHORT", 0.0) >= 0.0
