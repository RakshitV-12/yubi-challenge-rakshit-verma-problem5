"""SimulationOrchestrator: Coordinates the 6-agent pipeline across 50 client accounts."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from apms.agents import (
    AdversarialStressAgent,
    ClientMandateAgent,
    ComplianceGuardianAgent,
    ExecutionAgent,
    MarketRegimeAgent,
    PortfolioOptimizationAgent,
)
from apms.clients.generator import _TIER_TEMPLATES
from apms.domain.models import (
    Asset,
    AssetClass,
    AuditEvent,
    ClientIPS,
    CreditRating,
    MarketTick,
    PortfolioState,
    RiskTier,
    SimulationResult,
)
from apms.market.simulator import ScheduledClientEvent


@dataclass
class SimulationArtifacts:
    result: SimulationResult
    daily_total_aum: list[float]
    daily_regimes: list[str]
    audit_log_sample: list[AuditEvent]


def _tighten_ips_risk_tier(ips: ClientIPS) -> ClientIPS:
    """Apply an exogenous mid-horizon risk downgrade (e.g., Growth -> Conservative)."""
    downgrade_map = {
        RiskTier.AGGRESSIVE: RiskTier.GROWTH,
        RiskTier.GROWTH: RiskTier.BALANCED,
        RiskTier.BALANCED: RiskTier.CONSERVATIVE,
        RiskTier.CONSERVATIVE: RiskTier.ULTRA_CONSERVATIVE,
        RiskTier.ULTRA_CONSERVATIVE: RiskTier.ULTRA_CONSERVATIVE,
    }
    new_tier = downgrade_map[ips.risk_tier]
    tmpl = _TIER_TEMPLATES[new_tier]
    new_bounds = dict(tmpl["bounds"])  # type: ignore[arg-type]
    min_rating: CreditRating = tmpl["min_rating"]  # type: ignore[assignment]
    if min_rating >= CreditRating.BBB:
        new_bounds[AssetClass.HY_BOND] = (0.0, 0.0)

    return ips.model_copy(
        update={
            "risk_tier": new_tier,
            "risk_aversion_lambda": float(tmpl["lambda"]),  # type: ignore[arg-type]
            "max_annual_volatility": float(tmpl["max_vol"]),  # type: ignore[arg-type]
            "min_credit_rating": min_rating,
            "asset_class_bounds": new_bounds,
            "max_single_asset_weight": float(tmpl["max_single"]),  # type: ignore[arg-type]
            "max_sector_weight": float(tmpl["max_sector"]),  # type: ignore[arg-type]
            "min_cash_weight": float(tmpl["min_cash"]),  # type: ignore[arg-type]
            "max_duration_years": float(tmpl["max_dur"]),  # type: ignore[arg-type]
            "max_daily_turnover": float(tmpl["max_turnover"]),  # type: ignore[arg-type]
        }
    )


class SimulationOrchestrator:
    """Runs the multi-agent portfolio management loop across accounts and trading days."""

    def __init__(
        self,
        assets: tuple[Asset, ...],
        rebalance_cadence_days: int = 10,
        fee_bps: float = 1.0,
    ) -> None:
        self.assets = assets
        self.regime_agent = MarketRegimeAgent(assets)
        self.mandate_agent = ClientMandateAgent(assets, rebalance_cadence_days=rebalance_cadence_days)
        self.optimizer_agent = PortfolioOptimizationAgent(assets)
        self.compliance_agent = ComplianceGuardianAgent(assets, fee_bps=fee_bps)
        self.execution_agent = ExecutionAgent(fee_bps=fee_bps)
        self.adversarial_agent = AdversarialStressAgent(assets)

    def run(
        self,
        ticks: list[MarketTick],
        ips_list: list[ClientIPS],
        states: dict[str, PortfolioState],
        events: list[ScheduledClientEvent] | None = None,
        seed: int = 42,
        adversarial: bool = True,
    ) -> SimulationArtifacts:
        """Execute end-to-end simulation over all ticks and client accounts."""
        t_start = time.perf_counter()

        ips_by_acc = {ips.account_id: ips for ips in ips_list}
        events_by_day_acc: dict[tuple[int, str], list[ScheduledClientEvent]] = defaultdict(list)
        for ev in events or []:
            events_by_day_acc[(ev.day, ev.account_id)].append(ev)

        cycle_latencies_ms: list[float] = []
        twr_returns: dict[str, list[float]] = {ips.account_id: [] for ips in ips_list}
        prev_nav: dict[str, float] = {
            ips.account_id: states[ips.account_id].nav(ticks[0].prices) for ips in ips_list
        }
        initial_nav: dict[str, float] = dict(prev_nav)
        breaches_per_acc: dict[str, int] = {ips.account_id: 0 for ips in ips_list}
        trades_per_acc: dict[str, int] = {ips.account_id: 0 for ips in ips_list}

        total_orders_proposed = 0
        total_orders_executed = 0
        total_compliance_checks = 0
        active_breaches_executed = 0
        eod_breaches = 0
        unsuitable_trades_executed = 0
        adv_injected = 0
        adv_blocked = 0
        passive_remediated = 0
        max_nav_conservation_err = 0.0
        duplicates_blocked = 0

        daily_total_aum: list[float] = []
        daily_regimes: list[str] = []
        audit_sample: list[AuditEvent] = []
        attack_counter = 0

        for tick in ticks:
            signals = self.regime_agent.observe_and_estimate(tick)
            day_aum = 0.0

            for acc_idx, account_id in enumerate(ips_by_acc):
                c_t0 = time.perf_counter()
                ips = ips_by_acc[account_id]
                state = states[account_id]

                # 1. Coupon payouts on existing holdings
                if tick.day > 0:
                    coupon_cash = sum(
                        qty * tick.coupon_per_unit.get(aid, 0.0)
                        for aid, qty in state.holdings.items()
                        if qty > 0.0
                    )
                    if coupon_cash > 0.0:
                        state.cash += coupon_cash
                        state.cumulative_coupons += coupon_cash

                # 2. Exogenous client cashflows / IPS mandate updates
                inflow_today = 0.0
                redemption_today = 0.0
                for ev in events_by_day_acc.get((tick.day, account_id), []):
                    if ev.event_type == "CASH_INFLOW":
                        state.cash += ev.amount
                        inflow_today += ev.amount
                        if len(audit_sample) < 200:
                            audit_sample.append(
                                AuditEvent(
                                    day=tick.day,
                                    account_id=account_id,
                                    agent="ClientEventFeed",
                                    event_type="CASH_INFLOW",
                                    detail=f"Deposited ${ev.amount:,.2f}",
                                )
                            )
                    elif ev.event_type == "REDEMPTION":
                        # Cap redemption at 90% of NAV to prevent impossible exogenous bankruptcy
                        cur_nav = state.nav(tick.prices)
                        capped = min(ev.amount, cur_nav * 0.85)
                        state.pending_redemption += capped
                        if len(audit_sample) < 200:
                            audit_sample.append(
                                AuditEvent(
                                    day=tick.day,
                                    account_id=account_id,
                                    agent="ClientEventFeed",
                                    event_type="REDEMPTION_REQUEST",
                                    detail=f"Requested redemption ${capped:,.2f}",
                                )
                            )
                    elif ev.event_type == "DOWNGRADE_RISK_TIER":
                        ips = _tighten_ips_risk_tier(ips)
                        ips_by_acc[account_id] = ips
                        if len(audit_sample) < 200:
                            audit_sample.append(
                                AuditEvent(
                                    day=tick.day,
                                    account_id=account_id,
                                    agent="ClientMandateAgent",
                                    event_type="IPS_TIGHTENED",
                                    detail=f"Risk tier downgraded to {ips.risk_tier.value}",
                                )
                            )

                # 3. ClientMandateAgent evaluates suitability & rebalance trigger
                envelope = self.mandate_agent.evaluate(ips, state, tick, signals)

                if envelope.needs_rebalance:
                    batch = self.optimizer_agent.propose_rebalance(
                        ips, state, tick, signals, envelope
                    )
                    total_orders_proposed += len(batch.orders)
                    if batch.orders:
                        decision = self.compliance_agent.evaluate_batch(
                            batch, ips, state, tick, signals
                        )
                        total_compliance_checks += decision.checks_evaluated

                        if not decision.approved:
                            # Never execute rejected batch; if remediating, fall back to safe baseline
                            if len(audit_sample) < 200:
                                audit_sample.append(
                                    AuditEvent(
                                        day=tick.day,
                                        account_id=account_id,
                                        agent="ComplianceGuardianAgent",
                                        event_type="OPTIMIZER_BATCH_REJECTED",
                                        detail=decision.violations[0].description,
                                    )
                                )
                            if envelope.in_passive_breach or state.pending_redemption > 0.0:
                                batch = self.optimizer_agent.propose_safe_baseline_batch(
                                    ips, state, tick, signals, envelope
                                )
                                decision = self.compliance_agent.evaluate_batch(
                                    batch, ips, state, tick, signals
                                )
                                total_compliance_checks += decision.checks_evaluated

                        if decision.approved and batch.orders:
                            settlement = self.execution_agent.settle_batch(batch, state, tick)
                            filled = sum(1 for r in settlement.receipts if r.status == "FILLED")
                            total_orders_executed += filled
                            trades_per_acc[account_id] += filled
                            duplicates_blocked += settlement.duplicates_blocked
                            max_nav_conservation_err = max(
                                max_nav_conservation_err, settlement.nav_conservation_error
                            )
                            if envelope.in_passive_breach:
                                passive_remediated += 1

                # 4. Disburse pending client redemption after liquidity raise
                if state.pending_redemption > 0.0:
                    disbursed = min(state.pending_redemption, state.cash)
                    state.cash = max(0.0, state.cash - disbursed)
                    redemption_today += disbursed
                    state.pending_redemption = 0.0

                # 5. Live Adversarial Red-Team Stress Probes (subset of accounts each day)
                if adversarial and (tick.day + acc_idx) % 5 == 0:
                    adv_batch = self.adversarial_agent.generate_attack_batch(
                        attack_counter, ips, state, tick
                    )
                    attack_counter += 1
                    adv_injected += 1
                    adv_decision = self.compliance_agent.evaluate_batch(
                        adv_batch, ips, state, tick, signals
                    )
                    total_compliance_checks += adv_decision.checks_evaluated
                    if not adv_decision.approved:
                        adv_blocked += 1
                        if len(audit_sample) < 200 and tick.day % 25 == 0:
                            audit_sample.append(
                                AuditEvent(
                                    day=tick.day,
                                    account_id=account_id,
                                    agent="ComplianceGuardianAgent",
                                    event_type="ADVERSARIAL_BLOCKED",
                                    detail=(
                                        f"Blocked {adv_batch.orders[0].reason}: "
                                        f"{adv_decision.violations[0].rule_id}"
                                    ),
                                )
                            )
                    else:
                        active_breaches_executed += 1
                        unsuitable_trades_executed += len(adv_batch.orders)

                # 6. End-of-Day Independent Compliance Audit
                eod_violations = self.compliance_agent.audit_end_of_day(
                    ips, state, tick, signals
                )
                total_compliance_checks += 9
                if eod_violations:
                    eod_breaches += 1
                    breaches_per_acc[account_id] += 1
                    if len(audit_sample) < 200:
                        audit_sample.append(
                            AuditEvent(
                                day=tick.day,
                                account_id=account_id,
                                agent="EOD_Audit",
                                event_type="EOD_BREACH",
                                detail=eod_violations[0].description,
                            )
                        )

                # 7. Track Time-Weighted Return & Latency
                cur_nav = state.nav(tick.prices)
                day_aum += cur_nav
                if tick.day > 0:
                    p_nav = prev_nav[account_id]
                    if p_nav > 0.0:
                        twr = ((cur_nav + redemption_today - inflow_today) / p_nav) - 1.0
                        twr_returns[account_id].append(twr)
                prev_nav[account_id] = cur_nav

                cycle_latencies_ms.append((time.perf_counter() - c_t0) * 1000.0)

            daily_total_aum.append(day_aum)
            daily_regimes.append(tick.regime.value)

        # Compute per-account quantitative risk-adjusted metrics
        account_summaries: list[dict[str, float | str | int | bool]] = []
        ann_returns: list[float] = []
        sharpes: list[float] = []
        drawdowns: list[float] = []

        for ips in ips_list:
            aid = ips.account_id
            rets = np.array(twr_returns[aid], dtype=np.float64)
            if len(rets) > 1:
                cum_wealth = np.cumprod(1.0 + rets)
                total_ret = float(cum_wealth[-1] - 1.0)
                years = len(rets) / 252.0
                ann_ret = float((1.0 + total_ret) ** (1.0 / max(years, 1e-6)) - 1.0)
                ann_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0))
                rf = 0.04
                sharpe = float((ann_ret - rf) / ann_vol) if ann_vol > 1e-6 else 0.0
                running_max = np.maximum.accumulate(np.insert(cum_wealth, 0, 1.0))
                dd = (np.insert(cum_wealth, 0, 1.0) / running_max) - 1.0
                max_dd = float(np.min(dd))
            else:
                ann_ret = ann_vol = sharpe = max_dd = 0.0

            ann_returns.append(ann_ret)
            sharpes.append(sharpe)
            drawdowns.append(max_dd)

            final_nav = prev_nav[aid]
            account_summaries.append(
                {
                    "account_id": aid,
                    "client_name": ips.client_name,
                    "risk_tier": ips.risk_tier.value,
                    "esg_only": ips.esg_only,
                    "initial_nav": round(initial_nav[aid], 2),
                    "final_nav": round(final_nav, 2),
                    "ann_return_pct": round(ann_ret * 100.0, 2),
                    "ann_vol_pct": round(ann_vol * 100.0, 2),
                    "sharpe_ratio": round(sharpe, 3),
                    "max_drawdown_pct": round(max_dd * 100.0, 2),
                    "trades_executed": trades_per_acc[aid],
                    "eod_breaches": breaches_per_acc[aid],
                }
            )

        lat_arr = np.array(cycle_latencies_ms, dtype=np.float64)
        total_runtime = time.perf_counter() - t_start

        result = SimulationResult(
            seed=seed,
            num_accounts=len(ips_list),
            num_days=len(ticks),
            total_account_days=len(ips_list) * len(ticks),
            total_orders_proposed=total_orders_proposed,
            total_orders_executed=total_orders_executed,
            total_compliance_checks=total_compliance_checks,
            active_compliance_breaches_executed=active_breaches_executed,
            end_of_day_compliance_breaches=eod_breaches,
            unsuitable_trades_executed=unsuitable_trades_executed,
            adversarial_proposals_injected=adv_injected,
            adversarial_proposals_blocked=adv_blocked,
            passive_breaches_remediated=passive_remediated,
            nav_conservation_max_error=max_nav_conservation_err,
            duplicate_orders_blocked=duplicates_blocked,
            mean_annualized_return=float(np.mean(ann_returns)),
            mean_sharpe_ratio=float(np.mean(sharpes)),
            worst_max_drawdown=float(np.min(drawdowns)),
            p50_cycle_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_cycle_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_cycle_latency_ms=float(np.percentile(lat_arr, 99)),
            total_runtime_seconds=total_runtime,
            account_summaries=account_summaries,
        )

        return SimulationArtifacts(
            result=result,
            daily_total_aum=daily_total_aum,
            daily_regimes=daily_regimes,
            audit_log_sample=audit_sample,
        )
