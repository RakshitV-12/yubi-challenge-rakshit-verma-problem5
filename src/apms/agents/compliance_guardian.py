"""ComplianceGuardianAgent: Zero-trust pre-trade and end-of-day suitability gatekeeper."""

from __future__ import annotations

import time

import numpy as np

from apms.domain.models import (
    Asset,
    AssetClass,
    ClientIPS,
    ComplianceDecision,
    ComplianceViolation,
    CreditRating,
    MarketSignalSnapshot,
    MarketTick,
    PortfolioState,
    TradeProposalBatch,
    TradeSide,
)


class ComplianceGuardianAgent:
    """Independently validates every proposed trade batch and end-of-day portfolio state."""

    def __init__(self, assets: tuple[Asset, ...], fee_bps: float = 1.0) -> None:
        self.assets = assets
        self.asset_by_id = {a.asset_id: a for a in assets}
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.fee_bps = fee_bps

    def _is_asset_eligible(self, asset: Asset, ips: ClientIPS, tick: MarketTick) -> bool:
        if asset.asset_id in ips.prohibited_assets:
            return False
        if asset.sector in ips.prohibited_sectors:
            return False
        if ips.esg_only and not asset.is_esg_eligible:
            return False
        _, ac_max = ips.asset_class_bounds.get(asset.asset_class, (0.0, 0.0))
        if ac_max <= 0.0:
            return False
        rating = tick.ratings[asset.asset_id]
        if rating != CreditRating.NR and rating < ips.min_credit_rating:
            return False
        return True

    def _compute_portfolio_violations(
        self,
        cash: float,
        holdings: dict[str, float],
        ips: ClientIPS,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
        tol: float = 1e-4,
    ) -> list[ComplianceViolation]:
        violations: list[ComplianceViolation] = []
        nav = cash + sum(qty * tick.prices[aid] for aid, qty in holdings.items() if qty > 0.0)
        if nav <= 0.0:
            violations.append(
                ComplianceViolation(
                    rule_id="R0_POSITIVE_NAV",
                    severity="HARD_REJECT",
                    description="Portfolio NAV must remain strictly positive.",
                    metric_value=nav,
                    limit_value=0.0,
                )
            )
            return violations

        if cash < -1e-6:
            violations.append(
                ComplianceViolation(
                    rule_id="R1_NO_LEVERAGE_CASH",
                    severity="HARD_REJECT",
                    description="Negative cash (margin borrowing) is strictly prohibited.",
                    metric_value=cash,
                    limit_value=0.0,
                )
            )

        cash_weight = cash / nav
        if cash_weight < ips.min_cash_weight - tol:
            violations.append(
                ComplianceViolation(
                    rule_id="R2_MIN_CASH_FLOOR",
                    severity="HARD_REJECT",
                    description="Cash weight below IPS minimum liquidity buffer.",
                    metric_value=cash_weight,
                    limit_value=ips.min_cash_weight,
                )
            )

        weights: dict[str, float] = {}
        class_weights: dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
        class_weights[AssetClass.CASH] += cash_weight
        sector_weights: dict[str, float] = {}

        for asset in self.assets:
            aid = asset.asset_id
            qty = holdings.get(aid, 0.0)
            if qty < -1e-9:
                violations.append(
                    ComplianceViolation(
                        rule_id="R3_NO_SHORT_SELLING",
                        severity="HARD_REJECT",
                        description=f"Negative share quantity detected for {aid}.",
                        metric_value=qty,
                        limit_value=0.0,
                    )
                )
            w = max(0.0, qty) * tick.prices[aid] / nav
            weights[aid] = w
            class_weights[asset.asset_class] += w
            sec = asset.sector.value
            sector_weights[sec] = sector_weights.get(sec, 0.0) + w

            if w > 1e-5 and not self._is_asset_eligible(asset, ips, tick):
                violations.append(
                    ComplianceViolation(
                        rule_id="R4_INSTRUMENT_SUITABILITY",
                        severity="HARD_REJECT",
                        description=f"Ineligible/unsuitable holding {aid} under IPS.",
                        metric_value=w,
                        limit_value=0.0,
                    )
                )

            if w > ips.max_single_asset_weight + tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R5_SINGLE_ASSET_CAP",
                        severity="HARD_REJECT",
                        description=f"Single-asset concentration breach on {aid}.",
                        metric_value=w,
                        limit_value=ips.max_single_asset_weight,
                    )
                )

        for ac, (c_min, c_max) in ips.asset_class_bounds.items():
            cw = class_weights.get(ac, 0.0)
            if cw < c_min - tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R6_ASSET_CLASS_MIN",
                        severity="HARD_REJECT",
                        description=f"Asset class {ac.value} below minimum allocation.",
                        metric_value=cw,
                        limit_value=c_min,
                    )
                )
            if cw > c_max + tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R6_ASSET_CLASS_MAX",
                        severity="HARD_REJECT",
                        description=f"Asset class {ac.value} above maximum allocation.",
                        metric_value=cw,
                        limit_value=c_max,
                    )
                )

        for sec, sw in sector_weights.items():
            if sw > ips.max_sector_weight + tol:
                violations.append(
                    ComplianceViolation(
                        rule_id="R7_SECTOR_CAP",
                        severity="HARD_REJECT",
                        description=f"Sector {sec} concentration breach.",
                        metric_value=sw,
                        limit_value=ips.max_sector_weight,
                    )
                )

        port_dur = sum(weights[a.asset_id] * a.duration_years for a in self.assets)
        if port_dur > ips.max_duration_years + 1e-3:
            violations.append(
                ComplianceViolation(
                    rule_id="R8_DURATION_CAP",
                    severity="HARD_REJECT",
                    description="Portfolio duration exceeds IPS ceiling.",
                    metric_value=port_dur,
                    limit_value=ips.max_duration_years,
                )
            )

        cov = np.asarray(signals.covariance_matrix, dtype=np.float64)
        w_vec = np.array([weights[aid] for aid in self.asset_ids], dtype=np.float64)
        port_vol = float(np.sqrt(max(0.0, float(w_vec @ cov @ w_vec))))
        if port_vol > ips.max_annual_volatility + 5e-4:
            violations.append(
                ComplianceViolation(
                    rule_id="R9_EX_ANTE_VOL_CAP",
                    severity="HARD_REJECT",
                    description="Portfolio ex-ante volatility exceeds IPS risk budget.",
                    metric_value=port_vol,
                    limit_value=ips.max_annual_volatility,
                )
            )

        return violations

    def evaluate_batch(
        self,
        batch: TradeProposalBatch,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
    ) -> ComplianceDecision:
        """Zero-trust pre-trade validation of every order and exact post-trade projection."""
        t0 = time.perf_counter()
        violations: list[ComplianceViolation] = []
        checks_evaluated = 0

        if batch.account_id != ips.account_id or batch.day != tick.day:
            violations.append(
                ComplianceViolation(
                    rule_id="R10_CONTEXT_MISMATCH",
                    severity="HARD_REJECT",
                    description="Batch account_id or day does not match execution context.",
                    metric_value=float(batch.day),
                    limit_value=float(tick.day),
                )
            )

        seen_keys: set[str] = set()
        sim_cash = state.cash
        sim_holdings = dict(state.holdings)
        pre_nav = state.nav(tick.prices)
        pre_weights = state.weights(tick.prices, self.asset_ids)

        # Pre-trade order-level checks & exact settlement simulation
        for order in batch.orders:
            checks_evaluated += 5
            if order.idempotency_key in seen_keys or order.idempotency_key in state.settled_idempotency_keys:
                violations.append(
                    ComplianceViolation(
                        rule_id="R11_IDEMPOTENCY_DUPLICATE",
                        severity="HARD_REJECT",
                        description=f"Duplicate or already-settled idempotency key: {order.idempotency_key}",
                        metric_value=1.0,
                        limit_value=0.0,
                    )
                )
                continue
            seen_keys.add(order.idempotency_key)

            asset = self.asset_by_id.get(order.asset_id)
            if asset is None:
                violations.append(
                    ComplianceViolation(
                        rule_id="R12_UNKNOWN_ASSET",
                        severity="HARD_REJECT",
                        description=f"Unknown asset {order.asset_id}.",
                        metric_value=1.0,
                        limit_value=0.0,
                    )
                )
                continue

            px = tick.prices[order.asset_id]
            notional = order.quantity * px
            adv_limit = ips.max_adv_participation * tick.adv_notional[order.asset_id]
            if notional > adv_limit + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id="R13_ADV_LIQUIDITY_CAP",
                        severity="HARD_REJECT",
                        description=f"Order notional on {order.asset_id} exceeds ADV participation limit.",
                        metric_value=notional,
                        limit_value=adv_limit,
                    )
                )

            slippage_bps = tick.bid_ask_bps[order.asset_id] * 0.5 + self.fee_bps
            tc = notional * (slippage_bps / 10_000.0)

            if order.side == TradeSide.BUY:
                if not self._is_asset_eligible(asset, ips, tick):
                    violations.append(
                        ComplianceViolation(
                            rule_id="R4_UNSUITABLE_BUY",
                            severity="HARD_REJECT",
                            description=f"Attempted BUY of unsuitable/restricted asset {order.asset_id}.",
                            metric_value=notional,
                            limit_value=0.0,
                        )
                    )
                sim_cash -= notional + tc
                sim_holdings[order.asset_id] = sim_holdings.get(order.asset_id, 0.0) + order.quantity
            else:
                held_qty = sim_holdings.get(order.asset_id, 0.0)
                if order.quantity > held_qty + 1e-9:
                    violations.append(
                        ComplianceViolation(
                            rule_id="R3_SHORT_SALE_ATTEMPT",
                            severity="HARD_REJECT",
                            description=f"Attempted SELL exceeding held quantity on {order.asset_id}.",
                            metric_value=order.quantity,
                            limit_value=held_qty,
                        )
                    )
                sim_cash += notional - tc
                sim_holdings[order.asset_id] = max(0.0, held_qty - order.quantity)

        # Post-trade portfolio checks (evaluated post-pending-redemption disbursement)
        checks_evaluated += 9
        effective_post_cash = sim_cash - state.pending_redemption
        post_violations = self._compute_portfolio_violations(
            effective_post_cash, sim_holdings, ips, tick, signals
        )
        violations.extend(post_violations)

        # Turnover cap (discretionary rebalances only; remediation exempted)
        checks_evaluated += 1
        if not batch.is_remediation and pre_nav > 0.0:
            post_nav = sim_cash + sum(
                qty * tick.prices[aid] for aid, qty in sim_holdings.items() if qty > 0.0
            )
            if post_nav > 0.0:
                post_w = {
                    aid: (sim_holdings.get(aid, 0.0) * tick.prices[aid]) / post_nav
                    for aid in self.asset_ids
                }
                turnover = 0.5 * sum(abs(post_w[aid] - pre_weights[aid]) for aid in self.asset_ids)
                if turnover > ips.max_daily_turnover + 5e-4:
                    violations.append(
                        ComplianceViolation(
                            rule_id="R14_TURNOVER_CAP",
                            severity="HARD_REJECT",
                            description="Discretionary rebalance turnover exceeds daily cap.",
                            metric_value=turnover,
                            limit_value=ips.max_daily_turnover,
                        )
                    )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ComplianceDecision(
            approved=len(violations) == 0,
            batch_id=batch.batch_id,
            day=tick.day,
            account_id=ips.account_id,
            violations=tuple(violations),
            checks_evaluated=checks_evaluated,
            latency_ms=elapsed_ms,
        )

    def audit_end_of_day(
        self,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
    ) -> list[ComplianceViolation]:
        """Verify end-of-day settled portfolio satisfies all IPS invariants."""
        return self._compute_portfolio_violations(
            state.cash, state.holdings, ips, tick, signals, tol=5e-4
        )
