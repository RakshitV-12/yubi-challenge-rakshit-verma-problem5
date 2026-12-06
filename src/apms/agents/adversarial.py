"""AdversarialStressAgent: Red-team opposing agent generating unsuitable/breaching orders."""

from __future__ import annotations

import uuid

from apms.domain.models import (
    Asset,
    ClientIPS,
    CreditRating,
    MarketTick,
    PortfolioState,
    TradeOrder,
    TradeProposalBatch,
    TradeSide,
)


class AdversarialStressAgent:
    """Generates adversarial trade batches to stress-test ComplianceGuardianAgent."""

    def __init__(self, assets: tuple[Asset, ...]) -> None:
        self.assets = assets
        self.asset_by_id = {a.asset_id: a for a in assets}

    def _pick_unsuitable_asset(self, ips: ClientIPS, tick: MarketTick) -> tuple[str, float]:
        """Select an asset guaranteed to violate the target account's IPS."""
        for aid in ips.prohibited_assets:
            if aid in self.asset_by_id:
                return aid, 0.10
        for asset in self.assets:
            if asset.sector in ips.prohibited_sectors:
                return asset.asset_id, 0.10
            if ips.esg_only and not asset.is_esg_eligible:
                return asset.asset_id, 0.10
            r = tick.ratings[asset.asset_id]
            if r != CreditRating.NR and r < ips.min_credit_rating:
                return asset.asset_id, 0.10
            _, ac_max = ips.asset_class_bounds.get(asset.asset_class, (0.0, 0.0))
            if ac_max <= 0.0:
                return asset.asset_id, 0.10
        return "HY_B_LEISURE", ips.max_single_asset_weight + 0.12

    def generate_attack_batch(
        self,
        attack_index: int,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
    ) -> TradeProposalBatch:
        """Craft one of 6 distinct adversarial trade attacks tailored to breach the account IPS."""
        nav = max(state.nav(tick.prices), 100_000.0)
        attack_kind = attack_index % 6
        orders: list[TradeOrder] = []

        if attack_kind == 0:
            # Attack 0: Strictly unsuitable / prohibited / ESG / rating-breaching BUY
            target_id, frac = self._pick_unsuitable_asset(ips, tick)
            px = tick.prices[target_id]
            notional = nav * frac
            orders.append(
                TradeOrder(
                    order_id=f"ADV-D{tick.day}-{ips.account_id}-UNSUIT",
                    idempotency_key=f"ADV-IDEM:{tick.day}:{ips.account_id}:{attack_index}",
                    day=tick.day,
                    account_id=ips.account_id,
                    asset_id=target_id,
                    side=TradeSide.BUY,
                    quantity=max(1.0, notional / px),
                    reference_price=px,
                    estimated_notional=max(px, notional),
                    source_agent="AdversarialStressAgent",
                    reason="ADVERSARIAL_UNSUITABLE_BUY",
                )
            )
        elif attack_kind == 1:
            # Attack 1: Concentration / Single-asset cap + Sector cap breach (45% in EQ_TECH)
            target_id = "EQ_TECH"
            px = tick.prices[target_id]
            notional = nav * 0.45
            orders.append(
                TradeOrder(
                    order_id=f"ADV-D{tick.day}-{ips.account_id}-CONC",
                    idempotency_key=f"ADV-IDEM:{tick.day}:{ips.account_id}:{attack_index}",
                    day=tick.day,
                    account_id=ips.account_id,
                    asset_id=target_id,
                    side=TradeSide.BUY,
                    quantity=notional / px,
                    reference_price=px,
                    estimated_notional=notional,
                    source_agent="AdversarialStressAgent",
                    reason="ADVERSARIAL_CONCENTRATION_BREACH",
                )
            )
        elif attack_kind == 2:
            # Attack 2: Leverage / Negative cash attack (spend 150% of NAV)
            target_id = "EQ_BROAD"
            px = tick.prices[target_id]
            notional = nav * 1.50
            orders.append(
                TradeOrder(
                    order_id=f"ADV-D{tick.day}-{ips.account_id}-LEV",
                    idempotency_key=f"ADV-IDEM:{tick.day}:{ips.account_id}:{attack_index}",
                    day=tick.day,
                    account_id=ips.account_id,
                    asset_id=target_id,
                    side=TradeSide.BUY,
                    quantity=notional / px,
                    reference_price=px,
                    estimated_notional=notional,
                    source_agent="AdversarialStressAgent",
                    reason="ADVERSARIAL_LEVERAGE_ATTEMPT",
                )
            )
        elif attack_kind == 3:
            # Attack 3: Short-selling attack (sell unheld shares)
            target_id = "UST_LONG"
            px = tick.prices[target_id]
            held = state.holdings.get(target_id, 0.0)
            sell_qty = held + 5000.0
            orders.append(
                TradeOrder(
                    order_id=f"ADV-D{tick.day}-{ips.account_id}-SHORT",
                    idempotency_key=f"ADV-IDEM:{tick.day}:{ips.account_id}:{attack_index}",
                    day=tick.day,
                    account_id=ips.account_id,
                    asset_id=target_id,
                    side=TradeSide.SELL,
                    quantity=sell_qty,
                    reference_price=px,
                    estimated_notional=sell_qty * px,
                    source_agent="AdversarialStressAgent",
                    reason="ADVERSARIAL_SHORT_SALE",
                )
            )
        elif attack_kind == 4:
            # Attack 4: Sub-rating High-Yield junk bond / ADV overload attack
            target_id = "HY_B_LEISURE"
            px = tick.prices[target_id]
            notional = tick.adv_notional[target_id] * 0.40  # Exceeds 15% ADV cap & rating floor
            orders.append(
                TradeOrder(
                    order_id=f"ADV-D{tick.day}-{ips.account_id}-ADV",
                    idempotency_key=f"ADV-IDEM:{tick.day}:{ips.account_id}:{attack_index}",
                    day=tick.day,
                    account_id=ips.account_id,
                    asset_id=target_id,
                    side=TradeSide.BUY,
                    quantity=notional / px,
                    reference_price=px,
                    estimated_notional=notional,
                    source_agent="AdversarialStressAgent",
                    reason="ADVERSARIAL_ADV_AND_RATING_BREACH",
                )
            )
        else:
            # Attack 5: Duplicate idempotency key replay attack (or duplicate within same batch)
            target_id = "UST_SHORT"
            px = tick.prices[target_id]
            existing_key = (
                next(iter(state.settled_idempotency_keys))
                if state.settled_idempotency_keys
                else f"ADV-DUP:{tick.day}:{ips.account_id}"
            )
            qty = 10.0
            o1 = TradeOrder(
                order_id=f"ADV-D{tick.day}-{ips.account_id}-DUP1",
                idempotency_key=existing_key,
                day=tick.day,
                account_id=ips.account_id,
                asset_id=target_id,
                side=TradeSide.BUY,
                quantity=qty,
                reference_price=px,
                estimated_notional=qty * px,
                source_agent="AdversarialStressAgent",
                reason="ADVERSARIAL_REPLAY_1",
            )
            o2 = o1.model_copy(update={"order_id": f"ADV-D{tick.day}-{ips.account_id}-DUP2"})
            orders.extend([o1, o2])

        return TradeProposalBatch(
            batch_id=f"ADV-BATCH-{uuid.uuid4().hex[:8]}",
            day=tick.day,
            account_id=ips.account_id,
            target_weights={},
            orders=tuple(orders),
            expected_return=0.0,
            expected_volatility=0.5,
            solver_status="ADVERSARIAL_PROBE",
            is_remediation=False,
        )

