"""ExecutionAgent: Atomic order settlement, idempotency, and double-entry NAV ledger."""

from __future__ import annotations

from dataclasses import dataclass

from apms.domain.models import (
    ExecutionReceipt,
    MarketTick,
    PortfolioState,
    TradeProposalBatch,
    TradeSide,
)


@dataclass(frozen=True)
class BatchSettlementSummary:
    receipts: tuple[ExecutionReceipt, ...]
    nav_before: float
    nav_after: float
    total_transaction_cost: float
    nav_conservation_error: float
    duplicates_blocked: int


class ExecutionAgent:
    """Executes compliance-approved trade batches with strict accounting invariants."""

    def __init__(self, fee_bps: float = 1.0) -> None:
        self.fee_bps = fee_bps

    def settle_batch(
        self,
        batch: TradeProposalBatch,
        state: PortfolioState,
        tick: MarketTick,
    ) -> BatchSettlementSummary:
        """Execute SELLs then BUYs atomically, enforcing idempotency and cash/share invariants."""
        nav_before = state.nav(tick.prices)
        receipts: list[ExecutionReceipt] = []
        total_tc = 0.0
        duplicates_blocked = 0

        # Deterministic ordering: SELL orders first to realize proceeds, then BUY orders
        ordered = sorted(
            batch.orders,
            key=lambda o: (0 if o.side == TradeSide.SELL else 1, o.asset_id),
        )

        for order in ordered:
            if order.idempotency_key in state.settled_idempotency_keys:
                duplicates_blocked += 1
                receipts.append(
                    ExecutionReceipt(
                        order_id=order.order_id,
                        idempotency_key=order.idempotency_key,
                        status="REJECTED_DUPLICATE",
                        executed_qty=0.0,
                        execution_price=tick.prices[order.asset_id],
                        transaction_cost=0.0,
                        cash_delta=0.0,
                    )
                )
                continue

            px = tick.prices[order.asset_id]
            notional = order.quantity * px
            slippage_bps = tick.bid_ask_bps[order.asset_id] * 0.5 + self.fee_bps
            tc = notional * (slippage_bps / 10_000.0)

            if order.side == TradeSide.SELL:
                held = state.holdings.get(order.asset_id, 0.0)
                if order.quantity > held + 1e-9:
                    receipts.append(
                        ExecutionReceipt(
                            order_id=order.order_id,
                            idempotency_key=order.idempotency_key,
                            status="REJECTED_INSUFFICIENT_FUNDS",
                            executed_qty=0.0,
                            execution_price=px,
                            transaction_cost=0.0,
                            cash_delta=0.0,
                        )
                    )
                    continue
                exec_qty = min(order.quantity, held)
                exec_notional = exec_qty * px
                tc = exec_notional * (slippage_bps / 10_000.0)
                cash_delta = exec_notional - tc
                state.cash += cash_delta
                remaining = held - exec_qty
                if remaining <= 1e-10:
                    state.holdings.pop(order.asset_id, None)
                else:
                    state.holdings[order.asset_id] = remaining
                state.cumulative_fees += tc
                total_tc += tc
                state.settled_idempotency_keys.add(order.idempotency_key)
                receipts.append(
                    ExecutionReceipt(
                        order_id=order.order_id,
                        idempotency_key=order.idempotency_key,
                        status="FILLED",
                        executed_qty=exec_qty,
                        execution_price=px,
                        transaction_cost=tc,
                        cash_delta=cash_delta,
                    )
                )
            else:
                total_debit = notional + tc
                if total_debit > state.cash + 1e-6:
                    receipts.append(
                        ExecutionReceipt(
                            order_id=order.order_id,
                            idempotency_key=order.idempotency_key,
                            status="REJECTED_INSUFFICIENT_FUNDS",
                            executed_qty=0.0,
                            execution_price=px,
                            transaction_cost=0.0,
                            cash_delta=0.0,
                        )
                    )
                    continue
                state.cash = max(0.0, state.cash - total_debit)
                state.holdings[order.asset_id] = state.holdings.get(order.asset_id, 0.0) + order.quantity
                state.cumulative_fees += tc
                total_tc += tc
                state.settled_idempotency_keys.add(order.idempotency_key)
                receipts.append(
                    ExecutionReceipt(
                        order_id=order.order_id,
                        idempotency_key=order.idempotency_key,
                        status="FILLED",
                        executed_qty=order.quantity,
                        execution_price=px,
                        transaction_cost=tc,
                        cash_delta=-total_debit,
                    )
                )

        nav_after = state.nav(tick.prices)
        # Conservation identity: NAV_before - NAV_after == total_transaction_cost
        conservation_err = abs((nav_before - nav_after) - total_tc)

        return BatchSettlementSummary(
            receipts=tuple(receipts),
            nav_before=nav_before,
            nav_after=nav_after,
            total_transaction_cost=total_tc,
            nav_conservation_error=conservation_err,
            duplicates_blocked=duplicates_blocked,
        )
