"""PortfolioOptimizationAgent: Vectorized convex QP allocator with analytical Jacobians."""

from __future__ import annotations

import uuid

import numpy as np
from scipy.optimize import minimize

from apms.domain.models import (
    Asset,
    AssetClass,
    ClientIPS,
    MandateEnvelope,
    MarketSignalSnapshot,
    MarketTick,
    PortfolioState,
    Sector,
    TradeOrder,
    TradeProposalBatch,
    TradeSide,
)

# Interior safety margin (40 bps) ensures post-settlement transaction-cost NAV
# shrinkage never pushes weights outside hard IPS boundaries.
_INTERIOR_MARGIN = 0.004


class PortfolioOptimizationAgent:
    """Solves constrained mean-variance + turnover-aware optimization per client account."""

    def __init__(self, assets: tuple[Asset, ...], tc_penalty: float = 0.0035) -> None:
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.n_assets = len(assets)
        self.tc_penalty = tc_penalty
        self._durations = np.array([a.duration_years for a in assets], dtype=np.float64)
        self._class_indices: dict[AssetClass, list[int]] = {ac: [] for ac in AssetClass}
        self._sector_indices: dict[Sector, list[int]] = {}
        for idx, asset in enumerate(assets):
            self._class_indices[asset.asset_class].append(idx)
            self._sector_indices.setdefault(asset.sector, []).append(idx)

    @staticmethod
    def _interior_class_band(c_min: float, c_max: float) -> tuple[float, float]:
        if c_max <= c_min:
            return c_min, c_max
        span = c_max - c_min
        pad = min(_INTERIOR_MARGIN, 0.15 * span)
        lo = c_min + pad if c_min > 0.0 else 0.0
        hi = c_max - pad if c_max < 1.0 else 1.0
        if lo > hi:
            mid = 0.5 * (c_min + c_max)
            return mid, mid
        return lo, hi

    def _build_safe_baseline(
        self,
        ips: ClientIPS,
        envelope: MandateEnvelope,
        cov: np.ndarray,
    ) -> np.ndarray:
        """Construct a guaranteed strictly-interior feasible vector [w_cash, w_0, ..., w_{N-1}]."""
        n = self.n_assets
        w = np.zeros(n + 1, dtype=np.float64)
        cash_min, cash_max = self._interior_class_band(
            *ips.asset_class_bounds.get(AssetClass.CASH, (0.0, 1.0))
        )
        eff_cash = max(envelope.effective_min_cash_weight, cash_min)
        eff_cash = min(eff_cash, max(cash_max, envelope.effective_min_cash_weight))
        w[0] = eff_cash

        elig = np.array(envelope.eligible_mask, dtype=bool)
        upper = np.array(
            [max(0.0, u - _INTERIOR_MARGIN) if u > 0.0 else 0.0 for u in envelope.upper_bounds],
            dtype=np.float64,
        )
        sector_cap = max(0.0, ips.max_sector_weight - _INTERIOR_MARGIN)
        vols = np.sqrt(np.maximum(np.diag(cov), 1e-8))

        # Step 1: satisfy every non-cash asset class minimum using lowest-duration/vol eligible assets
        for ac, raw_band in ips.asset_class_bounds.items():
            c_min, _ = self._interior_class_band(*raw_band)
            if ac == AssetClass.CASH or c_min <= 0.0:
                continue
            idxs = [i for i in self._class_indices[ac] if elig[i]]
            idxs.sort(key=lambda i: (self._durations[i] * 0.25 + vols[i]))
            needed = c_min
            for i in idxs:
                if needed <= 1e-9:
                    break
                sec_used = sum(w[1 + j] for j in self._sector_indices[self.assets[i].sector])
                cap = min(upper[i] - w[1 + i], sector_cap - sec_used, needed)
                if cap > 1e-9:
                    w[1 + i] += cap
                    needed -= cap

        # Step 2: prioritize ledger cash (0% vol, 0y duration) up to CASH asset-class cap,
        # then fill remaining budget into lowest-vol eligible assets.
        cash_used = w[0] + sum(w[1 + j] for j in self._class_indices[AssetClass.CASH])
        _, cash_max = self._interior_class_band(
            *ips.asset_class_bounds.get(AssetClass.CASH, (0.0, 1.0))
        )
        rem = 1.0 - float(w.sum())
        cash_headroom = max(0.0, min(cash_max - cash_used, rem))
        if cash_headroom > 1e-9:
            w[0] += cash_headroom
            rem -= cash_headroom

        if rem > 1e-9:
            pref_order = sorted(
                [i for i in range(n) if elig[i]],
                key=lambda i: (vols[i] + 0.01 * self._durations[i]),
            )
            for i in pref_order:
                if rem <= 1e-9:
                    break
                ac = self.assets[i].asset_class
                _, ac_max = self._interior_class_band(*ips.asset_class_bounds.get(ac, (0.0, 0.0)))
                ac_used = sum(w[1 + j] for j in self._class_indices[ac])
                if ac == AssetClass.CASH:
                    ac_used += w[0]
                sec_used = sum(w[1 + j] for j in self._sector_indices[self.assets[i].sector])
                headroom = min(
                    upper[i] - w[1 + i],
                    ac_max - ac_used,
                    sector_cap - sec_used,
                    rem,
                )
                if headroom > 1e-9:
                    w[1 + i] += headroom
                    rem -= headroom

        if rem > 1e-9:
            w[0] += rem
        w /= float(w.sum())
        return w

    def _is_vector_feasible(
        self,
        w_full: np.ndarray,
        ips: ClientIPS,
        envelope: MandateEnvelope,
        cov: np.ndarray,
        margin: float = 0.001,
    ) -> bool:
        if abs(float(w_full.sum()) - 1.0) > 1e-5:
            return False
        if w_full[0] < ips.min_cash_weight + margin * 0.5:
            return False
        w_assets = w_full[1:]
        if np.any(w_assets < -1e-7):
            return False
        upper = np.array(envelope.upper_bounds, dtype=np.float64)
        for i in range(self.n_assets):
            if not envelope.eligible_mask[i] and w_assets[i] > 1e-7:
                return False
            if upper[i] > 0.0 and w_assets[i] > upper[i] - margin:
                return False

        for ac, (c_min, c_max) in ips.asset_class_bounds.items():
            ac_sum = sum(w_assets[i] for i in self._class_indices[ac])
            if ac == AssetClass.CASH:
                ac_sum += w_full[0]
            if c_min > 0.0 and ac_sum < c_min + 0.0005:
                return False
            if c_max < 1.0 and ac_sum > c_max - 0.0005:
                return False

        for idxs in self._sector_indices.values():
            if sum(w_assets[i] for i in idxs) > ips.max_sector_weight - margin:
                return False

        if float(w_assets @ self._durations) > ips.max_duration_years - 1e-3:
            return False

        vol = float(np.sqrt(max(0.0, float(w_assets @ cov @ w_assets))))
        if vol > ips.max_annual_volatility - 1e-4:
            return False
        return True

    def _build_linear_ineq_matrix(
        self, ips: ClientIPS
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build vectorized linear constraints `C @ w + d >= 0` for SLSQP."""
        rows: list[np.ndarray] = []
        rhs: list[float] = []
        dim = self.n_assets + 1

        # Duration: max_dur*0.985 - dur^T w_assets >= 0
        dur_row = np.zeros(dim, dtype=np.float64)
        dur_row[1:] = -self._durations
        rows.append(dur_row)
        rhs.append(ips.max_duration_years * 0.985)

        # Asset class min/max with interior padding
        for ac, raw_band in ips.asset_class_bounds.items():
            c_min, c_max = self._interior_class_band(*raw_band)
            idxs = self._class_indices[ac]
            vec = np.zeros(dim, dtype=np.float64)
            if ac == AssetClass.CASH:
                vec[0] = 1.0
            for j in idxs:
                vec[1 + j] = 1.0
            if c_min > 0.0:
                rows.append(vec.copy())
                rhs.append(-c_min)
            if c_max < 1.0:
                rows.append(-vec)
                rhs.append(c_max)

        # Sector caps with interior padding
        sec_cap = max(0.0, ips.max_sector_weight - _INTERIOR_MARGIN)
        for idxs in self._sector_indices.values():
            if idxs:
                vec = np.zeros(dim, dtype=np.float64)
                for j in idxs:
                    vec[1 + j] = -1.0
                rows.append(vec)
                rhs.append(sec_cap)

        return np.vstack(rows), np.array(rhs, dtype=np.float64)

    def propose_rebalance(
        self,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
        envelope: MandateEnvelope,
    ) -> TradeProposalBatch:
        """Optimize target portfolio weights with analytical gradients and emit SELL-first orders."""
        nav = state.nav(tick.prices)
        curr_weights = state.weights(tick.prices, self.asset_ids)
        w_curr = np.array(
            [state.cash / nav if nav > 0.0 else 1.0]
            + [curr_weights[aid] for aid in self.asset_ids],
            dtype=np.float64,
        )

        mu = np.asarray(signals.expected_annual_returns, dtype=np.float64)
        cov = np.asarray(signals.covariance_matrix, dtype=np.float64)
        safe_w = self._build_safe_baseline(ips, envelope, cov)

        w0 = safe_w.copy()
        if not envelope.in_passive_breach and self._is_vector_feasible(w_curr, ips, envelope, cov):
            w0 = w_curr.copy()

        _, cash_max = self._interior_class_band(
            *ips.asset_class_bounds.get(AssetClass.CASH, (0.0, 1.0))
        )
        # Optimize target weights over post-redemption NAV; redemption cash is held separately.
        eff_cash_min = min(max(ips.min_cash_weight + 0.004, 0.0), cash_max)
        bounds = [(eff_cash_min, max(eff_cash_min, cash_max))] + [
            (0.0, max(0.0, float(u) - _INTERIOR_MARGIN) if u > 0.0 else 0.0)
            for u in envelope.upper_bounds
        ]

        # Vectorized constraints with exact analytical Jacobians
        c_mat, c_rhs = self._build_linear_ineq_matrix(ips)
        ones = np.ones(self.n_assets + 1, dtype=np.float64)
        vol_sq_limit = (ips.max_annual_volatility * 0.98) ** 2

        def vol_fun(w: np.ndarray) -> float:
            wa = w[1:]
            return float(vol_sq_limit - float(wa @ cov @ wa))

        def vol_jac(w: np.ndarray) -> np.ndarray:
            g = np.zeros(self.n_assets + 1, dtype=np.float64)
            g[1:] = -2.0 * (cov @ w[1:])
            return g

        constraints: list[dict[str, object]] = [
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w) - 1.0),
                "jac": lambda _w: ones,
            },
            {
                "type": "ineq",
                "fun": lambda w: c_mat @ w + c_rhs,
                "jac": lambda _w: c_mat,
            },
            {
                "type": "ineq",
                "fun": vol_fun,
                "jac": vol_jac,
            },
        ]

        if not envelope.in_passive_breach:
            max_turn = ips.max_daily_turnover * 0.92
            wc_assets = w_curr[1:]

            def turn_fun(w: np.ndarray) -> float:
                diff = w[1:] - wc_assets
                return float(max_turn - 0.5 * float(np.sum(np.sqrt(diff * diff + 1e-8))))

            def turn_jac(w: np.ndarray) -> np.ndarray:
                diff = w[1:] - wc_assets
                g = np.zeros(self.n_assets + 1, dtype=np.float64)
                g[1:] = -0.5 * diff / np.sqrt(diff * diff + 1e-8)
                return g

            constraints.append({"type": "ineq", "fun": turn_fun, "jac": turn_jac})

        lam = ips.risk_aversion_lambda
        tc_pen = self.tc_penalty
        cash_yield = 0.035
        wc_assets = w_curr[1:]

        def objective(w: np.ndarray) -> float:
            wa = w[1:]
            ret = float(wa @ mu) + cash_yield * float(w[0])
            var = float(wa @ cov @ wa)
            diff = wa - wc_assets
            tc = tc_pen * float(np.sum(np.sqrt(diff * diff + 1e-8)))
            return 0.5 * lam * var - ret + tc

        def objective_jac(w: np.ndarray) -> np.ndarray:
            wa = w[1:]
            diff = wa - wc_assets
            g = np.zeros(self.n_assets + 1, dtype=np.float64)
            g[0] = -cash_yield
            g[1:] = lam * (cov @ wa) - mu + tc_pen * (diff / np.sqrt(diff * diff + 1e-8))
            return g

        res = minimize(
            objective,
            w0,
            method="SLSQP",
            jac=objective_jac,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 60, "ftol": 1e-7},
        )

        w_opt = np.asarray(res.x, dtype=np.float64) if res.success else safe_w.copy()
        w_opt = np.maximum(w_opt, 0.0)
        for i in range(self.n_assets):
            if not envelope.eligible_mask[i] or w_opt[1 + i] < 1e-4:
                w_opt[1 + i] = 0.0
        if w_opt.sum() > 0.0:
            w_opt /= float(w_opt.sum())

        if not self._is_vector_feasible(w_opt, ips, envelope, cov, margin=0.0005):
            # Minimum-variance QP fallback before falling back to heuristic safe baseline
            min_var_res = minimize(
                lambda w: float(w[1:] @ cov @ w[1:]),
                safe_w,
                method="SLSQP",
                jac=lambda w: np.concatenate(([0.0], 2.0 * (cov @ w[1:]))),
                bounds=bounds,
                constraints=constraints[:2],  # budget + linear IPS bands/sector/duration
                options={"maxiter": 60, "ftol": 1e-8},
            )
            w_mv = np.maximum(np.asarray(min_var_res.x, dtype=np.float64), 0.0) if min_var_res.success else safe_w
            for i in range(self.n_assets):
                if not envelope.eligible_mask[i] or w_mv[1 + i] < 1e-4:
                    w_mv[1 + i] = 0.0
            if w_mv.sum() > 0.0:
                w_mv /= float(w_mv.sum())
            if self._is_vector_feasible(w_mv, ips, envelope, cov, margin=0.0002):
                w_opt = w_mv
                solver_status = "MIN_VAR_FALLBACK"
            else:
                w_opt = safe_w
                solver_status = "FALLBACK_SAFE_BASELINE"
        else:
            solver_status = "SLSQP_OPTIMAL" if res.success else "SLSQP_REPAIRED"

        return self._build_batch_from_target(
            w_opt=w_opt,
            w_curr=w_curr,
            ips=ips,
            state=state,
            tick=tick,
            mu=mu,
            cov=cov,
            envelope=envelope,
            solver_status=solver_status,
        )

    def propose_safe_baseline_batch(
        self,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
        envelope: MandateEnvelope,
    ) -> TradeProposalBatch:
        """Deterministic strictly-feasible fallback batch used if QP output is ever rejected."""
        nav = state.nav(tick.prices)
        curr_weights = state.weights(tick.prices, self.asset_ids)
        w_curr = np.array(
            [state.cash / nav if nav > 0.0 else 1.0]
            + [curr_weights[aid] for aid in self.asset_ids],
            dtype=np.float64,
        )
        mu = np.asarray(signals.expected_annual_returns, dtype=np.float64)
        cov = np.asarray(signals.covariance_matrix, dtype=np.float64)
        w_safe = self._build_safe_baseline(ips, envelope, cov)
        return self._build_batch_from_target(
            w_opt=w_safe,
            w_curr=w_curr,
            ips=ips,
            state=state,
            tick=tick,
            mu=mu,
            cov=cov,
            envelope=envelope,
            solver_status="SAFE_BASELINE_FALLBACK",
        )

    def _build_batch_from_target(
        self,
        w_opt: np.ndarray,
        w_curr: np.ndarray,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        mu: np.ndarray,
        cov: np.ndarray,
        envelope: MandateEnvelope,
        solver_status: str,
    ) -> TradeProposalBatch:
        nav = state.nav(tick.prices)
        post_nav = max(1.0, nav - state.pending_redemption)
        cash_yield = 0.035
        sell_orders: list[TradeOrder] = []
        buy_orders: list[TradeOrder] = []
        batch_id = f"BATCH-D{tick.day}-{ips.account_id}-{uuid.uuid4().hex[:8]}"

        is_remed_or_redemp = envelope.in_passive_breach or state.pending_redemption > 0.0
        min_trade_notional = 5.0 if is_remed_or_redemp else max(50.0, post_nav * 0.0015)

        for idx, aid in enumerate(self.asset_ids):
            target_dollars = float(w_opt[1 + idx]) * post_nav
            current_dollars = float(w_curr[1 + idx]) * nav
            delta_dollars = target_dollars - current_dollars
            raw_notional = abs(delta_dollars)
            if raw_notional < min_trade_notional and envelope.eligible_mask[idx]:
                continue
            if raw_notional < 1.0:
                continue

            px = tick.prices[aid]
            adv_cap = ips.max_adv_participation * tick.adv_notional[aid]
            capped_notional = min(raw_notional, adv_cap)
            if capped_notional < 1.0:
                continue

            qty = capped_notional / px
            side = TradeSide.SELL if delta_dollars < 0.0 else TradeSide.BUY
            if side == TradeSide.SELL:
                held = state.holdings.get(aid, 0.0)
                qty = min(qty, held)
                if qty <= 1e-8:
                    continue
                capped_notional = qty * px

            order = TradeOrder(
                order_id=f"ORD-D{tick.day}-{ips.account_id}-{aid}-{side.value}",
                idempotency_key=f"IDEM:D{tick.day}:{ips.account_id}:{aid}:{side.value}",
                day=tick.day,
                account_id=ips.account_id,
                asset_id=aid,
                side=side,
                quantity=float(qty),
                reference_price=px,
                estimated_notional=float(capped_notional),
                source_agent="PortfolioOptimizationAgent",
                reason="REMEDIATION" if is_remed_or_redemp else "DYNAMIC_REBALANCE",
                is_remediation=is_remed_or_redemp,
            )
            if side == TradeSide.SELL:
                sell_orders.append(order)
            else:
                buy_orders.append(order)

        if buy_orders:
            expected_sell_proceeds = sum(
                o.estimated_notional * (1.0 - (tick.bid_ask_bps[o.asset_id] * 0.5 + 1.0) / 10000.0)
                for o in sell_orders
            )
            min_cash_dollars = ips.min_cash_weight * post_nav + state.pending_redemption + 50.0
            available_for_buys = max(0.0, state.cash + expected_sell_proceeds - min_cash_dollars)
            total_buy_cost = sum(
                o.estimated_notional * (1.0 + (tick.bid_ask_bps[o.asset_id] * 0.5 + 1.0) / 10000.0)
                for o in buy_orders
            )
            if total_buy_cost > available_for_buys and total_buy_cost > 0.0:
                scale = max(0.0, (available_for_buys * 0.995) / total_buy_cost)
                scaled_buys: list[TradeOrder] = []
                for o in buy_orders:
                    new_qty = o.quantity * scale
                    new_notional = new_qty * o.reference_price
                    if new_notional >= min_trade_notional:
                        scaled_buys.append(
                            o.model_copy(
                                update={"quantity": new_qty, "estimated_notional": new_notional}
                            )
                        )
                buy_orders = scaled_buys

        ordered = tuple(sell_orders + buy_orders)
        target_map = {aid: float(w_opt[1 + i]) for i, aid in enumerate(self.asset_ids)}
        exp_ret = float(w_opt[1:] @ mu) + cash_yield * float(w_opt[0])
        exp_vol = float(np.sqrt(max(0.0, float(w_opt[1:] @ cov @ w_opt[1:]))))

        return TradeProposalBatch(
            batch_id=batch_id,
            day=tick.day,
            account_id=ips.account_id,
            target_weights=target_map,
            orders=ordered,
            expected_return=exp_ret,
            expected_volatility=exp_vol,
            solver_status=solver_status,
            is_remediation=is_remed_or_redemp,
        )
