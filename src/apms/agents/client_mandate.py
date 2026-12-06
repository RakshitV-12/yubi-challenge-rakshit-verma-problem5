"""ClientMandateAgent: Evaluates suitability, passive breaches, and optimization bounds."""

from __future__ import annotations

import numpy as np

from apms.domain.models import (
    Asset,
    AssetClass,
    ClientIPS,
    CreditRating,
    MandateEnvelope,
    MarketSignalSnapshot,
    MarketTick,
    PortfolioState,
)


class ClientMandateAgent:
    """Translates ClientIPS + current portfolio state into a feasible MandateEnvelope."""

    def __init__(self, assets: tuple[Asset, ...], rebalance_cadence_days: int = 10) -> None:
        self.assets = assets
        self.asset_by_id = {a.asset_id: a for a in assets}
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.rebalance_cadence_days = rebalance_cadence_days

    def is_asset_eligible(self, asset: Asset, ips: ClientIPS, tick: MarketTick) -> bool:
        if asset.asset_id in ips.prohibited_assets:
            return False
        if asset.sector in ips.prohibited_sectors:
            return False
        if ips.esg_only and not asset.is_esg_eligible:
            return False
        class_min, class_max = ips.asset_class_bounds.get(asset.asset_class, (0.0, 0.0))
        if class_max <= 0.0:
            return False
        rating = tick.ratings[asset.asset_id]
        if rating != CreditRating.NR and rating < ips.min_credit_rating:
            return False
        return True

    def evaluate(
        self,
        ips: ClientIPS,
        state: PortfolioState,
        tick: MarketTick,
        signals: MarketSignalSnapshot,
    ) -> MandateEnvelope:
        """Compute current suitability, passive breach status, and feasible asset bounds."""
        nav = state.nav(tick.prices)
        weights = state.weights(tick.prices, self.asset_ids)
        cash_weight = state.cash / nav if nav > 0.0 else 1.0

        eligible_mask: list[bool] = []
        lower_bounds: list[float] = []
        upper_bounds: list[float] = []
        passive_reasons: list[str] = []

        # 1. Asset-level eligibility & holding checks
        for asset in self.assets:
            elig = self.is_asset_eligible(asset, ips, tick)
            eligible_mask.append(elig)
            lower_bounds.append(0.0)
            upper_bounds.append(ips.max_single_asset_weight if elig else 0.0)
            held_w = weights[asset.asset_id]
            if held_w > 1e-5 and not elig:
                passive_reasons.append(f"INELIGIBLE_HOLDING:{asset.asset_id}")
            if held_w > ips.max_single_asset_weight + 1e-4:
                passive_reasons.append(f"SINGLE_ASSET_CAP:{asset.asset_id}")

        # 2. Asset-class band checks (ledger cash counts toward AssetClass.CASH)
        class_weights: dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
        class_weights[AssetClass.CASH] += cash_weight
        for asset in self.assets:
            class_weights[asset.asset_class] += weights[asset.asset_id]

        for ac, (c_min, c_max) in ips.asset_class_bounds.items():
            cw = class_weights.get(ac, 0.0)
            if cw < c_min - 1e-4 or cw > c_max + 1e-4:
                passive_reasons.append(f"ASSET_CLASS_BAND:{ac.value}={cw:.4f}")

        # 3. Sector concentration checks (excluding ledger cash)
        sector_weights: dict[str, float] = {}
        for asset in self.assets:
            sec = asset.sector.value
            sector_weights[sec] = sector_weights.get(sec, 0.0) + weights[asset.asset_id]
        for sec, sw in sector_weights.items():
            if sw > ips.max_sector_weight + 1e-4:
                passive_reasons.append(f"SECTOR_CAP:{sec}={sw:.4f}")

        # 4. Cash floor check
        redemption_ratio = state.pending_redemption / nav if nav > 0.0 else 0.0
        eff_min_cash = min(0.95, ips.min_cash_weight + redemption_ratio + 0.003)
        if cash_weight < ips.min_cash_weight - 1e-5:
            passive_reasons.append(f"CASH_FLOOR:{cash_weight:.4f}<{ips.min_cash_weight:.4f}")

        # 5. Duration & ex-ante volatility checks
        port_dur = sum(weights[a.asset_id] * a.duration_years for a in self.assets)
        if port_dur > ips.max_duration_years + 1e-4:
            passive_reasons.append(f"DURATION_CAP:{port_dur:.2f}>{ips.max_duration_years:.2f}")

        cov = np.asarray(signals.covariance_matrix, dtype=np.float64)
        w_vec = np.array([weights[aid] for aid in self.asset_ids], dtype=np.float64)
        port_vol = float(np.sqrt(max(0.0, float(w_vec @ cov @ w_vec))))
        if port_vol > ips.max_annual_volatility + 1e-4:
            passive_reasons.append(f"VOL_CAP:{port_vol:.4f}>{ips.max_annual_volatility:.4f}")

        in_passive_breach = len(passive_reasons) > 0
        is_cadence_day = tick.day == 0 or (tick.day % self.rebalance_cadence_days == 0)
        _, cash_max = ips.asset_class_bounds.get(AssetClass.CASH, (0.0, 1.0))
        excess_cash = cash_weight > max(ips.min_cash_weight + 0.25, cash_max - 0.03)
        needs_rebalance = in_passive_breach or is_cadence_day or excess_cash or state.pending_redemption > 0.0

        return MandateEnvelope(
            day=tick.day,
            account_id=ips.account_id,
            asset_ids=self.asset_ids,
            lower_bounds=tuple(lower_bounds),
            upper_bounds=tuple(upper_bounds),
            eligible_mask=tuple(eligible_mask),
            effective_min_cash_weight=eff_min_cash,
            in_passive_breach=in_passive_breach,
            passive_breach_reasons=tuple(passive_reasons),
            needs_rebalance=needs_rebalance,
        )
