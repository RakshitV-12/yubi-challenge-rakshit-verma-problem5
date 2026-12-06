"""Deterministic generator for 50 distinct client accounts and IPS mandates."""

from __future__ import annotations

import numpy as np

from apms.domain.models import (
    AssetClass,
    ClientIPS,
    CreditRating,
    PortfolioState,
    RiskTier,
    Sector,
)
from apms.market.simulator import ScheduledClientEvent

_TIER_TEMPLATES: dict[RiskTier, dict[str, object]] = {
    RiskTier.ULTRA_CONSERVATIVE: {
        "lambda": 12.0,
        "max_vol": 0.045,
        "min_rating": CreditRating.AA,
        "max_single": 0.25,
        "max_sector": 0.45,
        "min_cash": 0.10,
        "max_dur": 4.0,
        "max_turnover": 0.25,
        "drift": 0.015,
        "bounds": {
            AssetClass.CASH: (0.10, 0.50),
            AssetClass.SOVEREIGN_BOND: (0.20, 0.70),
            AssetClass.IG_BOND: (0.10, 0.50),
            AssetClass.HY_BOND: (0.00, 0.00),
            AssetClass.EQUITY: (0.00, 0.05),
            AssetClass.ALTERNATIVE: (0.00, 0.05),
        },
    },
    RiskTier.CONSERVATIVE: {
        "lambda": 8.0,
        "max_vol": 0.070,
        "min_rating": CreditRating.BBB,
        "max_single": 0.20,
        "max_sector": 0.35,
        "min_cash": 0.05,
        "max_dur": 6.0,
        "max_turnover": 0.30,
        "drift": 0.020,
        "bounds": {
            AssetClass.CASH: (0.05, 0.35),
            AssetClass.SOVEREIGN_BOND: (0.15, 0.55),
            AssetClass.IG_BOND: (0.20, 0.60),
            AssetClass.HY_BOND: (0.00, 0.00),
            AssetClass.EQUITY: (0.05, 0.25),
            AssetClass.ALTERNATIVE: (0.00, 0.10),
        },
    },
    RiskTier.BALANCED: {
        "lambda": 4.5,
        "max_vol": 0.110,
        "min_rating": CreditRating.BBB,
        "max_single": 0.18,
        "max_sector": 0.35,
        "min_cash": 0.03,
        "max_dur": 7.5,
        "max_turnover": 0.35,
        "drift": 0.025,
        "bounds": {
            AssetClass.CASH: (0.03, 0.25),
            AssetClass.SOVEREIGN_BOND: (0.05, 0.40),
            AssetClass.IG_BOND: (0.15, 0.50),
            AssetClass.HY_BOND: (0.00, 0.08),
            AssetClass.EQUITY: (0.25, 0.55),
            AssetClass.ALTERNATIVE: (0.00, 0.12),
        },
    },
    RiskTier.GROWTH: {
        "lambda": 2.5,
        "max_vol": 0.155,
        "min_rating": CreditRating.BB,
        "max_single": 0.20,
        "max_sector": 0.40,
        "min_cash": 0.02,
        "max_dur": 9.0,
        "max_turnover": 0.40,
        "drift": 0.030,
        "bounds": {
            AssetClass.CASH: (0.02, 0.20),
            AssetClass.SOVEREIGN_BOND: (0.00, 0.30),
            AssetClass.IG_BOND: (0.05, 0.35),
            AssetClass.HY_BOND: (0.00, 0.15),
            AssetClass.EQUITY: (0.45, 0.80),
            AssetClass.ALTERNATIVE: (0.00, 0.15),
        },
    },
    RiskTier.AGGRESSIVE: {
        "lambda": 1.3,
        "max_vol": 0.205,
        "min_rating": CreditRating.B,
        "max_single": 0.25,
        "max_sector": 0.45,
        "min_cash": 0.02,
        "max_dur": 12.0,
        "max_turnover": 0.50,
        "drift": 0.035,
        "bounds": {
            AssetClass.CASH: (0.02, 0.15),
            AssetClass.SOVEREIGN_BOND: (0.00, 0.20),
            AssetClass.IG_BOND: (0.00, 0.25),
            AssetClass.HY_BOND: (0.00, 0.20),
            AssetClass.EQUITY: (0.60, 0.92),
            AssetClass.ALTERNATIVE: (0.00, 0.20),
        },
    },
}

_ARCHETYPES = (
    "Corporate Treasury",
    "Retiree Trust",
    "University Endowment",
    "Family Office",
    "HNI Private Wealth",
    "Sovereign Pension Sleeve",
)

_TIERS_CYCLE = (
    RiskTier.ULTRA_CONSERVATIVE,
    RiskTier.CONSERVATIVE,
    RiskTier.BALANCED,
    RiskTier.GROWTH,
    RiskTier.AGGRESSIVE,
)


def generate_client_cohort(
    num_accounts: int = 50,
    num_days: int = 504,
    seed: int = 42,
) -> tuple[list[ClientIPS], dict[str, PortfolioState], list[ScheduledClientEvent]]:
    """Create `num_accounts` distinct IPS mandates, cash-funded portfolios, and exogenous events."""
    rng = np.random.default_rng(seed + 101)
    ips_list: list[ClientIPS] = []
    states: dict[str, PortfolioState] = {}
    events: list[ScheduledClientEvent] = []

    for idx in range(num_accounts):
        account_id = f"ACC-{idx + 1:03d}"
        tier = _TIERS_CYCLE[idx % len(_TIERS_CYCLE)]
        archetype = _ARCHETYPES[idx % len(_ARCHETYPES)]
        tmpl = _TIER_TEMPLATES[tier]

        # Personalize mandate limits per account so all 50 accounts are genuinely distinct
        esg_only = (idx % 3 == 0) or (archetype in ("University Endowment", "Retiree Trust"))
        prohibited_sectors: set[Sector] = set()
        if esg_only:
            prohibited_sectors.update({Sector.ENERGY_FOSSIL, Sector.TOBACCO_GAMING})
        elif idx % 4 == 1:
            prohibited_sectors.add(Sector.TOBACCO_GAMING)

        prohibited_assets: set[str] = set()
        if idx % 7 == 0:
            prohibited_assets.add("ALT_GOLD")

        # Small account-specific perturbations within safe feasible bounds
        vol_jitter = float(rng.uniform(-0.003, 0.006))
        lambda_jitter = float(rng.uniform(0.92, 1.12))
        single_cap = min(0.30, float(tmpl["max_single"]) + float(rng.uniform(-0.02, 0.02)))  # type: ignore[arg-type]
        sector_cap = min(0.50, float(tmpl["max_sector"]) + float(rng.uniform(-0.02, 0.03)))  # type: ignore[arg-type]

        bounds = dict(tmpl["bounds"])  # type: ignore[arg-type]
        # Ensure HY_BOND is 0 if min_credit_rating >= BBB
        min_rating: CreditRating = tmpl["min_rating"]  # type: ignore[assignment]
        if min_rating >= CreditRating.BBB:
            bounds[AssetClass.HY_BOND] = (0.0, 0.0)

        ips = ClientIPS(
            account_id=account_id,
            client_name=f"{archetype} #{idx + 1:02d}",
            archetype=archetype,
            risk_tier=tier,
            risk_aversion_lambda=round(float(tmpl["lambda"]) * lambda_jitter, 3),  # type: ignore[arg-type]
            max_annual_volatility=round(float(tmpl["max_vol"]) + vol_jitter, 4),  # type: ignore[arg-type]
            min_credit_rating=min_rating,
            prohibited_sectors=frozenset(prohibited_sectors),
            prohibited_assets=frozenset(prohibited_assets),
            esg_only=esg_only,
            asset_class_bounds=bounds,
            max_single_asset_weight=round(single_cap, 3),
            max_sector_weight=round(sector_cap, 3),
            min_cash_weight=float(tmpl["min_cash"]),  # type: ignore[arg-type]
            max_duration_years=float(tmpl["max_dur"]),  # type: ignore[arg-type]
            max_daily_turnover=float(tmpl["max_turnover"]),  # type: ignore[arg-type]
            max_adv_participation=0.15,
            rebalance_drift_threshold=float(tmpl["drift"]),  # type: ignore[arg-type]
        )
        ips_list.append(ips)

        # Initial AUM between $350k and $4.5M (well within liquidity capacity)
        initial_cash = round(float(rng.uniform(350_000.0, 4_500_000.0)), 2)
        states[account_id] = PortfolioState(
            account_id=account_id,
            cash=initial_cash,
            holdings={},
            high_water_mark=initial_cash,
        )

        # Schedule realistic exogenous events over the 2-year horizon
        if num_days >= 60:
            inflow_day = int(rng.integers(25, max(26, num_days // 2)))
            events.append(
                ScheduledClientEvent(
                    day=inflow_day,
                    account_id=account_id,
                    event_type="CASH_INFLOW",
                    amount=round(initial_cash * float(rng.uniform(0.05, 0.15)), 2),
                )
            )
            redemption_day = int(rng.integers(max(30, num_days // 3), max(31, int(num_days * 0.85))))
            events.append(
                ScheduledClientEvent(
                    day=redemption_day,
                    account_id=account_id,
                    event_type="REDEMPTION",
                    amount=round(initial_cash * float(rng.uniform(0.04, 0.12)), 2),
                )
            )
            # Mid-horizon client IPS tightening for ~20% of Growth/Aggressive accounts
            if idx % 5 == 4 and num_days >= 150:
                events.append(
                    ScheduledClientEvent(
                        day=int(num_days * 0.45),
                        account_id=account_id,
                        event_type="DOWNGRADE_RISK_TIER",
                        amount=0.0,
                    )
                )

    return ips_list, states, events
