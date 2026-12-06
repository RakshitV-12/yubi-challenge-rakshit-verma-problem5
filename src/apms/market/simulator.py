"""Markov regime-switching multi-asset market simulator with credit migrations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from apms.domain.models import Asset, AssetClass, CreditRating, MarketRegime, MarketTick


@dataclass(frozen=True)
class ScheduledClientEvent:
    """Mid-horizon exogenous cashflow or IPS change for a client account."""

    day: int
    account_id: str
    event_type: str  # "CASH_INFLOW", "REDEMPTION", "DOWNGRADE_RISK_TIER"
    amount: float = 0.0


_REGIME_ORDER = (
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.SIDEWAYS_HIGH_RATE,
    MarketRegime.CREDIT_STRESS,
    MarketRegime.RECOVERY,
)

# Daily Markov transition matrix across the 4 regimes
_TRANSITION_MATRIX = np.array(
    [
        [0.985, 0.010, 0.004, 0.001],  # BULL_LOW_VOL
        [0.012, 0.975, 0.010, 0.003],  # SIDEWAYS_HIGH_RATE
        [0.002, 0.010, 0.955, 0.033],  # CREDIT_STRESS
        [0.025, 0.008, 0.005, 0.962],  # RECOVERY
    ],
    dtype=np.float64,
)

# Annual return drift multipliers/shifts and volatility multipliers per regime
_REGIME_PARAMS: dict[MarketRegime, dict[str, float]] = {
    MarketRegime.BULL_LOW_VOL: {
        "eq_drift_shift": 0.04,
        "hy_drift_shift": 0.02,
        "ig_drift_shift": 0.005,
        "sov_drift_shift": -0.005,
        "vol_mult": 0.85,
        "spread_mult": 0.90,
        "adv_mult": 1.10,
    },
    MarketRegime.SIDEWAYS_HIGH_RATE: {
        "eq_drift_shift": -0.02,
        "hy_drift_shift": -0.01,
        "ig_drift_shift": -0.01,
        "sov_drift_shift": -0.015,
        "vol_mult": 1.10,
        "spread_mult": 1.25,
        "adv_mult": 0.95,
    },
    MarketRegime.CREDIT_STRESS: {
        "eq_drift_shift": -0.24,
        "hy_drift_shift": -0.18,
        "ig_drift_shift": -0.05,
        "sov_drift_shift": 0.06,  # flight to quality
        "vol_mult": 2.10,
        "spread_mult": 3.00,
        "adv_mult": 0.45,
    },
    MarketRegime.RECOVERY: {
        "eq_drift_shift": 0.14,
        "hy_drift_shift": 0.10,
        "ig_drift_shift": 0.03,
        "sov_drift_shift": 0.01,
        "vol_mult": 1.25,
        "spread_mult": 1.40,
        "adv_mult": 0.85,
    },
}


class MarketSimulator:
    """Deterministic-seed, regime-switching correlated market path generator."""

    def __init__(self, assets: tuple[Asset, ...], seed: int = 42, num_days: int = 504) -> None:
        self.assets = assets
        self.seed = seed
        self.num_days = num_days
        self.rng = np.random.default_rng(seed)
        self._corr = self._build_correlation_matrix(assets)
        self._chol = np.linalg.cholesky(self._corr)

    @staticmethod
    def _build_correlation_matrix(assets: tuple[Asset, ...]) -> np.ndarray:
        n = len(assets)
        corr = np.eye(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                ci, cj = assets[i].asset_class, assets[j].asset_class
                if ci == AssetClass.CASH or cj == AssetClass.CASH:
                    val = 0.05
                elif ci == cj == AssetClass.EQUITY:
                    val = 0.72
                elif ci == cj and ci in (AssetClass.SOVEREIGN_BOND, AssetClass.IG_BOND):
                    val = 0.65
                elif {ci, cj} == {AssetClass.SOVEREIGN_BOND, AssetClass.IG_BOND}:
                    val = 0.50
                elif {ci, cj} == {AssetClass.EQUITY, AssetClass.HY_BOND}:
                    val = 0.58
                elif {ci, cj} == {AssetClass.EQUITY, AssetClass.SOVEREIGN_BOND}:
                    val = -0.25
                elif AssetClass.ALTERNATIVE in (ci, cj):
                    val = 0.12
                else:
                    val = 0.25
                corr[i, j] = corr[j, i] = val
        # Ensure strict positive definiteness
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-4)
        pd_corr = (eigvecs * eigvals) @ eigvecs.T
        diag = np.sqrt(np.diag(pd_corr))
        return pd_corr / np.outer(diag, diag)

    def generate_ticks(self, stress_window: tuple[int, int] | None = None) -> list[MarketTick]:
        """Generate daily ticks for `num_days` with optional forced stress window."""
        n = len(self.assets)
        prices = np.array([a.initial_price for a in self.assets], dtype=np.float64)
        ratings = {a.asset_id: a.initial_rating for a in self.assets}
        regime_idx = 0  # Start in BULL_LOW_VOL

        base_mu = np.array([a.base_annual_return for a in self.assets], dtype=np.float64)
        base_vol = np.array([a.base_annual_vol for a in self.assets], dtype=np.float64)
        dt = 1.0 / 252.0

        # Schedule realistic mid-horizon credit rating downgrades for stress-testing
        downgrade_day_1 = max(10, int(self.num_days * 0.35))
        downgrade_day_2 = max(20, int(self.num_days * 0.65))

        ticks: list[MarketTick] = []
        for day in range(self.num_days):
            if stress_window is not None and stress_window[0] <= day <= stress_window[1]:
                regime_idx = 2  # Forced CREDIT_STRESS window
            elif day > 0:
                probs = _TRANSITION_MATRIX[regime_idx]
                regime_idx = int(self.rng.choice(4, p=probs))

            regime = _REGIME_ORDER[regime_idx]
            params = _REGIME_PARAMS[regime]

            # Apply mid-horizon credit rating migrations (realistic credit events)
            if day == downgrade_day_1 and "CORP_A_TECH" in ratings:
                # A -> BBB downgrade
                ratings["CORP_A_TECH"] = CreditRating.BBB
            if day == downgrade_day_2 and "CORP_BBB_HLTH" in ratings:
                # Fallen angel: BBB -> BB downgrade! Forces IG-only mandates to remediate!
                ratings["CORP_BBB_HLTH"] = CreditRating.BB

            if day > 0:
                mu = base_mu.copy()
                for idx, asset in enumerate(self.assets):
                    if asset.asset_class == AssetClass.EQUITY:
                        mu[idx] += params["eq_drift_shift"]
                    elif asset.asset_class == AssetClass.HY_BOND:
                        mu[idx] += params["hy_drift_shift"]
                    elif asset.asset_class == AssetClass.IG_BOND:
                        mu[idx] += params["ig_drift_shift"]
                    elif asset.asset_class == AssetClass.SOVEREIGN_BOND:
                        mu[idx] += params["sov_drift_shift"]

                vol = base_vol * params["vol_mult"]
                z = self.rng.standard_normal(n)
                # Fat-tail Student-t scaling during stress regimes
                if regime == MarketRegime.CREDIT_STRESS:
                    tail_scale = np.sqrt(5.0 / self.rng.chisquare(5.0))
                    z = z * min(tail_scale, 2.2)

                corr_z = self._chol @ z
                log_ret = (mu - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * corr_z
                # Extra shock on fallen-angel downgrade day
                if day == downgrade_day_2:
                    for idx, asset in enumerate(self.assets):
                        if asset.asset_id == "CORP_BBB_HLTH":
                            log_ret[idx] -= 0.045
                prices = np.maximum(prices * np.exp(log_ret), 1.0)

            price_map = {a.asset_id: float(round(prices[i], 6)) for i, a in enumerate(self.assets)}
            adv_map = {
                a.asset_id: float(a.adv_notional * params["adv_mult"]) for a in self.assets
            }
            spread_map = {
                a.asset_id: float(a.base_bid_ask_bps * params["spread_mult"]) for a in self.assets
            }
            coupon_map = {
                a.asset_id: (
                    float(price_map[a.asset_id] * a.annual_coupon_rate / 252.0)
                    if day > 0 and a.annual_coupon_rate > 0.0
                    else 0.0
                )
                for a in self.assets
            }

            ticks.append(
                MarketTick(
                    day=day,
                    regime=regime,
                    prices=price_map,
                    ratings=dict(ratings),
                    adv_notional=adv_map,
                    bid_ask_bps=spread_map,
                    coupon_per_unit=coupon_map,
                )
            )

        return ticks
