"""MarketRegimeAgent: Estimates rolling expected returns, shrunk covariance, and stress regime."""

from __future__ import annotations

from collections import deque

import numpy as np

from apms.domain.models import Asset, MarketRegime, MarketSignalSnapshot, MarketTick


class MarketRegimeAgent:
    """Estimates shrunk expected returns and positive-definite covariance per tick."""

    def __init__(self, assets: tuple[Asset, ...], lookback: int = 63) -> None:
        self.assets = assets
        self.asset_ids = tuple(a.asset_id for a in assets)
        self.lookback = lookback
        self._price_history: deque[np.ndarray] = deque(maxlen=lookback + 1)
        self._prior_mu = np.array([a.base_annual_return for a in assets], dtype=np.float64)
        self._prior_vol = np.array([a.base_annual_vol for a in assets], dtype=np.float64)
        self._prior_cov = self._build_prior_cov(assets)

    @staticmethod
    def _build_prior_cov(assets: tuple[Asset, ...]) -> np.ndarray:
        n = len(assets)
        vols = np.array([max(a.base_annual_vol, 1e-4) for a in assets], dtype=np.float64)
        corr = np.eye(n, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                if assets[i].asset_class == assets[j].asset_class:
                    c = 0.65
                elif assets[i].sector == assets[j].sector:
                    c = 0.45
                else:
                    c = 0.15
                corr[i, j] = corr[j, i] = c
        return np.outer(vols, vols) * corr

    def observe_and_estimate(self, tick: MarketTick) -> MarketSignalSnapshot:
        """Ingest current market tick and emit shrinkage return/covariance estimates."""
        px = np.array([tick.prices[aid] for aid in self.asset_ids], dtype=np.float64)
        self._price_history.append(px)

        if len(self._price_history) < 15:
            mu = self._prior_mu.copy()
            cov = self._prior_cov.copy()
        else:
            hist = np.vstack(self._price_history)
            log_rets = np.diff(np.log(hist), axis=0)
            # Exponentially weighted sample mean and covariance
            m = log_rets.shape[0]
            weights = np.exp(np.linspace(-1.5, 0.0, m))
            weights /= weights.sum()

            sample_mu = (log_rets.T @ weights) * 252.0
            centered = log_rets - (log_rets.T @ weights)
            sample_cov = ((centered * weights[:, None]).T @ centered) * 252.0

            # Shrinkage toward structural prior (prevents chasing noisy short-term spikes)
            mu = 0.75 * self._prior_mu + 0.25 * np.clip(sample_mu, -0.30, 0.35)
            # Ledoit-Wolf-style convex shrinkage toward structural prior + diagonal target
            diag_target = np.diag(np.diag(sample_cov))
            cov = 0.30 * sample_cov + 0.60 * self._prior_cov + 0.10 * diag_target

        # Regime-aware defensive conditioning
        stress_score = {
            MarketRegime.BULL_LOW_VOL: 0.15,
            MarketRegime.SIDEWAYS_HIGH_RATE: 0.40,
            MarketRegime.RECOVERY: 0.45,
            MarketRegime.CREDIT_STRESS: 0.90,
        }[tick.regime]

        # Guarantee strict positive definiteness
        cov = 0.5 * (cov + cov.T) + np.eye(len(self.assets)) * 1e-6

        return MarketSignalSnapshot(
            day=tick.day,
            regime=tick.regime,
            asset_ids=self.asset_ids,
            expected_annual_returns=tuple(float(x) for x in mu),
            covariance_matrix=tuple(tuple(float(v) for v in row) for row in cov),
            stress_score=stress_score,
        )
