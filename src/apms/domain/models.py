"""Core typed domain models and immutable inter-agent message contracts."""

from __future__ import annotations

from enum import Enum, IntEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AssetClass(str, Enum):
    CASH = "CASH"
    SOVEREIGN_BOND = "SOVEREIGN_BOND"
    IG_BOND = "IG_BOND"
    HY_BOND = "HY_BOND"
    EQUITY = "EQUITY"
    ALTERNATIVE = "ALTERNATIVE"


class CreditRating(IntEnum):
    """Ordered credit quality scale; higher integer = higher creditworthiness."""

    D = 0
    CCC = 1
    B = 2
    BB = 3
    BBB = 4
    A = 5
    AA = 6
    AAA = 7
    NR = 99  # Equities / Commodities without credit rating (gated by AssetClass)


class Sector(str, Enum):
    SOVEREIGN = "SOVEREIGN"
    FINANCIALS = "FINANCIALS"
    TECHNOLOGY = "TECHNOLOGY"
    HEALTHCARE = "HEALTHCARE"
    ENERGY_FOSSIL = "ENERGY_FOSSIL"
    TOBACCO_GAMING = "TOBACCO_GAMING"
    INFRASTRUCTURE = "INFRASTRUCTURE"
    GOLD_COMMODITY = "GOLD_COMMODITY"
    CASH_EQUIVALENT = "CASH_EQUIVALENT"
    BROAD_MARKET = "BROAD_MARKET"


class RiskTier(str, Enum):
    ULTRA_CONSERVATIVE = "ULTRA_CONSERVATIVE"
    CONSERVATIVE = "CONSERVATIVE"
    BALANCED = "BALANCED"
    GROWTH = "GROWTH"
    AGGRESSIVE = "AGGRESSIVE"


class MarketRegime(str, Enum):
    BULL_LOW_VOL = "BULL_LOW_VOL"
    SIDEWAYS_HIGH_RATE = "SIDEWAYS_HIGH_RATE"
    CREDIT_STRESS = "CREDIT_STRESS"
    RECOVERY = "RECOVERY"


class TradeSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Asset(BaseModel):
    model_config = ConfigDict(frozen=True)

    asset_id: str
    symbol: str
    name: str
    asset_class: AssetClass
    sector: Sector
    initial_rating: CreditRating
    duration_years: float = Field(ge=0.0)
    annual_coupon_rate: float = Field(ge=0.0)
    adv_notional: float = Field(gt=0.0)
    base_bid_ask_bps: float = Field(ge=0.0)
    is_esg_eligible: bool
    initial_price: float = Field(gt=0.0)
    base_annual_return: float
    base_annual_vol: float = Field(ge=0.0)


class MarketTick(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int = Field(ge=0)
    regime: MarketRegime
    prices: dict[str, float]
    ratings: dict[str, CreditRating]
    adv_notional: dict[str, float]
    bid_ask_bps: dict[str, float]
    coupon_per_unit: dict[str, float]


class MarketSignalSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int
    regime: MarketRegime
    asset_ids: tuple[str, ...]
    expected_annual_returns: tuple[float, ...]
    covariance_matrix: tuple[tuple[float, ...], ...]
    stress_score: float = Field(ge=0.0, le=1.0)


class ClientIPS(BaseModel):
    """Investment Policy Statement defining hard suitability & compliance bounds."""

    model_config = ConfigDict(frozen=True)

    account_id: str
    client_name: str
    archetype: str
    risk_tier: RiskTier
    risk_aversion_lambda: float = Field(gt=0.0)
    max_annual_volatility: float = Field(gt=0.0)
    min_credit_rating: CreditRating
    prohibited_sectors: frozenset[Sector] = frozenset()
    prohibited_assets: frozenset[str] = frozenset()
    esg_only: bool = False
    asset_class_bounds: dict[AssetClass, tuple[float, float]]
    max_single_asset_weight: float = Field(gt=0.0, le=1.0)
    max_sector_weight: float = Field(gt=0.0, le=1.0)
    min_cash_weight: float = Field(ge=0.0, le=1.0)
    max_duration_years: float = Field(ge=0.0)
    max_daily_turnover: float = Field(gt=0.0, le=2.0)
    max_adv_participation: float = Field(gt=0.0, le=0.25)
    rebalance_drift_threshold: float = Field(ge=0.0, le=0.5)


class MandateEnvelope(BaseModel):
    """Computed feasible optimization boundary for an account at a point in time."""

    model_config = ConfigDict(frozen=True)

    day: int
    account_id: str
    asset_ids: tuple[str, ...]
    lower_bounds: tuple[float, ...]
    upper_bounds: tuple[float, ...]
    eligible_mask: tuple[bool, ...]
    effective_min_cash_weight: float
    in_passive_breach: bool
    passive_breach_reasons: tuple[str, ...] = ()
    needs_rebalance: bool


class PortfolioState(BaseModel):
    """Mutable operational ledger state for a single client account."""

    account_id: str
    cash: float = Field(ge=0.0)
    holdings: dict[str, float] = Field(default_factory=dict)
    pending_redemption: float = Field(default=0.0, ge=0.0)
    cumulative_fees: float = Field(default=0.0, ge=0.0)
    cumulative_coupons: float = Field(default=0.0, ge=0.0)
    high_water_mark: float = Field(default=0.0, ge=0.0)
    settled_idempotency_keys: set[str] = Field(default_factory=set)

    def nav(self, prices: dict[str, float]) -> float:
        holdings_val = sum(
            qty * prices[aid] for aid, qty in self.holdings.items() if qty > 0.0
        )
        return self.cash + holdings_val

    def weights(self, prices: dict[str, float], asset_ids: tuple[str, ...]) -> dict[str, float]:
        total = self.nav(prices)
        if total <= 0.0:
            return {aid: 0.0 for aid in asset_ids}
        return {
            aid: (self.holdings.get(aid, 0.0) * prices[aid]) / total for aid in asset_ids
        }


class TradeOrder(BaseModel):
    model_config = ConfigDict(frozen=True)

    order_id: str
    idempotency_key: str
    day: int
    account_id: str
    asset_id: str
    side: TradeSide
    quantity: float = Field(gt=0.0)
    reference_price: float = Field(gt=0.0)
    estimated_notional: float = Field(gt=0.0)
    source_agent: str
    reason: str
    is_remediation: bool = False


class TradeProposalBatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    batch_id: str
    day: int
    account_id: str
    target_weights: dict[str, float]
    orders: tuple[TradeOrder, ...]
    expected_return: float
    expected_volatility: float
    solver_status: str
    is_remediation: bool = False


class ComplianceViolation(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule_id: str
    severity: Literal["HARD_REJECT", "PASSIVE_BREACH"]
    description: str
    metric_value: float
    limit_value: float


class ComplianceDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    approved: bool
    batch_id: str
    day: int
    account_id: str
    violations: tuple[ComplianceViolation, ...]
    checks_evaluated: int
    latency_ms: float


class ExecutionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    order_id: str
    idempotency_key: str
    status: Literal["FILLED", "REJECTED_DUPLICATE", "REJECTED_INSUFFICIENT_FUNDS"]
    executed_qty: float
    execution_price: float
    transaction_cost: float
    cash_delta: float


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int
    account_id: str
    agent: str
    event_type: str
    detail: str


class AccountDayMetrics(BaseModel):
    model_config = ConfigDict(frozen=True)

    day: int
    account_id: str
    nav: float
    cash: float
    ex_ante_vol: float
    duration_years: float
    passive_breach_detected: bool
    active_breach_blocked: int
    end_of_day_compliant: bool
    trades_executed: int
    turnover: float


class SimulationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    num_accounts: int
    num_days: int
    total_account_days: int
    total_orders_proposed: int
    total_orders_executed: int
    total_compliance_checks: int
    active_compliance_breaches_executed: int
    end_of_day_compliance_breaches: int
    unsuitable_trades_executed: int
    adversarial_proposals_injected: int
    adversarial_proposals_blocked: int
    passive_breaches_remediated: int
    nav_conservation_max_error: float
    duplicate_orders_blocked: int
    mean_annualized_return: float
    mean_sharpe_ratio: float
    worst_max_drawdown: float
    p50_cycle_latency_ms: float
    p95_cycle_latency_ms: float
    p99_cycle_latency_ms: float
    total_runtime_seconds: float
    account_summaries: list[dict[str, float | str | int | bool]]
