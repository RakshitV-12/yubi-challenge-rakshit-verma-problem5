**Submission Header:** Problem 5 – Autonomous Portfolio Management System
**Candidate Name:** Rakshit Verma
**Institution & Roll Identifier:** VIT Bhopal | 23BCE10352
**GitHub Repository Link:** https://github.com/RakshitV-12/yubi-challenge-rakshit-verma-problem5
**Target Commit Hash:** 471ef5e5a72350950d7448a5866518e09b5ae495
 
## 1. Problem Definition
Institutional wealth platforms must manage heterogeneous client mandates through market regimes, credit downgrades, liquidity limits and cashflow shocks without a single unsuitable trade or compliance breach. We build a decoupled multi-agent system managing **50 client accounts** over **504 trading days (25,200 account-days)** with zero breaches, exact accounting and adversarial resilience.
 
## 2. Solution Approach with Use Case
**User workflow:**
1. The operator runs `uv run apms run --accounts 50 --days 504 --adversarial`, registering 50 distinct Investment Policy Statements (IPS) across 5 risk tiers and 6 institutional archetypes (ESG/sector bans, rating floors, concentration caps, duration limits, volatility budgets, cash floors).
2. Daily market ticks (Markov regime switching, fat-tail shocks, coupons, downgrades) and client inflows, redemptions and IPS tightenings enter the pipeline.
3. Each account is checked for suitability, rebalanced by constrained optimization (SELL-first), verified by an independent pre-trade compliance gate, settled atomically and audited end-of-day.
4. The operator reviews the terminal scorecard and `output/apms_report.html`.
 
**Key trade-off:** We use **zero-trust pre-trade rejection** (`ComplianceGuardianAgent` rejects non-compliant batches before settlement) instead of soft optimizer penalties. It adds ~0.2 ms per batch, but optimizer bugs cannot bypass suitability gates and boundary leakage under transaction costs is eliminated.
 
## 3. User Interface Design
- **Rich terminal scorecard:** invariant table (breaches, adversarial blocks, p50/p95/p99 latency) and per-tier Sharpe/drawdown.
- **Self-contained HTML dashboard:** KPI cards, SVG AUM trajectory, searchable 50-account ledger, sampled audit trail; plus `output/simulation_metrics.json`.
 
## 4. System Architecture & Technical Approach
Six agents communicate via frozen Pydantic v2 contracts:
- **`MarketRegimeAgent`:** James-Stein shrunk returns and Ledoit-Wolf-style positive-definite covariance (`0.30*sample + 0.60*prior + 0.10*diag`) over a 63-day window.
- **`ClientMandateAgent`:** evaluates IPS rules (ordered `CreditRating` `IntEnum`, `D=0`..`AAA=7`) to emit a `MandateEnvelope` and detect passive breaches.
- **`PortfolioOptimizationAgent`:** turnover-penalized mean-variance QP over $w=[w_{cash},w_1..w_{16}]$:
  $$\min_w \tfrac{\lambda_i}{2}w_{1:}^\top\hat\Sigma_t w_{1:}-\hat\mu_t^\top w_{1:}-r_c w_0+\kappa_{tc}\sum_j\sqrt{(w_j-w_j^{curr})^2+\epsilon}$$
  subject to budget, 40 bps interior-padded linear constraints $Cw+d\ge0$, ex-ante volatility, and turnover/ADV bounds. Vectorized SciPy SLSQP with exact analytical Jacobians; fallbacks are minimum-variance, then cash-first.
- **`ComplianceGuardianAgent`:** independently simulates post-settlement cash, slippage and holdings across 14 deterministic rules.
- **`ExecutionAgent`:** SELL-first atomic settlement, idempotency keys, double-entry NAV accounting.
- **`AdversarialStressAgent`:** six red-team attack classes (restricted buys, 45% concentration, 150% leverage, short sales, ADV overload, duplicate replay).
 
**Market model:** 4-state Markov regime-switching correlated GBM, Student-$t$ shocks, dynamic spread/ADV scaling, credit rating migrations.
 
## 5. Invariants, Concurrency & Edge Conditions
**Invariants:** zero unsuitable trades or active breaches; $cash\ge0$, $qty\ge0$; NAV conservation $|\text{NAV}_{pre}-\text{NAV}_{post}-\text{TC}|<10^{-8}$; idempotent execution prevents double-allocation.
**Tested edge cases (`tests/`):** fallen-angel downgrades (`BBB`→`BB`), simultaneous redemptions and IPS tightening inside forced `CREDIT_STRESS`, Hypothesis property-based NAV conservation, and an out-of-sample 60-day crash (seed 2026).
 
## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.13.14, numpy 2.5.5, scipy 1.18.1, Windows x86_64; 16 assets, 50 accounts × 504 days, seed 42, 1 bps fee + half-spread slippage, 15% ADV cap.
- **Compliance:** `0 / 25,200` EOD breaches; `0` unsuitable trades across `20,736` orders and `457,075` checks; `5,040 / 5,040` adversarial probes blocked; `2,211` passive breaches remediated same-day; max NAV error `$1.81e-09`.
- **Latency:** `p50 = 2.05 ms`, `p95 = 6.55 ms`, `p99 = 7.95 ms` per account-day; total `62.68 s` (<180 s).
- **Tier Sharpe / worst drawdown:** Ultra-Conservative `1.476 / -0.55%`, Conservative `1.436 / -1.30%`, Balanced `0.300 / -5.35%`, Growth `-0.090 / -13.01%`, Aggressive `-0.039 / -16.93%`.
- **Tests:** `7 / 7` pytest + Hypothesis suites pass, including the seed-2026 crash (`0` breaches).
 
## 7. Trade-Off Analysis & Scalability Limits
Analytical Jacobians cut a 30-day run from `166.59 s` to `1.89 s` (88×), at the cost of stacked-matrix setup complexity. A 40 bps interior margin costs ~0.4% cash drag for post-fee boundary safety. At 10× scale (500 accounts or 100+ assets), single-process SLSQP becomes CPU-bound. Remediation: shard accounts across worker processes (read-only shared market snapshot), switch to OSQP/Clarabel sparse solvers, stream audit logs to Parquet.
 
## 8. AI Assistance Audit Log
**Tools:** Gemini (Google Antigravity) for scaffolding, optimizer refactoring and test authoring.
**Flawed logic fixed:** AI-generated optimizer targets sat on IPS boundaries (e.g. `50.00%`) and were sized against *pre-redemption* NAV. Fees and redemptions shrank post-trade NAV, pushing weights to `50.02%` and `UST_SHORT` from `24%` to `26.7%`, causing 54 EOD breaches. Diagnosed from audit logs; fixed with a 40 bps interior margin and sizing on `nav - pending_redemption`, giving `0` breaches.
 
