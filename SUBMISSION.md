**Submission Header:** Problem 5 – Autonomous Portfolio Management System  
**Candidate Name:** [Full Name]  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** [URL]  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

### 1. Problem Definition
Institutional wealth platforms must continuously manage heterogeneous client mandates across market regimes, credit migrations, and cashflow shocks with zero compliance breaches or unsuitable trades. We engineer a multi-agent system managing **50 distinct client accounts** over **504 trading days (2 years = 25,200 account-days)**.

### 2. Solution Approach with Use Case
**User Workflow:**
1. Operators run one command (`uv run apms run --accounts 50 --days 504 --adversarial`) to initialize 50 distinct client IPS mandates across 5 risk tiers and 6 institutional archetypes.
2. Daily market ticks (Markov regime switching, fat-tail shocks, coupons, credit downgrades) and client inflows, redemptions, and IPS tightenings feed the pipeline.
3. Each account is evaluated for suitability, rebalanced via constrained optimization, verified by an independent pre-trade compliance gate, settled atomically, and audited end-of-day.
4. Operators review the Rich terminal scorecard and interactive `output/apms_report.html`.

**Trade-Off Rationale:** We enforce **zero-trust pre-trade rejection** (`ComplianceGuardianAgent` rejecting non-compliant batches pre-settlement) rather than soft optimizer penalties, eliminating boundary leakage under transaction costs.

### 3. User Interface Design
- **Rich Terminal Scorecard (`cli.py`)**: Live invariant table (breaches, adversarial blocks, `p50`/`p95`/`p99` latencies) and risk-tier performance breakdown.
- **Self-Contained HTML Dashboard (`output/apms_report.html`)**: KPI summary cards, SVG AUM trajectory chart, searchable 50-account ledger, and sampled audit trail.

### 4. System Architecture & Technical Approach
Six agents communicate via immutable Pydantic v2 contracts:
- **`MarketRegimeAgent`**: Estimates James-Stein shrunk returns and Ledoit-Wolf-style PD covariance (`0.30*sample + 0.60*prior + 0.10*diag`) over a 63-day rolling window.
- **`ClientMandateAgent`**: Evaluates `ClientIPS` rules (ordered `CreditRating` `IntEnum`, ESG/sector bans, bands, duration/volatility caps, redemptions) to emit `MandateEnvelope` and detect passive breaches.
- **`PortfolioOptimizationAgent`**: Solves a turnover-penalized mean-variance convex QP over $w = [w_{\text{cash}}, w_1, \dots, w_{16}]$:
  $$\min_w \frac{\lambda_i}{2} w_{1:}^\top \hat{\Sigma}_t w_{1:} - \hat{\mu}_t^\top w_{1:} - r_c w_0 + \kappa_{\text{tc}}\sum_{j=1}^{16}\sqrt{(w_j - w_j^{\text{curr}})^2 + \epsilon}$$
  subject to budget, 40 bps interior-padded linear matrices, ex-ante volatility, and turnover constraints using **vectorized SLSQP with exact analytical Jacobians**, backed by min-variance QP and deterministic cash-first safe fallbacks.
- **`ComplianceGuardianAgent`**: Independently simulates exact post-settlement cash, slippage, and holdings across 14 deterministic rules.
- **`ExecutionAgent`**: Executes SELL-first orders atomically with idempotency keys and double-entry NAV accounting.
- **`AdversarialStressAgent`**: Injects 6 red-team attack classes (restricted ESG/sin buys, 45% concentration, 150% leverage, short sales, ADV overload, duplicate replay).

### 5. Invariants, Concurrency & Edge Conditions
**Invariants:** Zero unsuitable/active breaches; exact NAV conservation ($|\text{NAV}_{\text{before}} - \text{NAV}_{\text{after}} - \text{TC}| < 10^{-8}$); `cash >= 0`, `holdings >= 0`; idempotent execution preventing double-allocation.  
**Edge Cases Tested (`tests/`):** Fallen-angel downgrades (`BBB -> BB`), simultaneous cash redemptions + IPS risk-tier downgrades inside forced `CREDIT_STRESS`, Hypothesis property-based NAV conservation, and out-of-sample 60-day crash runs.

### 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.13.14, `numpy 2.5.5`, `scipy 1.18.1`, Windows x86_64; 16-asset universe, 50 accounts × 504 days (seed 42), 1 bps fee + half-spread slippage.
- **Compliance & Integrity:** `0 / 25,200` EOD breaches; `0` unsuitable trades across `20,736` executed orders and `457,075` checks; `5,040 / 5,040` (`100%`) adversarial probes blocked; `2,211` passive breaches remediated same-day; max NAV conservation error `$1.81e-09`.
- **Latency & Runtime:** `p50 = 2.048 ms`, `p95 = 6.551 ms`, `p99 = 7.954 ms`; total runtime **`62.68 s`** (< 180 s SLA).
- **Tier Performance (Mean Sharpe / Worst DD):** Ultra-Conservative `1.476 / -0.55%`, Conservative `1.436 / -1.30%`, Balanced `0.300 / -5.35%`, Growth `-0.090 / -13.01%`, Aggressive `-0.039 / -16.93%`.
- **Automated Tests:** `7 / 7` pytest + Hypothesis suites passing (`99.23 s`), including out-of-sample seed `2026` 60-day forced crash (`0` EOD breaches).

### 7. Trade-Off Analysis & Scalability Limits
Vectorized analytical-Jacobian SLSQP sped up 30-day runs from `166.59 s` to `1.89 s` (`88×`), trading stacked constraint matrix setup for sub-8 ms `p99` latency. At `10×` scale (500 accounts or 100+ assets), single-process Python looping and `O(N^3)` SLSQP become CPU-bound. Remediation: shard accounts across worker actors (optimization is embarrassingly parallel per account), adopt OSQP/Clarabel sparse QP solvers, and share vectorized covariance broadcasts.

### 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Gemini (Antigravity AI assistant) for architecture scaffolding, optimization refactoring, and test authoring.  
**Flawed Logic Diagnosed & Fixed:** Initial AI-generated optimizer targets sat directly on IPS boundaries (e.g., `50.00%` IG bonds) and scaled by **pre-redemption NAV**. Post-trade fees reduced `NAV_after`, pushing weights to `50.02%` (compliance rejection), while redemptions caused post-disbursement single-asset breaches (`UST_SHORT` jumping `24% -> 26.7%`). **Fix:** Enforced a `40 bps` interior polytope margin and normalized target weights by `post_redemption_nav = nav - pending_redemption`, reducing EOD breaches from 54 to 0.
