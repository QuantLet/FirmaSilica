# The two-step confidence interval: statement, assumptions and proof

Implemented as `two_step_sup` in `methods.py`. This note separates what is proved from what is only observed in the simulations.

## Setting

A comparison involves K signed errors: those of the reference forecast and of the model in the years compared. Write θ ∈ R^K for their true values, θ̂ for the estimates, and

g(θ) = Σ_k c_k |θ_k|,

with fixed weights c_k (for a mean gain over T years, c_k = 1/T for the reference and −1/T for the model; for the difference between two groups of years the weights are 1/T₁ and −1/T₀ with the corresponding signs). For z, a ∈ R let d(a, z) = |a + z| − |a|.

## Assumptions

- **A1 (estimates).** Z = θ̂ − θ is normal with mean zero and covariance Σ, whatever the value of θ.
- **A2 (replicates).** The deviations Z* used for the quantiles are draws from the same normal law with the same Σ, independent of Z.

**What is exact.** In the Gaussian model with known covariance, A1 and A2 hold and the proposition below is an exact finite-sample statement, for every θ.

**What is approximate in the application.** (i) Normality: each θ̂_k is a weighted total over 12,800 sampled firms, approximately normal by the central limit theorem for stratified sampling without replacement. (ii) Covariance: Σ is not known. It is estimated from the sample by the stratified variance formula with the finite-population correction, and `covariance.py` computes this estimate exactly (it is the covariance of the multiplier replicates, without the noise of a finite number of replicates). The forecasts are fixed functions of data of earlier years, so θ is a fixed characteristic of the finite population. Neither approximation concerns the position of θ relative to zero: they are those of a linear statistic, the same on which the confidence intervals for the signed errors rest. We do not prove the central limit theorem or the consistency of the variance estimate; the simulations on the design examine them.

## Construction

Fix α₁ + α₂ = α (we use 0.01 + 0.04 = 0.05).

1. Let σ_k be the standard deviation of Z*_k and κ the 1 − α₁ quantile of max_k |Z*_k| / σ_k. The band is B = Π_k B_k with B_k = [θ̂_k − κσ_k, θ̂_k + κσ_k].
2. For z ∈ R^K define
   u_B(z) = Σ_k max_{a ∈ B_k} c_k d(a, z_k),  l_B(z) = Σ_k min_{a ∈ B_k} c_k d(a, z_k).
   Let q_U be the 1 − α₂/2 quantile of u_B(Z*) and q_L the α₂/2 quantile of l_B(Z*), with B held fixed.
3. The confidence interval is [g(θ̂) − q_U, g(θ̂) − q_L].

Computation. For fixed z, a ↦ d(a, z) is monotone (non-decreasing if z ≥ 0, non-increasing if z ≤ 0), so both extremes over B_k are attained at its end points. The maximum equals d at the point of B_k closest to zero and the minimum is the smaller of the two end-point values. No grid is needed.

## Proposition

Under A1 and A2, for every θ ∈ R^K,

P( g(θ) ∈ [g(θ̂) − q_U, g(θ̂) − q_L] ) ≥ 1 − α₁ − α₂.

## Proof

Let D = g(θ̂) − g(θ). Because θ̂_k = θ_k + Z_k,

D = Σ_k c_k (|θ_k + Z_k| − |θ_k|) = Σ_k c_k d(θ_k, Z_k) =: h_θ(Z).

The function h_θ depends on the unknown θ but not on the data. Let r_U(θ) be the 1 − α₂/2 quantile and r_L(θ) the α₂/2 quantile of h_θ(Z); by A1 these are fixed numbers, and

P(D > r_U(θ)) ≤ α₂/2,  P(D < r_L(θ)) ≤ α₂/2.  (1)

Let E = {θ ∈ B}. By A1 and A2, max_k |Z_k|/σ_k has the same distribution as max_k |Z*_k|/σ_k, so P(E) ≥ 1 − α₁. (2)

On E, θ_k ∈ B_k for every k, hence for every z ∈ R^K

l_B(z) ≤ h_θ(z) ≤ u_B(z).

The inequality holds pointwise in z, so it holds for the distributions of the three functions evaluated at Z*, which by A2 is independent of B. Quantiles are monotone under pointwise ordering, therefore on E

q_U ≥ r_U(θ) and q_L ≤ r_L(θ).  (3)

The confidence interval fails to cover exactly when D > q_U or D < q_L. By (3), on E this implies D > r_U(θ) or D < r_L(θ). Therefore

P(no coverage) ≤ P(Eᶜ) + P(D > r_U(θ)) + P(D < r_L(θ)) ≤ α₁ + α₂/2 + α₂/2 = α,

by (1) and (2). The bound does not depend on θ. ∎

## Remarks

1. **Why the band has level 99%.** The band is not the confidence statement; it only restricts the values of θ for which the second step must hold. Its error α₁ is paid once, by the union bound in the last line, so α₁ + α₂ = 0.05 exactly accounts for the total. The split 0.01 / 0.04 follows the usual recommendation to spend a small share on the first step (Romano, Shaikh and Wolf 2014 use one tenth; McCloskey 2017). Any split fixed in advance is valid. A wider band (smaller α₁) leaves more signs open; a narrower one leaves less level for the second step.
2. **The randomness of B.** B depends on the data and is correlated with D. The proof does not condition on B: it compares the data-dependent quantiles q_U, q_L with the fixed quantiles r_U(θ), r_L(θ) on the event E.
3. **What "uniform" means here.** In the Gaussian model with known covariance the coverage bound holds for every θ, including θ_k = 0 and θ_k of the order of the standard error. In the application A1 and A2 are approximations whose quality does not depend on θ. A formal statement of asymptotic uniform validity therefore needs only a central limit theorem and consistent variance estimation for the linear totals, uniformly over the class of populations considered; it does not need any condition on the distance of the errors from zero. We do not prove that central limit theorem; it is the standard assumption behind the signed-error confidence intervals of the paper.
4. **Conservative.** The sum of coordinatewise extremes is at least the extreme of the sum, and the union bound is not sharp. The confidence interval is longer than necessary, about twice the percentile confidence interval in our comparisons.
5. **Sign.** If all c_k ≥ 0, g ≥ 0 and the lower limit is truncated at zero without loss of coverage.
6. **A single absolute error** (K = 1, c = 1): mapping the 95% confidence interval [a, b] of the signed error through the absolute value gives {|x| : x ∈ [a, b]}, which contains |θ| whenever [a, b] contains θ. Coverage is at least that of the signed confidence interval, for every θ.
7. **Several comparisons.** For m comparisons examined together, applying the construction at level α/m to each gives joint coverage of at least 1 − α by the union bound. Used for the fifteen alternatives, five models and their ten averages of two (`fifteen_alternatives.csv`).
8. **Other functions.** The same argument applies to any g for which g(θ̂) − g(θ) can be written as h_θ(Z) and bounded over θ ∈ B. For the offsetting index, a ratio of sums of absolute values, we report only the range of the index over a simultaneous 95% band for the components and their sums, which covers the true index with probability of at least 0.95 and is very wide.
9. **The earlier variant** (`two_step_bound`, used in the first report) replaced d(θ_k, z) by s_k z for the coordinates whose sign the band determines. That is the exact deviation only when θ_k + Z_k keeps the sign, so the pointwise ordering in (3) is not guaranteed and the proof above does not cover it. The two give close limits; the tables now use `two_step_sup`.

## What the simulations add

The proposition is exact under normality. The design-based experiment (`mc_design.py`) checks the remaining approximation: repeated stratified samples without replacement from a population rebuilt from the panel, with skewed totals in some years. The multi-year experiment (`mc_calibrated.py`) checks the level and the length under the covariance of the replicates. Their results are in `REPORT.md`; they are evidence on A1 and A2, not part of the proof.

## References

Fang and Santos (2019); Dümbgen (1993); Andrews (2000); Hirano and Porter (2012); Romano, Shaikh and Wolf (2014); McCloskey (2017). Full entries in `references_verified.bib`.
