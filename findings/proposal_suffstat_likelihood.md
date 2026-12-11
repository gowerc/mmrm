# Proposal: per-missingness-pattern sufficient statistics in the mmrm likelihood

## Summary

For non-spatial covariance structures, the mmrm likelihood depends on the data only through
cross-products aggregated by **missingness pattern** (the set of visits each subject has). If these are
precomputed once as TMB `DATA`, the AD tape and every `fn`/`gr`/`he` evaluation cost
O(#patterns · k² · p²) instead of O(N).

A proof of concept that keeps mmrm's parametrisation, objective and optimizer gives the **same
negative log-likelihood, β and `theta_vcov` (to within 1e-10)** as `fit_mmrm()`. It is **about 5.5x faster
at N=200 subjects and about 16x faster at N=1000**, including the AD Hessian.

The motivation was an observation that a ~120-line pure-R implementation of an unstructured MMRM, built on
this idea, was faster than `mmrm::mmrm()` (about 11x at N=1000). The cause turned out to be the algorithm,
not R vs C++, and the same idea fits inside mmrm's existing TMB framework.

## 1. Where the time goes today

Example model: `y ~ bl*visit + group*visit + sex + region + age + us(visit | id)`, 6 visits,
p = 22 fixed effects, 21 θ parameters, about 10% dropout plus 5% sporadic missingness. mmrm 0.3.19,
single core, mean of 5 runs.

| step | N=200 | N=1000 |
|---|---|---|
| `h_mmrm_tmb_data()` | 2 ms | 5 ms |
| `TMB::MakeADFun()` (tape recording) | 53 ms | **246 ms** |
| `optim` L-BFGS-B (~50 fn+gr evaluations) | 34 ms | **191 ms** |
| `he()` for `theta_vcov` | 28 ms | **168 ms** |
| `h_jac_list()` (Satterthwaite) | 4 ms | 16 ms |
| **`mmrm()` total** | **~166 ms** | **~810 ms** |

The three dominant steps are all linear in N because `src/mmrm.cpp` loops over subjects. Each subject
puts a triangular solve of its X block (about k²p operations) and a crossproduct (about kp² operations)
on the tape.

`chol_cache.h` already shares the Cholesky factor between subjects with the same visit pattern, but the
X̃ᵢ = Lᵢ⁻¹Xᵢ work is still taped per subject. The tape is rebuilt on every call to `mmrm()`, and every
gradient or Hessian evaluation replays it in full.

## 2. The idea

For non-spatial structures, Σᵢ depends only on subject i's pattern g. With W_g = Σ_g⁻¹:

```
X'WX         = Σ_g Σ_{j,l} (W_g)_{jl} · C_{g,jl},   C_{g,jl}  = Σ_{i∈g} x_ij x_il'   (p × p)
X'Wy         = Σ_g Σ_{j,l} (W_g)_{jl} · d_{g,jl},   d_{g,jl}  = Σ_{i∈g} x_ij y_il    (p)
y'Wy         = Σ_g Σ_{j,l} (W_g)_{jl} · e_{g,jl},   e_{g,jl}  = Σ_{i∈g} y_ij y_il    (scalar)
Σ_i log|L_i| = Σ_g n_g · log|L_g|
```

C, d and e do not depend on θ. They are computed once with plain doubles in O(N·p²). After that, the
tape contains only O(#patterns · k² · p²) operations, independent of N. The REML and ML expressions are
otherwise identical to those in `src/mmrm.cpp`.

* **Groups** (`us(visit | group / id)`): key patterns by (group, visit set).
* **Weights**: they are data, so they fold into the statistics. Use √(w_ij·w_il) inside C, d and e, plus a
  constant −½·Σ log w in the log-determinant.
* **Covariance structures**: any non-spatial structure works, by reusing `get_covariance_lower_chol()`.
* **Spatial structures**: these have subject-specific distance matrices, so there is no pattern sharing.
  They keep the current path.

## 3. Proof of concept

* `poc_suffstat.cpp`: TMB template (about 80 lines). Same `us` parametrisation as `get_unstructured()`
  and the same objective constants as `src/mmrm.cpp`. Reports `beta` and `beta_vcov`.
* `poc_suffstat.R`: builds the pattern statistics from `h_mmrm_tmb_data()` output, then fits with the same
  start values and L-BFGS-B, and compares with `fit_mmrm()`.
  Usage: `Rscript findings/poc_suffstat.R <n_per_arm>`
* `sim_data.R`: data generator. `bench_breakdown.R`: the timing table in section 1.

| N | REML/ML | patterns | `fit_mmrm()` | PoC (stats + optim + `he`) | PoC without `he` | \|Δ nll\| | max \|Δβ\| | max \|Δ theta_vcov\| |
|---|---|---|---|---|---|---|---|---|
| 200  | REML | 14 | 173 ms | 30 ms | 19 ms | 4e-11 | 3e-10 | 1e-11 |
| 200  | ML   | 14 | 172 ms | 30 ms | 20 ms | 5e-12 | 4e-10 | 2e-11 |
| 1000 | REML | 28 | 840 ms | 51 ms | 34 ms | 4e-10 | 4e-11 | 4e-13 |
| 1000 | ML   | 28 | 815 ms | 51 ms | 35 ms | 3e-11 | 5e-11 | 4e-13 |

The speed-up grows with N, because the remaining cost depends almost only on the number of patterns.
Computing the statistics took 1–7 ms in plain R.

## 4. Suggested integration

1. Add a sufficient-statistics branch to the template, either through a `DATA_INTEGER` switch or as a
   second objective in the DLL. Reuse `get_covariance_lower_chol()` so that all non-spatial structures
   are supported.
2. Have `h_mmrm_tmb_data()` compute the per-(group, pattern) statistics, folding in the weights, when the
   new path is selected.
3. **Choose the path automatically**, and keep the per-subject path as the fallback. Use the new path only
   when the structure is non-spatial and the expected work and memory are smaller, for example
   `n_patterns · p ≪ N` and `p² · Σ_g k_g²` within a memory budget.
4. Report the same quantities the R side uses at arbitrary θ: `beta`, `beta_vcov`, `XtWX_L` and `XtWX_D`.
   These are used by prediction intervals (`h_get_prediction_variance()`) and by
   `simulate(method = "marginal")`.
5. Per-subject quantities (`epsilonTilde`, `diag_cov_inv_sqrt`, used by Pearson and normalised residuals)
   are needed only at the optimum. They could come from one evaluation of the existing template, for
   example through `MakeADFun(type = "Fun")` without taping (not yet verified), or from a small Rcpp
   helper.
6. Everything else is unchanged: the optimizer cascade, convergence checks, `theta_vcov` via `he()`,
   Satterthwaite, Kenward-Roger, empirical covariance, and start values.

## 5. Tradeoffs and risks

* **Many distinct patterns.** Each pattern costs about k²p², against about k²p + kp² per subject today.
  When nearly every subject has its own pattern (many visits with scattered missingness), the new path can
  be slower. Hence the automatic switch.
* **Memory.** C takes p²·Σ_g k_g² doubles. That is negligible for p ≈ 20 and k ≈ 6, but can reach
  gigabytes for p ≈ 100, k ≈ 12 and hundreds of patterns. Storing only the symmetric half and having the
  switch check memory both help.
* **Numerics.**
  * X'WX is formed as a weighted sum with sign-indefinite weights rather than as X̃'X̃, so it is not
    positive semi-definite by construction.
  * In ML, `y'Wy − b'β` replaces ε̃'ε̃, which can cancel badly when the mean of y is large relative to its
    spread.
  * Centring y and the columns of X before building the statistics reduces both problems.
  * Results matched to about 1e-10 here. On nearly singular fits, the optimizer path may still differ, so
    convergence outcomes should be compared on hard cases, not only on well-conditioned data.
* **Two code paths.** The per-subject template must remain for spatial structures. Template changes then
  have to be mirrored, and tests should check that the two paths agree.
* **Internal objects.** The contents of `fit$tmb_object` and `fit$tmb_data` would differ on the new path.
  This could affect code that reads them outside the documented API.
* **Small data.** At N ≈ 100–200 a single fit gains only a fraction of a second. The main beneficiaries
  are repeated fits: bootstrap, multiple imputation, jackknife, simulation studies and large trials.

## 6. A related small improvement (independent of the above)

`he()` accounts for about 20% of a fit. `disable_theta_vcov = TRUE` already exists, but it is rejected
whenever `nlminb` is in the optimizer list, which is the default. With
`optimizer = c("L-BFGS-B", "BFGS", "CG")` an N=1000 fit drops from about 810 ms to 450 ms. Documenting this
better would help users who don't need `theta_vcov`.
