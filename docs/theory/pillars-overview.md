# Theory Overview: Spectral Capacity & Pillars 5–7

Every core feature in `trace-rl` is backed by closed-form theory verified numerically on CPU (see [`benchmarks/reproduce_icml2027/verify_all_theory_cpu.py`](https://github.com/chronostesis/trace-rl/blob/main/benchmarks/reproduce_icml2027/verify_all_theory_cpu.py)).

---

## Spectral Capacity & Direction Bounds

From `direction_bound_spectral_2026-12-23.json` (`196` tensors, `d = 1,310,195,712`, `N = 24` samples):

- Normalized spectral invariant: `A_u_normalized = 2.9945e-11` (**`0.03923&times;`** isotropic `1/d = 7.6324e-10`).
- Effective dimension: `d_eff(Q_u) = 283,920,572` (**`21.67%`** of `d`).
- Fourth-order ratio: `B_u / A_u = 1.0384e-10` (sub-leading concentration holds).
- Measured OLS directional correlation: `|cos| = 3.6392e-6` vs Gaussian null `p95 = 9.4983e-6` (`pass_null_gate = false`).
- Sample complexity (exact normalized `Q_u`, `fs = 1.0`): reaching `|cos| = 0.01` requires **`3,340,601`** samples; reaching `|cos| = 0.1` requires **`345,939,920`** samples. With `fs = ols`, `|cos| = 0.01` requires **`173,728,036`** samples.

<p align="center">
  <img src="../assets/fig2_capacity.png" alt="Spectral Capacity and Direction Bounds" width="100%">
</p>

*(Audit note: legacy unnormalized scripts missed one factor of `1/||u||^2 = 1/10.1103`, which overestimated `A_u` by `10.11&times;`. `trace-rl` uses the exact normalized invariant.)*

---

## Pillar 5: BF16 Polar-Zero Filter (`PILLAR5_VERIFIED`)

From `verify_pillar5_2026-12-25.json` (`alpha_mid = 0.00390625`, `c_bar_harm = 0.721348`):

- Continuous vs Monte Carlo max absolute errors across `rho in [0.05, 16.0]`:
  - `frac0`: **`0.001102`**
  - `Es` (surviving squared weight energy fraction): **`0.000426`**
  - `dAu` (normalized `d * A_u`): **`0.002402`**
- Asymptotic scaling checks at `rho = 0.05`:
  - Cubic `Es` asymptotic ratio: **`0.99701`**
  - Quadratic `dAu` asymptotic ratio: **`0.99717`**
- Polar-zero threshold (exact in BF16 across the entire sweep):
  - `bf16_max_frac_lt_025_ulp = 0.0`
  - `bf16_min_frac_ge_045_ulp = 1.0`

**Theorem 5B (Coding EV Gap & MoE Subspace Loss):**

- Across all 7 coding RLVR runs, FP32 explained variance sits at **`0.9328–0.9487`**, whereas BF16 drops to **`0.8078–0.8219`** — a consistent **`0.1222–0.1299`** gap (`implied_gamma = 0.1493–0.1596`).
- On `Qwen4-35B-A3B` Round 3, `L39` drops from `0.28643` (FP32) to `0.16114` (BF16) (`implied_gamma = 0.7871`); `L19` drops from `0.15289` to `0.13357` (`implied_gamma = 0.1467`).

**Real-Model Point (`Qwen3-8B` Official Audit):** `rel_d = 0.001122`, `rho = 0.3982`, `frac0 = 0.8904`, `Es = 0.001242`, `dAu = 0.02702` (`bf16_ulp_buckets`: `0.0%` below `0.25 ULP`, `100.0%` at `>= 0.45 ULP`).

---

## Pillar 6: KL Cliff, SNR Gate, TATS & Prefix EMA (`PILLAR6_VERIFIED`)

From `verify_pillar6_2026-12-25.json`:

### Theorem 6A — KL Cliff
- Power-law fit: `a_fit = 0.00646`, `b_fit = 1.3578`, **`beta_crit = 0.00475`**, `MSE = 0.010819`.
- Observed `(beta, MBPP trunc)`: `(0.01, 0.2101)`, `(0.02, 0.2918)`, `(0.04, 0.0078)`.
- Long-horizon caveat: `full120_trunc_kl04 = 0.965`.

### Theorem 6B — SNR-Gated Rank-1 Extrapolation (`n_mc = 2000`)
- Normalized MSE (relative to `stop = 1.0`):
  - Ungated BF16: **`2.4929`**
  - Ungated FP32: **`1.7535`**
  - **Gated FP32:** **`1.4981`**
- Mean explained variance / `R^2`: FP32 **`0.9244 / 0.9835`** vs BF16 **`0.8436 / 0.9720`**.

### Theorem 6C — TATS Variance-Reduction Identity
- Maximum algebraic identity error across 6 runs: **`3.47e-17`**.
- 3-seed `KL=0.04` `HumanEval r2` standard deviation dropped from **`0.05114`** (static) to **`0.03069`** (TATS) — a **`39.98%`** reduction.

### Theorem 6D — Prefix EMA Bias–Variance & Concavity Crossover (`20,000` trials)

- **Variance reduction factors** (analytic vs MC max rel err **`0.00583`** across all checks, `all_checks_passed = true`):

| `K` (snapshots) | `v_K` (analytic) | Orthogonal Variance Cut | Linear `alpha_ema` = `(K+1)/(2K)` | Threshold `sqrt(v_K)` | Linear-Drift Variance Ratio | Concavity Crossover `tau* = gamma*T` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`K = 3`** | `0.518519` | **`48.15%`** | `0.666667` (`2/3`) | `0.720082` | `1.166667` | **`0.728171`** |
| **`K = 6`** | `0.421296` | **`57.87%`** | `0.583333` (`7/12`) | `0.649073` | `1.238095` | **`0.820741`** |
| **`K = 100`** | `0.338350` | **`66.17%`** | `0.505000` | `0.581679` | `1.326733` | **`0.933520`** |

- **Empirical linear-drift geometry check** (3-seed EMA mechanism study, `cycle6_aggregate_2026-12-26.json`):
  - Measured 3-point `alpha_ema`: **`0.668 &plusmn; 0.005`** (vs theoretical `2/3 = 0.6667`, deviation `+0.000885`).
  - Measured 6-point `alpha_ema6`: **`0.584 &plusmn; 0.003`** (vs theoretical `7/12 = 0.5833`, deviation `+0.001080`).
  - Measured `T_ema = 20.0265 &plusmn; 0.1489`, `cos(d30, dema3) = 0.7065 &plusmn; 0.0041`.
- **Important crossover:** For `K >= 2`, linear-drift variance ratio `2(2K+1)/(3(K+1))` lies strictly in `(1, 4/3)`. EMA *strictly beats* optimal radial shrinkage once orthogonal noise risk ratio `lambda_perp` is low enough (verified with **0 mismatches** across **3,000 grid points**) or once trajectory concavity crosses `tau*`.
- **Unified Horizon Law (3 seeds at `T = 30 / 60 / 120`, `n = 771` MBPP / `n = 492` HE):** `_theorem_6d_diagnostics` now emits `recommended_operator` (`"prefix_ema"` for linear, `"norm_matched_ema"` for concave). Measured regimes: `T=30` `alpha = 0.668 &plusmn; 0.005` (linear → `PrefixEMA`); `T=60` `alpha = 0.765 &plusmn; 0.013 > 0.728` and `T=120` `alpha = 0.750 &plusmn; 0.014 > 0.728` (concave → at `T=120`, `NormMatchedEMA` beats raw `ema120` HE r0 **`+3.25 pp`** (`17/1`, *p* = `0.000145`) and rescues `full120` MBPP **`+5.32 pp`** (`69/28`, *p* = `3.80e-5`) with zero OOD tax).

---

## Pillar 7: MoE Subspace Concentration (`PILLAR7_VERIFIED`)

From `verify_pillar7_2026-12-25.json`, anisotropy alone reproduces the layerwise concentration hierarchy seen in `Qwen4-35B-A3B`:

- `L0_low_aniso` (`spike_ratio = 1.5`): Round-3 expert `S4 = 0.11667` (`7.5&times;` random), router `S4 = 0.15448`.
- `L19_mid_aniso` (`spike_ratio = 8.0`): Round-3 expert `S4 = 0.78125` (`50.0&times;` random), router `S4 = 0.79008`.
- `L39_high_aniso` (`spike_ratio = 20.0`): Round-3 expert `S4 = 0.93360` (`59.8&times;` random), router `S4 = 0.92021`.
- In all three regimes, the router `S4` alignment surpassed the static baseline (`router_surpassed_static = true`).

The complete `Qwen4-35B-A3B` (`56.8B`) `127.0x` causal double dissociation is reported in the [MoE Subspace (`S16`) Guide](../guides/moe-subspace.md): at `alpha = 50`, `S16` (`0.78%` dims) scores HE `43.8%` vs `orth` (`99.2%` dims) `79.7%` (`p = 1.55e-6`) and vs `full` `3.1%` (`+40.6 pp`, `p = 2.98e-8`). The 40/40-layer `S16`-native run (`167.8M` params, `127.0x` compression) completed 6/6 RLVR rounds; its final held-out evaluation is queued.
