# KL Calibration & the KL Cliff

Empirical RLVR phase transitions show a sharp boundary between stable and collapsing policies controlled by the KL penalty coefficient `beta`.

<p align="center">
  <img src="../assets/fig4_trace_kl_ema.png" alt="KL cliff, TRACE extrapolation, and Prefix EMA" width="100%">
</p>

## Observed KL Phase Curve (`Qwen2.5-1.5B` Coding, 60 Steps)

Values read verbatim from `cycle5_aggregate_2026-12-25.json` and `cycle6_trace_kl03_2026-12-26/summary.json`:

| `beta` | `val_stop30_trunc` | `stop30` MBPP (trunc) | `TRACE` MBPP (trunc) | `full60` MBPP (trunc) | `TRACE` HE r0 / r2 | `TATS` HE r2 (rescued) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.00`** *(run A)* | — | 52.14% (3.50%) | 44.75% (3.50%) | 58.37% (0.00%) | 39.63% / 42.68% | — |
| **`0.00`** *(run B)* | **100.00%** | **0.00% (100.00%)** | **0.00% (100.00%)** | **0.00% (100.00%)** | 25.61% / 26.83% | 26.83% (2) |
| **`0.01`** | 53.49% | 59.53% (21.01%) | 58.75% (30.74%) | 58.37% (15.18%) | 28.05% / 30.49% | 35.37% (12) |
| **`0.02`** | 58.14% | 50.97% (29.18%) | 54.86% (37.74%) | 47.47% (38.13%) | 34.76% / 35.98% | 36.59% (3) |
| **`0.03`** | 48.84% | 59.92% (14.79%) | **60.70%** (7.00%) | 59.92% (5.84%) | 26.83% / 33.54% | 33.54% (11) |
| **`0.04`** *(seed 1)* | 37.21% | 63.04% (0.78%) | 62.65% (0.39%) | 56.42% (0.00%) | 35.98% / 44.51% | 42.07% (10) |

**Completed 5-point curve (`beta = 0.00 .. 0.04`).** The `beta = 0.03` boundary point shows `14.79%` stop30 truncation, `TRACE` `60.70%` MBPP, and `+6.71 pp` HE r2 vs `full60` (`12` vs `1`, *p* = `0.0034`); `full60` vs `stop30` hurt HE r0 (`-3.66 pp`, *p* = `0.03125`) and HE r2 (`-7.32 pp`, *p* = `0.001831`).

## Theorem 6A: Fitted KL Cliff Model

From `verify_pillar6_2026-12-25.json`:

- Power-law fit parameters: `a_fit = 0.00646`, `b_fit = 1.3578`, **`beta_crit = 0.00475`**, `MSE = 0.010819`.
- Observed points `(beta, MBPP truncation)`: `(0.01, 0.2101)`, `(0.02, 0.2918)`, `(0.04, 0.0078)`.
- Fitted points: `0.2382`, `0.1503`, `0.1158`.
- **Important nuance:** Even at `beta = 0.04`, the **120-step** run collapsed by step 120 (`full120_trunc_kl04 = 96.50%`), and 2 of 3 **60-step** Denoise-vs-Extrap runs collapsed (`89.11%` and `96.11%` trunc). So `beta = 0.04` is a *necessary* baseline safeguard, not a permanent guarantee against long-horizon drift.

## Practical Recommendations

1. **Never run `beta = 0.00` without an external length guard.** Collapse can reach `100.0%` truncation before step 30, where no post-hoc method can recover.
2. **Default to `beta = 0.04` for 30–60 step coding RLVR** and monitor validation truncation rate (`val_stop30_trunc`).
3. **Note on `KL = 0.03` (completed boundary point):** `stop30` truncation is `14.79%` (still elevated), while `TRACE` reaches `60.70%` MBPP (`7.00%` trunc) and beats `full60` on HE r2 by `+6.71 pp` (`p = 0.0034`). Treat `beta = 0.03` as a usable boundary, not the default; keep `beta >= 0.04` for new runs.
4. **Use `TATS` switching for multi-turn repair:** On `KL = 0.01`, `TATS` rescued **12** tasks vs **4** for static SNR extrapolation (`HE r2`: **35.37%** vs **30.49%**). Across the 3-seed `KL=0.04` runs, `TATS` reduced `HE r2` std from **5.11%** to **3.07%** (**39.98%** std reduction, Theorem 6C).
