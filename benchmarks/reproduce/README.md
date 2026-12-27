# Theory Verification & Reproduction Pack (`trace-rl`)

This directory provides self-contained, CPU-only verification scripts for the
theoretical results behind **TRACE** (`trace-rl`). No GPUs, external weights, or
private artifacts are required.

## Quick Start (Pure CPU, < 10s)

```bash
pip install numpy torch
python benchmarks/reproduce/verify_all_theory_cpu.py
```

Expected exit code: `0`, ending with `ALL_THEORY_CHECKS_PASSED`.

## What `verify_all_theory_cpu.py` Checks

| Pillar | Identity / Mechanism | Expected Result |
|---|---|---|
| **Pillar 1** | Brownian rank-1 illusion (Karhunen–Loève top eigenvalue & high-d RW SVD) | `ev1 = 8/pi^2 ≈ 0.8106`, linear projection `4/5 = 0.8000`, MC OLS `R^2 > 0.90` |
| **Pillars 2–3** | Concave drift monotonicity & inverted-U overshoot risk minimization | `alpha* = x / (1 + rho)` strictly beats stopping |
| **Pillar 4** | Isotropic random-probe overlap vs. rank-`r` subspace overlap | `E[cos^2] = 1/d` vs. `1/r` (`~d/r` concentration gain) |
| **Pillar 5** | Bit-exact IEEE-754 BF16 RNE ULP floor, polar half-Cauchy zero law, cubic energy suppression, quadratic sensitivity, subspace dilution | `0.0% < 0.25 ULP`, `100.0% >= 0.45 ULP`, `E_s(rho) ~ (4/(3*pi))*rho^3`, `d*A_u(rho) ~ (4/3)*rho^2` |
| **Pillar 6B** | Bayes-optimal `ev * R^2` coherence gate vs. ungated FP32 and BF16 trajectories | `MSE(gated FP32) < MSE(ungated FP32) < MSE(ungated BF16)` |
| **Pillar 6C** | Exact two-turn switching identity | `P_switch - P_stat == (1 - p0) * (r_switch - r_stat)` to `< 1e-12` |
| **Pillar 6D** | Uniform prefix average (`EMA_K`) variance factor & concavity crossover thresholds | `v_3 = 14/27`, `v_6 = 91/216`, `v_inf = 1/3`; `tau*_3 ≈ 0.7282`, `tau*_6 ≈ 0.8207`, `tau*_100 ≈ 0.9335` |
| **Pillar 7** | Coupled MoE router–expert spectral positive feedback (no LoRA) | Depth gradient `L0 < L19 < L39`, `> 40x` random `S_4` concentration at `H=256`, router co-alignment exceeds static baseline |

## Mapping to `trace-rl` Package Modules

| Paper Section / Component | Package API |
|---|---|
| BF16 quantization audit (Pillar 5) | `trace_rl.core.bf16_audit` (`audit_bf16_deadzone`, `polar_zero_fraction`) |
| FP32 trajectory snapshots | `trace_rl.core.fp32_tracker` (`FP32TrajectoryTracker`, `save_fp32_snapshot`) |
| Prefix EMA & variance geometry (Theorem 6D) | `trace_rl.core.ema` (`streaming_prefix_ema`, `compute_ema_geometry`, `apply_radial_shrinkage`, `apply_norm_matched_ema`) |
| Rank-1 `ev * R^2` SNR gate (Theorem 6B) | `trace_rl.core.snr_gate` (`Rank1SNRExtrapolator`, `FitStats`) |
| Length-guarded selection & cap rule | `trace_rl.core.length_guard` (`LengthGuardSelector`, `recommend_dev_size_and_cap`) |
| MoE `S_16` native subspace wrapper (Pillar 7) | `trace_rl.core.moe_s16` (`compute_moe_gram_basis`, `S16NativeExperts`, `wrap_moe_layers_s16`) |
| Paired statistical inference | `trace_rl.eval.stats` (`paired_mcnemar_exact`, `paired_bootstrap_compare`, `aggregate_multiseed`) |
| Training loop integrations | `trace_rl.integrations` (`TraceCallback`, `TraceHook`, `VerlCheckpointHook`) |

## License

Apache-2.0.
