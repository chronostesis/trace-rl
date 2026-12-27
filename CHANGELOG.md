# Changelog

All notable changes to `trace-rl` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-27

### Added
- `trace_rl.core.ema.horizon_aware_prefix_ema`: computes the streaming prefix
  EMA and selects the Theorem 6D regime-optimal operator for the observed
  horizon, returning `(selected_dict, geometry_info)`. In the concave regime
  (`alpha_ema > sqrt((K+1)(2K+1)/(6K^2))`) it applies `apply_norm_matched_ema`
  and sets `geometry_info["selected_operator"] = "norm_matched_ema"`; in the
  linear regime it returns the plain prefix EMA with
  `"selected_operator" = "prefix_ema"`.
- `_theorem_6d_diagnostics` now reports `recommended_operator`
  (`"norm_matched_ema"` in the concave regime, `"prefix_ema"` in the linear
  regime). All existing diagnostic keys are unchanged.
- Exported `horizon_aware_prefix_ema` from `trace_rl.core` and `trace_rl`.
- CPU unit tests for the linear (`prefix_ema`) and concave
  (`norm_matched_ema`) branches, norm preservation, the exact
  `recommended_operator` key, and package exports.

### Changed
- **Unified Horizon Law (3 seeds each, `T = 30 / 60 / 120`, `n = 771` MBPP /
  `n = 492` HE):**
  - `T=30` linear (`alpha = 0.668 ± 0.005`): `PrefixEMA` gains `+2.85 pp` vs
    `stop30` on HE r2 (`p = 0.029`) and `+3.46 pp` vs `norm_matched` on HE r2
    (`p = 0.0015`).
  - `T=60` concave (`alpha = 0.765 ± 0.013 > 0.728`): `ema60 - full60` HE r2
    `+3.86 pp` (`p = 0.00055`); pure variance cut (`+3.25 pp`, `p = 0.0025`)
    ties pure pullback (`+3.25 pp`, `p = 0.0015`, `p = 1`).
  - `T=120` long concave (`alpha = 0.750 ± 0.014 > 0.728`): `NormMatchedEMA`
    eliminates the pullback tax, beating raw `ema120` on HE r0
    `+3.25 pp (17/1, p = 0.000145)` and rescuing `full120` MBPP
    `+5.32 pp (69/28, p = 3.80e-5)` (truncation `8.95% -> 0.52%`, std
    `8.80% -> 2.92%`) with zero OOD tax (`HE r0 +0.00 pp, p = 1`;
    `HE r2 +0.20 pp, p = 1`).
- **5-point KL cliff (`beta in {0.00, 0.01, 0.02, 0.03, 0.04}`):** added the
  `beta = 0.03` boundary point (`14.79%` truncation, `TRACE` `60.70%` MBPP,
  `+6.71 pp` HE r2 vs `full60`, `p = 0.0034`).
- **Complete `Qwen4-35B-A3B` (`56.8B`) `127.0x` causal double dissociation:**
  at `alpha = 50`, `S16` (`0.78%` dims) scores HE `43.8%` vs `orth` (`99.2%`
  dims) `79.7%` (`p = 1.55e-6`) and vs `full` `3.1%` (`+40.6 pp`,
  `p = 2.98e-8`); `full_vs_orth` HE `-76.6 pp` (`p = 3.55e-15`). The
  40/40-layer `S16`-native run (`167.8M` params, `127.0x` compression)
  completed 6/6 RLVR rounds; its final held-out evaluation is queued.
- Refreshed pure-Arial Fig. 5 (`assets/fig5_moe_subspace.png`,
  `docs/assets/fig5_moe_subspace.png`) and updated README/docs for `v0.2.0`.

## [0.1.0] - 2026-12-26

### Added
- `trace_rl.core.fp32_tracker`: `is_target_2d_tensor`, `load_state_dict_any`
  (PyTorch `.pt`/`.pth`, optional `.safetensors`, single-file and sharded
  directories), atomic `save_fp32_snapshot`, and `FP32TrajectoryTracker`.
- `trace_rl.core.ema`: streaming FP32 `streaming_prefix_ema`, FP64 Frobenius
  and Theorem 6D diagnostics `compute_ema_geometry`, `apply_radial_shrinkage`,
  and `apply_norm_matched_ema`.
- `trace_rl.core.snr_gate`: `FitStats` and `Rank1SNRExtrapolator` with exact
  FP64 Gram-SVD `(K x K)` and `ev * R^2` coherence gating supporting both
  extrapolation (`T > T_cut`) and pure rank-1 denoising (`T == T_cut`).
- `trace_rl.core.length_guard`: `LengthGuardSelector` and
  `recommend_dev_size_and_cap`.
- `trace_rl.core.bf16_audit`: analytic `polar_zero_fraction` and streaming FP64
  `audit_bf16_deadzone`.
- `trace_rl.core.moe_s16`: chunked FP32 `compute_moe_gram_basis`,
  `S16NativeExperts`, and `wrap_moe_layers_s16`.
- `trace_rl.eval.stats`: `paired_mcnemar_exact`, `paired_bootstrap_compare`, and
  `aggregate_multiseed`.
- `trace_rl.integrations`: `TraceCallback` (Hugging Face Trainer), `TraceHook`
  (plain PyTorch loop), and `VerlCheckpointHook` (checkpoint directory driver).
- `trace_rl.cli`: `trace-rl` CLI with `audit`, `ema`, `extrap`, `select`,
  `moe-basis`, and `doctor` subcommands.
