# Changelog

All notable changes to `trace-rl` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
