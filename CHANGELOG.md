# Changelog

All notable changes to `trace-rl` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-28

### Added
- `trace_rl.core.online_ema.OnlineHorizonEMA`: zero-disk-I/O in-memory streaming
  FP32 prefix-EMA accumulator with automatic Theorem 6D crossover selection
  (`prefix_ema` vs `norm_matched_ema`) via `finalize_horizon_aware(...)`.
- `trace_rl.core.adaptive_probe.AdaptiveGroupProbe`: two-stage GRPO rollout
  controller (`g_probe -> g_full`) that skips zero-variance prompts early and
  tracks cumulative rollout savings via `telemetry()`.
- Exported `OnlineHorizonEMA` and `AdaptiveGroupProbe` from `trace_rl.core` and
  `trace_rl`.
- Added `tests/test_online_cost_control.py` (4 new unit tests; **`30/30`** total
  tests passing).
- Added three publication-grade figures (`assets/fig2_dual_geom_isonorm.png`,
  `assets/fig6_moe_causal_controls.png`, and
  `assets/fig7_adaptive_cost_wallclock.png`, synced to `docs/assets/`) plus the
  new Swiss Ivory `1280x640` GitHub cover (`assets/github_cover.png`).

### Changed
- **Direct Real-LLM Exact-FP32 Dual Geometry Iso-Norm Proof (`Qwen2.5-Math-1.5B`):**
  at unit radius `r = 1.0`, directional Fisher curvature spans **`64,333x`**
  (`d_ema = 0.303` vs `d_iso = 4.71e-6`). `d_bf16_rne_err` aligns against the
  RLVR update (`cos = -0.651`, `5,104x` isotropic) and collapses MBPP by
  **`-57.6 pp`** at `r = 2.0` (`1.2%` vs `58.8%`, `p = 2.12e-43`), whereas
  stochastic rounding error `d_bf16_sr_err` is orthogonal unbiased noise
  (`cos = 0.000`, `0.6x` isotropic, `+0.0 pp` at `r = 2.0`, `p = 1`).
- **3-Seed Matched-Budget Precision Attribution & Complete Cost Ledger (`T = 30`, `n = 771` MBPP / `n = 492` HE):**
  `fp32_ema30` achieves the lowest validation KL (`0.103` vs `0.316` for `full60`)
  and NLL (`0.755` vs `1.049`), saving **`46.0%`** end-to-end with snapshots
  (**`49.3%`** zero-I/O online saving); forced `fp32_trace_extrap` trails
  `stop30` on all 3 seeds (`HE r2 -2.4 pp, p = 0.0428`); `BF16-SR` inflates delta
  norm by **`2.00x`** while lowering `EV` to `0.491` and causing `R^2`-only
  ranking inversion (`ev * R^2` restores `0.928 > 0.818 > 0.490`).
- **56.8B `Qwen4-35B-A3B` Norm-Matched MoE Causal Controls (`alpha = 50`, 13/14 arms completed):**
  at matched `||P_S16 Delta||_F`, `S16` (`HE 79.7%`) trails all three independent
  Haar-random `R16` bases (`100.0% / 98.4% / 98.4%`; **`0/37`** combined
  discordant wins, `p <= 4.88e-4`). At matched full-delta norm `||Delta||_F`,
  `orth_norm_to_full` (`78.1%`) outperforms both `full_a50` (`62.5%`, `+15.6 pp`,
  `p = 0.00635`) and `s16_norm_to_full` (`60.9%`, `+17.2 pp`, `p = 0.00342`).
- **Real Wall-Clock Validation — Online Zero-I/O FP32 EMA & the Rollout-to-Wall-Clock Gap (single-seed `Qwen2.5-Math-1.5B`):**
  - `OnlineHorizonEMA` (`online_fp32_ema30`) saves **`49.4%`** of end-to-end
    wall-clock (`11.5s` / `0.8%` EMA overhead vs `full60 = 1530.5s`) while
    scoring `62.6%` MBPP (`+4.3 pp` vs `full60`, `p = 0.0614`), `29.9%` HE r0,
    `32.3%` HE r2, and **`KL = 0.0936`** (**`3.18x` lower** than `full60` `0.2976`).
  - `AdaptiveGroupProbe` (naive serial `g = 2 -> 4`) skips **`70.8%`** of
    prompts (`170/240`), cutting turn-0 rollouts by **`-35.4%`** (`960 -> 620`)
    and turn-1 repair rollouts by **`-36.8%`** (`598 -> 378`) while boosting
    HE r2 (`34.8%` at 30 steps, `+4.3 pp`; `35.4%` at 45 steps, `+4.9 pp`).
    **Systems finding:** measured wall-clock saving drops from `49.4%` to
    **`38.0%`** due to a **`+10.9 s` (`+61.5%`)** serial second-stage launch
    penalty (`skip=8/8`: `17.7 s` vs `skip=7/8`: `28.6 s`). Pair zero-variance
    probing with continuous batching (vLLM/SGLang) or compute-bound large models.
- **Completed 40/40-layer `Qwen4-35B-A3B` `S16`-native held-out evaluation**
  (`n = 43` MBPP val / `n = 64` HE-64, ceiling-limited, all paired `p = 0.5-1.0`,
  no superiority claim): `base 86.0% / 96.9%`, `stop3 83.7% / 96.9%`,
  `s16_trace_3to6 88.4% (2.3% trunc) / 100.0%`, `full6 86.0% (7.0% trunc) / 100.0%`.
  Replaced all stale "queued" notes across README and docs.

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
