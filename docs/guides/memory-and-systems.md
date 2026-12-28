# Memory & Systems Engineering

Engineering choices—precision, accumulation strategy, and checkpoint I/O—often determine whether `trace-rl` delivers a net wall-clock win or a slowdown.

## 1. Always Track FP32 Snapshots (Avoid BF16-Only Fits)

<p align="center">
  <img src="../assets/fig3_bf16_filter.png" alt="BF16 Polar-Zero Filter" width="100%">
</p>

On `Qwen3-8B` (`252` tensors, `6,945,767,424` parameters; `qwen3_8b_bf16_audit_2026-12-23.json`):

- **`89.04%`** (`0.890370`) of weight coordinates had exact-zero deltas (`frac_zero_u`).
- **`0.0%`** of non-zero deltas fell below `0.25 ULP`; **`100.0%`** were `>= 0.45 ULP`.
- **`99.88%`** (`0.998758`) of squared base-weight energy sat on the zeroed coordinates; only **`0.1242%`** (`0.001242`) survived on non-zero updates.
- Across 7 coding RLVR runs (`verify_pillar5_2026-12-25.json`), BF16 degraded rank-1 explained variance by **~`12.2–13.0 pp`** compared to FP32 (`~0.81–0.82` BF16 vs `~0.93–0.95` FP32).

Use `trace_rl.core.fp32_tracker.FP32TrajectoryTracker` and `save_fp32_snapshot` to record clean FP32 snapshots of target 2D linear layers (`is_target_2d_tensor`).

## 2. Streaming `float64` Prefix EMA (`O(1)` Delta Allocation)

Loading `K` full checkpoints simultaneously into RAM/VRAM is expensive for 7B–35B models. `trace_rl.core.ema.streaming_prefix_ema` iterates over snapshot paths **one key at a time in `float64`**, allocating **zero global delta dictionaries**.

In the `cycle6_ema60_dissect_s1` geometry report (`196` tensors, `ema_steps = [30, 40, 50, 60]`):

- Accumulation: `"float64 streaming over target_keys; no global delta dict allocation"`
- Measured norms: `||d30|| = 1.0351`, `||d45|| = 1.5774`, `||d60|| = 1.8734`, `||dema60|| = 1.4462` (`alpha_ema60 = 0.7720`)
- Measured cosines: `cos(d60, dema60) = 0.8041`, `cos(d45, dema60) = 0.9198`, `cos(d30, d60) = 0.5648`

`horizon_aware_prefix_ema` reuses the same streaming traversal: it averages the snapshots once, computes the FP64 geometry once, and returns either the plain EMA (linear regime) or a norm-matched rescaling (concave regime). Across 3 seeds at `T=120` (`alpha = 0.750 &plusmn; 0.014 > 0.728`), `NormMatchedEMA` beats raw `ema120` on HE r0 **`+3.25 pp`** (`17/1`, *p* = `0.000145`) and rescues `full120` MBPP **`+5.32 pp`** (`69/28`, *p* = `3.80e-5`) with zero OOD tax (`HE r0 +0.00 pp`, *p* = `1`; `HE r2 +0.20 pp`, *p* = `1`).

## 3. Avoid the NVMe Sweep Overhead Trap

Our `Qwen3-8B` experiment (`cycle6_aggregate_2026-12-26.json`) illustrates an important systems lesson:

| Phase | Wall-Clock Time (`Qwen3-8B`, 30 steps) |
| :--- | :---: |
| Training steps `0 -> 15` | `660.81 s` |
| Training steps `15 -> 30` (skipped) | `660.41 s` |
| Full training (`0 -> 30`) | `1321.23 s` |
| Extrapolation (BF16 / FP32) | `448.64 s` / `447.77 s` |
| **NVMe validation sweep (SNR)** | **`742.49 s`** |
| **Net saving (excl. sweep)** | **`+16.09%`** |
| **Net saving (incl. SNR sweep)** | **`-40.10%`** |

### Rules of Thumb

1. **Keep candidate checkpoints on local RAM disk / fast NVMe** when sweeping 7B+ models, or evaluate fewer target steps.
2. **Do not sweep on short horizons** (`<= 30` steps) unless the model is showing clear accuracy headroom or truncation drift.
3. **Compare with `PrefixEMA` first:** computing a streaming EMA requires **zero** validation sweep across target horizons.

## 4. Surgical MoE Memory Footprint (`Qwen4-35B-A3B`)

In the 3-layer surgical BF16+FP32 master run (`L0, L19, L39`, `1,612,185,600` trainable params across 3&times;80 GB GPUs; `qwen4_surgical_stage2_2026-12-23/summary.json`):

| Device | Allocated (GB) | Reserved (GB) | Peak Allocated (GB) |
| :---: | :---: | :---: | :---: |
| `cuda:0` | `56.24` | `60.22` | `59.24` |
| `cuda:1` | `41.60` | `45.51` | `44.60` |
| `cuda:2` | `12.47` | `16.34` | `15.47` |

Compressing the `H = 2048` input dimension via `S16NativeExperts` (`rank = 16`) targets a **128&times;** nominal reduction in adapter/input-dim update size; the measured 3-layer FP32 compression is **`127.0&times;`** (`6,442,450,944 B -> 50,724,864 B`). The 40/40-layer `S16`-native run (`167.8M` params, `127.0&times;` compression) completed 6/6 RLVR rounds and ceiling-limited held-out evaluation (`s16_trace_3to6` `88.4% / 100.0%` vs `full6` `86.0% / 100.0%`, all paired `p = 0.5-1.0`).

## 5. Online Zero-I/O EMA & the Rollout-to-Wall-Clock Gap

<img src="../assets/fig7_adaptive_cost_wallclock.png" alt="Online FP32 EMA Wall-Clock Saving and Serial 2-Stage Launch Penalty" width="100%">

In a matched single-seed `Qwen2.5-Math-1.5B` coding-agent RLVR run (`full60 = 1530.5 s`):

- **Zero-I/O `OnlineHorizonEMA` (`online_fp32_ema30`):** `11.5 s` (`0.8%`) EMA overhead, **`49.4%`** net wall-clock saving, `62.6%` MBPP (`+4.3 pp` vs `full60`), and **`3.18x` lower KL** (`0.0936` vs `0.2976`).
- **Serial two-stage `AdaptiveGroupProbe` (`g = 2 -> 4`):** skips **`70.8%`** of prompts (`-35.4%` turn-0 / `-36.8%` turn-1 rollouts) and raises `HE r2` to `34.8%` (`35.4%` at 45 steps), **but** incurs a **`+10.9 s` (`+61.5%`)** step-function penalty when even 1 prompt triggers Stage 2 (`skip=8/8`: `17.7 s` vs `skip=7/8`: `28.6 s`; `skip=3/8`: `37.9 s`). Use `AdaptiveGroupProbe` with **continuous batching** (vLLM/SGLang async scheduling) or **compute-bound large models** (`56.8B` MoE) so rollout-count reductions translate into real wall-clock speedups.
