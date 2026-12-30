# TRACE-RL Documentation

**`trace-rl` v0.4.0** (Apache-2.0, by [Chronostesis](https://github.com/chronostesis)) is a lightweight diagnostic, denoising, extrapolation, and MoE subspace-compression toolkit for **Agentic RL & RLVR** post-training (coding agents, verifiable rewards).

> **Technical Report (42 pages):** [Download / Read PDF](assets/trace_rl_technical_report_v1.pdf) &middot; [GitHub Repo](https://github.com/chronostesis/trace-rl) &middot; [Release v0.4.0](https://github.com/chronostesis/trace-rl/releases/tag/v0.4.0)

<p align="center">
  <img src="assets/trace_savings_demo.gif" alt="Animated RLVR compute-savings race: TRACE saves 42.4% rollout compute and PrefixEMA saves 50.0% steps while matching or beating full training" width="100%">
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="TRACE-RL Overview" width="100%">
</p>

## What `trace-rl` Provides

| Pillar | Module(s) | Problem Solved |
| :--- | :--- | :--- |
| **FP32 Trajectory Tracking** | `trace_rl.core.fp32_tracker` | Captures clean FP32 snapshots without BF16 deadzone quantization |
| **Streaming Prefix EMA & Unified Horizon Law** | `trace_rl.core.ema` | Constant-memory (`float64`) checkpoint averaging that cuts orthogonal noise variance by `48.15%–66.17%`; `horizon_aware_prefix_ema` selects `PrefixEMA` (linear) or `NormMatchedEMA` (concave) via Theorem 6D |
| **SNR-Gated Rank-1 Extrapolation** | `trace_rl.core.snr_gate` | Gated forward prediction with `R^2` / explained-variance safeguards |
| **Length-Guard Selection** | `trace_rl.core.length_guard` | Prevents truncation collapse when choosing extrapolated checkpoints (`dev m >= 100`) |
| **BF16 Deadzone Auditing** | `trace_rl.core.bf16_audit` | Quantifies polar-zero fraction, ULP buckets, and suppressed small-weight energy |
| **MoE `S16` Subspace Adapters** | `trace_rl.core.moe_s16` | Compresses MoE expert input dimension `128x` (`H=2048 -> rank=16`) via static Gram eigenvectors |
| **Paired Statistical Evaluation** | `trace_rl.eval.stats` | Exact McNemar and bootstrap confidence intervals across paired evaluation records |
| **Framework Integrations** | `trace_rl.integrations.*` | Drop-in `TraceCallback` (HF/TRL), `TraceHook` (PyTorch), and `VerlCheckpointHook` (`veRL`) |

## Quick Navigation

- **New here?** Start with [Installation](getting-started/installation.md), [Quickstart](getting-started/quickstart.md), and the [CLI Reference](getting-started/cli.md).
- **Deciding on a recipe?** Read [When to Use What](guides/when-to-use-what.md), [KL Calibration](guides/kl-calibration.md), and [Memory & Systems](guides/memory-and-systems.md).
- **Working with MoE?** See [MoE Subspace (`S16`)](guides/moe-subspace.md).
- **Looking for proofs & verified numbers?** Jump to [Theory Overview (Pillars 5–7)](theory/pillars-overview.md) and [Results & Honest Limitations](benchmarks/results-and-limitations.md).
- **Project links:** [Technical Report (PDF)](assets/trace_rl_technical_report_v1.pdf) &middot; [GitHub README](https://github.com/chronostesis/trace-rl/blob/main/README.md) &middot; [中文 README](https://github.com/chronostesis/trace-rl/blob/main/README_zh.md) &middot; [Examples](https://github.com/chronostesis/trace-rl/blob/main/examples/01_quickstart_ema_3lines.py) &middot; [CPU Theory Verification](https://github.com/chronostesis/trace-rl/blob/main/benchmarks/reproduce/README.md) &middot; [License](https://github.com/chronostesis/trace-rl/blob/main/LICENSE).

## Core Empirical Snapshot (Verified)

- **3-seed `KL=0.04` 60-step TRACE:** **42.41% &plusmn; 2.56%** saved (excl. validation sweep), **26.10% &plusmn; 2.99%** saved (incl. SNR sweep), `MBPP` **60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%** (*p* = 0.0352).
- **3-seed Denoise vs Extrap (60 steps):** `EMA-30` achieved **59.66% &plusmn; 2.38%** `MBPP` (**+2.85 pp** vs `stop30`, *p* = 0.0062); `EMA-60` rescued 2/3 collapsed `full60` runs (**50.97%** vs **22.70%**, *p* = 1.9e-53).
- **3-seed Unified Horizon Law (`T = 30 / 60 / 120`, `n = 771` MBPP / `n = 492` HE):** `T=30` linear (`alpha = 0.668 &plusmn; 0.005`) favors `PrefixEMA` (`+2.85 pp` vs `stop30` HE r2, *p* = 0.029; `+3.46 pp` vs `norm_matched` HE r2, *p* = 0.0015); `T=60` concave (`alpha = 0.765 &plusmn; 0.013 > 0.728`) gives `ema60 - full60` HE r2 `+3.86 pp` (*p* = 0.00055) with variance cut and pullback tied (*p* = 1); `T=120` long concave (`alpha = 0.750 &plusmn; 0.014 > 0.728`) shows `NormMatchedEMA` beats raw `ema120` HE r0 `+3.25 pp` (`17/1`, *p* = 0.000145) and rescues `full120` MBPP `+5.32 pp` (`69/28`, *p* = 3.80e-5) with zero OOD tax (`HE r0 +0.00 pp`, *p* = 1; `HE r2 +0.20 pp`, *p* = 1).
- **5-point KL cliff (`beta = 0.00 .. 0.04`):** added `beta = 0.03` (`14.79%` truncation, `TRACE` `60.70%` MBPP, `+6.71 pp` HE r2 vs `full60`, *p* = 0.0034).
- **BF16 Polar-Zero Audit (`Qwen3-8B`):** **89.04%** of weight deltas exact zero; **99.88%** of small-weight squared energy removed (`0.0%` below `0.25 ULP`).
- **MoE Gram Concentration & `127.0x` Causal Double Dissociation (`Qwen4-35B-A3B`, `56.8B`):** `S4` (`0.195%` of dims) captures **28.64%** (`146.65x` random) of L39 FP32 master deltas. At `alpha = 50`, `S16` (`0.78%` dims) scores HE **43.8%** vs `orth` (`99.2%` dims) **79.7%** (*p* = 1.55e-6) and vs `full` **3.1%** (`+40.6 pp`, *p* = 2.98e-8); `full_vs_orth` HE `-76.6 pp` (*p* = 3.55e-15). Norm-matched 3&times;Haar-random `R16` controls beat `S16` (`0/37`, *p* <= 4.88e-4), and 40/40-layer `S16`-native held-out eval (`167.8M` params, `127.0x` compression) is complete and ceiling-limited (`s16_trace_3to6 88.4% / 100.0%` vs `full6 86.0% / 100.0%`, *p* = 0.5–1.0).

> Read our [Honest Limitations](benchmarks/results-and-limitations.md#honest-limitations-failure-modes) for KL-free collapse, `T*=75` `HumanEval` overshoot, `Qwen3-8B` saturation/NVMe sweep overhead, and the Theorem 6D linear-vs-concave crossover.
