# TRACE-RL Documentation

**`trace-rl` v0.1.0** (Apache-2.0, by [Chronostesis](https://github.com/chronostesis)) is a lightweight diagnostic, denoising, extrapolation, and MoE subspace-compression toolkit for **Agentic RL & RLVR** post-training (coding agents, verifiable rewards).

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
| **Streaming Prefix EMA** | `trace_rl.core.ema` | Constant-memory (`float64`) checkpoint averaging that cuts orthogonal noise variance by `48.15%–66.17%` |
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
- **Project links:** [GitHub README](https://github.com/chronostesis/trace-rl/blob/main/README.md) &middot; [中文 README](https://github.com/chronostesis/trace-rl/blob/main/README_zh.md) &middot; [Examples](https://github.com/chronostesis/trace-rl/blob/main/examples/01_quickstart_ema_3lines.py) &middot; [CPU Theory Verification](https://github.com/chronostesis/trace-rl/blob/main/benchmarks/reproduce_icml2027/README.md) &middot; [License](https://github.com/chronostesis/trace-rl/blob/main/LICENSE).

## Core Empirical Snapshot (Verified)

- **3-seed `KL=0.04` 60-step TRACE:** **42.41% &plusmn; 2.56%** saved (excl. validation sweep), **26.10% &plusmn; 2.99%** saved (incl. SNR sweep), `MBPP` **60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%** (*p* = 0.0352).
- **3-seed Denoise vs Extrap (60 steps):** `EMA-30` achieved **59.66% &plusmn; 2.38%** `MBPP` (**+2.85 pp** vs `stop30`, *p* = 0.0062); `EMA-60` rescued 2/3 collapsed `full60` runs (**50.97%** vs **22.70%**, *p* = 1.9e-53).
- **BF16 Polar-Zero Audit (`Qwen3-8B`):** **89.04%** of weight deltas exact zero; **99.88%** of small-weight squared energy removed (`0.0%` below `0.25 ULP`).
- **MoE Gram Concentration (`Qwen4-35B-A3B`):** `S4` (`0.195%` of dims) captures **28.64%** (`146.65x` random) of L39 FP32 master deltas. Full 40-layer `S16`-native run and orthogonal-complement ablation are **pending**.

> Read our [Honest Limitations](benchmarks/results-and-limitations.md#honest-limitations-failure-modes) for KL-free collapse, `T*=75` `HumanEval` overshoot, `Qwen3-8B` saturation/NVMe sweep overhead, and the Theorem 6D linear-vs-concave crossover.
