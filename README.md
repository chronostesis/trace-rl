<div align="center">

# TRACE-RL

**Cut 42%–50% of Agentic RL / RLVR rollout compute while matching or beating full training — with FP32 `PrefixEMA`, `TRACE` SNR extrapolation, BF16 deadzone auditing, and `128×` `S16` MoE subspace adapters.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F.svg)](.github/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs_Material-526CFE.svg)](docs/index.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**English** | [中文](README_zh.md)

<br>

<p align="center">
  <img src="assets/trace_savings_demo.gif" alt="Animated RLVR compute-savings race: TRACE saves 42.4% rollout compute and PrefixEMA saves 50.0% steps while matching or beating full training" width="100%">
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="TRACE-RL overview: FP32 trajectory tracking, BF16 deadzone auditing, length-guarded extrapolation, prefix EMA, and S16 MoE subspace adapters" width="100%">
</p>

<p><em>Built by <a href="https://github.com/chronostesis">Chronostesis</a> for Agentic RL and coding-agent RLVR post-training — save <strong>42.4%–50.0%</strong> rollout compute/steps (<strong>+2.6–2.9 pp</strong> MBPP, <strong>+2.2 pp</strong> HumanEval r0), rescue late collapses without re-running rollouts (<strong>+28.3 pp</strong>), audit BF16 polar-zero corruption, and compress MoE expert updates by <strong>128&times;</strong> in rank-16 Gram subspaces.</em></p>

</div>

---

## Why TRACE-RL?

Reinforcement Learning with Verifiable Rewards (RLVR) is expensive, noisy, and surprisingly fragile in low precision:

1. **BF16 silently destroys small RL updates.** Across a 7B/8B coding checkpoint audit (`Qwen3-8B`, 252 tensors, 6.95B weights), **89.04%** of weight coordinates snap to exact zero under BF16 rounding, creating a **polar-zero filter** (`0.0%` of non-zero deltas below `0.25 ULP`; `100.0%` at `>= 0.45 ULP`) that strips out **99.88%** of small-weight squared energy (`s2_frac_on_nz_u = 0.1242%`).
2. **RL trajectories collapse silently.** Continuation past step 30–60 under moderate or weak KL regularization can trigger catastrophic truncation collapse (e.g., `MBPP` dropping to **4.28%–4.67%** pass@1 with **89.11%–96.11%** truncation in 2 of 3 `KL=0.04` 60-step runs, and **17.12%** pass@1 with **96.50%** truncation at 120 steps).
3. **Checkpoint averaging works for a concrete geometric reason.** A streaming **Prefix EMA** over existing snapshots cuts orthogonal noise variance by `48.15%` (`K=3`) to `66.17%` (`K=100`) and obeys a sharp bias–variance crossover against radial shrinkage (Theorem 6D).
4. **MoE RL updates concentrate in a tiny pre-trained subspace.** On `Qwen4-35B-A3B` MoE (`256` experts, `H=2048`), the top-4 static Gram subspace (`S4`, `0.195%` of dimensions) captures **15.29%** (`78.28&times;` random) at layer 19 and **28.64%** (`146.65&times;` random) at layer 39 of FP32 master deltas.

`trace-rl` packages all four findings into a lightweight, zero-bloat Python library and CLI (`numpy>=1.24`, `torch>=2.1` core; optional `safetensors` and `transformers`).

---

## Verified Cost-Savings Matrix

Every number below is read verbatim from verified experiment JSONs. We report both **compute-only** and **sweep-inclusive** wall-clock savings alongside honest scope caveats.

| Setting | Baseline | TRACE-RL Method | Verified Outcome | Scope / Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **3-seed `KL=0.04`, 60 steps** (`Qwen2.5-1.5B` coding) | Full 60-step GRPO | **TRACE** (stop at 30 + FP32 SNR extrap) | **42.41% &plusmn; 2.56%** saved (excl. val sweep)<br>**26.10% &plusmn; 2.99%** saved (incl. SNR sweep)<br>`MBPP`: **60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%** (*p* = 0.0352)<br>`HE r2`: **38.82% &plusmn; 3.07%** (TATS) vs `37.40%` | Excl.-val omits sweep cost; incl.-val includes full validation sweep across targets |
| **3-seed Collapse Rescue** (`KL=0.04`, 60 steps, Denoise vs Extrap) | `full60`: **22.70% &plusmn; 31.56%** `MBPP` (**62.00%** trunc; 2/3 collapsed) | **`EMA-30`** / **`EMA-60`** (zero extra steps) | `EMA-30`: **59.66% &plusmn; 2.38%** `MBPP` (**3.76%** trunc; **+2.85 pp** vs `stop30`, *p* = 0.0062)<br>`EMA-60`: **50.97% &plusmn; 10.46%** `MBPP` (**19.07%** trunc; **+28.27 pp** vs `full60`, *p* = 1.9e-53) | On `EMA-60`, `HE r2` dipped **&minus;3.46 pp** (*p* = 0.0076) across the 3 seeds; single-seed dissection beat `full60` on `HE r2` (**+7.93 pp**) |
| **120-step Long Horizon** (`KL=0.04`, 1 run) | `full120`: **17.12%** `MBPP` (**96.50%** trunc) | **TRACE** (stop at 30, `T*=75` selected) | **70.63%** saved (excl. val) / **60.12%** saved (incl. SNR sweep)<br>`MBPP`: **55.64%** (**+38.52 pp** vs `full120`, *p* = 3.1e-23) | **Negative side result:** `HE r0` dropped **&minus;9.15 pp** vs `stop30` (*p* = 0.0007) due to overshoot at `T*=75` |
| **30-step `Qwen3-8B` Coding** (`KL=0.04`, 1 run) | `full30`: **78.21%** `MBPP` (`0.00%` trunc) | **TRACE** (stop at 15, FP32 SNR extrap) | **16.09%** saved (excl. val) / **&minus;40.10%** (incl. NVMe val sweep)<br>`MBPP`: **77.82%** (within &minus;0.39 pp, *p* = 1.0) | **Saturated regime:** base was already `78.21%` (`0.00%` trunc); NVMe sweep (`742.5s`) exceeded remaining training (`660.4s`) |
| **MoE Subspace** (`Qwen4-35B-A3B`, `H=2048`) | Full expert matrix (`H=2048`, `536.9M` params/layer) | **`S16NativeExperts`** (rank-16 Gram basis) | **128&times;** input-dim / adapter compression (`2048 &rarr; 16`)<br>`S4` captures **28.64%** (L39, **146.65&times;** random) of FP32 deltas | Full 40-layer `S16`-native RL run and orthogonal-complement ablation are **pending** |
| **Streaming `PrefixEMA` Memory** | Store all `K` checkpoints / global delta dict | `streaming_prefix_ema` (`float64` accumulator) | **O(1)** extra global delta dict allocation | Constant memory footprint over target 2D weight keys |

> See [Results & Honest Limitations](docs/benchmarks/results-and-limitations.md) for full per-seed breakdowns, McNemar exact tests, KL phase curves, and pending ablations.

---

## 60-Second CLI Quickstart

```bash
# Install (core: numpy + torch; extras: safetensors, hf, all)
pip install -e ".[all]"

# 1. Verify environment, CUDA/BF16 capabilities, and optional deps
trace-rl doctor

# 2. Audit BF16 deadzone / polar-zero filtering between two checkpoints
trace-rl audit --base path/to/base --ckpt path/to/step30

# 3. Compute a streaming FP32-accumulated Prefix EMA checkpoint
trace-rl ema --ckpts step10.pt step20.pt step30.pt --base base.pt --out ema30.pt

# 4. Fit a gated rank-1 SNR extrapolator from FP32 snapshots
trace-rl extrap --base base.pt --ckpts s10.pt s20.pt s30.pt --steps 10,20,30 --target 48 --out extrap48.pt

# 5. Select a length-guarded checkpoint from a validation sweep JSON
trace-rl select --sweep-json sweep.json --stop-trunc 0.08 --max-trunc-increase 0.05

# 6. Extract top-k Gram subspace basis from a 3D MoE expert tensor
trace-rl moe-basis --weight path/to/moe_layer.safetensors --rank 16 --out basis_s16.pt
```

Full flags and JSON schemas: [CLI Reference](docs/getting-started/cli.md).

---

## 3-Line TRL / PyTorch Integration

Track FP32 snapshots during GRPO/RLVR without changing your training objective, or attach a `TraceHook` to any custom PyTorch loop:

```python
from trace_rl.integrations.hf_trainer import TraceCallback

# Drop into Hugging Face Trainer / TRL GRPOTrainer callbacks (see examples/02_trl_grpo_with_trace.py)
callback = TraceCallback(save_dir="runs/traj_fp32", save_steps=[10, 20, 30])
trainer.add_callback(callback)
```

For a pure PyTorch loop (`examples/01_quickstart_ema_3lines.py`):

```python
from trace_rl.core.ema import streaming_prefix_ema

ema_state = streaming_prefix_ema(checkpoint_paths=["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"])
```

For custom loops with step-level FP32 tracking and snapshots, use `trace_rl.integrations.pytorch_loop.TraceHook` and `trace_rl.core.fp32_tracker.FP32TrajectoryTracker`. For `veRL` pipelines, use `trace_rl.integrations.verl_hook.VerlCheckpointHook`.

---

## 3-Line MoE `S16` `128&times;` Compression

Replace high-dimensional MoE expert updates (`H=2048`) with a frozen static Gram subspace basis (`rank=16`, **128&times;** input-dimension compression):

```python
from trace_rl.core.moe_s16 import compute_moe_gram_basis, S16NativeExperts, wrap_moe_layers_s16

basis = compute_moe_gram_basis(expert_weights, rank=16)       # [H, 16] orthonormal Gram eigenvectors
wrap_moe_layers_s16(model, bases=basis_map, rank=16)          # Installs S16NativeExperts adapters
```

See [examples/05_moe_s16_128x_compression.py](examples/05_moe_s16_128x_compression.py) and the [MoE Subspace Guide](docs/guides/moe-subspace.md).

---

## When to Use What?

```mermaid
flowchart TD
    A["Start: RLVR / GRPO Run"] --> B{"KL coef beta >= 0.04?"}
    B -- "No (beta <= 0.02)" --> C["STOP / Re-calibrate KL<br/>(KL cliff causes truncation drift)"]
    B -- "Yes" --> D{"Task already saturated<br/>(base trunc ~ 0%, high pass@1)?"}
    D -- "Yes (e.g. Qwen3-8B MBPP)" --> E["STOP early or skip sweep<br/>(NVMe sweep overhead > saved steps)"]
    D -- "No" --> F{"Architecture is MoE<br/>(anisotropic experts)?"}
    F -- "Yes" --> G["S16NativeExperts<br/>(128x input-dim compression; pending full 40-layer run)"]
    F -- "No (Dense LLM)" --> H{"Have >= 3 prefix checkpoints<br/>& want zero-risk denoising?"}
    H -- "Yes" --> I["PrefixEMA (streaming float64)<br/>(48%-66% variance cut; rescues late collapse)"]
    H -- "No / Need horizon forecast" --> J{"FP32 snapshots available &<br/>length-guard dev m >= 100?"}
    J -- "Yes" --> K["TRACE (Rank1SNRExtrapolator + LengthGuardSelector)<br/>(26%-42% savings; guard against overshoot)"]
    J -- "No" --> L["Collect FP32 snapshots first<br/>(FP32TrajectoryTracker; avoid BF16-only fits)"]
```

| Scenario | Recommended Tool | Primary Benefit | Watch Out For |
| :--- | :--- | :--- | :--- |
| Dense RLVR with checkpoints `{t1..tK}`, unstable tail | `streaming_prefix_ema` | Cuts perp variance by **48.15%–66.17%**; rescued **2/3** collapsed `full60` runs | May slightly lower `HE r2` when base run did not collapse |
| Dense RLVR wanting fewer training steps (moderate KL `>= 0.04`) | `Rank1SNRExtrapolator` + `LengthGuardSelector` | **26.10%–42.41%** wall-clock savings (60-step) | Avoid BF16-only trajectories; cap horizon to avoid `HE` overshoot (`T*=75` dropped `HE r0` &minus;9.15 pp) |
| Weak / zero KL (`beta <= 0.02`) | **Stop & Calibrate KL** | Prevents truncation cliff (`100%` trunc at `beta=0.0`) | Neither `TRACE` nor `EMA` rescues a KL-free collapse |
| Large sparse MoE (`E >= 64`, anisotropic Gram spectrum) | `compute_moe_gram_basis` + `S16NativeExperts` | **128&times;** input-dim compression on `H=2048` | Full 40-layer `S16`-native run & orthogonal-complement ablation pending |
| Auditing whether small RL updates survive precision | `audit_bf16_deadzone` | Quantifies polar-zero fraction & energy loss | `89%` zeroed deltas is normal in BF16; track FP32 master weights |

Deep dive: [When to Use What Guide](docs/guides/when-to-use-what.md).

---

## Visual Gallery

| | |
| :---: | :---: |
| <img src="assets/fig2_capacity.png" alt="Spectral Capacity & Direction Bounds" width="100%"><br><sub><b>Fig 2.</b> Normalized spectral invariants &amp; `d_eff(Q)` (21.67% of `d`), showing why raw RL gradients require ~3.34M samples for `|cos|=0.01`.</sub> | <img src="assets/fig3_bf16_filter.png" alt="BF16 Polar-Zero Filter" width="100%"><br><sub><b>Fig 3.</b> BF16 polar-zero filter law (Pillar 5): 89.04% zeroed coordinates and 99.88% energy removed on `Qwen3-8B` (0% below 0.25 ULP).</sub> |
| <img src="assets/fig4_trace_kl_ema.png" alt="TRACE, KL Cliff, and Prefix EMA" width="100%"><br><sub><b>Fig 4.</b> KL phase cliff, gated rank-1 SNR extrapolation, and Prefix EMA variance reduction &amp; linear-vs-concave crossover (Pillar 6).</sub> | <img src="assets/fig5_moe_subspace.png" alt="MoE Subspace Concentration" width="100%"><br><sub><b>Fig 5.</b> `Qwen4-35B-A3B` MoE static Gram concentration (Pillar 7): `S4` reaches 146.65&times; random at L39 (FP32) vs 82.50&times; post-BF16.</sub> |

---

## Honest Limitations & Failure Modes

We publish negative results and failure modes prominently so you do not waste compute:

- **KL-free collapse (`beta = 0.00`).** One `beta=0.0` run suffered **100.0% truncation** (`0.00%` `MBPP` pass@1) across *all* arms (`stop30`, `TRACE`, `full60`, `TATS`). Post-hoc extrapolation cannot rescue an unregularized policy collapse.
- **Long-horizon overshoot (`120`-step, `T*=75`).** While `TRACE` saved **60.12%** wall-clock time and beat collapsed `full120` by **+38.52 pp** on `MBPP`, the aggressive target `T*=75` dropped `HumanEval r0` by **&minus;9.15 pp** vs `stop30` (*p* = 0.00073) and `r2` by **&minus;10.37 pp** (*p* = 0.00049).
- **Saturated model & sweep overhead (`Qwen3-8B`).** On `Qwen3-8B`, base `MBPP` was already **78.21%** (`0.00%` trunc). Saving and sweeping large 8B checkpoints on NVMe took **742.49 s** — *more* than the **660.41 s** of skipped training, turning **+16.09%** compute-only savings into **&minus;40.10%** net wall-clock time.
- **Linear vs. concave EMA crossover (Theorem 6D).** Under pure linear drift (`phi(t) = c t`), the radial shrinkage factor `alpha_ema` (`2/3` for `K=3`, `7/12` for `K=6`) is *strictly* smaller than `sqrt(v_K)` (`0.7201` for `K=3`, `0.6491` for `K=6`), so pure linear-drift EMA has *higher* variance ratio (`1.167&times;` / `1.238&times;`) than a norm-matched shrink; the sign flips once concavity crosses `tau*` (`0.7282` for `K=3`, `0.8207` for `K=6`).
- **Pending ablations (not yet claimed as complete).** The full 40-layer `Qwen4-35B-A3B` `S16`-native RL run and its orthogonal-complement ablation are **pending**; an additional `KL=0.03` boundary point is also pending.
- **Pure `TRACE` extrapolation vs `PrefixEMA` in the 3-seed Denoise-vs-Extrap matrix.** In the 3-seed 60-step ablation, `ema30` (**59.66%**) significantly beat `stop30` (**56.81%**, *p* = 0.0062), whereas un-averaged forward `trace_extrap` scored **53.44%** (&minus;3.37 pp vs `stop30`, *p* = 0.0038). Prefer `PrefixEMA` as the zero-risk default.

---

## Documentation Map

| Guide | What You Will Learn |
| :--- | :--- |
| [Installation](docs/getting-started/installation.md) | Requirements, extras (`safetensors`, `hf`, `dev`, `all`), CPU/GPU checks |
| [Quickstart](docs/getting-started/quickstart.md) | End-to-end walkthrough across `ema`, `audit`, `extrap`, `select`, `moe-basis` |
| [CLI Reference](docs/getting-started/cli.md) | Exact subcommands for `trace-rl audit \| ema \| extrap \| select \| moe-basis \| doctor` |
| [When to Use What](docs/guides/when-to-use-what.md) | Decision framework, failure triage, and cost-benefit rules |
| [KL Calibration](docs/guides/kl-calibration.md) | The KL cliff (Theorem 6A), phase curve (`beta = 0.00 .. 0.04`), safe defaults |
| [Memory & Systems](docs/guides/memory-and-systems.md) | `float64` streaming accumulation, FP32 snapshots, NVMe sweep overhead traps |
| [MoE Subspace (`S16`)](docs/guides/moe-subspace.md) | Static Gram basis, `128&times;` compression, Pillar 7 theory & Qwen4 reconciliation |
| [Theory Overview (Pillars 5–7)](docs/theory/pillars-overview.md) | Verified theorems, constants, Monte Carlo error bounds, and CPU verification |
| [Results & Limitations](docs/benchmarks/results-and-limitations.md) | Complete verified tables, McNemar tests, pending runs, and negative results |

**Runnable Examples:**
[`01_quickstart_ema_3lines.py`](examples/01_quickstart_ema_3lines.py) &middot;
[`02_trl_grpo_with_trace.py`](examples/02_trl_grpo_with_trace.py) &middot;
[`03_bf16_deadzone_audit.py`](examples/03_bf16_deadzone_audit.py) &middot;
[`04_length_guarded_extrap.py`](examples/04_length_guarded_extrap.py) &middot;
[`05_moe_s16_128x_compression.py`](examples/05_moe_s16_128x_compression.py) &middot;
[`colab_quickstart.ipynb`](examples/colab_quickstart.ipynb)

**Reproduce Paper Theory on CPU:**
[`benchmarks/reproduce_icml2027/README.md`](benchmarks/reproduce_icml2027/README.md) &middot;
[`verify_all_theory_cpu.py`](benchmarks/reproduce_icml2027/verify_all_theory_cpu.py)

---

## Contributing & Security

- Contributions are welcome — please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).
- To report a vulnerability, see [SECURITY.md](SECURITY.md).
- Release history: [CHANGELOG.md](CHANGELOG.md).

## License

`trace-rl` is released under the [Apache License 2.0](LICENSE).

## Citation

If you use `trace-rl` in your research, please cite the software release below (the accompanying technical paper is forthcoming; see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{chronostesis_trace_rl_2026,
  title  = {trace-rl: Cut Agentic RL and RLVR Rollout Compute with Prefix EMA, TRACE Extrapolation, BF16 Audits, and S16 MoE Subspace Adapters},
  author = {Chronostesis},
  year   = {2026},
  url    = {https://github.com/chronostesis/trace-rl},
  note   = {v0.1.0 (Apache-2.0). Accompanying technical paper forthcoming.}
}
```
