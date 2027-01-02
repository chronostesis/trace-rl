<div align="center">

# TRACE-RL

**Cut 42%–50% of Agentic RL / RLVR rollout compute while matching or beating full training — with FP32 `PrefixEMA` / `NormMatchedEMA`, `TRACE` SNR extrapolation, BF16 deadzone auditing, and `S16` MoE subspace adapters (`127.0×` measured compression).**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F.svg)](.github/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs_Material-526CFE.svg)](docs/index.md)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF_(42p)-B31B1B.svg)](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**English** | [中文](README_zh.md) | [Technical Report (PDF)](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf) | [Docs](https://chronostesis.github.io/trace-rl/)

<br>

<p align="center">
  <img src="assets/github_cover.png" alt="TRACE-RL: -46%-50% Agentic RL Cost with FP32 EMA, Dual Geometry, and 127x MoE S16" width="100%">
</p>

<p align="center">
  <img src="assets/trace_savings_demo.gif" alt="Animated RLVR compute-savings race: TRACE saves 42.4% rollout compute and PrefixEMA saves 50.0% steps while matching or beating full training" width="100%">
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="TRACE-RL overview: FP32 trajectory tracking, BF16 deadzone auditing, length-guarded extrapolation, prefix EMA, and S16 MoE subspace adapters" width="100%">
</p>

<p><em>Built by <a href="https://github.com/chronostesis">Chronostesis</a> for Agentic RL and coding-agent RLVR post-training — save <strong>42.4%–50.0%</strong> rollout compute/steps (<strong>+2.6–2.9 pp</strong> MBPP, <strong>+2.2 pp</strong> HumanEval r0), rescue late collapses without re-running rollouts (<strong>+28.3 pp</strong>), audit BF16 polar-zero corruption, and compress MoE expert updates by <strong>127.0&times;</strong> measured (128&times; nominal) in rank-16 Gram subspaces.</em></p>

</div>

---

## What's New in `v0.5.0` — `GramOrth` (Paper 3 on arXiv), 56.82B `Qwen4` Live Online & 3-Paper Unified Program

<p align="center">
  <img src="assets/paper3/fig1_paper3_hero_art.png" alt="Paper 3 Narrative Figure 1: Low-Dimensional Existence Is Not Functional Sufficiency — Low-Rank Illusion, Curvature Trap, and GramOrth Control" width="100%">
</p>

- **New calibration-free MoE RLVR primitive (`trace_rl.gram_orth`, `42/42` unit tests passing incl. `OnlineStopMonitor`):**
  - `compute_weight_gram_basis` — one-time FP64 eigendecomposition of `G_W = sum_e W_e^T W_e` (`2.0 MiB` basis across 16L OLMoE, `0` extra rollouts).
  - `gram_orth_damp_grad` — 6-line row-wise right-acting FP32 damping applied *before* global clipping and BF16 cast (`290 ms/step`, **`0.53%`** of `54.8 s` step time).
  - `OnlineStopMonitor` — zero-rollout FP32 stopping controller combining pure-forward `dev_nll` rebound, KL/truncation safety guards, `zero_var_waste` saturation, and Theorem 6D operator selection (`examples/07_online_stop_monitor_and_gram_orth.py`).
  - **Live 3-seed A6000 validation (`11525–11527`, `Qwen2.5-Math-1.5B`):** fires at exact **Step 18** (`dev_nll_rebound`) on 3/3 seeds before KL explodes, saving **`65.36% ± 0.77%`** real wall-clock compute (incl. monitor overhead) while beating `full60` (`56.68%`), `ema30` (`57.07%`), and `stop30` (`57.98%`) on MBPP (**`58.37% ± 1.03%`**), lowest truncation (**`8.69%`** vs. `24.64% / 27.50%`), and lowest KL (**`0.0534`**, **`7.3×` lower** than `full60`; OOD HE `31.10%` vs. `31.50%`).
  - **Unified Technical Report v2 (PDF):** [`docs/assets/trace_rl_technical_report_v2.pdf`](docs/assets/trace_rl_technical_report_v2.pdf) (synthesizing Papers 1–3 + Cycles 10–13).

```python
from trace_rl import compute_weight_gram_basis, gram_orth_damp_grad

B16 = compute_weight_gram_basis(expert_weights, rank=16)   # once, FP64 -> FP32 [H, 16]
# Every RLVR step (after backward, BEFORE clip_grad_norm_ and BF16 cast):
gram_orth_damp_grad(param.grad, B16, gamma=0.10)           # keep orth + damp S16 to 10%
```

- **Paper 3 — *Low-Dimensional Existence Is Not Functional Sufficiency* (arXiv preprint, 2027):**
  - `G_W` vs. `Σ_h` decoupling (`11452`, 16L OLMoE): only **`4.43% / 4.83%`** overlap (`||K||_2 = 1.0`), yet `S16` sustains `6.96×–7.99×` deep Rayleigh curvature and `25.3×–36.3×` Fisher amplification (`11454`: actual-gradient `Q(U)` predicts empirical KL with **Spearman `ρ = 0.7784`**, `actual_S16` `44–59×` `actual_R16`).
  - **5-Method × 3-Seed Coding Uniqueness (`11455–11457`, `lr=1e-2`):** calibration-free `GramOrth` cuts KL **`-30.2%`** (`3/3↓`), attains lowest MBPP SD (**`±0.78%`**), and highest OOD HumanEval (**`34.55 ± 1.41%`**) vs. `std_grpo` (`31.91%`), `fisher_diag` (`32.11%`), `actgram` (`33.13%`, lowest KL `.0021`, calib-req.), and `rand16` (`33.74%`, SD `±1.95%`).
  - **Clipping Interaction (`11465`, coding `s1`):** removing clipping (`gram_clip_inf`) explodes KL to **`0.0675`** (HE `31.10%`); `s16_only_train` scores lowest on MBPP (`43.19%`); `proj→clip` (`.0021`) edges `clip→proj` (`.0024`).
  - **56.82B `Qwen4-35B-A3B` 3-Seed Matrix (`11521–11523`, fixed `CALIB_SEQS=24`):** real unit-norm `r=1.0` Fisher probes confirm `S16` amplifies **`5.80 ± 3.79×`** (`2.49×–9.93×`, `3/3` seeds) over Haar `R16` (`18.3 ± 0.9%` energy; `S16/orth = 1.29 ± 0.43×`). Across 3 seeds (`lr=0.08`, 3L surgical, `n=192` HE / `n=240` M500 L3–5), **`gram_proj_g000`** yields the lowest KL (**`0.0079 ± 0.0019`**, **`−10.6%`** vs. `std_grpo` `.0089`, `2/3↓`) and highest M500 (**`61.25 ± 6.25%`**); `gram_damp_g010` yields `.0099 ± .0030` (`+11.4%`) / `60.83 ± 5.91%`; `s16_only_train` scores lowest on M500 (`58.75 ± 4.51%`; all pooled `p ≥ 0.22`). *Resolves the empty-slice `CALIB_SEQS=0` bug from `11041`/`11437`.*
- **Updated Paper 2 evidence:** `Qwen3-8B` hard-math `s3` (`full60 78.0%`, `fp32_ema60 77.0%`, `p=0.383`, norm-matched OOD HE `70.1%`, `48.05%` net saving) and 1.5B VAE endpoint diagnostic (`vae_trust_region relL2=0.765` vs. `linear_extrap 1.088`, yet ties `stop30` functionally `57.59% vs. 57.98%` MBPP).

## What's New in `v0.4.0` — `CrossStepGroupAllocator`, 3-Seed `43.6%–62.8%` Wall-Clock Frontier & 2-Seed `Qwen3-8B` Hard-Math Scaling

- **New single-batch cost-control primitive (`31/31` unit tests passing, runnable example `examples/06_online_ema_and_cross_step_alloc.py`):**
  - `CrossStepGroupAllocator` — assigns `g_active` / `g_zero_var` inside a single batched Turn-0 decode (zero extra serial launch) plus selective Turn-1 repair gating (`select_turn1_indices`).
- **3-Seed Zero-Extra-Launch Wall-Clock Frontier (`Qwen2.5-Math-1.5B`, `n = 771` MBPP / `n = 492` HE):**
  - Cuts Turn-0 rollouts **`12.7% ± 1.7%`** (`25.4% ± 3.3%` downsized) and Turn-1 repairs **`67.6% ± 1.5%`**, reaching **`54.8% ± 4.0%`** (`fast_ema30`), **`61.1% ± 1.8%`** (`online_ema20`), and **`62.8% ± 2.9%`** (`fast_ema24`) real wall-clock net savings.
  - `full60` collapses completely on seed 3 (`0.0%` MBPP, `100.0%` trunc, `KL = 0.6228`); every shorter and online-EMA arm rescues it (**`+15.4` to `+17.9 pp`** pooled MBPP, `p <= 1.9e-15`).
  - **Honest production boundary:** `online_ema30` (**`43.6% ± 2.6%`** saved, `56.5% ± 1.2%` MBPP, `2.2%` trunc, `KL = 0.0880`) is the lowest-variance EMA sweet spot; aggressive Turn-1 capping on `fast_ema30/24` triggers signal starvation on seed 2 (`KL = 0.0547 / 0.0492`, trunc `30.7% / 33.5%`, MBPP `52.1% / 50.6%`), and `stop24` (`54.4%` saved, `1.0%` trunc) beats `online_ema24` on HE r0 (`-2.2 pp`, `p = 0.0192`).
- **2-Seed `Qwen3-8B` Hard-Math Scaling & BF16 Regime Flip (`n = 1,000` MATH-500 / `n = 524` L4–5 / `n = 328` OOD HE):**
  - Under online 8B GRPO, BF16 zeroes **`99.9%`** (`0.9995`) of coordinates at `T = 30` on both seeds (`cos = 0.728 / 0.695`), depressing `alpha_ema` to `0.535 / 0.532` and **flipping Theorem 6D on seed 2** (FP32 `0.742 > 0.720` concave vs BF16 `0.532 < 0.720` linear).
  - `fp32_ema60` hits **`77.4% ± 0.0%`** MATH-500 (**`+2.2 pp`** vs `full60` `75.2% ± 1.4%`, `46/24`, `p = 0.0115`) and **`67.7% ± 0.3%`** Level 4–5 (**`+3.8 pp`** vs `full60`, `36/16`, `p = 0.0078`; **`+3.2 pp`** vs `stop30`, `29/12`, `p = 0.0115`), with lower truncation (`3.8%` vs `4.1%`), lower KL (`0.0021` vs `0.0028`), lower NLL (`0.6026` vs `0.6032`), and higher OOD HumanEval (`68.9%` vs `68.0%`).
  - **KL-drift boundary:** on seed 2 at low KL (`~0.002`), unscaled `fp32_ema60` outperforms `fp32_ema60_norm_matched` by **`+2.6 pp`** MATH-500 (`20/7`, `p = 0.0192`) and **`+5.0 pp`** Level 4–5 (`16/3`, `p = 0.0044`).

## Earlier in `v0.3.0` — Zero-I/O Online EMA, Adaptive Probing, FP32 Dual Geometry & MoE Causal Controls

- **New zero-overhead cost-control primitives (`30/30` unit tests passing):**
  - `OnlineHorizonEMA` — zero-disk-I/O streaming FP32 prefix-EMA accumulator with automatic Theorem 6D `sqrt(v_K)` operator selection (`prefix_ema` vs `norm_matched_ema`).
  - `AdaptiveGroupProbe` — two-stage GRPO rollout controller (`g_probe -> g_full`) that skips zero-variance prompts early and tracks cumulative rollout savings.

```python
from trace_rl import AdaptiveGroupProbe, OnlineHorizonEMA

ema = OnlineHorizonEMA([10, 20, 30])          # zero disk I/O during training
probe = AdaptiveGroupProbe(g_probe=2, g_full=4)  # skip zero-variance prompts early
expand_idx = probe.select_expand_indices(stage1_rewards)
selected, info = ema.finalize_horizon_aware(base_state, stop30_state, mode="auto")
```

- **Direct Real-LLM Exact-FP32 Dual Geometry Iso-Norm Proof (`Qwen2.5-Math-1.5B`):** at unit radius `r = 1.0`, directional Fisher curvature spans **`64,333×`** (`d_ema = 0.303` vs `d_iso = 4.71e-6`). `d_bf16_rne_err` aligns against the RLVR update (`cos = -0.651`, `5,104×` isotropic) and collapses MBPP by **`-57.6 pp`** at `r = 2.0` (`1.2%` vs `58.8%`, `p = 2.12e-43`), whereas stochastic rounding error `d_bf16_sr_err` is orthogonal unbiased noise (`cos = 0.000`, `0.6×` isotropic, `+0.0 pp` at `r = 2.0`, `p = 1`).
- **3-Seed Matched-Budget Precision Attribution & Complete Cost Ledger (`T = 30`, `n = 771` MBPP / `n = 492` HE):** `fp32_ema30` leads functional risk (`KL = 0.103` vs `0.316` for `full60`; `NLL = 0.755` vs `1.049`), saving **`46.0%`** end-to-end with snapshots (**`49.3%`** zero-I/O online saving); forced `fp32_trace_extrap` trails `stop30` on all 3 seeds (`HE r2 -2.4 pp`, `p = 0.0428`); `BF16-SR` inflates delta norm `2.00×` while dropping `EV` to `0.491` and inverting `R²`-only rankings (`ev · R²` restores `0.928 > 0.818 > 0.490`).
- **56.8B `Qwen4-35B-A3B` Norm-Matched MoE Causal Controls (`alpha = 50`, 13/14 arms completed):** at matched `||P_S16 Δ||_F`, `S16` (`HE 79.7%`) trails all three independent Haar-random `R16` bases (`100.0% / 98.4% / 98.4%`; **`0/37`** combined discordant wins, `p <= 4.88e-4`); at matched `||Δ||_F`, `orth_norm_to_full` (`78.1%`) outperforms both `full_a50` (`62.5%`, `+15.6 pp`, `p = 0.00635`) and `s16_norm_to_full` (`60.9%`, `+17.2 pp`, `p = 0.00342`).
- **Real Wall-Clock Validation — Online Zero-I/O EMA & the Rollout-to-Wall-Clock Gap (single-seed `Qwen2.5-Math-1.5B`):** `OnlineHorizonEMA` saves **`49.4%`** end-to-end wall-clock (`0.8%` EMA overhead, `62.6%` MBPP `+4.3 pp` vs `full60`, **`3.18×` lower KL** `0.0936` vs `0.2976`). Serial 2-stage `AdaptiveGroupProbe` (`g=2→4`) skips **`70.8%`** of prompts (`-35.4%` turn-0 / `-36.8%` turn-1 rollouts) and lifts `HE r2` to `34.8%` (`35.4%` at 45 steps), **but** incurs a **`+10.9 s (+61.5%)`** launch penalty (`17.7 s` at `skip=8/8` → `28.6 s` at `skip=7/8`), cutting saving to `38.0%` in latency-bound synchronous PyTorch — pair with continuous batching (vLLM/SGLang) or compute-bound larger models.
- **Completed 40/40-layer `S16`-native held-out evaluation** (`n = 43` MBPP val / `n = 64` HE-64, ceiling-limited, all paired `p = 0.5–1.0`, no superiority claim): `base 86.0% / 96.9%`, `stop3 83.7% / 96.9%`, `s16_trace_3to6 88.4% (2.3% trunc) / 100.0%`, `full6 86.0% (7.0% trunc) / 100.0%`.

---

## Why TRACE-RL?

Reinforcement Learning with Verifiable Rewards (RLVR) is expensive, noisy, and surprisingly fragile in low precision:

1. **BF16 silently destroys small RL updates.** Across a 7B/8B coding checkpoint audit (`Qwen3-8B`, 252 tensors, 6.95B weights), **89.04%** of weight coordinates snap to exact zero under BF16 rounding, creating a **polar-zero filter** (`0.0%` of non-zero deltas below `0.25 ULP`; `100.0%` at `>= 0.45 ULP`) that strips out **99.88%** of small-weight squared energy (`s2_frac_on_nz_u = 0.1242%`).
2. **RL trajectories collapse silently.** Continuation past step 30–60 under moderate or weak KL regularization can trigger catastrophic truncation collapse (e.g., `MBPP` dropping to **4.28%–4.67%** pass@1 with **89.11%–96.11%** truncation in 2 of 3 `KL=0.04` 60-step runs, and **17.12%** pass@1 with **96.50%** truncation at 120 steps).
3. **Checkpoint averaging works for a concrete geometric reason.** A streaming **Prefix EMA** over existing snapshots cuts orthogonal noise variance by `48.15%` (`K=3`) to `66.17%` (`K=100`) and obeys a sharp bias–variance crossover against radial shrinkage (Theorem 6D). The 3-seed `T=30/60/120` Unified Horizon Law confirms the regime flip from `PrefixEMA` to `NormMatchedEMA` as concavity grows.
4. **MoE RL updates concentrate in a tiny pre-trained subspace.** On `Qwen4-35B-A3B` MoE (`256` experts, `H=2048`), the top-4 static Gram subspace (`S4`, `0.195%` of dimensions) captures **15.29%** (`78.28&times;` random) at layer 19 and **28.64%** (`146.65&times;` random) at layer 39 of FP32 master deltas.

`trace-rl` packages all four findings into a lightweight, zero-bloat Python library and CLI (`numpy>=1.24`, `torch>=2.1` core; optional `safetensors` and `transformers`).

---

## Verified Cost-Savings Matrix

Every number below is read verbatim from verified experiment JSONs. We report both **compute-only** and **sweep-inclusive** wall-clock savings alongside honest scope caveats.

| Setting | Baseline | TRACE-RL Method | Verified Outcome | Scope / Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **3-seed `KL=0.04`, 60 steps** (`Qwen2.5-1.5B` coding) | Full 60-step GRPO | **TRACE** (stop at 30 + FP32 SNR extrap) | **42.41% &plusmn; 2.56%** saved (excl. val sweep)<br>**26.10% &plusmn; 2.99%** saved (incl. SNR sweep)<br>`MBPP`: **60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%** (*p* = 0.0352)<br>`HE r2`: **38.82% &plusmn; 3.07%** (TATS) vs `37.40%` | Excl.-val omits sweep cost; incl.-val includes full validation sweep across targets |
| **3-seed Collapse Rescue** (`KL=0.04`, 60 steps, Denoise vs Extrap) | `full60`: **22.70% &plusmn; 31.56%** `MBPP` (**62.00%** trunc; 2/3 collapsed) | **`EMA-30`** / **`EMA-60`** (zero extra steps) | `EMA-30`: **59.66% &plusmn; 2.38%** `MBPP` (**3.76%** trunc; **+2.85 pp** vs `stop30`, *p* = 0.0062)<br>`EMA-60`: **50.97% &plusmn; 10.46%** `MBPP` (**19.07%** trunc; **+28.27 pp** vs `full60`, *p* = 1.9e-53) | On `EMA-60`, `HE r2` dipped **&minus;3.46 pp** (*p* = 0.0076) across the 3 seeds; a separate 3-seed `T=60` dissection shows `ema60 - full60` HE r2 **+3.86 pp** (*p* = 0.00055) |
| **120-step Long Horizon** (`KL=0.04`, 1 run) | `full120`: **17.12%** `MBPP` (**96.50%** trunc) | **TRACE** (stop at 30, `T*=75` selected) | **70.63%** saved (excl. val) / **60.12%** saved (incl. SNR sweep)<br>`MBPP`: **55.64%** (**+38.52 pp** vs `full120`, *p* = 3.1e-23) | **Negative side result:** `HE r0` dropped **&minus;9.15 pp** vs `stop30` (*p* = 0.0007) due to overshoot at `T*=75` |
| **30-step `Qwen3-8B` Coding** (`KL=0.04`, 1 run) | `full30`: **78.21%** `MBPP` (`0.00%` trunc) | **TRACE** (stop at 15, FP32 SNR extrap) | **16.09%** saved (excl. val) / **&minus;40.10%** (incl. NVMe val sweep)<br>`MBPP`: **77.82%** (within &minus;0.39 pp, *p* = 1.0) | **Saturated regime:** base was already `78.21%` (`0.00%` trunc); NVMe sweep (`742.5s`) exceeded remaining training (`660.4s`) |
| **MoE Subspace** (`Qwen4-35B-A3B`, `56.8B`, `H=2048`) | Full expert matrix (`H=2048`, `536.9M` params/layer) | **`S16NativeExperts`** (rank-16 Gram basis) | **`127.0&times;` measured** 3-layer FP32 compression (`6,442,450,944 B &rarr; 50,724,864 B`; nominal `2048 &rarr; 16`)<br>Complete `&alpha;=50` causal double dissociation: `S16` HE **43.8%** vs `orth` **79.7%** (`p = 1.55e-6`), vs `full` **3.1%** (`+40.6 pp`, `p = 2.98e-8`)<br>`S4` captures **28.64%** (L39, **146.65&times;** random) of FP32 deltas | 40/40-layer `S16`-native (`167.8M` params, `127.0&times;` compression) held-out eval complete (ceiling-limited, `p = 0.5–1.0`): `s16_trace_3to6` `88.4% / 100.0%` vs `full6` `86.0% / 100.0%` |
| **Streaming `PrefixEMA` Memory** | Store all `K` checkpoints / global delta dict | `streaming_prefix_ema` (`float64` accumulator) | **O(1)** extra global delta dict allocation | Constant memory footprint over target 2D weight keys |

> See [Results & Honest Limitations](docs/benchmarks/results-and-limitations.md) for full per-seed breakdowns, McNemar exact tests, KL phase curves, and honest failure modes.

---

## Unified Horizon Law (`horizon_aware_prefix_ema`)

Theorem 6D predicts which prefix-EMA operator wins at a given observation horizon: `PrefixEMA` when the trajectory is linear, and `NormMatchedEMA` (rescaling `ema - base` to the global Frobenius norm of `stop - base`) once concavity crosses the crossover. `horizon_aware_prefix_ema(...)` computes the streaming EMA, measures the geometry, and selects the operator automatically:

```python
from trace_rl import horizon_aware_prefix_ema

selected_state, geometry = horizon_aware_prefix_ema(
    base_dict=base_state,
    stop_dict=stop30_state,
    ckpt_paths=["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"],
)
print(geometry["regime"], geometry["selected_operator"], geometry["alpha_ema"])
# -> "linear"   "prefix_ema"       0.668
# -> "concave"  "norm_matched_ema" 0.750
```

| Horizon (`3` seeds, `n = 771` MBPP / `n = 492` HE) | Geometry | Selected operator | Key 3-seed paired evidence |
| :--- | :--- | :--- | :--- |
| `T = 30` (linear) | `alpha = 0.668 ± 0.005` | **`PrefixEMA`** | `+2.85 pp` vs `stop30` HE r2 (`p = 0.029`); `+3.46 pp` vs `norm_matched` HE r2 (`p = 0.0015`) |
| `T = 60` (concave) | `alpha = 0.765 ± 0.013 > 0.728` | either (`p = 1`) | `ema60 - full60` HE r2 `+3.86 pp` (`p = 0.00055`); variance cut `+3.25 pp` (`p = 0.0025`) ties pullback `+3.25 pp` (`p = 0.0015`) |
| `T = 120` (long concave) | `alpha = 0.750 ± 0.014 > 0.728` | **`NormMatchedEMA`** | beats raw `ema120` HE r0 `+3.25 pp` (`17/1`, `p = 0.000145`); rescues `full120` MBPP `+5.32 pp` (`69/28`, `p = 3.80e-5`); zero OOD tax (`HE r0 +0.00 pp`, `p = 1`; `HE r2 +0.20 pp`, `p = 1`) |

At `T = 120`, `full120` collapses to `56.03% ± 8.80%` MBPP (`8.95%` truncation), while `NormMatchedEMA` reaches `61.35% ± 2.92%` (`0.52%` truncation): it eliminates the radial pullback tax (`ema120 - full120` HE r0 was `-3.25 pp`, `p = 0.0025`) without an OOD penalty.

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

## 3-Line MoE `S16` `127.0×` Compression

Replace high-dimensional MoE expert updates (`H=2048`) with a frozen static Gram subspace basis (`rank=16`, **128&times;** nominal input-dimension compression; **127.0&times;** measured 3-layer FP32 compression). At `alpha = 50`, the complete causal ablation shows the double dissociation: `S16` (`0.78%` dims) scores HE **43.8%** vs `orth` (`99.2%` dims) **79.7%** (`p = 1.55e-6`) and vs `full` **3.1%** (`+40.6 pp`, `p = 2.98e-8`). A 40/40-layer `S16`-native run (`167.8M` params, `127.0×` compression) completed 6/6 RLVR rounds and held-out evaluation (ceiling-limited, `p = 0.5–1.0`): `s16_trace_3to6` `88.4% / 100.0%` vs `full6` `86.0% / 100.0%`.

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
    F -- "Yes" --> G["S16NativeExperts<br/>(127.0x measured FP32 compression; 40L S16-native trained 6/6 rounds)"]
    F -- "No (Dense LLM)" --> H{"Have >= 3 prefix checkpoints<br/>& want zero-risk denoising?"}
    H -- "Yes" --> I["horizon_aware_prefix_ema<br/>(PrefixEMA in linear; NormMatchedEMA in concave)"]
    H -- "No / Need horizon forecast" --> J{"FP32 snapshots available &<br/>length-guard dev m >= 100?"}
    J -- "Yes" --> K["TRACE (Rank1SNRExtrapolator + LengthGuardSelector)<br/>(26%-42% savings; guard against overshoot)"]
    J -- "No" --> L["Collect FP32 snapshots first<br/>(FP32TrajectoryTracker; avoid BF16-only fits)"]
```

| Scenario | Recommended Tool | Primary Benefit | Watch Out For |
| :--- | :--- | :--- | :--- |
| Dense RLVR with checkpoints `{t1..tK}`, unstable tail | `horizon_aware_prefix_ema` / `streaming_prefix_ema` | Cuts perp variance by **48.15%–66.17%**; rescued **2/3** collapsed `full60` runs; at `T=120`, `NormMatchedEMA` adds HE r0 **+3.25 pp** (`17/1`, `p = 0.000145`) and rescues `full120` MBPP **+5.32 pp** (`p = 3.80e-5`) with zero OOD tax | `T=30` linear regime favors `PrefixEMA` over norm-matched (`+3.46 pp` HE r2, `p = 0.0015`) |
| Dense RLVR wanting fewer training steps (moderate KL `>= 0.04`) | `Rank1SNRExtrapolator` + `LengthGuardSelector` | **26.10%–42.41%** wall-clock savings (60-step) | Avoid BF16-only trajectories; cap horizon to avoid `HE` overshoot (`T*=75` dropped `HE r0` &minus;9.15 pp) |
| Weak / zero KL (`beta <= 0.02`) | **Stop & Calibrate KL** | Prevents truncation cliff (`100%` trunc at `beta=0.0`) | `beta = 0.03` boundary: `14.79%` trunc, `TRACE` `60.70%` MBPP (`+6.71 pp` HE r2 vs `full60`, `p = 0.0034`); default to `beta >= 0.04` |
| Large sparse MoE (`E >= 64`, anisotropic Gram spectrum) | `compute_moe_gram_basis` + `S16NativeExperts` | **127.0&times;** measured FP32 compression on `H=2048`; complete `&alpha;=50` causal double dissociation (`S16` HE **43.8%** vs `orth` **79.7%**, `p = 1.55e-6`) | Norm-matched 3&times;Haar-random `R16` controls beat `S16` (`0/37`, `p <= 4.88e-4`); 40/40-layer eval is ceiling-limited (`p = 0.5–1.0`) |
| Auditing whether small RL updates survive precision | `audit_bf16_deadzone` | Quantifies polar-zero fraction & energy loss | `89%` zeroed deltas is normal in BF16; track FP32 master weights |

Deep dive: [When to Use What Guide](docs/guides/when-to-use-what.md).

---

## Visual Gallery

| | |
| :---: | :---: |
| <img src="assets/fig2_capacity.png" alt="Spectral Capacity & Direction Bounds" width="100%"><br><sub><b>Fig 2.</b> Normalized spectral invariants &amp; `d_eff(Q)` (21.67% of `d`), showing why raw RL gradients require ~3.34M samples for <code>&#124;cos&#124;=0.01</code>.</sub> | <img src="assets/fig3_bf16_filter.png" alt="BF16 Polar-Zero Filter" width="100%"><br><sub><b>Fig 3.</b> BF16 polar-zero filter law (Pillar 5): 89.04% zeroed coordinates and 99.88% energy removed on `Qwen3-8B` (0% below 0.25 ULP).</sub> |
| <img src="assets/fig4_trace_kl_ema.png" alt="TRACE, KL Cliff, and Prefix EMA" width="100%"><br><sub><b>Fig 4.</b> KL phase cliff, gated rank-1 SNR extrapolation, and Prefix EMA variance reduction &amp; linear-vs-concave crossover (Pillar 6).</sub> | <img src="assets/fig5_moe_subspace.png" alt="MoE Subspace Concentration and 127x Causal Double Dissociation" width="100%"><br><sub><b>Fig 5.</b> Refreshed pure-Arial `Qwen4-35B-A3B` MoE figure: replicated `S4` concentration, router co-alignment, and the complete `127.0&times;` causal double dissociation (`S16` vs `orth` vs `full`).</sub> |
| <img src="assets/fig2_dual_geom_isonorm.png" alt="Real-LLM Exact-FP32 Dual Geometry Iso-Norm Proof" width="100%"><br><sub><b>Fig 2b.</b> Real-LLM exact-FP32 iso-norm dual geometry: `64,333&times;` Fisher anisotropy and `&minus;57.6 pp` MBPP collapse divergence (`d_rne` vs `d_sr`) at `r = 2.0`.</sub> | <img src="assets/fig6_moe_causal_controls.png" alt="Norm-Matched and Haar-Random MoE Causal Controls" width="100%"><br><sub><b>Fig 6.</b> `Qwen4-35B-A3B` norm-matched causal controls (`alpha = 50`): `S16` trails 3&times;Haar-random `R16` (`0/37`, `p &le; 4.88e-4`); `orth` outperforms `S16` and `full` at matched norm.</sub> |
| <img src="assets/fig7_adaptive_cost_wallclock.png" alt="Online FP32 EMA Wall-Clock Saving and 2-Stage Probing Launch Penalty" width="100%"><br><sub><b>Fig 7.</b> Real wall-clock validation: zero-I/O `OnlineHorizonEMA` saves **`49.4%`** (`KL 3.18&times;&darr;`), while serial 2-stage `g=2&rarr;4` probing hits a `+10.9s (+61.5%)` launch penalty.</sub> | <img src="assets/github_cover.png" alt="TRACE-RL Social Preview Banner" width="100%"><br><sub><b>Cover.</b> TRACE-RL Swiss Ivory `1280&times;640` flagship summary banner (`&minus;46%&ndash;50%` Agentic RL cost, `64,333&times;` anisotropy, `127&times;` MoE state).</sub> |

---

## Honest Limitations & Failure Modes

We publish negative results and failure modes prominently so you do not waste compute:

- **KL-free collapse (`beta = 0.00`).** One `beta=0.0` run suffered **100.0% truncation** (`0.00%` `MBPP` pass@1) across *all* arms (`stop30`, `TRACE`, `full60`, `TATS`). Post-hoc extrapolation cannot rescue an unregularized policy collapse.
- **Long-horizon overshoot (`120`-step, `T*=75`).** While `TRACE` saved **60.12%** wall-clock time and beat collapsed `full120` by **+38.52 pp** on `MBPP`, the aggressive target `T*=75` dropped `HumanEval r0` by **&minus;9.15 pp** vs `stop30` (*p* = 0.00073) and `r2` by **&minus;10.37 pp** (*p* = 0.00049).
- **Saturated model & sweep overhead (`Qwen3-8B`).** On `Qwen3-8B`, base `MBPP` was already **78.21%** (`0.00%` trunc). Saving and sweeping large 8B checkpoints on NVMe took **742.49 s** — *more* than the **660.41 s** of skipped training, turning **+16.09%** compute-only savings into **&minus;40.10%** net wall-clock time.
- **Linear vs. concave EMA crossover (Theorem 6D).** Under pure linear drift (`phi(t) = c t`), the radial shrinkage factor `alpha_ema` (`2/3` for `K=3`, `7/12` for `K=6`) is *strictly* smaller than `sqrt(v_K)` (`0.7201` for `K=3`, `0.6491` for `K=6`), so pure linear-drift EMA has *higher* variance ratio (`1.167&times;` / `1.238&times;`) than a norm-matched shrink; the sign flips once concavity crosses `tau*` (`0.7282` for `K=3`, `0.8207` for `K=6`). The 3-seed Unified Horizon Law confirms both regimes empirically (`T=30` `alpha = 0.668 ± 0.005` → `PrefixEMA`; `T=60` `alpha = 0.765 ± 0.013` and `T=120` `alpha = 0.750 ± 0.014` → concave, where `NormMatchedEMA` removes the pullback tax).
- **40-layer MoE evaluation scope (`Qwen4-35B-A3B`).** The 40/40-layer `S16`-native run (`167.8M` params, `127.0×` compression) completed 6/6 RLVR rounds and held-out evaluation (`base 86.0%/96.9%`, `stop3 83.7%/96.9%`, `s16_trace_3to6 88.4%/100.0%`, `full6 86.0%/100.0%`, `n = 43` MBPP val / `n = 64` HE-64). These results are ceiling-limited (`p = 0.5–1.0`), so no superiority claim is made. In the 3-layer `alpha = 50` norm-matched causal controls, `bottom16_norm_to_s16` timed out before the cluster window closed (13/14 arms completed).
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
| [MoE Subspace (`S16`)](docs/guides/moe-subspace.md) | Static Gram basis, `127.0×` measured compression, Pillar 7 theory & Qwen4 reconciliation |
| [Theory Overview (Pillars 5–7)](docs/theory/pillars-overview.md) | Verified theorems, constants, Monte Carlo error bounds, and CPU verification |
| [Results & Limitations](docs/benchmarks/results-and-limitations.md) | Complete verified tables, McNemar tests, scope limits, and negative results |

**Runnable Examples:**
[`01_quickstart_ema_3lines.py`](examples/01_quickstart_ema_3lines.py) &middot;
[`02_trl_grpo_with_trace.py`](examples/02_trl_grpo_with_trace.py) &middot;
[`03_bf16_deadzone_audit.py`](examples/03_bf16_deadzone_audit.py) &middot;
[`04_length_guarded_extrap.py`](examples/04_length_guarded_extrap.py) &middot;
[`05_moe_s16_128x_compression.py`](examples/05_moe_s16_128x_compression.py) &middot;
[`colab_quickstart.ipynb`](examples/colab_quickstart.ipynb)

**Reproduce Paper Theory on CPU:**
[`benchmarks/reproduce/README.md`](benchmarks/reproduce/README.md) &middot;
[`verify_all_theory_cpu.py`](benchmarks/reproduce/verify_all_theory_cpu.py)

---

## Contributing & Security

- Contributions are welcome — please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).
- To report a vulnerability, see [SECURITY.md](SECURITY.md).
- Release history: [CHANGELOG.md](CHANGELOG.md).

## Acknowledgments

<p align="center">
  <img src="docs/assets/nini_cat_acknowledgment.svg" alt="Special Thanks to Nini" width="640" />
</p>

Special thanks to **Nini** 🐱 for warm companionship and encouragement throughout late-night RLVR experiments and writing.

## License

`trace-rl` is released under the [Apache License 2.0](LICENSE).

## Citation

If you use `trace-rl` in your research, please cite the accompanying [Technical Report (PDF, 42 pages)](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf) and software release below (see also [CITATION.cff](CITATION.cff)):

```bibtex
@techreport{wang2026tracerl,
  title       = {Dual Geometry, BF16 Quantization, and Horizon-Aware Denoising in RLVR: From Capacity Limits to 56.8B MoE Subspaces},
  author      = {Pengbo Wang},
  year        = {2026},
  month       = dec,
  institution = {TRACE-RL Open-Source Technical Report v0.4.0},
  url         = {https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf}
}

@software{chronostesis_trace_rl_2026,
  title  = {trace-rl: Cut Agentic RL and RLVR Rollout Compute with Prefix EMA, TRACE Extrapolation, BF16 Audits, and S16 MoE Subspace Adapters},
  author = {Chronostesis},
  year   = {2026},
  url    = {https://github.com/chronostesis/trace-rl},
  note   = {v0.4.0 (Apache-2.0).}
}
```
