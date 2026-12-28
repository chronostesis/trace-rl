# When to Use What

Not every RLVR run benefits from the same intervention. Use this decision guide—grounded directly in our multi-seed ablations and negative results—to pick the right tool before spending GPU hours.

## Decision Tree

```mermaid
flowchart TD
    A["RLVR / GRPO Run"] --> B{"KL coef beta >= 0.04?"}
    B -- "No (beta <= 0.02)" --> C["Stop & Re-calibrate KL"]
    B -- "Yes" --> D{"Task already saturated<br/>(trunc ~ 0%, high base pass@1)?"}
    D -- "Yes" --> E["Stop early / Skip NVMe sweep"]
    D -- "No" --> F{"Architecture is MoE?"}
    F -- "Yes" --> G["S16NativeExperts (rank-16 Gram basis; 127.0x measured)"]
    F -- "No (Dense LLM)" --> H{"Want lowest-risk denoising<br/>from existing snapshots?"}
    H -- "Yes" --> I["horizon_aware_prefix_ema (PrefixEMA / NormMatchedEMA)"]
    H -- "No (Need step reduction)" --> J{"FP32 snapshots & dev m >= 100?"}
    J -- "Yes" --> K["Rank1SNRExtrapolator + LengthGuardSelector"]
    J -- "No" --> L["Enable FP32TrajectoryTracker first"]
```

## Detailed Comparison

### 1. `horizon_aware_prefix_ema` / `streaming_prefix_ema` — Zero-Risk Default for Unstable Tails

- **Use when:** You already have `K >= 3` prefix checkpoints (e.g., steps `{10, 20, 30}` or `{30, 40, 50, 60}`) and want to cut variance or rescue a collapsing tail **without running any extra rollouts**. `horizon_aware_prefix_ema` measures Theorem 6D geometry and picks `PrefixEMA` (linear regime) or `NormMatchedEMA` (concave regime) automatically.
- **Verified evidence:**
  - In the 3-seed Denoise-vs-Extrap ablation (`KL=0.04`, 60 steps), `EMA-30` scored **59.66% &plusmn; 2.38%** on `MBPP` (`3.76%` trunc), beating `stop30` (**56.81% &plusmn; 2.37%**) by **+2.85 pp** (exact McNemar *p* = `0.0062`).
  - `EMA-60` rescued 2 of 3 collapsed `full60` runs, lifting `MBPP` from **22.70% &plusmn; 31.56%** (`62.00%` trunc) to **50.97% &plusmn; 10.46%** (`19.07%` trunc; **+28.27 pp**, *p* = `1.9e-53`).
  - **Unified Horizon Law (`T = 30 / 60 / 120`, 3 seeds each, `n = 771` MBPP / `n = 492` HE):** `T=30` linear (`alpha = 0.668 &plusmn; 0.005`) favors `PrefixEMA` (`+2.85 pp` vs `stop30` HE r2, *p* = `0.029`; `+3.46 pp` vs `norm_matched` HE r2, *p* = `0.0015`); `T=60` concave (`alpha = 0.765 &plusmn; 0.013 > 0.728`) gives `ema60 - full60` HE r2 `+3.86 pp` (*p* = `0.00055`) with pure variance cut (`+3.25 pp`, *p* = `0.0025`) tied to pure pullback (`+3.25 pp`, *p* = `0.0015`, *p* = `1`); `T=120` long concave (`alpha = 0.750 &plusmn; 0.014 > 0.728`) shows `NormMatchedEMA` beats raw `ema120` HE r0 **`+3.25 pp`** (`17/1`, *p* = `0.000145`), rescues `full120` MBPP **`+5.32 pp`** (`69/28`, *p* = `3.80e-5`; truncation `8.95% -> 0.52%`, std `8.80% -> 2.92%`) with zero OOD tax (`HE r0 +0.00 pp`, *p* = `1`; `HE r2 +0.20 pp`, *p* = `1`).
- **Caveat:** Across the 3-seed Denoise-vs-Extrap seeds, `EMA-60` slightly lowered `HumanEval r2` (**&minus;3.46 pp**, *p* = `0.0076`), though in the separate 3-seed `T=60` concave dissection `ema60` beat `full60` on `HE r0` (`+2.44 pp`, *p* = `0.00418`) and `HE r2` (`+3.86 pp`, *p* = `0.00055`). At `T=30`, `PrefixEMA` is the correct choice; do not norm-match there.

### 2. `Rank1SNRExtrapolator` + `LengthGuardSelector` (`TRACE`) — Step Reduction

- **Use when:** Your RL run is well-regularized (`beta >= 0.04`), not saturated, you saved **FP32 snapshots**, and your validation split is large enough (`m >= 100`, ideally `m = 150–200`) to reliably gate truncation drift.
- **Verified evidence:**
  - 3-seed `KL=0.04` 60-step runs: **42.41% &plusmn; 2.56%** saved (excl. val sweep), **26.10% &plusmn; 2.99%** saved (incl. SNR sweep), with `MBPP` **60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%** (*p* = `0.0352`).
- **Caveats:**
  - In the 3-seed Denoise-vs-Extrap ablation, un-averaged forward `trace_extrap` scored **53.44%** on `MBPP` (**&minus;3.37 pp** vs `stop30`, *p* = `0.0038`) — confirming that trajectory extrapolation is **riskier than `PrefixEMA`** when `stop30` is already strong.
  - On the 120-step horizon, aggressive target selection (`T*=75`) caused **`HumanEval r0` overshoot** (**&minus;9.15 pp** vs `stop30`, *p* = `0.00073`).

### 3. `S16NativeExperts` — Sparse MoE Compression (`127.0x` measured)

- **Use when:** Fine-tuning large sparse MoE models (e.g., `256` experts, `H=2048`) whose static Gram spectrum is anisotropic across depth.
- **Verified evidence:** On `Qwen4-35B-A3B` MoE (3-layer surgical run), `S4` (`0.195%` of dimensions) captures **15.29%** (`78.28x` random) at L19 and **28.64%** (`146.65x` random) at L39 of FP32 master deltas. The complete `alpha = 50` causal double dissociation shows `S16` (`0.78%` dims) HE **43.8%** vs `orth` (`99.2%` dims) **79.7%** (*p* = `1.55e-6`) and vs `full` **3.1%** (`+40.6 pp`, *p* = `2.98e-8`); `full` vs `orth` HE `-76.6 pp` (*p* = `3.55e-15`). Measured 3-layer FP32 compression is **`127.0x`** (`6,442,450,944 B -> 50,724,864 B`; nominal `2048/16 = 128x`).
- **Status:** The 40/40-layer `S16`-native run (`167.8M` params, `127.0x` compression) completed 6/6 RLVR rounds and ceiling-limited held-out evaluation (`s16_trace_3to6 88.4% / 100.0%` vs `full6 86.0% / 100.0%`, `p = 0.5-1.0`). In norm-matched `alpha = 50` controls, `orth` outperforms `S16` and `full`.

### 4. When to **STOP** Instead of Extrapolating

| Symptom | Action | Why |
| :--- | :--- | :--- |
| `beta <= 0.02` (weak/no KL) | Stop & re-calibrate KL to `>= 0.04` | `beta = 0.0` can hit `100.0%` truncation across *all* arms; `beta = 0.03` boundary still shows `14.79%` truncation (`TRACE` `60.70%` MBPP, `+6.71 pp` HE r2 vs `full60`, *p* = `0.0034`) |
| Base `MBPP` already `~78%` with `0.00%` trunc | Stop early; skip NVMe sweep | On `Qwen3-8B`, NVMe sweep (`742.49 s`) exceeded saved training (`660.41 s`), yielding **&minus;40.10%** net time |
| Only BF16 checkpoints saved | Do not rely on BF16 trajectory fits | `89%` polar zeroing biases explained variance downward (`~0.81` BF16 vs `~0.94` FP32) |
| Synchronous small-batch `g=2->4` probing | Keep `OnlineHorizonEMA` (`49.4%` saved); avoid serial 2-stage decode | Naive serial Stage 2 adds a `+10.9 s (+61.5%)` launch penalty (`38.0%` vs `49.4%` saved) despite `-35.4%` rollouts; requires continuous batching (vLLM/SGLang) or compute-bound large models |

## Choosing `dev_m` and `dcap` (Length-Guard Bootstrap Matrix)

From the `MATH-500` bootstrap matrix (`5,000` bootstrap draws, `cycle6_aggregate_2026-12-26.json`):

| Dev size `m` | `dcap` | `P(beat stop)` | `P(hurt stop)` | Mean gain vs stop | Mean gain vs relex |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `50` | `0.05` | `62.32%` | `5.58%` | `+1.483 pp` | `+2.681 pp` |
| `100` | `0.05` | `78.06%` | `3.60%` | `+1.838 pp` | `+3.054 pp` |
| `100` | `0.08` | `86.94%` | `5.00%` | `+2.055 pp` | `+3.272 pp` |
| `150` | `0.08` | `93.10%` | `2.44%` | `+2.184 pp` | `+3.377 pp` |
| `200` | `0.08` | `96.52%` | `1.30%` | `+2.253 pp` | `+3.485 pp` |

Use `trace_rl.core.length_guard.recommend_dev_size_and_cap` to pick conservative defaults (`m >= 100`, `dcap` in `0.05–0.08`).
