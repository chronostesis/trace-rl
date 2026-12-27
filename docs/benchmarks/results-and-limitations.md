# Results & Honest Limitations

All metrics on this page are reported verbatim from verified experiment JSONs. Positive gains, null results, negative side effects, and queued evaluations are listed side by side.

---

## 1. Three-Seed `TRACE` Benchmark (`KL = 0.04`, 60 Steps, `Qwen2.5-1.5B` Coding)

Source: `cycle5_aggregate_2026-12-25.json` (`n = 3` seeds: `20261224`, `20261225`, `20261226`).

- **Wall-clock savings vs `full60`:**
  - Excluding validation sweep: **`42.41% &plusmn; 2.56%`** (values: `42.77%`, `39.69%`, `44.78%`)
  - Including FP32 sweep: **`26.49% &plusmn; 3.04%`**
  - Including SNR sweep: **`26.10% &plusmn; 2.99%`** (values: `28.75%`, `22.86%`, `26.70%`)

| Arm | `MBPP r0` pass@1 | `MBPP` trunc | `HumanEval r0` | `HumanEval r2` | `HE r2` rescued |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` | `22.57% &plusmn; 0.00%` | `63.81%` | `32.93% &plusmn; 0.00%` | `35.98% &plusmn; 0.00%` | `5.00` |
| `stop30` | `59.79% &plusmn; 2.97%` | `0.78%` | `29.27% &plusmn; 1.22%` | `38.21% &plusmn; 0.35%` | `14.67` |
| `bf16_relex30` | `59.14% &plusmn; 2.06%` | `0.00%` | `29.47% &plusmn; 3.36%` | `36.18% &plusmn; 5.33%` | `11.00` |
| `fp32_relex30` | `59.79% &plusmn; 1.12%` | `0.26%` | `29.88% &plusmn; 3.81%` | `36.38% &plusmn; 6.72%` | `10.67` |
| **`snr_fp32_relex30`** | **`60.31% &plusmn; 2.06%`** | `0.39%` | **`31.50% &plusmn; 4.28%`** | `38.62% &plusmn; 5.11%` | `11.67` |
| **`tats_snr`** | **`60.31% &plusmn; 2.06%`** | `0.39%` | **`31.50% &plusmn; 4.28%`** | **`38.82% &plusmn; 3.07%`** | `12.00` |
| `full60` | `57.72% &plusmn; 1.12%` | `0.78%` | `29.88% &plusmn; 1.83%` | `37.40% &plusmn; 1.86%` | `12.33` |

**Pooled paired exact McNemar highlights:**
- `snr_fp32_relex30` vs `full60` (`MBPP`, `n=771`): **`+2.59 pp`** (`51` vs `31`, *p* = `0.0352`)
- `snr_fp32_relex30` vs `stop30` (`HE r0`, `n=492`): **`+2.24 pp`** (`18` vs `7`, *p* = `0.0433`)
- `snr_fp32_relex30` vs `bf16_relex30` (`HE r0`, `n=492`): **`+2.03 pp`** (`13` vs `3`, *p* = `0.0213`)
- `tats_snr` vs `fp32_relex30` (`HE r2`, `n=492`): **`+2.44 pp`** (`20` vs `8`, *p* = `0.0357`)

---

## 2. Three-Seed Denoise vs Extrap Matrix (`KL = 0.04`, 60 Steps)

Source: `cycle6_aggregate_2026-12-26.json` (`n = 3` seeds: `20261224`, `20261225`, `20261226`). In this batch, **2 of 3 `full60` runs collapsed** (seed 1: `4.67%` / `96.11%` trunc; seed 3: `4.28%` / `89.11%` trunc; seed 2: `59.14%` / `0.78%` trunc).

| Arm | `MBPP r0` pass@1 | `MBPP` trunc | `HumanEval r0` | `HumanEval r2` |
| :--- | :---: | :---: | :---: | :---: |
| `base` | `22.57% &plusmn; 0.00%` | `63.81%` | `32.93% &plusmn; 0.00%` | `35.98% &plusmn; 0.00%` |
| `stop30` | `56.81% &plusmn; 2.37%` | `5.19%` | `29.88% &plusmn; 3.66%` | `33.74% &plusmn; 2.14%` |
| **`ema30`** | **`59.66% &plusmn; 2.38%`** | **`3.76%`** | **`31.10% &plusmn; 3.05%`** | `33.94% &plusmn; 2.31%` |
| `denoise30_r1` | `56.94% &plusmn; 2.59%` | `4.28%` | `30.08% &plusmn; 5.26%` | `33.54% &plusmn; 4.84%` |
| `denoise30_snr` | `56.03% &plusmn; 1.78%` | `4.28%` | `29.67% &plusmn; 5.33%` | `34.15% &plusmn; 3.39%` |
| `trace_extrap` | `53.44% &plusmn; 3.84%` | `7.13%` | `27.03% &plusmn; 5.50%` | `30.49% &plusmn; 4.84%` |
| `full60` | `22.70% &plusmn; 31.56%` | `62.00%` | `27.85% &plusmn; 1.53%` | `35.16% &plusmn; 4.33%` |
| **`ema60`** | **`50.97% &plusmn; 10.46%`** | `19.07%` | `27.24% &plusmn; 2.75%` | `31.71% &plusmn; 2.66%` |
| `denoise60_snr` | `29.05% &plusmn; 25.59%` | `53.96%` | `28.46% &plusmn; 2.14%` | `33.74% &plusmn; 2.88%` |

**Key pooled paired exact McNemar comparisons:**
- `ema30` vs `stop30` (`MBPP`): **`+2.85 pp`** (`41` vs `19`, *p* = `0.0062`)
- `ema30` vs `denoise30_snr` (`MBPP`): **`+3.63 pp`** (`45` vs `17`, *p* = `0.00050`)
- `ema60` vs `full60` (`MBPP`): **`+28.27 pp`** (`230` vs `12`, *p* = `1.91e-53`) — rescued both collapsed seeds
- `denoise60_snr` vs `full60` (`MBPP`): **`+6.36 pp`** (`53` vs `4`, *p* = `5.91e-12`)
- **Negative result:** `trace_extrap` vs `stop30` (`MBPP`): **`-3.37 pp`** (`25` vs `51`, *p* = `0.0038`); `HE r0`: **`-2.85 pp`** (*p* = `0.0066`); `HE r2`: **`-3.25 pp`** (*p* = `0.0070`).
- **Negative result:** `ema60` vs `full60` (`HE r2`): **`-3.46 pp`** (`10` vs `27`, *p* = `0.0076`).

---

## 3. Unified Horizon Law: Three-Seed `T = 30 / 60 / 120` PrefixEMA Study

Source: `cycle6_aggregate_2026-12-26.json` (`direction_b2_ema_mechanism`, `direction_b3_ema60_dissection`, `direction_c7_ema120_horizon`; `n = 3` seeds each: `20261224`, `20261225`, `20261226`; pooled `n = 771` MBPP / `n = 492` HE).

Theorem 6D's regime rule (`alpha_ema > sqrt((K+1)(2K+1)/(6K^2))` ⇒ concave) is confirmed across all three horizons; the `horizon_aware_prefix_ema(...)` API encodes this rule.

| Horizon (3 seeds) | `alpha_ema` (mean &plusmn; std) | Regime | Selected operator | Key paired evidence |
| :--- | :--- | :--- | :--- | :--- |
| `T = 30` | `0.668 &plusmn; 0.005` | linear | **`PrefixEMA`** | `+2.85 pp` vs `stop30` HE r2 (*p* = `0.029`); `+3.46 pp` vs `norm_matched` HE r2 (*p* = `0.0015`) |
| `T = 60` | `0.765 &plusmn; 0.013 > 0.728` | concave | either (*p* = `1`) | `ema60 - full60` HE r2 `+3.86 pp` (*p* = `0.00055`); pure variance cut `+3.25 pp` (*p* = `0.0025`) ties pure pullback `+3.25 pp` (*p* = `0.0015`) |
| `T = 120` | `0.750 &plusmn; 0.014 > 0.728` | long concave | **`NormMatchedEMA`** | beats raw `ema120` HE r0 `+3.25 pp` (`17/1`, *p* = `0.000145`); rescues `full120` MBPP `+5.32 pp` (`69/28`, *p* = `3.80e-5`); zero OOD tax (`HE r0 +0.00 pp`, *p* = `1`; `HE r2 +0.20 pp`, *p* = `1`) |

### 3.1 `T = 30` Linear-Regime Mechanism (3 seeds, 8 arms)

Geometry: `alpha_ema = 0.668 &plusmn; 0.005` (linear-drift theory `2/3 = 0.6667`, deviation `+0.000885`), `alpha_ema6 = 0.584 &plusmn; 0.003` (`7/12 = 0.5833`), `T_ema = 20.0265 &plusmn; 0.1489`, `cos(d30, dema3) = 0.7065 &plusmn; 0.0041`.

| Arm | `MBPP r0` pass@1 | `MBPP` trunc | `HumanEval r0` | `HumanEval r2` |
| :--- | :---: | :---: | :---: | :---: |
| `stop30` | `57.72% &plusmn; 1.12%` | `0.65%` | `31.50% &plusmn; 1.27%` | `36.18% &plusmn; 2.75%` |
| `shrink_t20` | `57.59% &plusmn; 1.70%` | `0.78%` | `31.50% &plusmn; 0.93%` | `36.79% &plusmn; 1.96%` |
| **`ema30_3pt`** | `56.68% &plusmn; 1.12%` | `1.04%` | **`31.71% &plusmn; 1.22%`** | **`39.02% &plusmn; 0.61%`** |
| `ema30_6pt` | `57.85% &plusmn; 1.19%` | `1.69%` | `31.50% &plusmn; 0.70%` | `37.40% &plusmn; 0.93%` |
| `ema30_norm_matched` | `56.29% &plusmn; 1.57%` | `1.04%` | `29.67% &plusmn; 0.35%` | `35.57% &plusmn; 0.93%` |
| `denoise30_snr_T30` | `57.20% &plusmn; 1.40%` | `0.52%` | `31.71% &plusmn; 1.06%` | `36.99% &plusmn; 3.13%` |
| `denoise30_snr_T_ema` | `57.20% &plusmn; 0.39%` | `0.65%` | `31.71% &plusmn; 1.61%` | `38.21% &plusmn; 0.35%` |
| `ema_rank1_hybrid` | `56.29% &plusmn; 0.22%` | `0.39%` | `30.89% &plusmn; 1.96%` | `36.38% &plusmn; 1.41%` |

**Pooled paired exact McNemar (`n = 771` MBPP / `n = 492` HE):**
- `ema30_3pt` vs `stop30`: HE r2 **`+2.85 pp`** (`25` vs `11`, *p* = `0.0288`); MBPP `-1.04 pp` (`21` vs `29`, *p* = `0.322`); HE r0 `+0.20 pp` (`10` vs `9`, *p* = `1`).
- `ema30_3pt` vs `ema30_norm_matched`: HE r2 **`+3.46 pp`** (`22` vs `5`, *p* = `0.00151`); HE r0 **`+2.03 pp`** (`13` vs `3`, *p* = `0.0213`).
- `ema30_3pt` vs `shrink_t20`: HE r2 **`+2.24 pp`** (`18` vs `7`, *p* = `0.0433`).
- `ema30_6pt` vs `ema30_3pt`: MBPP **`+1.17 pp`** (`13` vs `4`, *p* = `0.0490`).
- `ema_rank1_hybrid` vs `ema30_3pt`: HE r2 **`-2.64 pp`** (`5` vs `18`, *p* = `0.0106`).

### 3.2 `T = 60` Concave-Regime Dissection (3 seeds)

Geometry: `alpha_ema60 = 0.765 &plusmn; 0.013`, `cos(d60, dema60) = 0.7988 &plusmn; 0.0112`, `cos(d45, dema60) = 0.9253 &plusmn; 0.0052`.

| Arm | `MBPP r0` pass@1 | `MBPP` trunc | `HumanEval r0` | `HumanEval r2` |
| :--- | :---: | :---: | :---: | :---: |
| `stop30` | `60.96% &plusmn; 0.59%` | `4.67%` | `32.32% &plusmn; 1.22%` | `35.98% &plusmn; 1.22%` |
| `stop45` | `61.35% &plusmn; 0.90%` | `5.32%` | `30.69% &plusmn; 1.27%` | `33.74% &plusmn; 0.70%` |
| `full60` | `60.57% &plusmn; 1.19%` | `2.72%` | `29.27% &plusmn; 0.61%` | `31.71% &plusmn; 2.11%` |
| **`ema60`** | `61.09% &plusmn; 0.78%` | `4.54%` | **`31.71% &plusmn; 1.06%`** | **`35.57% &plusmn; 1.41%`** |
| `shrink60_to_ema` | `60.70% &plusmn; 0.67%` | `1.56%` | `31.10% &plusmn; 1.06%` | `34.96% &plusmn; 1.27%` |
| `ema60_norm_matched` | `61.74% &plusmn; 2.47%` | `7.13%` | `31.30% &plusmn; 0.35%` | `34.96% &plusmn; 1.27%` |

**Pooled paired exact McNemar (`n = 771` MBPP / `n = 492` HE):**
- `ema60` vs `full60`: HE r2 **`+3.86 pp`** (`24` vs `5`, *p* = `0.000546`); HE r0 **`+2.44 pp`** (`14` vs `2`, *p* = `0.00418`); MBPP `+0.52 pp` (`23` vs `19`, *p* = `0.644`).
- `ema60_norm_matched` (pure variance cut) vs `full60`: HE r2 **`+3.25 pp`** (`21` vs `5`, *p* = `0.00249`); HE r0 **`+2.03 pp`** (`12` vs `2`, *p* = `0.0129`); MBPP `+1.17 pp` (`20` vs `11`, *p* = `0.150`).
- `shrink60_to_ema` (pure pullback) vs `full60`: HE r2 **`+3.25 pp`** (`20` vs `4`, *p* = `0.00154`); HE r0 **`+1.83 pp`** (`10` vs `1`, *p* = `0.0117`); MBPP `+0.13 pp` (`9` vs `8`, *p* = `1`).
- `ema60_norm_matched` vs `shrink60_to_ema`: HE r0 `+0.20 pp` (`8` vs `7`, *p* = `1`); HE r2 `0.00 pp` (`14` vs `14`, *p* = `1`).

### 3.3 `T = 120` Long-Horizon PrefixEMA (3 seeds)

Geometry: `alpha_ema30 = 0.6579 &plusmn; 0.0193`, `alpha_ema60 = 0.7783 &plusmn; 0.0128`, `alpha_ema120 = 0.7495 &plusmn; 0.0136`.

| Arm | `MBPP r0` pass@1 | `MBPP` trunc | `HumanEval r0` | `HumanEval r2` |
| :--- | :---: | :---: | :---: | :---: |
| `stop30` | `60.57% &plusmn; 0.45%` | `2.46%` | `31.10% &plusmn; 1.22%` | `34.55% &plusmn; 0.35%` |
| `ema30` | `59.79% &plusmn; 0.45%` | `11.15%` | `31.30% &plusmn; 1.86%` | `36.18% &plusmn; 1.27%` |
| `stop60` | `61.35% &plusmn; 1.84%` | `0.39%` | `31.91% &plusmn; 2.88%` | `36.38% &plusmn; 4.58%` |
| `ema60` | `61.74% &plusmn; 2.50%` | `1.30%` | `30.89% &plusmn; 0.93%` | `34.55% &plusmn; 2.31%` |
| `full120` | `56.03% &plusmn; 8.80%` | `8.95%` | `33.33% &plusmn; 5.47%` | `36.59% &plusmn; 5.82%` |
| `ema120` | `61.35% &plusmn; 3.15%` | `0.52%` | `30.08% &plusmn; 2.46%` | `35.16% &plusmn; 3.36%` |
| `shrink120_to_ema` | `59.27% &plusmn; 1.57%` | `6.74%` | `32.93% &plusmn; 4.27%` | `36.38% &plusmn; 4.28%` |
| **`ema120_norm_matched`** | **`61.35% &plusmn; 2.92%`** | **`0.52%`** | **`33.33% &plusmn; 3.47%`** | **`36.79% &plusmn; 4.58%`** |

**Pooled paired exact McNemar (`n = 771` MBPP / `n = 492` HE):**
- `ema120_norm_matched` vs `ema120`: HE r0 **`+3.25 pp`** (`17` vs `1`, *p* = `0.000145`); HE r2 `+1.63 pp` (`16` vs `8`, *p* = `0.152`); MBPP `+0.00 pp` (`10` vs `10`, *p* = `1`).
- `ema120_norm_matched` vs `full120`: MBPP **`+5.32 pp`** (`69` vs `28`, *p* = `3.80e-5`); HE r0 **`+0.00 pp`** (`11` vs `11`, *p* = `1`); HE r2 **`+0.20 pp`** (`17` vs `16`, *p* = `1`).
- `ema120` vs `full120`: MBPP `+5.32 pp` (`73` vs `32`, *p* = `7.81e-5`); HE r0 **`-3.25 pp`** (`5` vs `21`, *p* = `0.00249`); HE r2 `-1.42 pp` (`14` vs `21`, *p* = `0.311`).
- `ema60` (50% budget) vs `full120`: MBPP `+5.71 pp` (`79` vs `35`, *p* = `4.61e-5`); HE r0 `-2.44 pp` (`9` vs `21`, *p* = `0.0428`); HE r2 `-2.03 pp` (`14` vs `24`, *p* = `0.143`).
- `ema120_norm_matched` vs `shrink120_to_ema`: MBPP `+2.08 pp` (`39` vs `23`, *p* = `0.0559`); HE r0 `+0.41 pp` (`12` vs `10`, *p* = `0.832`); HE r2 `+0.41 pp` (`15` vs `13`, *p* = `0.851`).

---

## 4. Single-Run `120`-Step `TRACE` & `Qwen3-8B` (`30` Steps)

### 120-Step Horizon (`KL = 0.04`, 1 run; `cycle5_aggregate_2026-12-25.json`)
- **Savings:** **`70.63%`** (excl. val), **`60.38%`** (incl. FP32 sweep), **`60.12%`** (incl. SNR sweep).
- **Collapse rescue on `MBPP`:** `tats_snr` / `snr_fp32_relex30` (`T* = 75`) scored **`55.64%`** (`49.03%` trunc) vs collapsed `full120` **`17.12%`** (`96.50%` trunc) — **`+38.52 pp`** (*p* = `3.07e-23`).
- **Overshoot failure on `HumanEval`:** `snr_fp32_relex30` dropped to **`19.51%`** (`HE r0`) / **`20.73%`** (`HE r2`) vs `stop30` **`28.66%`** / **`31.10%`** (`-9.15 pp`, *p* = `0.00073` on `r0`; `-10.37 pp`, *p* = `0.00049` on `r2`).

### `Qwen3-8B` Coding (`KL = 0.04`, 30 Steps, 1 run; `cycle6_aggregate_2026-12-26.json`)
- **Fit stats (`252` tensors):** FP32 `R^2` mean **`0.9914`** (`249/252 >= 0.90`), EV mean **`0.8779`**; BF16 `R^2` mean **`0.9328`** (`191/252 >= 0.90`), EV mean **`0.8196`**.
- **Saturated accuracy:** `base` `78.21%` (`0.00%` trunc) | `stop15` `77.82%` | `snr_fp32_relex15` `77.82%` | `full30` `78.21%` (`HE r0`: `70.12%` base, `67.68%` `snr_fp32_relex15`, `67.07%` `full30`).
- **Timing trap:** `sec_train_0_to_tcut = 660.81 s`, `sec_train_tcut_to_end = 660.41 s`, `sec_extrap_fp32 = 447.77 s`, **`sec_val_sweep_snr = 742.49 s`**. Net saving: **`+16.09%`** (excl. val) vs **`-40.10%`** (incl. NVMe sweep).

---

## 5. Five-Point KL Cliff (`beta = 0.00 .. 0.04`)

Source: `cycle6_trace_kl03_2026-12-26/summary.json` (`beta = 0.03`, `seed = 20261224`) plus the earlier points in `cycle5_aggregate_2026-12-25.json`. Full phase table in [KL Calibration & the KL Cliff](../guides/kl-calibration.md).

- `stop30` MBPP truncation across `beta = 0.00, 0.01, 0.02, 0.03, 0.04`: `100.0% -> 21.01% -> 29.18% -> 14.79% -> 0.78%`.
- **`beta = 0.03` boundary point** (`val_stop30_trunc = 48.84%`; `196/196` tensors `R^2 >= 0.90`; `bf16 ev = 0.8178 -> fp32 ev = 0.9440`):
  - `stop30`: MBPP `59.92%` (trunc `14.79%`) / HE r0 `27.44%` / HE r2 `34.15%`.
  - **`TRACE` (`snr_fp32_relex30`, `T* = 30`)**: MBPP **`60.70%`** (trunc `7.00%`) / HE r0 `26.83%` / HE r2 `33.54%`.
  - `full60`: MBPP `59.92%` (trunc `5.84%`) / HE r0 `23.78%` / HE r2 `26.83%`.
  - Paired exact McNemar: `TRACE` / `tats_snr` vs `full60` HE r2 **`+6.71 pp`** (`12` vs `1`, *p* = `0.003418`); `full60` vs `stop30` hurts HE r0 **`-3.66 pp`** (`0` vs `6`, *p* = `0.03125`) and HE r2 **`-7.32 pp`** (`1` vs `13`, *p* = `0.001831`).
  - Savings: `42.98%` (excl. validation sweep), `21.44%` (fp32 incl. val), `21.02%` (snr incl. val).

---

## 6. Complete `Qwen4-35B-A3B` (`56.8B`) `127.0x` Causal Double Dissociation

Source: `cycle5_qwen4_s16_complete_2026-12-25/summary.json` (held-out `MBPP-val n = 43`, `HumanEval-64 n = 64`).

- **Compression:** 3-layer FP32 `6,442,450,944 B -> 50,724,864 B` = **`127.0x`** (`127.0078`; nominal rank-16 input-dimension `2048 / 16 = 128x`).
- **Static `S4` replication across 3 RL rounds:** R1 `L0 = 0.71%`, `L19 = 16.57%`, `L39 = 32.24%` (`S16 = 34.58%`); R2 `0.82% / 15.36% / 30.16%` (`S16 = 32.82%`); R3 `0.81% / 15.31% / 30.94%` (`S16 = 33.68%`, `orth = 66.32%`).
- **Complete `alpha` curve** (`MBPP t0 -> final`, `HumanEval`):

| `alpha` | `full` | `S16` (`0.78%` dims) | `orth` (`99.2%` dims) |
| :---: | :--- | :--- | :--- |
| `1` | `79.1 -> 86.0`, HE `98.4` | `83.7 -> 86.0`, HE `98.4` | `79.1 -> 86.0`, HE `98.4` |
| `10` | `81.4 -> 90.7`, HE `93.8` | `81.4 -> 86.0`, HE `93.8` | `79.1 -> 83.7`, HE `93.8` |
| `50` | `41.9 -> 41.9`, HE `3.1` | `72.1 -> 76.7`, HE `43.8` | `76.7 -> 86.0`, HE `79.7` |
| `200` | `0.0 -> 0.0`, HE `0.0` | `0.0 -> 0.0`, HE `0.0` | `14.0 -> 14.0`, HE `0.0` |

- **`alpha = 50` causal double dissociation:**
  - `S16` (`rel_delta` L39 `0.00119`) HE `43.8%` (trunc `56.2%`) vs `orth` (99.2% dims; `rel_delta` L39 `0.00167`, ~40% larger norm) HE `79.7%` (trunc `10.9%`): **`-35.9 pp`** (`1` vs `24`, *p* = `1.55e-6`).
  - `S16` vs `full` (`rel_delta` L39 `0.00205`; HE `3.1%`, trunc `93.8%`): HE **`+40.6 pp`** (`26` vs `0`, *p* = `2.98e-8`); MBPP t0 `+30.2 pp` (`14` vs `1`, *p* = `0.000977`), final `+34.9 pp` (`15` vs `0`, *p* = `6.10e-5`).
  - `full` vs `orth`: HE **`-76.6 pp`** (`0` vs `49`, *p* = `3.55e-15`); MBPP final `-44.2 pp` (`0` vs `19`, *p* = `3.82e-6`).
- **40/40-layer `S16`-native status:** the `S16`-native run (`167.8M` params, `127.0x` compression) completed 6/6 RLVR rounds; its final held-out evaluation is queued.

---

## Honest Limitations & Failure Modes

| Issue | Observed Evidence | Practical Mitigation |
| :--- | :--- | :--- |
| **KL-free collapse** | One `beta = 0.00` run hit `100.0%` truncation (`0.00%` `MBPP`) across *every* arm | Enforce `beta >= 0.04` and monitor `val_stop30_trunc`; the `beta = 0.03` boundary still shows `14.79%` stop30 truncation |
| **120-step `HE` overshoot** | `T* = 75` dropped `HE r0` by `-9.15 pp` (*p* = `0.00073`) vs `stop30` | Cap maximum extrapolation horizon; prefer `horizon_aware_prefix_ema` |
| **`Qwen3-8B` saturation & NVMe overhead** | Base `MBPP` `78.21%` (`0%` trunc); NVMe sweep (`742.49 s`) > remaining training (`660.41 s`) -> `-40.10%` net | Skip sweep on short/saturated runs or use RAM-disk checkpoints |
| **Theorem 6D linear-vs-concave crossover** | Linear drift has `alpha_ema < sqrt(v_K)` (`2/3 < 0.7201` for `K=3`; `7/12 < 0.6491` for `K=6`) | `horizon_aware_prefix_ema` keeps `PrefixEMA` in the linear regime and switches to `NormMatchedEMA` in the concave regime (verified at `T=30/60/120`) |
| **Queued 40-layer evaluation** | 40/40-layer `S16`-native (`167.8M` params, `127.0x` compression) completed 6/6 RLVR rounds; final held-out eval is **queued** | Do not cite 40-layer held-out accuracy until it lands; the 3-layer causal double dissociation is complete |
| **Un-averaged forward `trace_extrap`** | In the 3-seed Denoise-vs-Extrap batch, `trace_extrap` scored `53.44%` (`-3.37 pp` vs `stop30`, *p* = `0.0038`) | Prefer `horizon_aware_prefix_ema` / `streaming_prefix_ema` as the zero-risk default |
