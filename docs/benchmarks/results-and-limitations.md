# Results & Honest Limitations

All metrics on this page are reported verbatim from verified experiment JSONs. Positive gains, null results, negative side effects, and scope limits are listed side by side.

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
- **40/40-layer `S16`-native held-out evaluation (complete, ceiling-limited):** `base 86.0% / 96.9%`, `stop3 83.7% / 96.9%`, `s16_trace_3to6 88.4% (2.3% trunc) / 100.0%`, `full6 86.0% (7.0% trunc) / 100.0%` (`n = 43` MBPP-val / `n = 64` HE-64; all paired `p = 0.5-1.0`, no superiority claim).

## 7. `v0.3.0` Dual Geometry, Precision Attribution & MoE Causal Controls

- **Exact-FP32 iso-norm dual-geometry proof (`Qwen2.5-Math-1.5B`):** at `r = 1.0`, directional Fisher curvature spans **`64,333x`** (`d_ema 0.303` vs `d_iso 4.71e-6`). `d_bf16_rne_err` (`cos = -0.651`, `5,104x` iso) collapses MBPP by **`-57.6 pp`** at `r = 2.0` (`1.2%` vs `58.8%`, *p* = `2.12e-43`), whereas `d_bf16_sr_err` (`cos = 0.000`, `0.6x` iso) stays flat at `58.8%` (`+0.0 pp`, *p* = `1`).
- **3-seed matched-budget precision attribution (`T = 30`, `n = 771` MBPP / `n = 492` HE):** `fp32_ema30` leads functional risk (`KL = 0.103` vs `0.316` for `full60`; `NLL = 0.755` vs `1.049`), saving **`46.0%`** end-to-end with snapshots (**`49.3%`** zero-I/O online saving); forced `fp32_trace_extrap` trails `stop30` on all 3 seeds (`HE r2 -2.4 pp`, *p* = `0.0428`); `BF16-SR` inflates delta norm `2.00x`, lowers `EV` to `0.491`, and inverts `R^2`-only rankings (`ev * R^2` recovers `0.928 > 0.818 > 0.490`).
- **Norm-matched & Haar-random MoE causal controls (`Qwen4-35B-A3B`, `alpha = 50`, 13/14 arms completed):** at matched `||P_S16 Delta||_F`, `S16` (`HE 79.7%`) trails all three Haar-random `R16` controls (`100.0% / 98.4% / 98.4%`; **`0/37`** combined discordant wins, *p* <= `4.88e-4`). At matched full norm `||Delta||_F`, `orth_norm_to_full` (`78.1%`) beats both `full_a50` (`62.5%`, `+15.6 pp`, *p* = `0.00635`) and `s16_norm_to_full` (`60.9%`, `+17.2 pp`, *p* = `0.00342`). `bottom16_norm_to_s16` timed out at cluster window close and is omitted.
- **Real wall-clock validation — online zero-I/O FP32 EMA & rollout-to-wall-clock gap (single-seed `Qwen2.5-Math-1.5B`):** `online_fp32_ema30` saves **`49.4%`** end-to-end wall-clock (`11.5s` / `0.8%` EMA overhead vs `full60 = 1530.5s`) with `62.6%` MBPP (`+4.3 pp`, *p* = `0.0614`), `29.9%` HE r0, `32.3%` HE r2, and `KL = 0.0936` (**`3.18x`** below `full60` `0.2976`). Serial 2-stage `AdaptiveGroupProbe` (`g=2->4`) skips `70.8%` of prompts (`-35.4%` turn-0 / `-36.8%` turn-1 rollouts) and boosts HE r2 (`34.8%` at 30 steps; `35.4%` at 45 steps), **yet** loses wall-clock (`38.0%` vs `49.4%`) due to a `+10.9 s` (`+61.5%`) serial launch penalty (`skip=8/8` `17.7 s` vs `skip=7/8` `28.6 s`).

## 8. `v0.4.0` Three-Seed Wall-Clock Frontier & Two-Seed `Qwen3-8B` Hard-Math Scaling

### 8.1 Three-Seed Zero-Extra-Launch Wall-Clock Frontier (`Qwen2.5-Math-1.5B`, `n = 771` MBPP / `n = 492` HE)

Single-batch `CrossStepGroupAllocator` + selective Turn-1 repair gating eliminates the serial second-stage launch penalty, downsizing `25.4% ± 3.3%` of prompts to cut Turn-0 rollouts **`12.7% ± 1.7%`** and Turn-1 repairs **`67.6% ± 1.5%`**.

| Arm | Wall-Clock Save | `MBPP r0` (trunc) | `HE r0` | `HE r2` | KL | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full60` (collapses on s3) | `0.0%` | `39.3% ± 34.1%` (`35.7%`) | `30.3% ± 2.5%` | `33.5% ± 4.3%` | `0.4110` | `1.1767` |
| **`online_ema30`** | **`43.6% ± 2.6%`** | `56.5% ± 1.2%` (`2.2%`) | **`31.1% ± 2.2%`** | **`35.6% ± 1.3%`** | `0.0880` (`4.67x↓`) | `0.7390` |
| `online_ema24` | `53.8% ± 2.6%` | `55.5% ± 3.1%` (`5.6%`) | `28.9% ± 1.4%` | `35.0% ± 0.9%` | `0.0603` | `0.6906` |
| `online_ema20` | `61.1% ± 1.8%` | `55.0% ± 1.1%` (`7.3%`) | `29.3% ± 2.1%` | **`35.6% ± 1.3%`** | `0.0548` | `0.6780` |
| **`stop24`** | `54.4% ± 2.5%` | **`57.2% ± 2.4%`** (**`1.0%`**) | **`31.1% ± 1.6%`** | `35.4% ± 1.6%` | `0.1183` | `0.7836` |
| `fast_ema30` | `54.8% ± 4.0%` | `56.0% ± 3.4%` (`11.7%`) | `29.9% ± 0.6%` | `34.6% ± 1.8%` | `0.0629` | `0.6499` |
| **`fast_ema24`** | **`62.8% ± 2.9%`** | `54.7% ± 3.8%` (`15.4%`) | `29.9% ± 0.6%` | `33.3% ± 1.4%` | **`0.0524`** | **`0.6427`** |

- **`s3` collapse rescue:** `full60` hit `0.0%` MBPP (`100.0%` trunc, `KL = 0.6228`) on seed 3; all shorter and online-EMA arms rescued it (**`+15.4` to `+17.9 pp`** pooled MBPP, exact McNemar `p <= 1.9e-15`).
- **`s2` signal-starvation boundary:** `fast_ema30/24` match `online_ema30/24` statistically (`p = 0.749 / 0.624`), yet aggressive Turn-1 capping stalled seed 2 (`KL = 0.0547 / 0.0492`, MBPP trunc `30.7% / 33.5%`, `52.1% / 50.6%`). On `T = 24`, `stop24` beat `online_ema24` on HE r0 (`-2.2 pp, p = 0.0192`). Default to `online_ema30` when stability is paramount.

### 8.2 Two-Seed `Qwen3-8B` Hard-Math Scaling & BF16 Regime Flip (`n = 1,000` MATH-500 / `n = 524` L4-5 / `n = 328` OOD HE)

- **Two-seed BF16 regime flip (`T = 30`):** BF16 zeroes **`99.9%`** (`0.9995`) of coordinates on both seeds (`cos = 0.728` on `s1`, `0.695` on `s2`), depressing `alpha_ema` to `0.535 / 0.532`. On seed 2, this flips Theorem 6D from concave (FP32 `0.742 > 0.720`) to linear (BF16 `0.532 < 0.720`).

| Arm | `MATH-500` | `Level 4-5` | Trunc. | `HE r0` (OOD) | KL | NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (ref., 1 run) | `73.6%` | `61.8%` | `5.6%` | `68.9%` | `0.0000` | `0.6015` |
| `stop30` | `76.1% ± 0.4%` | `64.5% ± 1.1%` | `3.9%` | `69.2%` | `0.0017` | `0.6021` |
| `fp32_ema30` | `74.8% ± 1.4%` | `63.4% ± 2.2%` | `4.8%` | **`70.4%`** | **`0.0014`** | **`0.6011`** |
| `full60` | `75.2% ± 1.4%` | `63.9% ± 3.0%` | `4.1%` | `68.0%` | `0.0028` | `0.6032` |
| **`fp32_ema60`** | **`77.4% ± 0.0%`** | **`67.7% ± 0.3%`** | **`3.8%`** | `68.9%` | `0.0021` (`1.33x↓`) | `0.6026` |

- **Pooled exact McNemar:** `fp32_ema60 - full60`: MATH-500 **`+2.2 pp`** (`46/24`, *p* = `0.0115`), Level 4-5 **`+3.8 pp`** (`36/16`, *p* = `0.0078`); `fp32_ema60 - stop30`: L4-5 **`+3.2 pp`** (`29/12`, *p* = `0.0115`); `fp32_ema60 - fp32_ema30`: M500 **`+2.6 pp`** (*p* = `0.0011`), L4-5 **`+4.4 pp`** (*p* = `0.0018`).
- **Low-KL boundary of norm matching (`s2`):** at low KL drift (`~0.002`), unscaled `fp32_ema60` beats `fp32_ema60_norm_matched` by **`+2.6 pp`** MATH-500 (`20/7`, *p* = `0.0192`) and **`+5.0 pp`** Level 4-5 (`16/3`, *p* = `0.0044`).

---

## Honest Limitations & Failure Modes

| Issue | Observed Evidence | Practical Mitigation |
| :--- | :--- | :--- |
| **KL-free collapse** | One `beta = 0.00` run hit `100.0%` truncation (`0.00%` `MBPP`) across *every* arm | Enforce `beta >= 0.04` and monitor `val_stop30_trunc`; the `beta = 0.03` boundary still shows `14.79%` stop30 truncation |
| **120-step `HE` overshoot** | `T* = 75` dropped `HE r0` by `-9.15 pp` (*p* = `0.00073`) vs `stop30` | Cap maximum extrapolation horizon; prefer `horizon_aware_prefix_ema` |
| **`Qwen3-8B` saturation & NVMe overhead** | Base `MBPP` `78.21%` (`0%` trunc); NVMe sweep (`742.49 s`) > remaining training (`660.41 s`) -> `-40.10%` net | Skip sweep on short/saturated runs or use RAM-disk checkpoints |
| **Theorem 6D linear-vs-concave crossover** | Linear drift has `alpha_ema < sqrt(v_K)` (`2/3 < 0.7201` for `K=3`; `7/12 < 0.6491` for `K=6`) | `horizon_aware_prefix_ema` keeps `PrefixEMA` in the linear regime and switches to `NormMatchedEMA` in the concave regime (verified at `T=30/60/120`) |
| **Ceiling-limited 40-layer evaluation** | 40/40-layer `S16`-native (`167.8M` params, `127.0x` compression) held-out eval complete (`n = 43` MBPP-val / `n = 64` HE-64, all paired `p = 0.5-1.0`) | No superiority claim on 40L coding eval; larger non-ceiling benchmarks are required |
| **Un-averaged forward `trace_extrap`** | In the 3-seed Denoise-vs-Extrap batch, `trace_extrap` scored `53.44%` (`-3.37 pp` vs `stop30`, *p* = `0.0038`) | Prefer `horizon_aware_prefix_ema` / `streaming_prefix_ema` as the zero-risk default |
