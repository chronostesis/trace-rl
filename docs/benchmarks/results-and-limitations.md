# Results & Honest Limitations

All metrics on this page are reported verbatim from verified experiment JSONs. Positive gains, null results, negative side effects, and pending experiments are listed side by side.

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

## 3. Single-Seed `EMA-60` Dissection (`ema_steps = [30, 40, 50, 60]`)

Source: `cycle6_ema60_dissect_s1_2026-12-26/summary.json` (seed `20261224`, `elapsed = 3222.17 s`).

| Arm | `MBPP r0` (trunc) | `HumanEval r0` | `HumanEval r2` (rescued) |
| :--- | :---: | :---: | :---: |
| `stop30` | `61.09%` (`11.28%`) | `31.10%` | `34.76%` (`6`) |
| `stop45` | `61.87%` (`10.12%`) | `29.27%` | `32.93%` (`6`) |
| `full60` | `59.53%` (`6.61%`) | `28.66%` | `29.27%` (`1`) |
| **`ema60`** | **`61.09%`** (`11.67%`) | **`32.32%`** | **`37.20%`** (`8`) |
| `shrink60_to_ema` | `60.31%` (`3.50%`) | `30.49%` | `33.54%` (`5`) |
| `ema60_norm_matched` | `60.31%` (`19.84%`) | `31.10%` | `35.98%` (`8`) |

- `ema60` vs `full60`: `HE r0` **`+3.66 pp`** (`6` vs `0`, *p* = `0.03125`); `HE r2` **`+7.93 pp`** (`13` vs `0`, *p* = `0.00024`).
- `ema60` vs `stop45`: `HE r2` **`+4.27 pp`** (`7` vs `0`, *p* = `0.01563`).
- `shrink60_to_ema` vs `full60`: `HE r2` **`+4.27 pp`** (`8` vs `1`, *p* = `0.03906`).
- `ema60_norm_matched` vs `full60`: `HE r2` **`+6.71 pp`** (`13` vs `2`, *p* = `0.00739`).

---

## 4. Two-Seed `EMA` Mechanism Ablation (Step 30)

Source: `cycle6_aggregate_2026-12-26.json` (`direction_b2_ema_mechanism`, `n = 2` seeds).

- `ema30_3pt` geometry: `alpha_ema = 0.6701 &plusmn; 0.0030` (linear-drift theory `2/3 = 0.6667`, rel. dev. `0.52%`).
- `ema30_6pt` geometry: `alpha_ema6 = 0.5863 &plusmn; 0.0010` (linear-drift theory `7/12 = 0.5833`, rel. dev. `0.52%`).
- On `HE r2`, `ema30_3pt` (**38.72%**) beat `ema30_norm_matched` (**35.67%**) by **`+3.05 pp`** (`14` vs `4`, *p* = `0.0309`) and beat `ema_rank1_hybrid` (**35.98%**) by **`+2.74 pp`** (`12` vs `3`, *p* = `0.0352`). On `MBPP`, differences vs `stop30` (**58.37%**) were non-significant (`ema30_3pt`: `57.00%`, *p* = `0.3105`; `ema30_6pt`: `57.98%`, *p* = `0.8746`).

---

## 5. Long-Horizon (`120` Steps) & `Qwen3-8B` (`30` Steps)

### 120-Step Horizon (`KL = 0.04`, 1 run; `cycle5_aggregate_2026-12-25.json`)
- **Savings:** **`70.63%`** (excl. val), **`60.38%`** (incl. FP32 sweep), **`60.12%`** (incl. SNR sweep).
- **Collapse rescue on `MBPP`:** `tats_snr` / `snr_fp32_relex30` (`T* = 75`) scored **`55.64%`** (`49.03%` trunc) vs collapsed `full120` **`17.12%`** (`96.50%` trunc) — **`+38.52 pp`** (*p* = `3.07e-23`).
- **Overshoot failure on `HumanEval`:** `snr_fp32_relex30` dropped to **`19.51%`** (`HE r0`) / **`20.73%`** (`HE r2`) vs `stop30` **`28.66%`** / **`31.10%`** (`-9.15 pp`, *p* = `0.00073` on `r0`; `-10.37 pp`, *p* = `0.00049` on `r2`).

### `Qwen3-8B` Coding (`KL = 0.04`, 30 Steps, 1 run; `cycle6_aggregate_2026-12-26.json`)
- **Fit stats (`252` tensors):** FP32 `R^2` mean **`0.9914`** (`249/252 >= 0.90`), EV mean **`0.8779`**; BF16 `R^2` mean **`0.9328`** (`191/252 >= 0.90`), EV mean **`0.8196`**.
- **Saturated accuracy:** `base` `78.21%` (`0.00%` trunc) | `stop15` `77.82%` | `snr_fp32_relex15` `77.82%` | `full30` `78.21%` (`HE r0`: `70.12%` base, `67.68%` `snr_fp32_relex15`, `67.07%` `full30`).
- **Timing trap:** `sec_train_0_to_tcut = 660.81 s`, `sec_train_tcut_to_end = 660.41 s`, `sec_extrap_fp32 = 447.77 s`, **`sec_val_sweep_snr = 742.49 s`**. Net saving: **`+16.09%`** (excl. val) vs **`-40.10%`** (incl. NVMe sweep).

---

## Honest Limitations & Failure Modes

| Issue | Observed Evidence | Practical Mitigation |
| :--- | :--- | :--- |
| **KL-free collapse** | One `beta = 0.00` run hit `100.0%` truncation (`0.00%` `MBPP`) across *every* arm | Enforce `beta >= 0.04` and monitor `val_stop30_trunc` |
| **120-step `HE` overshoot** | `T* = 75` dropped `HE r0` by `-9.15 pp` (*p* = `0.00073`) vs `stop30` | Cap maximum extrapolation horizon; prefer `PrefixEMA` |
| **`Qwen3-8B` saturation & NVMe overhead** | Base `MBPP` `78.21%` (`0%` trunc); NVMe sweep (`742.49 s`) > remaining training (`660.41 s`) -> `-40.10%` net | Skip sweep on short/saturated runs or use RAM-disk checkpoints |
| **Theorem 6D linear-vs-concave crossover** | Linear drift has `alpha_ema < sqrt(v_K)` (`2/3 < 0.7201` for `K=3`; `7/12 < 0.6491` for `K=6`) | Expect EMA variance advantage once concavity crosses `tau*` (`0.7282` / `0.8207`) or `lambda_perp` is small |
| **Pending ablations** | Full 40-layer `Qwen4-35B-A3B` `S16`-native run, orthogonal-complement ablation, and `KL = 0.03` boundary point are **pending** | Do not cite pending runs as completed results |
| **Un-averaged forward `trace_extrap`** | In the 3-seed Denoise-vs-Extrap batch, `trace_extrap` scored `53.44%` (`-3.37 pp` vs `stop30`, *p* = `0.0038`) | Prefer `streaming_prefix_ema` as default zero-risk baseline |
