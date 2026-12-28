# MoE Subspace Compression (`S16`, `127.0x` measured / `128x` nominal)

Large sparse Mixture-of-Experts (MoE) layers have enormous parameter counts (`[E, O, H]`), yet RLVR weight updates align tightly with the top eigenvectors of the pre-trained expert Gram matrix.

<p align="center">
  <img src="../assets/fig5_moe_subspace.png" alt="Qwen4-35B-A3B MoE Subspace Concentration" width="100%">
</p>

## How It Works

Given a 3D expert weight tensor $W \in \mathbb{R}^{E \times O \times H}$ (for `Qwen4-35B-A3B`, $E=256$, $O=1024$, $H=2048$), `compute_moe_gram_basis` extracts the top-$r$ orthonormal eigenvectors $U_r \in \mathbb{R}^{H \times r}$ of the static Gram matrix across experts.

With $r = 16$ (`S16`), the input dimension drops from $H = 2048$ to $16$ — a **128&times;** nominal compression factor ($2048 / 16 = 128$). Measuring actual FP32 parameter bytes across the 3 surgical layers gives `6,442,450,944 B -> 50,724,864 B`, i.e. **`127.0&times;`** (`127.0078`).

```python
from trace_rl.core.moe_s16 import compute_moe_gram_basis, S16NativeExperts, wrap_moe_layers_s16

basis = compute_moe_gram_basis(expert_weights, rank=16)   # [H, 16]
wrap_moe_layers_s16(model, bases=basis_map, rank=16)      # Installs S16NativeExperts
```

Or extract the basis from the CLI:

```bash
trace-rl moe-basis --ckpt path/to/moe_layer.safetensors --rank 16 --out basis_s16.pt
```

See [`examples/05_moe_s16_128x_compression.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/05_moe_s16_128x_compression.py).

## Verified `Qwen4-35B-A3B` Measurements (3-Layer Surgical Run)

From `qwen4_surgical_stage2_2026-12-23/summary.json` (Round 3 of 3, `L0, L19, L39`, `1,612,185,600` trainable parameters; random `S4` baseline = `4/2048 = 0.001953`):

| Layer | FP32 Master `S4` (ratio vs rand) | Post-BF16 `S4` (ratio vs rand) | Post-BF16 `frac_zero` | FP32 `S16` | Router base `S4` | Router delta `S4` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0`** | `0.00705` (**3.61&times;**) | `0.00865` (**4.43&times;**) | `99.91%` | `0.05714` | `0.01885` | `0.00857` |
| **`L19`** | `0.15289` (**78.28&times;**) | `0.13357` (**68.39&times;**) | `99.71%` | `0.17533` | `0.10487` | `0.10374` |
| **`L39`** | `0.28643` (**146.65&times;**) | `0.16114` (**82.50&times;**) | `99.88%` | `0.30842` | `0.22911` | `0.31490` |

### Why BF16 Hurts `L39` More Than `L19`

By **Theorem 5B** (`verify_pillar5_2026-12-25.json`), BF16 acts as a selective filter against the dominant subspace when the signal concentration parameter $\gamma$ is high:

- `L39`: FP32 `S4 = 0.28643` drops to BF16 `S4 = 0.16114` (implied `gamma = 0.7871`).
- `L19`: FP32 `S4 = 0.15289` drops to BF16 `S4 = 0.13357` (implied `gamma = 0.1467`).

## Pillar 7 Theoretical Verification (Anisotropy Drives Concentration)

From `verify_pillar7_2026-12-25.json` (`PILLAR7_VERIFIED`):

| Simulated Regime | Spike Ratio | Random `S4` | Linear Spec `S4` | Squared Spec `S4` | Expert `S4` (R3, ratio vs rand) | Router `S4` (R3) | Router > Static? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_low_aniso` | `1.5` | `0.01562` | `0.02326` | `0.03448` | `0.11667` (`7.5&times;`) | `0.15448` | `true` |
| `L19_mid_aniso` | `8.0` | `0.01562` | `0.11268` | `0.50394` | `0.78125` (`50.0&times;`) | `0.79008` | `true` |
| `L39_high_aniso` | `20.0` | `0.01562` | `0.24096` | `0.86393` | `0.93360` (`59.8&times;`) | `0.92021` | `true` |

## Complete `127.0x` Causal Double Dissociation (`Qwen4-35B-A3B`, `56.8B`)

From `cycle5_qwen4_s16_complete_2026-12-25/summary.json` (held-out `MBPP-val n = 43`, `HumanEval-64 n = 64`).

- **Compression:** 3-layer FP32 `6,442,450,944 B -> 50,724,864 B` = **`127.0x`** (nominal rank-16 `2048 / 16 = 128x`).
- **Static `S4` replication across 3 RL rounds:** R1 `L0 = 0.71%`, `L19 = 16.57%`, `L39 = 32.24%` (`S16 = 34.58%`); R2 `0.82% / 15.36% / 30.16%` (`S16 = 32.82%`); R3 `0.81% / 15.31% / 30.94%` (`S16 = 33.68%`, `orth = 66.32%`).

| `alpha` | `full` (`MBPP t0 -> final`, HE) | `S16` (`0.78%` dims) | `orth` (`99.2%` dims) |
| :---: | :--- | :--- | :--- |
| `1` | `79.1 -> 86.0`, HE `98.4` | `83.7 -> 86.0`, HE `98.4` | `79.1 -> 86.0`, HE `98.4` |
| `10` | `81.4 -> 90.7`, HE `93.8` | `81.4 -> 86.0`, HE `93.8` | `79.1 -> 83.7`, HE `93.8` |
| `50` | `41.9 -> 41.9`, HE `3.1` | `72.1 -> 76.7`, HE `43.8` | `76.7 -> 86.0`, HE `79.7` |
| `200` | `0.0 -> 0.0`, HE `0.0` | `0.0 -> 0.0`, HE `0.0` | `14.0 -> 14.0`, HE `0.0` |

**`alpha = 50` causal double dissociation:**
- `S16` (`rel_delta` L39 `0.00119`) HE `43.8%` (trunc `56.2%`) vs `orth` (99.2% dims; `rel_delta` L39 `0.00167`, ~40% larger norm) HE `79.7%` (trunc `10.9%`): **`-35.9 pp`** (`1` vs `24`, *p* = `1.55e-6`).
- `S16` vs `full` (`rel_delta` L39 `0.00205`; HE `3.1%`, trunc `93.8%`): HE **`+40.6 pp`** (`26` vs `0`, *p* = `2.98e-8`); MBPP t0 `+30.2 pp` (`14` vs `1`, *p* = `0.000977`), final `+34.9 pp` (`15` vs `0`, *p* = `6.10e-5`).
- `full` vs `orth`: HE **`-76.6 pp`** (`0` vs `49`, *p* = `3.55e-15`); MBPP final `-44.2 pp` (`0` vs `19`, *p* = `3.82e-6`).

**Norm-matched & Haar-random causal controls (`alpha = 50`, 13/14 arms completed):**

<img src="../assets/fig6_moe_causal_controls.png" alt="Qwen4-35B-A3B Norm-Matched MoE Causal Controls" width="100%">

At matched `||P_S16 Delta||_F`, `S16` (`HE 79.7%`) trails all three independent Haar-random `R16` bases (`100.0% / 98.4% / 98.4%`; `0/37` combined discordant wins, `p <= 4.88e-4`). At matched full norm `||Delta||_F`, `orth_norm_to_full` (`78.1%`) outperforms both `full_a50` (`62.5%`, `+15.6 pp`, `p = 0.00635`) and `s16_norm_to_full` (`60.9%`, `+17.2 pp`, `p = 0.00342`). `bottom16_norm_to_s16` timed out before the cluster window closed and is omitted.

**40/40-layer `S16`-native held-out evaluation (complete, ceiling-limited):** `base 86.0% / 96.9%`, `stop3 83.7% / 96.9%`, `s16_trace_3to6 88.4% (2.3% trunc) / 100.0%`, `full6 86.0% (7.0% trunc) / 100.0%` (`n = 43` MBPP-val / `n = 64` HE-64; all paired `p = 0.5-1.0`, no superiority claim).
