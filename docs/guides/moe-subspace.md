# MoE Subspace Compression (`S16`, `128x`)

Large sparse Mixture-of-Experts (MoE) layers have enormous parameter counts (`[E, O, H]`), yet RLVR weight updates align tightly with the top eigenvectors of the pre-trained expert Gram matrix.

<p align="center">
  <img src="../assets/fig5_moe_subspace.png" alt="Qwen4-35B-A3B MoE Subspace Concentration" width="100%">
</p>

## How It Works

Given a 3D expert weight tensor $W \in \mathbb{R}^{E \times O \times H}$ (for `Qwen4-35B-A3B`, $E=256$, $O=1024$, $H=2048$), `compute_moe_gram_basis` extracts the top-$r$ orthonormal eigenvectors $U_r \in \mathbb{R}^{H \times r}$ of the static Gram matrix across experts.

With $r = 16$ (`S16`), the input dimension drops from $H = 2048$ to $16$ — a **128&times;** compression factor ($2048 / 16 = 128$).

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

## Pending Items (Explicitly Not Yet Claimed)

- Full **40-layer** `S16`-native RL run on `Qwen4-35B-A3B` is **pending**.
- Controlled **orthogonal-complement ablation** (comparing `S16` vs random-16 vs orthogonal-complement updates) is **pending**.
