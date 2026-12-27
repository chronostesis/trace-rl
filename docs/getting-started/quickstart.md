# Quickstart

This walkthrough covers all five core workflows of `trace-rl` v0.2.0 in Python. Complete runnable scripts live in `examples/`.

## 1. Streaming `PrefixEMA` (3 Lines, `O(1)` Delta Memory)

`streaming_prefix_ema` accumulates target 2D weight tensors in `float64` without allocating a global delta dictionary across all checkpoints:

```python
from trace_rl.core.ema import streaming_prefix_ema, compute_ema_geometry

ema_state = streaming_prefix_ema(["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"])
```

Runnable script: [`examples/01_quickstart_ema_3lines.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/01_quickstart_ema_3lines.py).

To analyze radial shrinkage and directional alignment (Theorem 6D), use:

- `compute_ema_geometry` (reports `regime` and `recommended_operator`)
- `apply_radial_shrinkage`
- `apply_norm_matched_ema`

For automatic regime-aware selection (linear → `PrefixEMA`, concave → `NormMatchedEMA`):

```python
from trace_rl import horizon_aware_prefix_ema

selected_state, geometry = horizon_aware_prefix_ema(
    base_dict=base_state,
    stop_dict=stop30_state,
    ckpt_paths=["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"],
)
print(geometry["regime"], geometry["selected_operator"])  # e.g. concave norm_matched_ema
```

## 2. Track FP32 Snapshots in TRL / Hugging Face `Trainer`

Always record FP32 snapshots rather than relying solely on BF16 deltas (which lose ~`89%` of coordinates to polar zeroing):

```python
from trace_rl.integrations.hf_trainer import TraceCallback

callback = TraceCallback(save_dir="runs/traj_fp32", save_steps=[10, 20, 30])
trainer.add_callback(callback)
```

For custom PyTorch training loops, attach `trace_rl.integrations.pytorch_loop.TraceHook` backed by `FP32TrajectoryTracker`, `save_fp32_snapshot`, `load_state_dict_any`, and `is_target_2d_tensor` from `trace_rl.core.fp32_tracker`.

For `veRL` pipelines, use `trace_rl.integrations.verl_hook.VerlCheckpointHook`.

Runnable script: [`examples/02_trl_grpo_with_trace.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/02_trl_grpo_with_trace.py).

## 3. Audit BF16 Deadzone Filtering

Measure exact zero fraction (`polar_zero_fraction`), ULP bucket distribution, and small-weight energy loss between a base checkpoint and a fine-tuned / RL checkpoint:

```python
from trace_rl.core.bf16_audit import audit_bf16_deadzone, polar_zero_fraction

report = audit_bf16_deadzone(base_state_dict, rl_state_dict)
print(polar_zero_fraction(delta_tensor))
```

Runnable script: [`examples/03_bf16_deadzone_audit.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/03_bf16_deadzone_audit.py).

## 4. SNR-Gated Extrapolation & Length-Guard Selection

Fit a per-tensor rank-1 trajectory extrapolator gated by `R^2` / explained variance, then select a safe target step subject to a truncation-increase cap:

```python
from trace_rl.core.snr_gate import Rank1SNRExtrapolator, FitStats
from trace_rl.core.length_guard import LengthGuardSelector, recommend_dev_size_and_cap

extrap = Rank1SNRExtrapolator(r2_thresh=0.50)
rec = recommend_dev_size_and_cap()
selector = LengthGuardSelector(max_trunc_increase=rec["max_trunc_increase"])
```

Runnable script: [`examples/04_length_guarded_extrap.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/04_length_guarded_extrap.py).

## 5. MoE `S16` Subspace Compression (`128x`)

Compute the top-`rank` orthonormal Gram eigenvectors of a 3D MoE expert weight tensor (`[E, O, H]`) and wrap MoE layers with `S16NativeExperts`:

```python
from trace_rl.core.moe_s16 import compute_moe_gram_basis, S16NativeExperts, wrap_moe_layers_s16

info = compute_moe_gram_basis(expert_weights, rank=16)   # info["S_basis"]: [H, 16]
model, stats = wrap_moe_layers_s16(model, rank=16)
```

Runnable script: [`examples/05_moe_s16_128x_compression.py`](https://github.com/chronostesis/trace-rl/blob/main/examples/05_moe_s16_128x_compression.py).

## Interactive Notebook

Prefer a notebook walkthrough? Open [`examples/colab_quickstart.ipynb`](https://github.com/chronostesis/trace-rl/blob/main/examples/colab_quickstart.ipynb).

## Paired Statistical Evaluation

Compare any two candidate arms using exact two-sided McNemar tests and bootstrap confidence intervals via `trace_rl.eval.stats`.
