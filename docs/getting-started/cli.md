# CLI Reference

Installing `trace-rl` registers the `trace-rl` console script (`trace_rl.cli:main`). It provides six subcommands:

```text
trace-rl audit | ema | extrap | select | moe-basis | doctor
```

Use `trace-rl <subcommand> --help` to inspect the exact option flags installed in your version.

## `trace-rl doctor`

Prints environment diagnostics: Python version, PyTorch version, CUDA/BF16 capability, and presence of optional extras (`safetensors`, `transformers`).

```bash
trace-rl doctor
```

## `trace-rl audit`

Runs a BF16 deadzone and polar-zero audit between a base checkpoint and an updated checkpoint using `trace_rl.core.bf16_audit.audit_bf16_deadzone`.

Outputs include:

- `frac_zero_u` (fraction of coordinates whose delta is exact zero),
- `s2_frac_on_nz_u` (fraction of base squared energy surviving on non-zero updates),
- `bf16_ulp_buckets_nonzero_u` (checks the `< 0.25 ULP` deadzone and `>= 0.45 ULP` threshold),
- per-module and per-layer breakdowns.

```bash
trace-rl audit --base path/to/base --ckpt path/to/step30
```

## `trace-rl ema`

Computes a streaming `float64` **Prefix EMA** checkpoint across a sequence of prefix snapshots (`trace_rl.core.ema.streaming_prefix_ema`), allocating `O(1)` extra global delta dictionary memory.

```bash
trace-rl ema --ckpts step10.pt step20.pt step30.pt --base base.pt --out ema30.pt --dtype bf16
```

## `trace-rl extrap`

Fits a gated rank-1 trajectory extrapolator (`trace_rl.core.snr_gate.Rank1SNRExtrapolator`) from FP32 snapshots and writes an extrapolated checkpoint at a requested target step.

```bash
trace-rl extrap --base base.pt --ckpts s10.pt s20.pt s30.pt --steps 10,20,30 --target 48 --out extrap48.pt --r2-thresh 0.50
```

## `trace-rl select`

Applies the **Length-Guard** selector (`trace_rl.core.length_guard.LengthGuardSelector`) over candidate evaluation summaries to pick a target step that maximizes validation accuracy without exceeding `max_trunc_increase`.

```bash
trace-rl select --sweep-json sweep.json --stop-trunc 0.08 --max-trunc-increase 0.05
```

## `trace-rl moe-basis`

Extracts the top-`k` orthonormal static Gram eigenvectors from a 3D MoE expert weight tensor (`trace_rl.core.moe_s16.compute_moe_gram_basis`) for `S16NativeExperts` compression.

```bash
trace-rl moe-basis --weight path/to/moe_layer.safetensors --rank 16 --out basis_s16.pt
```
