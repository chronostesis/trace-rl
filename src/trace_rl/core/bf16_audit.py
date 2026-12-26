"""BF16 quantization deadzone and anti-correlation auditing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from trace_rl.core.fp32_tracker import coerce_state_dict, is_target_2d_tensor

ULP_BUCKET_LABELS: tuple[str, ...] = (
    "<0.25",
    "0.25-0.75",
    "0.75-1.5",
    "1.5-2.5",
    "2.5-5.0",
    ">=5.0",
)


def polar_zero_fraction(rho: float | np.ndarray) -> float | np.ndarray:
    """Analytic polar zero-delta fraction ``1 - (2/pi) * arctan(rho)`` under BF16 rounding."""
    if isinstance(rho, (int, float, np.floating, np.integer)):
        return float(1.0 - (2.0 / math.pi) * math.atan(float(rho)))
    arr = np.asarray(rho, dtype=np.float64)
    return 1.0 - (2.0 / math.pi) * np.arctan(arr)


@torch.no_grad()
def audit_bf16_deadzone(
    base_dict_or_path: str | Path | Mapping[str, torch.Tensor],
    ckpt_dict_or_path: str | Path | Mapping[str, torch.Tensor],
    keys: list[str] | None = None,
) -> dict[str, Any]:
    """Audit BF16 zero-delta sparsity, ULP step histogram, and ``Q_u`` anti-correlation.

    Accumulates exact moments in FP64 one tensor at a time. If ``keys`` is omitted,
    audits all common 2-D attention/MLP tensors (falling back to all common tensors
    if none match the standard transformer naming convention).
    """
    base = coerce_state_dict(base_dict_or_path, keys=keys)
    ckpt = coerce_state_dict(ckpt_dict_or_path, keys=keys)

    common_keys = sorted(set(base.keys()) & set(ckpt.keys()))
    if keys is None:
        target_keys = [
            k for k in common_keys if is_target_2d_tensor(k, tuple(base[k].shape))
        ]
        if not target_keys:
            target_keys = common_keys
    else:
        target_keys = [k for k in keys if k in base and k in ckpt]

    if not target_keys:
        raise ValueError("No common keys found between base and checkpoint states")

    total_d = 0
    total_zero_u = 0
    total_nz_u = 0
    total_s2 = 0.0
    total_u2 = 0.0
    total_s2_u2 = 0.0
    sum_s2_on_nz_u = 0.0
    sum_a_raw = 0.0
    ulp_counts = np.zeros(len(ULP_BUCKET_LABELS), dtype=np.int64)
    bf16_ulp = 2.0 ** -7

    for k in target_keys:
        s = base[k].to(torch.float64)
        u = ckpt[k].to(torch.float64) - s
        d_t = int(s.numel())
        s2 = s * s
        u2 = u * u
        nz_mask = u != 0.0
        nz_u = int(nz_mask.sum().item())
        zero_u = d_t - nz_u

        s2_t = float(s2.sum().item())
        u2_t = float(u2.sum().item())
        s2u2_t = float((s2 * u2).sum().item())
        s2_nz_t = float(s2[nz_mask].sum().item()) if nz_u > 0 else 0.0
        w_t = (u2_t / s2_t) if s2_t > 0.0 else 0.0
        sum_a_raw += w_t * s2u2_t

        if nz_u > 0:
            s_abs_nz = s[nz_mask].abs()
            u_abs_nz = u[nz_mask].abs()
            valid = s_abs_nz > 0.0
            if int(valid.sum().item()) > 0:
                rel_ulp = (u_abs_nz[valid] / (s_abs_nz[valid] * bf16_ulp)).numpy()
                ulp_counts[0] += int((rel_ulp < 0.25).sum())
                ulp_counts[1] += int(((rel_ulp >= 0.25) & (rel_ulp < 0.75)).sum())
                ulp_counts[2] += int(((rel_ulp >= 0.75) & (rel_ulp < 1.5)).sum())
                ulp_counts[3] += int(((rel_ulp >= 1.5) & (rel_ulp < 2.5)).sum())
                ulp_counts[4] += int(((rel_ulp >= 2.5) & (rel_ulp < 5.0)).sum())
                ulp_counts[5] += int((rel_ulp >= 5.0).sum())

        total_d += d_t
        total_zero_u += zero_u
        total_nz_u += nz_u
        total_s2 += s2_t
        total_u2 += u2_t
        total_s2_u2 += s2u2_t
        sum_s2_on_nz_u += s2_nz_t
        del s, u, s2, u2

    frac_zero_delta = total_zero_u / total_d if total_d > 0 else 0.0
    s2_frac_on_nz = sum_s2_on_nz_u / total_s2 if total_s2 > 0.0 else 0.0
    a_u_exact = sum_a_raw / (total_u2 * total_u2) if total_u2 > 0.0 else 0.0
    d_times_a_u = total_d * a_u_exact
    global_anti_corr = (
        total_d * total_s2_u2 / (total_s2 * total_u2)
        if (total_s2 > 0.0 and total_u2 > 0.0)
        else 0.0
    )
    ulp_histogram = {
        label: int(count) for label, count in zip(ULP_BUCKET_LABELS, ulp_counts.tolist())
    }

    return {
        "n_tensors": len(target_keys),
        "n_params": total_d,
        "frac_zero_delta": frac_zero_delta,
        "frac_nonzero_delta": total_nz_u / total_d if total_d > 0 else 0.0,
        "ulp_histogram": ulp_histogram,
        "s2_frac_on_nz": s2_frac_on_nz,
        "A_u_exact": a_u_exact,
        "d_times_A_u": d_times_a_u,
        "global_anti_corr": global_anti_corr,
        "norm_base": math.sqrt(max(0.0, total_s2)),
        "norm_delta": math.sqrt(max(0.0, total_u2)),
        "rel_delta": math.sqrt(total_u2 / total_s2) if total_s2 > 0.0 else 0.0,
    }
