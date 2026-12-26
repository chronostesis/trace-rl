"""Example 3: BF16 quantization deadzone audit (Pillar 5).

Constructs a synthetic small-update RLVR tensor, rounds it to BF16, runs
``audit_bf16_deadzone``, prints the exact ULP step histogram, and compares the
empirical zero fraction against ``polar_zero_fraction(rho)``.
"""

from __future__ import annotations

import math

import torch

from trace_rl.core.bf16_audit import audit_bf16_deadzone, polar_zero_fraction


def main() -> None:
    torch.manual_seed(7)
    # Typical early-RLVR update magnitude relative to pretrained weights
    alpha_mid = 2.0 ** -8            # midpoint BF16 half-ULP scale
    c_bar = 1.0 / (2.0 * math.log(2.0))
    rho = 0.35                       # sub-ULP regime: most updates vanish in BF16

    w_base = torch.randn(512, 512, dtype=torch.float32).to(torch.bfloat16)
    delta_fp32 = torch.randn(512, 512, dtype=torch.float32) * (rho * c_bar * alpha_mid)
    w_bf16_next = (w_base.to(torch.float32) + delta_fp32).to(torch.bfloat16)
    w_fp32_next = w_base.to(torch.float32) + delta_fp32

    base_sd = {"layer0.self_attn.q_proj.weight": w_base}
    bf16_sd = {"layer0.self_attn.q_proj.weight": w_bf16_next}
    fp32_sd = {"layer0.self_attn.q_proj.weight": w_fp32_next}

    res_bf16 = audit_bf16_deadzone(base_sd, bf16_sd)
    res_fp32 = audit_bf16_deadzone(base_sd, fp32_sd)
    pred_zero = polar_zero_fraction(rho)

    print("=== BF16 Quantization Deadzone Audit ===")
    print(f"Target rho                : {rho:.3f}")
    print(f"Theory polar zero law     : {pred_zero:.4f}")
    print(f"BF16 observed zero frac   : {res_bf16['frac_zero_delta']:.4f}")
    print(f"FP32 observed zero frac   : {res_fp32['frac_zero_delta']:.4f}")
    print(f"Surviving weight energy   : {res_bf16['s2_frac_on_nz']:.4f} (BF16) vs {res_fp32['s2_frac_on_nz']:.4f} (FP32)")
    print(f"Capacity metric d * A_u   : {res_bf16['d_times_A_u']:.4f}")
    print("BF16 nonzero ULP histogram:")
    for bucket, count in res_bf16["ulp_histogram"].items():
        print(f"  {bucket:>10s} ULP : {count:7d}")


if __name__ == "__main__":
    main()
