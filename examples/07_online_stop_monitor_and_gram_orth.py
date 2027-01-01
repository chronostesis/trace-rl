"""Runnable CPU walkthrough: OnlineStopMonitor (Paper 2) + GramOrth (Paper 3)."""
from __future__ import annotations

import torch

from trace_rl import (
    OnlineStopMonitor,
    StopSnapshot,
    compute_weight_gram_basis,
    gram_orth_damp_grad,
)


def main() -> None:
    print("=== 1. OnlineStopMonitor walkthrough ===")
    mon = OnlineStopMonitor(min_step=12, nll_patience=2, max_kl=0.25, max_trunc=0.08)
    trajectory = [
        StopSnapshot(step=6,  dev_nll=0.92, kl_vs_base=0.02, truncation_rate=0.01, zero_var_waste=0.30, alpha_ema=0.61, sqrt_v_k=0.72),
        StopSnapshot(step=12, dev_nll=0.81, kl_vs_base=0.05, truncation_rate=0.01, zero_var_waste=0.42, alpha_ema=0.64, sqrt_v_k=0.72),
        StopSnapshot(step=18, dev_nll=0.76, kl_vs_base=0.08, truncation_rate=0.02, zero_var_waste=0.55, alpha_ema=0.68, sqrt_v_k=0.72),
        StopSnapshot(step=24, dev_nll=0.762, kl_vs_base=0.11, truncation_rate=0.02, zero_var_waste=0.62, alpha_ema=0.71, sqrt_v_k=0.72),
        StopSnapshot(step=30, dev_nll=0.779, kl_vs_base=0.14, truncation_rate=0.03, zero_var_waste=0.68, alpha_ema=0.74, sqrt_v_k=0.72),
    ]
    for s in trajectory:
        d = mon.update(s)
        print(f"  step={s.step:2d} nll={s.dev_nll:.3f} -> stop={d.should_stop} ({d.reason}) best={d.best_step} op={d.recommended_operator}")

    print("\n=== 2. GramOrth FP32 gradient damping walkthrough ===")
    torch.manual_seed(0)
    experts = torch.randn(16, 32, 64)
    B16 = compute_weight_gram_basis(experts, rank=16)
    g = torch.randn(16, 32, 64)
    g_before = g.norm().item()
    gram_orth_damp_grad(g, B16, gamma=0.10)
    print(f"  basis shape={tuple(B16.shape)} | grad norm {g_before:.3f} -> {g.norm().item():.3f}")


if __name__ == "__main__":
    main()
