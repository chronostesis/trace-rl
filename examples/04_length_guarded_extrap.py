"""Example 4: TRACE ev * R^2 SNR-gated extrapolation & LengthGuard selection.

Generates a synthetic 2-layer model where one layer has a coherent rank-1
trajectory and the other is pure random drift, then runs
``Rank1SNRExtrapolator``, ``LengthGuardSelector``, and
``recommend_dev_size_and_cap``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from trace_rl.core.fp32_tracker import save_fp32_snapshot
from trace_rl.core.length_guard import (
    LengthGuardSelector,
    recommend_dev_size_and_cap,
)
from trace_rl.core.snr_gate import Rank1SNRExtrapolator


def main() -> None:
    torch.manual_seed(123)
    base = {
        "layers.0.mlp.up_proj.weight": torch.randn(32, 32),
        "layers.1.mlp.up_proj.weight": torch.randn(32, 32),
    }
    u_coherent = torch.randn_like(base["layers.0.mlp.up_proj.weight"])
    u_coherent /= u_coherent.norm()

    obs_steps = [10, 20, 30]
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        rw_noise = torch.zeros_like(base["layers.1.mlp.up_proj.weight"])
        for step in obs_steps:
            # Layer 0: strong rank-1 linear drift with tiny noise
            w0 = base["layers.0.mlp.up_proj.weight"] + (0.01 * step) * u_coherent
            w0 = w0 + 0.005 * torch.randn_like(w0)
            # Layer 1: pure random walk (no consistent drift)
            rw_noise = rw_noise + 0.05 * torch.randn_like(rw_noise)
            w1 = base["layers.1.mlp.up_proj.weight"] + rw_noise
            p = Path(tmp) / f"step_{step}.pt"
            save_fp32_snapshot(
                {"layers.0.mlp.up_proj.weight": w0, "layers.1.mlp.up_proj.weight": w1},
                p,
            )
            paths.append(p)

        extrap = Rank1SNRExtrapolator(r2_thresh=0.50, snr_gate=True)
        _, stats = extrap.fit_and_extrapolate(
            base, paths, obs_steps, target_step=45.0, out_dtype=torch.float32
        )

    rec = recommend_dev_size_and_cap(headroom="medium")
    selector = LengthGuardSelector(max_trunc_increase=rec["max_trunc_increase"])
    sweep_rows = [
        {"target_step": 30, "val_final_pass@1": 0.62, "val_truncation_rate": 0.03},
        {"target_step": 45, "val_final_pass@1": 0.68, "val_truncation_rate": 0.06},
        {"target_step": 60, "val_final_pass@1": 0.71, "val_truncation_rate": 0.22},
    ]
    best_step, meta = selector.select(sweep_rows, stop_trunc_rate=0.03)

    print("=== TRACE Rank-1 SNR Gate & LengthGuard ===")
    print(f"FitStats: tensors={stats.n_tensors}, mean_R2={stats.mean_r2:.4f}, "
          f"mean_ev={stats.mean_ev:.4f}, mean_gate={stats.mean_gate:.4f}, "
          f"active={stats.n_gated_active}/{stats.n_tensors}")
    print(f"Recommended dev_size={rec['dev_size']}, max_trunc_increase={rec['max_trunc_increase']}")
    print(f"Selected target_step={best_step:.0f} (score={meta['selected_score']:.2f}, "
          f"trunc={meta['selected_trunc_rate']:.2f} <= cap {meta['trunc_cap']:.2f})")


if __name__ == "__main__":
    main()
