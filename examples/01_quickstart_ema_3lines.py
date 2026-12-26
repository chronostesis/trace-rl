"""Example 1: Quickstart PrefixEMA in 3 lines with Theorem 6D diagnostics.

Demonstrates ``TraceHook``, ``streaming_prefix_ema``, and ``compute_ema_geometry``
on a tiny synthetic CPU model with a concave saturating update trajectory.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from trace_rl.core.ema import compute_ema_geometry, streaming_prefix_ema
from trace_rl.integrations.pytorch_loop import TraceHook


def main() -> None:
    torch.manual_seed(0)
    # Build a tiny linear model and a unit signal direction u*
    model = nn.Linear(64, 32, bias=False)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    u_star = torch.randn_like(base_state["weight"])
    u_star /= u_star.norm()

    save_steps = [10, 20, 30]
    gamma = 0.08  # concave saturation rate (gamma * T = 2.4 > tau*_3 ~= 0.728)

    with tempfile.TemporaryDirectory() as tmp:
        save_dir = Path(tmp) / "snaps"
        # 1. Attach TraceHook inside any PyTorch loop
        hook = TraceHook(save_dir=save_dir, save_steps=save_steps, mode="ema")

        with torch.no_grad():
            for step in range(1, 31):
                amp = 0.4 * (1.0 - math.exp(-gamma * step))
                noise = 0.002 * torch.randn_like(u_star)
                model.weight.copy_(base_state["weight"] + amp * u_star + noise)
                hook.step(step, model)

        # 2. Finalize EMA checkpoint in-place (streams one snapshot at a time)
        stop_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_state, meta = hook.finalize(model=model, out_dtype=torch.float32)

        # Or call streaming_prefix_ema directly on saved snapshot paths:
        snap_paths = [p for _, p in hook.tracker.snapshot_paths()]
        ema_direct = streaming_prefix_ema(snap_paths, out_dtype=torch.float32)
        assert torch.allclose(ema_state["weight"], ema_direct["weight"])

        # 3. Inspect Theorem 6D variance cut and linear/concave regime readout
        geom = compute_ema_geometry(
            base_state, stop_state, ema_state, k_steps=len(save_steps)
        )

    print("=== PrefixEMA Quickstart (Theorem 6D) ===")
    print(f"Snapshots averaged : {meta['n_snapshots']} steps={meta['steps']}")
    print(f"alpha_ema          : {geom['alpha_ema']:.4f} (linear ref={geom['linear_alpha_ref']:.4f})")
    print(f"Crossover sqrt(vK) : {geom['concavity_crossover_alpha']:.4f}")
    print(f"Detected regime    : {geom['regime']}")
    print(f"Variance factor vK : {geom['variance_factor']:.4f} ({geom['variance_cut_pct']:.2f}% cut vs stop)")
    print(f"cos(stop, ema)     : {geom['cos_stop_ema']:.4f}")


if __name__ == "__main__":
    main()
