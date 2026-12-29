"""Example 6: Zero-disk-I/O OnlineHorizonEMA and CrossStepGroupAllocator.

Demonstrates two v0.3+ cost-control primitives on synthetic CPU data:

1. ``OnlineHorizonEMA`` accumulates snapshots strictly in FP32 on CPU (zero
   disk checkpoint writes) and applies the Theorem 6D crossover criterion to
   auto-select ``prefix_ema`` vs ``norm_matched_ema``.
2. ``CrossStepGroupAllocator`` eliminates the serial second-stage decode launch
   by downsizing previously zero-variance prompts inside a single batched
   Turn-0 decode call (``g_active=4 -> g_zero_var=2``) and gating Turn-1
   repairs strictly to all-failed prompts (capped per prompt).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from trace_rl import CrossStepGroupAllocator, OnlineHorizonEMA


def demo_online_horizon_ema() -> None:
    torch.manual_seed(0)
    model = nn.Linear(64, 32, bias=False)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    u_star = torch.randn_like(base_state["weight"])
    u_star /= u_star.norm()

    save_steps = [10, 20, 30]
    gamma = 0.08  # concave saturation regime (gamma * T = 2.4)
    online_ema = OnlineHorizonEMA(snapshot_steps=save_steps, accum_device="cpu")

    with torch.no_grad():
        for step in range(1, 31):
            amp = 0.4 * (1.0 - math.exp(-gamma * step))
            noise = 0.002 * torch.randn_like(u_star)
            model.weight.copy_(base_state["weight"] + amp * u_star + noise)
            online_ema.maybe_update(step, model.state_dict())

        stop_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    selected_state, info = online_ema.finalize_horizon_aware(
        base_params=base_state,
        stop_params=stop_state,
        mode="auto",
        out_dtype=torch.float32,
    )

    print("=== 1) OnlineHorizonEMA (Zero Disk I/O, FP32 CPU) ===")
    print(f"Accumulated steps  : {info['seen_steps']} (count={online_ema.count})")
    print(f"alpha_ema          : {info['alpha_ema']:.4f} (crossover={info['concavity_crossover_alpha']:.4f})")
    print(f"Detected regime    : {info['regime']} -> selected={info['selected_operator']}")
    print(f"cos(stop, ema)     : {info['cos_stop_ema']:.4f}")
    print(f"Output tensor norm : {selected_state['weight'].norm().item():.4f}")


def demo_cross_step_allocator() -> None:
    allocator = CrossStepGroupAllocator(
        g_active=4,
        g_zero_var=2,
        max_repairs_per_prompt=2,
    )
    prompt_ids = [f"p{i}" for i in range(8)]

    # Epoch 1: unseen prompts all receive g_active=4.
    # Suppose 5 of 8 prompts produce zero reward variance (all pass or all fail).
    epoch1_rewards = [
        [1.0, 1.0, 1.0, 1.0],  # p0: all pass (zero variance)
        [0.0, 0.0, 0.0, 0.0],  # p1: all fail (zero variance -> Turn-1 candidate)
        [1.0, 0.0, 1.0, 0.0],  # p2: active
        [1.0, 1.0, 1.0, 1.0],  # p3: all pass (zero variance)
        [0.0, 0.0, 0.0, 0.0],  # p4: all fail (zero variance -> Turn-1 candidate)
        [0.0, 1.0, 0.0, 0.0],  # p5: active
        [1.0, 1.0, 1.0, 1.0],  # p6: all pass (zero variance)
        [1.0, 0.0, 0.0, 1.0],  # p7: active
    ]

    # Epoch 2: single batched Turn-0 decode automatically downsizes p0, p1, p3, p4, p6 to g=2.
    epoch2_rewards_by_size = {
        "p0": [1.0, 1.0],
        "p1": [0.0, 0.0],
        "p2": [1.0, 0.0, 0.0, 1.0],
        "p3": [1.0, 1.0],
        "p4": [0.0, 0.0],
        "p5": [0.0, 0.0, 1.0, 0.0],
        "p6": [1.0, 1.0],
        "p7": [1.0, 0.0, 1.0, 0.0],
    }

    print("\n=== 2) CrossStepGroupAllocator (Single-Batch, Zero Extra Launch) ===")
    for epoch in (1, 2):
        sizes = allocator.allocate(prompt_ids)
        if epoch == 1:
            rewards_by_prompt = epoch1_rewards
        else:
            rewards_by_prompt = [epoch2_rewards_by_size[pid] for pid in prompt_ids]
            assert all(len(r) == s for r, s in zip(rewards_by_prompt, sizes))

        passed_flags: list[bool] = []
        prompt_indices: list[int] = []
        for bi, group in enumerate(rewards_by_prompt):
            for r in group:
                passed_flags.append(r > 0.5)
                prompt_indices.append(bi)

        t1_idx = allocator.select_turn1_indices(
            passed_flags=passed_flags,
            prompt_indices=prompt_indices,
            n_prompts=len(prompt_ids),
        )
        active_flags = allocator.update(prompt_ids, rewards_by_prompt)
        print(
            f"Epoch {epoch}: sizes={sizes} (sum={sum(sizes)}) "
            f"| active={sum(active_flags)}/{len(prompt_ids)} "
            f"| turn1_selected={len(t1_idx)}"
        )

    tel = allocator.telemetry()
    print(
        f"Telemetry: downsize_rate={tel['downsize_rate']*100:.1f}% "
        f"| turn0_saving={tel['turn0_saving_frac']*100:.1f}% "
        f"({tel['allocated_rollouts']}/{tel['std_equiv_rollouts']}) "
        f"| turn1_saving={tel['turn1_saving_frac']*100:.1f}% "
        f"({tel['turn1_selected']}/{tel['turn1_all_failed']})"
    )


def main() -> None:
    demo_online_horizon_ema()
    demo_cross_step_allocator()


if __name__ == "__main__":
    main()
