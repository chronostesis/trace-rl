"""Unit tests for zero-I/O OnlineHorizonEMA and two-stage AdaptiveGroupProbe."""

from __future__ import annotations

import math

import pytest
import torch

from trace_rl import AdaptiveGroupProbe, CrossStepGroupAllocator, OnlineHorizonEMA
from trace_rl.core.ema import _theorem_6d_diagnostics


def test_online_ema_matches_batch_mean_fp32() -> None:
    torch.manual_seed(2026)
    base = {
        "layer0.weight": torch.randn(16, 12, dtype=torch.float32),
        "layer1.weight": torch.randn(8, 16, dtype=torch.float32),
    }
    params = {k: v.clone() for k, v in base.items()}
    target_steps = [10, 20, 30]
    ema = OnlineHorizonEMA(target_steps, accum_device="cpu")
    snaps: list[dict[str, torch.Tensor]] = []

    for step in range(1, 35):
        for k in params:
            params[k] = params[k] + 0.02 * torch.randn_like(params[k])
        updated = ema.maybe_update(step, params)
        assert updated == (step in target_steps)
        if step in target_steps:
            snaps.append({k: v.clone() for k, v in params.items()})
            # Duplicate update at the same step must be ignored safely.
            assert not ema.maybe_update(step, params)

    assert ema.count == 3
    assert ema.seen_steps == [10, 20, 30]

    got_fp32 = ema.finalize_mean(out_dtype=torch.float32)
    for k in base:
        ref = sum(s[k] for s in snaps) / 3.0
        max_err = float((got_fp32[k] - ref).abs().max().item())
        assert max_err < 1e-6, f"{k}: max_err={max_err}"

    ema.reset()
    assert ema.count == 0
    assert ema.seen_steps == []
    with pytest.raises(RuntimeError):
        ema.finalize_mean()


def test_online_ema_horizon_law_auto_switching() -> None:
    torch.manual_seed(7)
    base = {"w": torch.zeros(32, 32, dtype=torch.float32)}
    direction = torch.randn(32, 32, dtype=torch.float32)
    direction = direction / direction.norm()

    # Exact linear drift: alpha_ema = (1/3 + 2/3 + 1) / 3 = 2/3 = 0.6667 <= sqrt(v_3) = 0.7201
    ema_lin = OnlineHorizonEMA([10, 20, 30])
    for step, scale in [(10, 1.0 / 3.0), (20, 2.0 / 3.0), (30, 1.0)]:
        ema_lin.maybe_update(step, {"w": direction * scale})
    stop = {"w": direction * 1.0}
    out_lin, info_lin = ema_lin.finalize_horizon_aware(base, stop, mode="auto", out_dtype=torch.float32)
    diag3 = _theorem_6d_diagnostics(3, info_lin["alpha_ema"])
    assert math.isclose(diag3["concavity_crossover_alpha"], math.sqrt(14.0 / 27.0), rel_tol=1e-12)
    assert math.isclose(info_lin["alpha_ema"], 2.0 / 3.0, rel_tol=1e-5)
    assert info_lin["regime"] == "linear"
    assert info_lin["selected_operator"] == "prefix_ema"
    assert math.isclose(float(out_lin["w"].norm().item()), 2.0 / 3.0, rel_tol=1e-5)

    # Concave drift: alpha_ema = (0.7 + 0.9 + 1.0) / 3 = 0.8667 > sqrt(v_3) = 0.7201
    ema_conc = OnlineHorizonEMA([10, 20, 30])
    for step, scale in [(10, 0.7), (20, 0.9), (30, 1.0)]:
        ema_conc.maybe_update(step, {"w": direction * scale})
    out_conc, info_conc = ema_conc.finalize_horizon_aware(base, stop, mode="auto", out_dtype=torch.float32)
    assert info_conc["alpha_ema"] > info_conc["concavity_crossover_alpha"]
    assert info_conc["regime"] == "concave"
    assert info_conc["selected_operator"] == "norm_matched_ema"
    assert math.isclose(float(out_conc["w"].norm().item()), 1.0, rel_tol=1e-5)

    # Explicit override works
    out_ov, info_ov = ema_conc.finalize_horizon_aware(base, stop, mode="prefix_ema", out_dtype=torch.float32)
    assert info_ov["selected_operator"] == "prefix_ema"
    assert math.isclose(float(out_ov["w"].norm().item()), (0.7 + 0.9 + 1.0) / 3.0, rel_tol=1e-5)


def test_adaptive_group_probe_skip_expand_and_telemetry() -> None:
    probe = AdaptiveGroupProbe(g_probe=2, g_full=4)
    # 4 prompts: all-0 (skip), all-1 (skip), mixed 1/0 (expand), mixed 0.5/0 (expand)
    s1_rewards = [
        [0.0, 0.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.5, 0.0],
    ]
    expand_idx = probe.select_expand_indices(s1_rewards)
    assert expand_idx == [2, 3]

    tel = probe.telemetry()
    assert tel["total_prompts"] == 4
    assert tel["skipped_prompts"] == 2
    assert tel["expanded_prompts"] == 2
    assert math.isclose(tel["prompt_skip_rate"], 0.5, rel_tol=1e-12)
    assert tel["stage1_rollouts"] == 8
    assert tel["stage2_rollouts"] == 4
    assert tel["actual_rollouts"] == 12
    assert tel["std_equiv_rollouts"] == 16
    assert math.isclose(tel["rollout_saving_frac"], 0.25, rel_tol=1e-12)

    # Second batch: 100% zero-variance -> cumulative saving rises
    assert probe.select_expand_indices([[1.0, 1.0], [0.0, 0.0]]) == []
    tel2 = probe.telemetry()
    assert tel2["total_prompts"] == 6
    assert tel2["skipped_prompts"] == 4
    assert tel2["actual_rollouts"] == 16
    assert tel2["std_equiv_rollouts"] == 24
    assert math.isclose(tel2["rollout_saving_frac"], 1.0 / 3.0, rel_tol=1e-12)

    # Standardized advantages
    assert AdaptiveGroupProbe.compute_group_advantages([1.0, 1.0, 1.0, 1.0]) is None
    adv = AdaptiveGroupProbe.compute_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert adv is not None and len(adv) == 4
    assert abs(sum(adv)) < 1e-6
    assert math.isclose(adv[0], 1.0, rel_tol=1e-5)
    assert math.isclose(adv[1], -1.0, rel_tol=1e-5)


def test_adaptive_group_probe_validation() -> None:
    with pytest.raises(ValueError):
        AdaptiveGroupProbe(g_probe=1, g_full=4)
    with pytest.raises(ValueError):
        AdaptiveGroupProbe(g_probe=4, g_full=4)
    with pytest.raises(ValueError):
        OnlineHorizonEMA([])


def test_cross_step_group_allocator_and_selective_turn1() -> None:
    alloc = CrossStepGroupAllocator(g_active=4, g_zero_var=2, max_repairs_per_prompt=2)
    # First epoch: unseen prompts all get g_active=4
    assert alloc.allocate(["p1", "p2", "p3"]) == [4, 4, 4]
    flags = alloc.update(
        ["p1", "p2", "p3"],
        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]],
    )
    assert flags == [False, False, True]

    # Second epoch: p1 and p2 downsized to 2, p3 stays 4, new p4 gets 4
    sizes = alloc.allocate(["p1", "p2", "p3", "p4"])
    assert sizes == [2, 2, 4, 4]

    # Selective Turn-1: prompt 0 mixed (skip repair), prompt 1 all fail (capped 2), prompt 2 all fail g=2 (repair 2)
    sel = alloc.select_turn1_indices(
        passed_flags=[True, False, False, False, False, False, False, False],
        prompt_indices=[0, 0, 1, 1, 1, 1, 2, 2],
        n_prompts=3,
    )
    assert sel == [2, 3, 6, 7]

    tel = alloc.telemetry()
    assert tel["total_prompts"] == 7
    assert tel["downsized_prompts"] == 2
    assert math.isclose(tel["turn0_saving_frac"], 4.0 / 28.0, rel_tol=1e-12)
    assert tel["turn1_all_failed"] == 7
    assert tel["turn1_selected"] == 4
    assert math.isclose(tel["turn1_saving_frac"], 3.0 / 7.0, rel_tol=1e-12)

    with pytest.raises(ValueError):
        CrossStepGroupAllocator(g_active=2, g_zero_var=4)
    with pytest.raises(ValueError):
        CrossStepGroupAllocator(g_active=4, g_zero_var=1)
