from __future__ import annotations

import math
from pathlib import Path

import torch

import trace_rl
import trace_rl.core
from trace_rl.core.ema import (
    _theorem_6d_diagnostics,
    apply_norm_matched_ema,
    compute_ema_geometry,
    horizon_aware_prefix_ema,
    streaming_prefix_ema,
)


def _save_snapshots(tmp_path: Path, snaps: list[dict[str, torch.Tensor]]) -> list[Path]:
    paths: list[Path] = []
    for i, state in enumerate(snaps):
        path = tmp_path / f"step_{i}.pt"
        torch.save(state, path)
        paths.append(path)
    return paths


def test_theorem_6d_recommended_operator_exact_key_and_regimes() -> None:
    k = 3
    vf = (k + 1) * (2 * k + 1) / (6 * k * k)
    crossover = math.sqrt(vf)

    linear = _theorem_6d_diagnostics(k, 0.65)
    concave = _theorem_6d_diagnostics(k, crossover + 1e-6)
    at_boundary = _theorem_6d_diagnostics(k, linear["concavity_crossover_alpha"])

    # Exact requested key and branch mapping.
    assert linear["regime"] == "linear"
    assert linear["recommended_operator"] == "prefix_ema"
    assert concave["regime"] == "concave"
    assert concave["recommended_operator"] == "norm_matched_ema"
    # Strict inequality: alpha_ema == crossover stays in the linear regime.
    assert at_boundary["regime"] == "linear"
    assert at_boundary["recommended_operator"] == "prefix_ema"

    # Backwards compatibility: every legacy key remains intact with exact values.
    legacy_keys = {
        "k_steps",
        "linear_alpha_ref",
        "variance_factor",
        "variance_cut_pct",
        "concavity_crossover_alpha",
        "regime",
    }
    for diag in (linear, concave):
        assert legacy_keys <= set(diag)
        assert "recommended_operator" in diag
        assert diag["k_steps"] == k
        assert math.isclose(diag["linear_alpha_ref"], (k + 1) / (2 * k), rel_tol=1e-12)
        assert math.isclose(diag["variance_factor"], vf, rel_tol=1e-12)
        assert math.isclose(diag["variance_cut_pct"], (1.0 - vf) * 100.0, rel_tol=1e-12)
        assert math.isclose(diag["concavity_crossover_alpha"], crossover, rel_tol=1e-12)


def test_horizon_aware_prefix_ema_linear_branch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    k = 3
    base = {
        "w": torch.zeros(8, 8, dtype=torch.float32),
        "b": torch.zeros(4, dtype=torch.float32),
    }
    v = torch.randn(8, 8, dtype=torch.float32)
    v = v / v.norm()
    snaps = [
        {"w": (i / k) * v, "b": torch.full((4,), i / k, dtype=torch.float32)}
        for i in range(1, k + 1)
    ]
    paths = _save_snapshots(tmp_path, snaps)

    selected, geom = horizon_aware_prefix_ema(
        base, snaps[-1], paths, out_dtype=torch.float32
    )

    assert geom["regime"] == "linear"
    assert geom["recommended_operator"] == "prefix_ema"
    assert geom["selected_operator"] == "prefix_ema"
    assert geom["k_steps"] == k  # k_steps=None defaults to len(ckpt_paths)
    assert geom["n_tensors"] == 2
    assert math.isclose(geom["alpha_ema"], (k + 1) / (2 * k), rel_tol=1e-5)

    ema_ref = streaming_prefix_ema(paths, out_dtype=torch.float32)
    for key in base:
        assert torch.allclose(selected[key], ema_ref[key], atol=1e-6)

    # Optional key subset and dtype plumbing.
    selected_w, geom_w = horizon_aware_prefix_ema(
        base, snaps[-1], paths, keys=["w"], out_dtype=torch.bfloat16
    )
    assert set(selected_w) == {"w"}
    assert selected_w["w"].dtype == torch.bfloat16
    assert geom_w["n_tensors"] == 1


def test_horizon_aware_prefix_ema_concave_branch_norm_matched(tmp_path: Path) -> None:
    torch.manual_seed(1)
    k = 3
    base = {"w": torch.zeros(16, dtype=torch.float64)}
    v = torch.randn(16, dtype=torch.float64)
    v = v / v.norm()
    snaps = [
        {"w": (1.0 - math.exp(-5.0 * i / k)) * v} for i in range(1, k + 1)
    ]
    paths = _save_snapshots(tmp_path, snaps)
    stop = snaps[-1]

    selected, geom = horizon_aware_prefix_ema(
        base, stop, paths, k_steps=k, out_dtype=torch.float32
    )

    assert geom["regime"] == "concave"
    assert geom["recommended_operator"] == "norm_matched_ema"
    assert geom["selected_operator"] == "norm_matched_ema"
    assert geom["alpha_ema"] > geom["concavity_crossover_alpha"]
    assert geom["k_steps"] == k

    # Norm preservation: ||selected - base|| == ||stop - base||.
    norm_stop = float((stop["w"] - base["w"]).norm())
    norm_selected = float((selected["w"] - base["w"]).norm())
    assert math.isclose(norm_selected, norm_stop, rel_tol=1e-5)

    ema_dict = streaming_prefix_ema(paths, out_dtype=torch.float32)
    expected = apply_norm_matched_ema(base, stop, ema_dict, out_dtype=torch.float32)
    assert torch.allclose(selected["w"], expected["w"], atol=1e-6)
    assert not torch.allclose(selected["w"], ema_dict["w"], atol=1e-4)


def test_horizon_aware_prefix_ema_exports_and_geometry_compat() -> None:
    assert trace_rl.horizon_aware_prefix_ema is horizon_aware_prefix_ema
    assert trace_rl.core.horizon_aware_prefix_ema is horizon_aware_prefix_ema
    assert "horizon_aware_prefix_ema" in trace_rl.__all__
    assert "horizon_aware_prefix_ema" in trace_rl.core.__all__
    assert trace_rl.__version__ == "0.4.0"

    # compute_ema_geometry surfaces recommended_operator alongside legacy keys.
    base = {"w": torch.zeros(4)}
    stop = {"w": torch.ones(4)}
    ema = {"w": torch.full((4,), 0.9)}
    geom = compute_ema_geometry(base, stop, ema, k_steps=3)
    assert geom["regime"] == "concave"
    assert geom["recommended_operator"] == "norm_matched_ema"
