from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from trace_rl.core.ema import (
    apply_norm_matched_ema,
    apply_radial_shrinkage,
    compute_ema_geometry,
    streaming_prefix_ema,
)


def test_streaming_prefix_ema_matches_exact_mean(tmp_path: Path) -> None:
    torch.manual_seed(0)
    snaps = [
        {"a": torch.randn(4, 6), "b": torch.randn(3, 5)}
        for _ in range(4)
    ]
    paths = []
    for i, sd in enumerate(snaps):
        p = tmp_path / f"s{i}.pt"
        torch.save(sd, p)
        paths.append(p)

    ema_fp32 = streaming_prefix_ema(paths, out_dtype=torch.float32)
    ema_bf16 = streaming_prefix_ema(paths, out_dtype=torch.bfloat16)
    for k in ("a", "b"):
        expected = sum(s[k] for s in snaps) / len(snaps)
        assert torch.allclose(ema_fp32[k], expected, atol=1e-6)
        assert ema_bf16[k].dtype == torch.bfloat16
        assert torch.equal(ema_bf16[k], expected.to(torch.bfloat16))


def test_compute_ema_geometry_and_theorem_6d() -> None:
    # Pure linear drift: step k/K along unit direction v
    torch.manual_seed(42)
    base = {"w": torch.zeros(16, 16, dtype=torch.float32)}
    v = torch.randn(16, 16, dtype=torch.float32)
    v = v / v.norm()

    for k in (3, 6):
        snaps = [{"w": (i / k) * v} for i in range(1, k + 1)]
        ema = {"w": sum(s["w"] for s in snaps) / k}
        geom = compute_ema_geometry(base, snaps[-1], ema, k_steps=k)

        ref_alpha = (k + 1) / (2 * k)
        ref_vf = (k + 1) * (2 * k + 1) / (6 * k * k)
        assert math.isclose(geom["norm_stop"], 1.0, rel_tol=1e-6)
        assert math.isclose(geom["alpha_ema"], ref_alpha, rel_tol=1e-6)
        assert math.isclose(geom["cos_stop_ema"], 1.0, rel_tol=1e-6)
        assert math.isclose(geom["linear_alpha_ref"], ref_alpha, rel_tol=1e-12)
        assert math.isclose(geom["variance_factor"], ref_vf, rel_tol=1e-12)
        assert math.isclose(geom["variance_cut_pct"], (1.0 - ref_vf) * 100.0, rel_tol=1e-12)
        assert math.isclose(geom["concavity_crossover_alpha"], math.sqrt(ref_vf), rel_tol=1e-12)
        assert geom["regime"] == "linear"

    # Strongly concave trajectory: alpha_ema > sqrt(v_K)
    k = 3
    snaps_conc = [{"w": (1.0 - math.exp(-5.0 * i / k)) * v} for i in range(1, k + 1)]
    ema_conc = {"w": sum(s["w"] for s in snaps_conc) / k}
    geom_conc = compute_ema_geometry(base, snaps_conc[-1], ema_conc, k_steps=k)
    assert geom_conc["alpha_ema"] > geom_conc["concavity_crossover_alpha"]
    assert geom_conc["regime"] == "concave"


def test_radial_shrinkage_and_norm_matched_ema() -> None:
    torch.manual_seed(7)
    base = {"w": torch.randn(8, 8)}
    stop = {"w": base["w"] + torch.randn(8, 8) * 0.5}
    ema = {"w": base["w"] + 0.6 * (stop["w"] - base["w"]) + torch.randn(8, 8) * 0.1}

    shrunk = apply_radial_shrinkage(base, stop, alpha=0.5, out_dtype=torch.float32)
    assert torch.allclose(shrunk["w"], base["w"] + 0.5 * (stop["w"] - base["w"]), atol=1e-6)

    nm = apply_norm_matched_ema(base, stop, ema, out_dtype=torch.float32)
    norm_stop = float((stop["w"] - base["w"]).norm())
    norm_nm = float((nm["w"] - base["w"]).norm())
    assert math.isclose(norm_nm, norm_stop, rel_tol=1e-5)

    with pytest.raises(ValueError):
        streaming_prefix_ema([])
