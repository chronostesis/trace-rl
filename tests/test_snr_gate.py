from __future__ import annotations

from pathlib import Path

import pytest
import torch

from trace_rl.core.snr_gate import FitStats, Rank1SNRExtrapolator


def test_rank1_extrap_exact_linear_recovery(tmp_path: Path) -> None:
    torch.manual_seed(0)
    w0 = torch.randn(8, 12)
    u = torch.randn(8, 12)
    u = u / u.norm()
    base = {"layers.0.self_attn.q_proj.weight": w0}

    paths = []
    steps = [10.0, 20.0, 30.0]
    for s in steps:
        p = tmp_path / f"step_{int(s)}.pt"
        torch.save({"layers.0.self_attn.q_proj.weight": w0 + (s / 30.0) * u}, p)
        paths.append(p)

    ext = Rank1SNRExtrapolator(r2_thresh=0.50, snr_gate=True)
    pred, stats = ext.fit_and_extrapolate(
        base, paths, steps, target_step=60.0, out_dtype=torch.float32
    )
    assert isinstance(stats, FitStats)
    assert stats.n_tensors == 1
    assert stats.n_gated_active == 1
    assert stats.mean_r2 > 0.9999
    assert stats.mean_ev > 0.9999
    assert stats.mean_gate > 0.9999
    assert torch.allclose(pred["layers.0.self_attn.q_proj.weight"], w0 + 2.0 * u, atol=1e-5)


def test_rank1_denoise_and_gating(tmp_path: Path) -> None:
    torch.manual_seed(123)
    w0 = torch.zeros(16, 16)
    u = torch.randn(16, 16)
    u = u / u.norm()

    # Tensor 1: coherent rank-1 + moderate noise
    # Tensor 2: oscillating rank-1 direction orthogonal to linear trend (R^2 == 0)
    steps = [10.0, 20.0, 30.0, 40.0]
    osc_coeffs = [1.0, -1.0, -1.0, 1.0]
    osc_dir = torch.randn(16, 16)
    osc_dir = osc_dir / osc_dir.norm()
    paths = []
    for i, s in enumerate(steps):
        noise_sig = torch.randn(16, 16) * 0.03
        p = tmp_path / f"s_{int(s)}.pt"
        torch.save(
            {
                "coherent": w0 + (s / 40.0) * u + noise_sig,
                "noisy": w0 + osc_coeffs[i] * osc_dir,
            },
            p,
        )
        paths.append(p)

    base = {"coherent": w0, "noisy": w0}
    last_snap = torch.load(paths[-1], weights_only=True)

    ext = Rank1SNRExtrapolator(r2_thresh=0.50, snr_gate=True)
    den, stats = ext.fit_and_extrapolate(
        base, paths, steps, target_step=40.0, out_dtype=torch.float32
    )
    err_den = float((den["coherent"] - (w0 + u)).norm())
    err_raw = float((last_snap["coherent"] - (w0 + u)).norm())
    assert err_den < err_raw
    assert stats.n_gated_active == 1
    assert torch.allclose(den["noisy"], last_snap["noisy"], atol=1e-6)

    # Ungated mode sets mean_gate == 1.0 and activates all tensors
    ext_ungated = Rank1SNRExtrapolator(snr_gate=False)
    _, stats_u = ext_ungated.fit_and_extrapolate(
        base, paths, steps, target_step=50.0, out_dtype=torch.float32
    )
    assert stats_u.n_gated_active == 2
    assert stats_u.mean_gate == 1.0


def test_rank1_invalid_inputs(tmp_path: Path) -> None:
    p = tmp_path / "only.pt"
    torch.save({"w": torch.zeros(2, 2)}, p)
    ext = Rank1SNRExtrapolator()
    with pytest.raises(ValueError):
        ext.fit_and_extrapolate({"w": torch.zeros(2, 2)}, [p], [10.0], target_step=20.0)
    with pytest.raises(ValueError):
        ext.fit_and_extrapolate({"w": torch.zeros(2, 2)}, [p, p], [10.0], target_step=20.0)
