"""Unit tests for calibration-free GramOrth gradient damping."""
from __future__ import annotations

import torch
import pytest

from trace_rl.gram_orth import (
    apply_gram_orth_to_params,
    compute_weight_gram_basis,
    gram_orth_damp_grad,
)


def test_basis_orthonormal_and_top_eigenvectors():
    torch.manual_seed(42)
    W = torch.randn(6, 24, 48)
    # Amplify first 4 input directions so they are guaranteed top-4 eigenvectors
    W[:, :, :4] *= 8.0
    B = compute_weight_gram_basis(W, rank=4)
    assert B.shape == (48, 4)
    assert B.dtype == torch.float32
    assert B.device.type == "cpu"
    ident = B.t() @ B
    assert torch.allclose(ident, torch.eye(4), atol=1e-5)
    # Energy of B captured in coordinates 0..3 should be ~1.0
    assert float(B[:4, :].pow(2).sum()) > 3.9


def test_basis_from_list_matches_3d_tensor():
    torch.manual_seed(7)
    W = torch.randn(5, 16, 32)
    B_3d = compute_weight_gram_basis(W, rank=8)
    B_list = compute_weight_gram_basis([W[i] for i in range(5)], rank=8)
    # Subspace projectors must agree identically (sign-invariant)
    assert torch.allclose(B_3d @ B_3d.t(), B_list @ B_list.t(), atol=1e-5)


def test_decomposition_and_gamma_sweep_3d():
    torch.manual_seed(123)
    B, _ = torch.linalg.qr(torch.randn(64, 16, dtype=torch.float64), mode="reduced")
    B = B.float()
    g0 = torch.randn(10, 12, 64)

    g_s16 = gram_orth_damp_grad(g0.clone(), B, mode="s16_only", chunk=4)
    g_orth = gram_orth_damp_grad(g0.clone(), B, mode="gram_proj", chunk=4)
    g_damp = gram_orth_damp_grad(g0.clone(), B, gamma=0.10, mode="gram_damp", chunk=4)
    g_std = gram_orth_damp_grad(g0.clone(), B, gamma=1.0, mode="gram_damp", chunk=4)
    g_noop = gram_orth_damp_grad(g0.clone(), B, mode="std", chunk=4)

    assert torch.allclose(g_s16 + g_orth, g0, atol=1e-5)
    assert torch.allclose(g_damp, g_orth + 0.10 * g_s16, atol=1e-5)
    assert torch.allclose(g_std, g0, atol=1e-5)
    assert torch.equal(g_noop, g0)
    # Strict orthogonality between S16 and orthogonal complement
    assert abs(float((g_s16 * g_orth).sum())) < 1e-3


def test_2d_router_and_param_helper():
    torch.manual_seed(99)
    B, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    B = B.float()
    p = torch.nn.Parameter(torch.randn(6, 32))
    p.grad = torch.randn(6, 32)
    g_orig = p.grad.clone()

    p_no_grad = torch.nn.Parameter(torch.randn(4, 32))
    n = apply_gram_orth_to_params([(p, B), (p_no_grad, B)], gamma=0.10)
    assert n == 1
    proj = (g_orig @ B) @ B.t()
    assert torch.allclose(p.grad, (g_orig - proj) + 0.10 * proj, atol=1e-5)


def test_validation_errors():
    B = torch.eye(16, 4)
    with pytest.raises(ValueError):
        gram_orth_damp_grad(torch.randn(8, 16), B, mode="bogus")
    with pytest.raises(ValueError):
        gram_orth_damp_grad(torch.randn(8, 12), B)
    with pytest.raises(ValueError):
        compute_weight_gram_basis(torch.randn(2, 4, 8), rank=0)
