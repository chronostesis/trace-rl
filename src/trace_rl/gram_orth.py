"""Calibration-free Gram-Orthogonal gradient damping (GramOrth) for MoE RLVR.

Implements the exact row-wise right-acting FP32 projection evaluated in Paper 3:
    G_W = sum_e W_e^T W_e      (computed once in FP64; top-r orthonormal basis B_r in R^{H x r})
    P   = (G @ B_r) @ B_r^T    (pre-clipping, pre-BF16-rounding projection)
    G'  = (G - P) + gamma * P  (gamma = 0.10 soft damping default; 0 extra rollouts)

Reference:
    Pengbo Wang (2027), "Low-Dimensional Existence Is Not Functional Sufficiency:
    Emergent Gram Subspaces, Curvature Traps, and Gram-Orthogonal Control in MoE RLVR."
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch


@torch.no_grad()
def compute_weight_gram_basis(
    expert_weights: Sequence[torch.Tensor] | torch.Tensor,
    rank: int = 16,
) -> torch.Tensor:
    """Compute frozen top-r right-singular orthonormal basis B_r of G_W = sum_e W_e^T W_e.

    Args:
        expert_weights: Either a 3D tensor ``[E, O, H]`` or a sequence of 2D expert
            matrices ``[O, H]``.
        rank: Subspace rank ``r`` (default ``16``, ~0.78% of ``H=2048``).

    Returns:
        Orthonormal FP32 basis tensor ``B_r`` with shape ``[H, rank]`` on CPU.
    """
    if isinstance(expert_weights, torch.Tensor):
        if expert_weights.ndim != 3:
            raise ValueError(f"Expected 3D [E, O, H] expert tensor, got shape {tuple(expert_weights.shape)}")
        H = int(expert_weights.shape[-1])
        G = torch.zeros((H, H), dtype=torch.float64, device=expert_weights.device)
        for e in range(expert_weights.shape[0]):
            w = expert_weights[e].to(dtype=torch.float64)
            G.add_(w.t() @ w)
    else:
        weights_list = list(expert_weights)
        if not weights_list:
            raise ValueError("expert_weights must be non-empty")
        H = int(weights_list[0].shape[-1])
        G = torch.zeros((H, H), dtype=torch.float64, device=weights_list[0].device)
        for w_raw in weights_list:
            if w_raw.ndim != 2 or int(w_raw.shape[-1]) != H:
                raise ValueError(f"Expected 2D [O, {H}] expert matrix, got shape {tuple(w_raw.shape)}")
            w = w_raw.to(dtype=torch.float64)
            G.add_(w.t() @ w)

    if not (1 <= rank <= H):
        raise ValueError(f"rank must be in [1, {H}], got {rank}")

    # eigh returns eigenvalues in ascending order; slice the top-r eigenvectors
    _, evecs = torch.linalg.eigh(G)
    B_r = evecs[:, -rank:].flip(dims=(1,)).contiguous().to(dtype=torch.float32, device="cpu")
    return B_r


@torch.no_grad()
def gram_orth_damp_grad(
    grad: torch.Tensor,
    basis: torch.Tensor,
    gamma: float = 0.10,
    mode: str = "gram_damp",
    chunk: int = 32,
) -> torch.Tensor:
    """Apply in-place row-wise right-acting GramOrth damping to a 2D or 3D FP32 gradient.

    Execute *before* global gradient norm clipping, optimizer/master-weight update,
    and BF16 cast.

    Args:
        grad: Gradient tensor of shape ``[O, H]`` (2D router/linear) or ``[E, O, H]`` (3D experts).
        basis: Orthonormal basis ``B_r`` of shape ``[H, r]``.
        gamma: Damping coefficient on the ``S_r`` component (default ``0.10``).
        mode: One of ``"gram_damp"`` (keep orth + ``gamma * S_r``), ``"gram_proj"``
            (equivalent to ``gamma=0.0``), ``"s16_only"`` (keep ``S_r`` only), or ``"std"`` (no-op).
        chunk: Expert chunk size for low peak GPU memory on 3D tensors.

    Returns:
        The modified ``grad`` tensor (same object, updated in-place).
    """
    if mode == "std":
        return grad
    if mode not in ("gram_damp", "gram_proj", "s16_only"):
        raise ValueError(f"Unknown mode: {mode}")
    if grad.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [O, H] or 3D [E, O, H] grad, got shape {tuple(grad.shape)}")
    if basis.ndim != 2 or int(basis.shape[0]) != int(grad.shape[-1]):
        raise ValueError(
            f"basis shape {tuple(basis.shape)} incompatible with grad trailing dim {grad.shape[-1]}"
        )

    eff_gamma = 0.0 if mode == "gram_proj" else float(gamma)
    B = basis.to(device=grad.device, dtype=torch.float32)

    if grad.ndim == 2:
        gf = grad.to(torch.float32)
        proj = (gf @ B) @ B.t()
        out = proj if mode == "s16_only" else (gf - proj) + eff_gamma * proj
        grad.copy_(out.to(grad.dtype))
        return grad

    E = grad.shape[0]
    for s in range(0, E, chunk):
        gf = grad[s : s + chunk].to(torch.float32)
        proj = torch.matmul(torch.matmul(gf, B), B.t())
        out = proj if mode == "s16_only" else (gf - proj) + eff_gamma * proj
        grad[s : s + chunk].copy_(out.to(grad.dtype))
    return grad


@torch.no_grad()
def apply_gram_orth_to_params(
    named_params_and_bases: Iterable[tuple[torch.nn.Parameter, torch.Tensor]],
    gamma: float = 0.10,
    mode: str = "gram_damp",
    chunk: int = 32,
) -> int:
    """Apply ``gram_orth_damp_grad`` across all ``(param, basis)`` pairs with gradients.

    Returns the number of tensors damped.
    """
    n = 0
    for p, basis in named_params_and_bases:
        if p.grad is not None:
            gram_orth_damp_grad(p.grad, basis, gamma=gamma, mode=mode, chunk=chunk)
            n += 1
    return n
