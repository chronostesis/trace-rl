"""S16 shared input-subspace factorization and native FP32 adapter wrapper for MoE experts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def compute_moe_gram_basis(
    W: torch.Tensor,
    rank: int = 16,
    chunk_experts: int = 32,
) -> dict[str, Any]:
    """Compute shared input Gram ``G = sum_e W_e^T W_e`` in FP32 chunks and top-``rank`` basis.

    Parameters
    ----------
    W:
        3-D expert weight tensor of shape ``(E, O, H)``.
    rank:
        Target subspace dimension ``r`` (clamped to ``min(rank, H)`` if needed).
    chunk_experts:
        Number of experts accumulated per chunk to bound temporary memory.
    """
    if W.ndim != 3:
        raise ValueError(f"Expected 3-D expert weight tensor (E, O, H), got shape {tuple(W.shape)}")
    if rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if chunk_experts < 1:
        raise ValueError(f"chunk_experts must be >= 1, got {chunk_experts}")

    E, O, H = W.shape
    eff_rank = min(int(rank), H)
    dev = W.device
    G = torch.zeros((H, H), dtype=torch.float32, device=dev)
    total_frob2 = 0.0

    for start in range(0, E, chunk_experts):
        chunk = W[start : start + chunk_experts].to(torch.float32)
        flat = chunk.reshape(-1, H)
        total_frob2 += float((flat * flat).sum().item())
        G.addmm_(flat.t(), flat)

    G = 0.5 * (G + G.t())
    evals, evecs = torch.linalg.eigh(G)
    evals = torch.clamp(evals.flip(0), min=0.0).cpu()
    S_basis = evecs.flip(1)[:, :eff_rank].cpu().contiguous()

    trace_g = float(evals.sum().item())
    energy_frac: dict[str, float] = {}
    for k in (1, 4, 16):
        kk = min(k, H)
        energy_frac[f"S{k}"] = float(evals[:kk].sum().item()) / trace_g if trace_g > 0.0 else 0.0

    full_params = E * O * H
    compressed_params = E * O * eff_rank + H * eff_rank
    compression_ratio = full_params / max(1, compressed_params)

    return {
        "E": E,
        "O": O,
        "H": H,
        "rank": eff_rank,
        "total_frob2": total_frob2,
        "trace_G": trace_g,
        "top_eigvals": [float(x) for x in evals[:eff_rank].tolist()],
        "energy_frac": energy_frac,
        "compression_ratio": float(compression_ratio),
        "S_basis": S_basis,
    }


class S16NativeExperts(nn.Module):
    """Wraps a 3-D MoE experts module to train ONLY ``Delta W_e = B_e @ S_16^T`` in FP32."""

    def __init__(
        self,
        orig_experts: nn.Module,
        S16_basis: torch.Tensor,
        rank: int = 16,
    ) -> None:
        super().__init__()
        self.orig = orig_experts
        self.num_experts = int(orig_experts.num_experts)
        self.act_fn = orig_experts.act_fn
        E, O, H = orig_experts.gate_up_proj.shape
        eff_rank = min(int(rank), S16_basis.shape[1], H)
        self.rank = eff_rank

        dev = orig_experts.gate_up_proj.device
        for param in self.orig.parameters():
            param.requires_grad_(False)

        basis = S16_basis[:, :eff_rank].detach().to(device=dev, dtype=torch.float32).contiguous()
        self.register_buffer("S16", basis)
        self.B = nn.Parameter(torch.zeros((E, O, eff_rank), dtype=torch.float32, device=dev))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            base_out = F.linear(x, self.orig.gate_up_proj[e])
            proj = torch.matmul(x.to(torch.float32), self.S16)
            delta_out = F.linear(proj, self.B[e]).to(base_out.dtype)
            gate, up = (base_out + delta_out).chunk(2, dim=-1)
            cur = self.act_fn(gate) * up
            cur = F.linear(cur, self.orig.down_proj[e])
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states


def _is_moe_experts_module(mod: nn.Module) -> bool:
    if isinstance(mod, S16NativeExperts):
        return False
    if not (
        hasattr(mod, "gate_up_proj")
        and hasattr(mod, "down_proj")
        and hasattr(mod, "num_experts")
        and hasattr(mod, "act_fn")
    ):
        return False
    gu = getattr(mod, "gate_up_proj")
    return isinstance(gu, torch.Tensor) and gu.ndim == 3


def wrap_moe_layers_s16(
    model: nn.Module,
    rank: int = 16,
    chunk_experts: int = 32,
) -> tuple[nn.Module, dict[str, Any]]:
    """Auto-discover compatible MoE expert modules and wrap them with ``S16NativeExperts``."""
    targets: list[tuple[nn.Module, str, str, nn.Module]] = []

    def _collect(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if _is_moe_experts_module(child):
                targets.append((parent, child_name, full_name, child))
            elif not isinstance(child, S16NativeExperts):
                _collect(child, full_name)

    _collect(model, "")

    full_params = 0
    s16_params = 0
    wrapped_names: list[str] = []
    per_layer_energy: dict[str, dict[str, float]] = {}

    for parent, child_name, full_name, orig in targets:
        E, O, H = orig.gate_up_proj.shape
        info = compute_moe_gram_basis(
            orig.gate_up_proj.data,
            rank=rank,
            chunk_experts=chunk_experts,
        )
        wrapper = S16NativeExperts(orig, info["S_basis"], rank=info["rank"])
        setattr(parent, child_name, wrapper)
        wrapped_names.append(full_name)
        per_layer_energy[full_name] = info["energy_frac"]
        full_params += E * O * H
        s16_params += E * O * info["rank"] + H * info["rank"]

    stats: dict[str, Any] = {
        "n_wrapped": len(wrapped_names),
        "wrapped_modules": wrapped_names,
        "full_params": full_params,
        "trainable_params": 0,
        "s16_total_params": s16_params,
        "compression_ratio": (full_params / max(1, s16_params)) if wrapped_names else 1.0,
        "per_layer_energy_frac": per_layer_energy,
    }
    trainable = 0
    for name in wrapped_names:
        mod = model.get_submodule(name)
        if isinstance(mod, S16NativeExperts):
            trainable += int(mod.B.numel())
    stats["trainable_params"] = trainable
    return model, stats
