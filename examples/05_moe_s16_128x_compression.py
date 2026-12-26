"""Example 5: MoE S16 native shared-subspace wrapper (Pillar 7).

Builds a tiny toy MoE module, wraps it with ``wrap_moe_layers_s16(model, rank=16)``,
prints the exact compression ratio (and theoretical ratio at H=2048), verifies
that only the FP32 low-rank ``B`` parameters receive gradients, and runs a
forward/backward pass on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trace_rl.core.moe_s16 import S16NativeExperts, wrap_moe_layers_s16


class ToyMoEExperts(nn.Module):
    """Minimal 3-D expert bank matching the ``S16NativeExperts`` interface."""

    def __init__(self, num_experts: int = 8, hidden: int = 256, inter: int = 64) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.act_fn = F.silu
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.02)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            pos, tok = torch.where(top_k_index == e)
            if tok.numel() == 0:
                continue
            gu = F.linear(hidden_states[tok], self.gate_up_proj[e])
            g, u = gu.chunk(2, dim=-1)
            cur = F.linear(self.act_fn(g) * u, self.down_proj[e])
            out.index_add_(0, tok, cur * top_k_weights[tok, pos, None])
        return out


class ToyMoEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = ToyMoEExperts(num_experts=8, hidden=256, inter=64)

    def forward(self, x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.experts(x, idx, w)


def main() -> None:
    torch.manual_seed(0)
    model = ToyMoEModel()
    model, stats = wrap_moe_layers_s16(model, rank=16)

    assert isinstance(model.experts, S16NativeExperts)
    x = torch.randn(12, 256)
    top_k_idx = torch.randint(0, 8, (12, 2))
    top_k_w = torch.softmax(torch.randn(12, 2), dim=-1)

    y = model(x, top_k_idx, top_k_w)
    loss = y.pow(2).mean()
    loss.backward()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 1 and trainable[0][0].endswith(".B")
    assert trainable[0][1].dtype == torch.float32
    assert trainable[0][1].grad is not None and trainable[0][1].grad.norm().item() > 0.0

    print("=== MoE S16 Native Subspace Wrapper ===")
    print(f"Wrapped modules      : {stats['wrapped_modules']}")
    print(f"Full gate_up params  : {stats['full_params']:,}")
    print(f"Trainable FP32 B     : {stats['trainable_params']:,}")
    print(f"Toy compression (H=256, r=16) : {stats['compression_ratio']:.2f}x")
    print(f"At H=2048, r=16 (S16)         : ~{2048 / 16:.0f}x")
    print(f"Only FP32 B has grad : {trainable[0][0]} (dtype={trainable[0][1].dtype})")
    print(f"Grad norm ||dL/dB||  : {trainable[0][1].grad.norm().item():.6f}")


if __name__ == "__main__":
    main()
