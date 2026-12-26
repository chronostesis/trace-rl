from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trace_rl.core.moe_s16 import (
    S16NativeExperts,
    compute_moe_gram_basis,
    wrap_moe_layers_s16,
)


class _ToyExperts(nn.Module):
    def __init__(self, E: int = 4, O: int = 16, H: int = 32) -> None:
        super().__init__()
        self.num_experts = E
        self.act_fn = nn.SiLU()
        self.gate_up_proj = nn.Parameter(torch.randn(E, O, H, dtype=torch.bfloat16) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(E, H, O // 2, dtype=torch.bfloat16) * 0.05)


class _ToyMoEModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({"experts": _ToyExperts(E=4, O=16, H=32)}),
                nn.ModuleDict({"experts": _ToyExperts(E=4, O=16, H=32)}),
            ]
        )


def test_compute_moe_gram_basis_properties() -> None:
    torch.manual_seed(0)
    E, O, H, rank = 6, 12, 32, 16
    W = torch.randn(E, O, H)
    info = compute_moe_gram_basis(W, rank=rank, chunk_experts=2)
    S = info["S_basis"]
    assert S.shape == (H, rank)
    gram_s = S.T @ S
    assert torch.allclose(gram_s, torch.eye(rank), atol=1e-5)
    assert info["energy_frac"]["S1"] <= info["energy_frac"]["S4"] <= info["energy_frac"]["S16"] <= 1.0 + 1e-6
    expected_comp = (E * O * H) / (E * O * rank + H * rank)
    assert abs(info["compression_ratio"] - expected_comp) < 1e-6


def test_s16_native_experts_forward_and_grad() -> None:
    torch.manual_seed(1)
    E, O, H, rank = 4, 16, 32, 8
    orig = _ToyExperts(E=E, O=O, H=H)
    info = compute_moe_gram_basis(orig.gate_up_proj.data, rank=rank, chunk_experts=2)
    wrap = S16NativeExperts(orig, info["S_basis"], rank=rank)
    with torch.no_grad():
        wrap.B.copy_(torch.randn(E, O, rank) * 0.02)

    x = torch.randn(5, H, dtype=torch.bfloat16)
    idx = torch.randint(0, E, (5, 2))
    wt = torch.softmax(torch.randn(5, 2), dim=-1).to(torch.bfloat16)
    y_wrap = wrap(x, idx, wt)

    y_ref = torch.zeros_like(y_wrap)
    for ti in range(5):
        for ki in range(2):
            e = int(idx[ti, ki])
            w_eff = orig.gate_up_proj[e].float() + wrap.B[e] @ wrap.S16.t()
            gate, up = F.linear(x[ti : ti + 1].float(), w_eff).chunk(2, dim=-1)
            h = F.silu(gate) * up
            y_ref[ti : ti + 1] += F.linear(h.to(torch.bfloat16), orig.down_proj[e]) * wt[ti, ki]

    rel_err = float((y_wrap.float() - y_ref.float()).norm() / y_ref.float().norm())
    assert rel_err < 1e-2

    y_wrap.float().sum().backward()
    assert orig.gate_up_proj.grad is None
    assert orig.down_proj.grad is None
    assert wrap.B.grad is not None


def test_wrap_moe_layers_s16() -> None:
    torch.manual_seed(2)
    model = _ToyMoEModel()
    wrapped_model, stats = wrap_moe_layers_s16(model, rank=8, chunk_experts=2)
    assert stats["n_wrapped"] == 2
    assert stats["trainable_params"] == 2 * 4 * 16 * 8
    assert isinstance(wrapped_model.layers[0]["experts"], S16NativeExperts)
    assert isinstance(wrapped_model.layers[1]["experts"], S16NativeExperts)
    # Re-wrapping should be a no-op
    _, stats2 = wrap_moe_layers_s16(wrapped_model, rank=8, chunk_experts=2)
    assert stats2["n_wrapped"] == 0
