from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from trace_rl.core.fp32_tracker import (
    FP32TrajectoryTracker,
    is_target_2d_tensor,
    load_state_dict_any,
    save_fp32_snapshot,
)


def test_is_target_2d_tensor() -> None:
    assert is_target_2d_tensor("model.layers.0.self_attn.q_proj.weight", (64, 64))
    assert is_target_2d_tensor("model.layers.12.mlp.down_proj.weight", (32, 128))
    assert not is_target_2d_tensor("model.layers.0.input_layernorm.weight", (64,))
    assert not is_target_2d_tensor("model.embed_tokens.weight", (100, 64))
    assert not is_target_2d_tensor("model.layers.0.mlp.experts.gate_up_proj", (8, 32, 64))


def test_save_fp32_snapshot_and_tracker(tmp_path: Path) -> None:
    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(4, 8, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(8, 4, dtype=torch.bfloat16))

    model = Toy()
    snap_path = save_fp32_snapshot(model, tmp_path / "manual.pt", keys=["w1"])
    assert snap_path.is_file()
    assert not (tmp_path / "manual.pt.tmp").exists()
    loaded = load_state_dict_any(snap_path)
    assert list(loaded.keys()) == ["w1"]
    assert loaded["w1"].dtype == torch.float32

    tracker = FP32TrajectoryTracker(tmp_path / "traj", save_steps=[10, 20], keys=["w1", "w2"])
    assert tracker.maybe_save(5, model) is None
    p10 = tracker.maybe_save(10, model)
    p20 = tracker.maybe_save(20, model)
    assert p10 is not None and p10.is_file()
    assert p20 is not None and p20.is_file()
    assert tracker.snapshot_paths() == [(10, p10), (20, p20)]


def test_load_state_dict_any_formats(tmp_path: Path) -> None:
    tensors = {
        "layers.0.self_attn.q_proj.weight": torch.randn(4, 4, dtype=torch.float32),
        "layers.0.mlp.up_proj.weight": torch.randn(6, 4, dtype=torch.float32),
    }

    # Single pytorch_model.bin directory
    pt_dir = tmp_path / "pt_dir"
    pt_dir.mkdir()
    torch.save(tensors, pt_dir / "pytorch_model.bin")
    got_pt = load_state_dict_any(pt_dir, keys=["layers.0.self_attn.q_proj.weight"], dtype=torch.bfloat16)
    assert list(got_pt.keys()) == ["layers.0.self_attn.q_proj.weight"]
    assert got_pt["layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16

    # Optional safetensors single file + sharded directory
    safetensors_torch = pytest.importorskip("safetensors.torch")
    st_file = tmp_path / "single.safetensors"
    safetensors_torch.save_file(tensors, str(st_file))
    got_st = load_state_dict_any(st_file)
    assert set(got_st.keys()) == set(tensors.keys())
    for k, v in tensors.items():
        assert torch.allclose(got_st[k], v)

    sh_dir = tmp_path / "sharded"
    sh_dir.mkdir()
    safetensors_torch.save_file({"layers.0.self_attn.q_proj.weight": tensors["layers.0.self_attn.q_proj.weight"]}, str(sh_dir / "part1.safetensors"))
    safetensors_torch.save_file({"layers.0.mlp.up_proj.weight": tensors["layers.0.mlp.up_proj.weight"]}, str(sh_dir / "part2.safetensors"))
    (sh_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "layers.0.self_attn.q_proj.weight": "part1.safetensors",
                    "layers.0.mlp.up_proj.weight": "part2.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    got_sh = load_state_dict_any(sh_dir)
    assert set(got_sh.keys()) == set(tensors.keys())


def test_load_state_dict_any_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_state_dict_any(tmp_path / "nonexistent.pt")
