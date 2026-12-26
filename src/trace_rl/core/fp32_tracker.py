"""FP32 master-weight trajectory tracking and safe checkpoint I/O."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

TARGET_2D_TAGS: tuple[str, ...] = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

_STEP_RE = re.compile(r"step_(\d+)_fp32\.pt$")


def is_target_2d_tensor(name: str, shape: tuple[int, ...]) -> bool:
    """Return True if ``name``/``shape`` matches a 2-D transformer attn/MLP weight."""
    if len(shape) != 2 or "layers." not in name:
        return False
    return any(tag in name for tag in TARGET_2D_TAGS)


def _extract_state_mapping(
    model_or_dict: nn.Module | Mapping[str, torch.Tensor],
) -> Mapping[str, torch.Tensor]:
    if isinstance(model_or_dict, nn.Module):
        return {name: param for name, param in model_or_dict.named_parameters()}
    if isinstance(model_or_dict, Mapping):
        return model_or_dict
    raise TypeError(
        f"Expected nn.Module or Mapping[str, Tensor], got {type(model_or_dict).__name__}"
    )


def _load_safetensors_file(
    path: Path,
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "Loading .safetensors checkpoints requires the optional 'safetensors' "
            "package. Install it with `pip install trace-rl[safetensors]`."
        ) from exc

    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        available = list(handle.keys())
        target_keys = available if keys is None else [k for k in keys if k in available]
        for k in target_keys:
            tensor = handle.get_tensor(k)
            if dtype is not None and tensor.dtype != dtype:
                tensor = tensor.to(dtype)
            out[k] = tensor
    return out


def _load_sharded_safetensors(
    root: Path,
    index_path: Path,
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "Loading sharded .safetensors directories requires the optional "
            "'safetensors' package. Install it with `pip install trace-rl[safetensors]`."
        ) from exc

    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
        "weight_map"
    ]
    target_keys = sorted(weight_map) if keys is None else [k for k in keys if k in weight_map]
    by_shard: dict[str, list[str]] = {}
    for k in target_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    out: dict[str, torch.Tensor] = {}
    for shard_name, shard_keys in by_shard.items():
        with safe_open(str(root / shard_name), framework="pt", device="cpu") as handle:
            for k in shard_keys:
                tensor = handle.get_tensor(k)
                if dtype is not None and tensor.dtype != dtype:
                    tensor = tensor.to(dtype)
                out[k] = tensor
    return out


def _load_torch_file(
    path: Path,
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    raw: Any = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected a mapping state dict in {path}, got {type(raw).__name__}")
    target_keys = list(raw.keys()) if keys is None else [k for k in keys if k in raw]
    out: dict[str, torch.Tensor] = {}
    for k in target_keys:
        value = raw[k]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Expected tensor for key {k!r} in {path}, got {type(value).__name__}")
        tensor = value.detach().cpu()
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        out[k] = tensor
    return out


def _load_sharded_torch(
    root: Path,
    index_path: Path,
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
        "weight_map"
    ]
    target_keys = sorted(weight_map) if keys is None else [k for k in keys if k in weight_map]
    by_shard: dict[str, list[str]] = {}
    for k in target_keys:
        by_shard.setdefault(weight_map[k], []).append(k)

    out: dict[str, torch.Tensor] = {}
    for shard_name, shard_keys in by_shard.items():
        part = _load_torch_file(root / shard_name, keys=shard_keys, dtype=dtype)
        out.update(part)
    return out


def load_state_dict_any(
    path: str | Path,
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Load a state dict from a ``.pt``/``.pth``/``.bin``/``.safetensors`` file or model directory.

    Parameters
    ----------
    path:
        File path or directory containing ``model.safetensors`` (or index) or
        ``pytorch_model.bin`` (or index).
    keys:
        Optional subset of tensor keys to load (reduces host RAM for large models).
    dtype:
        Optional target dtype conversion applied while loading onto CPU.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    if p.is_dir():
        st_index = p / "model.safetensors.index.json"
        st_file = p / "model.safetensors"
        pt_index = p / "pytorch_model.bin.index.json"
        pt_file = p / "pytorch_model.bin"
        if st_index.is_file():
            return _load_sharded_safetensors(p, st_index, keys=keys, dtype=dtype)
        if st_file.is_file():
            return _load_safetensors_file(st_file, keys=keys, dtype=dtype)
        if pt_index.is_file():
            return _load_sharded_torch(p, pt_index, keys=keys, dtype=dtype)
        if pt_file.is_file():
            return _load_torch_file(pt_file, keys=keys, dtype=dtype)
        raise FileNotFoundError(
            f"No supported checkpoint files found in directory: {p}"
        )

    suffix = p.suffix.lower()
    if suffix == ".safetensors":
        return _load_safetensors_file(p, keys=keys, dtype=dtype)
    if suffix in (".pt", ".pth", ".bin"):
        return _load_torch_file(p, keys=keys, dtype=dtype)
    raise ValueError(f"Unsupported checkpoint format: {p.suffix!r} ({p})")


def coerce_state_dict(
    src: str | Path | Mapping[str, torch.Tensor],
    keys: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Return a CPU state dict from either a checkpoint path or an in-memory mapping."""
    if isinstance(src, (str, Path)):
        return load_state_dict_any(src, keys=keys, dtype=dtype)
    if isinstance(src, Mapping):
        target_keys = list(src.keys()) if keys is None else [k for k in keys if k in src]
        out: dict[str, torch.Tensor] = {}
        for k in target_keys:
            t = src[k].detach().cpu()
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            out[k] = t
        return out
    raise TypeError(f"Expected path or Mapping[str, Tensor], got {type(src).__name__}")


def save_fp32_snapshot(
    model_or_dict: nn.Module | Mapping[str, torch.Tensor],
    path: str | Path,
    keys: list[str] | None = None,
) -> Path:
    """Atomically save a detached CPU FP32 snapshot using a ``.tmp`` file and ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mapping = _extract_state_mapping(model_or_dict)
    if keys is None:
        selected = sorted(mapping.keys())
    else:
        selected = [k for k in keys if k in mapping]

    payload: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k in selected:
            payload[k] = mapping[k].detach().to(device="cpu", dtype=torch.float32).contiguous()

    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(out_path))
    return out_path


class FP32TrajectoryTracker:
    """Saves FP32 master-weight snapshots at configured training steps."""

    def __init__(
        self,
        save_dir: str | Path,
        save_steps: Sequence[int],
        keys: list[str] | None = None,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_steps = sorted({int(s) for s in save_steps})
        self._save_step_set = set(self.save_steps)
        self.keys = list(keys) if keys is not None else None

    def maybe_save(
        self,
        step: int,
        model_or_dict: nn.Module | Mapping[str, torch.Tensor],
    ) -> Path | None:
        """Save an FP32 snapshot if ``step`` is in ``save_steps``; otherwise return None."""
        step_i = int(step)
        if step_i not in self._save_step_set:
            return None
        dest = self.save_dir / f"step_{step_i}_fp32.pt"
        return save_fp32_snapshot(model_or_dict, dest, keys=self.keys)

    def snapshot_paths(self) -> list[tuple[int, Path]]:
        """Return sorted ``(step, path)`` pairs for snapshots currently present on disk."""
        if not self.save_dir.is_dir():
            return []
        found: list[tuple[int, Path]] = []
        for entry in self.save_dir.iterdir():
            if not entry.is_file():
                continue
            match = _STEP_RE.match(entry.name)
            if match:
                found.append((int(match.group(1)), entry))
        found.sort(key=lambda item: item[0])
        return found
