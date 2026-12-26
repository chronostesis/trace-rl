"""Checkpoint-directory hook compatible with veRL-style RLVR run folders."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

import torch

from trace_rl.core.ema import streaming_prefix_ema
from trace_rl.core.snr_gate import FitStats, Rank1SNRExtrapolator

_STEP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"step_(\d+)_fp32\.pt$"),
    re.compile(r"global_step_(\d+)$"),
    re.compile(r"step[_-](\d+)\.(?:pt|pth|safetensors)$"),
    re.compile(r"checkpoint[-_](\d+)$"),
)


def _extract_step(name: str) -> int | None:
    for pat in _STEP_PATTERNS:
        m = pat.match(name)
        if m:
            return int(m.group(1))
    return None


def _atomic_save_dict(state: dict[str, torch.Tensor], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.save(state, str(tmp_path))
    os.replace(str(tmp_path), str(out_path))
    return out_path


class VerlCheckpointHook:
    """Discovers step checkpoints in a run directory and runs EMA or TRACE post-hoc."""

    def __init__(
        self,
        ckpt_root: str | Path,
        save_steps: Sequence[int] | None = None,
    ) -> None:
        self.ckpt_root = Path(ckpt_root)
        self.save_steps = sorted({int(s) for s in save_steps}) if save_steps is not None else None

    def discover_checkpoints(self) -> list[tuple[int, Path]]:
        """Return sorted ``(step, path)`` checkpoint entries under ``ckpt_root``."""
        if not self.ckpt_root.is_dir():
            return []
        wanted = set(self.save_steps) if self.save_steps is not None else None
        found: list[tuple[int, Path]] = []
        for entry in self.ckpt_root.iterdir():
            step = _extract_step(entry.name)
            if step is None:
                continue
            if wanted is not None and step not in wanted:
                continue
            found.append((step, entry))
        found.sort(key=lambda item: item[0])
        return found

    def run_ema(
        self,
        out_path: str | Path,
        keys: list[str] | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> Path:
        """Compute streaming prefix EMA over discovered checkpoints and save atomically."""
        ckpts = self.discover_checkpoints()
        if not ckpts:
            raise FileNotFoundError(f"No matching checkpoints found in {self.ckpt_root}")
        ema_state = streaming_prefix_ema(
            [p for _, p in ckpts],
            keys=keys,
            out_dtype=out_dtype,
        )
        return _atomic_save_dict(ema_state, Path(out_path))

    def run_extrap(
        self,
        base_path: str | Path,
        target_step: float,
        out_path: str | Path,
        r2_thresh: float = 0.50,
        snr_gate: bool = True,
        keys: list[str] | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[Path, FitStats]:
        """Fit rank-1 SNR-gated TRACE over discovered checkpoints and save atomically."""
        ckpts = self.discover_checkpoints()
        if len(ckpts) < 2:
            raise ValueError(
                f"Need at least 2 checkpoints in {self.ckpt_root} for extrapolation, found {len(ckpts)}"
            )
        steps = [float(s) for s, _ in ckpts]
        paths = [p for _, p in ckpts]
        extrapolator = Rank1SNRExtrapolator(
            r2_thresh=r2_thresh,
            snr_gate=snr_gate,
        )
        state, stats = extrapolator.fit_and_extrapolate(
            base_path,
            paths,
            steps,
            target_step=target_step,
            keys=keys,
            out_dtype=out_dtype,
        )
        saved = _atomic_save_dict(state, Path(out_path))
        return saved, stats
