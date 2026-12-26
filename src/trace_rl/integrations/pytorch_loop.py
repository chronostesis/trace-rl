"""Drop-in plain PyTorch training loop hook for TRACE / prefix EMA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from trace_rl.core.ema import streaming_prefix_ema
from trace_rl.core.fp32_tracker import FP32TrajectoryTracker
from trace_rl.core.snr_gate import FitStats, Rank1SNRExtrapolator


class TraceHook:
    """Tracks FP32 snapshots inside a custom PyTorch loop and finalizes EMA or TRACE."""

    def __init__(
        self,
        save_dir: str | Path,
        save_steps: Sequence[int],
        mode: str = "ema",
        base_state: str | Path | Mapping[str, torch.Tensor] | None = None,
        target_step: float | None = None,
        r2_thresh: float = 0.50,
        keys: list[str] | None = None,
    ) -> None:
        if mode not in ("ema", "extrap"):
            raise ValueError(f"mode must be 'ema' or 'extrap', got {mode!r}")
        self.mode = mode
        self.base_state = base_state
        self.target_step = float(target_step) if target_step is not None else None
        self.r2_thresh = float(r2_thresh)
        self.keys = list(keys) if keys is not None else None
        self.tracker = FP32TrajectoryTracker(
            save_dir=save_dir,
            save_steps=save_steps,
            keys=self.keys,
        )

    def step(
        self,
        step_num: int,
        model: nn.Module | Mapping[str, torch.Tensor],
    ) -> Path | None:
        """Record an FP32 snapshot if ``step_num`` is scheduled."""
        return self.tracker.maybe_save(int(step_num), model)

    @torch.no_grad()
    def finalize(
        self,
        model: nn.Module | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[dict[str, torch.Tensor], FitStats | dict[str, Any]]:
        """Build the final EMA or SNR-gated extrapolated state dict.

        If ``model`` is supplied, matching parameters are updated in-place.
        """
        snaps = self.tracker.snapshot_paths()
        if not snaps:
            raise RuntimeError(f"No snapshots found in {self.tracker.save_dir}")
        steps = [float(s) for s, _ in snaps]
        paths = [p for _, p in snaps]

        if self.mode == "ema":
            out = streaming_prefix_ema(paths, keys=self.keys, out_dtype=out_dtype)
            meta: FitStats | dict[str, Any] = {
                "mode": "ema",
                "n_snapshots": len(paths),
                "steps": steps,
            }
        else:
            if self.base_state is None:
                raise ValueError("base_state is required when mode='extrap'")
            tgt = self.target_step if self.target_step is not None else steps[-1]
            extrapolator = Rank1SNRExtrapolator(
                r2_thresh=self.r2_thresh,
                snr_gate=True,
            )
            out, meta = extrapolator.fit_and_extrapolate(
                self.base_state,
                paths,
                steps,
                target_step=tgt,
                keys=self.keys,
                out_dtype=out_dtype,
            )

        if model is not None:
            params = dict(model.named_parameters())
            for name, tensor in out.items():
                if name in params:
                    params[name].data.copy_(
                        tensor.to(device=params[name].device, dtype=params[name].dtype)
                    )

        return out, meta
