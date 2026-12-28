"""Zero-disk-I/O online FP32 EMA accumulator with Theorem 6D Horizon Law selection."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from trace_rl.core.ema import _theorem_6d_diagnostics


class OnlineHorizonEMA:
    """In-memory streaming FP32 prefix-EMA accumulator with zero disk snapshot I/O.

    Maintains a running sum of the selected ``target_keys`` strictly in FP32 on
    ``accum_device`` (default ``"cpu"`` to keep GPU VRAM free during RLVR).
    At finalization, computes the exact global Frobenius norm ratio
    ``alpha_ema = ||delta_ema||_F / ||delta_stop||_F`` and applies the exact
    Theorem 6D crossover ``sqrt((K+1)(2K+1)/(6K^2))`` to choose between:

    * ``"prefix_ema"`` (linear drift regime: ``alpha_ema <= sqrt(v_K)``)
    * ``"norm_matched_ema"`` (concave drift regime: ``alpha_ema > sqrt(v_K)``)
    """

    def __init__(
        self,
        snapshot_steps: Sequence[int],
        accum_device: str | torch.device = "cpu",
    ) -> None:
        steps = sorted({int(s) for s in snapshot_steps})
        if not steps:
            raise ValueError("snapshot_steps must be non-empty")
        self.snapshot_steps: list[int] = steps
        self._step_set: set[int] = set(steps)
        self.accum_device = torch.device(accum_device)
        self._seen_steps: list[int] = []
        self._acc: dict[str, torch.Tensor] = {}

    @property
    def count(self) -> int:
        """Number of snapshots accumulated so far."""
        return len(self._seen_steps)

    @property
    def seen_steps(self) -> list[int]:
        """Ordered list of steps already accumulated."""
        return list(self._seen_steps)

    @torch.no_grad()
    def maybe_update(
        self,
        step: int,
        params: Mapping[str, torch.Tensor],
        keys: Sequence[str] | None = None,
    ) -> bool:
        """Accumulate ``params`` in FP32 if ``step`` is in ``snapshot_steps``.

        Returns ``True`` if an update was performed, ``False`` otherwise.
        Duplicate updates for the same step are ignored safely.
        """
        step_i = int(step)
        if step_i not in self._step_set or step_i in self._seen_steps:
            return False

        target_keys = list(keys) if keys is not None else sorted(params.keys())
        if not target_keys:
            raise ValueError("target_keys must be non-empty")

        if self.count == 0:
            for k in target_keys:
                if k not in params:
                    raise KeyError(f"Key {k!r} missing from params")
                t = params[k].detach().to(device=self.accum_device, dtype=torch.float32)
                self._acc[k] = t.clone()
        else:
            for k in self._acc:
                if k not in params:
                    raise KeyError(f"Key {k!r} missing from params at step {step_i}")
                t = params[k].detach().to(device=self.accum_device, dtype=torch.float32)
                self._acc[k].add_(t)

        self._seen_steps.append(step_i)
        return True

    @torch.no_grad()
    def finalize_mean(
        self,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """Return the exact uniform FP32-accumulated mean cast to ``out_dtype``."""
        if self.count == 0:
            raise RuntimeError("Cannot finalize OnlineHorizonEMA with zero snapshots")
        inv = 1.0 / float(self.count)
        return {k: (v * inv).to(out_dtype) for k, v in self._acc.items()}

    @torch.no_grad()
    def finalize_horizon_aware(
        self,
        base_params: Mapping[str, torch.Tensor],
        stop_params: Mapping[str, torch.Tensor],
        mode: str = "auto",
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Finalize the online EMA and select operator via Theorem 6D Horizon Law.

        Parameters
        ----------
        base_params:
            Initial base weights ``W_0`` (same keys as accumulated snapshots).
        stop_params:
            Terminal stop-horizon weights ``W_T``.
        mode:
            ``"auto"`` (default Theorem 6D crossover), ``"prefix_ema"``, or
            ``"norm_matched_ema"``.
        out_dtype:
            Output dtype (default ``torch.bfloat16``).
        """
        if mode not in ("auto", "prefix_ema", "norm_matched_ema"):
            raise ValueError(f"Invalid mode {mode!r}; expected auto/prefix_ema/norm_matched_ema")
        if self.count == 0:
            raise RuntimeError("Cannot finalize OnlineHorizonEMA with zero snapshots")

        inv = 1.0 / float(self.count)
        keys = sorted(self._acc.keys())
        sq_stop = 0.0
        sq_ema = 0.0
        dot_se = 0.0
        ema_fp32: dict[str, torch.Tensor] = {}

        for k in keys:
            if k not in base_params:
                raise KeyError(f"Key {k!r} missing from base_params")
            if k not in stop_params:
                raise KeyError(f"Key {k!r} missing from stop_params")
            w_ema = self._acc[k] * inv
            ema_fp32[k] = w_ema
            w0 = base_params[k].detach().to(device=self.accum_device, dtype=torch.float64)
            ws = stop_params[k].detach().to(device=self.accum_device, dtype=torch.float64)
            d_stop = (ws - w0).reshape(-1)
            d_ema = (w_ema.to(torch.float64) - w0).reshape(-1)
            sq_stop += float(torch.dot(d_stop, d_stop).item())
            sq_ema += float(torch.dot(d_ema, d_ema).item())
            dot_se += float(torch.dot(d_stop, d_ema).item())

        norm_stop = math.sqrt(max(0.0, sq_stop))
        norm_ema = math.sqrt(max(0.0, sq_ema))
        alpha_ema = norm_ema / norm_stop if norm_stop > 0.0 else 0.0
        denom = norm_stop * norm_ema
        cos_stop_ema = dot_se / denom if denom > 0.0 else 0.0

        diag = _theorem_6d_diagnostics(self.count, alpha_ema)
        if mode == "auto":
            selected = str(diag["recommended_operator"])
        else:
            selected = mode

        if selected == "norm_matched_ema":
            if alpha_ema <= 0.0:
                raise ValueError("Cannot norm-match EMA when ||ema - base||_F == 0")
            scale = 1.0 / alpha_ema
            out = {
                k: (
                    base_params[k].detach().to(device=self.accum_device, dtype=torch.float32)
                    + scale
                    * (
                        ema_fp32[k]
                        - base_params[k].detach().to(device=self.accum_device, dtype=torch.float32)
                    )
                ).to(out_dtype)
                for k in keys
            }
        else:
            out = {k: ema_fp32[k].to(out_dtype) for k in keys}

        info: dict[str, Any] = {
            "n_tensors": len(keys),
            "seen_steps": self.seen_steps,
            "norm_stop": norm_stop,
            "norm_ema": norm_ema,
            "alpha_ema": alpha_ema,
            "cos_stop_ema": cos_stop_ema,
            **diag,
            "selected_operator": selected,
            "mode_requested": mode,
        }
        return out, info

    def reset(self) -> None:
        """Clear accumulated tensors and reset state."""
        self._acc.clear()
        self._seen_steps.clear()
