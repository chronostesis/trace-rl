"""Optional Hugging Face Trainer callback for FP32 trajectory snapshot capture."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from trace_rl.core.fp32_tracker import FP32TrajectoryTracker

try:
    from transformers import TrainerCallback as _HFTrainerCallback
except ImportError:
    class _HFTrainerCallback:  # type: ignore[no-redef]
        """Fallback base class when ``transformers`` is not installed."""


class TraceCallback(_HFTrainerCallback):
    """Hugging Face ``TrainerCallback`` that records FP32 snapshots via ``FP32TrajectoryTracker``.

    If ``transformers`` is unavailable, falls back gracefully to a plain Python
    object exposing the exact same ``on_step_end`` API.
    """

    def __init__(
        self,
        save_dir: str | Path,
        save_steps: Sequence[int],
        keys: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.tracker = FP32TrajectoryTracker(
            save_dir=save_dir,
            save_steps=save_steps,
            keys=keys,
        )
        self.saved: list[tuple[int, Path]] = []

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Save an FP32 snapshot when ``state.global_step`` matches ``save_steps``."""
        step = getattr(state, "global_step", None)
        if model is not None and step is not None:
            saved_path = self.tracker.maybe_save(int(step), model)
            if saved_path is not None:
                self.saved.append((int(step), saved_path))
        return control

    def snapshot_paths(self) -> list[tuple[int, Path]]:
        """Return sorted ``(step, path)`` snapshot pairs currently saved on disk."""
        return self.tracker.snapshot_paths()
