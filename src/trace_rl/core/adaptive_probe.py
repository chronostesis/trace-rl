"""Two-stage adaptive GRPO rollout probing to skip zero-variance prompts early."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


class AdaptiveGroupProbe:
    """Two-stage GRPO group controller (`g_probe -> g_full`).

    In RLVR, a large fraction of prompts produce zero reward variance across a
    full rollout group (all pass or all fail) and contribute zero GRPO gradient.
    ``AdaptiveGroupProbe`` evaluates an initial probe of ``g_probe`` rollouts
    per prompt and expands to ``g_full`` rollouts only when the Stage-1 rewards
    exhibit nonzero variance (``std > tol``).

    Parameters
    ----------
    g_probe:
        Number of Stage-1 probe rollouts per prompt (must be ``>= 2``).
    g_full:
        Target full group size for nonzero-variance prompts (must be ``> g_probe``).
    tol:
        Minimum standard deviation threshold for treating Stage-1 rewards as active.
    """

    def __init__(self, g_probe: int = 2, g_full: int = 4, tol: float = 1e-6) -> None:
        if int(g_probe) < 2:
            raise ValueError(f"g_probe must be >= 2, got {g_probe}")
        if int(g_full) <= int(g_probe):
            raise ValueError(f"g_full ({g_full}) must exceed g_probe ({g_probe})")
        if float(tol) < 0.0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        self.g_probe = int(g_probe)
        self.g_full = int(g_full)
        self.tol = float(tol)
        self.reset_telemetry()

    @property
    def extra_rollouts(self) -> int:
        """Number of additional Stage-2 rollouts generated for each active prompt."""
        return self.g_full - self.g_probe

    def reset_telemetry(self) -> None:
        """Reset all cumulative rollout-saving counters."""
        self.total_prompts = 0
        self.skipped_prompts = 0
        self.expanded_prompts = 0
        self.stage1_rollouts = 0
        self.stage2_rollouts = 0
        self.std_equiv_rollouts = 0

    def is_nonzero_variance(self, rewards: Sequence[float]) -> bool:
        """Return ``True`` iff ``rewards`` has population std strictly above ``tol``."""
        if len(rewards) < 2:
            return False
        vals = [float(r) for r in rewards]
        mean = sum(vals) / len(vals)
        var = sum((r - mean) ** 2 for r in vals) / len(vals)
        return math.sqrt(max(0.0, var)) > self.tol

    def select_expand_indices(
        self, stage1_rewards_by_prompt: Sequence[Sequence[float]]
    ) -> list[int]:
        """Select prompt indices that pass the Stage-1 variance gate and update telemetry.

        Returns the list of 0-based prompt indices that should be expanded with
        ``self.extra_rollouts`` additional rollouts in Stage 2.
        """
        expand_indices: list[int] = []
        n_prompts = len(stage1_rewards_by_prompt)
        for idx, rewards in enumerate(stage1_rewards_by_prompt):
            if self.is_nonzero_variance(rewards):
                expand_indices.append(idx)

        n_expanded = len(expand_indices)
        n_skipped = n_prompts - n_expanded

        self.total_prompts += n_prompts
        self.expanded_prompts += n_expanded
        self.skipped_prompts += n_skipped
        self.stage1_rollouts += n_prompts * self.g_probe
        self.stage2_rollouts += n_expanded * self.extra_rollouts
        self.std_equiv_rollouts += n_prompts * self.g_full
        return expand_indices

    @staticmethod
    def compute_group_advantages(
        rewards: Sequence[float], eps: float = 1e-6
    ) -> list[float] | None:
        """Compute exact GRPO standardized advantages, or ``None`` if variance is zero."""
        if len(rewards) < 2:
            return None
        vals = [float(r) for r in rewards]
        mean = sum(vals) / len(vals)
        std = math.sqrt(max(0.0, sum((r - mean) ** 2 for r in vals) / len(vals)))
        if std <= eps:
            return None
        return [(r - mean) / (std + eps) for r in vals]

    def telemetry(self) -> dict[str, Any]:
        """Return cumulative probing efficiency metrics."""
        actual_rollouts = self.stage1_rollouts + self.stage2_rollouts
        skip_rate = (
            self.skipped_prompts / float(self.total_prompts)
            if self.total_prompts > 0
            else 0.0
        )
        rollout_saving = (
            1.0 - actual_rollouts / float(self.std_equiv_rollouts)
            if self.std_equiv_rollouts > 0
            else 0.0
        )
        return {
            "g_probe": self.g_probe,
            "g_full": self.g_full,
            "total_prompts": self.total_prompts,
            "skipped_prompts": self.skipped_prompts,
            "expanded_prompts": self.expanded_prompts,
            "prompt_skip_rate": skip_rate,
            "stage1_rollouts": self.stage1_rollouts,
            "stage2_rollouts": self.stage2_rollouts,
            "actual_rollouts": actual_rollouts,
            "std_equiv_rollouts": self.std_equiv_rollouts,
            "rollout_saving_frac": rollout_saving,
        }
