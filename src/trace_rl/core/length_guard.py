"""Length-guarded checkpoint selection and bootstrap-grounded dev-set recommendations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _extract_score(row: dict[str, Any]) -> float:
    if "val_final_pass@1" in row:
        return float(row["val_final_pass@1"])
    if "pass@1" in row:
        return float(row["pass@1"])
    raise KeyError("Sweep row must contain 'val_final_pass@1' or 'pass@1'")


def _extract_trunc(row: dict[str, Any]) -> float:
    if "val_truncation_rate" in row:
        return float(row["val_truncation_rate"])
    if "truncation_rate" in row:
        return float(row["truncation_rate"])
    raise KeyError("Sweep row must contain 'val_truncation_rate' or 'truncation_rate'")


def _extract_t0(row: dict[str, Any]) -> float:
    if "val_t0_pass@1" in row:
        return float(row["val_t0_pass@1"])
    if "t0_pass@1" in row:
        return float(row["t0_pass@1"])
    return _extract_score(row)


class LengthGuardSelector:
    """Selects the highest-scoring target step subject to a truncation-rate cap.

    If no candidate satisfies ``truncation_rate <= stop_trunc_rate + max_trunc_increase``,
    falls back to the candidate(s) with the lowest truncation rate.
    """

    def __init__(self, max_trunc_increase: float = 0.05) -> None:
        if max_trunc_increase < 0.0:
            raise ValueError(f"max_trunc_increase must be >= 0, got {max_trunc_increase}")
        self.max_trunc_increase = float(max_trunc_increase)

    def select(
        self,
        sweep_rows: Sequence[dict[str, Any]],
        stop_trunc_rate: float,
    ) -> tuple[float, dict[str, Any]]:
        """Return ``(best_target_step, metadata)`` from validation sweep rows."""
        if not sweep_rows:
            raise ValueError("sweep_rows must be non-empty")

        cap = float(stop_trunc_rate) + self.max_trunc_increase
        eligible = [row for row in sweep_rows if _extract_trunc(row) <= cap + 1e-12]
        used_fallback = False
        if not eligible:
            used_fallback = True
            min_tr = min(_extract_trunc(row) for row in sweep_rows)
            eligible = [row for row in sweep_rows if _extract_trunc(row) <= min_tr + 1e-12]

        best = max(
            eligible,
            key=lambda row: (
                _extract_score(row),
                _extract_t0(row),
                -float(row["target_step"]),
            ),
        )
        best_target = float(best["target_step"])
        meta: dict[str, Any] = {
            "trunc_cap": cap,
            "n_eligible": len(eligible),
            "used_fallback": used_fallback,
            "selected_target": best_target,
            "selected_score": _extract_score(best),
            "selected_trunc_rate": _extract_trunc(best),
        }
        return best_target, meta


def recommend_dev_size_and_cap(headroom: str = "medium") -> dict[str, Any]:
    """Recommend validation set size ``m`` and truncation cap ``max_trunc_increase``.

    Grounded in the empirical bootstrap selection law: tighter caps require
    more headroom or larger validation sets to avoid overly conservative picks.
    """
    key = headroom.strip().lower()
    if key in ("low", "tight"):
        return {
            "headroom": "low",
            "dev_size": 100,
            "max_trunc_increase": 0.02,
            "rationale": "Conservative truncation cap when baseline truncation leaves little headroom.",
        }
    if key == "medium":
        return {
            "headroom": "medium",
            "dev_size": 100,
            "max_trunc_increase": 0.05,
            "rationale": "Balanced default (m=100, dcap=0.05) with strong selection reliability.",
        }
    if key in ("high", "large", "relaxed"):
        return {
            "headroom": "high",
            "dev_size": 200,
            "max_trunc_increase": 0.08,
            "rationale": "High-reliability regime (m=200, dcap=0.08) minimizing false-negative rejections.",
        }
    raise ValueError(
        f"Unknown headroom {headroom!r}; expected one of 'low', 'medium', 'high'"
    )
