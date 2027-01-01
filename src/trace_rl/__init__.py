"""trace-rl: Trajectory-aware checkpoint extrapolation and subspace adapters for RLVR."""

from trace_rl.core.adaptive_probe import AdaptiveGroupProbe, CrossStepGroupAllocator
from trace_rl.core.bf16_audit import audit_bf16_deadzone, polar_zero_fraction
from trace_rl.core.ema import (
    apply_norm_matched_ema,
    apply_radial_shrinkage,
    compute_ema_geometry,
    horizon_aware_prefix_ema,
    streaming_prefix_ema,
)
from trace_rl.core.fp32_tracker import (
    FP32TrajectoryTracker,
    is_target_2d_tensor,
    load_state_dict_any,
    save_fp32_snapshot,
)
from trace_rl.core.length_guard import (
    LengthGuardSelector,
    recommend_dev_size_and_cap,
)
from trace_rl.core.moe_s16 import (
    S16NativeExperts,
    compute_moe_gram_basis,
    wrap_moe_layers_s16,
)
from trace_rl.core.online_ema import OnlineHorizonEMA
from trace_rl.core.snr_gate import FitStats, Rank1SNRExtrapolator
from trace_rl.core.stop_monitor import OnlineStopMonitor, StopDecision, StopSnapshot
from trace_rl.eval.stats import (
    aggregate_multiseed,
    paired_bootstrap_compare,
    paired_mcnemar_exact,
)
from trace_rl.gram_orth import (
    apply_gram_orth_to_params,
    compute_weight_gram_basis,
    gram_orth_damp_grad,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "AdaptiveGroupProbe",
    "CrossStepGroupAllocator",
    "FP32TrajectoryTracker",
    "FitStats",
    "LengthGuardSelector",
    "OnlineHorizonEMA",
    "OnlineStopMonitor",
    "Rank1SNRExtrapolator",
    "S16NativeExperts",
    "StopDecision",
    "StopSnapshot",
    "aggregate_multiseed",
    "apply_gram_orth_to_params",
    "apply_norm_matched_ema",
    "apply_radial_shrinkage",
    "audit_bf16_deadzone",
    "compute_ema_geometry",
    "compute_moe_gram_basis",
    "compute_weight_gram_basis",
    "gram_orth_damp_grad",
    "horizon_aware_prefix_ema",
    "is_target_2d_tensor",
    "load_state_dict_any",
    "paired_bootstrap_compare",
    "paired_mcnemar_exact",
    "polar_zero_fraction",
    "recommend_dev_size_and_cap",
    "save_fp32_snapshot",
    "streaming_prefix_ema",
    "wrap_moe_layers_s16",
]
