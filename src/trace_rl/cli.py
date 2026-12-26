"""Command-line interface for trace-rl."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from trace_rl.core.bf16_audit import audit_bf16_deadzone
from trace_rl.core.ema import compute_ema_geometry, streaming_prefix_ema
from trace_rl.core.fp32_tracker import load_state_dict_any
from trace_rl.core.length_guard import LengthGuardSelector
from trace_rl.core.moe_s16 import compute_moe_gram_basis
from trace_rl.core.snr_gate import Rank1SNRExtrapolator


def _parse_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    if key == "bf16":
        return torch.bfloat16
    if key == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype {name!r}; choose 'bf16' or 'fp32'")


def _atomic_torch_save(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(out_path))


def _atomic_json_write(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp_path), str(out_path))


def _cmd_audit(args: argparse.Namespace) -> int:
    report = audit_bf16_deadzone(args.base, args.ckpt)
    if args.out:
        _atomic_json_write(report, Path(args.out))
    print(json.dumps(report, indent=2))
    return 0


def _cmd_ema(args: argparse.Namespace) -> int:
    dtype = _parse_dtype(args.dtype)
    ema_state = streaming_prefix_ema(args.ckpts, out_dtype=dtype)
    out_path = Path(args.out)
    _atomic_torch_save(ema_state, out_path)
    summary: dict[str, Any] = {
        "out": str(out_path),
        "n_ckpts": len(args.ckpts),
        "n_tensors": len(ema_state),
        "dtype": args.dtype,
    }
    if args.base:
        geom = compute_ema_geometry(
            args.base,
            args.ckpts[-1],
            ema_state,
            k_steps=len(args.ckpts),
        )
        summary["geometry"] = geom
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_extrap(args: argparse.Namespace) -> int:
    dtype = _parse_dtype(args.dtype)
    steps = [float(x.strip()) for x in args.steps.split(",") if x.strip()]
    extrapolator = Rank1SNRExtrapolator(
        r2_thresh=args.r2_thresh,
        snr_gate=not args.no_snr_gate,
    )
    state, stats = extrapolator.fit_and_extrapolate(
        args.base,
        args.ckpts,
        steps,
        target_step=args.target,
        out_dtype=dtype,
    )
    out_path = Path(args.out)
    _atomic_torch_save(state, out_path)
    payload = {
        "out": str(out_path),
        "target_step": float(args.target),
        "dtype": args.dtype,
        "snr_gate": not args.no_snr_gate,
        "r2_thresh": float(args.r2_thresh),
        "fit_stats": dataclasses.asdict(stats),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.sweep_json).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        rows = raw
    elif isinstance(raw, dict) and "rows" in raw:
        rows = raw["rows"]
    else:
        raise ValueError("sweep JSON must be a list of row dicts or an object with a 'rows' key")
    selector = LengthGuardSelector(max_trunc_increase=args.max_trunc_increase)
    best_target, meta = selector.select(rows, stop_trunc_rate=args.stop_trunc)
    print(json.dumps({"best_target": best_target, **meta}, indent=2))
    return 0


def _cmd_moe_basis(args: argparse.Namespace) -> int:
    state = load_state_dict_any(args.weight)
    key = args.key
    if key is None:
        candidates = [k for k, t in state.items() if t.ndim == 3]
        if not candidates:
            raise ValueError(f"No 3-D expert tensor found in {args.weight}")
        key = candidates[0]
    if key not in state:
        raise KeyError(f"Key {key!r} not found in {args.weight}")
    info = compute_moe_gram_basis(state[key], rank=args.rank)
    summary = {
        "key": key,
        "E": info["E"],
        "O": info["O"],
        "H": info["H"],
        "rank": info["rank"],
        "energy_frac": info["energy_frac"],
        "compression_ratio": info["compression_ratio"],
    }
    if args.out:
        out_path = Path(args.out)
        _atomic_torch_save({"S_basis": info["S_basis"]}, out_path)
        summary["out"] = str(out_path)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import numpy as np

    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "optional_packages": {
            "safetensors": importlib.util.find_spec("safetensors") is not None,
            "transformers": importlib.util.find_spec("transformers") is not None,
        },
        "checks": {},
    }
    if args.base:
        base_path = Path(args.base)
        report["checks"]["base_exists"] = base_path.exists()
        if base_path.exists():
            sd = load_state_dict_any(base_path)
            report["checks"]["base_n_tensors"] = len(sd)
    if args.ckpts:
        ckpt_status: list[dict[str, Any]] = []
        for cp in args.ckpts:
            p = Path(cp)
            item: dict[str, Any] = {"path": str(p), "exists": p.exists()}
            if p.exists():
                sd = load_state_dict_any(p)
                item["n_tensors"] = len(sd)
            ckpt_status.append(item)
        report["checks"]["ckpts"] = ckpt_status
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``trace-rl``."""
    parser = argparse.ArgumentParser(
        prog="trace-rl",
        description="Trajectory-aware checkpoint extrapolation, EMA diagnostics, BF16 auditing, and S16 MoE adapters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit BF16 deadzone and Q_u anti-correlation.")
    p_audit.add_argument("--base", required=True, help="Base checkpoint path.")
    p_audit.add_argument("--ckpt", required=True, help="Trained checkpoint path.")
    p_audit.add_argument("--out", help="Optional JSON output path.")
    p_audit.set_defaults(func=_cmd_audit)

    p_ema = sub.add_parser("ema", help="Compute streaming prefix EMA over checkpoints.")
    p_ema.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint paths to average.")
    p_ema.add_argument("--out", required=True, help="Output .pt path.")
    p_ema.add_argument("--base", help="Optional base checkpoint path for geometry diagnostics.")
    p_ema.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p_ema.set_defaults(func=_cmd_ema)

    p_extrap = sub.add_parser("extrap", help="Fit rank-1 SNR-gated trajectory extrapolation.")
    p_extrap.add_argument("--base", required=True, help="Base checkpoint path.")
    p_extrap.add_argument("--ckpts", nargs="+", required=True, help="Observed snapshot paths.")
    p_extrap.add_argument("--steps", required=True, help="Comma-separated observed step numbers.")
    p_extrap.add_argument("--target", type=float, required=True, help="Target step to predict.")
    p_extrap.add_argument("--out", required=True, help="Output .pt path.")
    p_extrap.add_argument("--r2-thresh", type=float, default=0.50)
    p_extrap.add_argument("--no-snr-gate", action="store_true")
    p_extrap.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p_extrap.set_defaults(func=_cmd_extrap)

    p_sel = sub.add_parser("select", help="Select target step with length-guard truncation cap.")
    p_sel.add_argument("--sweep-json", required=True, help="JSON file with sweep rows.")
    p_sel.add_argument("--stop-trunc", type=float, required=True, help="Baseline stop truncation rate.")
    p_sel.add_argument("--max-trunc-increase", type=float, default=0.05)
    p_sel.set_defaults(func=_cmd_select)

    p_moe = sub.add_parser("moe-basis", help="Compute S16 shared input Gram basis for a 3-D MoE tensor.")
    p_moe.add_argument("--weight", required=True, help="Checkpoint containing a 3-D expert tensor.")
    p_moe.add_argument("--rank", type=int, default=16)
    p_moe.add_argument("--key", help="Optional tensor key (defaults to first 3-D tensor).")
    p_moe.add_argument("--out", help="Optional .pt path to save the basis tensor.")
    p_moe.set_defaults(func=_cmd_moe_basis)

    p_doc = sub.add_parser("doctor", help="Inspect runtime dependencies and optional checkpoint paths.")
    p_doc.add_argument("--base", help="Optional base checkpoint path to probe.")
    p_doc.add_argument("--ckpts", nargs="*", help="Optional checkpoint paths to probe.")
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
