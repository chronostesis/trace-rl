"""Example 2: Drop-in TraceCallback for Hugging Face / TRL GRPOTrainer.

Shows how to attach ``TraceCallback`` to a trainer loop using a lightweight
CPU mock of ``TrainingArguments``, ``TrainerState``, and ``TrainerControl``
(no internet access or model downloads required).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from trace_rl.core.ema import compute_ema_geometry, streaming_prefix_ema
from trace_rl.integrations.hf_trainer import TraceCallback


def main() -> None:
    torch.manual_seed(42)
    # In real TRL usage:
    #   from trl import GRPOTrainer
    #   trainer = GRPOTrainer(..., callbacks=[callback])
    model = nn.Sequential(
        nn.Linear(32, 32, bias=False),
        nn.SiLU(),
        nn.Linear(32, 16, bias=False),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    save_steps = [10, 20, 30]
    with tempfile.TemporaryDirectory() as tmp:
        callback = TraceCallback(
            save_dir=Path(tmp) / "grpo_fp32_snaps",
            save_steps=save_steps,
        )
        args = SimpleNamespace(output_dir=tmp)
        control = SimpleNamespace(should_training_stop=False)

        # Synthetic RL/regression step loop invoking TrainerCallback.on_step_end
        x = torch.randn(16, 32)
        y = torch.randn(16, 16)
        for step in range(1, 31):
            opt.zero_grad()
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            opt.step()

            state = SimpleNamespace(global_step=step)
            callback.on_step_end(args, state, control, model=model)

        stop_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        saved = callback.snapshot_paths()
        ema_state = streaming_prefix_ema(
            [p for _, p in saved], out_dtype=torch.float32
        )
        geom = compute_ema_geometry(
            base_state, stop_state, ema_state, k_steps=len(saved)
        )

    print("=== TRL / HF Trainer TraceCallback Demo ===")
    print(f"Captured FP32 snapshots : {[s for s, _ in saved]}")
    print(f"||d_stop||_F            : {geom['norm_stop']:.4f}")
    print(f"||d_ema||_F             : {geom['norm_ema']:.4f}")
    print(f"alpha_ema               : {geom['alpha_ema']:.4f}")
    print(f"Theorem 6D regime       : {geom['regime']} (cut={geom['variance_cut_pct']:.2f}%)")


if __name__ == "__main__":
    main()
