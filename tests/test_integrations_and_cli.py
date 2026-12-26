from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from trace_rl.integrations.hf_trainer import TraceCallback
from trace_rl.integrations.pytorch_loop import TraceHook
from trace_rl.integrations.verl_hook import VerlCheckpointHook

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)
    return subprocess.run(
        [sys.executable, "-m", "trace_rl.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )


def test_trace_callback_and_pytorch_loop(tmp_path: Path) -> None:
    class Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, 4))

    model = Toy()
    cb = TraceCallback(tmp_path / "hf", save_steps=[2, 4])
    ctrl = SimpleNamespace(should_save=False)
    for s in (1, 2, 3, 4):
        with torch.no_grad():
            model.w.fill_(float(s))
        cb.on_step_end(args=None, state=SimpleNamespace(global_step=s), control=ctrl, model=model)
    assert [s for s, _ in cb.snapshot_paths()] == [2, 4]

    base = {"w": torch.zeros(4, 4)}
    hook = TraceHook(
        tmp_path / "pt_extrap",
        save_steps=[10, 20, 30],
        mode="extrap",
        base_state=base,
        target_step=60.0,
    )
    for s in (10, 20, 30):
        with torch.no_grad():
            model.w.fill_(float(s) / 30.0)
        hook.step(s, model)
    out, stats = hook.finalize(model=model, out_dtype=torch.float32)
    assert stats.n_gated_active == 1
    assert torch.allclose(out["w"], torch.full((4, 4), 2.0), atol=1e-5)
    assert torch.allclose(model.w, torch.full((4, 4), 2.0), atol=1e-5)

    hook_ema = TraceHook(tmp_path / "pt_ema", save_steps=[1, 2], mode="ema")
    with torch.no_grad():
        model.w.fill_(1.0)
    hook_ema.step(1, model)
    with torch.no_grad():
        model.w.fill_(3.0)
    hook_ema.step(2, model)
    ema_out, meta = hook_ema.finalize(out_dtype=torch.float32)
    assert meta["mode"] == "ema"
    assert torch.allclose(ema_out["w"], torch.full((4, 4), 2.0), atol=1e-6)


def test_verl_checkpoint_hook(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "verl_run"
    ckpt_root.mkdir()
    base_path = tmp_path / "base.pt"
    torch.save({"w": torch.zeros(4, 4)}, base_path)
    for s in (10, 20, 30):
        d = ckpt_root / f"global_step_{s}"
        d.mkdir()
        torch.save({"w": torch.full((4, 4), s / 30.0)}, d / "pytorch_model.bin")

    hook = VerlCheckpointHook(ckpt_root, save_steps=[10, 20, 30])
    disc = hook.discover_checkpoints()
    assert [s for s, _ in disc] == [10, 20, 30]

    ema_p = hook.run_ema(tmp_path / "ema.pt", out_dtype=torch.float32)
    assert torch.allclose(torch.load(ema_p, weights_only=True)["w"], torch.full((4, 4), 2.0 / 3.0), atol=1e-5)

    ext_p, stats = hook.run_extrap(base_path, 60.0, tmp_path / "ext.pt", out_dtype=torch.float32)
    assert stats.n_gated_active == 1
    assert torch.allclose(torch.load(ext_p, weights_only=True)["w"], torch.full((4, 4), 2.0), atol=1e-5)


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    help_res = _run_cli("--help")
    for cmd in ("audit", "ema", "extrap", "select", "moe-basis", "doctor"):
        assert cmd in help_res.stdout

    torch.manual_seed(0)
    w0 = torch.randn(8, 8)
    u = torch.randn(8, 8)
    u = u / u.norm()
    base_p = tmp_path / "base.pt"
    torch.save({"layers.0.self_attn.q_proj.weight": w0}, base_p)
    ckpts = []
    for s in (10, 20, 30):
        cp = tmp_path / f"step_{s}_fp32.pt"
        torch.save({"layers.0.self_attn.q_proj.weight": w0 + (s / 30.0) * u}, cp)
        ckpts.append(str(cp))

    # audit
    audit_json = tmp_path / "audit.json"
    a_res = _run_cli("audit", "--base", str(base_p), "--ckpt", ckpts[-1], "--out", str(audit_json))
    assert audit_json.is_file()
    assert json.loads(a_res.stdout)["n_tensors"] == 1

    # ema
    ema_out = tmp_path / "ema.pt"
    e_res = _run_cli("ema", "--ckpts", *ckpts, "--out", str(ema_out), "--base", str(base_p), "--dtype", "fp32")
    assert ema_out.is_file()
    assert json.loads(e_res.stdout)["geometry"]["regime"] == "linear"

    # extrap
    ext_out = tmp_path / "ext.pt"
    x_res = _run_cli(
        "extrap", "--base", str(base_p), "--ckpts", *ckpts,
        "--steps", "10,20,30", "--target", "60", "--out", str(ext_out), "--dtype", "fp32",
    )
    assert ext_out.is_file()
    assert json.loads(x_res.stdout)["fit_stats"]["n_gated_active"] == 1

    # select
    sweep_p = tmp_path / "sweep.json"
    sweep_p.write_text(
        json.dumps([
            {"target_step": 40, "val_final_pass@1": 0.60, "val_truncation_rate": 0.02},
            {"target_step": 50, "val_final_pass@1": 0.70, "val_truncation_rate": 0.06},
            {"target_step": 60, "val_final_pass@1": 0.80, "val_truncation_rate": 0.15},
        ]),
        encoding="utf-8",
    )
    s_res = _run_cli("select", "--sweep-json", str(sweep_p), "--stop-trunc", "0.02", "--max-trunc-increase", "0.05")
    assert json.loads(s_res.stdout)["best_target"] == 50.0

    # moe-basis
    moe_p = tmp_path / "moe.pt"
    basis_out = tmp_path / "basis.pt"
    torch.save({"gate_up_proj": torch.randn(4, 8, 16)}, moe_p)
    m_res = _run_cli("moe-basis", "--weight", str(moe_p), "--rank", "8", "--out", str(basis_out))
    assert basis_out.is_file()
    assert json.loads(m_res.stdout)["rank"] == 8

    # doctor
    d_res = _run_cli("doctor", "--base", str(base_p), "--ckpts", *ckpts)
    doc = json.loads(d_res.stdout)
    assert doc["checks"]["base_exists"] is True
    assert len(doc["checks"]["ckpts"]) == 3
