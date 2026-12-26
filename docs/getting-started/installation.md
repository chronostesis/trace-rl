# Installation

`trace-rl` requires **Python 3.10+** and keeps its core runtime minimal (`numpy>=1.24`, `torch>=2.1`).

## Standard Install

Clone the repository and install with your preferred optional extras:

```bash
git clone https://github.com/chronostesis/trace-rl.git
cd trace-rl

# Minimal core (numpy + torch only)
pip install -e .

# Recommended: safetensors + transformers support
pip install -e ".[all]"
```

## Optional Dependency Groups

From `pyproject.toml`:

| Extra | Packages Added | Needed For |
| :--- | :--- | :--- |
| *(none)* | `numpy>=1.24`, `torch>=2.1` | Core `ema`, `snr_gate`, `length_guard`, `bf16_audit`, `moe_s16`, `eval.stats`, CLI |
| `safetensors` | `safetensors>=0.4` | Loading Hugging Face `.safetensors` checkpoints directly via `load_state_dict_any` |
| `hf` | `transformers>=4.40` | `trace_rl.integrations.hf_trainer.TraceCallback` for HF `Trainer` / TRL `GRPOTrainer` |
| `dev` | `pytest>=7.4`, `safetensors>=0.4`, `transformers>=4.40` | Running the test suite and local verification |
| `all` | `safetensors>=0.4`, `transformers>=4.40` | All runtime integrations |

## Verify Your Installation

Run the built-in diagnostic command:

```bash
trace-rl doctor
```

It reports Python version, PyTorch version, CUDA / BF16 availability, and whether optional dependencies (`safetensors`, `transformers`) are installed.

To run the CPU-only theory verification scripts (no GPU required):

```bash
python benchmarks/reproduce_icml2027/verify_all_theory_cpu.py
```

See [benchmarks/reproduce_icml2027/README.md](https://github.com/chronostesis/trace-rl/blob/main/benchmarks/reproduce_icml2027/README.md) for expected outputs and tolerances.
