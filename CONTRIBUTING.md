# Contributing to `trace-rl`

Thank you for your interest in contributing to `trace-rl`!

## Development Setup

```bash
python -m pip install -e ".[dev]"
pytest -v tests/
```

## Guidelines

1. Keep core numerical paths deterministic and tested with synthetic unit tests.
2. Preserve host-RAM efficiency: stream checkpoints one at a time where possible
   and accumulate global norms/moments in FP64.
3. Keep optional dependencies (`safetensors`, `transformers`) lazily imported
   so `trace-rl` remains lightweight with only `torch` and `numpy`.
4. Avoid committing checkpoints, model weights, secrets, or machine-specific paths.
5. Format code clearly with type annotations and concise docstrings.

## Pull Requests

- Ensure all existing and new tests pass via `PYTHONPATH=src pytest -v tests/`.
- Update `CHANGELOG.md` for user-visible changes.
