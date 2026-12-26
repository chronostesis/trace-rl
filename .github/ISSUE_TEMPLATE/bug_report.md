---
name: Bug report
about: Report a reproducible bug or unexpected behavior in trace-rl
title: "[Bug] "
labels: ["bug"]
assignees: []
---

## Summary

A clear and concise description of what happened.

## Reproduction Snippet

Minimal self-contained Python snippet (or CLI command) that reproduces the issue:

```python
import torch
import trace_rl

# Minimal repro here
```

## Expected vs. Actual Behavior

- **Expected:**
- **Actual:** (include full traceback if applicable)

## Environment

Please paste the output of `trace-rl doctor` along with the details below:

```text
<paste `trace-rl doctor` output here>
```

- **trace-rl version:**
- **PyTorch version:**
- **Model dtype:** (e.g., `float32`, `bfloat16`, `float16`)
- **Device / CUDA:** (e.g., CPU, CUDA 12.x, MPS)
- **Python version / OS:**

## Additional Context

Any extra logs, config flags, or observations that may help diagnose the issue.
