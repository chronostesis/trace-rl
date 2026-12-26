## Summary

Briefly describe what this PR changes and why.

Related issue: <!-- e.g., Fixes #123 -->

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Documentation / examples
- [ ] Refactor / maintenance / CI

## Checklist

- [ ] `ruff check src tests examples` passes with no errors
- [ ] `pytest -v tests/` passes (new/updated tests added for behavior changes)
- [ ] Relevant examples (`examples/0*.py`) and `python benchmarks/reproduce_icml2027/verify_all_theory_cpu.py` pass (if affected)
- [ ] Documentation updated (`README.md`, `README_zh.md`, `docs/`) and `mkdocs build --strict` passes (if affected)
- [ ] `python scripts/pre_publish_audit.py` passes (`PRE_PUBLISH_AUDIT_PASSED`)
- [ ] No secrets, local paths, private IPs, internal IDs, or files > 2 MB are included
- [ ] Changes comply with Apache-2.0 licensing and contain no external benchmark hidden tests or solutions
