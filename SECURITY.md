# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security issue in `trace-rl`, please report it privately via
GitHub Security Advisories on the repository rather than opening a public issue.
Please include a minimal reproduction, affected version, and expected impact.

## Checkpoint Loading Safety

`trace-rl` loads PyTorch checkpoints using `weights_only=True` whenever
loading `.pt`/`.pth` files to mitigate arbitrary pickle execution risks. Prefer
`.safetensors` checkpoints when exchanging weights across untrusted sources.
