# Security Policy

## Scope and safety notice

SpermTriage is **research software, not a medical device**. It must not be used for clinical
diagnosis, patient management, or treatment decisions.

## Supported versions

| Version | Supported |
| --- | --- |
| `v1.0.0-paper` / `main` | Yes |
| Legacy 2025 commits (`fa4ada5` and earlier) | No |

## Reporting a vulnerability

If you discover a security issue (for example in dependency handling, weight-checksum
verification, archive extraction, or web demo input handling), please report it privately via
[GitHub Security Advisories](https://github.com/r-json/sperm-morphology-triage/security/advisories/new)
rather than opening a public issue.

Include:
- A description of the issue and affected file(s)
- Minimal reproduction steps
- Your environment (OS, Python version, package versions)

We aim to acknowledge reports within 7 days.

## Weight & dataset integrity

- Model weights are verified against pinned SHA-256 digests in `models/registry.yaml` before
  loading (`torch.load(..., weights_only=True)`).
- Official datasets are verified against Mendeley Data SHA-256 digests during `spermtriage data`.
- Never disable checksum verification or pass `weights_only=False` for untrusted checkpoints.
