# Disabled GitHub Actions Workflows

These workflows were parked in `.github/workflows.disabled/` (originally in commit `3b43c2a0`) so they do not run automatically or consume runner quota unless explicitly re-enabled. Move any workflow back into `.github/workflows/` when needed.

| Workflow | Purpose | Why Disabled |
|---|---|---|
| `build-wheels.yml` | Build manylinux CUDA binary wheels via `cibuildwheel` | Heavy tag-release matrix; run manually on release |
| `clean_old_artifacts.yml` | Weekly cleanup of old GitHub Actions artifacts | Optional scheduled maintenance |
| `deploy_docs.yml` | Build and deploy MkDocs site to GitHub Pages | Requires Pages write permissions and doc deploy opt-in |
| `examples.yml` | Execute example scripts under `examples/` | Optional extended verification beyond core `ci.yml` |
| `gpu.yml` | Run `@pytest.mark.gpu` hardware and benchmark tests | Requires `[self-hosted, gpu]` runner |
| `publish_pypi_oidc.yml` | Publish package to PyPI/TestPyPI via OIDC + Sigstore | Requires configured PyPI Trusted Publisher environment |
| `quality_gate.yml` | AST dead-code audit, header checks, and wheel CLI smoke | Optional extended hygiene gate |
| `release.yml` | Full release validation, checksums, GitHub Release upload, and PyPI publish | Requires release tags and OIDC environments |

> **Note:** Core lint (`ruff`), strict typing (`mypy --strict` on `_v2` benchmark modules), and the CPU test suite are active in `.github/workflows/ci.yml`.
