# Contributing to QCSC Prefect

## Development Setup

Install the workspace with uv from the repository root:

```bash
git clone https://github.com/qiskit-community/qcsc-prefect.git
cd qcsc-prefect
uv sync --all-packages
uv run pytest
```

## Contribution Guidelines

1. Install pre-commit hooks:
   - `pre-commit install`
2. Run checks before commit:
   - `pre-commit run --all-files`
   - or let them run automatically on `git commit`
3. Run the same checks as CI before opening a pull request:
   - `uv run ruff check .`
   - `uv run ruff format --check .`
   - `uv run pytest`
4. (Optional) Hide the bulk formatting commit from local `git blame`:
   - `git config blame.ignoreRevsFile .git-blame-ignore-revs`

When adding a new HPC target, include:

- adapter implementation under `packages/qcsc-prefect-adapters/`
- executor integration under `packages/qcsc-prefect-executor/`
- at least one runnable example under `examples/`

## Code Management

Code quality checks are configured with pre-commit (`.pre-commit-config.yaml`):

- `ruff check --fix`
- `ruff format`
- `bandit` (Python security checks for medium/high-confidence findings)
- `detect-secrets` (secret scanning backed by `.secrets.baseline`)
- basic repository hygiene hooks (`check-yaml`, trailing whitespace, EOF fix, merge conflict checks)

The `CI` workflow (`.github/workflows/ci.yml`) runs on every pull request and on pushes to `main`:

- `Lint`: `ruff check` and `ruff format --check`
- `Test (Python 3.11–3.13)`: `pytest` against all workspace packages
- `CI OK`: aggregate status; use this as the required check for branch protection

`pytest` and `ruff` are defined in the root `dev` dependency group, which `uv sync` installs by default.
The ruff version is pinned so pre-commit and CI produce identical results; to upgrade it, bump the pin
in the root `pyproject.toml` and run `uv run ruff format .` in a dedicated pull request.
Miyabi/Fugaku integration tests are skipped in CI and must be run manually on the login nodes.

## Releases

Maintainers release by following [RELEASING.md](./RELEASING.md).
