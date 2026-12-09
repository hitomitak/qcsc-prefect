# Releasing QCSC Prefect

## Versioning Policy

Each sub-package under `packages/` maintains its own version in its own `pyproject.toml`.
The root project is a workspace coordinator (`qcsc-prefect-workspace`) and is not intended for distribution.
For a coordinated PyPI release, keep the `qcsc-prefect-*` package versions and exact internal
dependency pins aligned, for example `0.1.0`.

## Release Workflow

Maintainers publish through GitHub Actions with PyPI Trusted Publishing.
Trusted Publisher is already configured for the PyPI projects.
Do not add PyPI API tokens or password secrets to this repository.

Normal release flow:

1. Run the `Prepare release` workflow with `old_version` and `new_version`.
2. Open a pull request manually from the generated `release/v<new_version>` branch.
3. Review and merge the release PR.
4. Push tag `v<new_version>`.
5. Approve the `pypi` environment deployment in GitHub Actions.
6. Confirm PyPI installation.

The `pypi-publish.yml` workflow validates tag/package version consistency before publishing.

After release, verify installation with:

```bash
python -m pip install "qcsc-prefect==<version>"
python -m pip install "qcsc-prefect[all]==<version>"
```

If a broken release is published, prefer yanking over deleting.
