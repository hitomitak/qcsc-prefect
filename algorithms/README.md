# Reference Workflows

The workflows in this directory show how the QCSC Prefect toolkit (`packages/`) is meant to be
combined. They are not published on PyPI: install and run them from a clone of this repository.
Their internals may change without notice.

| Directory | Workflow | Loop | Reference | Solvers |
|---|---|---|---|---|
| [`sqd`](./sqd/README.md) | Sample once, then diagonalize | open | RHF | fulqrum (default), DICE, SBD |
| [`skqd`](./skqd/README.md) | Sample once, then diagonalize | open | RHF | DICE, SBD |
| [`sqd_de`](./sqd_de/README.md) | SQD with differential evolution of the circuit parameters | closed | RHF | SBD, DICE |
| [`uhf-sqd`](./uhf-sqd/README.md) | The `sqd_de` loop on a broken-symmetry UHF reference | closed | UHF | unrestricted SBD |

## Adding a Workflow

Add your workflow as a new directory under `algorithms/`, with its own `pyproject.toml`.
Declare the toolkit packages by name, and point uv at them with relative path sources, as the
existing workflows do:

```toml
[project]
dependencies = [
    "qcsc-prefect-qiskit",
]

[tool.uv.sources]
qcsc-prefect-qiskit = { path = "../../packages/qcsc-prefect-qiskit", editable = true }
```
