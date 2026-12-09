# QCSC Prefect

Toolkit for writing portable quantum-centric supercomputing (QCSC) workflows with Prefect.
The same workflow code runs on several HPC systems by switching profile blocks.

This meta-package installs the core packages: `qcsc-prefect-core`, `qcsc-prefect-blocks`,
`qcsc-prefect-adapters` and `qcsc-prefect-executor`.

Optional extras:

- `qcsc-prefect[qiskit]` installs the Qiskit integration (quantum execution through QRMI).
- `qcsc-prefect[dice]` installs the Python-side DICE integration.
- `qcsc-prefect[sbd]` installs the Python-side SBD integration.
- `qcsc-prefect[fulqrum]` installs the Python-side fulqrum integration.
- `qcsc-prefect[all]` installs all optional QCSC Prefect integrations.

Reference workflows built on this toolkit, such as SQD and SKQD, are not published on PyPI.
They are in the `algorithms/` directory of the
[repository](https://github.com/qiskit-community/qcsc-prefect).
