<h1 align="center">
  <img src="docs/images/logo/logo-horizontal.svg" alt="QCSC Prefect" width="480">
</h1>

QCSC Prefect lets quantum-centric supercomputing (QCSC) workflows run quantum circuits and HPC
applications as Prefect tasks. A workflow calls an HPC solver like a Python function, and the
same code runs on Miyabi, Fugaku, Slurm clusters or a local machine.

## Why QCSC Prefect

[Prefect](https://www.prefect.io/) is an open-source workflow orchestration framework for
Python. A workflow is a Python function made of tasks; Prefect runs it, retries failed tasks,
caches their results and shows every run in a web UI.

A QCSC workflow combines quantum circuits with HPC applications. QCSC Prefect lets the
workflow use those HPC applications without HPC knowledge:

- **No job scripts.** The workflow calls an HPC application like a function; QCSC Prefect
  submits the job, waits for it and returns the result.
- **Same code on every site.** Miyabi, Fugaku, Slurm clusters and the local machine differ
  only in their site configuration.
- **Switch HPC applications by name.** A workflow changes, for example, the solver by naming a
  different one.

Diagonalization solvers for SQD are the first such HPC applications; the reference workflows
sample a subspace on a quantum computer and diagonalize the Hamiltonian in it with one of:

| Solver | Method | Package |
|---|---|---|
| [DICE](https://github.com/caleb-johnson/Dice) | SHCI | [`qcsc-prefect-dice`](./packages/qcsc-prefect-dice) |
| [SBD](https://github.com/r-ccs-cms/sbd) | Davidson | [`qcsc-prefect-sbd`](./packages/qcsc-prefect-sbd) |
| [fulqrum](https://github.com/Qiskit/qiskit-fulqrum) | Subspace eigensolver (CPU / GPU) | [`qcsc-prefect-fulqrum`](./packages/qcsc-prefect-fulqrum) |

The solvers are not installed by `pip`; each is built once per site. Other HPC applications,
such as fragmentation methods, are integrated the same way.

## How It Works

<p align="center">
  <img src="docs/images/img-overview.svg" alt="The workflow refers to the quantum backend and the HPC application by name; the workflow host submits the jobs, and each system's configuration decides where they run." width="760">
</p>

- Set up the site configuration once on each system: the HPC application build, queue,
  project and MPI layout.
- The workflow refers to it by name, so the same code runs on every system.
- The workflow runs on a workflow host, such as a pre/post node; QCSC Prefect submits its jobs to
  the quantum computer and the HPC system.
- Moving to another system means adding its configuration; the workflow does not change.

[HPC-Prefect Concept](./docs/concept.md) explains the model in detail.

## How This Repository Is Meant to Be Used

QCSC Prefect has two layers with different purposes.

- **Toolkit (`packages/`, published on PyPI).** Everything needed to write your own QCSC
  workflows with Prefect: HPC site configuration and scheduler adapters, job submission,
  quantum execution through QRMI, and integrations with native HPC applications
  (DICE, SBD, fulqrum). Install it with `pip install "qcsc-prefect[...]"`. These packages are
  versioned together and are the supported public API.
- **Reference workflows (`algorithms/`, not published).** Complete workflows, such as SQD and
  SKQD, that show how the toolkit is meant to be combined. They are run from a clone of this
  repository, and their internals may change without notice.

**Build your own workflow.** To build a workflow on top of the reference workflows, clone (or
fork) this repository and add it as a new directory under `algorithms/`; see
[algorithms/README.md](./algorithms/README.md).

**Bring your own HPC application.** To call your own HPC application, such as an MPI program,
from a workflow, follow the BitCount tutorial for
[Miyabi](./docs/tutorials/create_qcsc_workflow_for_miyabi.md),
[Fugaku](./docs/tutorials/create_qcsc_workflow_for_fugaku.md) or
[a local Slurm cluster](./docs/tutorials/create_qcsc_workflow_for_local_slurm.md). It builds an
MPI program, configures it for the site and runs it from a workflow.

**Try a single feature.** `examples/` holds minimal demos of single features, such as a
hello-world job per HPC site or QRMI sampling.

## Documentation

Full documentation: https://qiskit-community.github.io/qcsc-prefect/

- **Understand the model:** [HPC-Prefect Concept](./docs/concept.md)
- **Write your first workflow:** BitCount tutorial for
  [Miyabi](./docs/tutorials/create_qcsc_workflow_for_miyabi.md),
  [Fugaku](./docs/tutorials/create_qcsc_workflow_for_fugaku.md) or
  [a local Slurm cluster](./docs/tutorials/create_qcsc_workflow_for_local_slurm.md);
  hello demo for [Miyabi](./examples/miyabi_prefect_hello_demo/README.md) or
  [Fugaku](./examples/fugaku_prefect_hello_demo/README.md)
- **Run a reference workflow:** [SQD](./algorithms/sqd/README.md),
  [SKQD](./algorithms/skqd/README.md),
  [SQD-DE](./docs/tutorials/run_sbd_closed_loop_workflow.md)
  ([Fugaku](./docs/tutorials/run_sbd_closed_loop_workflow_fugaku.md)),
  [UHF-SQD](./docs/tutorials/run_uhf_sqd_closed_loop_workflow.md)
- **Use a solver:** [DICE](./docs/howto/howto_use_dice_prefect.md),
  [SBD](./packages/qcsc-prefect-sbd/README.md),
  [fulqrum](./docs/howto/howto_use_fulqrum_prefect.md);
  [size the solver resources](./docs/tutorials/configure_sqd_solver_resources.md)
- **Run quantum circuits:** [Native Qiskit on Prefect](./docs/howto/howto_use_native_qiskit_prefect.md),
  [quantum sources](./docs/howto/howto_use_quantum_source.md),
  [QRMI on Slurm](./docs/howto/howto_qrmi_slurm_sampler.md)

## Installation

QCSC Prefect requires Python 3.11 or later.

Install the core QCSC Prefect packages from PyPI with:

```bash
pip install qcsc-prefect
```

Install the core packages plus the native Qiskit integration with:

```bash
pip install "qcsc-prefect[qiskit]"
```

Install the core packages plus the Python-side DICE integration with:

```bash
pip install "qcsc-prefect[dice]"
```

Install the core packages plus the Python-side SBD integration with:

```bash
pip install "qcsc-prefect[sbd]"
```

Install all optional integrations with:

```bash
pip install "qcsc-prefect[all]"
```

The DICE integration can also be installed directly:

```bash
pip install qcsc-prefect-dice
```

For source development, install the workspace with uv from the repository root:

```bash
git clone https://github.com/qiskit-community/qcsc-prefect.git
cd qcsc-prefect
uv sync --all-packages
uv run pytest
```

The root `pyproject.toml` is a workspace coordinator and is not the package published to PyPI.
Each package under `packages/` remains independently buildable.

The HPC applications themselves are not installed by `pip`; build them on each target system:

- DICE and SBD: see [DICE](./docs/howto/howto_use_dice_prefect.md) and
  [SBD](./packages/qcsc-prefect-sbd/README.md). Build SBD drivers from the current
  `packages/qcsc-prefect-sbd/native/main.cc`, so that they report their integral layout
  (`sbd_build_info.txt`); a restricted run on a driver without that report logs a warning and
  its energy is not verified, and an unrestricted run requires it. The unrestricted driver
  `diag_uhf` for `algorithms/uhf-sqd` is built with `UHF=1`.
- fulqrum: build it with `packages/qcsc-prefect-fulqrum/native/build_fulqrum.sh`.

## Repository Structure

```
qcsc-prefect/
├── packages                      toolkit, published on PyPI
│   ├── qcsc-prefect              meta-package for the core packages
│   ├── qcsc-prefect-core         common execution model (ExecutionProfile)
│   ├── qcsc-prefect-blocks       command, execution-profile and HPC-profile schemas
│   ├── qcsc-prefect-adapters     local runtime and scheduler adapters per target
│   ├── qcsc-prefect-executor     entry points that dispatch jobs to a target
│   ├── qcsc-prefect-qiskit       quantum execution through QRMI and Qiskit Runtime
│   ├── qcsc-prefect-dice         DICE SHCI solver
│   ├── qcsc-prefect-fulqrum      fulqrum subspace eigensolver
│   └── qcsc-prefect-sbd          SBD Davidson solver
├── algorithms                    reference workflows, not published
├── examples                      minimal demos of single features
├── docs                          concept, tutorials and how-to guides
├── scripts                       release tooling
└── pyproject.toml                uv workspace coordinator
```

The reference workflows (SQD, SKQD, SQD-DE, UHF-SQD) are listed in
[algorithms/README.md](./algorithms/README.md).

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup and checks, and
[RELEASING.md](./RELEASING.md) for the release process.
