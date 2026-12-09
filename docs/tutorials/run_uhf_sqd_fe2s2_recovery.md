# Reproduce the [2Fe-2S] UHF-SQD Recovery from a Public Sample Pool

This tutorial re-diagonalizes the [Fe2S2(SCH3)4]2- sample pool that was measured on `ibm_fez`
for the BS-UHF SQD paper (arXiv:2611.04496). It runs the `uhf-sqd` flow on CPUs, with no quantum
device and no GPU: the flow reads the saved pool instead of sampling, builds the broken-symmetry
UHF (BS-UHF) reference, and runs the configuration recovery with K-batch subsampling.

It is the first of the two source examples tracked in
[#91](https://github.com/qiskit-community/qcsc-prefect/issues/91), ported from the UHF-SQD
source's `sbd_uhf_recover_any_molecule` example.

> **Credits.** The saved-pool recovery, its checkpoints, this example, its run settings and the
> expected values are the work of kunalroy332, with contributions by
> Boseong Kim; the FCIDUMP and the sample pools are the paper's Zenodo deposit. This repository
> ports them into `uhf-sqd`; "Differences from the source" in the
> [README](https://github.com/qiskit-community/qcsc-prefect/blob/main/algorithms/uhf-sqd/README.md)
> lists what the port changed.

> **Status (checked on 2026-12-01)**
>
> | Run | Paper or author | This tutorial |
> |---|---|---|
> | BS-UHF reference | E = -116.512692 Ha, <S^2> = 4.893 | -116.5126917 Ha, 4.8932 |
> | One pass, d = 1732 x 1732 = 2,999,824 | about -116.554 to -116.557 Ha | -116.5542447 Ha, 41 s |
> | 3 recovery steps x 3 K-batches, sqd_dim = 2 x 10^7 | -116.599974 Ha | -116.5999737 Ha, 2.6 h |
>
> **How these values were obtained.** The one-pass row was also run through a Prefect server,
> with the blocks and the call of Steps 2 and 3 (2026-12-02): the same energy to the last digit,
> in 52 s. The BS-UHF and the 3 x 3 rows come from calling the flow function `uhf_sqd_de`
> directly, with its tasks run in place and the Prefect blocks, logger and artifacts replaced in
> memory, because no Prefect server could start on the first machine; everything that computes
> (the reference, the pool check, recovery, subsampling, the checkpoint, `SBDSolverJob`, the
> local executor and `diag_uhf`) was the real code. The 3 x 3 run was not repeated through
> Prefect.
>
> The runs used one MPI rank with 12 OpenMP threads on an Apple M5 Max (64 GB), SBD `95bf45a`,
> qiskit-addon-sqd 0.14.0 and PySCF 2.15.0, with the
> source's seed and settings; that is why the last row repeats the paper's digits. Recovery draws
> random subspaces, so with another seed, another version of `qiskit-addon-sqd`, or another
> machine, expect results within about a mHa of these; another seed or a longer run often goes
> lower.

Before you start, complete Steps 1 and 2 of
[Run the UHF-SQD Closed-loop Workflow](run_uhf_sqd_closed_loop_workflow.md): install the workflow
and build `diag_uhf`. You also need a Prefect server or Prefect Cloud, as in its Step 3.

## 1. Get the input data

The FCIDUMP and the pools are on Zenodo, record
[10.5281/zenodo.24575580](https://doi.org/10.5281/zenodo.24575580) (the latest version of
[10.5281/zenodo.23064186](https://doi.org/10.5281/zenodo.23064186)), under CC-BY-4.0. They are
not in this repository. Download them to a directory of their own and check them:

```bash
mkdir -p ~/data/fe2s2 && cd ~/data/fe2s2
for f in fe2s2.fcidump fe2s2_ibmfez_uhf_pool_500k.npz fe2s2_ibmfez_uhf_pool_100k.npz \
         fe2s2_bsuhf.summary.txt checksums.sha256 README.md; do
  curl -fL -o "$f" "https://zenodo.org/api/records/24575580/files/$f/content"
done
grep -E '  (fe2s2\.fcidump|fe2s2_ibmfez_uhf_pool_(500k|100k)\.npz|fe2s2_bsuhf\.summary\.txt)$' \
  checksums.sha256 | sha256sum -c -     # macOS: shasum -a 256 -c -
```

The four lines must say `OK`. The deposit's `checksums.sha256` also lists files that this
tutorial does not download, so check only these four:

| File | Bytes | SHA-256 |
|---|---|---|
| `fe2s2.fcidump` | 965460 | `95d8786af06eeea2107e19ffd98c66a6ca97fc8c9864175a4f6d64512b6f2df9` |
| `fe2s2_ibmfez_uhf_pool_500k.npz` | 641168 | `e1c0318166f912992b4ef0413197631a77cf10457d588e9ec1cf99b88d733736` |
| `fe2s2_ibmfez_uhf_pool_100k.npz` | 127240 | `ec98117088004be1594cf8d9332f543d6316af59e0387c688deabfd1db058e04` |

> **Use the Zenodo FCIDUMP.** The source also has a
> `fe2s2_40q.fcidump` (SHA-256 `bd6ef317...`). It is the same 20-orbital,
> 30-electron Hamiltonian in another orbital order: its stability-only UHF energy is the same,
> -116.205816 Ha, but the fragment map below then gives a different BS-UHF state (-116.367533
> Ha, <S^2> = 4.387). The fragment map and the pools belong to the Zenodo file.

The FCIDUMP is restricted (`MS2=0`, 15 + 15 electrons in 20 orbitals). The 500k pool holds the
130,964 shots of a 500,000-shot submission that passed reset mitigation; the 100k pool, 25,945.

## 2. Create the solver blocks

The recovery runs in the flow process, and each Davidson solve is a local `diag_uhf` process.
Save this as `uhf_sqd_fe2s2.toml`:

```toml
[solver]
hpc_target = "local"
root_dir = "/path/to/work/uhf-sqd-fe2s2"
sbd_executable = "/path/to/qcsc-prefect/packages/qcsc-prefect-sbd/native/diag_uhf"
ompthreads = 12                 # OpenMP threads of each solve
# The source's recovery settings (run_recover.py): Davidson block 20, 5 restarts, the default
# tolerance, and half of each spin's determinants carried to the next step.
block = 20
iteration = 5
tolerance = 1e-2
carryover_ratio = 0.5
carryover_type = 1
# Names of their own, so that the blocks of the NH2 tutorial stay as they are.
solver_block_name = "sbd-uhf-solver-fe2s2"
command_block_name = "cmd-sbd-uhf-solver-fe2s2"
execution_profile_block_name = "exec-sbd-uhf-fe2s2"
hpc_profile_block_name = "hpc-local-sbd-uhf-fe2s2"
```

```bash
uhf-sqd-create-blocks uhf_sqd_fe2s2.toml
```

These Davidson settings are not the `uhf-sqd-create-blocks` defaults (block 4, 1 restart,
carryover ratio 0.1, carryover type 0); they are the ones the paper's runs used.

## 3. One recovery pass

```python
from uhf_sqd.flow_params import FlowParameters
from uhf_sqd.main import uhf_sqd_de

DATA = "/path/to/data/fe2s2"
# One Fe per magnetic sublattice, full polarization (the paper's fragment map).
AF_GROUPS = {
    "l1": [0, 1], "fe1": [2, 3, 4, 5, 6], "s": [7, 8, 9, 10, 11, 12],
    "fe2": [13, 14, 15, 16, 17], "l2": [18, 19],
    "up": ["fe1"], "down": ["fe2"], "pol": 1.0,
}


def fe2s2(sqd_dim, n_recovery_steps, n_batches, checkpoint_dir=None):
    return FlowParameters(
        fcidump=f"{DATA}/fe2s2.fcidump",
        sqd_dim=sqd_dim,
        n_recovery_steps=n_recovery_steps,
        n_batches=n_batches,
        random_seed=24,
        sampler={"saved_samples": [f"{DATA}/fe2s2_ibmfez_uhf_pool_500k.npz"]},
        reference={"af_groups": AF_GROUPS},
        # The source's run_recover.py: one walker, one trial, one LUCJ layer.
        de_params={"num_walkers": 1, "iterations": 1, "randomization_factor": 0.2, "fxc": 0.5},
        circ_params={"n_lucj_layers": 1},
        checkpoint_dir=checkpoint_dir,
        solver_block_ref="sbd_solver_job/sbd-uhf-solver-fe2s2",
    )


energy = uhf_sqd_de(parameters=fe2s2(sqd_dim=3_000_000, n_recovery_steps=1, n_batches=1))
print(energy)
```

`sqd_dim = 3_000_000` gives floor(sqrt(3,000,000)) = 1732 determinants per spin, a subspace of
2,999,824. With a saved pool the walker does not sample, so `quantum_source` is not used, and
the LUCJ and DE settings only shape bookkeeping that a saved pool does not depend on.

What to check in the flow log:

- `Reference: E_UHF=-116.5126916985 <S^2>=4.8932 norb=20 nelec=(15, 15)`: the BS-UHF reference
  of the paper. Before it, a Python warning says that the broken-symmetry solution is 306.9 mHa
  below the stability-only one (-116.205816 Ha).
- `[saved] pool ... has no reference record; only num_bits=40 was checked.` This warning is
  expected for the public pools: see "Pool formats" below.
- `[saved] loaded 130964-shot pool (40 bits)`, then
  `Recovery step 1/1: best energy = -116.554245 over 1 batch(es) (net subspace dim = 2999824)`.

The returned energy, -116.5542447 Ha, is in the author's range of -116.554 to -116.557 Ha.
On the machine above the solve took 29 s, the whole flow 41 s, and the solver's peak memory was
1.1 GB.

## 4. Three recovery steps with three K-batches

```python
energy = uhf_sqd_de(parameters=fe2s2(
    sqd_dim=20_000_000, n_recovery_steps=3, n_batches=3,
    checkpoint_dir="/path/to/work/uhf-sqd-fe2s2/ckpt",
))
```

Each step draws three subspaces of about 2 x 10^7 determinants (4472 per spin) from the same
recovered distribution, solves each, keeps the lowest energy, and feeds the batches' mean
occupancies to the next step. The paper reports -116.599974 Ha for this setting.

Measured on the machine above:

| Step | Batch energies (Ha) | Best so far (Ha) |
|---|---|---|
| 1 | -116.588590, -116.591377, -116.592666 | -116.592666 |
| 2 | -116.597824, -116.596506, -116.597383 | -116.597824 |
| 3 | -116.599719, -116.599974, -116.599395 | **-116.599974** |

The flow returned -116.5999736695 Ha. Every subspace had 19,998,784 determinants. A solve took 8
to 43 minutes (the later ones ran slower on this machine), the flow 2.6 hours by its own clock
(3.8 hours of wall-clock time), and the solver's peak memory was 7.2 GB.

**Checkpoint and resume.** With `checkpoint_dir`, the walker writes
`ckpt_t00_w0.npz` after every step. If the run stops (a killed job, a wall-time limit), run the
same call again: the log shows `[ckpt] RESUME from ...: completed N step(s)`, and the walker
continues with step N+1. The resumed run makes the same draws as an uninterrupted one, so it
reaches the same energies.

- A larger `n_recovery_steps` continues a finished run. A smaller one than the steps the
  checkpoint has completed is refused, because the checkpoint's result is not that of fewer
  steps.
- A checkpoint of other samples, another reference or initial carryover, another `sqd_dim`,
  `n_batches` or seed, or other Davidson or carryover settings or extra arguments of the solver
  block (`block`, `iteration`, `tolerance`, `carryover_ratio`, `carryover_type`, `user_args`)
  is refused. Where the solves run may change: CPU or GPU, the communicator grid, the
  executable, the block names.
- Use another `checkpoint_dir` for another setting.

## Sampling a pool of your own on a QPU

The public pool is not required: the same flow can sample [2Fe-2S] on an IBM Quantum QPU and save
a pool of your own. The result will not be the paper's (another device, day and noise), but the
procedure is the source's.

> **Not run for [2Fe-2S].** The device path was run for NH2 (Step 9 of
> [the NH2 tutorial](run_uhf_sqd_closed_loop_workflow.md), on `ibm_marrakesh`), not for this
> 40-qubit circuit.

1. Set up QRMI and the two Blocks as in Step 9 of the NH2 tutorial: QRMI in the flow's Python
   environment on a Linux host, `qcsc-qrmi login`, a QRMI Runtime block with
   `scheduler = "iqp"`, and a source Block of kind `qrmi`, here called `uhf-sqd-qpu`.
2. Run the flow without `saved_samples`, with the source Block and the shots per walker:

   ```python
   params = fe2s2(sqd_dim=3_000_000, n_recovery_steps=1, n_batches=1)
   params = params.model_copy(update={
       "quantum_source": "uhf-sqd-qpu",
       "sampler": params.sampler.model_copy(update={"saved_samples": [], "shots": 100_000}),
   })
   energy = uhf_sqd_de(parameters=params)
   ```

   The walker builds the LUCJ circuit from the BS-UHF reference (40 qubits, with the reset test
   register), compiles it on the workflow host for the backend, submits one job, applies reset
   mitigation, and saves the shots that pass as `raw_samples_t00_w0_<id>.npz` before any solve.
   That pool carries a reference record (`ref_meta`), so a later run checks it against its
   FCIDUMP and reference.
3. Re-diagonalize that pool as often as needed without the device: put its path in
   `saved_samples`, as in Steps 3 and 4 above.

Expect only part of the shots to pass reset mitigation (the paper's 500,000-shot submission
kept 130,964, about a quarter) and very few to land in the (15, 15) sector before recovery (under
1% of the public pool); that is what configuration recovery is for. Start with fewer shots to check the setup.

**Compared with the source's device runs.** With the source's defaults, its sampling is the
procedure above: dynamical decoupling, twirling and the error-aware layout are off, and all
shots go in one job. These options are not ported yet; the authors' production configuration turned some of them on. The SABRE
layout is searched for each circuit here and once per flow run in the source, which gives the
same layout for the same circuit. Splitting a large number of shots over several jobs
(`n_shot_batches`) is not ported either, so one job carries all the shots of a walker.

## Pool formats

The flow saves the pool of a device run (Step 9 of the NH2 tutorial) as
`raw_samples_t<trial>_w<walker>_<id>.npz`. The public pools have the same arrays but no
reference record:

| | Pool saved by the flow | Public Zenodo pool |
|---|---|---|
| `packed_bits` | uint8, one row per shot, qiskit's big-endian packing | the same |
| `num_bits`, `num_shots` | int64 `[1]` | the same |
| `ref_meta` (norb, nelec, FCIDUMP sha256, reference key, bit layout) | present | absent |
| Bit order | columns `[:norb]` beta, `[norb:]` alpha; bit j of a spin is orbital norb-1-j | the same, as the deposit's README states |

The flow reads both:

- A pool with `ref_meta` is checked against the current run: another FCIDUMP, sector or
  broken-symmetry guess stops the run (set `sampler.allow_pool_mismatch` to use it anyway), and
  another bit layout always does.
- A pool without `ref_meta` is accepted with a warning after its bit count (`2 x norb`) is
  checked. Nothing in it says which reference it was sampled from, so take the FCIDUMP and the
  fragment map that belong to it: here, the Zenodo `fe2s2.fcidump` and the map above. A wrong
  FCIDUMP of the same size is not detected.

The bit order of the public pool was also checked: its per-orbital occupations correlate with
the BS-UHF reference's (0.79 for alpha, 0.45 for beta) when read in this order, and not when
each spin is read the other way round (-0.26, 0.06).

## Running the solves on a compute node

For larger `sqd_dim`, or when the workstation has less memory, run the solves as Slurm jobs:
replace the `[solver]` table with a Slurm one (Step 6 of the NH2 tutorial), with
`hpc_target = "slurm"`, a CPU `diag_uhf` built for the compute nodes, `mpiprocs = 1` and
`ompthreads` set to the cores of a node. The flow then runs on the login node, as in Step 6.
This variant has not been run for this tutorial.

## Troubleshooting

### `the current Hamiltonian needs 2*norb = ...`

The pool was sampled for another active space: point `saved_samples` at the pool of this
FCIDUMP.

### `E_UHF` is not -116.512692

Check the FCIDUMP's SHA-256 and the fragment map. With the source repository's
`fe2s2_40q.fcidump` the reference is -116.367533 Ha.

### `Checkpoint ... belongs to another run`

The checkpoint directory holds a checkpoint of other settings. Use another `checkpoint_dir`, or
remove `ckpt_t00_w0.npz` to start from step 0.
