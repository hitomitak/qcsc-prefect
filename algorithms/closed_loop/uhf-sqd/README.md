# UHF-SQD: sample-based quantum diagonalization on a broken-symmetry UHF reference

`uhf_sqd` is a closed-loop Prefect workflow. It builds an unrestricted, broken-symmetry when that
is lower, Hartree-Fock (BS-UHF) reference from an FCIDUMP. It then optimizes the parameters of a
spin-unbalanced LUCJ ansatz by differential evolution (DE). Each DE walker:

1. samples bitstrings from a quantum source;
2. recovers configurations per spin;
3. subsamples the alpha and beta determinants separately;
4. diagonalizes them with the unrestricted SBD solver.

Use it for open-shell and spin-polarized systems, where the alpha and beta orbitals differ. For
restricted (RHF) references, use [`sqd_de`](../sqd_de/README.md).

The workflow is a port of the UHF-SQD work in
[kunalroy332/qcsc-prefect](https://github.com/kunalroy332/qcsc-prefect), branch
`bk/feature/bs-uhf-sqd-roquo` at `3968e585f7ca8137c127e5ee9f4fb383322d3d0d` (flow
`riken_sqd_de`, by kunalroy332, Boseong Kim and others). This first integration ports the
source's default computation path. The source's optional features are listed, with how to add
them later, in [UHF_SQD_DEFERRED_FEATURES.md](UHF_SQD_DEFERRED_FEATURES.md).

| Part | Where |
|---|---|
| BS-UHF reference, UHF integrals, UCCSD t2, per-spin occupancies | `qcsc_workflow_utility.uhf` |
| Unrestricted SBD solver (`-D_UHF` driver, `integrals="unrestricted"`) | `qcsc-prefect-sbd` |
| Quantum source (`random`, or `qrmi` for an IBM Quantum QPU) | `QuantumSourceBlock` in `qcsc-prefect-qiskit` |
| LUCJ, DE, recovery loop, K-batch subsampling, telemetry, sample pool | `uhf_sqd` (this directory) |

## Scope of this release

| | Status in this release |
|---|---|
| SBD solver | CPU `diag_uhf`: verified against the source. On ROQUO, `diag-gpu_uhf` with one GPU per solve ([uhf_sqd_blocks.roquo-gpu.example.toml](uhf_sqd_blocks.roquo-gpu.example.toml)): run end to end on 2026-11-25. `diag-gpu_uhf-mpi` with two GPUs of one node per solve ([uhf_sqd_blocks.roquo-multigpu.example.toml](uhf_sqd_blocks.roquo-multigpu.example.toml), built with `nvhpc-openmpi/26.5`): run end to end on 2026-11-30. More GPUs per solve are configured the same way but not run; other GPU sites and several nodes per solve are not supported |
| Quantum source | `random`: verified against the source. `qrmi` on an IBM Quantum QPU with `scheduler = "iqp"`: tested offline with a fake QRMI, and a one-walker NH2 smoke test completed on ibm_marrakesh on 2026-11-30 (Step 9 of the tutorial). QRMI through Slurm and SPANK, and `qfw`, are not run for `uhf-sqd` |
| HPC target | `local`: verified against the source. `slurm`: run end to end on ROQUO with one GPU per solve (2026-11-25). The CPU Slurm procedure is documented but **not yet run end to end** |
| MPI ranks | The CPU driver is compared with FCI in CI on 1 and 2 ranks, including split determinants. The workflow has run with one rank per solve, and with two ranks on two ROQUO GPUs, whose energy matches the one-rank run within 2.1e-14 Eh. More ranks have not been compared |

Each step of the [tutorial](../../../docs/tutorials/run_uhf_sqd_closed_loop_workflow.md) says
how far it has been run.

## Setup

A step-by-step walkthrough on the NH2 doublet in `data/`, from a local run with a random source to
Slurm, ROQUO GPUs and an IBM Quantum QPU, is in
[Run the UHF-SQD Closed-loop Workflow](../../../docs/tutorials/run_uhf_sqd_closed_loop_workflow.md).
[Reproduce the [2Fe-2S] UHF-SQD Recovery from a Public Sample Pool](../../../docs/tutorials/run_uhf_sqd_fe2s2_recovery.md)
re-diagonalizes the paper's public `ibm_fez` pool on CPUs, with checkpoints: the first of the
source's two examples, tracked in [#91](https://github.com/qiskit-community/qcsc-prefect/issues/91).
[Reproduce the [4Fe-4S] UHF-SQD Recovery from a Public Sample Pool](../../../docs/tutorials/run_uhf_sqd_fe4s4_recovery.md)
runs the same example on the paper's `ibm_kingston` pool, on the four GPUs of a ROQUO node or
on CPUs. The other, the [4Fe-4S] HCI example, is a set of scripts rather than a workflow; it is
not ported, and the [4Fe-4S] tutorial links to it
([UHF_SQD_DEFERRED_FEATURES.md](UHF_SQD_DEFERRED_FEATURES.md), section 17).

1. **Install** this directory and its local dependencies, for example
   `uv pip install -e algorithms/closed_loop/uhf-sqd`.
2. **Build the unrestricted SBD driver** with `UHF=1`:

   ```bash
   UHF=1 bash packages/qcsc-prefect-sbd/native/build_sbd_slurm.sh
   ```

   This gives `native/diag_uhf`. Use the site script for Miyabi or Fugaku; see
   [native/README.md](../../../packages/qcsc-prefect-sbd/native/README.md). A driver built before
   the integral-layout check writes no build info: its first solve fails, because it cannot be
   confirmed as a `-D_UHF` build.
3. **Create the blocks** from a TOML or JSON file:
   [uhf_sqd_blocks.example.toml](uhf_sqd_blocks.example.toml), then
   `uhf-sqd-create-blocks uhf_sqd_blocks.toml`.
   - `[solver]` takes the keyword arguments of `qcsc_prefect_sbd.create_sbd_blocks`. `integrals`
     is always `"unrestricted"`, so the blocks get their own default names: `sbd-uhf-solver`,
     `hpc-<target>-sbd-uhf` and so on. They never overwrite the restricted SBD blocks.
   - `[quantum_sources.<name>]` tables are saved as `QuantumSourceBlock` documents. An existing
     Block of the same name, which another workflow such as `sqd_de` may use, is replaced only
     with `overwrite = true` in its table; otherwise creation stops. The example creates
     `uhf-sqd-random`. A random source needs no backend. A `qrmi` source uses this package's
     compile hook `uhf_sqd.transpilation:transpile`, so `uhf_sqd` must be installed where the
     QRMI compiler runs: the workflow process for `scheduler = "iqp"`. See Step 9 of the
     tutorial.

## Running

```python
from uhf_sqd.flow_params import FlowParameters
from uhf_sqd.main import uhf_sqd_de

energy = uhf_sqd_de(parameters=FlowParameters(
    fcidump="data/fcidump_NH2_STO3G.txt",
    quantum_source="uhf-sqd-random",
    sqd_dim=400,
))
```

Or deploy it with `uhf-sqd-deploy`. The flow returns the best total energy, ECORE included. The
telemetry table artifact `uhf-sqd-telemetry` has one row per walker and trial: energy, subspace
dimension and the per-recovery-step trace. The SQD arrays of every pass are stored as `.npz`:

- in the S3 block `s3-sqd` if it exists;
- otherwise under `$SBD_LOCAL_STORAGE_DIR` (default `$PREFECT_HOME/storage`), in
  `sqd_data/<flow name>/<flow run name>/`.

### Input

`fcidump` is a **restricted, spatial-orbital** FCIDUMP with all orbitals active:

- `MS2` sets `n_alpha - n_beta`;
- ECORE is a constant term, added once to the energies.

The UHF reference is built from it. FCIDUMPs in a UHF layout are refused before any integral is
read: `IUHF` other than 0, or `QCSC_INTEGRALS=SBD_UHF_INTERLEAVED`.

### Parameters

The defaults are the source's.

| Parameter | Default | Meaning |
|---|---|---|
| `sqd_dim` | 1 000 000 | subspace dimension (about `sqrt(sqd_dim)` determinants per spin) |
| `n_recovery_steps` | 1 | self-consistent configuration-recovery passes per walker |
| `n_batches` | 1 | independent subspaces per pass (K-batch SQD, arXiv:2405.05068). The lowest energy is kept; the mean occupancies feed the next pass |
| `quantum_source` | `uhf-sqd-random` | name of a `QuantumSourceBlock`; a Block shared with another workflow can be named here |
| `random_seed` | 24 | base of each walker's seed, for random bits and for recovery and subsampling |
| `sampler.shots` | 10 000 | shots per walker |
| `sampler.saved_samples`, `sampler.allow_pool_mismatch` | none, False | pools to diagonalize instead of sampling, and whether a pool of another reference is accepted; see [Diagonalizing a saved pool](#diagonalizing-a-saved-pool) |
| `circ_params` | `n_lucj_layers=2`, `ab_stride=4`, `ucj_optimize=True`, reset mitigation, SABRE settings | LUCJ and compilation |
| `de_params` | 4 walkers, 1 iteration, `randomization_factor=0.2`, `fxc=0.6`, `cr_prob=0.9` | differential evolution |
| `reference.af_groups` | None | atom-localized antiferromagnetic guess: fragments of 0-based orbitals with `up`, `down`, optional `free` and `pol` |
| `reference.cache_dir` | `~/.cache/qcsc_uhf` | content-keyed BS-UHF cache; None disables it |
| `reference.cache_read`, `ccsd_max_cycle`, `ccsd_restarts` | True, 50, 10 | cache reuse and UCCSD runs |
| `checkpoint_dir` | None | recovery checkpoints, one file per trial and walker; see [Checkpoints](#checkpoints) |
| `solver_block_ref` | `sbd_solver_job/sbd-uhf-solver` | must have `integrals="unrestricted"`; checked at the flow start |

Unknown keys are rejected.

The SBD target `spin_sq` is not used. The reference <S^2> is logged at the start, and it is a
field of the reference (`reference_spin_square`).

### Davidson settings

`create_blocks` uses the source's defaults: block 4, iteration 1, tolerance 1e-2,
`carryover_ratio` 0.1, `carryover_type` 0. **They are loose.** The Davidson solve stops before
convergence: in the source baseline, stretched H6 in its full space ends 9.61 mEh above FCI. The
defaults are kept as in the source. Pass tighter settings in `[solver]`
when converged subspace energies are needed, for example `block = 30`, `iteration = 60`,
`tolerance = 1e-10`.

### Sample pool (device sources)

On hardware, this path has been run in the one-walker smoke test of the scope above. With the
`random` source, no pool is written and no reset mitigation is applied.

With a source that runs circuits (`requires_circuit`), each walker saves its sample pool before
any diagonalization. The pool is the shots kept after reset mitigation, one row per shot, so
multiplicities are kept. It is saved as `raw_samples_t<trial>_w<walker>_<uuid>.npz`, and the
telemetry field `raw_samples_path` records where. A failed save is logged and does not stop the
run.

With reset mitigation, the telemetry records:

- `reset_test_passed_shots`: the shots whose `test` register is all zeros;
- `reset_mitigation_fallback`: whether none passed. All shots are then used, as in the source.

`shot_retention_rate` is the source's: the fraction of shots used, so it is 1.0 in both those
cases.

The format is the source's:

| Key | Content |
|---|---|
| `packed_bits` | `BitArray.array`, uint8 `(num_shots, ceil(2 norb / 8))` |
| `num_bits`, `num_shots` | int64 `[1]` |
| `ref_meta` | 1-element Unicode JSON: `<U2048` as in the source, or wider when the JSON is longer |

`ref_meta` has the source's keys `norb`, `nelec`, `fcidump_sha256`, `reference_tag` and
`method`, plus two more:

- `fcidump_sha256` is the sha256 of the FCIDUMP the reference was built from.
- `reference_cache_key` is `v2|<FCIDUMP sha256>|<guess token>|nelec=(n_alpha, n_beta)`. It
  identifies the BS-UHF reference by the FCIDUMP contents, the broken-symmetry guess and the
  electron numbers, and not by the code version. The bitstrings live in that reference's MO
  basis.
- `bit_layout` records the bit order, `qiskit-bitarray-big-endian;meas[i]=q[i];jw:alpha=q[0:norb],beta=q[norb:2norb]`:
  in `bit_array_to_arrays` form, columns `[:norb]` are beta and `[norb:]` alpha.

The source's loader ignores the extra keys and accepts these files.

### Diagonalizing a saved pool

Saved-pool recovery and its checkpoints (next section) are kunalroy332's work in the source,
with contributions by Boseong Kim, ported here; their differences from the source are listed in
"Differences from the source".

`sampler.saved_samples` lists pools to diagonalize instead of sampling: `file://` URIs or local
paths, or keys of the `s3-sqd` block, one per walker (walkers past the end of the list use the
first). The walker then does not load `quantum_source`, and applies no reset mitigation: the pool
holds the shots that passed it. Before any solve, the pool is checked:

- `num_bits` must be `2 x norb`.
- A pool with `ref_meta` must match the current run's norb, nelec, FCIDUMP sha256, method and
  `reference_cache_key` (which names the broken-symmetry guess); `sampler.allow_pool_mismatch`
  turns a mismatch into a warning. Another `bit_layout` always stops the run.
- A pool without `ref_meta`, such as the public pools of the paper, is accepted with a warning:
  only its bit count can be checked, so the FCIDUMP and the reference must be the ones it was
  sampled with.

The walker records the pool it read as `saved_samples_path` in the telemetry.

### Checkpoints

With `checkpoint_dir`, each walker writes `ckpt_t<trial>_w<walker>.npz` after every recovery
step, and a later run that finds it continues with the next step. The file holds the whole loop
state, the walker's random-generator state included, so a resumed run makes the same draws and
reaches the same energies as an uninterrupted one.

- **What it belongs to.** The file records, and a run with other values refuses:
  - the samples, and how they were obtained: a saved pool, or the quantum source, `shots`,
    `circ_params` and the walker's LUCJ parameters;
  - the reference, and the walker's initial occupancies and carryover (in a DE run, the
    carryover a trial receives from the one before);
  - `sqd_dim`, `n_batches`, the walker seed;
  - the solver block's Davidson and carryover settings (`block`, `iteration`, `tolerance`,
    `carryover_ratio`, `carryover_type`) and its extra driver arguments (`user_args`).

  Where the solves run (CPU or GPU, grid, executable, block names) may change.
- **Values from UCCSD.** The initial occupancies and the LUCJ parameters come from UCCSD on
  the reference, which a multithreaded BLAS does not reproduce bit for bit from one run to the
  next (by about 1e-11 on a ROQUO login node). They are compared to 1e-6
  (`uhf_sqd.checkpoint.APPROX_ATOL`), and the log names any difference within it. Checkpoints
  written before this change hold digests of these values, which are compared exactly.
- **Steps.** A larger `n_recovery_steps` continues a finished run; a smaller one than the steps
  already completed is refused.
- **Samples.** The file names the pool its samples are in: the pool a device run saved, or the
  saved pool it read. A resumed walker reads them from there and does not sample again; a device
  walker whose checkpoint names no pool (its save failed) stops before it samples. A random
  source samples again, deterministically. The telemetry records `resumed_from_checkpoint`.
- An unreadable file is ignored with a warning, and the walker starts from step 0. Each write
  goes through a temporary file of its own and an atomic rename.

## Differences from the source

The computation of the ported path is the source's. The only changes are these:

- **Behaviour change: the first valid energy of a walker is accepted whatever its sign.**
  - The source compared each walker's first energy with an initial 0.0, a placeholder from the
    first SBD workflow that assumed negative total energies. So for model Hamiltonians, or an
    FCIDUMP whose constant term makes the total positive, the flow result was 0.0.
  - The first generation is the starting population, with no prior energy to beat. Later trials
    keep the source's rule: only a lower energy replaces a walker's.
  - **Known issue kept from the source** (also in `sqd_de`): a walker that failed with a NaN
    energy in trial 0 keeps an all-NaN parameter row until it succeeds. DE mutation can draw
    that row, which gives NaN mutants. This is to be revisited together with `sqd_de`, by
    re-initialising failed walkers or excluding NaN rows.

- **UHF only.** The RHF mode of the source flow is not ported; use `sqd_de`.
- **Sampling goes through `QuantumSourceBlock`.** A random source draws the same bits as the
  source's `generate_bit_array_uniform` (same seed formula). Reset mitigation on device results
  is the source's, including its fallback to the unmitigated shots when every shot is rejected.
- **Device compilation: a layout search for each circuit**, accepted by the source's author. The
  QRMI hook uses the source's SABRE settings (seed, passes, optimization level).
  - The source ran the search as a Prefect task cached on the flow run only, so the layout of
    the first circuit was normally reused for every walker and trial.
  - For the same circuit, both give the same compiled circuit.
  - The trade-offs:
    - Walkers' LUCJ circuits differ only in angles, and SABRE is seeded, so most searches find
      the same layout and only cost compile time (`sabre_layout_trials`).
    - Where layouts differ, walkers use different physical qubits, and qubit quality can bias the
      DE selection.
  - The source's author used ffsim's error-aware LUCJ mapper in practice (deferred). Measure these
    effects on hardware before relying on device results. Only the random path is verified
    against the source.
- **Options are explicit flow parameters.** The source read some of them from environment
  variables. No environment variable is read except `SBD_LOCAL_STORAGE_DIR` for array storage.
- **The task runner is an explicit `ThreadPoolTaskRunner()`.** The source defaulted to Ray, and
  its baseline below ran on the same thread pool.
- **The pool `ref_meta` has the additive keys** described above, and its width follows its
  length.
- **Reset-mitigation telemetry** adds `reset_test_passed_shots` and `reset_mitigation_fallback`.
- **Saved pools** (kunalroy332/qcsc-prefect main at 149c564: b9023b1, e7e1a53; the check of
  3968e58) are selected by `sampler.saved_samples`, not by `quantum_source="saved"` with
  `options["saved_samples"]` and the `SBD_ALLOW_POOL_MISMATCH` environment variable. The check
  also compares `reference_cache_key` and `bit_layout`, which the source's record did not have.
- **Checkpoints** (main at 149c564: 4a60460, dbf25c9, 34d89f2, 73aa034) are enabled by
  `checkpoint_dir`, not `FE4S4_CKPT_DIR`, and differ in what a resume continues with:
  - The source saved the occupancies, the best energy and the best step's carryover, restarted
    the walker's random generator from its seed, and fed the best carryover to the next step.
    A resumed source run therefore drew other subspaces than an uninterrupted one, and could
    reach other energies. Here the file also keeps the generator state, the last step's
    carryover, the best pass and the trace, and a resumed run gives the uninterrupted run's
    energies; an uninterrupted run is unchanged.
  - The source's flow had no identity check (only its ROQUO launcher had one); here a
    checkpoint of other samples, subspace or solver settings, or of more steps than asked, is
    refused.
  - The source sampled again on a resumed device run; here the walker reads the pool it saved.

## Documents of the source

The source's two documents are not carried over as files. Their content for the features of
this release is in the [tutorial](../../../docs/tutorials/run_uhf_sqd_closed_loop_workflow.md)
and this README; the features they describe that are not ported are listed in
[UHF_SQD_DEFERRED_FEATURES.md](UHF_SQD_DEFERRED_FEATURES.md). The originals, at the ported
revision:

- [`docs/archive/run_uhf_bsuhf_any_molecule.md`](https://github.com/kunalroy332/qcsc-prefect/blob/3968e585f7ca8137c127e5ee9f4fb383322d3d0d/docs/archive/run_uhf_bsuhf_any_molecule.md),
  running RHF, UHF and BS-UHF SQD for any molecule on Fugaku and ROQUO. Choosing the reference,
  building the drivers, and a single-flow run are in the tutorial (Steps 2 to 9), and multi-step
  recovery from a saved pool with checkpoint and resume in the [2Fe-2S] tutorial. Its ROQUO
  launcher, with job sizing and monitoring (section 7 of the deferred-features note), is
  deferred.
- [`docs/UHF_CHANGES_REPORT.md`](https://github.com/kunalroy332/qcsc-prefect/blob/3968e585f7ca8137c127e5ee9f4fb383322d3d0d/docs/UHF_CHANGES_REPORT.md),
  how UHF support was added to each part (integrals, ansatz, sampling, solver interface, native
  driver, wiring, tests) and the source's validation runs. Where this port differs from it is in
  "Differences from the source" above; the report stays the record of the source's changes.

## Verification against the source

The port was checked against a baseline of the unmodified source flow (PR0):

- **Systems.** NH2 doublet (STO-3G, 7 orbitals, 5 + 4 electrons) and stretched H6
  (broken-symmetry, <S^2> 2.74), with a random source.
- **Settings.**
  - D0: the source defaults.
  - D1: `sqd_dim=400`, `n_recovery_steps=2`, `n_batches=2`, two DE iterations.
  - T0: tight Davidson settings.
- **Environment.** The baseline's third-party versions, one BLAS/OpenMP thread, one MPI rank.

In all 12 runs (2 systems × 3 settings × 2 repetitions), these outputs are **identical bit for
bit**:

- flow energies;
- telemetry rows;
- every solver input and output: determinant files, carryover, occupancies, and the FCIDUMP
  integral records;
- stored SQD arrays;
- the reference integrals, t2 blocks and occupancies.

T0 matches FCI within 1e-13 Eh.
