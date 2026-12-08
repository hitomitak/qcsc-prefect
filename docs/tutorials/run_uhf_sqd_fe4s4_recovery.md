# Reproduce the [4Fe-4S] UHF-SQD Recovery from a Public Sample Pool

This tutorial re-diagonalizes the [Fe4S4(SCH3)4]2- sample pool that was measured on
`ibm_kingston` for the BS-UHF SQD paper (arXiv:2611.04496). The flow reads the saved pool,
builds the broken-symmetry UHF (BS-UHF) reference of the 72-qubit active space, and solves the
recovered subspace with SBD on the four GPUs of one ROQUO node. It follows
[the [2Fe-2S] tutorial](run_uhf_sqd_fe2s2_recovery.md), which explains saved pools and
checkpoints; read that first.

> **Credits.** The saved-pool recovery, this example, its settings and the BS-UHF reference values
> are the work of kunalroy332 in [kunalroy332/qcsc-prefect](https://github.com/kunalroy332/qcsc-prefect),
> with contributions by Boseong Kim. The FCIDUMP is Zhendong Li's [4Fe-4S] active space, and the
> FCIDUMP and the pool are the paper's Zenodo deposit. This repository ports the procedure into
> `uhf-sqd`. It is the second example tracked in
> [#91](https://github.com/qiskit-community/qcsc-prefect/issues/91).

> **Status**
>
> | Run | Energy (Ha) |
> |---|---|
> | BS-UHF reference, the starting point of the recovery (not a final energy) | -327.0809170, <S^2> = 8.8770 (source author: -327.080917, 8.877) |
> | One pass, sqd_dim = 10^8 (section 3) | -327.0896644 (seed 24); -327.0866875 and -327.0880604 (seeds 25, 26) |
> | sqd_dim = 10^8, 1 batch, 12 steps (section 4) | -327.1028320 at step 6, -327.1153661 at step 12 |
> | sqd_dim = 3 x 10^8, 4 batches, 10 steps (section 4) | -327.1247728 at step 8, -327.1340203 at step 10 |
>
> The source code, run unmodified with the same inputs and settings, gives the same one-pass
> energies and solves the same subspaces. The one-pass values come from CPUs (Apple M5 Max,
> 12 OpenMP threads, 1 MPI rank); the 4-GPU ROQUO runs give the CPU values to the last digit at
> sqd_dim = 10^6.

## 1. Get the input data

The FCIDUMP and the pool are on Zenodo, record
[10.5281/zenodo.24575580](https://doi.org/10.5281/zenodo.24575580) (the latest version of
10.5281/zenodo.23064186), under CC-BY-4.0. The [4Fe-4S] pool of earlier versions was replaced;
use this one. On the ROQUO login node:

```bash
mkdir -p ~/data/fe4s4 && cd ~/data/fe4s4
for f in fe4s4_zhendongli.fcidump fe4s4_kingston_uhf_pool.npz \
         fe4s4_kingston_uhf_pool.provenance.json fe4s4_bsuhf.summary.txt checksums.sha256; do
  curl -fL -o "$f" "https://zenodo.org/api/records/24575580/files/$f/content"
done
grep -E '  (fe4s4_zhendongli\.fcidump|fe4s4_kingston_uhf_pool\.npz|fe4s4_kingston_uhf_pool\.provenance\.json|fe4s4_bsuhf\.summary\.txt)$' \
  checksums.sha256 | sha256sum -c -
```

All four lines must say `OK`:

| File | Bytes | SHA-256 |
|---|---|---|
| `fe4s4_zhendongli.fcidump` | 9648600 | `0b840102a4894fee4648944f2bf3bb5d85828deb4b7e71b964136bbc4c9e01ce` |
| `fe4s4_kingston_uhf_pool.npz` | 17921723 | `650d98872a6f28374984ecd6a6c823ff75c9be67fe62a38623e079f52228616e` |
| `fe4s4_kingston_uhf_pool.provenance.json` | 1155 | `76f878812ed8a873ec6f08430a58504915d8b808b6df8dad66eed4bed217bba9` |
| `fe4s4_bsuhf.summary.txt` | 420 | `c287d15c9817ec1cc20d23bba97d07434c6d56f9b4c074ff8b3e910dc67865c5` |

The FCIDUMP is restricted (`MS2=0`, 27 + 27 electrons in 36 orbitals). The pool holds the
1,996,334 shots of a 5,000,000-shot submission (five jobs) that passed reset mitigation, 72 bits
each, without a reference record. Its provenance file says how it was sampled: one LUCJ layer,
the error-aware layout, dynamical decoupling (XY4) and measurement twirling. Those options are
not needed to re-diagonalize the pool.

> **The pool only works with this FCIDUMP.** Its bits index determinants of this file's orbital
> basis. The file of the same name in this repository,
> `algorithms/closed_loop/sqd_de/data/fcidump_Fe4S4_MO.txt`, is an older one with other
> contents; do not use it here. The Zenodo file equals the source repository's
> `algorithms/sbd/data/fcidump_Fe4S4_MO.txt` at `149c564`.

## 2. Build the multi-GPU driver and create the blocks

Build `diag-gpu_uhf-mpi` as in Step 8 of
[the NH2 tutorial](run_uhf_sqd_closed_loop_workflow.md) (`MPI=1 UHF=1`, with
`gcc/14 nvhpc/26.5 nvhpc-openmpi/26.5`). Then copy
[uhf_sqd_blocks.roquo-fe4s4.example.toml](https://github.com/qiskit-community/qcsc-prefect/blob/main/algorithms/closed_loop/uhf-sqd/uhf_sqd_blocks.roquo-fe4s4.example.toml),
set `project`, `root_dir` and `sbd_executable`, and create the blocks:

```bash
cp algorithms/closed_loop/uhf-sqd/uhf_sqd_blocks.roquo-fe4s4.example.toml uhf_sqd_fe4s4.toml
uhf-sqd-create-blocks uhf_sqd_fe4s4.toml
```

Each solve is one Slurm job on the four GPUs of a node: four ranks, 36 OpenMP threads each, SBD's
grid 2 x 2, and the source's Davidson settings (block 20, 5 restarts, tolerance 1e-2, carryover
ratio 0.5, carryover type 1). Keep them: the `uhf-sqd-create-blocks` defaults (block 4, 1 restart)
do not converge at this size.

## 3. One recovery pass at sqd_dim = 10^8

Run the flow on the login node. ROQUO's login nodes need `export OPENBLAS_CORETYPE=Haswell` for
PySCF (see the troubleshooting of the NH2 tutorial); the block config removes it in the GPU job.

```python
from uhf_sqd.flow_params import FlowParameters
from uhf_sqd.main import uhf_sqd_de

DATA = "/path/to/data/fe4s4"
# The deposit's fragment map (fe4s4_bsuhf.summary.txt): {fe1, fe2} up, {fe3, fe4} down, full
# polarization; the source's "fe4s4" preset.
AF_GROUPS = {
    "l1": [0, 1], "fe1": [2, 3, 4, 5, 6], "fe2": [7, 8, 9, 10, 11],
    "s": [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
    "fe3": [24, 25, 26, 27, 28], "fe4": [29, 30, 31, 32, 33], "l2": [34, 35],
    "up": ["fe1", "fe2"], "down": ["fe3", "fe4"], "pol": 1.0,
}

energy = uhf_sqd_de(parameters=FlowParameters(
    fcidump=f"{DATA}/fe4s4_zhendongli.fcidump",
    sqd_dim=100_000_000,
    n_recovery_steps=1,
    n_batches=1,
    random_seed=24,
    sampler={"saved_samples": [f"{DATA}/fe4s4_kingston_uhf_pool.npz"]},
    reference={"af_groups": AF_GROUPS},
    de_params={"num_walkers": 1, "iterations": 1, "randomization_factor": 0.2, "fxc": 0.5},
    circ_params={"n_lucj_layers": 1},
    solver_block_ref="sbd_solver_job/sbd-uhf-solver-roquo-fe4s4",
))
print(energy)
```

`sqd_dim = 10^8` gives 10,000 determinants per spin. What to check:

- `Reference: E_UHF=-327.0809169679 <S^2>=8.8770 norb=36 nelec=(27, 27)`. Before it, a Python
  warning says the broken-symmetry solution is 533.5 mHa below the stability-only one.
- `[saved] pool ... has no reference record`, then `[saved] loaded 1996334-shot pool (72 bits)`.
- One Slurm job of four GPUs; its `output.out` shows `[gpu] rank r/4 uses CUDA device r` for
  r = 0 to 3.

The configuration recovery runs in the flow process on all 1,996,334 bitstrings. On the machine
of the check it took about two minutes and 4 GB of memory for the smaller runs below.

Without GPUs, see [One pass on CPUs](#one-pass-on-cpus).

**Smaller subspaces are not enough.** The pool is noisy: after recovery, 99.3% of the
probability is in configurations more than four excitations from Hartree-Fock. On CPUs, with
the same settings:

| sqd_dim | Determinants per spin | Energy (Ha) | Below BS-UHF |
|---|---|---|---|
| 10^6 | 1000 | -327.0811125 | 0.2 mHa |
| 10^7 | 3162 | -327.0817703 | 0.9 mHa |

At 10^7, tight Davidson settings (60 restarts, tolerance 1e-8) give -327.0817804 Ha, 0.01 mHa
lower: the subspace, not the solver, limits these energies.

## 4. Deeper runs

For several recovery steps, add `n_recovery_steps`, `n_batches` and `checkpoint_dir` as in the
[2Fe-2S] tutorial. If the run stops, the same call continues after the last completed step.

### The paper's sqd_dim = 10^8 run: 12 steps, one batch

The paper's value at sqd_dim = 10^8 comes from several recovery steps with one batch, not from one
pass. Change the call of section 3 to

```python
    sqd_dim=100_000_000,
    n_recovery_steps=12,
    n_batches=1,
    checkpoint_dir="/path/to/ckpt",
```

On CPUs (Apple M5 Max, 12 OpenMP threads, 1 MPI rank, seed 24) it took 82 minutes and 16 GB:

| Step | Energy (Ha) | Step | Energy (Ha) |
|---|---|---|---|
| 1 | -327.0896644 | 7 | -327.1053676 |
| 2 | -327.0916789 | 8 | -327.1093669 |
| 3 | -327.0947679 | 9 | -327.1107297 |
| 4 | -327.0979825 | 10 | -327.1122473 |
| 5 | -327.1003728 | 11 | -327.1135299 |
| 6 | -327.1028320 | 12 | -327.1153661 |

The source author's run of these settings reached -327.1039 Ha after 6 steps and about
-327.124 Ha after about 12; the trajectory depends on the seed.

### The source README's ROQUO command: sqd_dim = 3 x 10^8, 4 batches

The source README's ROQUO command uses sqd_dim = 3 x 10^8 with 4 batches:

```python
    sqd_dim=300_000_000,
    n_recovery_steps=10,
    n_batches=4,
    checkpoint_dir="/path/to/ckpt",
```

One ROQUO node (4 GPUs per solve) gave, step by step:

| Step | Energy (Ha) | Step | Energy (Ha) |
|---|---|---|---|
| 1 | -327.0931709 | 6 | -327.1178030 |
| 2 | -327.0991370 | 7 | -327.1217566 |
| 3 | -327.1034704 | 8 | -327.1247728 |
| 4 | -327.1091996 | 9 | -327.1276859 |
| 5 | -327.1141693 | 10 | -327.1340203 |

The 40 solves took 55 minutes, about 5 minutes per step; the energy was still going down at
step 10.

### The paper's deepest runs (reference only)

The paper's deepest runs are references for scaling, not tutorials, and were not run here. Their
configurations, as the source author gave them:

| | sqd_dim 8 x 10^9 | sqd_dim 3 x 10^10 |
|---|---|---|
| Machine | 64 Miyabi-G nodes, one GPU each | 36 ROQUO nodes, 144 GPUs |
| SBD grid (adet x bdet) | 8 x 8 | 8 x 18 |
| Batches | 1 | |
| Recovery steps | 98 | |
| Time per step | | about 5 to 7 hours |
| Davidson block | 20 | 20 |
| Final energy | -327.231551 Ha | |

The Miyabi-G command of the [source README](https://github.com/kunalroy332/qcsc-prefect/blob/149c564f44da7a3d00328bec25934d57698049b5/examples/sbd_uhf_recover_any_molecule/README.md) matches the 8 x 10^9 run, except that it sets
60 recovery steps. `uhf-sqd` does not support solves on several nodes yet.

## One pass on CPUs

The one pass of section 3 also runs without GPUs, on one machine with at least 32 GB of memory.
On an Apple M5 Max (64 GB, 12 OpenMP threads, 1 MPI rank):

| Part | Time | Memory |
|---|---|---|
| Configuration recovery and subsampling, in the flow process | about 2 minutes | 4 GB (measured at sqd_dim = 10^6) |
| The solve (`diag_uhf`) | 77 to 99 s | 14 GB |
| The whole flow | about 5 minutes | |

Build `diag_uhf` as in Steps 1 and 2 of
[Run the UHF-SQD Closed-loop Workflow](run_uhf_sqd_closed_loop_workflow.md). Save this as
`uhf_sqd_fe4s4_cpu.toml`:

```toml
[solver]
hpc_target = "local"
root_dir = "/path/to/work/uhf-sqd-fe4s4"
sbd_executable = "/path/to/qcsc-prefect/packages/qcsc-prefect-sbd/native/diag_uhf"
ompthreads = 12                 # OpenMP threads of the solve
# The source's recovery settings, as in uhf_sqd_blocks.roquo-fe4s4.example.toml.
block = 20
iteration = 5
tolerance = 1e-2
carryover_ratio = 0.5
carryover_type = 1
solver_block_name = "sbd-uhf-solver-fe4s4-cpu"
command_block_name = "cmd-sbd-uhf-solver-fe4s4-cpu"
execution_profile_block_name = "exec-sbd-uhf-fe4s4-cpu"
hpc_profile_block_name = "hpc-local-sbd-uhf-fe4s4-cpu"
```

```bash
uhf-sqd-create-blocks uhf_sqd_fe4s4_cpu.toml
```

Then run the call of section 3 with
`solver_block_ref="sbd_solver_job/sbd-uhf-solver-fe4s4-cpu"`. It gives -327.0896644 Ha at seed
24, as on the GPUs; on other CPUs, expect the same energy to about 1e-8 Ha. Tight Davidson
settings (40 restarts, tolerance 1e-6) took 230 s and 25 GB for 0.06 mHa lower.

The 12-step run of section 4 also ran on CPUs (82 minutes, 16 GB). The sqd_dim = 3 x 10^8 run
was made on GPUs only; its memory on CPUs was not measured.

## Comparing with heat-bath CI

The paper compares the SQD energies with heat-bath configuration interaction (HCI), a classical
selected-CI method run on the same BS-UHF orbitals; it uses no quantum samples. The source's
example of it, [`examples/fe4s4_hci_from_bsuhf_reference/`](https://github.com/kunalroy332/qcsc-prefect/tree/149c564f44da7a3d00328bec25934d57698049b5/examples/fe4s4_hci_from_bsuhf_reference), is not ported, because it
is a set of scripts, not a Prefect workflow:

- Python scripts (PySCF only) write the FCIDUMP in the BS-UHF basis and check its UHF and UCCSD
  energies.
- Shell scripts run HCI with SBD's `gdb_diag_uhf` on a compute node.

Run it in the source repository: one of its scripts imports that repository's `sbd` package. The
FCIDUMP in the BS-UHF basis that it writes, `fe4s4_bsuhf.uhf.fcidump`, and its summary are also
in the Zenodo record of section 1.
