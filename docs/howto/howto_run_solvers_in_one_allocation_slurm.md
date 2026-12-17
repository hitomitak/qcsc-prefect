# Run the Solves of a Flow in One Slurm Allocation

By default, each solve is its own Slurm job. A closed-loop workflow then waits in the queue once
per solve, because each solve's input depends on the previous result. This page describes an
opt-in mode that queues only once. The flow leases one allocation, and each solve runs in it as
a job step.

This first version covers Slurm, with one node and one GPU per solve. Solves that run at the
same time, such as the walkers of one UHF-SQD trial, share the holder: as many run at once as
its resources hold, and the others wait in Slurm. A flow can also lease a pool of holders of
the same size and run each solve on whichever is free (see [Several holders](#several-holders)).
The UHF-SQD workflow uses this mode through its `allocation` parameter.

## How it works

| What | Where | Needs |
| --- | --- | --- |
| The Prefect flow, which submits the holder job and launches the steps | the login node, as before | `sbatch`, `srun`, `scontrol`, `sacct`, `squeue` and `scancel` on `PATH`; the Prefect API |
| The holder job (`holder.sh`) | a compute node | bash only |
| Each solve, a step of the holder job (`step.sh`, then the solver) | the same node | the solver and its modules, as before |
| The lease directory and each solve's `work_dir` | a file system shared by the two | write access from both |

The life of one allocation:

1. **The first solve submits the holder.** The flow submits the holder job with `sbatch` when
   the first solve of the solver blocks arrives, not before. This avoids holding the
   allocation during the reference and sampling stages.
2. **The holder only waits.** It takes the solver's resources (nodes, tasks, CPUs, GPUs, plus
   the HPC profile's partition, account and memory) with the allocation's walltime. The holder
   totals `holder_gpus`, `holder_cpus` and `holder_memory`, when they are given, replace
   `--gpus-per-node`, `--cpus-per-task` and `--mem`; the holder script is otherwise the same.
   It loads no modules. Its job name, `--export=NIL`, `--no-requeue` and walltime are also given on the
   `sbatch` command line, and the login node's `SBATCH_*` variables are removed for that
   command: Slurm lets them override a script's directives.
3. **Each solve is a step launched from the login node:**

   ```
   srun --jobid=<holder> --exact … --mem=<step_memory> --time=<the solver's walltime>
        --export=NONE /bin/bash step.sh <solver arguments>
   ```

   `--exact` gives each step only the CPUs, GPUs and memory it asks for, so steps that run at
   the same time do not share them. When the holder has no free GPU, `srun` waits in Slurm
   until a step ends.

   No login-node variable reaches the step (`--export=NONE`), and `srun` itself starts without
   the login node's `SLURM_*` and `SRUN_*` variables, except `SLURM_CONF` and
   `SLURM_CLUSTERS`. `step.sh` builds the environment
   on the node, then `exec`s the solver:
   1. It sets HOME, USER and LOGNAME again. HPC-X's Open MPI does not start without HOME.
   2. It reads `/etc/profile`, which provides `module` and `MODULEPATH`.
   3. It applies the solver profile's modules, pre-commands and environment variables.
4. **The `with` block ends.** On a normal end, the flow writes a stop file, and the holder ends
   by itself; a holder still in the queue is cancelled at once. If the flow fails or is
   cancelled, the flow cancels the holder at once.
5. **A dead login-side process does not hold the allocation for long.** While the lease is open,
   the login node rewrites a heartbeat file. If that file stops changing for `lease_ttl_s`
   seconds, the holder ends itself, for example after the flow process was killed.

A solve succeeds only if `srun` returns 0 *and* `sacct` reports the step as `COMPLETED` with a
well-formed exit code `0:0`. A step that ended by a signal shows up in `sacct` as, for example,
`CANCELLED 0:11`, and it is a failure. If `sacct` does not show the step's end within
`accounting_timeout_s`, or shows it without a valid exit code, the solve fails with exit status
255 and the allocation is closed.

`lease.json` is the record of the allocation; Prefect artifacts (`hpc-job-metrics` per solve,
`hpc-allocation` at the end) are made only inside a flow or task run, and never hold a solve or
the release for more than `artifact_timeout_s`.

## Use it from UHF-SQD

Keep the ROQUO solver blocks of Step 7 in the
[UHF-SQD tutorial](../tutorials/run_uhf_sqd_closed_loop_workflow.md), one GPU per solve. Add
`allocation` to the flow parameters. Here, a holder of two GPUs serves four walkers: two solve
at a time, and the other two wait in Slurm for a free GPU.

```python
parameters = FlowParameters(
    fcidump="algorithms/uhf-sqd/data/fcidump_NH2_STO3G.txt",
    solver_block_ref="sbd_solver_job/sbd-uhf-solver-roquo-gpu",
    de_params={"num_walkers": 4, "iterations": 3},
    allocation={
        "walltime": "01:00:00",
        "step_memory": "300G",
        "holder_gpus": 2,
        "holder_cpus": 72,
        "holder_memory": "600G",
    },
)
```

| Field | Default | Meaning |
| --- | --- | --- |
| `walltime` | required | time limit of the holder job; the whole flow must fit in it |
| `step_memory` | required | `srun --mem` of every solve. The flow checks it against the memory that Slurm allocates to the holder; if Slurm does not report that memory, the holder is released and no solve starts |
| `holder_gpus` | the solver's | `--gpus-per-node` of the holder. Each solve still takes its own GPU, so this is how many solve at once |
| `holder_cpus` | the solver's `ompthreads` | `--cpus-per-task` of the holder, which is then one task (`--ntasks=1`, whatever the HPC profile's tasks). Each solve still takes its `ompthreads` |
| `holder_memory` | the HPC profile's | `--mem` of the holder. It must hold `step_memory` |
| `holders` | 1 | holder jobs of that size. Above 1, a solve takes whichever holder has room; see [Several holders](#several-holders) |
| `solves_per_holder` | 1 | with `holders` above 1: solves that one holder runs at once, one GPU each. `holder_gpus` must be at least this |
| `work_dir` | `<solver root_dir>/leases` | the lease directory (`lease.json`, `heartbeat`, `stop`, `holder.slurm`) |
| `acquire_timeout_s` | 3600 | `sbatch` and the queue together; the holder is cancelled if it has not started after this long |
| `lease_ttl_s` | 300 | the holder ends itself when the heartbeat has not changed for this long |
| `heartbeat_interval_s` | 15 | how often the flow rewrites the heartbeat; under half of `lease_ttl_s` |
| `holder_poll_s` | 10 | how often the holder looks at the heartbeat and the stop file: at most this long from the end of the flow to the release |
| `poll_interval_s` | 5 | how often the flow asks Slurm while it waits for the holder to start or a job to end |

The defaults suit long, queued runs. For short runs, where a few seconds of fixed cost per flow
matter, set for example `holder_poll_s=2` and `poll_interval_s=1`.

On ROQUO, give the holder all three totals. The site resizes a one-GPU job to a quarter node
(36 cores, 400000 MB), and of the three, the flow checks only the memory against what the
holder gets.

The flow refuses the following settings before any job is submitted:

- holder totals that cannot hold one solve;
- Prefect retries on the flow, `differential_evolution_trial`, `walker_sqd` or the solver task;
- in the solver blocks:
  - more than one node, GPU or task;
  - a launcher other than `srun` or `single`;
  - `mpi_options` other than `--mpi=…`;
  - HPC-profile directives other than `--reservation=`, `--qos=` and `--hold`.

A solve that does not use these solver blocks runs as before. QRMI sampling jobs are such
solves.

## Use it from another flow

```python
from qcsc_prefect_executor.allocation import hpc_allocation

with hpc_allocation(
    hpc_profile_block_name="hpc-roquo-gpu-sbd-uhf",
    execution_profile_block_name="exec-sbd-uhf-roquo-gpu",
    work_dir="/path/on/shared/fs/leases",
    walltime="01:00:00",
    step_memory="300G",
):
    ...  # every run_job_from_blocks() of this block pair in here becomes a step
```

The lease is passed through a context variable. Tasks submitted to a `ThreadPoolTaskRunner`
and coroutines started with `asyncio.run` see it; processes and other hosts do not.

## Several holders

`hpc_allocation(holders=N, ...)` with `N` above 1 leases `N` holder jobs of the same size.
The other arguments are those of one allocation. When the queue is busy, a job of several nodes
can wait much longer than one-node jobs, and with a pool the solves start as soon as the first
holder runs. On ROQUO on 2026-12-15, in the two busy rounds of six, a one-node job
waited 334 s and 540 s, and a two-node job 777 s and 1616 s; the longer of the two came during a
maintenance that drained 21 nodes. In the quiet rounds, all of them started within seconds.

```python
from qcsc_prefect_executor.allocation import hpc_allocation

with hpc_allocation(
    holders=2,
    hpc_profile_block_name="hpc-roquo-gpu-sbd-uhf",
    execution_profile_block_name="exec-sbd-uhf-roquo-gpu",
    work_dir="/path/on/shared/fs/leases",
    walltime="01:00:00",
    step_memory="300G",
):
    ...  # each solve of this block pair runs on a free holder of the pool
```

With `holders=2` or more, the `with` block gets an `HPCAllocationPool` instead of an
`HPCAllocation`. Its holders are in `pool.leases`; code that reads one holder's `job_id` or
`lease_dir` reads them there.

From UHF-SQD, set `holders` in `allocation`, for example
`{"walltime": "01:00:00", "step_memory": "300G", "holders": 2}`.

**Several solves on each holder.** `solves_per_holder` (1 by default) is how many solves the
pool gives one holder at a time. It is an upper bound that the pool keeps; the GPUs, CPUs and
memory of the holder are Slurm's to place, as for one holder. So size the holder for that many
solves: each solve takes one GPU (`holder_gpus` must be at least `solves_per_holder`), and give
the holder that many times one solve's CPUs and `step_memory` as well. On ROQUO, where one
solve takes 36 CPUs and 300G, two solves on each of two holders are:

```python
allocation={
    "walltime": "01:00:00",
    "step_memory": "300G",
    "holders": 2,
    "solves_per_holder": 2,
    "holder_gpus": 2,
    "holder_cpus": 72,
    "holder_memory": "600G",
}
```

A solve can then wait in two places:

- **In the pool**, when every holder already has `solves_per_holder` solves. This wait is not
  part of the solve's `timeout_seconds`.
- **In Slurm**, after the pool gave it a holder, when that holder has too few free CPUs or too
  little memory left for its step: `srun` waits until a step of that holder ends. This wait is
  part of `timeout_seconds`, which counts from the start of `srun`.

- **The holders are submitted at the first solve**, all of them, each acquired in a thread of
  its own. No solve waits for a particular holder.
- **A solve takes a place on a holder.** It takes the first holder that runs and has fewer than
  `solves_per_holder` solves, with its `work_dir`, under one lock, so no holder runs more than
  `solves_per_holder` solves and no two solves share a `work_dir`. It gives both back when it
  ends, also with an error. When no holder has room, the solve waits in the flow; this wait is
  not part of its `timeout_seconds`, which counts from the start of its `srun`.
- **A holder with too little time left passes the solve on.** Before a step starts, its holder
  is checked as for one holder: the time left must cover the solve's walltime and 60 s. If it
  does not (`AllocationExpiringError`), the solve moves, before any `srun`, to another running
  holder with room, and the place it leaves is free for the other solves. A holder found short
  for one solve stays a candidate for the others. When no other holder runs with room, the solve
  does not wait: it raises that `AllocationExpiringError`.
- **A holder that cannot be acquired fails the flow.** The solves that wait, and those that
  come later, raise `AllocationLostError`. If no solve was left to raise it, the end of the
  `with` block raises `AllocationError`. A solve already running on another holder goes on only
  while the flow does. In UHF-SQD, the trial collects its walkers with
  `PrefectFutureList.result()`, which raises at the first failure, so the flow leaves the pool
  at once, and the running solve is cancelled with its holder (`AllocationLostError`).
- **At the end of the block**, every holder is closed as one lease is. A holder still in the
  queue is cancelled at once, and that is not a failure: a flow whose solves all ran on the
  first holder ends normally.

Each holder has its own lease directory and record (`lease.json`).

## When something goes wrong

| Event | What happens |
| --- | --- |
| A solve of the lease's block pair asks for what the lease cannot give | `AllocationConfigError`; nothing is submitted. There is no silent fallback to one job per solve |
| `lease.json` cannot be written before `sbatch` | `AllocationError`; nothing is submitted |
| `sbatch` fails or its answer is lost | The flow looks up the job by its unique name, `qcsc-lease-<lease id>`. If it finds exactly one, it uses that job. Otherwise it raises `AllocationError` and does not submit again; unless `sbatch` answered with an error, the name is written to `unconfirmed` for a manual check |
| The holder does not start within `acquire_timeout_s` | It is cancelled, and the flow raises `AllocationTimeoutError`. If its end is not confirmed, the error says so, as `unconfirmed` in `lease.json` does |
| Two solves that run at the same time have the same `work_dir` | The second raises `AllocationConfigError` before it starts a step |
| The holder cannot be had (any of the three rows above), while other solves wait for it | The solve that submitted the holder raises that error. The waiting solves raise `AllocationLostError`, and none submits again |
| A solve times out, or its coroutine is cancelled | That step alone is cancelled (`scancel <job>.<step>`), and the other solves go on. If the step has no id yet (it was still waiting in Slurm for a free GPU), or its end is not confirmed, the whole job is cancelled, and the steps of the other solves end with it |
| The flow fails or is cancelled | The holder is cancelled at once, and its end is confirmed within `cancel_budget_s` (15 s by default, every Slurm command included, and the wait for a close that a solve has begun). If that budget ends first, the flow goes on and says that the end is not confirmed, while the solve's close goes on. A solve that has not started its step by then starts none (`AllocationLostError`), even if Slurm still shows the holder running |
| `lease.json` or the stop file cannot be written later | The cancel goes on; a release without a stop file cancels the holder |
| The flow process is killed | The steps end with their `srun`, and the holder ends after `lease_ttl_s` |
| Too little walltime is left for the next solve | `AllocationExpiringError`; no step is started. In a pool, the solve first moves to another running holder with room, if there is one |
| The holder ends during a solve | `AllocationLostError` |
| Slurm does not answer | Nothing is taken as success. What could not be confirmed is written to `unconfirmed` in `lease.json` |

A solve's `timeout_seconds` counts from the start of its `srun`, so it includes the wait for
a free GPU, as it includes the queue wait of one job per solve.

In UHF-SQD, one failed solve fails its walker, and the trial collects its walkers' results
with `PrefectFutureList.result()`, which raises at the first failure. The flow then leaves the
allocation, which cancels the holder, and the walkers still solving end with
`AllocationLostError`.

Prefect enforces a cancel from the UI only for flows run by a worker or by `serve()`. A flow
started with `python flow.py` does not see it. Ctrl-C works in both cases.

## Check or clean up by hand

The holder of a flow that was killed while it waited in the queue can stay queued. Once it
starts, it ends after `lease_ttl_s`. To find it and cancel it earlier:

```bash
cat <work_dir>/<lease id>/lease.json                 # job_name, job_id, events, unconfirmed
squeue --me -n qcsc-lease-<lease id>                 # also works when the job id was never seen
scancel <job id>
sacct -X -j <job id> -o JobID,State,ExitCode         # confirm the end
```

## As checked on ROQUO, 2026-12-01/02

A shell PoC checked this design on ROQUO, before the library code existed. It ran on Slurm
26.05.6, from login1, on GB200 nodes:

- **Dependent solves:** two solves ran in one holder; the second input was made from the first
  result.
- **Concurrent steps:** 1, 2 and 4 concurrent 1-GPU steps ran with distinct GPUs (devices
  constrained by cgroup), disjoint CPUs and per-step `memory.max`. A step that found no free
  GPU waited for one.
- **MPI:** a 2-rank, 2-GPU MPI step worked.
- **Exit codes and cancels:** exit codes and signals reached `srun`. `scancel <job>.<step>`
  cancelled one step. Killing `srun` ended its step.
- **Holder:** it ended on the stop file, and 90 s (its TTL) after the heartbeat stopped.
- **Real solver:** a GPU UHF SBD solve, rerun as a step, gave the same energy (|ΔE| = 3e-14 Eh).
- **Overhead:** a step took about 1 s to launch.

The queue waits that night were short (1–154 s). How much the mode saves on a busy queue has
not been measured yet.
