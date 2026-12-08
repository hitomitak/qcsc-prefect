"""Solver steps launched into a running Slurm allocation with ``srun --jobid``.

The allocation is held by a holder job (``holder.sh``). Each solver call becomes one step of
it: ``srun --jobid=<holder> --exact ... --export=NONE /bin/bash step.sh <args>``, started on
the login node. ``step.sh`` builds the step's environment on the compute node (profile,
modules, pre-commands, environment variables) and ``exec``s the solver, so no login-node
variable reaches the solver.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from qcsc_prefect_adapters.base.jinja_env import make_env
from qcsc_prefect_core.models.execution_profile import ExecutionProfile

_ENV = make_env("qcsc_prefect_adapters.slurm")

STEP_SCRIPT = "step.sh"
STEP_ID_FILE = "step.id"
HOLDER_SCRIPT = "holder.sh"

# Options that a step or a holder may carry besides the ones the allocation sets. Anything
# else (a time, a node or task count, memory, GPUs, the job name, the environment export)
# is the allocation's to set, so it is rejected rather than compared.
ALLOWED_STEP_OPTION_PREFIXES = ("--mpi=",)
ALLOWED_HOLDER_DIRECTIVE_PREFIXES = ("--reservation=", "--qos=")
ALLOWED_HOLDER_DIRECTIVES = ("--hold",)


def disallowed_step_options(mpi_options: Iterable[str]) -> list[str]:
    """``ExecutionProfile.mpi_options`` that a step of an allocation does not accept."""

    return [opt for opt in mpi_options if not opt.startswith(ALLOWED_STEP_OPTION_PREFIXES)]


def disallowed_holder_directives(directives: Iterable[str]) -> list[str]:
    """``#SBATCH`` directives (``HPCProfileBlock.slurm_extra_directives``) that a holder job
    does not accept."""

    return [
        d
        for d in directives
        if d not in ALLOWED_HOLDER_DIRECTIVES
        and not d.startswith(ALLOWED_HOLDER_DIRECTIVE_PREFIXES)
    ]


def render_step_script(*, work_dir: Path, exec_profile: ExecutionProfile, executable: str) -> str:
    """Text of ``step.sh`` for one solver call. The arguments are passed by ``srun``."""

    return _ENV.get_template("step.slurm.j2").render(
        work_dir=str(work_dir),
        executable=executable,
        modules=list(exec_profile.modules),
        pre_commands=list(exec_profile.pre_commands),
        environments=dict(exec_profile.environments),
        step_id_file=STEP_ID_FILE,
    )


def render_holder_script() -> str:
    """Text of ``holder.sh``."""

    return _ENV.get_template("holder.sh.j2").render()


def build_step_command(
    *,
    job_id: str,
    step_name: str,
    work_dir: Path,
    exec_profile: ExecutionProfile,
    memory: str,
    script: Path,
) -> list[str]:
    """``srun`` argv that runs ``script`` as one step of the job ``job_id``.

    ``--exact`` gives the step only the CPUs, GPUs and memory it requests, so concurrent steps
    would not share them; ``--mem`` is required for the same reason. ``launcher="srun"`` adds
    the profile's ``mpi_options``; ``launcher="single"`` runs one task without them.
    """

    p = exec_profile
    cmd = [
        "srun",
        f"--jobid={job_id}",
        "--exact",
        f"--nodes={p.num_nodes}",
        f"--ntasks={p.num_nodes * (p.mpiprocs or 1)}",
    ]
    if p.ompthreads is not None:
        cmd.append(f"--cpus-per-task={p.ompthreads}")
    if p.gpus_per_node is not None:
        cmd.append(f"--gpus-per-node={p.gpus_per_node}")
    cmd.append(f"--mem={memory}")
    if p.walltime:
        cmd.append(f"--time={p.walltime}")
    cmd += [
        f"--job-name={step_name}",
        f"--chdir={work_dir}",
        f"--output={work_dir / 'output.out'}",
        f"--error={work_dir / 'output.err'}",
        "--export=NONE",
    ]
    if p.launcher == "srun":
        cmd += list(p.mpi_options)
    cmd += ["/bin/bash", str(script), *_as_str(p.arguments)]
    return cmd


def _as_str(values: Sequence[object]) -> list[str]:
    return [str(v) for v in values]
