"""Slurm side of an allocation lease: the holder job and the solver steps launched into it.

The holder is an ordinary batch job, rendered by the existing Slurm builder, whose program is
``holder.sh``: it only waits, and ends on a stop file or when the login node's heartbeat stops.
Each solve is one ``srun --jobid=<holder>`` step started on the login node.

Every method that runs Slurm commands takes a ``deadline`` (a ``time.monotonic()`` value) for
the whole operation; each command gets the time left, and no command starts after it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from qcsc_prefect_adapters.slurm import builder as slurm_builder
from qcsc_prefect_adapters.slurm.runtime import UNKNOWN, JobInfo, SlurmRuntime
from qcsc_prefect_adapters.slurm.steps import (
    HOLDER_SCRIPT,
    STEP_ID_FILE,
    STEP_SCRIPT,
    build_step_command,
    render_holder_script,
    render_step_script,
)
from qcsc_prefect_core.models.execution_profile import ExecutionProfile

HOLDER_JOB_SCRIPT = "holder.slurm"
SRUN_STDERR = "srun.err"

# Slurm reads options from these login-side variables. They would override what the lease
# sets (sbatch: even the script's directives), so they are removed for the lease's commands.
# SLURM_CONF and SLURM_CLUSTERS stay: they choose the cluster, the same for sbatch and srun.
_KEEP = ("SLURM_CONF", "SLURM_CLUSTERS")
_EXIT_CODE = re.compile(r"^(\d+):(\d+)$")


class StepCancelUnconfirmed(RuntimeError):
    """A cancelled step has no step id yet, or its end could not be confirmed."""


@dataclass(frozen=True)
class StepOutcome:
    """How one solver step ended.

    ``exit_status`` combines the srun exit code with the accounting record: 0 only if srun
    returned 0 and ``sacct`` shows ``COMPLETED`` with exit code ``0:0``. ``confirmed`` is False
    when the step's end could not be read from accounting in time; ``exit_status`` is then 255.
    """

    step_id: str
    srun_rc: int
    state: str
    exit_code: str
    node_list: str
    elapsed: str
    exit_status: int
    confirmed: bool
    srun_seconds: float
    accounting_wait_seconds: float


class _Process(Protocol):
    returncode: int | None

    async def wait(self) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


def scrubbed_environment(prefixes: tuple[str, ...]) -> dict[str, str | None]:
    """``env`` argument that removes this process's variables starting with ``prefixes``."""

    return {key: None for key in os.environ if key.startswith(prefixes) and key not in _KEEP}


async def _launch_srun(cmd: list[str], stderr_path: Path, env: Mapping[str, str]) -> _Process:
    with stderr_path.open("wb") as err:
        return await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=err, env=dict(env)
        )


def decide_exit_status(srun_rc: int, info: JobInfo) -> tuple[int, bool]:
    """``(exit_status, confirmed)`` from the srun exit code and the step's accounting record.

    0 needs srun rc 0, a ``COMPLETED`` state and a well-formed ``0:0`` exit code. A final state
    whose exit code is empty or malformed is not confirmed.
    """

    if not info.terminal:
        return 255, False
    if srun_rc < 0:  # srun itself ended by a signal
        return 128 - srun_rc, True
    if srun_rc != 0:
        return srun_rc, True
    match = _EXIT_CODE.match(info.exit_code.strip())
    if match is None:
        return 255, False
    code, signal = int(match.group(1)), int(match.group(2))
    if info.state.split()[0].rstrip("+") == "COMPLETED" and code == 0 and signal == 0:
        return 0, True
    if signal > 0:
        return 128 + signal, True
    if code > 0:
        return code, True
    return 1, True


class SlurmLeaseBackend:
    """Slurm commands of a lease. Every query may answer ``UNKNOWN``; none is read as success.

    Args:
        runtime: The Slurm runtime whose ``submit``, ``cancel`` and queries are used.
        poll_interval: Seconds between state queries while waiting.
        query_timeout: Upper bound of one Slurm query.
        submit_timeout: Upper bound of one ``sbatch``.
        launch: Starts ``srun`` (tests replace it).
    """

    def __init__(
        self,
        runtime: SlurmRuntime | None = None,
        *,
        poll_interval: float = 5.0,
        query_timeout: float = 20.0,
        submit_timeout: float = 120.0,
        launch: Any = None,
    ) -> None:
        self.runtime = runtime or SlurmRuntime()
        self.poll_interval = poll_interval
        self.query_timeout = query_timeout
        self.submit_timeout = submit_timeout
        self._launch = launch or _launch_srun

    def left(self, deadline: float, cap: float | None = None) -> float | None:
        """Seconds a command may take before ``deadline`` (at most ``cap``, by default the
        query timeout), or None when the deadline has passed and no command should start."""

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        return min(remaining, self.query_timeout if cap is None else cap)

    # ---- the holder job ----------------------------------------------------------------

    async def submit_holder(
        self,
        *,
        exec_profile: ExecutionProfile,
        req: Any,
        lease_dir: Path,
        job_name: str,
        walltime: str,
        ttl_seconds: int,
        poll_seconds: int,
        deadline: float,
        gpus: int | None = None,
        cpus: int | None = None,
        memory: str | None = None,
    ) -> str:
        """Submit the holder job and return its id.

        The holder takes the solver's resource request (nodes, tasks, CPUs, GPUs, the HPC
        profile's partition, account, memory and allowed directives) with the lease's walltime.
        ``gpus``, ``cpus`` and ``memory``, when given, replace ``--gpus-per-node``,
        ``--cpus-per-task`` and ``--mem``, and ``cpus`` makes the holder one task
        (``--ntasks=1``, ``--ntasks-per-node=1``); what is not given stays as the solver asks.
        The solver's modules, pre-commands, environment, launcher and arguments are left to the
        steps. The job name, ``--export=NIL``, ``--no-requeue`` and the walltime are also given
        on the command line, and the ``SBATCH_*`` variables of this process are removed, so
        that no login-side setting replaces them. Raises what ``SlurmRuntime.submit`` raises,
        also when ``sbatch`` does not answer before ``deadline``.
        """

        holder = lease_dir / HOLDER_SCRIPT
        holder.write_text(render_holder_script())
        holder.chmod(0o755)
        totals: dict[str, Any] = {}
        task_count: dict[str, Any] = {}
        if gpus is not None:
            totals["gpus_per_node"] = gpus
        if cpus is not None:
            # All ``cpus`` in one task: --ntasks (the HPC profile's) would win over
            # --ntasks-per-node and multiply them.
            totals.update(ompthreads=cpus, mpiprocs=1)
            task_count["ntasks"] = 1
        profile = dataclasses.replace(
            exec_profile,
            walltime=walltime,
            launcher="single",
            mpi_options=[],
            modules=[],
            pre_commands=[],
            environments={},
            arguments=[str(holder), str(lease_dir), str(ttl_seconds), str(poll_seconds)],
            **totals,
        )
        owned = (f"--job-name={job_name}", "--export=NIL", "--no-requeue", f"--time={walltime}")
        holder_req = dataclasses.replace(
            req,
            executable="/bin/bash",
            qpu=None,
            extra_directives=(*req.extra_directives, *owned),
            **({"memory": memory} if memory is not None else {}),
            **task_count,
        )
        text = slurm_builder.render_script(work_dir=lease_dir, exec_profile=profile, req=holder_req)
        script = slurm_builder.write_script_file(
            work_dir=lease_dir, filename=HOLDER_JOB_SCRIPT, text=text
        )
        submitted = await self.runtime.submit(
            script,
            cwd=lease_dir,
            env=scrubbed_environment(("SBATCH_",)),
            options=owned,
            timeout=self.left(deadline, cap=self.submit_timeout) or 0.001,
        )
        return submitted.job_id

    async def find_jobs(self, job_name: str, *, deadline: float) -> list[str] | None:
        """Ids of this user's jobs named ``job_name``; None if Slurm could not be asked."""

        left = self.left(deadline)
        if left is None:
            return None
        return await self.runtime.find_jobs_by_name(job_name, timeout=left)

    async def query_job(self, job_id: str, *, deadline: float) -> JobInfo:
        left = self.left(deadline)
        if left is None:
            return JobInfo(job_id=job_id, state=UNKNOWN)
        return await self.runtime.query_job(job_id, timeout=left)

    async def cancel(self, job_or_step_id: str, *, deadline: float) -> bool:
        """``scancel``; False if it failed, did not answer in time or the deadline passed."""

        left = self.left(deadline)
        if left is None:
            return False
        try:
            await self.runtime.cancel(job_or_step_id, timeout=left)
        except Exception:
            return False
        return True

    async def wait_job_end(self, job_id: str, *, deadline: float) -> JobInfo:
        """The job's state once final, or the last answer (maybe UNKNOWN) at ``deadline``."""

        info = JobInfo(job_id=job_id, state=UNKNOWN)
        while self.left(deadline) is not None:
            info = await self.query_job(job_id, deadline=deadline)
            if info.terminal:
                return info
            await self.sleep_until(deadline, self.poll_interval)
        return info

    # ---- solver steps ------------------------------------------------------------------

    async def run_step(
        self,
        *,
        job_id: str,
        step_name: str,
        work_dir: Path,
        exec_profile: ExecutionProfile,
        executable: str,
        memory: str,
        timeout_seconds: float | None,
        accounting_timeout: float,
        cancel_timeout: float,
        before_launch: Callable[[], None] | None = None,
    ) -> StepOutcome:
        """Run one solver call as a step of ``job_id`` and wait for its end.

        ``before_launch`` is called right before srun starts; if it raises, srun is not started.

        srun starts without this process's ``SLURM_*`` and ``SRUN_*`` variables, so that only
        the lease's options apply. On a timeout or a cancel of the awaiting coroutine the step
        is stopped first: srun gets SIGTERM and ``scancel <job>.<step>`` is sent;
        ``StepCancelUnconfirmed`` is raised if the step had no id yet or its end is not
        confirmed within ``cancel_timeout``, so that the caller can end the whole job instead.
        """

        work_dir.mkdir(parents=True, exist_ok=True)
        script = work_dir / STEP_SCRIPT
        script.write_text(
            render_step_script(work_dir=work_dir, exec_profile=exec_profile, executable=executable)
        )
        (work_dir / STEP_ID_FILE).unlink(missing_ok=True)
        cmd = build_step_command(
            job_id=job_id,
            step_name=step_name,
            work_dir=work_dir,
            exec_profile=exec_profile,
            memory=memory,
            script=script,
        )
        env = {**os.environ}
        for key in scrubbed_environment(("SLURM_", "SRUN_")):
            env.pop(key, None)
        if before_launch is not None:
            before_launch()
        started = time.monotonic()
        proc = await self._launch(cmd, work_dir / SRUN_STDERR, env)
        try:
            rc = await asyncio.wait_for(proc.wait(), timeout=timeout_seconds)
        except TimeoutError:
            await self._cancel_step(proc, job_id, step_name, work_dir, cancel_timeout)
            raise TimeoutError(
                f"solver step {step_name} of job {job_id} timed out after {timeout_seconds} s"
            ) from None
        except asyncio.CancelledError:
            await self._cancel_step(proc, job_id, step_name, work_dir, cancel_timeout)
            raise
        srun_seconds = time.monotonic() - started
        waited_from = time.monotonic()
        info = await self.wait_step_end(
            job_id, step_name, deadline=waited_from + accounting_timeout
        )
        exit_status, confirmed = decide_exit_status(rc, info)
        return StepOutcome(
            step_id=info.job_id if info.known else read_step_id(work_dir) or f"{job_id}.?",
            srun_rc=rc,
            state=info.state,
            exit_code=info.exit_code,
            node_list=info.node_list,
            elapsed=info.elapsed,
            exit_status=exit_status,
            confirmed=confirmed,
            srun_seconds=srun_seconds,
            accounting_wait_seconds=time.monotonic() - waited_from,
        )

    async def wait_step_end(self, job_id: str, step_name: str, *, deadline: float) -> JobInfo:
        """The step's accounting record once final, or the last answer at ``deadline``.
        RUNNING, PENDING and an empty answer count as not known yet."""

        info = JobInfo(job_id=job_id, state=UNKNOWN)
        delay = 0.5
        while (left := self.left(deadline)) is not None:
            info = await self.runtime.query_step(job_id, step_name=step_name, timeout=left)
            if info.terminal:
                return info
            await self.sleep_until(deadline, delay)
            delay = min(delay * 2, self.poll_interval)
        return info

    async def _cancel_step(
        self, proc: _Process, job_id: str, step_name: str, work_dir: Path, cancel_timeout: float
    ) -> None:
        deadline = time.monotonic() + cancel_timeout
        if proc.returncode is None:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        step_id = read_step_id(work_dir)
        if step_id:
            await self.cancel(step_id, deadline=deadline)
        await self._reap(proc, deadline)
        if not step_id:
            raise StepCancelUnconfirmed(f"step {step_name} of job {job_id} had no step id yet")
        info = await self.wait_step_end(job_id, step_name, deadline=deadline)
        if not info.terminal:
            raise StepCancelUnconfirmed(
                f"step {step_id} not confirmed ended within {cancel_timeout} s ({info.state})"
            )

    async def _reap(self, proc: _Process, deadline: float) -> None:
        try:
            await asyncio.wait_for(proc.wait(), timeout=max(0.1, deadline - time.monotonic()))
        except TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except TimeoutError:
                pass

    async def sleep_until(self, deadline: float, seconds: float) -> None:
        """Sleep ``seconds``, but not past ``deadline``."""
        await asyncio.sleep(max(0.0, min(seconds, deadline - time.monotonic())))


def read_step_id(work_dir: Path) -> str | None:
    """``<job>.<step>`` that ``step.sh`` recorded when the step started, if any."""

    try:
        text = (work_dir / STEP_ID_FILE).read_text().strip()
    except OSError:
        return None
    job, _, step = text.partition(".")
    return text if job.isdigit() and step.isdigit() else None
