"""Lease one Slurm allocation for the solver calls of a flow.

Opt-in. Inside ``with hpc_allocation(...)``, :func:`qcsc_prefect_executor.run_job_from_blocks`
runs the solves of one (HPC profile, execution profile) block pair as steps of a single holder
job, launched from this host with ``srun --jobid``, instead of one ``sbatch`` job per solve.
The flow stays where it is; the compute nodes run only the holder script and the solver.

The lease ties the flow's lifetime, as Prefect manages it, to the holder job and its steps:

- the holder is submitted when the first solve of the pair arrives, and released when the
  ``with`` block ends (stop file, then ``scancel`` if needed), each confirmed from Slurm;
- if the flow fails or is cancelled, the holder is cancelled at once and its end confirmed
  within ``cancel_budget_s``; if this host dies, the holder ends itself once the heartbeat
  file has not changed for ``lease_ttl_s``;
- a query that Slurm does not answer is never read as success: what could not be confirmed is
  written to ``lease.json`` (``unconfirmed``) for a manual check;
- a step starts only if :meth:`HPCAllocation._admit_step` admits it, right before ``srun``,
  and a close marks the lease CLOSING before its first Slurm call, both under one lock: a step
  is admitted before the close begins, and is then cancelled with the job, or never starts.

Slurm comes first: a failure to write ``lease.json`` or the stop file never keeps a job from
being cancelled. The only write that must succeed is the first record, before ``sbatch``,
which holds the job's unique name.

Solves may arrive together, each in its own thread and event loop (Prefect's
``ThreadPoolTaskRunner``, then ``asyncio.run``). The rules between them:

- the first solve acquires the holder, with one ``sbatch``; it alone reports the end of that
  attempt (``_acquire_done``), and only once the lease is RUNNING or has ended;
- the other solves wait for that report, then go on if the lease is RUNNING, and otherwise
  raise ``AllocationLostError``;
- one close runs at a time: a close that finds another one running waits for it to end, so
  ``lease.json`` gets each close's final state in turn;
- the steps share the holder; when it has no free resources, ``srun`` waits in Slurm.

Scope: Slurm, one node, one GPU and one task per solve, and no Prefect retries of the solver
task or the flow. The holder's totals (``holder_gpus``, ``holder_cpus``, ``holder_memory``)
decide how many solves run at once.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import socket
import threading
import time
import uuid
from collections.abc import Iterator
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qcsc_prefect_adapters.slurm.runtime import (
    SubmitError,
    parse_slurm_duration,
    parse_slurm_memory,
)
from qcsc_prefect_adapters.slurm.steps import (
    disallowed_holder_directives,
    disallowed_step_options,
)

from qcsc_prefect_executor.allocation.artifacts import create_table_artifact_within
from qcsc_prefect_executor.allocation.slurm import (
    SlurmLeaseBackend,
    StepCancelUnconfirmed,
    StepOutcome,
)
from qcsc_prefect_executor.job_logs import log_job_stderr
from qcsc_prefect_executor.slurm.run import SlurmRunResult, truncate_log

if TYPE_CHECKING:
    from qcsc_prefect_executor.allocation.pool import HPCAllocationPool

LEASE_RECORD = "lease.json"
HEARTBEAT_FILE = "heartbeat"
STOP_FILE = "stop"
STARTED_FILE = "started"

# Room left in the allocation after a step's own time limit, for launch and accounting.
WALLTIME_MARGIN_S = 60

# How often a solve looks at an event set by another thread (whose event loop it cannot share).
EVENT_POLL_S = 0.05


class AllocationError(RuntimeError):
    """The allocation could not be obtained or used."""


class AllocationConfigError(AllocationError):
    """A solve of the lease's block pair asks for something the lease does not provide."""


class AllocationTimeoutError(AllocationError):
    """The holder job did not start within ``acquire_timeout_s``."""


class AllocationLostError(AllocationError):
    """The holder job ended, was closed, or its state could not be confirmed."""


class AllocationExpiringError(AllocationError):
    """The allocation has too little time left for the next solve's time limit."""


class LeaseState(str, Enum):
    IDLE = "IDLE"
    SUBMITTING = "SUBMITTING"
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    CLOSING = "CLOSING"
    RELEASED = "RELEASED"
    LOST = "LOST"
    FAILED = "FAILED"


_ENDED = {LeaseState.CLOSING, LeaseState.RELEASED, LeaseState.LOST, LeaseState.FAILED}
_CURRENT: ContextVar[HPCAllocation | HPCAllocationPool | None] = ContextVar(
    "qcsc_prefect_allocation", default=None
)


def current_allocation() -> HPCAllocation | HPCAllocationPool | None:
    """The lease, or pool of leases, opened by the innermost ``hpc_allocation`` of this
    context, if any."""

    return _CURRENT.get()


def check_holder_settings(*, holders: int, solves_per_holder: int, holder_gpus: int | None) -> None:
    """Raise ``AllocationConfigError`` for holders that cannot serve their solves: the one
    check of these settings, for ``hpc_allocation()``, the pool and the flows' parameters."""

    if holders < 1:
        raise AllocationConfigError(f"holders must be at least 1: {holders!r}")
    if solves_per_holder < 1:
        raise AllocationConfigError(f"solves_per_holder must be at least 1: {solves_per_holder!r}")
    if holders == 1 and solves_per_holder != 1:
        raise AllocationConfigError(
            "solves_per_holder applies to holders > 1; the solves of one holder share it "
            "through Slurm (holder_gpus)"
        )
    if (holder_gpus or 1) < solves_per_holder:  # each solve of a holder takes one GPU
        raise AllocationConfigError(
            f"solves_per_holder={solves_per_holder} needs holder_gpus of at least "
            f"{solves_per_holder}, not {holder_gpus!r}"
        )


@contextlib.contextmanager
def hpc_allocation(
    *, holders: int = 1, solves_per_holder: int = 1, **kwargs: Any
) -> Iterator[HPCAllocation | HPCAllocationPool]:
    """Open an allocation for the ``with`` block; ``kwargs`` are the arguments of
    :class:`HPCAllocation`.

    With ``holders=1`` (the default) it is one :class:`HPCAllocation`, whose holder the solves
    may share (``holder_gpus``). With more, it is an
    :class:`~qcsc_prefect_executor.allocation.pool.HPCAllocationPool` of that many holders of
    the same size, each running up to ``solves_per_holder`` solves at a time (1 by default);
    code that reads the attributes of one holder (``job_id``, ``lease_dir``) must then look at
    ``pool.leases``.
    """

    check_holder_settings(
        holders=holders, solves_per_holder=solves_per_holder, holder_gpus=kwargs.get("holder_gpus")
    )
    if holders == 1:
        with HPCAllocation(**kwargs) as lease:
            yield lease
        return
    from qcsc_prefect_executor.allocation.pool import HPCAllocationPool  # pool imports lease

    with HPCAllocationPool(holders=holders, solves_per_holder=solves_per_holder, **kwargs) as pool:
        yield pool


def require_no_retries(*tasks_or_flows: Any) -> None:
    """Reject Prefect tasks or flows whose effective ``retries`` is not 0.

    A retry would start a solve again while the lease still holds the earlier attempt's state.
    The value checked is the one each task or flow got when it was defined, which already
    includes ``PREFECT_TASKS_DEFAULT_RETRIES`` / ``PREFECT_FLOWS_DEFAULT_RETRIES``.
    """

    with_retries = [
        f"{getattr(obj, 'name', obj)} (retries={obj.retries})"
        for obj in tasks_or_flows
        if (getattr(obj, "retries", 0) or 0) > 0
    ]
    if with_retries:
        raise AllocationConfigError(
            "An allocation lease needs retries=0, but these have retries: "
            + ", ".join(with_retries)
        )


def _check_running_retries() -> None:
    from prefect.context import FlowRunContext, TaskRunContext

    task_ctx = TaskRunContext.get()
    flow_ctx = FlowRunContext.get()
    require_no_retries(
        *(c.task for c in (task_ctx,) if c is not None),
        *(c.flow for c in (flow_ctx,) if c is not None and c.flow is not None),
    )


def _logger() -> logging.Logger | logging.LoggerAdapter:
    try:
        from prefect.logging import get_run_logger

        return get_run_logger()
    except Exception:
        return logging.getLogger("qcsc_prefect_executor.allocation")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _flow_run_id() -> str | None:
    try:
        from prefect.context import FlowRunContext

        ctx = FlowRunContext.get()
        return str(ctx.flow_run.id) if ctx is not None and ctx.flow_run is not None else None
    except Exception:
        return None


def _write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file and a rename."""

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


async def _wait_event(event: threading.Event, *, deadline: float | None = None) -> bool:
    """Wait for an event of another thread without blocking this event loop, so that a timeout
    or a cancel of the waiting solve still reaches it. False if ``deadline`` (a
    ``time.monotonic()`` value) passed first."""

    while not event.is_set():
        if deadline is not None and time.monotonic() >= deadline:
            return False
        await asyncio.sleep(EVENT_POLL_S)
    return True


class HPCAllocation:
    """One holder job, lent to the solves of one block pair. Use as ``with`` or ``async with``.

    Args:
        hpc_profile_block_name: ``HPCProfileBlock`` of the solves to serve (Slurm target).
        execution_profile_block_name: ``ExecutionProfileBlock`` of the solves to serve. The
            holder takes its resource request (nodes, tasks, CPUs, GPUs) with ``walltime``,
            except for the holder totals that are given.
        work_dir: Directory for the lease (``<work_dir>/<lease id>/``), on a file system that
            the login node and the compute nodes both see.
        walltime: Time limit of the holder job, ``HH:MM:SS``.
        step_memory: ``--mem`` of every step, for example ``"300G"``. It must fit in the memory
            that Slurm allocates to the holder; if Slurm does not report that memory, the
            holder is released and no step starts.
        holder_gpus: ``--gpus-per-node`` of the holder, instead of the solve's. Each solve
            still takes its own GPUs; with more, several solves run at once.
        holder_cpus: ``--cpus-per-task`` of the holder, instead of the solve's ``ompthreads``.
            The holder is then one task (``--ntasks=1``), whatever the HPC profile's tasks.
        holder_memory: ``--mem`` of the holder, instead of the HPC profile's memory. It must
            hold ``step_memory``.
        acquire_timeout_s: How long ``sbatch`` and the queue may take together before the
            holder is cancelled.
        lease_ttl_s: The holder ends itself when the heartbeat has not changed for this long.
        heartbeat_interval_s: How often this host rewrites the heartbeat file.
        holder_poll_s: How often the holder looks at the heartbeat and the stop file.
        poll_interval_s: How often this host asks Slurm while it waits: for the holder to
            start, and for a job or a step to end.
        accounting_timeout_s: How long to wait for ``sacct`` to show a step's end.
        step_cancel_timeout_s: How long a cancelled step may take to end before the whole job
            is closed instead; also the time to confirm a cancelled job.
        cancel_budget_s: Total time to cancel the holder and confirm its end when the flow
            fails or is cancelled, Slurm command waits included.
        release_timeout_s: How long a released holder may take to end after its stop file.
        artifact_timeout_s: Upper bound of one Prefect artifact upload.
        backend: The Slurm side (tests replace it); ``poll_interval_s`` is then the backend's.
    """

    def __init__(
        self,
        *,
        hpc_profile_block_name: str,
        execution_profile_block_name: str,
        work_dir: str | Path,
        walltime: str,
        step_memory: str,
        holder_gpus: int | None = None,
        holder_cpus: int | None = None,
        holder_memory: str | None = None,
        acquire_timeout_s: float = 3600.0,
        lease_ttl_s: int = 300,
        heartbeat_interval_s: float = 15.0,
        holder_poll_s: int = 10,
        poll_interval_s: float = 5.0,
        accounting_timeout_s: float = 60.0,
        step_cancel_timeout_s: float = 30.0,
        cancel_budget_s: float = 15.0,
        release_timeout_s: float = 60.0,
        artifact_timeout_s: float = 10.0,
        backend: SlurmLeaseBackend | None = None,
    ) -> None:
        if parse_slurm_duration(walltime) is None:
            raise AllocationConfigError(
                f"walltime must be a Slurm time such as 01:00:00: {walltime!r}"
            )
        if parse_slurm_memory(step_memory) is None:
            raise AllocationConfigError(
                f"step_memory must be a Slurm size such as 300G: {step_memory!r}"
            )
        if heartbeat_interval_s * 2 >= lease_ttl_s:
            raise AllocationConfigError("lease_ttl_s must be more than twice heartbeat_interval_s")
        for name, count in (("holder_gpus", holder_gpus), ("holder_cpus", holder_cpus)):
            if count is not None and count < 1:
                raise AllocationConfigError(f"{name} must be at least 1: {count!r}")
        if holder_memory is not None:
            have = parse_slurm_memory(holder_memory)
            if have is None:
                raise AllocationConfigError(
                    f"holder_memory must be a Slurm size such as 600G: {holder_memory!r}"
                )
            if parse_slurm_memory(step_memory) > have:
                raise AllocationConfigError(
                    f"step_memory={step_memory} exceeds holder_memory={holder_memory}"
                )
        self.hpc_profile_block_name = hpc_profile_block_name
        self.execution_profile_block_name = execution_profile_block_name
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.walltime = walltime
        self.step_memory = step_memory
        self.holder_gpus = holder_gpus
        self.holder_cpus = holder_cpus
        self.holder_memory = holder_memory
        self.acquire_timeout_s = acquire_timeout_s
        self.lease_ttl_s = int(lease_ttl_s)
        self.heartbeat_interval_s = heartbeat_interval_s
        self.holder_poll_s = int(holder_poll_s)
        self.accounting_timeout_s = accounting_timeout_s
        self.step_cancel_timeout_s = step_cancel_timeout_s
        self.cancel_budget_s = cancel_budget_s
        self.release_timeout_s = release_timeout_s
        self.artifact_timeout_s = artifact_timeout_s
        self.backend = backend or SlurmLeaseBackend(poll_interval=poll_interval_s)

        self.lease_id = f"{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:8]}"
        self.job_name = f"qcsc-lease-{self.lease_id}"
        self.lease_dir = self.work_dir / self.lease_id
        self.state = LeaseState.IDLE
        self.job_id: str | None = None
        self.steps: list[dict[str, Any]] = []
        self._lock = threading.Lock()  # state, job id and record contents; held briefly
        self._record_lock = threading.Lock()  # one lease.json write at a time, in order
        self._acquire_started = False  # a solve has taken the acquire of the holder
        self._acquire_done = threading.Event()  # set when that acquire ends, either way;
        # whether it succeeded is the state's to say
        self._close_running: threading.Event | None = None  # set when the running close ends
        self._work_dirs: set[Path] = set()  # of the solves in run(), one solve each
        self._closed = False
        self._seq = 0
        self._token: Token | None = None
        self._heartbeat: threading.Thread | None = None
        self._heartbeat_stop = threading.Event()
        self._record: dict[str, Any] = {}
        self._revision = 0
        self._record_write_failed = False
        self._submitted_at: float | None = None
        self._started_at: float | None = None
        self._end_unconfirmed: str | None = None  # what the close could not confirm

    # ---- context ------------------------------------------------------------------------

    def __enter__(self) -> HPCAllocation:
        self._token = _CURRENT.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            _run_sync(lambda: self.close(failed=exc_type is not None))
        finally:
            self._stop_heartbeat()
            if self._token is not None:
                _CURRENT.reset(self._token)
                self._token = None
        return False

    async def __aenter__(self) -> HPCAllocation:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        try:
            await self.close(failed=exc_type is not None)
        finally:
            self._stop_heartbeat()
            if self._token is not None:
                _CURRENT.reset(self._token)
                self._token = None
        return False

    def serves(self, *, hpc_profile_block_name: str, execution_profile_block_name: str) -> bool:
        """Whether solves of this block pair belong to the lease. Others run as before."""

        return (
            hpc_profile_block_name == self.hpc_profile_block_name
            and execution_profile_block_name == self.execution_profile_block_name
        )

    # ---- one solve ----------------------------------------------------------------------

    async def run(
        self,
        prepared: Any,
        *,
        execution_profile_overrides: dict[str, Any] | None = None,
        submit_env: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        metrics_artifact_key: str = "hpc-job-metrics",
    ) -> SlurmRunResult:
        """Run one solve of the lease's block pair as a step of the holder job.

        ``prepared`` is what ``run_job_from_blocks`` resolved from the blocks. Returns a
        ``SlurmRunResult`` whose ``job_id`` is the step id; ``exit_status`` is 0 only when srun
        and the accounting record both report success.
        """

        self._validate(prepared, execution_profile_overrides, submit_env)
        _check_running_retries()
        work_dir = Path(prepared.work_dir)
        with self._lock:
            if self.state in _ENDED:
                raise AllocationLostError(f"The allocation is {self.state.value}; no new solve.")
            if work_dir in self._work_dirs:
                # step.sh, step.id (the cancel of the step) and the output files are there.
                raise AllocationConfigError(
                    f"Another solve of this allocation runs in {work_dir}; each solve that "
                    "runs at the same time needs a work_dir of its own."
                )
            self._work_dirs.add(work_dir)
        try:
            await self.acquire(prepared)
            await self._check_holder(prepared)
            return await self._run_step(prepared, timeout_seconds, metrics_artifact_key)
        finally:
            with self._lock:
                self._work_dirs.discard(work_dir)

    async def acquire(self, prepared: Any) -> None:
        """Acquire the holder for solves like ``prepared``, or wait for the acquire under way.

        The first caller submits the holder and raises what its acquire raises; the others
        wait for that acquire to end and raise ``AllocationLostError`` unless the lease is
        RUNNING. Once the holder runs, it returns at once. ``run()`` calls it; a pool of
        leases calls it ahead of the solves.
        """

        with self._lock:
            if self.state in _ENDED:
                raise AllocationLostError(f"The allocation is {self.state.value}; no new solve.")
            acquires = not self._acquire_started
            self._acquire_started = True
        if acquires:
            await self._acquire_once(prepared)
            return
        await _wait_event(self._acquire_done)
        with self._lock:
            if self.state is not LeaseState.RUNNING:
                raise AllocationLostError(
                    f"The holder job is not available (the allocation is "
                    f"{self.state.value}); no step was started."
                )

    async def _acquire_once(self, prepared: Any) -> None:
        """The one acquire of the holder, by the first solve. Its end is reported to the other
        solves only once the lease is RUNNING or has ended, so that they need nothing else."""

        try:
            await self._acquire(prepared)
        except BaseException:
            # A cancel or an unexpected error can leave a submitted or queued holder that no
            # solve will use: end it before the others learn that the acquire is over.
            with self._lock:
                unended = self.state not in _ENDED
            if unended:
                await self._close_job(
                    graceful=False,
                    reason="the holder job was not acquired",
                    final=LeaseState.FAILED,
                    budget=self.step_cancel_timeout_s,
                )
            raise
        finally:
            self._acquire_done.set()

    def _validate(
        self,
        prepared: Any,
        overrides: dict[str, Any] | None,
        submit_env: dict[str, str] | None,
    ) -> None:
        target = prepared.submission_target.hpc_target
        p = prepared.exec_profile
        req = prepared.req
        problems = []
        if target != "slurm":
            problems.append(f"hpc_target is {target!r}, not 'slurm'")
        else:
            if getattr(req, "qpu", None):
                problems.append(f"the job requests the QPU {req.qpu!r}")
            bad = disallowed_holder_directives(req.extra_directives)
            if bad:
                problems.append(f"HPC profile directives not allowed in a holder: {bad}")
        if submit_env:
            problems.append("submit_env is set")
        if p.num_nodes != 1:
            problems.append(f"num_nodes={p.num_nodes} (the MVP takes 1)")
        if p.gpus_per_node != 1:
            problems.append(f"gpus_per_node={p.gpus_per_node} (the MVP takes 1)")
        if (p.mpiprocs or 1) != 1:
            problems.append(f"mpiprocs={p.mpiprocs} (the MVP takes 1)")
        if self.holder_cpus is not None and (p.ompthreads or 1) > self.holder_cpus:
            problems.append(f"ompthreads={p.ompthreads} exceeds holder_cpus={self.holder_cpus}")
        if p.launcher not in ("srun", "single"):
            problems.append(f"launcher={p.launcher!r} (srun or single)")
        bad = disallowed_step_options(p.mpi_options)
        if bad:
            problems.append(f"mpi_options not allowed in a step: {bad}")
        extra = sorted(set(overrides or {}) - {"walltime"})
        if extra:
            problems.append(f"execution_profile_overrides other than walltime: {extra}")
        step_limit = parse_slurm_duration(p.walltime or "")
        lease_limit = parse_slurm_duration(self.walltime)
        if step_limit is not None and lease_limit is not None and step_limit > lease_limit:
            problems.append(
                f"the solve's walltime {p.walltime} exceeds the lease's {self.walltime}"
            )
        if problems:
            raise AllocationConfigError(
                f"The solve of {self.hpc_profile_block_name} / {self.execution_profile_block_name} "
                "cannot run in this allocation: " + "; ".join(problems)
            )

    # ---- the holder ---------------------------------------------------------------------

    async def _acquire(self, prepared: Any) -> None:
        deadline = time.monotonic() + self.acquire_timeout_s  # sbatch and the queue together
        record = {
            "lease_id": self.lease_id,
            "job_name": self.job_name,
            "job_id": None,
            "flow_run_id": _flow_run_id(),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "state": LeaseState.SUBMITTING.value,
            "walltime": self.walltime,
            "step_memory": self.step_memory,
            "holder_gpus": self.holder_gpus,
            "holder_cpus": self.holder_cpus,
            "holder_memory": self.holder_memory,
            "created_at": _now(),
            "events": [],
            "unconfirmed": None,
        }
        with self._lock:
            if self.state in _ENDED:
                raise AllocationLostError("The flow ended before the allocation was requested.")
            # The record exists before the state says SUBMITTING, so a close from another
            # thread always finds it.
            self._record = record
            self.state = LeaseState.SUBMITTING
        # The unique job name must be on disk before sbatch: it identifies the job if
        # sbatch's answer is lost. If it cannot be written, nothing is submitted.
        try:
            self.lease_dir.mkdir(parents=True, exist_ok=True)
            self._event("submitting", strict=True)
        except OSError as exc:
            with self._lock:
                self.state = LeaseState.FAILED
                self._closed = True
            raise AllocationError(
                f"The lease record {self.lease_dir / LEASE_RECORD} could not be written; "
                f"no job was submitted: {exc}"
            ) from exc
        self._start_heartbeat()
        self._submitted_at = time.monotonic()
        try:
            job_id = await self.backend.submit_holder(
                exec_profile=prepared.exec_profile,
                req=prepared.req,
                lease_dir=self.lease_dir,
                job_name=self.job_name,
                walltime=self.walltime,
                ttl_seconds=self.lease_ttl_s,
                poll_seconds=self.holder_poll_s,
                deadline=deadline,
                gpus=self.holder_gpus,
                cpus=self.holder_cpus,
                memory=self.holder_memory,
            )
        except SubmitError as exc:
            job_id = await self._recover_lost_submit(exc, deadline)
        with self._lock:
            self.job_id = job_id
            closing = self.state in _ENDED
            if not closing:
                self.state = LeaseState.PENDING
        self._event("submitted", job_id=job_id)
        _logger().info(
            f"Allocation {self.lease_id}: holder job {job_id} submitted, walltime "
            f"{self.walltime}, {self.step_memory} per solve"
        )
        if closing:
            # The flow ended while sbatch was answering: cancel the job we now know.
            await self._close_job(
                graceful=False,
                reason="sbatch answered after the flow ended",
                final=LeaseState.RELEASED,
                budget=self.step_cancel_timeout_s,
                force=True,
            )
            raise AllocationLostError("The flow ended while the holder job was being submitted.")
        await self._wait_ready(deadline)

    async def _recover_lost_submit(self, exc: SubmitError, deadline: float) -> str:
        """sbatch failed or its answer was lost; Slurm may still have accepted the job."""

        lookup_deadline = max(deadline, time.monotonic() + self.backend.query_timeout)
        ids = await self.backend.find_jobs(self.job_name, deadline=lookup_deadline)
        if ids is not None and len(ids) == 1:
            self._event("adopted after an sbatch error", job_id=ids[0], error=str(exc))
            return ids[0]
        with self._lock:
            self.state = LeaseState.FAILED
            self._closed = True
        if ids:
            self._mark_unconfirmed(f"sbatch error and {len(ids)} jobs named {self.job_name}", None)
        elif ids is None:
            self._mark_unconfirmed("sbatch error; squeue could not be asked", None)
        elif not _sbatch_rejected(exc):
            # sbatch's answer was lost and no job is listed yet: Slurm may list it later.
            self._mark_unconfirmed("sbatch did not answer; no job of that name listed yet", None)
        else:
            self._event("submit failed", error=str(exc))
        self._stop_heartbeat()
        raise AllocationError(f"The holder job could not be submitted: {exc}") from exc

    async def _wait_ready(self, deadline: float) -> None:
        assert self.job_id is not None
        started_file = self.lease_dir / STARTED_FILE
        while time.monotonic() < deadline:
            if self.state in _ENDED:
                raise AllocationLostError("The allocation was closed while waiting to start.")
            info = await self.backend.query_job(self.job_id, deadline=deadline)
            if info.state.startswith("RUNNING") and started_file.exists():
                problem = self._memory_problem(info.memory)
                if problem:
                    not_ended = await self._close_job(
                        graceful=False,
                        reason=problem,
                        final=LeaseState.FAILED,
                        budget=self.step_cancel_timeout_s,
                    )
                    raise AllocationConfigError(f"{problem}; {self._end_of_holder(not_ended)}")
                with self._lock:
                    closed = self.state is not LeaseState.PENDING
                    if not closed:
                        self.state = LeaseState.RUNNING
                if closed:  # a close ran while Slurm answered
                    raise AllocationLostError("The allocation was closed while waiting to start.")
                self._started_at = time.monotonic()
                wait = self._started_at - (self._submitted_at or self._started_at)
                with self._lock:
                    self._record["queue_wait_seconds"] = round(wait, 1)
                self._event("running", nodes=info.node_list, memory=info.memory)
                _logger().info(
                    f"Allocation {self.lease_id}: holder job {self.job_id} running on "
                    f"{info.node_list} after {wait:.0f} s"
                )
                return
            if info.terminal:
                with self._lock:
                    self.state = LeaseState.FAILED
                    self._closed = True
                self._stop_heartbeat()
                self._event("ended before starting", state=info.state)
                raise AllocationError(
                    f"The holder job {self.job_id} ended before it started: {info.state}"
                )
            await self.backend.sleep_until(deadline, self.backend.poll_interval)
        not_ended = await self._close_job(
            graceful=False,
            reason=f"not started within {self.acquire_timeout_s} s",
            final=LeaseState.FAILED,
            budget=self.step_cancel_timeout_s,
        )
        raise AllocationTimeoutError(
            f"The holder job {self.job_id} did not start within {self.acquire_timeout_s} s; "
            f"{self._end_of_holder(not_ended)}."
        )

    def _end_of_holder(self, not_ended: str | None) -> str:
        """What a close did to the holder, for an error message: no more than it confirmed."""

        if not_ended is None:
            return "it was cancelled"
        return (
            f"its end was not confirmed ({not_ended}); check it with squeue/sacct "
            f"(record: {self.lease_dir / LEASE_RECORD})"
        )

    def _memory_problem(self, allocated: str) -> str | None:
        have = parse_slurm_memory(allocated)
        need = parse_slurm_memory(self.step_memory)
        if have is None:
            return (
                f"Slurm did not report the memory of the holder job {self.job_id}, so "
                f"step_memory={self.step_memory} cannot be checked"
            )
        if need is not None and need > have:
            return (
                f"step_memory={self.step_memory} exceeds the {allocated} allocated to the "
                f"holder job {self.job_id}"
            )
        return None

    async def _check_holder(self, prepared: Any) -> None:
        """The holder still runs and has time left for the solve's own limit."""

        assert self.job_id is not None
        deadline = time.monotonic() + self.accounting_timeout_s
        info = await self.backend.query_job(self.job_id, deadline=deadline)
        while not info.known and self.backend.left(deadline) is not None:
            await self.backend.sleep_until(deadline, self.backend.poll_interval)
            info = await self.backend.query_job(self.job_id, deadline=deadline)
        if not info.known:
            await self._close_job(
                graceful=False,
                reason="holder state unknown before a solve",
                final=LeaseState.LOST,
                budget=self.step_cancel_timeout_s,
            )
            raise AllocationLostError(f"The state of the holder job {self.job_id} is unknown.")
        if not info.state.startswith("RUNNING"):
            await self._close_job(
                graceful=False,
                reason=f"holder {info.state}",
                final=LeaseState.LOST,
                budget=self.step_cancel_timeout_s,
            )
            raise AllocationLostError(f"The holder job {self.job_id} is {info.state}.")
        left = info.time_left_seconds()
        need = parse_slurm_duration(prepared.exec_profile.walltime or "")
        if left is not None and need is not None and left < need + WALLTIME_MARGIN_S:
            raise AllocationExpiringError(
                f"The holder job {self.job_id} has {left} s left; the solve may take "
                f"{prepared.exec_profile.walltime} (+{WALLTIME_MARGIN_S} s). No step was started."
            )

    # ---- one step -----------------------------------------------------------------------

    async def _run_step(
        self, prepared: Any, timeout_seconds: float | None, metrics_artifact_key: str
    ) -> SlurmRunResult:
        assert self.job_id is not None
        with self._lock:  # a unique name: the step's accounting record is found by it
            self._seq += 1
            step_name = f"{self.job_name}-{self._seq}"
        try:
            outcome = await self.backend.run_step(
                job_id=self.job_id,
                step_name=step_name,
                work_dir=prepared.work_dir,
                exec_profile=prepared.exec_profile,
                executable=prepared.req.executable,
                memory=self.step_memory,
                timeout_seconds=timeout_seconds,
                accounting_timeout=self.accounting_timeout_s,
                cancel_timeout=self.step_cancel_timeout_s,
                before_launch=self._admit_step,
            )
        except StepCancelUnconfirmed as exc:
            # The step alone could not be stopped for sure, or had not started yet (no step
            # id while srun waited for resources): end the whole job, and with it the steps
            # of the other solves.
            await self._close_job(
                graceful=False,
                reason=str(exc),
                final=LeaseState.LOST,
                budget=self.step_cancel_timeout_s,
            )
            if isinstance(exc.__context__, asyncio.CancelledError):
                raise asyncio.CancelledError() from exc
            raise TimeoutError(f"{step_name}: {exc}; the allocation was closed") from exc
        self._record_step(outcome)
        if self.state in _ENDED:
            raise AllocationLostError(
                f"The allocation was closed while step {outcome.step_id} ran ({outcome.state})."
            )
        if not outcome.confirmed:
            await self._close_job(
                graceful=False,
                reason=f"end of step {outcome.step_id} not confirmed",
                final=LeaseState.LOST,
                budget=self.step_cancel_timeout_s,
            )
        elif outcome.exit_status != 0:
            lost = await self._holder_lost_after(outcome)
            if lost is not None:
                await self._close_job(
                    graceful=False,
                    reason=f"holder {lost} during a step",
                    final=LeaseState.LOST,
                    budget=self.step_cancel_timeout_s,
                )
                raise AllocationLostError(
                    f"The holder job {self.job_id} {lost} during step "
                    f"{outcome.step_id} ({outcome.state} {outcome.exit_code})."
                )
        return await self._result(prepared, outcome, metrics_artifact_key)

    def _admit_step(self) -> None:
        """The one place that decides whether a step may start; the backend calls it right
        before ``srun``, after every Slurm query of the solve.

        A close sets CLOSING under the same lock before its first Slurm call. So a step is
        either admitted before the close begins, and the close then cancels it with the job,
        or not started: an answer that Slurm gave before the close (RUNNING) cannot start one.
        """

        with self._lock:
            if self._closed or self.state is not LeaseState.RUNNING:
                raise AllocationLostError(
                    f"The allocation is {self.state.value}; no step was started."
                )

    async def _holder_lost_after(self, outcome: StepOutcome) -> str | None:
        """After a failed step: None if the holder still runs with time left, so that the
        solver alone failed; otherwise how the holder was lost.

        A step that a job's time limit or cancel stops ends at once, while the job itself may
        still show RUNNING with no time left, or COMPLETING, for a while. So the holder is
        asked again until it shows RUNNING with time left, or an end, within
        ``accounting_timeout_s``; anything else counts as lost.
        """

        assert self.job_id is not None
        deadline = time.monotonic() + self.accounting_timeout_s
        last = None  # the last answer Slurm gave
        while self.backend.left(deadline) is not None:
            info = await self.backend.query_job(self.job_id, deadline=deadline)
            if info.known:
                last = info
                left = info.time_left_seconds()
                if info.terminal:
                    return f"ended ({info.state})"
                if info.state.startswith("RUNNING") and (left is None or left > 0):
                    return None
            await self.backend.sleep_until(deadline, self.backend.poll_interval)
        if last is None:
            return "state unknown"
        if last.state.startswith("RUNNING"):
            return "out of time"
        return f"is {last.state}"

    def _record_step(self, outcome: StepOutcome) -> None:
        entry = {
            "step_id": outcome.step_id,
            "state": outcome.state,
            "exit_code": outcome.exit_code,
            "srun_rc": outcome.srun_rc,
            "exit_status": outcome.exit_status,
            "confirmed": outcome.confirmed,
            "srun_seconds": round(outcome.srun_seconds, 2),
            "accounting_wait_seconds": round(outcome.accounting_wait_seconds, 2),
        }
        with self._lock:
            self.steps.append(entry)
        self._event("step ended", **entry)

    async def _result(
        self, prepared: Any, outcome: StepOutcome, metrics_artifact_key: str
    ) -> SlurmRunResult:
        logger = _logger()
        stdout_file = prepared.work_dir / "output.out"
        stderr_file = prepared.work_dir / "output.err"
        if stdout_file.exists() and (text := stdout_file.read_text(errors="replace")):
            logger.info(truncate_log(text))
        stderr = stderr_file.read_text(errors="replace") if stderr_file.exists() else ""
        log_job_stderr(logger, stderr, failed=outcome.exit_status != 0, truncate=truncate_log)
        job_status = {
            "JobID": outcome.step_id,
            "State": outcome.state,
            "ExitCode": outcome.exit_code,
            "Elapsed": outcome.elapsed,
            "NodeList": outcome.node_list,
            "AllocationJobID": self.job_id,
            "SrunExitCode": outcome.srun_rc,
            "SrunSeconds": round(outcome.srun_seconds, 2),
            "AccountingWaitSeconds": round(outcome.accounting_wait_seconds, 2),
            "Confirmed": outcome.confirmed,
        }
        await self._artifact(
            metrics_artifact_key,
            {
                "job_id": outcome.step_id,
                "allocation_job_id": self.job_id,
                "state": outcome.state,
                "exit_code": outcome.exit_code,
                "srun_exit_code": outcome.srun_rc,
                "exit_status": outcome.exit_status,
                "srun_seconds": round(outcome.srun_seconds, 2),
                "accounting_wait_seconds": round(outcome.accounting_wait_seconds, 2),
                "node_list": outcome.node_list,
                "stdout_file": str(stdout_file) if stdout_file.exists() else None,
                "stderr_file": str(stderr_file) if stderr_file.exists() else None,
            },
        )
        return SlurmRunResult(
            job_id=outcome.step_id,
            exit_status=outcome.exit_status,
            state=outcome.state,
            job_status=job_status,
        )

    # ---- closing ------------------------------------------------------------------------

    async def close(self, *, failed: bool) -> None:
        """Release the holder (``failed=False``) or cancel it at once (``failed=True``)."""

        try:
            with self._lock:
                if self.state is LeaseState.IDLE:
                    self.state = LeaseState.RELEASED
                    self._closed = True
                nothing_to_do = self._closed
            if not nothing_to_do:
                if failed:
                    await self._close_job(
                        graceful=False,
                        reason="the flow failed or was cancelled",
                        final=LeaseState.RELEASED,
                        budget=self.cancel_budget_s,
                    )
                else:
                    await self._close_job(
                        graceful=True,
                        reason="released",
                        final=LeaseState.RELEASED,
                        budget=self.release_timeout_s + self.step_cancel_timeout_s,
                    )
        finally:
            self._stop_heartbeat()
        await self._summary_artifact()

    async def _close_job(
        self,
        *,
        graceful: bool,
        reason: str,
        final: LeaseState,
        budget: float,
        force: bool = False,
    ) -> str | None:
        """End the holder job and confirm its end within ``budget`` seconds, Slurm command
        waits included. The one place where the lease ends its job.

        Returns None if the end was confirmed, otherwise what was not (as in ``unconfirmed``
        of ``lease.json``). A lease that is already closed returns what its close found.

        ``graceful`` first writes the stop file and waits up to ``release_timeout_s`` for the
        holder to end by itself; otherwise, or if that fails, the job is cancelled at once. A
        job whose id is not known yet is looked up by its unique name, and an id that sbatch
        returned meanwhile is cancelled too. Slurm comes first; the
        stop file, the record and the heartbeat are handled so that a failure of one of them
        never skips the cancel. ``force`` closes again a lease that another thread closed
        (a job id that sbatch returned late).

        One close runs at a time. A close that finds another one running waits for it to end,
        within its own ``budget``; then, unless ``force``, it returns what that close found. If
        the budget ends first, it returns at once that the end is not confirmed, and leaves the
        record to the close that runs (``lease.json`` already holds any job id).
        """

        deadline = time.monotonic() + budget
        while True:
            with self._lock:
                running = self._close_running
                if running is None:
                    if self._closed and not force:
                        return self._end_unconfirmed
                    running = self._close_running = threading.Event()
                    was = self.state
                    self.state = LeaseState.CLOSING
                    job_id = self.job_id
                    break
            if not await _wait_event(running, deadline=deadline):
                what = f"{self.job_id or self.job_name}:another close still running"
                _logger().error(
                    f"Allocation {self.lease_id}: {reason}; the end of the holder was not "
                    f"confirmed within {budget} s while another close ran; check with "
                    f"squeue/sacct (record: {self.lease_dir / LEASE_RECORD})"
                )
                return what
        # Only a running holder reads its stop file: one still queued is cancelled at once,
        # rather than after release_timeout_s.
        graceful = graceful and was is LeaseState.RUNNING
        ended: dict[str, str] = {}
        unconfirmed: list[str] = []
        cancelled: list[str] = []
        name_only = False
        finished = False
        try:
            if graceful and job_id and self._touch_stop():
                release_deadline = min(deadline, time.monotonic() + self.release_timeout_s)
                info = await self.backend.wait_job_end(job_id, deadline=release_deadline)
                if info.terminal:
                    ended[job_id] = info.state
            if job_id not in ended:
                if job_id:
                    ids: list[str] | None = [job_id]
                else:
                    ids = await self.backend.find_jobs(self.job_name, deadline=deadline)
                    with self._lock:  # sbatch may have answered during the lookup
                        late_id = self.job_id
                    if late_id and late_id not in (ids or []):
                        # The close for that id may give up waiting for this one, so this
                        # one cancels it, within its own budget.
                        ids = [*(ids or []), late_id]
                for jid in ids or []:
                    if await self.backend.cancel(jid, deadline=deadline):
                        cancelled.append(jid)
                self._touch_stop()  # in case scancel did not get through
                for jid in ids or []:
                    info = await self.backend.wait_job_end(jid, deadline=deadline)
                    if info.terminal:
                        ended[jid] = info.state
                    else:
                        unconfirmed.append(f"{jid}:{info.state}")
                # No job id and no job listed: sbatch may still answer, or squeue failed.
                name_only = not ids and (ids is None or was is LeaseState.SUBMITTING)
            finished = True
        finally:
            try:
                self._stop_heartbeat()
                what = ",".join(unconfirmed) if unconfirmed else None
                if what is None and not finished and job_id not in ended:
                    what = f"{job_id or self.job_name}:close interrupted"
                not_ended = what or (
                    f"job id not known, job name {self.job_name}" if name_only else None
                )
                with self._lock:
                    self.state = final
                    self._closed = True
                    self._end_unconfirmed = not_ended
                self._event(
                    "closed",
                    reason=reason,
                    graceful=graceful,
                    final=final.value,
                    cancelled=cancelled,
                    ended=ended,
                )
                if not_ended is not None:
                    self._mark_unconfirmed(
                        f"{reason}; end not confirmed" if what else f"{reason}; job id not known",
                        what,
                    )
                    _logger().error(
                        f"Allocation {self.lease_id}: end of {what or self.job_name} not "
                        f"confirmed; check with squeue/sacct (record: "
                        f"{self.lease_dir / LEASE_RECORD})"
                    )
            finally:
                # Only now may the next close run: this one's final state is in the record.
                with self._lock:
                    self._close_running = None
                running.set()
        return not_ended

    def _touch_stop(self) -> bool:
        try:
            (self.lease_dir / STOP_FILE).touch()
        except OSError as exc:
            _logger().warning(f"Allocation {self.lease_id}: stop file not written: {exc}")
            return False
        return True

    # ---- record, heartbeat, artifacts ---------------------------------------------------

    def _event(self, event: str, *, strict: bool = False, **detail: Any) -> None:
        if not self._record:
            return
        with self._lock:
            self._record["state"] = self.state.value
            self._record["job_id"] = self.job_id
            self._record["events"].append({"time": _now(), "event": event, **detail})
        self._write_record(strict=strict)

    def _mark_unconfirmed(self, reason: str, job_ids: str | None) -> None:
        with self._lock:
            self._record["unconfirmed"] = {
                "time": _now(),
                "reason": reason,
                "job_ids": job_ids,
                "job_name": self.job_name,
            }
        self._event("unconfirmed", reason=reason)

    def _write_record(self, *, strict: bool = False) -> None:
        """Write lease.json. One write at a time: the snapshot is taken under the write lock,
        so a later write always holds the later state. Best effort unless ``strict``."""

        with self._record_lock:
            with self._lock:
                self._revision += 1
                self._record["revision"] = self._revision
                text = json.dumps(self._record, indent=1, default=str)
            try:
                _write_text_atomic(self.lease_dir / LEASE_RECORD, text)
            except OSError as exc:
                if strict:
                    raise
                if not self._record_write_failed:
                    _logger().warning(
                        f"Allocation {self.lease_id}: {self.lease_dir / LEASE_RECORD} not "
                        f"written ({exc}); the lease goes on without it"
                    )
                self._record_write_failed = True

    def _start_heartbeat(self) -> None:
        path = self.lease_dir / HEARTBEAT_FILE
        stop = self._heartbeat_stop

        def beat() -> None:
            n = 0
            while not stop.is_set():
                n += 1
                try:
                    _write_text_atomic(path, f"{n}\n")
                except OSError:
                    pass
                stop.wait(self.heartbeat_interval_s)

        self._heartbeat = threading.Thread(
            target=beat, name=f"lease-heartbeat-{self.lease_id}", daemon=True
        )
        self._heartbeat.start()

    def _stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()

    async def _artifact(self, key: str, row: dict[str, Any]) -> None:
        try:
            await create_table_artifact_within(key, row, timeout=self.artifact_timeout_s)
        except Exception as exc:  # the artifact is a record, not a result
            _logger().warning(f"Allocation {self.lease_id}: artifact {key} not created: {exc}")

    async def _summary_artifact(self) -> None:
        if not self._record:
            return
        held = (time.monotonic() - self._started_at) if self._started_at else 0.0
        await self._artifact(
            "hpc-allocation",
            {
                "lease_id": self.lease_id,
                "job_id": self.job_id,
                "state": self.state.value,
                "queue_wait_seconds": self._record.get("queue_wait_seconds"),
                "held_seconds": round(held, 1),
                "steps": len(self.steps),
                "srun_seconds": round(sum(s["srun_seconds"] for s in self.steps), 2),
                "accounting_wait_seconds": round(
                    sum(s["accounting_wait_seconds"] for s in self.steps), 2
                ),
                "unconfirmed": json.dumps(self._record.get("unconfirmed")),
                "record": str(self.lease_dir / LEASE_RECORD),
            },
        )


def _sbatch_rejected(exc: SubmitError) -> bool:
    """Whether sbatch answered with an error (the job was not accepted), as opposed to no
    answer (a timeout, or sbatch could not be run) after which Slurm may have the job."""

    text = []
    current: BaseException | None = exc
    while current is not None:
        text.append(str(current))
        current = current.__cause__
    joined = "\n".join(text).lower()
    return "rc=" in joined and "timed out" not in joined


def _run_sync(make_coro: Any) -> Any:
    """Run a coroutine to the end from synchronous code, also when a loop is running here."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make_coro())
    result: dict[str, Any] = {}
    context = contextvars.copy_context()  # the Prefect run context, for logs and artifacts

    def target() -> None:
        try:
            result["value"] = context.run(asyncio.run, make_coro())
        except BaseException as exc:  # re-raised in the caller's thread
            result["error"] = exc

    thread = threading.Thread(target=target, name="lease-close")
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result.get("value")
