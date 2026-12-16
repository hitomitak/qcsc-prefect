"""A pool of allocation leases: the solves of a flow run on whichever holder is free.

Opt-in, as ``hpc_allocation``. ``hpc_allocation_pool(holders=2, ...)`` opens ``holders`` leases
(:class:`~qcsc_prefect_executor.allocation.lease.HPCAllocation`) with the same settings, one
holder job each, and lends their holders to the solves of the lease's block pair:

- the first solve starts the acquire of every holder, each in a thread of its own; no solve
  acquires. A holder serves solves as soon as it runs, without waiting for the others;
- a holder runs one solve at a time. A solve takes a free holder and its ``work_dir`` together
  under the pool's lock, runs with ``HPCAllocation.run()`` on that holder, and gives both back;
- when the acquire of a holder fails, the solves that wait, and those that come later, raise
  ``AllocationLostError``; if no solve was left to learn it, the end of the ``with`` block
  raises ``AllocationError``. A solve running on another holder goes on while the flow does;
  a flow that ends at the first failure (UHF-SQD's trial does) cancels it with its holder;
- at the end of the block, every lease is closed with ``HPCAllocation.close()``, together. A
  holder still in the queue is cancelled, and the acquire that this stops is not a failure.

The pool tracks only whether each holder is starting, free or busy; each lease keeps its own
holder, record, heartbeat and close. Scope: Slurm, one GPU per holder and per solve, a fixed
number of holders.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import threading
from collections.abc import Iterator
from contextvars import Token
from enum import Enum
from pathlib import Path
from typing import Any

from qcsc_prefect_executor.allocation.lease import (
    _CURRENT,
    _ENDED,
    AllocationConfigError,
    AllocationError,
    AllocationLostError,
    HPCAllocation,
    LeaseState,
    _check_running_retries,
    _logger,
    _run_sync,
    _wait_event,
)
from qcsc_prefect_executor.slurm.run import SlurmRunResult


class Slot(str, Enum):
    STARTING = "STARTING"  # its acquire runs
    FREE = "FREE"
    BUSY = "BUSY"


@contextlib.contextmanager
def hpc_allocation_pool(*, holders: int, **kwargs: Any) -> Iterator[HPCAllocationPool]:
    """Open an :class:`HPCAllocationPool` of ``holders`` holders for the ``with`` block."""

    with HPCAllocationPool(holders=holders, **kwargs) as pool:
        yield pool


class HPCAllocationPool:
    """``holders`` holder jobs of the same settings, lent to the solves of one block pair. Use
    as ``with`` or ``async with``, as :class:`HPCAllocation`.

    Args:
        holders: Number of holder jobs.
        **kwargs: The arguments of :class:`HPCAllocation`, the same for every holder.
            ``holder_gpus`` must be unset or 1: a holder of the pool runs one solve at a time.
    """

    def __init__(self, *, holders: int, **kwargs: Any) -> None:
        if holders < 1:
            raise AllocationConfigError(f"holders must be at least 1: {holders!r}")
        if kwargs.get("holder_gpus") not in (None, 1):
            raise AllocationConfigError(
                "a holder of a pool runs one solve at a time: holder_gpus must be unset or 1, "
                f"not {kwargs['holder_gpus']!r}"
            )
        self.leases = [HPCAllocation(**kwargs) for _ in range(holders)]
        self._lock = threading.Lock()  # every field below; held briefly
        self._slots = [Slot.STARTING] * holders
        self._work_dirs: set[Path] = set()  # of the solves that hold a holder
        self._failure: str | None = None  # the first failed acquire, unless the pool closed
        self._closing = False
        self._started = False
        self._threads: list[threading.Thread] = []
        self._changed = threading.Event()  # replaced, then set, at every change of the above
        self._token: Token | None = None

    # ---- context ------------------------------------------------------------------------

    def __enter__(self) -> HPCAllocationPool:
        self._token = _CURRENT.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            _run_sync(lambda: self.close(failed=exc_type is not None))
        finally:
            self._reset_context()
        self._raise_failure(exc_type)
        return False

    async def __aenter__(self) -> HPCAllocationPool:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        try:
            await self.close(failed=exc_type is not None)
        finally:
            self._reset_context()
        self._raise_failure(exc_type)
        return False

    def _reset_context(self) -> None:
        if self._token is not None:
            _CURRENT.reset(self._token)
            self._token = None

    def _raise_failure(self, exc_type: Any) -> None:
        """A failed acquire fails the flow, also when no solve was left to raise it; an error
        of the block itself is not hidden."""

        if exc_type is None and self._failure is not None:
            raise AllocationError(f"A holder of the pool could not be acquired: {self._failure}")

    def serves(self, *, hpc_profile_block_name: str, execution_profile_block_name: str) -> bool:
        """Whether solves of this block pair belong to the pool. Others run as before."""

        return self.leases[0].serves(
            hpc_profile_block_name=hpc_profile_block_name,
            execution_profile_block_name=execution_profile_block_name,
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
        """Run one solve on a free holder of the pool; see ``HPCAllocation.run()``."""

        # A solve that no holder could take fails before any sbatch, as with one lease.
        self.leases[0]._validate(prepared, execution_profile_overrides, submit_env)
        _check_running_retries()
        self._start_acquires(prepared)
        work_dir = Path(prepared.work_dir)
        index = await self._take(work_dir)
        try:
            return await self.leases[index].run(
                prepared,
                execution_profile_overrides=execution_profile_overrides,
                submit_env=submit_env,
                timeout_seconds=timeout_seconds,
                metrics_artifact_key=metrics_artifact_key,
            )
        finally:
            self._give_back(index, work_dir)

    def _start_acquires(self, prepared: Any) -> None:
        """At the first solve: acquire every holder, each in a thread and event loop of its
        own, with this context (the Prefect run, for logs and artifacts).

        The threads are started and listed under the lock, as a close sets ``_closing`` and
        takes the list: a close sees only started threads, and none starts after it."""

        with self._lock:
            if self._started or self._closing:
                return
            self._started = True
            for index, lease in enumerate(self.leases):
                context = contextvars.copy_context()
                thread = threading.Thread(
                    target=context.run,
                    args=(asyncio.run, self._acquire_into(index, prepared)),
                    name=f"pool-acquire-{lease.lease_id}",
                )
                thread.start()
                self._threads.append(thread)

    async def _acquire_into(self, index: int, prepared: Any) -> None:
        lease = self.leases[index]
        try:
            await lease.acquire(prepared)
        except BaseException as exc:  # the thread ends here; the pool keeps what happened
            with self._lock:
                record = not self._closing and self._failure is None
                if record:
                    self._failure = (
                        f"holder {index + 1} of {len(self.leases)} ({lease.job_name}): "
                        f"{type(exc).__name__}: {exc}"
                    )
            if record:
                _logger().error(f"Allocation pool: {self._failure}")
        else:
            with self._lock:
                if self._slots[index] is Slot.STARTING:
                    self._slots[index] = Slot.FREE
        finally:
            self._notify()

    async def _take(self, work_dir: Path) -> int:
        """A free, running holder for the solve, with its ``work_dir``, both under the lock;
        waits until one is free, and raises when none can be."""

        while True:
            with self._lock:
                if self._failure is not None:
                    raise AllocationLostError(
                        f"The pool cannot serve the solve: {self._failure}; no step was started."
                    )
                if self._closing:
                    raise AllocationLostError("The pool is closed; no step was started.")
                if work_dir in self._work_dirs:
                    # step.sh, step.id (the cancel of the step) and the output files are there.
                    raise AllocationConfigError(
                        f"Another solve of this pool runs in {work_dir}; each solve that runs "
                        "at the same time needs a work_dir of its own."
                    )
                for index, lease in enumerate(self.leases):
                    if self._slots[index] is Slot.FREE and lease.state is LeaseState.RUNNING:
                        self._slots[index] = Slot.BUSY
                        self._work_dirs.add(work_dir)
                        return index
                if all(lease.state in _ENDED for lease in self.leases):
                    states = ", ".join(lease.state.value for lease in self.leases)
                    raise AllocationLostError(
                        f"No holder of the pool can be used ({states}); no step was started."
                    )
                changed = self._changed
            await _wait_event(changed)

    def _give_back(self, index: int, work_dir: Path) -> None:
        with self._lock:
            if self._slots[index] is Slot.BUSY:
                self._slots[index] = Slot.FREE
            self._work_dirs.discard(work_dir)
        self._notify()

    def _notify(self) -> None:
        """Wake every waiting solve: a new event for the next change, then the old one set, so
        that no change between a look and a wait is missed."""

        with self._lock:
            changed, self._changed = self._changed, threading.Event()
        changed.set()

    # ---- closing ------------------------------------------------------------------------

    async def close(self, *, failed: bool) -> None:
        """Close every lease together (``HPCAllocation.close()``), then let the acquires end."""

        with self._lock:
            self._closing = True  # from now on, an acquire that ends is not a failure
            threads = list(self._threads)  # all started, and no more will be
        self._notify()
        results = await asyncio.gather(
            *(lease.close(failed=failed) for lease in self.leases), return_exceptions=True
        )
        for lease, thread in zip(self.leases, threads):
            # A close ends a waiting acquire within a poll; a late sbatch answer is cancelled
            # by its own close, within sbatch's timeout and a step cancel.
            limit = getattr(lease.backend, "submit_timeout", 120.0) + lease.step_cancel_timeout_s
            await asyncio.to_thread(thread.join, limit)
            if thread.is_alive():
                _logger().error(
                    f"Allocation pool: the acquire of {lease.job_name} did not end within "
                    f"{limit:.0f} s; check its record {lease.lease_dir / 'lease.json'}"
                )
        for result in results:
            if isinstance(result, BaseException):
                raise result
