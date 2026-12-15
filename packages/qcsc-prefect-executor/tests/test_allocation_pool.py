"""A pool of two one-GPU holders against the Slurm stand-in of test_allocation_lease: which
holder serves which solve, and how the pool ends. The tests start the holders and end the
steps themselves (FakeSlurm.start, a step's ``until``), and wait for what happened, never
for a fixed time."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from qcsc_prefect_executor import from_blocks
from qcsc_prefect_executor.allocation import (
    AllocationConfigError,
    AllocationError,
    AllocationLostError,
    HPCAllocationPool,
    LeaseState,
    current_allocation,
)
from qcsc_prefect_executor.allocation.pool import Slot
from test_allocation_lease import (  # noqa: F401  (artifacts: an autouse fixture)
    FakeSlurm,
    _solve_and_keep,
    _wait_for,
    artifacts,
    closings,
    lease_params,
    prepared,
)


def make_pool(tmp_path: Path, slurm: FakeSlurm, holders: int = 2, **kw) -> HPCAllocationPool:
    return HPCAllocationPool(holders=holders, **lease_params(tmp_path, slurm, **kw))


def queued(pool: HPCAllocationPool) -> None:
    """Both holders submitted and waiting in the queue."""

    _wait_for(lambda: all(lease.state is LeaseState.PENDING for lease in pool.leases))


def until_released(n: int) -> list[dict]:
    """Plans of n steps that run until their event is set."""

    return [{"until": threading.Event()} for _ in range(n)]


def test_the_first_holder_to_start_serves_and_the_second_gives_the_next_free_slot(tmp_path):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    slurm.plans = until_released(3)
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pool:
        threads = [
            _solve_and_keep(pool, prepared(tmp_path, f"job{i}"), outcomes, f"job{i}")
            for i in range(3)
        ]
        queued(pool)
        a, b = pool.leases
        slurm.start(a.job_id)  # A starts first: a solve begins on it, without waiting for B
        _wait_for(lambda: len(slurm.procs) == 1)
        assert [proc.job for proc in slurm.procs.values()] == [a.job_id]
        assert b.state is LeaseState.PENDING and pool._slots == [Slot.BUSY, Slot.STARTING]

        slurm.start(b.job_id)  # B starts while A is busy: the next solve takes B
        _wait_for(lambda: len(slurm.procs) == 2)
        assert f"{b.job_id}.0" in slurm.procs and pool._slots == [Slot.BUSY, Slot.BUSY]

        slurm.procs[f"{a.job_id}.0"].plan["until"].set()  # A is free: the last solve takes A
        _wait_for(lambda: len(slurm.procs) == 3)
        assert f"{a.job_id}.1" in slurm.procs
        for proc in list(slurm.procs.values()):
            proc.plan["until"].set()
        for thread in threads:
            thread.join(10)

    assert all(o.exit_status == 0 for o in outcomes.values()), outcomes
    assert slurm.overlaps == []  # no holder ran two steps at once
    assert all(lease.state is LeaseState.RELEASED for lease in pool.leases)
    assert [c["graceful"] for lease in pool.leases for c in closings(lease)] == [True, True]
    assert current_allocation() is None


def test_solves_wait_for_the_free_holder_while_the_other_stays_queued(tmp_path):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    slurm.plans = until_released(3)
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pool:
        threads = [
            _solve_and_keep(pool, prepared(tmp_path, f"job{i}"), outcomes, f"job{i}")
            for i in range(3)
        ]
        queued(pool)
        a, b = pool.leases
        slurm.start(a.job_id)  # B never starts
        for k in range(3):  # one solve at a time on A
            _wait_for(lambda k=k: len(slurm.procs) == k + 1)
            assert pool._slots == [Slot.BUSY, Slot.STARTING]
            slurm.procs[f"{a.job_id}.{k}"].plan["until"].set()
        for thread in threads:
            thread.join(10)

    # A normal end: A is released by its stop file, B is cancelled in the queue, and the
    # acquire that this stops is not a failure.
    assert all(o.exit_status == 0 for o in outcomes.values()), outcomes
    assert slurm.overlaps == []
    assert slurm.jobs[a.job_id]["state"] == "COMPLETED"
    assert slurm.jobs[b.job_id]["state"].startswith("CANCELLED")
    assert [c["graceful"] for c in closings(a)] == [True]
    assert [c["graceful"] for c in closings(b)] == [False]
    assert a.state is LeaseState.RELEASED and b.state is LeaseState.RELEASED
    assert pool._failure is None
    assert not any(thread.is_alive() for thread in pool._threads)


@pytest.mark.parametrize("solves_wait", [True, False], ids=["solves wait", "no solve left"])
def test_a_failed_acquire_fails_the_flow(tmp_path, solves_wait):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    gate = threading.Event()
    slurm.submit_plan = {2: {"gate": gate, "fail": True}}  # the second sbatch: rejected, later
    slurm.plans = until_released(1) if solves_wait else []
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pytest.raises(AllocationError, match="could not be acquired"):
        with pool:
            first = _solve_and_keep(pool, prepared(tmp_path, "job0"), outcomes, "job0")
            _wait_for(lambda: slurm.count("sbatch") == 2 and slurm.jobs)
            a = next(lease for lease in pool.leases if lease.job_id)
            b = next(lease for lease in pool.leases if lease is not a)
            slurm.start(a.job_id)
            if solves_wait:
                _wait_for(lambda: len(slurm.procs) == 1)  # job0 runs on A
                waiting = [
                    _solve_and_keep(pool, prepared(tmp_path, f"job{i}"), outcomes, f"job{i}")
                    for i in (1, 2)
                ]
                gate.set()  # B is rejected: the waiting solves learn it
                for thread in waiting:
                    thread.join(10)
                slurm.procs[f"{a.job_id}.0"].plan["until"].set()
                first.join(10)
            else:
                first.join(10)
                for i in (1, 2):  # every solve done on A before B's acquire fails
                    asyncio.run(pool.run(prepared(tmp_path, f"job{i}")))
                gate.set()
                _wait_for(lambda: pool._failure is not None)

    assert outcomes["job0"].exit_status == 0  # the solve that ran on A finished
    if solves_wait:
        for key in ("job1", "job2"):
            assert isinstance(outcomes[key], AllocationLostError), outcomes[key]
            assert b.job_name in str(outcomes[key])
    assert b.state is LeaseState.FAILED and a.state is LeaseState.RELEASED
    assert slurm.overlaps == []


def test_solves_in_one_work_dir_do_not_run_at_once_on_two_holders(tmp_path):
    slurm = FakeSlurm()  # both holders start at once
    slurm.plans = until_released(1)
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pool:
        first = _solve_and_keep(pool, prepared(tmp_path, "job0"), outcomes, "first")
        _wait_for(lambda: len(slurm.procs) == 1)
        _wait_for(lambda: Slot.FREE in pool._slots)  # the other holder is free
        with pytest.raises(AllocationConfigError, match="work_dir of its own"):
            asyncio.run(pool.run(prepared(tmp_path, "job0")))
        next(iter(slurm.procs.values())).plan["until"].set()
        first.join(10)

    assert outcomes["first"].exit_status == 0 and len(slurm.procs) == 1


def test_a_pool_takes_the_solves_of_its_block_pair(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    pool = make_pool(tmp_path, slurm)

    async def prepared_job(**kwargs):
        return prepared(tmp_path)

    monkeypatch.setattr(from_blocks, "_prepare_job_from_blocks", prepared_job)
    with pool:
        result = asyncio.run(
            from_blocks.run_job_from_blocks(
                command_block_name="cmd",
                execution_profile_block_name=pool.leases[0].execution_profile_block_name,
                hpc_profile_block_name=pool.leases[0].hpc_profile_block_name,
                work_dir=tmp_path / "job1",
            )
        )

    assert result.exit_status == 0 and result.job_status["AllocationJobID"] in slurm.jobs


def test_pool_arguments_are_checked(tmp_path):
    slurm = FakeSlurm()
    with pytest.raises(AllocationConfigError, match="holders must be at least 1"):
        make_pool(tmp_path, slurm, holders=0)
    with pytest.raises(AllocationConfigError, match="holder_gpus must be unset or 1"):
        make_pool(tmp_path, slurm, holder_gpus=2)
