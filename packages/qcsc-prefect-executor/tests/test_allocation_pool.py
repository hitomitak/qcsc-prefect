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
    AllocationExpiringError,
    AllocationLostError,
    HPCAllocation,
    HPCAllocationPool,
    LeaseState,
    current_allocation,
    hpc_allocation,
)
from qcsc_prefect_executor.allocation import pool as pool_mod
from test_allocation_lease import (  # noqa: F401  (artifacts: an autouse fixture)
    FakeSlurm,
    _solve_and_keep,
    _wait_for,
    artifacts,
    closings,
    lease_params,
    prepared,
)


def make_pool(
    tmp_path: Path, slurm: FakeSlurm, holders: int = 2, solves_per_holder: int = 1, **kw
) -> HPCAllocationPool:
    return HPCAllocationPool(
        holders=holders, solves_per_holder=solves_per_holder, **lease_params(tmp_path, slurm, **kw)
    )


def queued(pool: HPCAllocationPool) -> None:
    """Both holders submitted and waiting in the queue."""

    _wait_for(lambda: all(lease.state is LeaseState.PENDING for lease in pool.leases))


def until_released(n: int) -> list[dict]:
    """Plans of n steps that run until their event is set."""

    return [{"until": threading.Event()} for _ in range(n)]


def steps_on(slurm: FakeSlurm, job_id: str) -> int:
    """Steps launched (srun) on the holder job ``job_id``."""

    return sum(1 for proc in slurm.procs.values() if proc.job == job_id)


def short_of_time(slurm: FakeSlurm, job_id: str) -> None:
    """The holder has 10 min left, and the solves of ``prepared`` may take 20 (+1)."""

    slurm.jobs[job_id]["elapsed"] = "00:50:00"
    # A solve that kept choosing this holder would fail here instead of hanging the test.
    slurm.query_limit = slurm.count("scontrol") + 50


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
        assert b.state is LeaseState.PENDING
        assert (pool._ready, pool._solves) == ([True, False], [1, 0])

        slurm.start(b.job_id)  # B starts while A is busy: the next solve takes B
        _wait_for(lambda: len(slurm.procs) == 2)
        assert f"{b.job_id}.0" in slurm.procs and pool._solves == [1, 1]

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


def test_each_holder_runs_up_to_solves_per_holder_at_once(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    slurm.plans = until_released(5)
    pool = make_pool(tmp_path, slurm, solves_per_holder=2, holder_gpus=2)
    outcomes: dict = {}

    with pool:
        threads = [
            _solve_and_keep(pool, prepared(tmp_path, f"job{i}"), outcomes, f"job{i}")
            for i in range(4)
        ]
        queued(pool)
        a, b = pool.leases
        slurm.start(a.job_id)  # A runs: two solves at once on it, without waiting for B
        _wait_for(lambda: len(slurm.procs) == 2)
        assert {proc.job for proc in slurm.procs.values()} == {a.job_id}
        assert pool._solves == [2, 0] and slurm.peak == {a.job_id: 2}

        slurm.start(b.job_id)  # B runs: two more, four in all
        _wait_for(lambda: len(slurm.procs) == 4)
        assert pool._solves == [2, 2] and slurm.peak == {a.job_id: 2, b.job_id: 2}

        fifth_waits = threading.Event()  # every place is taken: only the fifth can wait now
        real_wait = pool_mod._wait_event

        async def wait(event, **kwargs):
            fifth_waits.set()
            return await real_wait(event, **kwargs)

        monkeypatch.setattr(pool_mod, "_wait_event", wait)
        threads.append(_solve_and_keep(pool, prepared(tmp_path, "job4"), outcomes, "job4"))
        assert fifth_waits.wait(5)  # it waits in the pool for a place
        assert len(slurm.procs) == 4 and outcomes == {}

        slurm.procs[f"{b.job_id}.0"].plan["until"].set()  # one place on B is free again
        _wait_for(lambda: len(slurm.procs) == 5)
        assert f"{b.job_id}.2" in slurm.procs and pool._solves == [2, 2]
        for proc in list(slurm.procs.values()):
            proc.plan["until"].set()
        for thread in threads:
            thread.join(10)

    assert all(o.exit_status == 0 for o in outcomes.values()) and len(outcomes) == 5, outcomes
    assert slurm.peak == {a.job_id: 2, b.job_id: 2}  # never more than two on a holder
    assert pool._solves == [0, 0] and pool._work_dirs == set()
    assert all(lease.state is LeaseState.RELEASED for lease in pool.leases)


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
            assert (pool._ready, pool._solves) == ([True, False], [1, 0])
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


def test_a_flow_that_ends_at_the_first_failure_cancels_the_solve_still_running(tmp_path):
    # As UHF-SQD's trial does: PrefectFutureList.result() raises the first walker's error at
    # once, so the flow leaves the pool while a solve still runs on A.
    slurm = FakeSlurm()
    slurm.start_jobs = False
    gate = threading.Event()
    slurm.submit_plan = {2: {"gate": gate, "fail": True}}
    slurm.plans = until_released(1)
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pytest.raises(AllocationLostError, match="could not be submitted"):
        with pool:
            first = _solve_and_keep(pool, prepared(tmp_path, "job0"), outcomes, "job0")
            _wait_for(lambda: slurm.count("sbatch") == 2 and slurm.jobs)
            a = next(lease for lease in pool.leases if lease.job_id)
            slurm.start(a.job_id)
            _wait_for(lambda: len(slurm.procs) == 1)  # job0 runs on A
            waiting = _solve_and_keep(pool, prepared(tmp_path, "job1"), outcomes, "job1")
            gate.set()  # B is rejected
            waiting.join(10)
            raise outcomes["job1"]  # the first failure ends the flow
    first.join(10)

    assert isinstance(outcomes["job0"], AllocationLostError)  # cancelled with its holder
    assert slurm.jobs[a.job_id]["state"].startswith("CANCELLED")
    assert slurm.procs[f"{a.job_id}.0"].returncode == 143
    assert a.state is LeaseState.RELEASED
    # job0 took a place on A and ended with an error: the place and its work_dir came back.
    assert pool._solves == [0, 0] and pool._work_dirs == set()


class SpyLock:
    """The pool's lock, and whether a thread ever had to wait for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.contended = threading.Event()

    def __enter__(self) -> SpyLock:
        if not self._lock.acquire(blocking=False):
            self.contended.set()
            self._lock.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.release()


def test_a_close_waits_until_the_acquire_threads_have_started(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    pool = make_pool(tmp_path, slurm)
    pool._lock = SpyLock()
    about_to_start, go = threading.Event(), threading.Event()
    real_start = threading.Thread.start

    def start(thread):
        if thread.name.startswith("pool-acquire-"):
            about_to_start.set()
            go.wait(10)
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    outcomes: dict = {}
    errors: list[BaseException] = []

    def close():
        try:
            asyncio.run(pool.close(failed=True))
        except BaseException as exc:
            errors.append(exc)

    solve = _solve_and_keep(pool, prepared(tmp_path, "job0"), outcomes, "job0")
    assert about_to_start.wait(5)  # the first acquire thread is not started yet
    closer = threading.Thread(target=close)
    closer.start()
    assert pool._lock.contended.wait(5)  # the close waits: the start is under the lock
    go.set()
    closer.join(10)
    solve.join(10)

    assert errors == []  # no join of a thread that was not started
    assert len(pool._threads) == 2 and not any(t.is_alive() for t in pool._threads)
    assert isinstance(outcomes["job0"], AllocationLostError)


def test_a_queue_timeout_is_told_to_the_waiting_solve_in_one_sentence(tmp_path):
    # The lease's message ends with a period ("...; it was cancelled."); the pool's goes on.
    slurm = FakeSlurm()
    slurm.start_jobs = False  # neither holder starts
    pool = make_pool(tmp_path, slurm, acquire_timeout_s=0.3)

    with pytest.raises(AllocationError, match="could not be acquired"):
        with pool:
            with pytest.raises(AllocationLostError) as lost:
                asyncio.run(pool.run(prepared(tmp_path)))

    message = str(lost.value)
    assert "did not start within 0.3 s; it was cancelled; no step was started." in message
    assert ".;" not in message


def test_a_solve_moves_off_a_holder_short_of_time_before_its_step(tmp_path):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    pool = make_pool(tmp_path, slurm, solves_per_holder=2, holder_gpus=2)
    outcomes: dict = {}

    with pool:
        warm_up = _solve_and_keep(pool, prepared(tmp_path, "warm-up"), outcomes, "warm-up")
        queued(pool)  # the warm-up solve has started the acquires
        a, b = pool.leases
        slurm.start(a.job_id)
        slurm.start(b.job_id)
        warm_up.join(10)
        _wait_for(lambda: all(pool._ready))
        assert outcomes["warm-up"].exit_status == 0
        steps = {lease.job_id: steps_on(slurm, lease.job_id) for lease in pool.leases}
        asked_a = slurm.count("scontrol", a.job_id)
        short_of_time(slurm, a.job_id)

        # A runs with two free places: the solve takes A first, and leaves it for its time only.
        moved = asyncio.run(pool.run(prepared(tmp_path, "moved")))

        assert moved.exit_status == 0 and moved.job_id.startswith(b.job_id + ".")
        assert slurm.count("scontrol", a.job_id) > asked_a  # A's time was looked at
        assert steps_on(slurm, a.job_id) == steps[a.job_id]  # no srun on A
        assert steps_on(slurm, b.job_id) == steps[b.job_id] + 1  # one srun on B
        assert pool._solves == [0, 0] and pool._work_dirs == set()

        # The judgement was that solve's own: a solve that fits in A's 10 minutes runs on A.
        fits = asyncio.run(pool.run(prepared(tmp_path, "fits", profile={"walltime": "00:05:00"})))
        assert fits.exit_status == 0 and fits.job_id.startswith(a.job_id + ".")

    assert all(lease.state is LeaseState.RELEASED for lease in pool.leases)


@pytest.mark.parametrize("other", ["queued", "full"])
def test_a_solve_short_of_time_raises_at_once_when_no_other_holder_has_room(tmp_path, other):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    slurm.plans = until_released(1) if other == "full" else []
    pool = make_pool(tmp_path, slurm)  # one place on each holder
    outcomes: dict = {}

    with pool:
        first = _solve_and_keep(pool, prepared(tmp_path, "first"), outcomes, "first")
        queued(pool)  # the first solve has started the acquires
        a, b = pool.leases
        if other == "queued":  # the first solve ran on A and ended; B stays in the queue
            slurm.start(a.job_id)
            first.join(10)
        else:  # the first solve holds B's one place; then A runs
            slurm.start(b.job_id)
            _wait_for(lambda: len(slurm.procs) == 1)
            slurm.start(a.job_id)
            _wait_for(lambda: pool._ready[0])
        steps_a = steps_on(slurm, a.job_id)
        short_of_time(slurm, a.job_id)

        with pytest.raises(AllocationExpiringError, match="No step was started"):
            # At most 5 s: a solve that waited for a place would end in a TimeoutError.
            asyncio.run(asyncio.wait_for(pool.run(prepared(tmp_path, "short")), 5))

        assert steps_on(slurm, a.job_id) == steps_a  # no srun on A
        if other == "full":  # nothing of the short solve is left; the first one's still is
            assert pool._solves == [0, 1] and pool._work_dirs == {tmp_path / "first"}
            slurm.procs[f"{b.job_id}.0"].plan["until"].set()
            first.join(10)
        else:
            assert pool._solves == [0, 0] and pool._work_dirs == set()

    assert outcomes["first"].exit_status == 0
    assert pool._solves == [0, 0] and pool._work_dirs == set()


def test_solves_in_one_work_dir_do_not_run_at_once_on_two_holders(tmp_path):
    slurm = FakeSlurm()  # both holders start at once
    slurm.plans = until_released(1)
    pool = make_pool(tmp_path, slurm)
    outcomes: dict = {}

    with pool:
        first = _solve_and_keep(pool, prepared(tmp_path, "job0"), outcomes, "first")
        _wait_for(lambda: len(slurm.procs) == 1)
        _wait_for(lambda: all(pool._ready) and 0 in pool._solves)  # the other holder is free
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


def test_hpc_allocation_opens_one_lease_or_a_pool_by_the_number_of_holders(tmp_path):
    slurm = FakeSlurm()
    with hpc_allocation(**lease_params(tmp_path, slurm)) as one:
        assert type(one) is HPCAllocation and current_allocation() is one
    with hpc_allocation(holders=2, **lease_params(tmp_path, slurm)) as pool:
        assert type(pool) is HPCAllocationPool and current_allocation() is pool
        assert len(pool.leases) == 2
    assert current_allocation() is None
    with hpc_allocation(
        holders=2, solves_per_holder=2, **lease_params(tmp_path, slurm, holder_gpus=2)
    ) as pool:
        assert pool.solves_per_holder == 2
    with pytest.raises(AllocationConfigError, match="holder_gpus of at least 2"):
        with hpc_allocation(holders=2, solves_per_holder=2, **lease_params(tmp_path, slurm)):
            pass
    with pytest.raises(AllocationConfigError, match="applies to holders > 1"):
        with hpc_allocation(solves_per_holder=2, **lease_params(tmp_path, slurm, holder_gpus=2)):
            pass
    assert slurm.calls == []  # nothing was submitted: no solve came


def test_pool_arguments_are_checked(tmp_path):
    slurm = FakeSlurm()
    with pytest.raises(AllocationConfigError, match="holders must be at least 1"):
        make_pool(tmp_path, slurm, holders=0)
    with pytest.raises(AllocationConfigError, match="solves_per_holder must be at least 1"):
        make_pool(tmp_path, slurm, solves_per_holder=0)
    with pytest.raises(AllocationConfigError, match="holder_gpus of at least 2"):
        make_pool(tmp_path, slurm, solves_per_holder=2, holder_gpus=1)
    assert make_pool(tmp_path, slurm).solves_per_holder == 1  # #101's pool, by default
