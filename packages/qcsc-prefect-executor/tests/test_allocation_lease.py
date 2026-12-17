"""The allocation lease against a Slurm stand-in: one holder job, solves as its steps, and the
paths that cancel, lose or cannot confirm a job or a step."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from prefect import flow, task
from prefect.task_runners import ThreadPoolTaskRunner
from qcsc_prefect_adapters.slurm.builder import SlurmJobRequest
from qcsc_prefect_adapters.slurm.runtime import (
    UNKNOWN,
    JobInfo,
    SubmitError,
    SubmitResult,
    is_terminal_state,
)
from qcsc_prefect_core.models.execution_profile import ExecutionProfile
from qcsc_prefect_executor import from_blocks
from qcsc_prefect_executor.allocation import (
    AllocationConfigError,
    AllocationError,
    AllocationExpiringError,
    AllocationLostError,
    AllocationTimeoutError,
    HPCAllocation,
    LeaseState,
    current_allocation,
    require_no_retries,
)
from qcsc_prefect_executor.allocation import artifacts as artifacts_mod
from qcsc_prefect_executor.allocation import lease as lease_mod
from qcsc_prefect_executor.allocation.slurm import SlurmLeaseBackend, decide_exit_status

HPC = "hpc-roquo-gpu-sbd-uhf"
EXE = "exec-sbd-uhf-roquo-gpu"


class FakeSlurm:
    """Jobs and steps of a Slurm stand-in, and how its commands answer."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.jobs: dict[str, dict] = {}
        self.steps: dict[str, JobInfo] = {}
        self.procs: dict[str, FakeStep] = {}  # srun of every step launched, by step id
        self.plans: list[dict] = []
        self.next_id = 500
        self.start_jobs = True
        self.submit_fails = False  # sbatch fails, no job
        self.submit_plan: dict[int, dict] = {}  # by sbatch call (1, 2, ...): gate, fail
        self.overlaps: list[str] = []  # a step launched while another step of its job ran
        self.peak: dict[str, int] = {}  # by job: the most steps that ran at once
        self._ids = threading.Lock()  # holders of a pool submit from threads of their own
        self.submit_raises = False  # the job is accepted, but sbatch's answer is lost
        self.submit_gate: threading.Event | None = None  # sbatch has not answered until set
        self.register_before_gate = False  # the job exists while sbatch has not answered
        self.scancel_ends_jobs = True
        self.stop_file_ends_jobs = True
        self.squeue_down = False
        self.scontrol_down = False
        self.submit_hangs = False  # sbatch does not answer within its timeout
        self.delay = 0.0  # seconds every query and scancel takes
        self.started: list[tuple[str, float, float | None]] = []  # command, start, timeout
        self.submitted: dict = {}
        self.launch_env: dict | None = None
        self.time_limit = "01:00:00"  # of every job, unless the job has its own
        self.elapsed = "00:01:00"
        self.query_limit: int | None = None  # scontrol fails beyond this many queries
        self.memory = "400000M"

    async def _slow(self, command: str, timeout: float | None) -> bool:
        """Take ``delay`` seconds, or ``timeout`` if shorter; False if it timed out."""

        self.started.append((command, time.monotonic(), timeout))
        wait = self.delay if timeout is None else min(self.delay, timeout)
        if wait > 0:
            await asyncio.sleep(wait)
        return timeout is None or self.delay <= timeout

    async def submit(self, script, cwd=None, env=None, options=(), timeout=None, **kwargs):
        with self._ids:
            self.calls.append(("sbatch", Path(script).name))
            plan = self.submit_plan.get(self.count("sbatch"), {})
        self.submitted = {"env": env, "options": options, "timeout": timeout}
        if plan.get("gate") is not None:
            await asyncio.to_thread(plan["gate"].wait, 10)
        if self.submit_hangs:
            await asyncio.sleep(timeout or 0)
            raise SubmitError("sbatch failed") from RuntimeError(
                f"Command timed out after {timeout} s: sbatch --parsable"
            )
        if self.submit_fails or plan.get("fail"):
            raise SubmitError("sbatch failed") from RuntimeError(
                "Command failed: sbatch --parsable holder.slurm rc=1\nstderr:\nInvalid account"
            )
        jid = None
        if self.register_before_gate:
            jid = self._register(script, cwd)
        if self.submit_gate is not None:
            await asyncio.to_thread(self.submit_gate.wait, 10)
        jid = jid or self._register(script, cwd)
        if self.submit_raises:
            raise SubmitError("sbatch: answer lost")
        return SubmitResult(job_id=jid, raw_output=jid)

    def _register(self, script, cwd) -> str:
        name = re.search(r"--job-name=(\S+)", Path(script).read_text()).group(1)
        with self._ids:
            jid = str(self.next_id)
            self.next_id += 1
        self.jobs[jid] = {"name": name, "state": "PENDING", "lease_dir": Path(cwd), "exit": "0:0"}
        if self.start_jobs:
            self.jobs[jid]["state"] = "RUNNING"
            (Path(cwd) / "started").write_text(f"{jid} node1 0\n")
        return jid

    def start(self, jid: str) -> None:
        """The queued job ``jid`` starts (with ``start_jobs = False``)."""

        self.jobs[jid]["state"] = "RUNNING"
        (self.jobs[jid]["lease_dir"] / "started").write_text(f"{jid} node1 0\n")

    async def cancel(self, jid, *, timeout=None):
        self.calls.append(("scancel", jid))
        if not await self._slow("scancel", timeout):
            raise RuntimeError("scancel timed out")
        if "." in jid:
            for name, info in list(self.steps.items()):
                if info.job_id == jid and not info.terminal:
                    self.steps[name] = JobInfo(job_id=jid, state="CANCELLED by 1", exit_code="0:15")
            if jid in self.procs:
                self.procs[jid].scancelled()
            return
        if self.scancel_ends_jobs and jid in self.jobs:
            self.jobs[jid]["state"] = "CANCELLED by 1"
            for proc in list(self.procs.values()):  # its steps end, and their srun with them
                if proc.job == jid:
                    proc.scancelled()
            for name, info in list(self.steps.items()):
                if info.job_id.startswith(f"{jid}.") and not info.terminal:
                    self.steps[name] = JobInfo(job_id=info.job_id, state="CANCELLED by 1")

    async def query_job(self, jid, *, timeout=None):
        self.calls.append(("scontrol", jid))
        if self.query_limit is not None and self.count("scontrol") > self.query_limit:
            raise RuntimeError(f"more than {self.query_limit} scontrol queries")
        if not await self._slow("scontrol", timeout):
            return JobInfo(job_id=jid, state=UNKNOWN)
        job = self.jobs.get(jid)
        if self.scontrol_down or job is None:
            return JobInfo(job_id=jid, state=UNKNOWN)
        stopped = self.stop_file_ends_jobs and (job["lease_dir"] / "stop").exists()
        if job["state"] == "RUNNING" and stopped:
            job["state"] = "COMPLETED"
        return JobInfo(
            job_id=jid,
            state=job["state"],
            exit_code=job["exit"],
            elapsed=job.get("elapsed", self.elapsed),
            time_limit=job.get("time_limit", self.time_limit),
            node_list="node1",
            memory=self.memory,
        )

    async def query_step(self, jid, *, step_name, timeout=None):
        return self.steps.get(step_name, JobInfo(job_id=jid, state=UNKNOWN))

    async def find_jobs_by_name(self, name, *, timeout=None):
        self.calls.append(("squeue", name))
        if not await self._slow("squeue", timeout) or self.squeue_down:
            return None
        return [
            j
            for j, d in self.jobs.items()
            if d["name"] == name and not is_terminal_state(d["state"])
        ]

    def launch(self):
        async def start(cmd, stderr_path, env):
            self.launch_env = env
            return FakeStep(self, cmd, self.plans.pop(0) if self.plans else {})

        return start

    def count(self, command: str, arg: str | None = None) -> int:
        return sum(1 for c, a in self.calls if c == command and (arg is None or a == arg))


class FakeStep:
    """srun of one step. The plan: rc, state, exit, seconds, hang, write_id (step.id),
    survives_term (SIGTERM to srun does not end the step), no_accounting, job_ends, and
    until (a threading.Event: the step runs until it is set, or until scancel of the step)."""

    def __init__(self, slurm: FakeSlurm, cmd: list[str], plan: dict) -> None:
        opts = dict(a.split("=", 1) for a in cmd if a.startswith("--") and "=" in a)
        self.job, self.name, self.work = opts["--jobid"], opts["--job-name"], Path(opts["--chdir"])
        self.slurm, self.plan = slurm, plan
        self.returncode: int | None = None
        self.cmd = cmd
        self._scancelled = False
        with _STEP_IDS:  # steps of other solves start in other threads
            mine = [s for s in slurm.steps.values() if s.job_id.startswith(f"{self.job}.")]
            running = [s.job_id for s in mine if s.state == "RUNNING"]
            if running:
                slurm.overlaps.append(f"{self.name} started while {running} ran")
            slurm.peak[self.job] = max(slurm.peak.get(self.job, 0), len(running) + 1)
            n = len(mine)
            self.step_id = f"{self.job}.{n}"
            slurm.steps[self.name] = JobInfo(job_id=self.step_id, state="RUNNING")
            slurm.procs[self.step_id] = self
        if plan.get("write_id", True):
            (self.work / "step.id").write_text(f"{self.step_id}\n")
        self._done = asyncio.Event()
        self._task = asyncio.ensure_future(self._run())

    def scancelled(self) -> None:
        """``scancel <job>.<step>`` from outside: srun ends with the step."""

        self._scancelled = True
        if "until" in self.plan:
            self.plan["until"].set()

    async def _run(self) -> None:
        if self.plan.get("hang"):
            return
        await asyncio.sleep(self.plan.get("seconds", 0))
        if "until" in self.plan:
            await asyncio.to_thread(self.plan["until"].wait, 10)
            if self._scancelled:
                self.returncode = 143
                self._done.set()
                return
        if self.plan.get("job_ends"):
            self.slurm.jobs[self.job]["state"] = "TIMEOUT"
        if not self.plan.get("no_accounting"):
            self.slurm.steps[self.name] = JobInfo(
                job_id=self.step_id,
                state=self.plan.get("state", "COMPLETED"),
                exit_code=self.plan.get("exit", "0:0"),
            )
        self.returncode = self.plan.get("rc", 0)
        self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return self.returncode

    def terminate(self) -> None:
        if self.returncode is None:
            self.returncode = -15
            if not self.plan.get("survives_term"):
                self.slurm.steps[self.name] = JobInfo(
                    job_id=self.step_id, state="CANCELLED by 1", exit_code="0:15"
                )
            if "until" in self.plan:
                self.plan["until"].set()  # no thread left waiting at the end of the loop
            self._done.set()

    kill = terminate


_STEP_IDS = threading.Lock()


def lease_params(tmp_path: Path, slurm: FakeSlurm, **kw) -> dict:
    """The arguments of an HPCAllocation on the Slurm stand-in, with fast polls and timeouts."""

    backend = SlurmLeaseBackend(
        runtime=slurm, poll_interval=0.01, query_timeout=1.0, launch=slurm.launch()
    )
    params = dict(
        hpc_profile_block_name=HPC,
        execution_profile_block_name=EXE,
        work_dir=tmp_path / "leases",
        walltime="01:00:00",
        step_memory="300G",
        acquire_timeout_s=2.0,
        lease_ttl_s=1,
        heartbeat_interval_s=0.1,
        holder_poll_s=1,
        accounting_timeout_s=0.5,
        step_cancel_timeout_s=0.5,
        cancel_budget_s=0.5,
        release_timeout_s=0.5,
        backend=backend,
    )
    params.update(kw)
    return params


def make_lease(tmp_path: Path, slurm: FakeSlurm, **kw) -> HPCAllocation:
    return HPCAllocation(**lease_params(tmp_path, slurm, **kw))


def prepared(
    tmp_path: Path, name: str = "job1", *, profile: dict | None = None, req: dict | None = None
):
    p = dict(
        command_key="sbd",
        num_nodes=1,
        mpiprocs=1,
        ompthreads=36,
        walltime="00:20:00",
        gpus_per_node=1,
        launcher="srun",
        mpi_options=["--mpi=pmix"],
        modules=["cuda/13.2", "nvhpc/26.5"],
        arguments=["--block", "10"],
    )
    p.update(profile or {})
    r = dict(partition="roquo", executable="/opt/sbd/diag-gpu_uhf", account="acct")
    r.update(req or {})
    work = tmp_path / name
    work.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        submission_target=SimpleNamespace(hpc_target="slurm", queue_name="roquo", project="acct"),
        work_dir=work,
        script_filename=None,
        exec_profile=ExecutionProfile(**p),
        req=SlurmJobRequest(**r),
    )


def record(lease: HPCAllocation) -> dict:
    return json.loads((lease.lease_dir / "lease.json").read_text())


def events(lease: HPCAllocation) -> list[str]:
    return [e["event"] for e in record(lease)["events"]]


def closings(lease: HPCAllocation) -> list[dict]:
    """The 'closed' events of the record: why the job was ended, and what was cancelled."""

    return [e for e in record(lease)["events"] if e["event"] == "closed"]


@pytest.fixture(autouse=True)
def artifacts(monkeypatch):
    made = []

    def fake_create_table_artifact(**kwargs):
        made.append(kwargs)

    monkeypatch.setattr("prefect.artifacts.create_table_artifact", fake_create_table_artifact)
    return made


# ---- the normal path ---------------------------------------------------------------------


def test_two_solves_run_as_two_steps_of_one_holder_job(tmp_path, artifacts):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)

    with lease:
        first = asyncio.run(lease.run(prepared(tmp_path, "job1")))
        second = asyncio.run(lease.run(prepared(tmp_path, "job2")))

    assert slurm.count("sbatch") == 1
    assert (first.job_id, first.exit_status, first.state) == ("500.0", 0, "COMPLETED")
    assert (second.job_id, second.exit_status) == ("500.1", 0)
    assert first.job_status["AllocationJobID"] == "500"
    assert {"SrunSeconds", "AccountingWaitSeconds"} <= set(first.job_status)
    # released by the stop file: the holder ended by itself, no scancel
    assert slurm.count("scancel") == 0
    assert (lease.lease_dir / "stop").exists()
    assert lease.state is LeaseState.RELEASED
    rec = record(lease)
    assert rec["job_id"] == "500" and rec["state"] == "RELEASED" and rec["unconfirmed"] is None
    assert rec["job_name"] == lease.job_name and "queue_wait_seconds" in rec
    assert artifacts == []  # no Prefect run here: the record is lease.json


def test_the_holder_takes_the_solver_resources_and_the_steps_take_its_environment(tmp_path):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)
    p = prepared(
        tmp_path,
        profile={"pre_commands": ["unset OPENBLAS_CORETYPE"]},
        req={"extra_directives": ("--reservation=r1",), "memory": "400000M"},
    )

    with lease:
        asyncio.run(lease.run(p))

    holder = (lease.lease_dir / "holder.slurm").read_text()
    for line in (
        "#SBATCH --partition=roquo",
        "#SBATCH --account=acct",
        "#SBATCH --mem=400000M",
        "#SBATCH --nodes=1",
        "#SBATCH --cpus-per-task=36",
        "#SBATCH --gpus-per-node=1",
        "#SBATCH --time=01:00:00",
        "#SBATCH --reservation=r1",
        "#SBATCH --export=NIL",
        "#SBATCH --no-requeue",
        f"#SBATCH --job-name={lease.job_name}",
    ):
        assert line in holder
    assert "module load" not in holder and "OPENBLAS" not in holder
    assert (
        f'"${{QCSC_PREFECT_EXECUTABLE}}" {lease.lease_dir / "holder.sh"} {lease.lease_dir} 1 1'
        in holder
    )
    step = (p.work_dir / "step.sh").read_text()
    assert "module load cuda/13.2" in step and "unset OPENBLAS_CORETYPE" in step


def test_the_heartbeat_advances_while_the_lease_is_open(tmp_path):
    lease = make_lease(tmp_path, FakeSlurm())

    with lease:
        asyncio.run(lease.run(prepared(tmp_path)))
        beat = int((lease.lease_dir / "heartbeat").read_text())
        time.sleep(0.35)
        assert int((lease.lease_dir / "heartbeat").read_text()) > beat


# ---- which solves the lease takes ---------------------------------------------------------


@pytest.fixture
def dispatch(monkeypatch, tmp_path):
    """run_job_from_blocks with the block loading replaced; one-job-per-solve calls recorded."""

    per_solve = []

    async def fake_prepare(**kwargs):
        return prepared(tmp_path, req=kwargs.get("req_override") or {})

    async def fake_run_slurm_job(**kwargs):
        per_solve.append(kwargs)
        return "one job per solve"

    monkeypatch.setattr(from_blocks, "_prepare_job_from_blocks", fake_prepare)
    monkeypatch.setattr(from_blocks, "run_slurm_job", fake_run_slurm_job)

    def call(hpc=HPC, exe=EXE, **kwargs):
        return asyncio.run(
            from_blocks.run_job_from_blocks(
                command_block_name="cmd-sbd",
                execution_profile_block_name=exe,
                hpc_profile_block_name=hpc,
                work_dir=tmp_path / "job",
                script_filename="sbd_solver.slurm",
                **kwargs,
            )
        )

    return call, per_solve


def test_without_a_lease_every_solve_is_its_own_job(dispatch):
    call, per_solve = dispatch

    assert call() == "one job per solve"
    assert len(per_solve) == 1


def test_a_lease_leaves_other_block_pairs_alone(dispatch, tmp_path):
    call, per_solve = dispatch
    slurm = FakeSlurm()

    with make_lease(tmp_path, slurm):
        assert call(exe="exec-other") == "one job per solve"
        assert call(hpc="hpc-other") == "one job per solve"

    assert len(per_solve) == 2 and slurm.count("sbatch") == 0


def test_a_lease_takes_the_solves_of_its_block_pair(dispatch, tmp_path):
    call, per_solve = dispatch
    slurm = FakeSlurm()

    with make_lease(tmp_path, slurm):
        result = call()

    assert result.job_id == "500.0" and result.exit_status == 0
    assert per_solve == [] and slurm.count("sbatch") == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"profile": {"gpus_per_node": 2}}, "gpus_per_node=2"),
        ({"profile": {"num_nodes": 2}}, "num_nodes=2"),
        ({"profile": {"mpiprocs": 2}}, "mpiprocs=2"),
        ({"profile": {"launcher": "mpirun"}}, "launcher='mpirun'"),
        ({"profile": {"mpi_options": ["--mpi=pmix", "--mem=10G"]}}, "mpi_options"),
        ({"profile": {"walltime": "02:00:00"}}, "exceeds the lease"),
        ({"req": {"qpu": "ibm_kingston"}}, "QPU"),
        ({"req": {"extra_directives": ("--time=10",)}}, "directives"),
        ({"overrides": {"gpus_per_node": 2}}, "overrides"),
        ({"submit_env": {"QRMI": "1"}}, "submit_env"),
    ],
)
def test_a_solve_of_the_pair_that_the_lease_cannot_take_is_an_error(tmp_path, change, message):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)
    p = prepared(tmp_path, profile=change.get("profile"), req=change.get("req"))

    with lease:
        with pytest.raises(AllocationConfigError, match=re.escape(message)):
            asyncio.run(
                lease.run(
                    p,
                    execution_profile_overrides=change.get("overrides"),
                    submit_env=change.get("submit_env"),
                )
            )

    assert slurm.count("sbatch") == 0


# ---- success of a step --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rc", "state", "exit_code", "status", "confirmed"),
    [
        (0, "COMPLETED", "0:0", 0, True),
        (0, "COMPLETED", "2:0", 2, True),
        (0, "COMPLETED", "0:9", 137, True),
        (0, "FAILED", "3:0", 3, True),
        (0, "CANCELLED by 1", "0:11", 139, True),
        (0, "TIMEOUT", "0:0", 1, True),
        (3, "FAILED", "3:0", 3, True),
        (3, "COMPLETED", "0:0", 3, True),
        (-9, "CANCELLED", "0:9", 137, True),
        (0, "RUNNING", "", 255, False),
        (0, UNKNOWN, "", 255, False),
        (0, "COMPLETED", "", 255, False),
        (0, "COMPLETED", "0", 255, False),
        (0, "COMPLETED", "ok:0", 255, False),
        (0, "COMPLETED", " 0:0 ", 0, True),
        (3, "FAILED", "", 3, True),
    ],
)
def test_exit_status_needs_srun_and_accounting_to_agree(rc, state, exit_code, status, confirmed):
    info = JobInfo(job_id="1.0", state=state, exit_code=exit_code)

    assert decide_exit_status(rc, info) == (status, confirmed)


def test_a_completed_step_with_a_nonzero_exit_code_fails_and_the_lease_goes_on(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"exit": "2:0"}, {}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        failed = asyncio.run(lease.run(prepared(tmp_path, "job1")))
        ok = asyncio.run(lease.run(prepared(tmp_path, "job2")))

    assert (failed.exit_status, failed.job_status["SrunExitCode"]) == (2, 0)
    assert ok.exit_status == 0


def test_a_step_end_that_accounting_does_not_confirm_closes_the_job(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"no_accounting": True}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        result = asyncio.run(lease.run(prepared(tmp_path)))
        assert result.exit_status == 255 and result.job_status["Confirmed"] is False
        assert slurm.count("scancel", "500") == 1
        assert lease.state is LeaseState.LOST
        with pytest.raises(AllocationLostError):
            asyncio.run(lease.run(prepared(tmp_path, "job2")))

    closed = closings(lease)[0]
    assert "not confirmed" in closed["reason"] and closed["cancelled"] == ["500"]


# ---- cancels -----------------------------------------------------------------------------


def test_a_solver_timeout_cancels_only_its_step(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"hang": True, "survives_term": True}, {}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(TimeoutError, match="timed out"):
            asyncio.run(lease.run(prepared(tmp_path, "job1"), timeout_seconds=0.2))
        assert slurm.count("scancel", "500.0") == 1 and slurm.count("scancel", "500") == 0
        assert lease.state is LeaseState.RUNNING
        assert asyncio.run(lease.run(prepared(tmp_path, "job2"))).exit_status == 0


def test_a_solver_timeout_before_the_step_id_is_known_closes_the_job(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"hang": True, "survives_term": True, "write_id": False}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(TimeoutError, match="allocation was closed"):
            asyncio.run(lease.run(prepared(tmp_path), timeout_seconds=0.2))
        assert slurm.count("scancel", "500") == 1
        assert lease.state is LeaseState.LOST
        with pytest.raises(AllocationLostError):
            asyncio.run(lease.run(prepared(tmp_path, "job2")))


def test_a_cancelled_solve_cancels_its_step(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"hang": True, "survives_term": True}]
    lease = make_lease(tmp_path, slurm)

    async def solve_then_cancel():
        solve = asyncio.create_task(lease.run(prepared(tmp_path)))
        await asyncio.sleep(0.2)
        solve.cancel()
        with pytest.raises(asyncio.CancelledError):
            await solve

    with lease:
        asyncio.run(solve_then_cancel())
        assert slurm.count("scancel", "500.0") == 1
        assert lease.state is LeaseState.RUNNING


def test_a_failed_or_cancelled_flow_cancels_the_holder_at_once(tmp_path):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm, release_timeout_s=30.0)

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        with lease:
            asyncio.run(lease.run(prepared(tmp_path)))
            raise KeyboardInterrupt  # as Prefect stops a cancelled flow run

    assert time.monotonic() - started < 5  # no wait for the stop file
    assert slurm.count("scancel", "500") == 1
    assert record(lease)["unconfirmed"] is None
    closed = closings(lease)[-1]
    assert closed["graceful"] is False and closed["cancelled"] == ["500"]


def test_a_holder_end_that_is_not_confirmed_in_the_budget_is_recorded(tmp_path):
    slurm = FakeSlurm()
    slurm.scancel_ends_jobs = False  # the node does not answer: neither scancel
    slurm.stop_file_ends_jobs = False  # nor the stop file ends the holder
    lease = make_lease(tmp_path, slurm, cancel_budget_s=0.4)

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="flow failed"):
        with lease:
            asyncio.run(lease.run(prepared(tmp_path)))
            raise RuntimeError("the flow failed")

    assert time.monotonic() - started < 3
    unconfirmed = record(lease)["unconfirmed"]
    assert unconfirmed["job_ids"] == "500:RUNNING"
    assert unconfirmed["job_name"] == lease.job_name


# ---- sbatch answers -----------------------------------------------------------------------


def test_a_lost_sbatch_answer_adopts_the_job_found_by_its_name(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_raises = True
    lease = make_lease(tmp_path, slurm)

    with lease:
        result = asyncio.run(lease.run(prepared(tmp_path)))

    assert result.exit_status == 0 and lease.job_id == "500"
    assert slurm.count("squeue", lease.job_name) == 1
    assert "adopted after an sbatch error" in events(lease)


def test_an_sbatch_failure_without_a_job_is_an_error(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_fails = True
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationError, match="could not be submitted"):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert lease.state is LeaseState.FAILED
    assert record(lease)["unconfirmed"] is None  # sbatch answered with an error: no job


def test_an_sbatch_that_does_not_answer_records_the_job_name(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_hangs = True
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=0.3)

    started = time.monotonic()
    with lease:
        with pytest.raises(AllocationError, match="could not be submitted"):
            asyncio.run(lease.run(prepared(tmp_path)))

    # the acquire deadline covers sbatch too
    assert slurm.submitted["timeout"] <= 0.3 and time.monotonic() - started < 3
    unconfirmed = record(lease)["unconfirmed"]
    assert unconfirmed["job_name"] == lease.job_name and "did not answer" in unconfirmed["reason"]


def test_an_sbatch_failure_that_squeue_cannot_check_is_recorded(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_fails = True
    slurm.squeue_down = True
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationError):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert "squeue could not be asked" in record(lease)["unconfirmed"]["reason"]


def _solve_in_thread(lease, p, errors):
    def target():
        try:
            asyncio.run(lease.run(p))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    return thread


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_a_flow_stopped_before_sbatch_answers_records_the_job_name(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_gate = threading.Event()
    lease = make_lease(tmp_path, slurm)
    errors: list[BaseException] = []

    with pytest.raises(KeyboardInterrupt):
        with lease:
            thread = _solve_in_thread(lease, prepared(tmp_path), errors)
            _wait_for(lambda: slurm.count("sbatch") == 1)
            raise KeyboardInterrupt

    # No job id yet and no job of that name: the name is kept for a manual check.
    unconfirmed = record(lease)["unconfirmed"]
    assert unconfirmed["job_name"] == lease.job_name and unconfirmed["job_ids"] is None
    # sbatch answers later: the job is cancelled at once.
    slurm.submit_gate.set()
    thread.join(10)
    assert isinstance(errors[0], AllocationLostError)
    assert slurm.count("scancel", "500") == 1
    late = closings(lease)[-1]
    assert late["reason"] == "sbatch answered after the flow ended" and late["cancelled"] == ["500"]


def test_a_flow_stopped_while_sbatch_answers_cancels_the_job_found_by_name(tmp_path):
    slurm = FakeSlurm()
    slurm.submit_gate = threading.Event()
    slurm.register_before_gate = True
    lease = make_lease(tmp_path, slurm)
    errors: list[BaseException] = []

    with pytest.raises(KeyboardInterrupt):
        with lease:
            thread = _solve_in_thread(lease, prepared(tmp_path), errors)
            _wait_for(lambda: "500" in slurm.jobs)
            raise KeyboardInterrupt

    assert slurm.count("squeue", lease.job_name) == 1
    assert slurm.count("scancel", "500") == 1
    assert record(lease)["unconfirmed"] is None
    slurm.submit_gate.set()
    thread.join(10)
    assert isinstance(errors[0], AllocationLostError)


def test_a_close_while_a_solve_asks_slurm_starts_no_step(tmp_path):
    # The second solve's holder check waits for Slurm while the flow is cancelled. The cancel
    # of the holder is not confirmed, and the check then gets a stale RUNNING: no step may
    # start after the close.
    slurm = FakeSlurm()
    slurm.scancel_ends_jobs = False
    slurm.stop_file_ends_jobs = False
    lease = make_lease(tmp_path, slurm)
    real_query = slurm.query_job
    armed, asking, answer = False, threading.Event(), threading.Event()

    async def query_job(jid, *, timeout=None):
        nonlocal armed
        if armed:
            armed = False
            info = await real_query(jid, timeout=timeout)  # RUNNING, before the close
            asking.set()
            await asyncio.to_thread(answer.wait, 10)
            return info
        return await real_query(jid, timeout=timeout)

    slurm.query_job = query_job
    errors: list[BaseException] = []
    with lease:
        asyncio.run(lease.run(prepared(tmp_path, "job1")))
        armed = True
        thread = _solve_in_thread(lease, prepared(tmp_path, "job2"), errors)
        assert asking.wait(5)
        asyncio.run(lease.close(failed=True))
        assert lease.state is LeaseState.RELEASED and record(lease)["unconfirmed"]
        answer.set()
        thread.join(10)

    assert len(slurm.steps) == 1  # job1 only
    assert isinstance(errors[0], AllocationLostError) and "no step was started" in str(errors[0])


# ---- the holder in the queue and in its time ----------------------------------------------


def test_a_holder_that_does_not_start_in_time_is_cancelled(tmp_path):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=0.3)

    with lease:
        with pytest.raises(AllocationTimeoutError):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert slurm.count("scancel", "500") == 1
    assert slurm.jobs["500"]["state"].startswith("CANCELLED")
    assert lease.state is LeaseState.FAILED and slurm.steps == {}
    assert record(lease)["unconfirmed"] is None


def test_a_holder_whose_cancel_after_the_queue_timeout_is_not_confirmed_says_so(tmp_path):
    slurm = FakeSlurm()
    slurm.start_jobs = False
    slurm.scancel_ends_jobs = False  # the job stays PENDING
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=0.3)

    with lease:
        with pytest.raises(AllocationTimeoutError) as raised:
            asyncio.run(lease.run(prepared(tmp_path)))

    message = str(raised.value)
    assert "was cancelled" not in message
    assert "not confirmed (500:PENDING)" in message and "lease.json" in message
    assert record(lease)["unconfirmed"]["job_ids"] == "500:PENDING"


def test_too_little_time_left_starts_no_step(tmp_path):
    slurm = FakeSlurm()
    slurm.elapsed = "00:50:00"  # 10 min left, the solve may take 20 min
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationExpiringError, match="No step was started"):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert slurm.steps == {}


def test_a_holder_that_ends_during_a_step_loses_the_allocation(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"job_ends": True, "state": "CANCELLED by 0", "exit": "0:15", "rc": 1}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationLostError, match="TIMEOUT"):
            asyncio.run(lease.run(prepared(tmp_path)))
        assert lease.state is LeaseState.LOST


@pytest.mark.parametrize(
    ("states", "elapsed", "message"),
    [
        # what ROQUO showed: the step ended by the time limit's SIGTERM before the job did
        (["COMPLETING", "COMPLETING", "TIMEOUT"], "00:01:00", "ended (TIMEOUT)"),
        (["RUNNING"], "01:00:00", "out of time"),  # no time left, the job not ended yet
        (["COMPLETING"], "00:01:00", "is COMPLETING"),  # never ends within the wait
    ],
)
def test_a_holder_running_out_during_a_step_loses_the_allocation(
    tmp_path, states, elapsed, message
):
    slurm = FakeSlurm()
    slurm.plans = [{"state": "CANCELLED by 0", "exit": "0:15", "rc": 143}]
    lease = make_lease(tmp_path, slurm)
    real_query = slurm.query_job
    after_step = iter(states)

    async def query_job(jid, *, timeout=None):
        info = await real_query(jid, timeout=timeout)
        if slurm.steps and all(s.terminal for s in slurm.steps.values()):
            slurm.elapsed = elapsed
            state = next(after_step, states[-1])
            slurm.jobs[jid]["state"] = state
            info = await real_query(jid, timeout=timeout)
        return info

    slurm.query_job = query_job
    with lease:
        with pytest.raises(AllocationLostError, match=re.escape(message)):
            asyncio.run(lease.run(prepared(tmp_path)))
        assert lease.state is LeaseState.LOST


def test_a_failed_solver_in_a_running_holder_keeps_the_allocation(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"state": "FAILED", "exit": "3:0", "rc": 3}, {}]
    lease = make_lease(tmp_path, slurm)

    with lease:
        failed = asyncio.run(lease.run(prepared(tmp_path, "job1")))
        ok = asyncio.run(lease.run(prepared(tmp_path, "job2")))

    assert (failed.exit_status, ok.exit_status) == (3, 0)


def test_a_holder_whose_state_is_unknown_is_closed(tmp_path):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)

    with lease:
        asyncio.run(lease.run(prepared(tmp_path, "job1")))
        slurm.scontrol_down = True
        with pytest.raises(AllocationLostError, match="unknown"):
            asyncio.run(lease.run(prepared(tmp_path, "job2")))
        assert slurm.count("scancel", "500") == 1


@pytest.mark.parametrize(
    ("memory", "message"), [("100G", "exceeds the 100G"), ("", "did not report the memory")]
)
def test_a_holder_whose_memory_is_too_small_or_unknown_is_released(tmp_path, memory, message):
    slurm = FakeSlurm()
    slurm.memory = memory
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationConfigError, match=message) as raised:
            asyncio.run(lease.run(prepared(tmp_path)))

    assert slurm.count("scancel", "500") == 1 and slurm.steps == {}
    assert lease.state is LeaseState.FAILED and str(raised.value).endswith("it was cancelled")


def test_a_too_small_holder_whose_cancel_is_not_confirmed_says_so(tmp_path):
    slurm = FakeSlurm()
    slurm.memory = "100G"
    slurm.scancel_ends_jobs = False
    slurm.stop_file_ends_jobs = False
    lease = make_lease(tmp_path, slurm)

    with lease:
        with pytest.raises(AllocationConfigError, match="not confirmed \\(500:RUNNING\\)"):
            asyncio.run(lease.run(prepared(tmp_path)))


def test_an_interrupted_close_is_recorded_as_not_confirmed(tmp_path):
    slurm = FakeSlurm()
    slurm.scancel_ends_jobs = False
    slurm.stop_file_ends_jobs = False
    lease = make_lease(tmp_path, slurm, cancel_budget_s=30.0)

    async def solve_then_cancel_the_close():
        await lease.run(prepared(tmp_path))
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(lease.close(failed=True), 0.2)

    asyncio.run(solve_then_cancel_the_close())

    assert record(lease)["unconfirmed"]["job_ids"] == "500:close interrupted"
    assert lease.state is LeaseState.RELEASED


# ---- solves that arrive together ----------------------------------------------------------


@pytest.fixture
def waits(monkeypatch):
    """The events that solves and closes have started to wait for (another thread's)."""

    entered: list[threading.Event] = []
    real = lease_mod._wait_event

    async def counted(event, **kwargs):
        entered.append(event)
        return await real(event, **kwargs)

    monkeypatch.setattr(lease_mod, "_wait_event", counted)
    return entered


def _solve_and_keep(lease, p, outcomes: dict, key: str) -> threading.Thread:
    """Run one solve in its own thread and event loop, as a walker task does."""

    def target():
        try:
            outcomes[key] = asyncio.run(lease.run(p))
        except BaseException as exc:
            outcomes[key] = exc

    thread = threading.Thread(target=target)
    thread.start()
    return thread


def _gate_sbatch(slurm: FakeSlurm) -> tuple[threading.Event, threading.Event]:
    """Hold sbatch before Slurm sees it: (entered, release)."""

    entered, release = threading.Event(), threading.Event()
    real_submit = slurm.submit

    async def gated_submit(*args, **kwargs):
        entered.set()
        await asyncio.to_thread(release.wait, 10)
        return await real_submit(*args, **kwargs)

    slurm.submit = gated_submit
    return entered, release


def test_solves_that_arrive_together_share_one_sbatch(tmp_path, waits):
    slurm = FakeSlurm()
    entered, release = _gate_sbatch(slurm)
    lease = make_lease(tmp_path, slurm)
    outcomes: dict = {}

    with lease:
        threads = [_solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")]
        assert entered.wait(5)  # the first solve is submitting the holder
        threads += [
            _solve_and_keep(lease, prepared(tmp_path, f"job{i}"), outcomes, f"job{i}")
            for i in (1, 2, 3)
        ]
        _wait_for(lambda: len(waits) == 3)  # the others wait for that acquire
        release.set()
        for thread in threads:
            thread.join(10)

    assert slurm.count("sbatch") == 1
    assert all(outcomes[k].exit_status == 0 for k in outcomes), outcomes
    assert {outcomes[k].job_status["AllocationJobID"] for k in outcomes} == {"500"}
    assert sorted(outcomes[k].job_id for k in outcomes) == ["500.0", "500.1", "500.2", "500.3"]
    assert len({proc.name for proc in slurm.procs.values()}) == 4  # one step name each
    assert events(lease).count("submitting") == 1


@pytest.mark.parametrize(
    "setup, error",
    [
        (lambda slurm: setattr(slurm, "submit_fails", True), AllocationError),
        (lambda slurm: setattr(slurm, "start_jobs", False), AllocationTimeoutError),
    ],
    ids=["sbatch rejected", "queue timeout"],
)
def test_a_holder_that_cannot_be_had_ends_the_waiting_solves(tmp_path, waits, setup, error):
    slurm = FakeSlurm()
    setup(slurm)
    entered, release = _gate_sbatch(slurm)
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=0.5)
    outcomes: dict = {}

    with lease:
        first = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
        assert entered.wait(5)
        second = _solve_and_keep(lease, prepared(tmp_path, "job1"), outcomes, "job1")
        _wait_for(lambda: len(waits) == 1)
        release.set()
        first.join(10)
        second.join(10)

    # The first solve has the error of the acquire; the waiting one only learns that the
    # holder cannot be used.
    assert type(outcomes["job0"]) is error
    assert isinstance(outcomes["job1"], AllocationLostError)
    assert "not available" in str(outcomes["job1"])
    assert slurm.count("sbatch") == 1 and slurm.procs == {}
    assert lease.state is LeaseState.FAILED


def test_a_flow_that_ends_while_sbatch_answers_ends_the_waiting_solves(tmp_path, waits):
    slurm = FakeSlurm()
    slurm.submit_gate = threading.Event()
    lease = make_lease(tmp_path, slurm)
    outcomes: dict = {}

    with pytest.raises(KeyboardInterrupt):
        with lease:
            first = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
            _wait_for(lambda: slurm.count("sbatch") == 1)
            second = _solve_and_keep(lease, prepared(tmp_path, "job1"), outcomes, "job1")
            _wait_for(lambda: len(waits) == 1)
            raise KeyboardInterrupt

    slurm.submit_gate.set()  # sbatch answers after the flow's close
    first.join(10)
    second.join(10)
    assert isinstance(outcomes["job0"], AllocationLostError)
    assert isinstance(outcomes["job1"], AllocationLostError)
    assert slurm.count("scancel", "500") == 1 and slurm.procs == {}
    assert [c["reason"] for c in closings(lease)] == [
        "the flow failed or was cancelled",
        "sbatch answered after the flow ended",
    ]


def test_an_acquire_cancelled_while_the_holder_is_queued_ends_it(tmp_path, waits):
    # The first solve is cancelled while its holder waits in the queue: it ends the holder
    # before the waiting solve learns that the acquire is over.
    slurm = FakeSlurm()
    slurm.start_jobs = False
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=10.0)
    outcomes: dict = {}

    async def acquire_then_cancel():
        solve = asyncio.create_task(lease.run(prepared(tmp_path, "job0")))
        while not waits:  # the other solve waits for this acquire
            await asyncio.sleep(0.01)
        solve.cancel()
        try:
            await solve
        except BaseException as exc:
            outcomes["job0"] = exc

    first = threading.Thread(target=lambda: asyncio.run(acquire_then_cancel()))
    first.start()
    _wait_for(lambda: lease.state is LeaseState.PENDING)
    second = _solve_and_keep(lease, prepared(tmp_path, "job1"), outcomes, "job1")
    first.join(10)
    second.join(10)

    assert isinstance(outcomes["job0"], asyncio.CancelledError)
    assert isinstance(outcomes["job1"], AllocationLostError)
    assert slurm.count("scancel", "500") == 1 and slurm.jobs["500"]["state"].startswith("CANC")
    assert lease.state is LeaseState.FAILED
    assert [c["reason"] for c in closings(lease)] == ["the holder job was not acquired"]
    asyncio.run(lease.close(failed=False))  # the flow's close finds it closed


def test_a_late_sbatch_answer_waits_for_the_close_that_runs(tmp_path, waits):
    # The flow's close looks for the job by its name while sbatch answers. The close that
    # cancels the job sbatch returned waits until that close has written its end.
    slurm = FakeSlurm()
    slurm.submit_gate = threading.Event()
    real_find = slurm.find_jobs_by_name
    asking, answer = threading.Event(), threading.Event()

    async def find_jobs_by_name(name, *, timeout=None):
        asking.set()
        await asyncio.to_thread(answer.wait, 10)
        return await real_find(name, timeout=timeout)

    slurm.find_jobs_by_name = find_jobs_by_name
    lease = make_lease(tmp_path, slurm, cancel_budget_s=5.0, step_cancel_timeout_s=5.0)
    outcomes: dict = {}
    solve = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
    _wait_for(lambda: slurm.count("sbatch") == 1)
    closer = threading.Thread(target=lambda: asyncio.run(lease.close(failed=True)))
    closer.start()
    assert asking.wait(5)

    slurm.submit_gate.set()
    _wait_for(lambda: len(waits) == 1)  # the late close waits for the running one
    assert slurm.count("scancel") == 0 and closings(lease) == []
    answer.set()
    closer.join(10)
    solve.join(10)

    assert [c["reason"] for c in closings(lease)] == [
        "the flow failed or was cancelled",
        "sbatch answered after the flow ended",
    ]
    assert isinstance(outcomes["job0"], AllocationLostError)
    assert lease.state is LeaseState.RELEASED and record(lease)["state"] == "RELEASED"


def test_two_steps_run_at_once_and_cancelling_one_leaves_the_other(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"until": threading.Event()}, {"until": threading.Event()}]
    lease = make_lease(tmp_path, slurm, holder_gpus=2, holder_cpus=72, holder_memory="600G")
    jobs = {name: prepared(tmp_path, name) for name in ("job0", "job1")}
    outcomes: dict = {}

    with lease:
        threads = [_solve_and_keep(lease, p, outcomes, name) for name, p in jobs.items()]
        _wait_for(lambda: len(slurm.procs) == 2)  # both steps run, neither has ended
        by_job = {proc.work.name: proc for proc in slurm.procs.values()}
        asyncio.run(slurm.cancel(by_job["job0"].step_id))  # scancel <job>.<step> by hand
        threads[0].join(10)
        assert lease.state is LeaseState.RUNNING  # the holder goes on
        by_job["job1"].plan["until"].set()
        threads[1].join(10)

    cancelled, completed = outcomes["job0"], outcomes["job1"]
    assert (cancelled.exit_status, cancelled.state) == (143, "CANCELLED by 1")
    assert (completed.exit_status, completed.state) == (0, "COMPLETED")
    assert [a for c, a in slurm.calls if c == "scancel"] == [by_job["job0"].step_id]
    assert lease.state is LeaseState.RELEASED


def test_a_holder_lost_under_two_steps_is_closed_once(tmp_path, waits):
    # Both solves see the holder's end after their failed steps, and both close the job.
    slurm = FakeSlurm()
    failing = {"rc": 143, "state": "CANCELLED", "exit": "0:15"}
    slurm.plans = [{**failing, "until": threading.Event()}, {**failing, "until": threading.Event()}]
    real_query, real_cancel = slurm.query_job, slurm.cancel
    both_saw_the_end = threading.Barrier(2)
    seen: set[int] = set()
    cancel_answer = threading.Event()
    asked: list[str] = []  # scancel asked, before Slurm answers

    async def query_job(jid, *, timeout=None):
        info = await real_query(jid, timeout=timeout)
        if info.state == "TIMEOUT" and threading.get_ident() not in seen:
            seen.add(threading.get_ident())
            await asyncio.to_thread(both_saw_the_end.wait, 5)
        return info

    async def cancel(jid, *, timeout=None):
        asked.append(jid)
        await asyncio.to_thread(cancel_answer.wait, 10)
        return await real_cancel(jid, timeout=timeout)

    slurm.query_job, slurm.cancel = query_job, cancel
    lease = make_lease(tmp_path, slurm, holder_gpus=2, step_cancel_timeout_s=5.0)
    outcomes: dict = {}

    with lease:
        threads = [
            _solve_and_keep(lease, prepared(tmp_path, name), outcomes, name)
            for name in ("job0", "job1")
        ]
        _wait_for(lambda: len(slurm.procs) == 2)
        slurm.jobs["500"]["state"] = "TIMEOUT"  # the holder's time ends; its steps with it
        for proc in list(slurm.procs.values()):
            proc.plan["until"].set()
        # One close asks scancel; the other waits for it, or (wrongly) asks scancel too.
        _wait_for(lambda: len(waits) == 1 or len(asked) == 2)
        cancel_answer.set()
        for thread in threads:
            thread.join(10)

    assert all(isinstance(outcomes[k], AllocationLostError) for k in outcomes), outcomes
    assert len(closings(lease)) == 1 and slurm.count("scancel", "500") == 1
    assert lease.state is LeaseState.LOST


def test_a_holder_still_queued_at_a_normal_end_is_cancelled_at_once(tmp_path):
    # It would not read a stop file: the release does not wait release_timeout_s for it.
    slurm = FakeSlurm()
    slurm.start_jobs = False
    lease = make_lease(tmp_path, slurm, acquire_timeout_s=30.0, release_timeout_s=30.0)
    outcomes: dict = {}

    with lease:
        solve = _solve_and_keep(lease, prepared(tmp_path), outcomes, "job0")
        _wait_for(lambda: lease.state is LeaseState.PENDING)
        asyncio.run(lease.close(failed=False))  # the end of the block, the holder still queued
        solve.join(10)

    assert [c["graceful"] for c in closings(lease)] == [False]
    assert slurm.count("scancel", "500") == 1 and slurm.jobs["500"]["state"].startswith("CANC")
    assert lease.state is LeaseState.RELEASED and record(lease)["unconfirmed"] is None
    assert isinstance(outcomes["job0"], AllocationLostError)


def test_a_job_id_that_sbatch_returns_after_the_name_lookup_is_still_cancelled(tmp_path):
    # The flow's close finds no job by its name; sbatch then answers with the job id, and the
    # late close for that id gives up waiting for the running one. The running close must
    # cancel the id it now knows, or the holder stays queued.
    slurm = FakeSlurm()
    slurm.start_jobs = False  # the holder stays PENDING unless cancelled
    slurm.submit_gate = threading.Event()
    real_find = slurm.find_jobs_by_name
    looked_up, late_close_gave_up = threading.Event(), threading.Event()

    async def find_jobs_by_name(name, *, timeout=None):
        found = await real_find(name, timeout=timeout)  # [] : sbatch has not answered
        looked_up.set()
        await asyncio.to_thread(late_close_gave_up.wait, 10)
        return found

    slurm.find_jobs_by_name = find_jobs_by_name
    lease = make_lease(tmp_path, slurm, cancel_budget_s=5.0, step_cancel_timeout_s=0.3)
    outcomes: dict = {}
    solve = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
    _wait_for(lambda: slurm.count("sbatch") == 1)
    closer = threading.Thread(target=lambda: asyncio.run(lease.close(failed=True)))
    closer.start()
    assert looked_up.wait(5)

    slurm.submit_gate.set()  # sbatch answers: job 500
    solve.join(10)  # its close waited 0.3 s for the running one, then gave up
    assert isinstance(outcomes["job0"], AllocationLostError) and lease.job_id == "500"
    late_close_gave_up.set()
    closer.join(10)

    assert slurm.count("scancel", "500") == 1
    assert slurm.jobs["500"]["state"].startswith("CANCELLED")
    assert lease.state is LeaseState.RELEASED and record(lease)["unconfirmed"] is None


def test_the_flows_close_waits_for_a_solves_close_only_within_its_budget(tmp_path, waits):
    # A solve closes the job after the holder ended, and its scancel does not answer. The
    # flow's close waits for it within cancel_budget_s, then returns.
    slurm = FakeSlurm()
    slurm.plans = [{"rc": 143, "state": "CANCELLED", "exit": "0:15", "until": threading.Event()}]
    real_cancel = slurm.cancel
    asked: list[str] = []
    cancel_answer = threading.Event()

    async def cancel(jid, *, timeout=None):
        asked.append(jid)
        await asyncio.to_thread(cancel_answer.wait, 10)
        return await real_cancel(jid, timeout=timeout)

    slurm.cancel = cancel
    lease = make_lease(tmp_path, slurm, cancel_budget_s=0.3, step_cancel_timeout_s=5.0)
    outcomes: dict = {}
    solve = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
    _wait_for(lambda: len(slurm.procs) == 1)
    slurm.jobs["500"]["state"] = "TIMEOUT"
    slurm.procs["500.0"].plan["until"].set()
    _wait_for(lambda: asked == ["500"])  # the solve's close asks scancel

    closer = threading.Thread(target=lambda: asyncio.run(lease.close(failed=True)))
    closer.start()
    closer.join(5)
    assert not closer.is_alive() and not cancel_answer.is_set()  # it did not wait it out
    assert len(waits) == 1 and lease.state is LeaseState.CLOSING
    cancel_answer.set()
    solve.join(10)

    assert isinstance(outcomes["job0"], AllocationLostError)
    assert len(closings(lease)) == 1 and lease.state is LeaseState.LOST


def test_solves_that_run_at_once_in_one_work_dir_are_refused(tmp_path):
    slurm = FakeSlurm()
    slurm.plans = [{"until": threading.Event()}]
    lease = make_lease(tmp_path, slurm, holder_gpus=2)
    outcomes: dict = {}

    with lease:
        first = _solve_and_keep(lease, prepared(tmp_path, "job0"), outcomes, "job0")
        _wait_for(lambda: len(slurm.procs) == 1)
        with pytest.raises(AllocationConfigError, match="work_dir of its own"):
            asyncio.run(lease.run(prepared(tmp_path, "job0")))
        slurm.procs["500.0"].plan["until"].set()
        first.join(10)
        again = asyncio.run(lease.run(prepared(tmp_path, "job0")))  # one after the other

    assert outcomes["job0"].exit_status == 0 and again.exit_status == 0
    assert len(slurm.procs) == 2


# ---- the holder's totals ------------------------------------------------------------------


def test_without_holder_totals_the_holder_script_is_unchanged(tmp_path):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm, holder_gpus=None, holder_cpus=None, holder_memory=None)
    p = prepared(tmp_path, req={"extra_directives": ("--reservation=r1",), "memory": "400000M"})

    with lease:
        asyncio.run(lease.run(p))

    holder = (lease.lease_dir / "holder.slurm").read_text()
    directives = [line for line in holder.splitlines() if line.startswith("#SBATCH")]
    assert directives == [  # as before the holder totals existed
        "#SBATCH --partition=roquo",
        "#SBATCH --account=acct",
        "#SBATCH --mem=400000M",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks-per-node=1",
        "#SBATCH --cpus-per-task=36",
        "#SBATCH --gpus-per-node=1",
        "#SBATCH --time=01:00:00",
        f"#SBATCH --output={lease.lease_dir}/output.out",
        f"#SBATCH --error={lease.lease_dir}/output.err",
        "#SBATCH --reservation=r1",
        f"#SBATCH --job-name={lease.job_name}",
        "#SBATCH --export=NIL",
        "#SBATCH --no-requeue",
        "#SBATCH --time=01:00:00",
    ]


@pytest.mark.parametrize(
    "totals, expected",
    [
        (
            {"holder_gpus": 2, "holder_cpus": 72, "holder_memory": "600G"},
            ("--gpus-per-node=2", "--cpus-per-task=72", "--mem=600G"),
        ),
        ({"holder_gpus": 2}, ("--gpus-per-node=2", "--cpus-per-task=36", "--mem=400000M")),
    ],
    ids=["all three", "GPUs only"],
)
def test_the_holder_takes_the_totals_given_and_each_step_keeps_its_own(tmp_path, totals, expected):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm, **totals)

    with lease:
        asyncio.run(lease.run(prepared(tmp_path, req={"memory": "400000M"})))

    directives = {
        line.removeprefix("#SBATCH ")
        for line in (lease.lease_dir / "holder.slurm").read_text().splitlines()
        if line.startswith("#SBATCH")
    }
    assert set(expected) | {"--ntasks-per-node=1"} <= directives
    (step,) = slurm.procs.values()
    assert {"--gpus-per-node=1", "--cpus-per-task=36", "--mem=300G"} <= set(step.cmd)
    assert {k: record(lease)[k] for k in totals} == totals


def test_holder_cpus_make_the_holder_one_task(tmp_path):
    # The HPC profile asks 4 tasks; --ntasks wins over --ntasks-per-node in Slurm.
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm, holder_cpus=72)

    with lease:
        asyncio.run(lease.run(prepared(tmp_path, req={"ntasks": 4})))

    directives = [
        line.removeprefix("#SBATCH ")
        for line in (lease.lease_dir / "holder.slurm").read_text().splitlines()
        if line.startswith("#SBATCH")
    ]
    assert {"--ntasks=1", "--ntasks-per-node=1", "--cpus-per-task=72"} <= set(directives)
    assert "--ntasks=4" not in directives


def test_holder_totals_that_cannot_hold_a_solve_are_refused(tmp_path):
    slurm = FakeSlurm()
    with pytest.raises(AllocationConfigError, match="exceeds holder_memory"):
        make_lease(tmp_path, slurm, holder_memory="200G")
    with pytest.raises(AllocationConfigError, match="holder_gpus must be at least 1"):
        make_lease(tmp_path, slurm, holder_gpus=0)
    with pytest.raises(AllocationConfigError, match="holder_memory must be"):
        make_lease(tmp_path, slurm, holder_memory="lots")
    lease = make_lease(tmp_path, slurm, holder_cpus=16)
    with lease:
        with pytest.raises(AllocationConfigError, match="exceeds holder_cpus=16"):
            asyncio.run(lease.run(prepared(tmp_path)))
    assert slurm.count("sbatch") == 0


# ---- no retries ---------------------------------------------------------------------------


def test_tasks_or_flows_with_retries_are_rejected():
    @task(retries=1)
    def retried():
        return None

    @task
    def plain():
        return None

    require_no_retries(plain)
    with pytest.raises(AllocationConfigError, match="retries=1"):
        require_no_retries(plain, retried)


def test_a_solve_in_a_task_with_retries_is_rejected_before_sbatch(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)
    running_task = SimpleNamespace(task=SimpleNamespace(name="solve_eigenstate", retries=2))
    monkeypatch.setattr("prefect.context.TaskRunContext.get", lambda: running_task)

    with lease:
        with pytest.raises(AllocationConfigError, match="solve_eigenstate"):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert slurm.count("sbatch") == 0


def _can_bind_a_local_port() -> bool:
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False


@pytest.fixture
def prefect_api():
    """A temporary local Prefect API for a flow run, whatever the profile points to (Cloud)."""

    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


@pytest.mark.skipif(
    not _can_bind_a_local_port(), reason="runs a flow, which needs a local port for Prefect's API"
)
def test_walker_tasks_in_worker_threads_share_one_holder(tmp_path, waits, prefect_api):
    slurm = FakeSlurm()
    entered, release = _gate_sbatch(slurm)
    lease = make_lease(tmp_path, slurm, holder_gpus=2)

    @task
    def walker(name: str) -> tuple[str, int, bool]:
        # As walker_sqd does: a sync task that runs its solve with asyncio.run. The lease
        # reaches the worker thread through the context variable.
        seen = current_allocation()
        result = asyncio.run(seen.run(prepared(tmp_path, name)))
        return result.job_id, result.exit_status, seen is lease

    @flow(task_runner=ThreadPoolTaskRunner(max_workers=4))
    def demo() -> list[tuple[str, int, bool]]:
        with lease:
            futures = [walker.submit(f"job{i}") for i in range(4)]
            assert entered.wait(10)  # one walker submits the holder
            _wait_for(lambda: len(waits) == 3, timeout=10)  # the three others wait for it
            release.set()
            return [future.result() for future in futures]

    outcomes = demo()

    assert slurm.count("sbatch") == 1
    assert sorted(job for job, _, _ in outcomes) == ["500.0", "500.1", "500.2", "500.3"]
    assert all(status == 0 and same for _, status, same in outcomes)
    assert lease.state is LeaseState.RELEASED
    assert current_allocation() is None  # the with block reset the context variable


def test_the_poll_interval_is_an_option(tmp_path):
    lease = HPCAllocation(
        hpc_profile_block_name=HPC,
        execution_profile_block_name=EXE,
        work_dir=tmp_path,
        walltime="01:00:00",
        step_memory="300G",
        poll_interval_s=1.5,
        holder_poll_s=2,
    )

    assert lease.backend.poll_interval == 1.5 and lease.holder_poll_s == 2


def test_lease_arguments_are_checked(tmp_path):
    with pytest.raises(AllocationConfigError, match="walltime"):
        make_lease(tmp_path, FakeSlurm(), walltime="soon")
    with pytest.raises(AllocationConfigError, match="step_memory"):
        make_lease(tmp_path, FakeSlurm(), step_memory="lots")
    assert lease_mod.WALLTIME_MARGIN_S == 60


# ---- failures of the shared file system, ordering of the record, deadlines ----------------


def _fail_lease_files(monkeypatch, lease, names=("lease.json", "stop")):
    """From now on, writing these files of the lease raises OSError."""

    write = lease_mod._write_text_atomic
    touch = Path.touch

    def failing_write(path, text):
        if path.name in names:
            raise OSError(28, "No space left on device")
        return write(path, text)

    def failing_touch(self, *args, **kwargs):
        if self.parent == lease.lease_dir and self.name in names:
            raise OSError(28, "No space left on device")
        return touch(self, *args, **kwargs)

    monkeypatch.setattr(lease_mod, "_write_text_atomic", failing_write)
    monkeypatch.setattr(Path, "touch", failing_touch)


def test_a_record_that_cannot_be_written_does_not_keep_a_failed_flow_from_cancelling(
    tmp_path, monkeypatch
):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)

    with pytest.raises(RuntimeError, match="the flow failed"):
        with lease:
            asyncio.run(lease.run(prepared(tmp_path)))
            _fail_lease_files(monkeypatch, lease)
            raise RuntimeError("the flow failed")

    assert slurm.count("scancel", "500") == 1
    assert slurm.jobs["500"]["state"].startswith("CANCELLED")
    assert lease._heartbeat_stop.is_set() and lease.state is LeaseState.RELEASED


def test_a_release_without_a_stop_file_cancels_the_holder(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)

    with lease:
        asyncio.run(lease.run(prepared(tmp_path)))
        _fail_lease_files(monkeypatch, lease)

    assert not (lease.lease_dir / "stop").exists()
    assert slurm.count("scancel", "500") == 1
    assert lease._heartbeat_stop.is_set() and lease.state is LeaseState.RELEASED


def test_without_the_first_record_nothing_is_submitted(tmp_path, monkeypatch):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)
    monkeypatch.setattr(
        lease_mod, "_write_text_atomic", lambda path, text: (_ for _ in ()).throw(OSError(13, "x"))
    )

    with lease:
        with pytest.raises(AllocationError, match="no job was submitted"):
            asyncio.run(lease.run(prepared(tmp_path)))

    assert slurm.count("sbatch") == 0


def test_an_older_record_never_overwrites_a_newer_one(tmp_path, monkeypatch):
    lease = make_lease(tmp_path, FakeSlurm())
    lease.lease_dir.mkdir(parents=True)
    lease._record = {"job_name": lease.job_name, "job_id": None, "events": [], "unconfirmed": None}
    write = lease_mod._write_text_atomic
    first_entered = threading.Event()
    calls = []

    def slow_first_write(path, text):
        calls.append(json.loads(text)["revision"])
        if len(calls) == 1:  # the older snapshot is slow to reach the file system
            first_entered.set()
            time.sleep(0.3)
        write(path, text)

    monkeypatch.setattr(lease_mod, "_write_text_atomic", slow_first_write)
    older = threading.Thread(target=lease._event, args=("submitting",))
    older.start()
    first_entered.wait(5)
    lease.job_id = "777"
    lease._mark_unconfirmed("cancel requested; end not confirmed", "777:RUNNING")
    older.join(5)

    rec = record(lease)
    assert rec["job_id"] == "777"
    assert rec["unconfirmed"]["job_ids"] == "777:RUNNING"
    assert calls == sorted(calls) and rec["revision"] == calls[-1]


def test_the_cancel_budget_covers_every_slurm_command(tmp_path):
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm, cancel_budget_s=0.1)
    with lease:
        asyncio.run(lease.run(prepared(tmp_path)))
        slurm.delay = 0.05  # every command now takes 50 ms
        slurm.scancel_ends_jobs = False
        slurm.stop_file_ends_jobs = False
        slurm.started.clear()
        started = time.monotonic()
        asyncio.run(lease.close(failed=True))
        took = time.monotonic() - started

    assert took < 0.1 + 0.06  # one command may run past the budget by its own time at most
    assert all(t0 - started < 0.1 for _, t0, _ in slurm.started)  # none starts after it
    assert all(timeout <= 0.1 for _, _, timeout in slurm.started)
    assert record(lease)["unconfirmed"]["job_ids"].startswith("500:")


def test_login_side_slurm_variables_do_not_change_the_holder_or_the_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("SBATCH_JOB_NAME", "someone-else")
    monkeypatch.setenv("SBATCH_EXPORT", "ALL")
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1")
    monkeypatch.setenv("SRUN_CPUS_PER_TASK", "4")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm/slurm.conf")
    slurm = FakeSlurm()
    lease = make_lease(tmp_path, slurm)

    with lease:
        asyncio.run(lease.run(prepared(tmp_path)))

    env, options = slurm.submitted["env"], slurm.submitted["options"]
    assert env["SBATCH_JOB_NAME"] is None and env["SBATCH_EXPORT"] is None
    assert "SLURM_CONF" not in env
    assert f"--job-name={lease.job_name}" in options and "--export=NIL" in options
    assert "--no-requeue" in options and "--time=01:00:00" in options
    assert "SLURM_MEM_PER_NODE" not in slurm.launch_env
    assert "SRUN_CPUS_PER_TASK" not in slurm.launch_env
    assert slurm.launch_env["SLURM_CONF"] == "/etc/slurm/slurm.conf"


def test_artifacts_are_made_only_in_a_prefect_run_and_never_hold_the_lease(
    tmp_path, monkeypatch, artifacts
):
    monkeypatch.setattr(artifacts_mod, "in_prefect_run", lambda: True)
    slow = []

    def slow_artifact(**kwargs):
        slow.append(kwargs["key"])
        time.sleep(1.0)

    lease = make_lease(tmp_path, FakeSlurm(), artifact_timeout_s=0.1)
    with lease:
        asyncio.run(lease.run(prepared(tmp_path, "job1")))
        monkeypatch.setattr("prefect.artifacts.create_table_artifact", slow_artifact)
        started = time.monotonic()
        asyncio.run(lease.run(prepared(tmp_path, "job2")))
        assert time.monotonic() - started < 0.8

    assert [a["key"] for a in artifacts] == ["hpc-job-metrics"]
    assert slow == ["hpc-job-metrics", "hpc-allocation"]
