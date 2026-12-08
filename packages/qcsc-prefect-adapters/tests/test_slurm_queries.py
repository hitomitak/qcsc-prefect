from __future__ import annotations

import asyncio

import pytest
from qcsc_prefect_adapters.slurm import runtime as runtime_mod
from qcsc_prefect_adapters.slurm.runtime import (
    UNKNOWN,
    JobInfo,
    SlurmRuntime,
    parse_slurm_duration,
    parse_slurm_memory,
)

SCONTROL_RUNNING = (
    "JobId=581469 JobName=qcsc-lease-x JobState=RUNNING Reason=None ExitCode=0:0 "
    "RunTime=00:05:00 TimeLimit=01:00:00 NodeList=qr01n12 "
    "AllocTRES=cpu=36,mem=400000M,node=1,billing=36,gres/gpu=1\n"
)


def _fake(responses):
    """run_command stand-in: responses maps the command name to stdout or an exception."""

    calls = []

    async def fake_run_command(*args, cwd=None, env=None, timeout=None):
        calls.append((args, timeout))
        answer = responses[args[0]]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return fake_run_command, calls


def test_query_job_reads_scontrol(monkeypatch):
    fake, calls = _fake({"scontrol": SCONTROL_RUNNING})
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    info = asyncio.run(SlurmRuntime().query_job("581469", timeout=5))

    assert info.state == "RUNNING" and info.known and not info.terminal
    assert info.node_list == "qr01n12"
    assert info.memory == "400000M"
    assert info.time_left_seconds() == 3300
    assert 4.9 < calls[0][1] <= 5  # what is left of the 5 s


def test_query_job_falls_back_to_sacct_once_the_controller_forgot_the_job(monkeypatch):
    fake, _ = _fake(
        {
            "scontrol": RuntimeError("slurm_load_jobs error: Invalid job id specified"),
            "sacct": "581469|CANCELLED by 30139|0:0|00:01:00|qr01n12\n",
        }
    )
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    info = asyncio.run(SlurmRuntime().query_job("581469"))

    assert info.state == "CANCELLED by 30139" and info.terminal


@pytest.mark.parametrize(
    "responses",
    [
        # the controller does not answer: not a reason to think the job ended
        {"scontrol": RuntimeError("Unable to contact slurm controller"), "sacct": "x"},
        # forgotten by the controller, and accounting fails
        {"scontrol": RuntimeError("Invalid job id specified"), "sacct": RuntimeError("db down")},
        # forgotten, and accounting has no row yet
        {"scontrol": RuntimeError("Invalid job id specified"), "sacct": ""},
    ],
)
def test_query_job_is_unknown_when_slurm_does_not_answer(monkeypatch, responses):
    fake, _ = _fake(responses)
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    info = asyncio.run(SlurmRuntime().query_job("581469"))

    assert info.state == UNKNOWN and not info.known and not info.terminal


def test_query_step_finds_the_step_by_name(monkeypatch):
    fake, _ = _fake(
        {
            "sacct": (
                "581469|qcsc-lease-x|RUNNING|0:0|00:05:00|36|qr01n12\n"
                "581469.batch|batch|RUNNING|0:0|00:05:00|36|qr01n12\n"
                "581469.1|qcsc-lease-x-1|COMPLETED|0:0|00:00:03|36|qr01n12\n"
                "581469.2|qcsc-lease-x-2|FAILED|3:0|00:00:01|36|qr01n12\n"
            )
        }
    )
    monkeypatch.setattr(runtime_mod, "run_command", fake)
    rt = SlurmRuntime()

    done = asyncio.run(rt.query_step("581469", step_name="qcsc-lease-x-1"))
    failed = asyncio.run(rt.query_step("581469", step_name="qcsc-lease-x-2"))
    missing = asyncio.run(rt.query_step("581469", step_name="qcsc-lease-x-3"))

    assert (done.job_id, done.state, done.exit_code) == ("581469.1", "COMPLETED", "0:0")
    assert (failed.state, failed.exit_code) == ("FAILED", "3:0")
    assert missing.state == UNKNOWN


def test_query_step_is_unknown_when_sacct_fails(monkeypatch):
    fake, _ = _fake({"sacct": RuntimeError("db down")})
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    assert asyncio.run(SlurmRuntime().query_step("1", step_name="s")).state == UNKNOWN


def test_find_jobs_by_name(monkeypatch):
    fake, calls = _fake({"squeue": "581469\n"})
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    assert asyncio.run(SlurmRuntime().find_jobs_by_name("qcsc-lease-x")) == ["581469"]
    assert calls[0][0] == ("squeue", "-h", "--me", "-n", "qcsc-lease-x", "-o", "%i")


def test_find_jobs_by_name_is_none_when_squeue_fails(monkeypatch):
    fake, _ = _fake({"squeue": RuntimeError("Unable to contact slurm controller")})
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    assert asyncio.run(SlurmRuntime().find_jobs_by_name("qcsc-lease-x")) is None


def test_cancel_passes_the_timeout(monkeypatch):
    fake, calls = _fake({"scancel": ""})
    monkeypatch.setattr(runtime_mod, "run_command", fake)

    asyncio.run(SlurmRuntime().cancel("581469.2", timeout=3))

    assert calls == [(("scancel", "581469.2"), 3)]


def test_run_command_kills_a_command_that_does_not_answer():
    started = asyncio.run(_time(runtime_mod.run_command("sleep", "5", timeout=0.2)))

    assert started < 3


async def _time(coro):
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    with pytest.raises(RuntimeError, match="timed out"):
        await coro
    return loop.time() - t0


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("01:00:00", 3600),
        ("2-00:00:00", 172800),
        ("1-02", 93600),
        ("30", 1800),
        ("05:10", 310),
        ("UNLIMITED", None),
        ("", None),
    ],
)
def test_parse_slurm_duration(text, seconds):
    assert parse_slurm_duration(text) == seconds


def test_parse_slurm_memory():
    assert parse_slurm_memory("300G") == 300 * 1024**3
    assert parse_slurm_memory("400000M") == 400000 * 1024**2
    assert parse_slurm_memory("400000") == 400000 * 1024**2
    assert parse_slurm_memory("") is None


def test_job_info_time_left_needs_a_limit():
    assert JobInfo(job_id="1", state="RUNNING", elapsed="00:01:00").time_left_seconds() is None


def _scontrol_forgot_after(seconds, calls):
    async def fake_run_command(*args, cwd=None, env=None, timeout=None):
        calls.append((args[0], timeout))
        if args[0] == "scontrol":
            await asyncio.sleep(seconds)
            raise RuntimeError("slurm_load_jobs error: Invalid job id specified")
        return "581469|COMPLETED|0:0|00:00:01|qr01n12\n"

    return fake_run_command


def test_query_job_shares_one_deadline_between_scontrol_and_sacct(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime_mod, "run_command", _scontrol_forgot_after(0.06, calls))

    info = asyncio.run(SlurmRuntime().query_job("581469", timeout=0.1))

    assert info.state == "COMPLETED"
    (scontrol, first), (sacct, second) = calls
    assert (scontrol, sacct) == ("scontrol", "sacct")
    assert first <= 0.1 and second <= 0.1 - 0.06 + 0.01  # what was left, not 0.1 again


def test_query_job_starts_no_sacct_after_the_deadline(monkeypatch):
    calls = []
    monkeypatch.setattr(runtime_mod, "run_command", _scontrol_forgot_after(0.12, calls))

    info = asyncio.run(SlurmRuntime().query_job("581469", timeout=0.1))

    assert info.state == UNKNOWN and [c for c, _ in calls] == ["scontrol"]


def test_submit_passes_options_before_the_script_and_a_timeout(monkeypatch, tmp_path):
    calls = []

    async def fake_run_command(*args, cwd=None, env=None, timeout=None):
        calls.append((args, env, timeout))
        return "581469\n"

    monkeypatch.setattr(runtime_mod, "run_command", fake_run_command)
    script = tmp_path / "holder.slurm"

    result = asyncio.run(
        SlurmRuntime().submit(
            script,
            env={"SBATCH_EXPORT": None},
            options=("--job-name=qcsc-lease-x", "--export=NIL"),
            timeout=30,
        )
    )

    assert result.job_id == "581469"
    assert calls == [
        (
            ("sbatch", "--parsable", "--job-name=qcsc-lease-x", "--export=NIL", str(script)),
            {"SBATCH_EXPORT": None},
            30,
        )
    ]


def test_an_sbatch_that_does_not_answer_is_a_submit_error(monkeypatch, tmp_path):
    async def fake_run_command(*args, cwd=None, env=None, timeout=None):
        raise RuntimeError(f"Command timed out after {timeout} s: sbatch")

    monkeypatch.setattr(runtime_mod, "run_command", fake_run_command)

    with pytest.raises(runtime_mod.SubmitError) as caught:
        asyncio.run(SlurmRuntime().submit(tmp_path / "x.slurm", timeout=1))

    assert "timed out" in str(caught.value.__cause__)
