from __future__ import annotations

import subprocess
import time
from pathlib import Path

from qcsc_prefect_adapters.slurm.steps import (
    build_step_command,
    disallowed_holder_directives,
    disallowed_step_options,
    render_holder_script,
    render_step_script,
)
from qcsc_prefect_core.models.execution_profile import ExecutionProfile


def _profile(**kw) -> ExecutionProfile:
    base = dict(
        command_key="sbd",
        num_nodes=1,
        mpiprocs=1,
        ompthreads=36,
        walltime="00:20:00",
        gpus_per_node=1,
        launcher="srun",
        mpi_options=["--mpi=pmix"],
        modules=["cuda/13.2", "nvhpc/26.5"],
        pre_commands=["unset OPENBLAS_CORETYPE"],
        environments={"UCX_TLS": "rc,cuda"},
        arguments=["--block", "10"],
    )
    base.update(kw)
    return ExecutionProfile(**base)


def test_step_command_requests_the_step_resources_and_runs_the_script(tmp_path: Path):
    cmd = build_step_command(
        job_id="581469",
        step_name="qcsc-lease-x-1",
        work_dir=tmp_path,
        exec_profile=_profile(),
        memory="300G",
        script=tmp_path / "step.sh",
    )

    assert cmd[:2] == ["srun", "--jobid=581469"]
    for option in (
        "--exact",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=36",
        "--gpus-per-node=1",
        "--mem=300G",
        "--time=00:20:00",
        "--job-name=qcsc-lease-x-1",
        f"--chdir={tmp_path}",
        f"--output={tmp_path / 'output.out'}",
        "--export=NONE",
        "--mpi=pmix",
    ):
        assert option in cmd
    assert cmd[-4:] == ["/bin/bash", str(tmp_path / "step.sh"), "--block", "10"]


def test_single_launcher_step_has_no_mpi_options(tmp_path: Path):
    cmd = build_step_command(
        job_id="1",
        step_name="s",
        work_dir=tmp_path,
        exec_profile=_profile(launcher="single", ompthreads=None, arguments=[]),
        memory="1G",
        script=tmp_path / "step.sh",
    )

    assert "--mpi=pmix" not in cmd
    assert not any(c.startswith("--cpus-per-task") for c in cmd)
    assert cmd[-2:] == ["/bin/bash", str(tmp_path / "step.sh")]


def test_only_the_mvp_options_are_allowed():
    assert disallowed_step_options(["--mpi=pmix"]) == []
    assert disallowed_step_options(["--mpi=pmix", "--mem=10G", "--cpus-per-task=36"]) == [
        "--mem=10G",
        "--cpus-per-task=36",
    ]
    assert disallowed_holder_directives(["--reservation=r1", "--qos=high", "--hold"]) == []
    assert disallowed_holder_directives(["--time=10", "--gres=gpu:1"]) == [
        "--time=10",
        "--gres=gpu:1",
    ]


def test_step_script_sets_up_the_node_environment(tmp_path: Path):
    text = render_step_script(work_dir=tmp_path, exec_profile=_profile(), executable="/opt/diag")

    assert "step.id" in text
    assert "getent passwd" in text and "export HOME" in text
    assert ". /etc/profile" in text
    assert "module load cuda/13.2\nmodule load nvhpc/26.5\n" in text
    assert "unset OPENBLAS_CORETYPE" in text
    assert 'export UCX_TLS="rc,cuda"' in text
    assert text.rstrip().endswith('exec "${QCSC_PREFECT_EXECUTABLE}" "$@"')
    subprocess.run(["/bin/bash", "-n", "/dev/stdin"], input=text, text=True, check=True)


def test_step_script_records_the_step_id_rebuilds_home_and_passes_arguments(tmp_path: Path):
    program = tmp_path / "solver.sh"
    program.write_text('#!/bin/bash\necho "home=$HOME user=$USER args=$*"\n')
    program.chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(
        render_step_script(
            work_dir=tmp_path,
            exec_profile=_profile(modules=[], pre_commands=[], environments={}),
            executable=str(program),
        )
    )

    # As srun --export=NONE starts it: no HOME, USER or LOGNAME.
    out = subprocess.run(
        [
            "/usr/bin/env",
            "-i",
            "PATH=/usr/bin:/bin",
            "SLURM_JOB_ID=7",
            "SLURM_STEP_ID=3",
            "/bin/bash",
            str(script),
            "--x",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert (tmp_path / "step.id").read_text() == "7.3\n"
    assert "args=--x 1" in out
    home = out.split("home=")[1].split()[0]
    assert home.startswith("/") and home != str(tmp_path)


def test_step_script_stops_on_a_missing_executable(tmp_path: Path):
    script = tmp_path / "step.sh"
    script.write_text(
        render_step_script(
            work_dir=tmp_path,
            exec_profile=_profile(modules=[], pre_commands=[], environments={}),
            executable=str(tmp_path / "missing"),
        )
    )

    result = subprocess.run(
        ["/bin/bash", str(script)], cwd=tmp_path, capture_output=True, text=True
    )

    assert result.returncode == 127
    assert "preflight failed" in result.stderr


def _start_holder(tmp_path: Path, ttl: int, poll: int) -> subprocess.Popen:
    holder = tmp_path / "holder.sh"
    holder.write_text(render_holder_script())
    env = {"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "9"}
    return subprocess.Popen(
        ["/bin/bash", str(holder), str(tmp_path), str(ttl), str(poll)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_holder_ends_on_the_stop_file(tmp_path: Path):
    proc = _start_holder(tmp_path, ttl=30, poll=1)
    deadline = time.monotonic() + 10
    while not (tmp_path / "started").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert (tmp_path / "started").read_text().startswith("9 ")
    (tmp_path / "stop").touch()

    assert proc.wait(timeout=10) == 0
    assert "stop file" in proc.stdout.read()


def test_holder_ends_when_the_heartbeat_stops(tmp_path: Path):
    (tmp_path / "heartbeat").write_text("1\n")
    proc = _start_holder(tmp_path, ttl=2, poll=1)
    # A changing heartbeat keeps it alive.
    for n in range(2, 6):
        time.sleep(1)
        (tmp_path / "heartbeat").write_text(f"{n}\n")
        assert proc.poll() is None
    started = time.monotonic()

    assert proc.wait(timeout=15) == 3
    assert time.monotonic() - started < 10
    assert "heartbeat unchanged" in proc.stderr.read()


def test_holder_script_is_valid_bash():
    subprocess.run(
        ["/bin/bash", "-n", "/dev/stdin"], input=render_holder_script(), text=True, check=True
    )
