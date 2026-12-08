from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SubmitError(RuntimeError):
    """Raised when job submission fails."""


class WaitTimeout(RuntimeError):
    """Raised when waiting for final job status times out."""


class CancelError(RuntimeError):
    """Raised when job cancellation fails."""


async def run_command(
    *args: str,
    cwd: Path | None = None,
    env: Mapping[str, str | None] | None = None,
    timeout: float | None = None,
) -> str:
    """Run a Slurm command asynchronously and return decoded stdout.

    Args:
        *args: Command and arguments passed to
            `asyncio.create_subprocess_exec`.
        cwd: Optional working directory for the subprocess.
        env: Extra environment variables for the subprocess only, added to this
            process's environment; a value of None removes the variable. They never
            appear in the command line.
        timeout: Optional seconds to wait for the command. On expiry the command is
            killed and RuntimeError is raised.

    Returns:
        Standard output decoded with replacement for invalid bytes.

    Raises:
        RuntimeError: If the command exits with a non-zero return code, or does not
            finish within ``timeout``. The error message includes decoded stdout and
            stderr for diagnostics.
    """

    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd) if cwd else None,
        env=_merged_environment(env) if env else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"Command timed out after {timeout} s: {' '.join(args)}") from None
    out = (out_b or b"").decode(errors="replace")
    err = (err_b or b"").decode(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(args)} rc={proc.returncode}\nstdout:\n{out}\nstderr:\n{err}"
        )
    return out


def _merged_environment(env: Mapping[str, str | None]) -> dict[str, str]:
    merged = dict(os.environ)
    for key, value in env.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class SubmitResult:
    """Submission result returned after a scheduler accepts a batch script.

    Attributes:
        job_id: Scheduler job id parsed from the submission command output.
        raw_output: Raw, stripped stdout emitted by the submission command.
    """

    job_id: str
    raw_output: str


def parse_scontrol_fields(line: str) -> dict[str, str]:
    """Key=value fields of one ``scontrol show ... -o`` line."""

    fields: dict[str, str] = {}
    for token in line.split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def is_terminal_state(state: str) -> bool:
    """Whether a Slurm job or step state is final (``CANCELLED by 123`` counts)."""

    return bool(state.strip()) and _is_terminal_state(state)


def _is_terminal_state(state: str) -> bool:
    normalized = state.strip().split()[0].rstrip("+")
    return normalized in {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "TIMEOUT",
    }


class SlurmRuntime:
    """Async runtime wrapper for Slurm scheduler commands.

    This class is the low-level boundary around ``sbatch``, ``scontrol``,
    ``sacct``, and ``scancel``. Workflow code usually calls
    `qcsc_prefect_executor.slurm.run.run_slurm_job` or
    `qcsc_prefect_executor.from_blocks.run_job_from_blocks` instead.
    """

    def __init__(self):
        # Initialize the logger attribute for the class
        self.logger = logging.getLogger(self.__class__.__name__)

    async def submit(
        self,
        script_path: Path,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str | None] | None = None,
        options: tuple[str, ...] = (),
        timeout: float | None = None,
    ) -> SubmitResult:
        """Submit a Slurm batch script with ``sbatch --parsable``.

        Args:
            script_path: Path to the generated Slurm script.
            cwd: Optional working directory for ``sbatch``.
            env: Extra environment variables for ``sbatch`` only; None removes one.
                sbatch passes its environment to the job, so SPANK plugins and the job
                script see them too, while the script file does not contain them.
            options: ``sbatch`` command-line options. They take precedence over the
                ``SBATCH_*`` environment variables and the script's directives.
            timeout: Optional seconds to wait for ``sbatch``. A command that does not
                answer in time raises SubmitError; the job may still have been accepted.

        Returns:
            Parsed submission payload containing the Slurm job id.

        Raises:
            SubmitError: If ``sbatch`` fails, does not answer in time, or the job id cannot
                be parsed.
        """

        extra = {"timeout": timeout} if timeout is not None else {}
        try:
            stdout = await run_command(
                "sbatch", "--parsable", *options, str(script_path), cwd=cwd, env=env, **extra
            )
        except Exception as e:
            raise SubmitError(f"sbatch failed for {script_path}") from e

        out = stdout.strip()
        if not out:
            raise SubmitError("sbatch returned empty stdout; cannot parse job id.")
        job_id = out.split(";", 1)[0].strip()
        if not job_id:
            raise SubmitError(f"Failed to parse Slurm job id from sbatch output: {out}")
        return SubmitResult(job_id=job_id, raw_output=out)

    async def wait_final_status(
        self,
        job_id: str,
        *,
        watch_poll_interval: float = 10.0,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Poll ``scontrol``, falling back to ``sacct`` when no job is available.

        A matching controller record is sufficient while a job is pending or
        running, so Slurm accounting is not required during normal execution.
        Scheduler query failures retain the existing retry/fallback behavior.
        The returned fields are ``JobID``, ``State``, ``ExitCode``, ``Elapsed``,
        ``AllocCPUS``, and ``NodeList``.

        Args:
            job_id: Slurm job id to watch.
            watch_poll_interval: Seconds to wait between scheduler queries.
            timeout_seconds: Optional maximum wait time.

        Returns:
            Normalized terminal status for the batch job.

        Raises:
            WaitTimeout: If ``timeout_seconds`` elapses before a terminal state.
        """

        start = asyncio.get_running_loop().time()
        try:
            while True:
                if timeout_seconds is not None:
                    if asyncio.get_running_loop().time() - start > timeout_seconds:
                        raise WaitTimeout(f"timeout waiting for job_id={job_id}")
                try:
                    stdout = await run_command("scontrol", "show", "job", "-o", job_id)
                    found_job = False
                    if stdout.strip():
                        # scontrol -o gives a single line of space-separated key=value pairs per job
                        for line in stdout.strip().split("\n"):
                            job_data = parse_scontrol_fields(line)

                            if job_data.get("JobId") != job_id or not job_data.get("JobState"):
                                continue
                            found_job = True

                            # Map scontrol fields to your required dictionary keys
                            # Note: scontrol uses 'JobId', 'JobState',
                            # 'ExitCode', 'RunTime', 'NumCPUs', 'NodeList'
                            out = {
                                "JobID": job_data.get("JobId", job_id),
                                "State": job_data.get("JobState", "UNKNOWN"),
                                "ExitCode": job_data.get("ExitCode", "0:0"),
                                "Elapsed": job_data.get("RunTime", "0:00"),
                                "AllocCPUS": job_data.get(
                                    "NumCPUs", job_data.get("AllocCPUS", "0")
                                ),
                                "NodeList": job_data.get("NodeList", ""),
                            }

                            # Check if job finished
                            if _is_terminal_state(out["State"]):
                                exit_code = out["ExitCode"].split(":")[0]
                                self.logger.info(
                                    f"Job {job_id} finished with state {out['State']} "
                                    f"and exit code {exit_code}"
                                )
                                return out
                    if found_job:
                        await asyncio.sleep(watch_poll_interval)
                        continue
                except Exception as e:
                    self.logger.warning(f"scontrol command failed for job {job_id}: {e}")

                try:
                    stdout = await run_command(
                        "sacct",
                        "-j",
                        job_id,
                        "--format=JobID,State,ExitCode,Elapsed,AllocCPUS,NodeList",
                        "--parsable2",
                        "--noheader",
                    )

                    if stdout.strip():
                        for line in stdout.strip().split("\n"):
                            fields = line.split("|")
                            if len(fields) < 6 or fields[0].strip() != job_id:
                                continue
                            if not fields[1].strip():
                                continue

                            out = {
                                "JobID": fields[0],
                                "State": fields[1],
                                "ExitCode": fields[2],
                                "Elapsed": fields[3],
                                "AllocCPUS": fields[4],
                                "NodeList": fields[5],
                            }

                            # Check if job finished
                            if _is_terminal_state(out["State"]):
                                exit_code = out["ExitCode"].split(":")[0]
                                self.logger.info(
                                    f"Job {job_id} finished with state {out['State']} "
                                    f"and exit code {exit_code}"
                                )
                                return out
                except Exception as e:
                    self.logger.warning(f"sacct command failed for job {job_id}: {e}")

                await asyncio.sleep(watch_poll_interval)

        except asyncio.CancelledError:
            await run_command("scancel", job_id)
            return {}

    async def cancel(self, job_id: str, *, timeout: float | None = None) -> None:
        """Cancel a Slurm job, or one step of it (``<job>.<step>``), using ``scancel``.

        Args:
            job_id: Target Slurm job id or step id.
            timeout: Optional seconds to wait for ``scancel``.

        Raises:
            CancelError: If ``scancel`` exits with an error or does not answer in time.
        """

        extra = {"timeout": timeout} if timeout is not None else {}
        try:
            await run_command("scancel", job_id, **extra)
        except Exception as e:
            raise CancelError(f"scancel failed for job_id={job_id}") from e

    async def query_job(self, job_id: str, *, timeout: float | None = None) -> JobInfo:
        """State of a job from ``scontrol``, or from ``sacct`` once the controller forgot it.

        A query that fails gives ``state == UNKNOWN``; it is never read as an ended job.

        Args:
            job_id: Slurm job id.
            timeout: Optional seconds for the whole query: ``scontrol`` and the ``sacct``
                fallback share it.
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        forgotten = False
        try:
            stdout = await run_command(
                "scontrol", "show", "job", "-o", job_id, timeout=_left(deadline)
            )
            for line in stdout.splitlines():
                fields = parse_scontrol_fields(line)
                if fields.get("JobId") == job_id and fields.get("JobState"):
                    return _job_info_from_scontrol(job_id, fields)
            forgotten = True
        except Exception as e:
            forgotten = "invalid job id" in str(e).lower()
            if not forgotten:
                self.logger.warning(f"scontrol failed for job {job_id}: {e}")
        left = _left(deadline)
        if not forgotten or (left is not None and left <= 0):
            return JobInfo(job_id=job_id, state=UNKNOWN)
        return await self._sacct_row(job_id, timeout=left, allocation_only=True)

    async def query_step(
        self, job_id: str, *, step_name: str, timeout: float | None = None
    ) -> JobInfo:
        """State of the step named ``step_name`` of a job, from ``sacct``.

        Returns ``state == UNKNOWN`` when ``sacct`` fails or does not list the step yet.
        ``job_id`` of the result is the step id (``<job>.<step>``) when it is known.
        """

        try:
            stdout = await run_command(
                "sacct",
                "-j",
                job_id,
                "--format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,NodeList",
                "--parsable2",
                "--noheader",
                timeout=timeout,
            )
        except Exception as e:
            self.logger.warning(f"sacct failed for job {job_id}: {e}")
            return JobInfo(job_id=job_id, state=UNKNOWN)
        rows = [line.split("|") for line in stdout.splitlines() if line.strip()]
        steps = [row for row in rows if len(row) >= 7 and row[1].strip() == step_name]
        if not steps:
            return JobInfo(job_id=job_id, state=UNKNOWN)
        row = steps[-1]
        return JobInfo(
            job_id=row[0],
            state=row[2] or UNKNOWN,
            exit_code=row[3],
            elapsed=row[4],
            node_list=row[6],
        )

    async def find_jobs_by_name(
        self, job_name: str, *, timeout: float | None = None
    ) -> list[str] | None:
        """Ids of this user's jobs named ``job_name`` that Slurm still lists, or None if
        ``squeue`` failed."""

        try:
            stdout = await run_command(
                "squeue", "-h", "--me", "-n", job_name, "-o", "%i", timeout=timeout
            )
        except Exception as e:
            self.logger.warning(f"squeue failed for job name {job_name}: {e}")
            return None
        return [line.strip() for line in stdout.splitlines() if line.strip()]

    async def _sacct_row(
        self, job_id: str, *, timeout: float | None, allocation_only: bool
    ) -> JobInfo:
        args = [
            "sacct",
            "-j",
            job_id,
            "--format=JobID,State,ExitCode,Elapsed,NodeList",
            "--parsable2",
            "--noheader",
        ]
        if allocation_only:
            args.append("-X")
        try:
            stdout = await run_command(*args, timeout=timeout)
        except Exception as e:
            self.logger.warning(f"sacct failed for job {job_id}: {e}")
            return JobInfo(job_id=job_id, state=UNKNOWN)
        for line in stdout.splitlines():
            fields = line.split("|")
            if len(fields) >= 5 and fields[0].strip() == job_id and fields[1].strip():
                return JobInfo(
                    job_id=job_id,
                    state=fields[1],
                    exit_code=fields[2],
                    elapsed=fields[3],
                    node_list=fields[4],
                )
        return JobInfo(job_id=job_id, state=UNKNOWN)


def _left(deadline: float | None) -> float | None:
    """Seconds until ``deadline`` (a ``time.monotonic()`` value), or None for no deadline."""

    return None if deadline is None else deadline - time.monotonic()


UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class JobInfo:
    """What Slurm reported about a job or a step.

    Attributes:
        job_id: Job id, or ``<job>.<step>`` for a step.
        state: Slurm state, for example ``RUNNING`` or ``CANCELLED by 123``; ``UNKNOWN``
            when the query failed or Slurm did not list the job.
        exit_code: ``<code>:<signal>`` as Slurm reports it.
        elapsed: Run time so far, in Slurm's time format.
        time_limit: Time limit, in Slurm's time format (scontrol only).
        node_list: Allocated nodes.
        memory: Allocated memory from ``AllocTRES`` (for example ``400000M``; scontrol only).
    """

    job_id: str
    state: str
    exit_code: str = ""
    elapsed: str = ""
    time_limit: str = ""
    node_list: str = ""
    memory: str = ""

    @property
    def known(self) -> bool:
        """Whether Slurm answered."""

        return self.state != UNKNOWN

    @property
    def terminal(self) -> bool:
        """Whether the state is final."""

        return self.known and is_terminal_state(self.state)

    def time_left_seconds(self) -> int | None:
        """Seconds until the time limit, or None if not known (unlimited, not started)."""

        limit = parse_slurm_duration(self.time_limit)
        used = parse_slurm_duration(self.elapsed)
        if limit is None or used is None:
            return None
        return limit - used


def _job_info_from_scontrol(job_id: str, fields: dict[str, str]) -> JobInfo:
    tres = fields.get("AllocTRES") or fields.get("TRES") or ""
    memory = ""
    for item in tres.split(","):
        if item.startswith("mem="):
            memory = item[len("mem=") :]
    return JobInfo(
        job_id=job_id,
        state=fields.get("JobState", UNKNOWN),
        exit_code=fields.get("ExitCode", ""),
        elapsed=fields.get("RunTime", ""),
        time_limit=fields.get("TimeLimit", ""),
        node_list=fields.get("NodeList", ""),
        memory=memory,
    )


def parse_slurm_duration(text: str) -> int | None:
    """Seconds of a Slurm duration (``[days-]hours:minutes:seconds``, ``minutes:seconds``,
    ``minutes``), or None for ``UNLIMITED``, ``INVALID``, empty or unparsable text."""

    text = (text or "").strip()
    if not text or not text[0].isdigit():
        return None
    days = 0
    if "-" in text:
        day_text, text = text.split("-", 1)
        if not day_text.isdigit():
            return None
        days = int(day_text)
    parts = text.split(":")
    if not all(part.isdigit() for part in parts) or len(parts) > 3:
        return None
    numbers = [int(part) for part in parts]
    if len(numbers) == 1:
        seconds = numbers[0] * 60 if days == 0 else numbers[0] * 3600
    elif len(numbers) == 2:
        seconds = numbers[0] * 3600 + numbers[1] * 60 if days else numbers[0] * 60 + numbers[1]
    else:
        seconds = numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    return days * 86400 + seconds


def parse_slurm_memory(text: str) -> int | None:
    """Bytes of a Slurm memory size (``400000M``, ``300G``; no unit means MB), or None."""

    text = (text or "").strip().upper()
    if not text:
        return None
    units = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    unit = units.get(text[-1])
    number = text[:-1] if unit else text
    try:
        value = float(number)
    except ValueError:
        return None
    return int(value * (unit or units["M"]))
