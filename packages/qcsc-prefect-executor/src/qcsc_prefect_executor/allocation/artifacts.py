"""Prefect table artifacts of an allocation lease.

An artifact is a record, not a result: it is made only inside a Prefect run, and a slow
Prefect API never holds a solve or the release of the holder for longer than a timeout.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from typing import Any


def in_prefect_run() -> bool:
    try:
        from prefect.context import FlowRunContext, TaskRunContext

        return TaskRunContext.get() is not None or FlowRunContext.get() is not None
    except Exception:
        return False


async def create_table_artifact_within(key: str, row: dict[str, Any], *, timeout: float) -> None:
    """One table artifact of ``row`` under ``key``, inside a Prefect run only.

    The upload runs in a daemon thread of its own, not in the loop's executor: a slow API must
    not hold the next solve, nor the end of an ``asyncio.run`` that waits for its executor's
    threads. Raises the upload's error, or ``TimeoutError`` after ``timeout`` seconds (the
    upload may then still finish in its thread).
    """

    if not in_prefect_run():
        return
    from prefect.artifacts import create_table_artifact

    loop = asyncio.get_running_loop()
    done: asyncio.Future = loop.create_future()

    def settle(error: BaseException | None) -> None:
        if not done.done():
            if error is None:
                done.set_result(None)
            else:
                done.set_exception(error)

    def upload() -> None:
        error: BaseException | None = None
        try:
            created = create_table_artifact(table=[list(row.keys()), list(row.values())], key=key)
            if asyncio.iscoroutine(created):
                asyncio.run(created)
        except BaseException as exc:
            error = exc
        try:
            loop.call_soon_threadsafe(settle, error)
        except RuntimeError:  # the loop has ended; nobody waits any more
            pass

    context = contextvars.copy_context()  # the Prefect run context
    threading.Thread(
        target=context.run, args=(upload,), name=f"artifact-{key}", daemon=True
    ).start()
    await asyncio.wait_for(done, timeout=timeout)
