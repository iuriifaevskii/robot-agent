"""Run one blocking provider call off the main thread.

SQLite, reports and chat state stay with the caller, which collects the result.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import Future
from threading import Thread
from typing import Any


def start(work: Callable[[], Any]) -> Future:
    """Start work and return its future. A daemon thread never delays exit."""
    future: Future = Future()
    Thread(target=_run, args=(work, future), name="background", daemon=True).start()
    return future


def _run(work: Callable[[], Any], future: Future) -> None:
    # Resolve the future even on cancellation or failure to create the loop.
    try:
        with asyncio.Runner():
            result = work()
    except BaseException as exc:
        future.set_exception(exc)
    else:
        future.set_result(result)
