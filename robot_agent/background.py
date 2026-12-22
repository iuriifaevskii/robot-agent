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
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        future.set_result(work())
    except Exception as exc:
        # Not handled here: result() raises it again on the main thread.
        future.set_exception(exc)
    finally:
        asyncio.set_event_loop(None)
        loop.close()
