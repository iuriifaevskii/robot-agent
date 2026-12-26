"""Cancel an in-flight provider task without moving SQLite off the caller."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


class Interrupted(Exception):
    """The current operation is no longer authorized or valid."""


async def until_interrupted(
    operation: Coroutine[Any, Any, Any],
    cancelled: Callable[[], bool],
    on_wait: Callable[[], None] | None = None,
):
    """Run until completion or cancellation, including loss of face access.

    on_wait may block to play a short cue. The reply could not start before
    the cue ends anyway.
    """
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            if cancelled():
                raise Interrupted
            if on_wait:
                on_wait()
            await asyncio.wait({task}, timeout=0.02)
        # The caller records reported usage before its final cancellation
        # check. Retrieve completed tasks even if access just changed.
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
