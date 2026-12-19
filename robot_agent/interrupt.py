"""Cancel an in-flight provider task without moving SQLite off the caller."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


class Interrupted(Exception):
    """A new speaker turn superseded the current operation."""


async def until_interrupted(
    operation: Coroutine[Any, Any, Any], cancelled: Callable[[], bool]
):
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            if cancelled():
                raise Interrupted
            await asyncio.wait({task}, timeout=0.02)
        # The caller records reported usage before its final cancellation
        # check. Retrieve completed tasks even if speech has just started.
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
