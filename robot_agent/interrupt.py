"""Cancel an in-flight provider task without moving SQLite off the caller."""

import asyncio
from collections.abc import Callable, Coroutine
from contextlib import suppress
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
        if cancelled():
            raise Interrupted
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
