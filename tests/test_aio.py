import asyncio

import pytest

from ragdiff.aio import run_async


def test_returns_the_result() -> None:
    async def main() -> int:
        await asyncio.sleep(0)
        return 5

    assert run_async(main()) == 5


def test_error_cancels_the_tasks_that_are_left() -> None:
    cancelled = []

    async def wait() -> None:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def main() -> None:
        task = asyncio.create_task(wait())
        await asyncio.sleep(0)
        assert not task.done()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_async(main())
    assert cancelled == [True]
