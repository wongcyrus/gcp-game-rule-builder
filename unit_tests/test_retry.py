from __future__ import annotations

import pytest

from workflow.models import BudgetExceededError, SessionExpiredError
from workflow.retry import (
    async_call_with_transient_vertex_retry,
    call_with_transient_vertex_retry,
    is_transient_vertex_error,
)


def test_is_transient_vertex_error_classification() -> None:
    assert is_transient_vertex_error(RuntimeError("429 RESOURCE_EXHAUSTED")) is True
    assert is_transient_vertex_error(RuntimeError("503 ServiceUnavailable")) is True
    assert is_transient_vertex_error(RuntimeError("PermissionDenied")) is False
    assert is_transient_vertex_error(BudgetExceededError("over $50")) is False
    assert is_transient_vertex_error(SessionExpiredError("expired")) is False


def test_call_with_transient_vertex_retry_succeeds_after_transient_error() -> None:
    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("503 UNAVAILABLE")
        return "ok"

    res = call_with_transient_vertex_retry(
        flaky,
        max_attempts=3,
        base_delay_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    assert res == "ok"
    assert attempts["n"] == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.asyncio
async def test_async_call_with_transient_vertex_retry_does_not_retry_non_transient() -> None:
    attempts = {"n": 0}

    async def bad():
        attempts["n"] += 1
        raise RuntimeError("400 INVALID_ARGUMENT")

    async def noop_sleep(_: float) -> None:
        return None

    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        await async_call_with_transient_vertex_retry(
            bad,
            max_attempts=3,
            sleep_fn=noop_sleep,
        )
    assert attempts["n"] == 1
