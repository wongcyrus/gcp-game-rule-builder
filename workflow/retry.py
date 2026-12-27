"""Transient Vertex AI / Gemini retry helpers for resilient ADK agent calls."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
import time
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

TRANSIENT_VERTEX_ERROR_TOKENS: tuple[str, ...] = (
    "ResourceExhausted",
    "RESOURCE_EXHAUSTED",
    "ServiceUnavailable",
    "UNAVAILABLE",
    "InternalServerError",
    "INTERNAL",
    "DeadlineExceeded",
    "DEADLINE_EXCEEDED",
    "TooManyRequests",
    "429",
    "503",
    "500",
    "504",
    "ReadTimeout",
    "ConnectTimeout",
    "RemoteProtocolError",
    "ConnectionResetError",
    "ServerDisconnectedError",
)

_NON_RETRYABLE_CLASS_NAMES = frozenset(
    {"BudgetExceededError", "SessionExpiredError", "WorkflowStopRequested"}
)
_NON_RETRYABLE_TOKENS: tuple[str, ...] = (
    "PermissionDenied",
    "PERMISSION_DENIED",
    "InvalidArgument",
    "INVALID_ARGUMENT",
    "Unauthenticated",
    "UNAUTHENTICATED",
)


def _iter_exception_chain(exc: BaseException):
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def is_transient_vertex_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its cause chain) is a transient Vertex AI / Gemini API fault."""
    chain = list(_iter_exception_chain(exc))
    for item in chain:
        if isinstance(item, (KeyboardInterrupt, SystemExit)):
            return False
        cls_name = type(item).__name__
        if cls_name in _NON_RETRYABLE_CLASS_NAMES:
            return False
        code = getattr(item, "code", None)
        status_code = getattr(item, "status_code", None)
        combined = f"{cls_name} {code or ''} {status_code or ''} {item}"
        if any(tok in combined for tok in _NON_RETRYABLE_TOKENS):
            return False

    for item in chain:
        cls_name = type(item).__name__
        code = getattr(item, "code", None)
        status_code = getattr(item, "status_code", None)
        combined = f"{cls_name} {code or ''} {status_code or ''} {item}"
        if any(tok in combined for tok in TRANSIENT_VERTEX_ERROR_TOKENS):
            return True
    return False


def call_with_transient_vertex_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 3.0,
    on_retry: Callable[[int, BaseException], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    label: str = "vertex_call",
) -> T:
    """Execute ``fn()`` with exponential backoff on transient Vertex AI failures."""
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except BaseException as exc:
            if attempt >= attempts or not is_transient_vertex_error(exc):
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "%s hit transient Vertex AI error (%s); retrying %d/%d in %.1fs",
                label,
                exc,
                attempt + 1,
                attempts,
                delay,
            )
            if on_retry is not None:
                on_retry(attempt, exc)
            if delay > 0:
                sleep_fn(delay)
    raise AssertionError("Unreachable retry loop termination")


async def async_call_with_transient_vertex_retry(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 3.0,
    on_retry: Callable[[int, BaseException], None] | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    label: str = "vertex_async_call",
) -> T:
    """Execute awaitable ``fn()`` with exponential backoff on transient Vertex AI failures."""
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            return await fn()
        except BaseException as exc:
            if attempt >= attempts or not is_transient_vertex_error(exc):
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logger.warning(
                "%s hit transient Vertex AI error (%s); retrying %d/%d in %.1fs",
                label,
                exc,
                attempt + 1,
                attempts,
                delay,
            )
            if on_retry is not None:
                on_retry(attempt, exc)
            if delay > 0:
                await sleep_fn(delay)
    raise AssertionError("Unreachable async retry loop termination")
