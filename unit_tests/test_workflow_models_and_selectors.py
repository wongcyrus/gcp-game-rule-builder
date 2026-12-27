from __future__ import annotations

from workflow.models import CombinedValidationResult, TestResult, ValidationResult
from workflow.selectors import (
    select_action,
    select_loop_action,
    select_skip_answer_action,
)


def _combined(*, val_ok: bool, test_ok: bool, retry_count: int = 0, max_retries: int = 3):
    return CombinedValidationResult(
        validation=ValidationResult(
            is_valid=val_ok,
            reason="ok" if val_ok else "bad",
            task_id="t1",
            task_directory="/tmp/t1",
        ),
        test=TestResult(
            is_valid=test_ok,
            reason="ok" if test_ok else "bad",
            task_id="t1",
            task_directory="/tmp/t1",
        ),
        retry_count=retry_count,
        max_retries=max_retries,
    )


def test_combined_validation_result_decisions() -> None:
    assert _combined(val_ok=True, test_ok=True).should_keep is True
    assert _combined(val_ok=True, test_ok=True).should_retry is False
    assert _combined(val_ok=True, test_ok=False, retry_count=1, max_retries=3).should_keep is False
    assert _combined(val_ok=True, test_ok=False, retry_count=1, max_retries=3).should_retry is True
    assert _combined(val_ok=False, test_ok=False, retry_count=3, max_retries=3).should_retry is False


def test_workflow_selectors() -> None:
    keep = _combined(val_ok=True, test_ok=True)
    retry = _combined(val_ok=True, test_ok=False, retry_count=1, max_retries=3)
    exhausted = _combined(val_ok=True, test_ok=False, retry_count=3, max_retries=3)

    assert select_action(keep, ["keep", "remove"]) == ["keep"]
    assert select_action(retry, ["keep", "remove"]) == ["remove"]
    assert select_skip_answer_action(keep, ["check_loop", "complete"]) == ["complete"]
    assert select_skip_answer_action(retry, ["check_loop", "complete"]) == ["check_loop"]
    assert select_loop_action(retry, ["fix", "complete"]) == ["fix"]
    assert select_loop_action(exhausted, ["fix", "complete"]) == ["complete"]
