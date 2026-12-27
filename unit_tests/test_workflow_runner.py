from __future__ import annotations

from pathlib import Path

from workflow import runner
from workflow.models import TestResult, ValidationResult


def test_graceful_stop_controller_stop_file(tmp_path: Path) -> None:
    stop_file = tmp_path / ".workflow-stop"
    ctrl = runner.GracefulStopController(str(stop_file))
    assert ctrl.stop_requested is False
    stop_file.write_text("stop", encoding="utf-8")
    assert ctrl.stop_requested is True

    ctrl2 = runner.GracefulStopController(None)
    assert ctrl2.stop_requested is False
    ctrl2.request_stop()
    assert ctrl2.stop_requested is True


def test_fairness_review_fingerprint_changes_on_watched_file_edit(tmp_path: Path) -> None:
    task_dir = tmp_path / "001_task"
    task_dir.mkdir()
    (task_dir / "session.json").write_text('{"a": 1}', encoding="utf-8")
    (task_dir / "instruction.md").write_text("hello", encoding="utf-8")

    fp1 = runner._fairness_review_fingerprint(task_dir)
    (task_dir / "instruction.md").write_text("hello world", encoding="utf-8")
    fp2 = runner._fairness_review_fingerprint(task_dir)
    assert fp1 != fp2


def test_failure_signature_normalizes_ephemeral_ids() -> None:
    val = ValidationResult(
        is_valid=True, reason="ok", task_id="001_t", task_directory="/tmp/001_t"
    )
    t1 = TestResult(
        is_valid=False,
        reason="Bucket gcp-game-apple-123 not found in projects/proj-a/buckets/b-456",
        task_id="001_t",
        task_directory="/tmp/001_t",
    )
    t2 = TestResult(
        is_valid=False,
        reason="Bucket gcp-game-zebra-999 not found in projects/proj-b/buckets/b-789",
        task_id="001_t",
        task_directory="/tmp/001_t",
    )
    assert runner._failure_signature("full_answer", val, t1) == runner._failure_signature(
        "full_answer", val, t2
    )


def test_classify_failure_stage() -> None:
    val_bad_tf = ValidationResult(
        is_valid=False, reason="answer.tf failed terraform validate", task_id="001_t", task_directory="/tmp/001_t"
    )
    val_bad_instr = ValidationResult(
        is_valid=False, reason="instruction.md missing placeholder", task_id="001_t", task_directory="/tmp/001_t"
    )
    val_ok = ValidationResult(
        is_valid=True, reason="ok", task_id="001_t", task_directory="/tmp/001_t"
    )
    test_bad = TestResult(
        is_valid=False, reason="test_05_check.py AssertionError", task_id="001_t", task_directory="/tmp/001_t"
    )
    assert runner.classify_failure_stage(val_bad_tf, test_bad) == "tf"
    assert runner.classify_failure_stage(val_bad_instr, test_bad) == "instruction"
    assert runner.classify_failure_stage(val_ok, test_bad) == "check_test"
