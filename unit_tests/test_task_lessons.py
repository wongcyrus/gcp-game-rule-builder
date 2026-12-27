from __future__ import annotations

from pathlib import Path

from agents.task_lessons import TaskLessonsMemory, distill_lessons_from_failure


def test_distill_lessons_from_failure_categories() -> None:
    lessons = distill_lessons_from_failure(
        "wrong_answer",
        "falsely PASSED on wrong_answer.tf; gcloud CLI found in instruction.md",
    )
    categories = {cat for cat, _ in lessons}
    assert "wrong_answer" in categories
    assert "instruction" in categories


def test_task_lessons_memory_atomic_persistence_and_prompt(tmp_path: Path) -> None:
    mem_path = tmp_path / "task_lessons.json"
    mem = TaskLessonsMemory(memory_file=mem_path)
    assert len(mem.lessons) >= 5  # baseline pinned lessons

    added = mem.record_from_failure(
        "validate",
        "Resource uses google_project_iam_policy which is forbidden",
    )
    assert len(added) >= 1
    assert mem_path.exists()

    mem2 = TaskLessonsMemory(memory_file=mem_path)
    prompt = mem2.format_for_prompt()
    assert "LEARNED PITFALLS" in prompt
