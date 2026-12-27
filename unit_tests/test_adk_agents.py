from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.gcp_task_fixer_agent import create_fixer_agent, get_fixer_instructions
from agents.gcp_task_generator_agent import (
    create_generator_agent,
    get_generator_instructions,
)
from agents.gcp_task_idea_agent import (
    GcpTaskConcept,
    TaskIdeasMemory,
    TaskVariation,
    clear_last_saved_concept,
    create_idea_agent,
    get_last_saved_concept,
    save_gcp_task_concept,
)
from agents.gcp_task_reviewer_agent import (
    TaskFairnessReview,
    create_reviewer_agent,
    review_task_fairness,
)


def _sample_concept() -> GcpTaskConcept:
    return GcpTaskConcept(
        concept="Pub/Sub Dead-Letter Topic Redrive",
        tags=["pubsub", "messaging"],
        description="Configure a Pub/Sub subscription with a dead-letter topic.",
        variations=[
            TaskVariation(
                task_id="010_pubsub_dlq_beginner",
                difficulty="BEGINNER",
                title="Basic Pub/Sub DLQ",
                objective="Create a subscription with dead-letter policy.",
                key_skills=["pubsub", "iam"],
                estimated_time=15,
                task_type="create",
            ),
            TaskVariation(
                task_id="011_pubsub_dlq_intermediate",
                difficulty="INTERMEDIATE",
                title="Fix Pub/Sub DLQ Retry",
                objective="Fix broken ack deadline and DLQ max attempts.",
                key_skills=["pubsub"],
                estimated_time=25,
                task_type="modify",
            ),
            TaskVariation(
                task_id="012_pubsub_dlq_advanced",
                difficulty="ADVANCED",
                title="Debug Pub/Sub DLQ Permissions",
                objective="Debug missing publisher role on DLQ topic.",
                key_skills=["pubsub", "iam"],
                estimated_time=35,
                task_type="debug",
            ),
        ],
    )


def test_task_ideas_memory_save_load_and_used_ids(tmp_path: Path) -> None:
    clear_last_saved_concept()
    assert get_last_saved_concept() is None

    concept = _sample_concept()
    res = save_gcp_task_concept(
        concept=concept.concept,
        tags=concept.tags,
        description=concept.description,
        variations=[v.model_dump() for v in concept.variations],
    )
    assert res["status"] == "saved"
    assert get_last_saved_concept() == concept

    mem_file = tmp_path / "task_ideas_memory.json"
    mem = TaskIdeasMemory(memory_file=mem_file)
    mem.record_success(
        concept,
        tf_resource_types=["google_pubsub_topic", "google_pubsub_subscription"],
        gcp_services=["pubsub"],
    )
    assert "010_pubsub_dlq_beginner" in mem.all_used_task_ids()

    mem2 = TaskIdeasMemory(memory_file=mem_file)
    mem2.load()
    assert concept.concept in mem2.generated_ideas

    mem2.record_failure("Broken Concept", "timeout", permanent=True)
    assert "Broken Concept" in mem2.failed_ideas
    mem2.remove_concept("Broken Concept")
    assert "Broken Concept" not in mem2.failed_ideas


def test_adk_agent_factories_create_llm_agents() -> None:
    idea_agent = create_idea_agent()
    assert idea_agent.name == "GcpTaskIdeaAgent"
    assert idea_agent.output_schema is GcpTaskConcept
    assert idea_agent.include_contents == "none"
    assert idea_agent.output_key == "task_concept"
    assert idea_agent.after_model_callback is not None

    gen_agent = create_generator_agent(mcp_tools=[], enable_skills=False)
    assert gen_agent.name == "GcpTaskGeneratorAgent"
    assert gen_agent.include_contents == "none"
    assert gen_agent.after_model_callback is not None
    assert "write_file" in get_generator_instructions()

    fix_agent = create_fixer_agent(mcp_tools=[], enable_skills=False)
    assert fix_agent.name == "GcpTaskFixerAgent"
    assert fix_agent.include_contents == "none"
    assert fix_agent.after_model_callback is not None
    assert "write_file" in get_fixer_instructions()

    rev_agent = create_reviewer_agent()
    assert rev_agent.name == "GcpTaskFairnessReviewerAgent"
    assert rev_agent.output_schema is TaskFairnessReview
    assert rev_agent.include_contents == "none"
    assert rev_agent.output_key == "fairness_review"
    assert rev_agent.after_model_callback is not None


def test_task_fairness_review_consistency_and_callable_reviewer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="issues must be empty"):
        TaskFairnessReview(
            passed=True,
            failure_stage="none",
            issues=["should not be here"],
            student_solvable_via_console=True,
            summary="ok",
        )

    with pytest.raises(ValueError, match="issues must contain"):
        TaskFairnessReview(
            passed=False,
            failure_stage="instruction",
            issues=[],
            student_solvable_via_console=False,
            summary="bad",
        )

    task_dir = tmp_path / "010_sample"
    task_dir.mkdir()
    for fname in (
        "session.json",
        "challenge.md",
        "instruction.md",
        "setup.tf",
        "answer.tf",
        "test_05_check.py",
        "test_06_cleanup.py",
    ):
        (task_dir / fname).write_text("placeholder", encoding="utf-8")

    expected = TaskFairnessReview(
        passed=True,
        failure_stage="none",
        issues=[],
        student_solvable_via_console=True,
        summary="Aligned",
    )

    def mock_reviewer(prompt: str):
        assert "010_sample" in prompt
        return SimpleNamespace(structured_output=expected)

    review, _raw = review_task_fairness(mock_reviewer, task_dir)
    assert review.passed is True
    assert review.failure_stage == "none"


@pytest.mark.asyncio
async def test_run_adk_reviewer_async_returns_events_for_usage_billing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agents import gcp_task_reviewer_agent
    from workflow.telemetry import UsageTracker

    fake_review_json = TaskFairnessReview(
        passed=True,
        failure_stage="none",
        issues=[],
        student_solvable_via_console=True,
        summary="Aligned",
    ).model_dump_json()

    fake_event = SimpleNamespace(
        content=SimpleNamespace(parts=[SimpleNamespace(text=fake_review_json)]),
        usage_metadata=SimpleNamespace(
            prompt_token_count=1000,
            cached_content_token_count=0,
            candidates_token_count=200,
            thoughts_token_count=0,
            total_token_count=1200,
        ),
    )

    class FakeSessionService:
        async def create_session(self, app_name: str, user_id: str):
            return SimpleNamespace(id="sess-1")

    class FakeRunner:
        def __init__(self, agent, app_name, session_service):
            pass

        async def run_async(self, user_id: str, session_id: str, new_message):
            yield fake_event

    monkeypatch.setattr(gcp_task_reviewer_agent, "InMemorySessionService", FakeSessionService)
    monkeypatch.setattr(gcp_task_reviewer_agent, "Runner", FakeRunner)

    rev_agent = create_reviewer_agent()
    review, raw = await gcp_task_reviewer_agent._run_adk_reviewer_async(rev_agent, "check")
    assert review.passed is True
    assert hasattr(raw, "events")
    assert len(raw.events) == 1

    tracker = UsageTracker(
        price_per_million={"gemini-4-carbon": (1.25, 10.00)},
        strict_pricing=True,
    )
    rec = tracker.record_agent_result(
        task_id="001_test",
        role="reviewer",
        phase="review",
        attempt=1,
        model_id="gemini-4-carbon",
        result=raw,
    )
    assert rec.input_tokens == 1000
    assert rec.output_tokens == 200
    assert rec.estimated_usd > 0
