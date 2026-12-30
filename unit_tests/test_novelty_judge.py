from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import pytest

from agents import config, task_dedup
from agents.gcp_task_idea_agent import GcpTaskConcept, TaskIdeasMemory, TaskVariation
from agents.gcp_task_novelty_judge_agent import (
    NoveltyJudgment,
    create_novelty_judge_agent,
    format_novelty_judge_prompt,
    judge_concept_novelty,
)
from workflow.idea_generator import generate_task_idea


def _make_concept(
    concept: str,
    *,
    task_id: str,
    tags: list[str],
    title: str = "Task Title",
    objective: str = "Configure feature",
    task_type: str = "create",
) -> GcpTaskConcept:
    return GcpTaskConcept(
        concept=concept,
        tags=tags,
        description=f"Hands-on lab for {concept}.",
        variations=[
            TaskVariation(
                task_id=task_id,
                difficulty="BEGINNER",
                title=title,
                objective=objective,
                key_skills=tags,
                estimated_time=15,
                task_type=task_type,
            ),
            TaskVariation(
                task_id=f"{task_id}_int",
                difficulty="INTERMEDIATE",
                title=f"{title} Intermediate",
                objective=objective,
                key_skills=tags,
                estimated_time=25,
                task_type=task_type,
            ),
            TaskVariation(
                task_id=f"{task_id}_adv",
                difficulty="ADVANCED",
                title=f"{title} Advanced",
                objective=objective,
                key_skills=tags,
                estimated_time=35,
                task_type=task_type,
            ),
        ],
    )


def _vec_at_cosine(cos_val: float) -> list[float]:
    return [cos_val, math.sqrt(max(0.0, 1.0 - cos_val * cos_val))]


def test_novelty_judge_config_and_adk_factory() -> None:
    cfg = config.AdkModelConfig(
        project_id="proj-a",
        location="global",
        idea_model_id="gemini-3.8-flash",
        novelty_judge_model_id="gemini-3.8-flash",
    )
    assert cfg.get_model_id_for_role("novelty_judge") == "gemini-3.8-flash"
    assert cfg.get_max_tokens_for_role("novelty_judge") == 4096
    assert cfg.get_temperature_for_role("novelty_judge") == 0.1

    judge = create_novelty_judge_agent()
    assert judge.name == "GcpTaskNoveltyJudgeAgent"
    assert judge.output_schema is NoveltyJudgment
    assert judge.include_contents == "none"
    assert judge.output_key == "novelty_judgment"
    assert judge.after_model_callback is not None


def test_novelty_judgment_validator_consistency() -> None:
    approved = NoveltyJudgment(
        is_novel=True,
        is_feasible=True,
        overlapping_concept="Ignored",
        reason="Tests distinct retry_config block vs rate_limits.",
        pivot_suggestion="Ignored",
    )
    assert approved.is_novel is True
    assert approved.overlapping_concept == ""
    assert approved.pivot_suggestion == ""

    unfeasible = NoveltyJudgment(
        is_novel=True,
        is_feasible=False,
        reason="Direct VPC Egress subnet lease blocks terraform destroy.",
        pivot_suggestion="Use Cloud Run concurrency limits instead.",
    )
    assert unfeasible.is_novel is False
    assert unfeasible.is_feasible is False


def test_evaluate_concept_novelty_gray_zone_returns_top_k_matches(tmp_path: Path) -> None:
    class BandEmbedder:
        model_id = "gemini-embedding-001"

        def embed(self, text: str) -> list[float]:
            if "Rate Limiting" in text:
                return [1.0, 0.0, 0.0]
            if "Dispatch Deadline" in text:
                return [0.86, 0.0, math.sqrt(1.0 - 0.86 * 0.86)]
            if "Queue Retry Policy" in text:
                return [0.90, math.sqrt(1.0 - 0.90 * 0.90), 0.0]
            if "Queue Exact Clone" in text:
                return [0.98, math.sqrt(1.0 - 0.98 * 0.98), 0.0]
            return [0.0, 0.0, 1.0]

    store = task_dedup.EmbeddingStore(store_path=tmp_path / "emb.json")
    existing = {
        "Cloud Tasks Queue Rate Limiting": {
            "concept": "Cloud Tasks Queue Rate Limiting",
            "gcp_services": ["cloudtasks"],
            "tf_resource_types": ["google_cloud_tasks_queue"],
            "tags": ["cloudtasks"],
            "description": "Configure rate_limits on queue.",
        },
        "Cloud Tasks Queue Dispatch Deadline": {
            "concept": "Cloud Tasks Queue Dispatch Deadline",
            "gcp_services": ["cloudtasks"],
            "tf_resource_types": ["google_cloud_tasks_queue"],
            "tags": ["cloudtasks"],
            "description": "Configure dispatch_deadline on queue.",
        },
    }

    gray_candidate = _make_concept(
        "Cloud Tasks Queue Retry Policy",
        task_id="601_cloud_tasks_retry_create",
        tags=["cloudtasks", "retry"],
    )
    res_gray = task_dedup.evaluate_concept_novelty(
        gray_candidate,
        existing_entries=existing,
        embedder=BandEmbedder(),
        embedding_store=store,
        cosine_threshold=0.96,
        gray_zone_low=0.85,
        top_k=3,
    )
    assert res_gray.is_novel is False
    assert res_gray.needs_judge is True
    assert len(res_gray.top_matches) == 2
    assert res_gray.top_matches[0]["similarity"] >= res_gray.top_matches[1]["similarity"]

    prompt = format_novelty_judge_prompt(gray_candidate, res_gray.top_matches)
    assert "Cloud Tasks Queue Retry Policy" in prompt
    assert "google_cloud_tasks_queue" in prompt

    hard_dup = _make_concept(
        "Cloud Tasks Queue Exact Clone",
        task_id="602_cloud_tasks_clone_create",
        tags=["cloudtasks", "clone"],
    )
    res_hard = task_dedup.evaluate_concept_novelty(
        hard_dup,
        existing_entries=existing,
        embedder=BandEmbedder(),
        embedding_store=store,
        cosine_threshold=0.96,
        gray_zone_low=0.85,
    )
    assert res_hard.is_novel is False
    assert res_hard.needs_judge is False

    clearly_novel = _make_concept(
        "BigQuery Authorized View Access",
        task_id="603_bq_auth_view_create",
        tags=["bigquery", "iam"],
    )
    res_novel = task_dedup.evaluate_concept_novelty(
        clearly_novel,
        existing_entries=existing,
        embedder=BandEmbedder(),
        embedding_store=store,
        cosine_threshold=0.96,
        gray_zone_low=0.85,
    )
    assert res_novel.is_novel is True
    assert res_novel.needs_judge is False


def test_generate_task_idea_uses_novelty_judge_approve_and_pivot(tmp_path: Path) -> None:
    mem = TaskIdeasMemory(memory_file=tmp_path / "memory.json")
    mem.generated_ideas = {
        "Cloud Tasks Queue Rate Limiting": {
            "concept": "Cloud Tasks Queue Rate Limiting",
            "gcp_services": ["cloudtasks"],
            "tf_resource_types": ["google_cloud_tasks_queue"],
            "tags": ["cloudtasks"],
            "description": "Configure rate_limits on queue.",
            "variations": [{"task_id": "500_tasks_rate", "task_type": "create"}],
        }
    }

    class GrayEmbedder:
        model_id = "gemini-embedding-001"

        def embed(self, text: str) -> list[float]:
            if "Rate Limiting" in text:
                return [1.0, 0.0]
            return _vec_at_cosine(0.91)

    prompts_seen: list[str] = []
    candidates = [
        _make_concept(
            "Cloud Tasks Throughput Cap Tuning",
            task_id="610_tasks_cap_create",
            tags=["cloudtasks", "throughput"],
            task_type="modify",
        ),
        _make_concept(
            "Cloud Tasks Stackdriver Logging Sampling",
            task_id="613_tasks_logging_modify",
            tags=["cloudtasks", "logging"],
            task_type="modify",
        ),
    ]
    call_idx = {"n": 0}

    def fake_idea_agent(prompt: str, **_kwargs: Any) -> GcpTaskConcept:
        prompts_seen.append(prompt)
        c = candidates[min(call_idx["n"], len(candidates) - 1)]
        call_idx["n"] += 1
        return c

    judge_calls: list[str] = []

    def fake_judge_agent(prompt: str) -> NoveltyJudgment:
        judge_calls.append(prompt)
        if "Throughput Cap Tuning" in prompt:
            return NoveltyJudgment(
                is_novel=False,
                is_feasible=True,
                overlapping_concept="Cloud Tasks Queue Rate Limiting",
                reason="Both configure rate_limits on google_cloud_tasks_queue.",
                pivot_suggestion="Pivot to stackdriver_logging_config sampling ratio.",
            )
        return NoveltyJudgment(
            is_novel=True,
            is_feasible=True,
            reason="Distinct stackdriver_logging_config block vs rate_limits.",
        )

    selected = asyncio.run(
        generate_task_idea(
            fake_idea_agent,
            mem,
            embedder=GrayEmbedder(),
            novelty_judge_agent=fake_judge_agent,
            forced_task_type="modify",
        )
    )
    assert selected.concept == "Cloud Tasks Stackdriver Logging Sampling"
    assert len(judge_calls) == 2
    assert len(prompts_seen) == 2
    assert "Pivot to stackdriver_logging_config sampling ratio." in prompts_seen[1]


def test_generate_task_idea_falls_back_when_judge_fails(tmp_path: Path) -> None:
    mem = TaskIdeasMemory(memory_file=tmp_path / "memory.json")
    mem.generated_ideas = {
        "Cloud Tasks Queue Rate Limiting": {
            "concept": "Cloud Tasks Queue Rate Limiting",
            "gcp_services": ["cloudtasks"],
            "tags": ["cloudtasks"],
            "description": "Configure rate_limits on queue.",
            "variations": [{"task_id": "500_tasks_rate", "task_type": "create"}],
        }
    }

    class BorderlineEmbedder:
        model_id = "gemini-embedding-001"

        def embed(self, text: str) -> list[float]:
            if "Rate Limiting" in text:
                return [1.0, 0.0]
            return _vec_at_cosine(0.89)

    cand = _make_concept(
        "Cloud Tasks Queue Retry Policy",
        task_id="620_tasks_retry_modify",
        tags=["cloudtasks", "retry"],
        task_type="modify",
    )

    def fake_idea_agent(_prompt: str, **_kwargs: Any) -> GcpTaskConcept:
        return cand

    def broken_judge(_prompt: str) -> NoveltyJudgment:
        raise ValueError("Simulated empty output from judge")

    selected = asyncio.run(
        generate_task_idea(
            fake_idea_agent,
            mem,
            embedder=BorderlineEmbedder(),
            novelty_judge_agent=broken_judge,
            cosine_threshold=0.92,
            forced_task_type="modify",
        )
    )
    # 0.89 < fallback cosine_threshold 0.92 -> cleanly accepted instead of crashing
    assert selected.concept == "Cloud Tasks Queue Retry Policy"


def test_judge_concept_novelty_callable_and_structured_output() -> None:
    cand = _make_concept(
        "Secret Manager Topic Event Notification",
        task_id="630_secret_topic_create",
        tags=["secretmanager", "pubsub"],
    )
    matches = [
        {
            "concept": "Secret Manager Automatic Rotation",
            "similarity": 0.93,
            "gcp_services": ["secretmanager"],
            "tf_resource_types": ["google_secret_manager_secret"],
        }
    ]

    class StubStructuredJudge:
        def structured_output(self, schema: Any, prompt: str) -> NoveltyJudgment:
            assert schema is NoveltyJudgment
            assert "Secret Manager Topic Event Notification" in prompt
            return NoveltyJudgment(
                is_novel=True,
                is_feasible=True,
                reason="Tests Pub/Sub topics notifications rather than rotation schedule.",
            )

    verdict, resp = asyncio.run(judge_concept_novelty(StubStructuredJudge(), cand, matches))
    assert verdict.is_novel is True
    assert resp is None
