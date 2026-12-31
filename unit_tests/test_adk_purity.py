from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agents.adk_runtime import (
    get_agent_guard,
    get_agent_skill_names,
    reset_agent_guard,
)
from agents.gcp_curriculum_planner_agent import create_curriculum_planner_agent
from agents.gcp_task_fixer_agent import create_fixer_agent
from agents.gcp_task_generator_agent import create_generator_agent
from agents.gcp_task_idea_agent import create_idea_agent
from agents.gcp_task_novelty_judge_agent import create_novelty_judge_agent
from agents.gcp_task_reviewer_agent import (
    TaskFairnessReview,
    create_reviewer_agent,
    review_task_fairness_async,
)
from agents.logging_middleware import AdkToolGuardMiddleware
from workflow import runner as runner_mod


def test_zero_object_setattr_or_legacy_concept_global_in_adk_code() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    checked_files = [
        *sorted((repo_root / "agents").glob("*.py")),
        *sorted((repo_root / "workflow").glob("*.py")),
        *sorted((repo_root / "adk_app" / "gcp_rule_builder").glob("*.py")),
    ]
    for path in checked_files:
        text = path.read_text(encoding="utf-8")
        assert "object.__setattr__" not in text, f"Found object.__setattr__ hack in {path}"
        assert "_last_saved_concept" not in text, f"Found legacy global in {path}"
        assert "ThreadPoolExecutor" not in text, f"Found ThreadPoolExecutor async bridge in {path}"


def test_get_agent_guard_and_skill_names_from_official_adk_fields() -> None:
    agents = [
        create_curriculum_planner_agent(),
        create_idea_agent(),
        create_novelty_judge_agent(),
        create_generator_agent(mcp_tools=[]),
        create_reviewer_agent(),
        create_fixer_agent(mcp_tools=[]),
    ]
    for ag in agents:
        guard = get_agent_guard(ag)
        assert isinstance(guard, AdkToolGuardMiddleware)
        guard.model_usage["cycles"] = 2
        reset_agent_guard(ag)
        assert guard.model_usage["cycles"] == 0

    gen_skills = get_agent_skill_names(agents[3])
    assert "gcp-game-tf" in gen_skills


def test_review_task_fairness_async_runs_natively(tmp_path: Path) -> None:
    task_dir = tmp_path / "010_demo"
    task_dir.mkdir()
    for name in ("session.json", "challenge.md", "instruction.md", "setup.tf", "answer.tf", "test_05_check.py", "test_06_cleanup.py"):
        (task_dir / name).write_text("ok", encoding="utf-8")

    async def fake_reviewer(_prompt: str) -> TaskFairnessReview:
        return TaskFairnessReview(
            passed=True,
            failure_stage="none",
            issues=[],
            student_solvable_via_console=True,
            summary="Clean",
        )

    review, _raw = asyncio.run(review_task_fairness_async(fake_reviewer, task_dir))
    assert review.passed is True


def test_run_workflow_via_adk_runner_passes_live_invocation_context(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_workflow(cfg: runner_mod.WorkflowRuntimeConfig) -> dict[str, Any]:
        captured["ctx"] = cfg.invocation_context
        captured["prebuilt_keys"] = sorted((cfg.prebuilt_agents or {}).keys())
        ctx = cfg.invocation_context
        assert ctx is not None
        ctx.session.state["planned_slots"] = [{"primary_service": "dns"}]
        return {"status": "completed", "completed_tasks": 0}

    monkeypatch.setattr(runner_mod, "run_workflow", fake_run_workflow)

    cfg = runner_mod.WorkflowRuntimeConfig(
        iterations=1,
        web_ui=False,
        prebuilt_agents={
            "curriculum_planner": create_curriculum_planner_agent(),
            "idea": create_idea_agent(),
            "novelty_judge": create_novelty_judge_agent(),
            "generator": create_generator_agent(mcp_tools=[]),
            "reviewer": create_reviewer_agent(),
            "fixer": create_fixer_agent(mcp_tools=[]),
        },
    )
    summary = asyncio.run(runner_mod.run_workflow_via_adk_runner(cfg))
    assert summary["status"] == "completed"
    assert captured["ctx"] is not None
    assert captured["ctx"].session.state["planned_slots"] == [{"primary_service": "dns"}]
    assert captured["prebuilt_keys"] == [
        "curriculum_planner",
        "fixer",
        "generator",
        "idea",
        "novelty_judge",
        "reviewer",
    ]
