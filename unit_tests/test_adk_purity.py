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


def test_adk_branch_isolation_and_sync_tool_response_lockstep(caplog: Any) -> None:
    """Prove sequential sub_agents on a shared ADK Runner never leak prompts or drop tool responses."""
    from collections.abc import AsyncGenerator
    import logging
    from google.adk.agents import BaseAgent, LlmAgent
    from google.adk.events import Event
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from agents.adk_runtime import invoke_adk_agent

    seen_prompts: list[tuple[str, list[str]]] = []

    def echo_tool(value: str) -> dict[str, str]:
        return {"echoed": f"TOOL_RESULT:{value}"}

    class ScriptedLlm(BaseLlm):
        model: str = "scripted-test-model"
        role_tag: str = ""
        turn: int = 0

        async def generate_content_async(
            self, llm_request: LlmRequest, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            self.turn += 1
            texts: list[str] = []
            for c in llm_request.contents:
                for p in c.parts or []:
                    if getattr(p, "text", None):
                        texts.append(p.text)
                    if getattr(p, "function_response", None):
                        texts.append(str(p.function_response.response))
            seen_prompts.append((f"{self.role_tag}#t{self.turn}", texts))

            if self.role_tag == "agent1":
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="AGENT1_SECRET_OUTPUT")],
                    )
                )
                return

            if self.turn == 1:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="fc-1",
                                    name="echo_tool",
                                    args={"value": "hello"},
                                )
                            )
                        ],
                    )
                )
                return

            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="AGENT2_DONE_WITH_TOOL")],
                )
            )

    agent1 = LlmAgent(
        name="SubAgentOne",
        model=ScriptedLlm(role_tag="agent1"),
        instruction=lambda _ctx: "Return output.",
        include_contents="none",
        output_key="out_one",
    )
    agent2 = LlmAgent(
        name="SubAgentTwo",
        model=ScriptedLlm(role_tag="agent2"),
        instruction=lambda _ctx: "Call echo_tool then finish.",
        tools=[echo_tool],
        include_contents="none",
        output_key="out_two",
    )
    results: dict[str, Any] = {}

    class ParentAgent(BaseAgent):
        async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
            queue: asyncio.Queue[tuple[Event, asyncio.Event] | None] = asyncio.Queue()

            async def _emit(ev: Event) -> None:
                ack = asyncio.Event()
                await queue.put((ev, ack))
                await ack.wait()

            async def _work() -> None:
                r1 = await invoke_adk_agent(
                    agent1, "PROMPT_FOR_AGENT_1", parent_ctx=ctx, adk_event_callback=_emit
                )
                r2 = await invoke_adk_agent(
                    agent2, "PROMPT_FOR_AGENT_2", parent_ctx=ctx, adk_event_callback=_emit
                )
                results["r1"] = r1
                results["r2"] = r2

            t = asyncio.create_task(_work())
            t.add_done_callback(lambda _f: queue.put_nowait(None))
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev, ack = item
                try:
                    yield ev
                finally:
                    ack.set()
            await t

    async def _run() -> None:
        ss = InMemorySessionService()
        await ss.create_session(app_name="test_app", user_id="u1", session_id="s1")
        parent = ParentAgent(name="Parent", sub_agents=[agent1, agent2])
        runner = Runner(agent=parent, app_name="test_app", session_service=ss)
        async for _ in runner.run_async(
            user_id="u1",
            session_id="s1",
            new_message=types.Content(role="user", parts=[types.Part.from_text(text="ROOT_USER_MSG")]),
        ):
            pass

    with caplog.at_level(logging.WARNING):
        asyncio.run(_run())

    # Zero dropped function calls!
    assert "Dropping function calls" not in caplog.text
    # Agent 1 saw PROMPT_FOR_AGENT_1
    assert any("PROMPT_FOR_AGENT_1" in t for t in seen_prompts[0][1])
    # Agent 2 Turn 1 saw PROMPT_FOR_AGENT_2 and NEVER saw AGENT1_SECRET_OUTPUT!
    a2_t1_blob = "\n".join(seen_prompts[1][1])
    assert "PROMPT_FOR_AGENT_2" in a2_t1_blob
    assert "AGENT1_SECRET_OUTPUT" not in a2_t1_blob
    # Agent 2 Turn 2 saw the synchronous tool response!
    a2_t2_blob = "\n".join(seen_prompts[2][1])
    assert "TOOL_RESULT:hello" in a2_t2_blob
    assert results["r1"].state_output == "AGENT1_SECRET_OUTPUT"
    assert results["r2"].state_output == "AGENT2_DONE_WITH_TOOL"
