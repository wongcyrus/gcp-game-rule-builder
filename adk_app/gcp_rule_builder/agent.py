"""ADK Web (`adk web adk_app`) workflow agent streaming live stages and state deltas."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.genai import types

from agents.config import ADK_CONFIG, ENABLE_GOOGLE_DOCS_MCP
from agents.gcp_curriculum_planner_agent import create_curriculum_planner_agent
from agents.gcp_task_fixer_agent import create_fixer_agent
from agents.gcp_task_generator_agent import create_generator_agent
from agents.gcp_task_idea_agent import create_idea_agent
from agents.gcp_task_novelty_judge_agent import create_novelty_judge_agent
from agents.gcp_task_reviewer_agent import create_reviewer_agent
from agents.mcp_tools import create_builder_toolsets
from workflow.runner import WorkflowRuntimeConfig, run_workflow

ADK_CONFIG.validate_vertex_env()

_ROLE_TO_AGENT_NAME: dict[str, str] = {
    "curriculum_planner": "GcpCurriculumPlannerAgent",
    "idea": "GcpTaskIdeaAgent",
    "novelty_judge": "GcpTaskNoveltyJudgeAgent",
    "generator": "GcpTaskGeneratorAgent",
    "reviewer": "GcpTaskFairnessReviewerAgent",
    "fixer": "GcpTaskFixerAgent",
}

_KV_RE = re.compile(
    r'\b(iterations|max_retries|max_cost_usd|services|task_type|direction)=("[^"]*"|\'[^\']*\'|\S+)'
)


def _extract_user_text(user_content: Any) -> str:
    if user_content is None:
        return ""
    if isinstance(user_content, str):
        return user_content.strip()
    parts = getattr(user_content, "parts", None)
    if parts:
        texts = [str(getattr(p, "text", "")) for p in parts if getattr(p, "text", None)]
        return "\n".join(texts).strip()
    return str(user_content).strip()


def _strip_quotes(val: str) -> str:
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    return val


def _parse_workflow_options(text: str) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "iterations": 1,
        "max_retries": 2,
        "max_cost_usd": 1.0,
        "focus_services": (),
        "task_type": "",
        "direction": "",
    }
    if not text:
        return opts

    matches = list(_KV_RE.finditer(text))
    if not matches:
        opts["direction"] = text.strip()
        return opts

    for m in matches:
        key = m.group(1)
        val = _strip_quotes(m.group(2))
        if key == "iterations":
            opts["iterations"] = max(1, int(val))
        elif key == "max_retries":
            opts["max_retries"] = max(0, int(val))
        elif key == "max_cost_usd":
            opts["max_cost_usd"] = float(val)
        elif key == "services":
            svcs = tuple(s.strip() for s in val.split(",") if s.strip())
            opts["focus_services"] = svcs
        elif key == "task_type":
            opts["task_type"] = val.strip()
        elif key == "direction":
            opts["direction"] = val.strip()

    return opts


def _snapshot_subset(snapshot: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "status",
        "current_iteration",
        "total_iterations",
        "current_task_id",
        "current_phase",
        "current_role",
        "current_tool",
        "cumulative_usd",
        "max_cost_usd",
        "completed_tasks",
        "failed_tasks",
        "last_event_type",
        "updated_at",
    )
    return {k: snapshot[k] for k in keys if k in snapshot}


def _resolve_event_author(
    event_record: dict[str, Any],
    snapshot: dict[str, Any],
    default_name: str,
) -> str:
    role = str(
        event_record.get("role") or snapshot.get("current_role") or ""
    ).strip().lower()
    return _ROLE_TO_AGENT_NAME.get(role, default_name)


def _format_event_text(event_record: dict[str, Any], snapshot: dict[str, Any]) -> str:
    ev_type = event_record.get("event_type") or snapshot.get("last_event_type") or "update"
    phase = snapshot.get("current_phase") or "-"
    role = snapshot.get("current_role") or "-"
    tool = snapshot.get("current_tool") or "-"
    task_id = snapshot.get("current_task_id") or "-"
    cost = float(snapshot.get("cumulative_usd", 0.0) or 0.0)
    return (
        f"[{ev_type}] task={task_id} phase={phase} role={role} tool={tool} "
        f"cost=${cost:.4f}"
    )


class GcpRuleBuilderWorkflowAgent(BaseAgent):
    """Native ADK BaseAgent executing declared sub_agents via run_async(ctx) + state_delta."""

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        user_text = _extract_user_text(getattr(ctx, "user_content", None))
        opts = _parse_workflow_options(user_text)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any, asyncio.Event | None] | None] = asyncio.Queue()

        def _on_progress(event_record: dict[str, Any], snapshot: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(
                queue.put_nowait, ("progress", (dict(event_record), dict(snapshot)), None)
            )

        async def _on_adk_event(adk_event: Event) -> None:
            ack = asyncio.Event()
            await queue.put(("adk_event", adk_event, ack))
            await ack.wait()

        sub_by_name = {a.name: a for a in self.sub_agents}
        prebuilt_agents = {
            role: sub_by_name[name]
            for role, name in _ROLE_TO_AGENT_NAME.items()
            if name in sub_by_name
        } or None

        config = WorkflowRuntimeConfig(
            iterations=opts["iterations"],
            max_retries=opts["max_retries"],
            max_cost_usd=opts["max_cost_usd"],
            direction=opts["direction"],
            focus_services=opts["focus_services"],
            task_type=opts["task_type"],
            web_ui=False,
            progress_callback=_on_progress,
            invocation_context=ctx,
            adk_event_callback=_on_adk_event,
            prebuilt_agents=prebuilt_agents,
        )

        task = asyncio.create_task(run_workflow(config))
        task.add_done_callback(lambda _t: loop.call_soon_threadsafe(queue.put_nowait, None))

        last_snapshot: dict[str, Any] = {}
        while True:
            item = await queue.get()
            if item is None:
                break
            kind, payload, ack = item
            if kind == "adk_event":
                try:
                    yield payload
                finally:
                    if ack is not None:
                        ack.set()
                continue
            event_record, snapshot = payload
            last_snapshot = snapshot
            yield Event(
                invocation_id=ctx.invocation_id,
                author=_resolve_event_author(event_record, snapshot, self.name),
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=_format_event_text(event_record, snapshot)
                        )
                    ],
                ),
                actions=EventActions(state_delta=_snapshot_subset(snapshot)),
            )

        summary = await task
        completed = len(getattr(summary, "completed_tasks", ()) or last_snapshot.get("completed_tasks", ()))
        failed = len(getattr(summary, "failed_tasks", ()) or last_snapshot.get("failed_tasks", ()))
        total_cost = float(getattr(summary, "total_cost_usd", last_snapshot.get("cumulative_usd", 0.0)) or 0.0)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text=(
                            f"Workflow finished: completed={completed}, failed={failed}, "
                            f"total_cost=${total_cost:.4f}"
                        )
                    )
                ],
            ),
            actions=EventActions(
                state_delta={
                    **_snapshot_subset(last_snapshot),
                    "status": "completed",
                }
            ),
        )


_builder_toolsets = create_builder_toolsets(
    enable_google_docs=ENABLE_GOOGLE_DOCS_MCP,
)

root_agent = GcpRuleBuilderWorkflowAgent(
    name="gcp_rule_builder_workflow",
    description=(
        "Runs the 4-Loop GCP Terraform Game Rule Builder pipeline natively using "
        "declared sub_agents (CurriculumPlanner, Idea, NoveltyJudge, Generator, Reviewer, Fixer) with live state_delta updates."
    ),
    sub_agents=[
        create_curriculum_planner_agent(),
        create_idea_agent(),
        create_novelty_judge_agent(),
        create_generator_agent(mcp_tools=_builder_toolsets),
        create_reviewer_agent(),
        create_fixer_agent(mcp_tools=_builder_toolsets),
    ],
)
