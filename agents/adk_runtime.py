"""Official Google ADK runtime helpers (callback-bound guards, SkillToolset introspection, and unified sub-agent execution)."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any
import uuid

from google.adk.agents import LlmAgent
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.skill_toolset import SkillToolset
from google.adk.utils.context_utils import Aclosing
from google.genai import types

from agents.logging_middleware import AdkToolGuardMiddleware


@dataclass(frozen=True)
class AdkInvocationResult:
    """Normalized result returned from an official Google ADK LlmAgent invocation."""

    events: list[Any]
    final_text: str
    state_output: Any
    model_usage: dict[str, int] | None


def get_agent_guard(agent: Any) -> AdkToolGuardMiddleware | None:
    """Retrieve the AdkToolGuardMiddleware bound to an ADK agent's official callbacks."""
    if agent is None:
        return None
    for attr in ("before_tool_callback", "after_model_callback", "after_tool_callback"):
        cb = getattr(agent, attr, None)
        if cb is None:
            continue
        callbacks = cb if isinstance(cb, (list, tuple)) else (cb,)
        for item in callbacks:
            owner = getattr(item, "__self__", None)
            if isinstance(owner, AdkToolGuardMiddleware):
                return owner
    return None


def reset_agent_guard(agent: Any) -> None:
    """Reset per-turn tool/model counters on an agent's bound AdkToolGuardMiddleware."""
    guard = get_agent_guard(agent)
    if guard is not None:
        guard.reset_turn_counters()


def get_agent_skill_names(agent: Any) -> list[str]:
    """Return skill names registered on an ADK agent's native SkillToolset(s)."""
    if agent is None:
        return []
    names: list[str] = []
    for tool in getattr(agent, "tools", None) or ():
        if isinstance(tool, SkillToolset):
            for skill in getattr(tool, "skills", None) or ():
                sname = getattr(skill, "name", None)
                if isinstance(sname, str) and sname and sname not in names:
                    names.append(sname)
    return names


def _extract_non_thought_texts(event: Any) -> list[str]:
    ev_content = getattr(event, "content", None)
    parts = getattr(ev_content, "parts", None) or []
    texts: list[str] = []
    for part in parts:
        txt = getattr(part, "text", None)
        if txt and not getattr(part, "thought", False):
            texts.append(txt)
    return texts


async def invoke_adk_agent(
    agent: LlmAgent,
    prompt: str,
    *,
    app_name: str = "gcp_game_rule_builder",
    user_id: str = "workflow",
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> AdkInvocationResult:
    """Run an ADK LlmAgent natively via parent_ctx (same pattern as SequentialAgent) or Runner."""
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    events: list[Any] = []
    final_texts: list[str] = []
    state_output: Any = None
    output_key = getattr(agent, "output_key", None)

    if parent_ctx is not None:
        base_branch = getattr(parent_ctx, "branch", None) or "workflow"
        sub_branch = f"{base_branch}.{agent.name}.{uuid.uuid4().hex[:8]}"
        sub_ctx = parent_ctx.model_copy(
            update={"user_content": content, "branch": sub_branch}
        )
        prompt_event = Event(
            invocation_id=parent_ctx.invocation_id,
            author="user",
            branch=sub_branch,
            content=content,
        )
        if adk_event_callback is not None:
            res = adk_event_callback(prompt_event)
            if inspect.isawaitable(res):
                await res
        elif getattr(parent_ctx, "session_service", None) is not None and getattr(
            parent_ctx, "session", None
        ) is not None:
            await parent_ctx.session_service.append_event(
                parent_ctx.session, prompt_event
            )
        async with Aclosing(agent.run_async(sub_ctx)) as agen:
            async for event in agen:
                events.append(event)
                if adk_event_callback is not None:
                    res = adk_event_callback(event)
                    if inspect.isawaitable(res):
                        await res
                final_texts.extend(_extract_non_thought_texts(event))
        if output_key:
            session = getattr(parent_ctx, "session", None)
            state = getattr(session, "state", None)
            if isinstance(state, dict) and output_key in state:
                state_output = state[output_key]
    else:
        session_service = InMemorySessionService()
        session_id = f"{user_id}-{uuid.uuid4().hex[:12]}"
        await session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
        )
        runner = Runner(
            agent=agent,
            app_name=app_name,
            session_service=session_service,
        )
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            events.append(event)
            final_texts.extend(_extract_non_thought_texts(event))
        if output_key:
            sess = await session_service.get_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
            )
            state = getattr(sess, "state", None)
            if isinstance(state, dict) and output_key in state:
                state_output = state[output_key]

    guard = get_agent_guard(agent)
    raw_mu = getattr(guard, "model_usage", None) if guard is not None else None
    model_usage = dict(raw_mu) if isinstance(raw_mu, dict) and raw_mu.get("cycles", 0) > 0 else None
    return AdkInvocationResult(
        events=events,
        final_text="\n".join(final_texts).strip(),
        state_output=state_output,
        model_usage=model_usage,
    )
