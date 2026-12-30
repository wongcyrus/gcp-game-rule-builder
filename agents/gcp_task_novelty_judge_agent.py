"""Borderline Semantic Novelty & Sandbox Feasibility Judge Agent (Google ADK)."""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
import inspect
from types import SimpleNamespace
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field, model_validator

from agents.config import ADK_CONFIG
from agents.gcp_task_idea_agent import GcpTaskConcept
from agents.logging_middleware import AdkToolGuardMiddleware


class NoveltyJudgment(BaseModel):
    """Structured verdict comparing a candidate GCP task concept against its closest existing tasks."""

    is_novel: bool = Field(
        description=(
            "True ONLY when the candidate teaches a genuinely distinct GCP feature, Terraform attribute/resource, "
            "integration, or failure mode from ALL nearest existing tasks AND is sandbox-feasible."
        )
    )
    is_feasible: bool = Field(
        default=True,
        description=(
            "False if the candidate requires unfeasible single-project GCP resources or known cleanup traps "
            "(e.g., Cloud KMS permanent key rings, Org/Folder policies, custom DNS/SSL, google_project_iam_policy, "
            "Cloud Run Direct VPC Egress / Serverless VPC Access managed subnet locks, or Cloud SQL/GKE in BEGINNER)."
        ),
    )
    overlapping_concept: str = Field(
        default="",
        description="Exact name of the most overlapping existing concept when rejected for duplication; empty otherwise.",
    )
    reason: str = Field(
        description="Concise technical justification naming the specific Terraform resource/attribute distinction or overlap."
    )
    pivot_suggestion: str = Field(
        default="",
        description=(
            "When is_novel=False, a concrete, uncovered GCP feature/attribute to pivot to on the next attempt "
            "(empty when approved)."
        ),
    )

    @model_validator(mode="after")
    def validate_consistency(self) -> "NoveltyJudgment":
        if not self.is_feasible:
            self.is_novel = False
        if not self.reason.strip():
            raise ValueError("NoveltyJudgment.reason must be non-empty.")
        if self.is_novel:
            self.overlapping_concept = ""
            self.pivot_suggestion = ""
        return self


NOVELTY_JUDGE_INSTRUCTIONS = (
    "You are GcpTaskNoveltyJudgeAgent, a curriculum deduplication and sandbox-feasibility arbiter for a "
    "Terraform-graded Google Cloud hands-on lab game.\n\n"
    "You are invoked ONLY for borderline candidates whose embedding similarity to existing tasks sits in the "
    "gray zone (typically cosine 0.85–0.96, which often happens for two distinct features of the same GCP service).\n\n"
    "=== DECISION CRITERIA ===\n"
    "1. **Same service, DIFFERENT feature/attribute/failure mode -> APPROVE (`is_novel=true`)**:\n"
    "   - Example APPROVE: 'Cloud Tasks Queue Retry Policy' vs 'Cloud Tasks Queue Rate Limiting' "
    "(distinct Terraform blocks: `retry_config` vs `rate_limits`).\n"
    "   - Example APPROVE: 'Secret Manager Topic Event Notification' vs 'Secret Manager Automatic Rotation' "
    "(distinct mechanisms: Pub/Sub `topics` notifications vs `rotation` schedule).\n"
    "   - Example APPROVE: 'Eventarc Cloud Run Path Routing' vs 'Eventarc Cloud Run Event Routing' "
    "(distinct feature: `path_pattern` operator matching vs basic trigger routing).\n"
    "2. **Paraphrase or same core Terraform attribute/skill -> REJECT (`is_novel=false`)**:\n"
    "   - Example REJECT: 'Cloud Tasks Queue Retry Backoff' vs 'Cloud Tasks Queue Retry Policy' "
    "(both configure the same `retry_config` block).\n"
    "   - Example REJECT: 'Pub/Sub Dead-Letter Queue Setup' vs 'Pub/Sub Dead-Letter Topic Redrive' "
    "(same `dead_letter_policy` skill).\n"
    "   - When rejecting for overlap, set `overlapping_concept` to the exact matching existing concept name "
    "and provide a concrete, uncovered `pivot_suggestion`.\n"
    "3. **Single-Project Sandbox Feasibility & Cleanup Safety (`is_feasible`)**:\n"
    "   - REJECT (`is_feasible=false`, `is_novel=false`) if the candidate depends on:\n"
    "     * Cloud KMS key rings / crypto keys (cannot be destroyed; permanent retention).\n"
    "     * Organization/Folder policies, Billing Account APIs, or authoritative `google_project_iam_policy`/`binding`.\n"
    "     * Custom DNS domains / managed SSL certificates requiring external DNS validation.\n"
    "     * Cloud Run Direct VPC Egress or Serverless VPC Access connectors (Google-managed `serverless-ipv4-cloudrun-*` "
    "subnet leases block `terraform destroy` for 20+ minutes).\n"
    "     * Slow multi-minute provisioning (`google_sql_database_instance`, `google_container_cluster` GKE) in BEGINNER tasks.\n\n"
    "Be decisive, concise, and strictly technical. Output valid JSON matching NoveltyJudgment."
)


def create_novelty_judge_agent(
    model: str | Any | None = None,
    middleware: AdkToolGuardMiddleware | None = None,
) -> LlmAgent:
    """Create the lightweight ADK NoveltyJudgeAgent (no tools, structured JSON verdict)."""
    ADK_CONFIG.validate_vertex_env()
    resolved_model = model or ADK_CONFIG.get_model_id_for_role("novelty_judge")
    tool_guard = middleware or AdkToolGuardMiddleware()
    agent = LlmAgent(
        name="GcpTaskNoveltyJudgeAgent",
        model=resolved_model,
        instruction=lambda _ctx, text=NOVELTY_JUDGE_INSTRUCTIONS: text,
        tools=[],
        include_contents="none",
        output_schema=NoveltyJudgment,
        output_key="novelty_judgment",
        generate_content_config=ADK_CONFIG.get_generate_content_config_for_role("novelty_judge"),
        before_tool_callback=tool_guard.before_tool_callback,
        after_tool_callback=tool_guard.after_tool_callback,
        after_model_callback=tool_guard.after_model_callback,
    )
    object.__setattr__(agent, "tool_guard", tool_guard)
    return agent


def format_novelty_judge_prompt(
    candidate: GcpTaskConcept,
    top_matches: Sequence[dict[str, Any]],
) -> str:
    """Format the candidate concept and its top-K nearest neighbors for structured judgment."""
    primary = candidate.variations[0] if candidate.variations else None
    lines: list[str] = [
        "Evaluate whether the following CANDIDATE GCP hands-on lab concept is genuinely distinct from "
        "all NEAREST EXISTING TASKS below and feasible in a single-project Terraform sandbox.",
        "",
        "=== CANDIDATE CONCEPT ===",
        f"Concept: {candidate.concept}",
        f"Tags: {', '.join(candidate.tags or [])}",
        f"Description: {candidate.description}",
    ]
    if primary is not None:
        lines.extend(
            [
                f"Primary Variation ({primary.difficulty}, task_type={getattr(primary, 'task_type', 'create')}): "
                f"{primary.title} [{primary.task_id}]",
                f"Objective: {primary.objective}",
                f"Key Skills: {', '.join(primary.key_skills or [])}",
            ]
        )

    lines.append("")
    lines.append("=== NEAREST EXISTING TASKS (ranked by embedding cosine similarity) ===")
    if not top_matches:
        lines.append("(None)")
    else:
        for idx, match in enumerate(top_matches, start=1):
            sim = float(match.get("similarity", 0.0) or 0.0)
            svcs = ", ".join(str(s) for s in (match.get("gcp_services") or [])) or "n/a"
            tf_types = ", ".join(str(r) for r in (match.get("tf_resource_types") or [])) or "n/a"
            lines.append(f"{idx}. {match.get('concept', '')} (cosine={sim:.3f})")
            lines.append(f"   - Services: {svcs} | TF resources: {tf_types}")
            if match.get("title"):
                ttype = match.get("task_type") or ""
                lines.append(
                    f"   - Primary task: {match['title']}" + (f" [{ttype}]" if ttype else "")
                )
            if match.get("objective"):
                lines.append(f"   - Objective: {str(match['objective'])[:240]}")
            if match.get("description"):
                lines.append(f"   - Description: {str(match['description'])[:240]}")

    return "\n".join(lines)


async def _run_adk_judge_async(
    judge_agent: LlmAgent,
    prompt: str,
    *,
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[NoveltyJudgment, SimpleNamespace]:
    """Execute GcpTaskNoveltyJudgeAgent via parent_ctx or a fresh InMemorySessionService."""
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    events: list[Any] = []
    final_texts: list[str] = []

    if parent_ctx is not None:
        from google.adk.utils.context_utils import Aclosing

        sub_ctx = parent_ctx.model_copy(update={"user_content": content})
        async with Aclosing(judge_agent.run_async(sub_ctx)) as agen:
            async for event in agen:
                events.append(event)
                if adk_event_callback is not None:
                    res = adk_event_callback(event)
                    if asyncio.iscoroutine(res):
                        await res
                ev_content = getattr(event, "content", None)
                parts = getattr(ev_content, "parts", None) or []
                for part in parts:
                    txt = getattr(part, "text", None)
                    if txt and not getattr(part, "thought", False):
                        final_texts.append(txt)
    else:
        session_service = InMemorySessionService()
        app_name = "gcp_task_novelty_judge"
        runner = Runner(agent=judge_agent, app_name=app_name, session_service=session_service)
        session = await session_service.create_session(app_name=app_name, user_id="novelty_judge")

        async for event in runner.run_async(
            user_id="novelty_judge",
            session_id=session.id,
            new_message=content,
        ):
            events.append(event)
            ev_content = getattr(event, "content", None)
            parts = getattr(ev_content, "parts", None) or []
            for part in parts:
                txt = getattr(part, "text", None)
                if txt and not getattr(part, "thought", False):
                    final_texts.append(txt)

    final_text = "".join(final_texts).strip()
    if not final_text:
        raise ValueError("GcpTaskNoveltyJudgeAgent returned empty output.")

    guard = getattr(judge_agent, "tool_guard", None)
    raw_mu = getattr(guard, "model_usage", None) if guard is not None else None
    model_usage = dict(raw_mu) if isinstance(raw_mu, dict) and raw_mu.get("cycles", 0) > 0 else None
    judgment = NoveltyJudgment.model_validate_json(final_text)
    return judgment, SimpleNamespace(events=events, final_text=final_text, model_usage=model_usage)


async def judge_concept_novelty(
    judge_agent: Any,
    candidate: GcpTaskConcept,
    top_matches: Sequence[dict[str, Any]],
    *,
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[NoveltyJudgment, Any | None]:
    """Judge a gray-zone candidate concept against its top-K nearest existing tasks."""
    prompt = format_novelty_judge_prompt(candidate, top_matches)

    if isinstance(judge_agent, LlmAgent):
        return await _run_adk_judge_async(
            judge_agent,
            prompt,
            parent_ctx=parent_ctx,
            adk_event_callback=adk_event_callback,
        )

    if callable(judge_agent):
        raw = judge_agent(prompt)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, NoveltyJudgment):
            return raw, None
        structured = getattr(raw, "structured_output", None)
        if isinstance(structured, NoveltyJudgment):
            return structured, raw
        if isinstance(raw, dict):
            return NoveltyJudgment.model_validate(raw), None
        raise TypeError(f"Unsupported novelty judge callable return type: {type(raw).__name__}")

    if hasattr(judge_agent, "structured_output"):
        res = judge_agent.structured_output(NoveltyJudgment, prompt)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, NoveltyJudgment):
            return res, None
        raise TypeError(
            f"Unsupported structured_output return type from novelty judge: {type(res).__name__}"
        )

    raise TypeError(
        "novelty_judge_agent must be an ADK LlmAgent, callable, or implement structured_output()."
    )
