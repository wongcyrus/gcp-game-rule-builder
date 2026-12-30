"""Batch GCP Curriculum Gap Planner Agent (Google ADK)."""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from collections.abc import Sequence
import inspect
from types import SimpleNamespace
from typing import Any, Literal

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field, model_validator

from agents.config import ADK_CONFIG
from agents.logging_middleware import AdkToolGuardMiddleware


class CurriculumSlot(BaseModel):
    """One concrete, uncovered GCP hands-on lab blueprint assigned to GcpTaskIdeaAgent."""

    primary_service: str = Field(
        description=(
            "Canonical primary GCP curriculum service (e.g., 'dns', 'compute', 'cloudbuild', 'scheduler', "
            "'eventarc', 'monitoring', 'logging', 'bigquery', 'workflows', 'secretmanager', 'storage', "
            "'pubsub', 'run', 'vpc', 'firestore', 'artifactregistry', 'cloudtasks', 'iam')."
        )
    )
    secondary_service: str = Field(
        default="",
        description=(
            "Optional complementary GCP service for cross-service integration labs "
            "(e.g., 'pubsub', 'run', 'workflows', 'bigquery', 'vpc'); leave empty for focused single-service labs."
        ),
    )
    task_type: Literal["create", "modify", "debug"] = Field(
        description="Assigned archetype ('create', 'modify', or 'debug')."
    )
    target_tf_resources: list[str] = Field(
        default_factory=list,
        description=(
            "1-4 specific Terraform `google_*` resource types to feature (excluding google_project_service), "
            "e.g. ['google_compute_security_policy'] or ['google_dns_managed_zone', 'google_dns_record_set', 'google_compute_network']."
        ),
    )
    feature_angle: str = Field(
        description=(
            "Concise 1-2 sentence technical specification of the UNCOVERED GCP feature, Terraform block/attribute, "
            "integration, or failure mode — explicitly distinct from existing tasks."
        )
    )
    concept_seed: str = Field(
        description=(
            "Suggested 3-6 word scenario title (e.g. 'Cloud Armor IP Rate-Limit Policy', "
            "'Private VPC DNS Split-Horizon Resolution')."
        )
    )
    is_cross_service: bool = Field(
        default=False,
        description="True when this slot pairs two or more distinct GCP services in an end-to-end integration.",
    )

    @model_validator(mode="after")
    def validate_slot(self) -> "CurriculumSlot":
        self.primary_service = self.primary_service.strip().lower()
        self.secondary_service = self.secondary_service.strip().lower()
        if self.secondary_service == self.primary_service:
            self.secondary_service = ""
        if not self.primary_service:
            raise ValueError("CurriculumSlot.primary_service must be non-empty.")
        if not self.feature_angle.strip():
            raise ValueError("CurriculumSlot.feature_angle must be non-empty.")
        if not self.concept_seed.strip():
            raise ValueError("CurriculumSlot.concept_seed must be non-empty.")
        if self.secondary_service:
            self.is_cross_service = True
        return self


class CurriculumPlan(BaseModel):
    """A batch of diverse, non-overlapping GCP lab slots for upcoming iterations."""

    slots: list[CurriculumSlot] = Field(
        description="Ordered batch of distinct, non-overlapping GCP lab blueprints."
    )
    rationale: str = Field(
        default="",
        description="Brief 1-sentence summary of how this batch closes curriculum gaps.",
    )

    @model_validator(mode="after")
    def validate_slots(self) -> "CurriculumPlan":
        if not self.slots:
            raise ValueError("CurriculumPlan.slots must contain at least one CurriculumSlot.")
        return self


CURRICULUM_PLANNER_INSTRUCTIONS = (
    "You are GcpCurriculumPlannerAgent, the curriculum strategist for a Terraform-graded Google Cloud "
    "hands-on lab game.\n\n"
    "Your job is ONLY to plan a diverse, non-overlapping batch of concrete GCP lab blueprints (`CurriculumSlot`). "
    "A separate Idea Agent will turn each slot into a full task specification, and a Novelty Judge will audit it.\n\n"
    "=== CURRICULUM DESIGN RULES ===\n"
    "1. **Close real coverage gaps — stop repeating narrow single-attribute tweaks**:\n"
    "   - Prioritize underrepresented services and UNTAPPED fast Terraform resources such as:\n"
    "     * `compute`: Cloud Armor `google_compute_security_policy` (IP deny/allow, rate-limit, geo/header CEL rules), "
    "`google_compute_health_check`, `google_compute_instance_template` (`e2-micro`), `google_compute_region_backend_service`, "
    "`google_compute_url_map`.\n"
    "     * `dns`: Private VPC Cloud DNS (`google_dns_managed_zone` with `visibility = \"private\"`, "
    "`google_dns_record_set`, `google_dns_policy` inbound forwarding / DNS logging — NEVER public custom domains).\n"
    "     * `cloudbuild`: `google_cloudbuild_trigger` (webhook/manual/pubsub triggers, substitutions, build steps).\n"
    "     * `monitoring`: `google_monitoring_slo`, `google_monitoring_custom_service`, `google_monitoring_dashboard`, "
    "`google_monitoring_group`, `google_monitoring_uptime_check_config`.\n"
    "     * `bigquery`: `google_bigquery_routine` (SQL UDF/stored proc), `google_bigquery_table_iam_member`, "
    "`google_bigquery_row_access_policy`, `google_bigquery_dataset_access` (authorized views).\n"
    "     * `run`: `google_cloud_run_v2_job` (scheduled/manual batch jobs, parallelism, task timeout, env vars).\n"
    "     * `storage`: `google_storage_notification` (GCS → Pub/Sub), `google_storage_bucket_object`, "
    "`google_storage_hmac_key`, `google_storage_managed_folder` + IAM.\n"
    "     * `secretmanager`: `google_secret_manager_regional_secret`, `google_secret_manager_secret_iam_member` with CEL condition.\n"
    "     * `logging`: `google_logging_linked_dataset`, `google_logging_project_exclusion`, `google_logging_bucket_config`.\n"
    "     * `firestore`: `google_firestore_field` (TTL policy / single-field index exemption), `google_firestore_backup_schedule`.\n"
    "     * `iam`: `google_project_iam_custom_role`, conditional `*_iam_member` bindings (`condition` CEL expression).\n"
    "2. **Include genuine Cross-Service Integrations**:\n"
    "   - Unless restricted to a single focus service by the instructor, make at least **2 of every 5 slots** "
    "true multi-service patterns (`secondary_service` non-empty, `is_cross_service=true`), e.g.:\n"
    "     * `storage` + `pubsub` (`google_storage_notification` → topic)\n"
    "     * `scheduler` + `run` (Cloud Scheduler triggering a `google_cloud_run_v2_job`)\n"
    "     * `logging` + `bigquery` (Log Sink / Linked Dataset analytics)\n"
    "     * `vpc` + `dns` (Private VPC DNS zone + firewall/routing)\n"
    "     * `workflows` + `secretmanager` / `bigquery` / `firestore`\n"
    "     * `eventarc` + `workflows` / `run`\n"
    "     * `monitoring` + `pubsub` / `logging` (log-based metric → alert policy → notification channel)\n"
    "3. **Strict Sandbox Feasibility & Fast Cleanup**:\n"
    "   - Every slot MUST apply & destroy cleanly in <90s inside a single GCP project and be solvable in Google Cloud Console.\n"
    "   - NEVER propose: Cloud KMS (`google_kms_*`), Org/Folder policies, Billing APIs, public custom domains / managed SSL, "
    "`google_project_iam_policy`/`binding`, Cloud Run Direct VPC Egress or Serverless VPC Access connectors "
    "(managed subnet leases block destroy), or Cloud SQL / GKE.\n"
    "4. **Zero Batch Self-Overlap**:\n"
    "   - Every slot in the batch MUST use a DIFFERENT `primary_service` (when enough services are eligible) "
    "and MUST NOT duplicate any existing concept title listed in the prompt.\n"
    "5. **Follow Exact Archetypes**:\n"
    "   - Assign the exact `task_type` sequence requested in the prompt so `create` / `modify` / `debug` stay balanced.\n\n"
    "Output ONLY valid JSON matching `CurriculumPlan`."
)


def create_curriculum_planner_agent(
    model: str | Any | None = None,
    middleware: AdkToolGuardMiddleware | None = None,
) -> LlmAgent:
    """Create the Google ADK GcpCurriculumPlannerAgent (read-only, batch structured output)."""
    ADK_CONFIG.validate_vertex_env()
    resolved_model = model or ADK_CONFIG.get_model_id_for_role("curriculum_planner")
    tool_guard = middleware or AdkToolGuardMiddleware()
    agent = LlmAgent(
        name="GcpCurriculumPlannerAgent",
        model=resolved_model,
        instruction=lambda _ctx, text=CURRICULUM_PLANNER_INSTRUCTIONS: text,
        tools=[],
        include_contents="none",
        output_schema=CurriculumPlan,
        output_key="curriculum_plan",
        generate_content_config=ADK_CONFIG.get_generate_content_config_for_role("curriculum_planner"),
        before_tool_callback=tool_guard.before_tool_callback,
        after_tool_callback=tool_guard.after_tool_callback,
        after_model_callback=tool_guard.after_model_callback,
    )
    object.__setattr__(agent, "tool_guard", tool_guard)
    return agent


def format_curriculum_planner_prompt(
    *,
    existing_entries: dict[str, dict[str, Any]],
    service_coverage: dict[str, int],
    required_task_types: Sequence[str],
    direction: str = "",
    focus_services: Sequence[str] = (),
    avoid_services: Sequence[str] = (),
) -> str:
    """Build a compact, high-signal curriculum gap prompt (~2-3K tokens even at 200+ tasks)."""
    batch_size = max(1, len(required_task_types))
    lines: list[str] = [
        f"Plan a batch of exactly {batch_size} distinct, uncovered GCP hands-on lab slots.",
        f"Assign these exact task_type values in order for slots[0..{batch_size - 1}]: "
        + ", ".join(required_task_types),
    ]

    if direction.strip() or focus_services:
        lines.append("")
        lines.append("=== INSTRUCTOR DIRECTION (MANDATORY — HIGHEST PRIORITY) ===")
        if direction.strip():
            lines.append(f"Direction: {direction.strip()}")
        if focus_services:
            lines.append("Required focus services: " + ", ".join(focus_services))
        lines.append("Every slot in this batch MUST align with this instructor direction.")
    else:
        min_cross = 2 if batch_size >= 4 else (1 if batch_size >= 2 else 0)
        if min_cross > 0:
            lines.append(
                f"Make at least {min_cross} of the {batch_size} slots cross-service integrations "
                "(set `secondary_service` and `is_cross_service=true`)."
            )
        if avoid_services:
            lines.append(
                "De-prioritize these recently-used services for `primary_service`: "
                + ", ".join(avoid_services)
            )

    sorted_cov = sorted(service_coverage.items(), key=lambda kv: (kv[1], kv[0]))
    lines.append("")
    lines.append("=== SERVICE COVERAGE (lowest first — prioritize underrepresented & 0-count services) ===")
    lines.append(", ".join(f"{svc}={cnt}" for svc, cnt in sorted_cov))

    tf_counts: Counter[str] = Counter()
    titles_by_svc: dict[str, list[str]] = defaultdict(list)
    for key, entry in existing_entries.items():
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("concept") or key).strip()
        svcs = [str(s).strip().lower() for s in (entry.get("gcp_services") or []) if str(s).strip()]
        bucket_svc = next((s for s in svcs if s != "project"), None)
        if not bucket_svc:
            tags = [str(t).strip().lower() for t in (entry.get("tags") or []) if str(t).strip()]
            bucket_svc = tags[0] if tags else "other"
        titles_by_svc[bucket_svc].append(title)
        for rtype in entry.get("tf_resource_types") or []:
            r = str(rtype).strip()
            if r and r != "google_project_service":
                tf_counts[r] += 1

    if tf_counts:
        lines.append("")
        lines.append("=== MOST-USED TERRAFORM RESOURCES (prefer UNTAPPED resources or genuinely uncovered blocks) ===")
        lines.append(
            ", ".join(f"{res}({cnt})" for res, cnt in tf_counts.most_common(25))
        )

    if titles_by_svc:
        lines.append("")
        lines.append("=== EXISTING COVERED CONCEPTS BY SERVICE (DO NOT DUPLICATE OR PARAPHRASE) ===")
        for svc in sorted(titles_by_svc):
            titles = sorted(set(titles_by_svc[svc]))
            lines.append(f"- {svc} ({len(titles)}): " + " | ".join(titles))

    return "\n".join(lines)


async def _run_adk_planner_async(
    planner_agent: LlmAgent,
    prompt: str,
    *,
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[CurriculumPlan, SimpleNamespace]:
    """Run GcpCurriculumPlannerAgent natively on parent_ctx or a fresh InMemorySessionService."""
    content = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    events: list[Any] = []
    final_texts: list[str] = []

    if parent_ctx is not None:
        from google.adk.utils.context_utils import Aclosing

        sub_ctx = parent_ctx.model_copy(update={"user_content": content})
        async with Aclosing(planner_agent.run_async(sub_ctx)) as agen:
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
        app_name = "gcp_curriculum_planner"
        runner = Runner(agent=planner_agent, app_name=app_name, session_service=session_service)
        session = await session_service.create_session(app_name=app_name, user_id="curriculum_planner")

        async for event in runner.run_async(
            user_id="curriculum_planner",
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
        raise ValueError("GcpCurriculumPlannerAgent returned empty output.")

    guard = getattr(planner_agent, "tool_guard", None)
    raw_mu = getattr(guard, "model_usage", None) if guard is not None else None
    model_usage = dict(raw_mu) if isinstance(raw_mu, dict) and raw_mu.get("cycles", 0) > 0 else None
    plan = CurriculumPlan.model_validate_json(final_text)
    return plan, SimpleNamespace(events=events, final_text=final_text, model_usage=model_usage)


async def plan_curriculum_slots(
    planner_agent: Any,
    *,
    existing_entries: dict[str, dict[str, Any]],
    service_coverage: dict[str, int],
    required_task_types: Sequence[str],
    direction: str = "",
    focus_services: Sequence[str] = (),
    avoid_services: Sequence[str] = (),
    parent_ctx: Any = None,
    adk_event_callback: Any = None,
) -> tuple[CurriculumPlan, Any | None]:
    """Generate a batch of distinct, uncovered GCP CurriculumSlots."""
    prompt = format_curriculum_planner_prompt(
        existing_entries=existing_entries,
        service_coverage=service_coverage,
        required_task_types=required_task_types,
        direction=direction,
        focus_services=focus_services,
        avoid_services=avoid_services,
    )

    if isinstance(planner_agent, LlmAgent):
        return await _run_adk_planner_async(
            planner_agent,
            prompt,
            parent_ctx=parent_ctx,
            adk_event_callback=adk_event_callback,
        )

    if callable(planner_agent):
        raw = planner_agent(prompt)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, CurriculumPlan):
            return raw, None
        structured = getattr(raw, "structured_output", None)
        if isinstance(structured, CurriculumPlan):
            return structured, raw
        if isinstance(raw, dict):
            return CurriculumPlan.model_validate(raw), None
        raise TypeError(f"Unsupported curriculum planner callable return type: {type(raw).__name__}")

    if hasattr(planner_agent, "structured_output"):
        res = planner_agent.structured_output(CurriculumPlan, prompt)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, CurriculumPlan):
            return res, None
        raise TypeError(
            f"Unsupported structured_output return type from curriculum planner: {type(res).__name__}"
        )

    raise TypeError(
        "curriculum_planner_agent must be an ADK LlmAgent, callable, or implement structured_output()."
    )
