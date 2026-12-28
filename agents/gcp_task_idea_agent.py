"""GCP Task Idea Generator Agent with Memory (Google ADK)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal

from google.adk.agents import LlmAgent
from pydantic import BaseModel, Field

from agents.config import ADK_CONFIG, ENABLE_AGENT_SKILLS, GCP_OFFICIAL_SKILLS, GCP_SKILLS_DIRS, PATHS
from agents.gcp_policy import format_concise_policy_prompt
from agents.logging_middleware import AdkToolGuardMiddleware
from agents.skill_loader import discover_skill_directories
from agents.task_dedup import extract_tf_fingerprint


class TaskVariation(BaseModel):
    """A single GCP task variation at a specific difficulty level."""

    task_id: str = Field(description="Task ID in format XXX_concept_name (e.g., 010_pubsub_dlq_basic)")
    difficulty: str = Field(description="Difficulty level: BEGINNER, INTERMEDIATE, or ADVANCED")
    title: str = Field(description="Descriptive title for the task")
    objective: str = Field(description="What students will learn")
    key_skills: list[str] = Field(description="List of skills students will acquire")
    estimated_time: int = Field(description="Estimated completion time in minutes")
    task_type: Literal["create", "modify", "debug"] = Field(
        default="create",
        description=(
            "Task archetype: 'create' (build from scratch), 'modify' (update broken setup configuration), "
            "or 'debug' (fix broken setup resource verified by live challenge workload)."
        ),
    )


class GcpTaskConcept(BaseModel):
    """Complete GCP Terraform task concept with multiple difficulty variations."""

    concept: str = Field(
        description=(
            "Specific 3-6 word GCP scenario/feature name (e.g., 'Pub/Sub Dead-Letter Topic Redrive', "
            "'Cloud Run Revision Traffic Splitting', 'VPC Firewall Tag Isolation Debug') — NEVER a bare "
            "GCP service name like 'Pub/Sub', 'Cloud Run', or 'Cloud Storage'."
        )
    )
    tags: list[str] = Field(
        description="Relevant tags (e.g., vpc, pubsub, storage, run, firestore, secretmanager)"
    )
    description: str = Field(description="General description of the concept")
    variations: list[TaskVariation] = Field(
        description="Three variations: BEGINNER, INTERMEDIATE, ADVANCED"
    )


IDEA_AGENT_INSTRUCTIONS = (
    "You are a GCP hands-on lab task idea generator that creates detailed learning concepts "
    "with three difficulty variations (BEGINNER, INTERMEDIATE, ADVANCED) for a Google Cloud game.\n\n"
    + format_concise_policy_prompt()
    + "\n=== YOUR TASK ===\n"
    "1. Choose ONE specific, distinct GCP hands-on scenario NOT yet covered (check context for existing/failed concepts). "
    "You MAY reuse an already-covered GCP service as long as you target a DIFFERENT feature, integration, or failure mode "
    "(e.g., Pub/Sub dead-letter topics, Cloud Storage lifecycle rules, Secret Manager IAM accessor, Cloud Run env vars, VPC firewall tag priorities).\n"
    "2. Name `concept` after the specific 3-6 word scenario/feature (NEVER a bare service name like 'Pub/Sub', 'Cloud Storage', or 'Cloud Run').\n"
    "3. Generate exactly 3 variations: BEGINNER, INTERMEDIATE, ADVANCED.\n"
    "4. Use 3-digit task IDs (001-999) in format: XXX_concept_level (e.g., 010_pubsub_dlq_basic).\n"
    "5. Each variation must build progressively in complexity, let students solve it in the Google Cloud Console, and be verifiable directly via google-cloud-* Python SDKs.\n"
    "6. Design variations using one of the 3 stateful archetypes (`task_type`):\n"
    "   - `create`: student creates new resources from scratch (`setup.tf` empty).\n"
    "   - `modify`: `setup.tf` pre-creates misconfigured resources (wrong ack deadline, lifecycle age, label, IAM binding, etc.) and student updates them.\n"
    "   - `debug`: `setup.tf` pre-creates a broken integration or broken VPC firewall/route rule; optional `test_04_challenge.py` runs a live trigger when applicable.\n"
    "7. **Task Independence & Random-Order Safety**: Every variation MUST be 100% self-contained and safe to execute in ANY random order alongside any other tasks. "
    "NEVER share hardcoded resource names across tasks; all resource names must use lowercase `[a-z0-9-]` randomized Jinja variables (`{{random_name()}}-{{random_number(100,999)}}`) "
    "and be completely, idempotently torn down in `test_06_cleanup.py`.\n"
    "8. Keep BEGINNER tasks fast-provisioning (<90s Terraform apply/destroy); NEVER propose `google_sql_database_instance` or `google_container_cluster` (GKE) in BEGINNER tasks, "
    "and NEVER propose Cloud KMS (`google_kms_key_ring`/`google_kms_crypto_key`) or `google_project_iam_policy` (use `google_project_service` with `disable_on_destroy = false` in `setup.tf` for API enablement).\n"
)


_last_saved_concept: GcpTaskConcept | None = None


def clear_last_saved_concept() -> None:
    global _last_saved_concept
    _last_saved_concept = None


def get_last_saved_concept() -> GcpTaskConcept | None:
    return _last_saved_concept


def save_gcp_task_concept(
    concept: str,
    tags: list[str],
    description: str,
    variations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Save a GCP task concept with 3 difficulty variations."""
    global _last_saved_concept
    parsed = GcpTaskConcept(
        concept=concept,
        tags=tags,
        description=description,
        variations=[TaskVariation(**v) for v in variations],
    )
    _last_saved_concept = parsed
    return {"status": "saved", "concept": parsed.concept, "variation_count": len(parsed.variations)}


@dataclass
class TaskIdeasMemory:
    """Persists generated and failed GCP task concepts across sessions."""

    memory_file: Path = field(
        default_factory=lambda: PATHS.game_root / "task_ideas_memory.json"
    )
    generated_ideas: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed_ideas: dict[str, dict[str, Any]] = field(default_factory=dict)

    def load(self) -> None:
        if not self.memory_file.exists():
            return
        data = json.loads(self.memory_file.read_text(encoding="utf-8"))
        self.generated_ideas = dict(data.get("generated_ideas", {}))
        self.failed_ideas = dict(data.get("failed_ideas", {}))

    def save(self) -> None:
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_ideas": self.generated_ideas,
            "failed_ideas": self.failed_ideas,
        }
        serialized = json.dumps(payload, indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.memory_file.parent,
                prefix=f".{self.memory_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.memory_file)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def record_success(
        self,
        concept: GcpTaskConcept,
        *,
        task_dir: Path | None = None,
        tf_resource_types: list[str] | None = None,
        gcp_services: list[str] | None = None,
    ) -> None:
        entry = concept.model_dump()
        extracted_types: list[str] = []
        extracted_services: list[str] = []
        if task_dir is not None and task_dir.is_dir():
            extracted_types, extracted_services = extract_tf_fingerprint(task_dir)
        res_types = tf_resource_types if tf_resource_types is not None else extracted_types
        svcs = gcp_services if gcp_services is not None else extracted_services
        if res_types:
            entry["tf_resource_types"] = list(res_types)
        if svcs:
            entry["gcp_services"] = list(svcs)
        self.generated_ideas[concept.concept] = entry
        self.failed_ideas.pop(concept.concept, None)
        self.save()

    def record_failure(
        self,
        concept_name: str,
        reason: str,
        *,
        permanent: bool = False,
        concept: GcpTaskConcept | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "concept": concept_name,
            "reason": reason,
            "permanent": permanent,
        }
        if concept is not None:
            entry["tags"] = list(concept.tags)
            entry["description"] = concept.description
            entry["variations"] = [v.model_dump() for v in concept.variations]
        self.failed_ideas[concept_name] = entry
        self.save()

    def all_used_task_ids(self) -> set[str]:
        """Collect all variation task_ids recorded across generated and failed ideas."""
        used: set[str] = set()
        for store in (self.generated_ideas, self.failed_ideas):
            for entry in store.values():
                if not isinstance(entry, dict):
                    continue
                for var in entry.get("variations") or []:
                    if isinstance(var, dict) and var.get("task_id"):
                        used.add(str(var["task_id"]))
        return used

    def remove_concept(self, concept_name: str) -> None:
        self.generated_ideas.pop(concept_name, None)
        self.failed_ideas.pop(concept_name, None)
        self.save()


def get_idea_instructions(skills_hint: Sequence[str] | None = None) -> str:
    """Return idea-agent instructions with optional read-only official skill topic coverage."""
    topics = list(skills_hint) if skills_hint is not None else []
    if not topics and ENABLE_AGENT_SKILLS:
        _, _, official_names = discover_skill_directories(
            env_dirs=GCP_SKILLS_DIRS,
            allowlist_raw=GCP_OFFICIAL_SKILLS,
        )
        topics = list(official_names)
    if not topics:
        return IDEA_AGENT_INSTRUCTIONS
    return (
        IDEA_AGENT_INSTRUCTIONS
        + "\n=== AVAILABLE OFFICIAL GCP SKILL TOPICS ===\n"
        + "The generator/fixer agents have official Google Cloud skills for: "
        + ", ".join(topics)
        + ".\n"
    )


def create_idea_agent(
    tools: list[Any] | None = None,
    model: str | Any | None = None,
    middleware: AdkToolGuardMiddleware | None = None,
    *,
    skills_hint: Sequence[str] | None = None,
) -> LlmAgent:
    """Create the Google ADK task idea generator LlmAgent (Project A Vertex AI)."""
    ADK_CONFIG.validate_vertex_env()
    resolved_model = model or ADK_CONFIG.get_model_id_for_role("idea")
    tool_guard = middleware or AdkToolGuardMiddleware()
    agent_tools: list[Any] = list(tools) if tools else []
    prompt = get_idea_instructions(skills_hint=skills_hint)

    agent = LlmAgent(
        name="GcpTaskIdeaAgent",
        model=resolved_model,
        instruction=lambda _ctx, text=prompt: text,
        tools=agent_tools,
        include_contents="none",
        output_schema=GcpTaskConcept,
        output_key="task_concept",
        generate_content_config=ADK_CONFIG.get_generate_content_config_for_role("idea"),
        before_tool_callback=tool_guard.before_tool_callback,
        after_tool_callback=tool_guard.after_tool_callback,
        after_model_callback=tool_guard.after_model_callback,
    )
    object.__setattr__(agent, "tool_guard", tool_guard)
    return agent
