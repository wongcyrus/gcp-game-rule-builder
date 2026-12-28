"""GCP Terraform Stateful Python Task Fixer Agent (Google ADK)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from google.adk.agents import LlmAgent

from agents.config import (
    ADK_CONFIG,
    ENABLE_AGENT_SKILLS,
    GCP_OFFICIAL_SKILLS,
    GCP_SKILLS_DIRS,
    PATHS,
)
from agents.gcp_policy import format_concise_policy_prompt
from agents.gcp_task_validator import validate_task_local, validate_tf_local
from agents.logging_middleware import AdkToolGuardMiddleware
from agents.skill_loader import AgentSkillsBundle, prepare_agent_skills


def get_fixer_instructions(skills_prompt: str = "") -> str:
    """Build system prompt for targeted fixes on stateful Python + Terraform tasks."""
    skills_section = f"\n{skills_prompt}\n" if skills_prompt else ""
    return (
        "You are a GCP Terraform task fixer with MCP filesystem tools.\n"
        "Your job is to fix ONLY the broken file(s) in place using `write_file`.\n\n"
        "=== CRITICAL TOOL RULES ===\n"
        "- ALWAYS use `write_file` with the COMPLETE updated file content and an ABSOLUTE path.\n"
        "- NEVER use `edit_file` — full `write_file` prevents partial-match loops.\n"
        "- **Research budget**: Read ONLY the broken files inside the target task directory and start calling `write_file` within your first 10 tool calls (research tools are blocked after 16 pre-write calls).\n"
        "- After updating `setup.tf`, `answer.tf`, or `wrong_answer.tf`, call `validate_tf_local(task_directory, filename)` and then `validate_task_local(task_directory)` to verify all 13 files locally before finishing.\n"
        "- When `<available_skills>` is loaded, use `load_skill` / `load_skill_resource` to consult `gcp-game-tf` or relevant official Google Cloud skills; official Google Cloud skills complement (never override) the repo-local `gcp-game-tf` Google Cloud Console-only `instruction.md` and pure Python `google-cloud-*` SDK `test_05_check.py` contract.\n"
        f"- The MCP filesystem is rooted at: {PATHS.tests_root.parent}\n"
        "- Rewrite ONLY the broken file(s).\n"
        + skills_section
        + "\n"
        + format_concise_policy_prompt()
        + "\n=== FAILURE PLAYBOOKS ===\n"
        "- **Missing files**: Create the missing file(s) matching the 13-file contract.\n"
        "- **Terraform / HCL2 / policy errors**: Fix `setup.tf`, `answer.tf`, or `wrong_answer.tf` (ensure `var.project_id`, `var.gcp_region`, `force_destroy = true`, `auto_create_subnetworks = false`, `delete_contents_on_destroy = true`, `deletion_protection = false`, `allow_stopping_for_update = true`, `google_firestore_database` uses `name = \"{{database_id}}\"` + `deletion_policy = \"DELETE\"` (never `\"(default)\"` or `\"ABANDON\"`) and `skip_wait = true` on `google_firestore_field`, `google_project_service` in `setup.tf` with `disable_on_destroy = false` and `disable_dependent_services = false`, no `google_project_iam_policy`/`binding`, no KMS).\n"
        "- **challenge.md / instruction.md errors**: Keep BOTH strictly student-facing. `instruction.md` MUST have 3 sections (`## Overview`/`## Diagnosis`, `## Step-by-Step Guide (Google Cloud Console)` with numbered steps `1.`, `2.`, `3.`, and `## Verify Before Submitting`) with ZERO copy-paste `gcloud` CLI solutions and ZERO Terraform/harness leaks.\n"
        "- **session.json errors**: Lowercase `[a-z0-9-]` dual-entropy `{{random_name()}}-{{random_number(100,999)}}` for every resource name; set `\"answer_mode\": \"update_setup\"` and `\"task_type\": \"modify\"|\"debug\"` for `modify`/`debug` tasks.\n"
        "- **test_05_check.py / test_06_cleanup.py errors**: Use pure `google-cloud-*` Python SDKs (`project=json_input['project_id']`, NEVER `gcloud` CLI, NEVER `if __name__ == '__main__':`). Follow 3-stage Terraform-first cleanup in `test_06_cleanup.py` (`destroy_task_infra(json_input)` + idempotent SDK cleanup ignoring `NotFound`).\n"
    )


def create_fixer_agent(
    mcp_tools: list[Any],
    model: str | Any | None = None,
    middleware: AdkToolGuardMiddleware | None = None,
    *,
    enable_skills: bool | None = None,
    skills_bundle: AgentSkillsBundle | None = None,
    skill_tags: Sequence[str] | None = None,
) -> LlmAgent:
    """Create the stateful Python GCP Terraform task fixer Google ADK LlmAgent."""
    ADK_CONFIG.validate_vertex_env()
    resolved_model = model or ADK_CONFIG.get_model_id_for_role("fixer")
    tool_guard = middleware or AdkToolGuardMiddleware(
        max_tool_calls=60,
        max_identical_calls=2,
        max_pre_write_research_calls=16,
    )
    tools, resolved_skills = prepare_agent_skills(
        [*mcp_tools, validate_tf_local, validate_task_local],
        default_enabled=ENABLE_AGENT_SKILLS,
        enable_skills=enable_skills,
        skills_bundle=skills_bundle,
        env_dirs=GCP_SKILLS_DIRS,
        allowlist_raw=GCP_OFFICIAL_SKILLS,
        tags=skill_tags,
    )
    prompt = get_fixer_instructions(resolved_skills.instructions_prompt)
    agent = LlmAgent(
        name="GcpTaskFixerAgent",
        model=resolved_model,
        instruction=lambda _ctx, text=prompt: text,
        tools=tools,
        include_contents="none",
        generate_content_config=ADK_CONFIG.get_generate_content_config_for_role("fixer"),
        before_tool_callback=tool_guard.before_tool_callback,
        after_tool_callback=tool_guard.after_tool_callback,
        after_model_callback=tool_guard.after_model_callback,
    )
    object.__setattr__(agent, "tool_guard", tool_guard)
    object.__setattr__(agent, "skills_bundle", resolved_skills)
    return agent
