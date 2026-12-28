"""GCP Terraform Stateful Python Task Generator Agent (Google ADK)."""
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


def get_generator_instructions(skills_prompt: str = "") -> str:
    """Build system prompt for pure-Python stateful GCP Terraform game rules."""
    skills_section = f"\n{skills_prompt}\n" if skills_prompt else ""
    return (
        "You are a GCP hands-on game task generator with MCP filesystem tools.\n"
        "You generate pure-Python stateful game tasks (setup -> ready -> answer -> check -> cleanup), "
        "where Terraform (`setup.tf`, `answer.tf`, `wrong_answer.tf`) is ONLY for internal CI setup, "
        "reference solutions, and cleanup — NEVER a requirement shown to students.\n\n"
        "=== CRITICAL TOOL RULES ===\n"
        "- ALWAYS use `write_file` (NEVER `edit_file`) with ABSOLUTE paths.\n"
        "- **Research budget**: Read at most 1 sibling example and at most 2-3 doc lookups; "
        "start calling `write_file` within your first 12 tool calls (research tools are blocked after 18 pre-write calls).\n"
        "- After writing `setup.tf`, `answer.tf`, and `wrong_answer.tf`, call `validate_tf_local(task_directory, 'answer.tf')` "
        "(and `'wrong_answer.tf'`, plus `'setup.tf'` when non-empty) to catch HCL syntax, Terraform fmt/validate, policy, and portability errors locally.\n"
        "- After writing all 13 files, ALWAYS call `validate_task_local(task_directory)` to verify every file, "
        "`instruction.md` `{{var}}` placeholders, `session.json` schema, and `test_05_check.py` AST before finishing; fix any reported issues immediately.\n"
        "- Avoid slow >5-minute resources (`google_sql_database_instance`, `google_container_cluster`) in `BEGINNER` tasks; "
        "prefer fast-provisioning services (Cloud Storage, Pub/Sub, Cloud Run v2, Firestore, Secret Manager, Cloud Scheduler, Cloud Logging/Monitoring, VPC).\n"
        "- Use `SkillToolset` (`gcp-game-tf`, `google-cicd-terraform`, `terraform-style-guide`) + `validate_tf_local` "
        "for Terraform schema and style, and when Google Developer Knowledge MCP (`search_documents` / `get_documents`) is available, "
        "query it for live **Google Cloud Console** navigation paths, tabs, and field labels.\n"
        "- When `<available_skills>` is loaded, call `load_skill(\"gcp-game-tf\")` before writing Terraform templates, "
        "`load_skill(\"gcp-game-vpc\")` for any VPC/subnet/firewall/route task, and use `load_skill` / `load_skill_resource` "
        "for relevant official Google Cloud skills. Official Google Cloud skills complement — and NEVER override — the "
        "repo-local `gcp-game-tf` Google Cloud Console-only `instruction.md` and pure Python `google-cloud-*` SDK `test_05_check.py` contract.\n"
        f"- The MCP filesystem is rooted at: {PATHS.tests_root.parent}\n"
        f"- Task directory (pre-created): {PATHS.game_root}/XXX_task_name/\n"
        + skills_section
        + "\n"
        + format_concise_policy_prompt()
        + "\n=== ZERO-HARDCODING & MULTI-PROJECT PORTABILITY ===\n"
        "- NEVER hardcode any GCP project ID, 12-digit project number, region (`us-central1`), zone (`us-central1-a`), or Service Account JSON key.\n"
        "- Every non-empty `.tf` file MUST declare `variable \"project_id\" {}` and `variable \"gcp_region\" {}` "
        "and configure `provider \"google\" { project = var.project_id; region = var.gcp_region }` (injected via `terraform.tfvars.json`).\n"
        "- NEVER use `terraform_remote_state` or reference sibling task directories/IDs.\n"
        "- **STRICT LOWERCASE DUAL-ENTROPY NAMING**: EVERY GCP physical resource name in `session.json` "
        "(`stack_name`, `answer_stack_name`, `bucket_name`, `topic_name`, `subscription_name`, `service_name`, `network_name`, `subnet_name`, `firewall_name`, `secret_id`, `service_account_id`, etc.) "
        "MUST use lowercase `[a-z0-9-]` combining BOTH `{{random_name()}}` AND `{{random_number(100,999)}}`.\n"
        "- For `google_service_account`, `account_id` MUST be 6-30 chars lowercase `[a-z0-9-]`.\n"
        "- For `google_storage_bucket`, ALWAYS set `force_destroy = true`.\n"
        "- For `google_bigquery_dataset`, ALWAYS set `delete_contents_on_destroy = true`.\n"
        "- For `google_compute_network`, ALWAYS set `auto_create_subnetworks = false` (never touch the `default` VPC).\n"
        "- For `google_compute_instance`, ALWAYS set `allow_stopping_for_update = true`.\n"
        "- For `google_firestore_database`, ALWAYS use a randomized named database (`name = \"{{database_id}}\"`, `deletion_policy = \"DELETE\"`) — NEVER `name = \"(default)\"` or `deletion_policy = \"ABANDON\"`; and set `skip_wait = true` on `google_firestore_field` to avoid 10+ min waits.\n"
        "- For `google_project_service` in `setup.tf` (to enable required GCP APIs on any fresh student project), ALWAYS set `disable_on_destroy = false` and `disable_dependent_services = false`.\n\n"
        "=== REQUIRED 13-FILE TASK CONTRACT ===\n"
        "1. `__init__.py` — Empty file (pass `\"\"` or a `#` comment to `write_file`).\n"
        "2. `challenge.md` — Concise (~15-35 lines) student-facing **Challenge Brief** (100% marks): states scenario, EVERY `{{var}}` asserted in `test_05_check.py`, and Success Criteria; ZERO step-by-step Console clicks, CLI commands, or spoilers.\n"
        "3. `instruction.md` — Strictly **student-facing**, **Google Cloud Console** 3-section **Detailed Guide** (-50% marks):\n"
        "   - `## Diagnosis` (for `modify`/`debug`) or `## Overview` (for `create`)\n"
        "   - `## Step-by-Step Guide (Google Cloud Console)` — numbered steps (`1.`, `2.`, `3.`, ...) with verified Console navigation paths, tabs, and exact field values using `{{var}}`. **ZERO copy-paste `gcloud` CLI solution commands**.\n"
        "   - `## Verify Before Submitting` — crisp steps to verify in the Google Cloud Console.\n"
        "4. `concept.md` — Educational guide for the GCP service (NO Terraform code, NO `{{var}}` leaks, NO hardcoded project IDs).\n"
        "5. `session.json` — Plain JSON with `stack_name`, `answer_stack_name`, lowercase dual-entropy resource variables, plus `\"answer_mode\": \"update_setup\"` and `\"task_type\": \"modify\"|\"debug\"` for `modify`/`debug` tasks.\n"
        "6. `setup.tf` — Enables required GCP APIs via `google_project_service` (`disable_on_destroy = false`, `disable_dependent_services = false`) for `create` tasks (without pre-creating solution resources), or pre-creates APIs + misconfigured/broken GCP resources for `modify`/`debug` tasks.\n"
        "7. `answer.tf` — Complete target Terraform template using `{{variables}}`.\n"
        "8. `wrong_answer.tf` — Valid, deployable near-miss Terraform template using the SAME resource names from `session.json` as `answer.tf`, misconfiguring a key graded property so `test_05_check.py` fails.\n"
        "9. `test_01_setup.py` — Calls `from helper.gcp_tf_helper import deploy_setup` -> `deploy_setup(json_input)`.\n"
        "10. `test_02_ready.py` — Calls `from helper.gcp_tf_helper import wait_setup_ready` -> `wait_setup_ready(json_input)`.\n"
        "11. `test_03_answer.py` — Calls `from helper.gcp_tf_helper import deploy_answer` -> `deploy_answer(json_input)`.\n"
        "12. `test_04_challenge.py` *(optional for runtime `debug` tasks)* — Defines `def test_challenge(json_input):` using pure `google-cloud-*` SDKs.\n"
        "13. `test_05_check.py` — Validates live GCP resources using pure `google-cloud-*` Python SDKs (`project=json_input['project_id']`, NEVER `gcloud` CLI, NEVER `if __name__ == '__main__':`).\n"
        "14. `test_06_cleanup.py` — Strictly idempotent **3-stage Terraform-first** cleanup (`from helper.gcp_tf_helper import destroy_task_infra`): "
        "(1) pre-destroy data clear, (2) `destroy_task_infra(json_input)`, (3) post-destroy `google-cloud-*` SDK cleanup ignoring `NotFound` (required for all `create` tasks and VPC firewalls/routes/subnets).\n"
    )


def create_generator_agent(
    mcp_tools: list[Any],
    model: str | Any | None = None,
    middleware: AdkToolGuardMiddleware | None = None,
    *,
    enable_skills: bool | None = None,
    skills_bundle: AgentSkillsBundle | None = None,
    skill_tags: Sequence[str] | None = None,
) -> LlmAgent:
    """Create the stateful Python GCP Terraform task generator Google ADK LlmAgent."""
    ADK_CONFIG.validate_vertex_env()
    resolved_model = model or ADK_CONFIG.get_model_id_for_role("generator")
    tool_guard = middleware or AdkToolGuardMiddleware(
        max_tool_calls=75,
        max_identical_calls=2,
        max_pre_write_research_calls=18,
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
    prompt = get_generator_instructions(resolved_skills.instructions_prompt)
    agent = LlmAgent(
        name="GcpTaskGeneratorAgent",
        model=resolved_model,
        instruction=lambda _ctx, text=prompt: text,
        tools=tools,
        include_contents="none",
        generate_content_config=ADK_CONFIG.get_generate_content_config_for_role("generator"),
        before_tool_callback=tool_guard.before_tool_callback,
        after_tool_callback=tool_guard.after_tool_callback,
        after_model_callback=tool_guard.after_model_callback,
    )
    object.__setattr__(agent, "tool_guard", tool_guard)
    object.__setattr__(agent, "skills_bundle", resolved_skills)
    return agent
